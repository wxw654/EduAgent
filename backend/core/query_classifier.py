"""
Query 二分类器模块：判断用户问题是否与课程相关。

业务背景
--------
QA Agent 在 classify_query_node 中采用「规则优先、模型兜底」的分层路由：
  - general（通用问题）→ 跳过 RAG，直接 LLM 回答
  - specialized（课程/专业问题）→ 进入知识库检索（RAG）

本模块负责 Layer 1 的模型级判定，使用轻量 MiniLM 在 CPU/GPU 上快速推理，
避免所有问题都走 RAG 带来的延迟与成本。

模型说明
--------
  - 基座：all-MiniLM-L6-v2（Sentence-BERT 系列，约 22M 参数）
  - 任务：text-classification 二分类
  - 默认推理：加载微调后的模型（models/classifier/finetune）

使用示例
--------
    # 推理（生产环境，通过单例获取）
    from backend.core.query_classifier import get_query_classifier
    label, conf = get_query_classifier().classify("什么是 Spring IOC？")

    # 训练（需先以基座路径初始化，或调用模块级 train_classifier）
    from backend.core.query_classifier import train_classifier, test_classifier
    train_classifier()
    test_classifier()
"""

import json
import math
import os
import random
from pathlib import Path
from typing import Optional, TypedDict

import backend.core.torch_compat  # noqa: F401  # 须在 transformers from_pretrained 之前

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    pipeline as hf_pipeline,
    set_seed,
)

from backend.config import get_settings
from backend.core.logger import get_logger

# backend/ 目录绝对路径，用于拼接 config 中的相对模型路径
backend_path = os.path.dirname(os.path.dirname(__file__))

logger = get_logger(__name__)

# ── 标签映射 ──────────────────────────────────────────────────
# HuggingFace 序列分类模型要求 label 为整数 ID；
# 推理时 pipeline 可能返回 "general" 或 "LABEL_0" 两种格式，classify() 已做兼容。
LABEL2ID = {"general": 0, "specialized": 1}
ID2LABEL = {0: "general", 1: "specialized"}

# general 侧置信度阈值（0.85，偏高是有意为之）：
#   - 误判 specialized → general 的代价更高：会跳过知识库，LLM 用自身知识回答，
#     可能与课程内容矛盾，影响教学准确性。
#   - 误判 general → specialized 的代价较低：多走一次 RAG，只是增加延迟。
# 因此采用保守策略：只有模型非常确信是 general 时才跳过 RAG。
GENERAL_CONFIDENCE_THRESHOLD = 0.85

# 默认训练数据路径（JSONL，每行 {"text": "...", "label": "general|specialized"}）
DEFAULT_TRAINING_DATA = os.path.normpath(
    os.path.join(backend_path, "core", "data", "training_data.jsonl")
)

# 手动推理测试用例：(用户问题, 期望标签)
# - general：LLM 自身知识可回答的通用编程问题，应跳过 RAG
# - specialized：涉及本课程专属内容（商品聚合、LlamaFactory 等），应走知识库检索
DEFAULT_TEST_CASES: list[tuple[str, str]] = [
    ("什么是面向对象编程？", "general"),
    ("Python 中 list 和 tuple 有什么区别？", "general"),
    ("商品聚合大模型中双塔召回怎么实现？", "specialized"),
    ("LlamaFactory 怎么做 Qwen VL 微调？", "specialized"),
    ("Hard Negative Sampling 在大模型微调中的作用是什么？", "specialized"),
]


class CaseResult(TypedDict):
    """单条测试用例的推理结果。"""

    text: str          # 输入 Query
    expected: str        # 人工标注的期望标签
    predicted: str     # 模型预测标签
    confidence: float  # 预测标签对应的置信度
    correct: bool      # predicted == expected


class EvaluateResult(TypedDict):
    """批量测试用例的汇总评估结果。"""

    correct: int              # 预测正确的条数
    total: int                # 测试用例总数
    accuracy: float           # correct / total
    results: list[CaseResult] # 逐条明细，便于日志或断言


def _resolve_model_path(relative_or_absolute: str) -> str:
    """
    将配置 / 入参中的模型路径解析为规范绝对路径。

    .env.local 常用正斜杠相对路径（如 ``models/classifier/...``），
    直接 ``os.path.join`` 在 Windows 上会得到
    ``E:\\...\\backend\\models/classifier/...`` 这类混用分隔符；
    本函数统一为本机分隔符，并去掉配置里的 ``./``。
    """
    path = relative_or_absolute
    if not os.path.isabs(path):
        path = os.path.join(backend_path, path)
    return os.path.normpath(path)


def get_classifier_paths() -> tuple[str, str]:
    """
    从配置读取并拼接模型目录的绝对路径。

    Returns:
        (base_path, finetuned_path)
        - base_path:     基座模型（all-MiniLM-L6-v2），用于微调起点
        - finetuned_path: 微调后模型，用于生产推理
    """
    settings = get_settings()
    base_path = _resolve_model_path(settings.classifier_model_path)
    finetuned_path = _resolve_model_path(settings.finetuned_classifier_path)
    return base_path, finetuned_path


class QueryClassifier:
    """
    QA Query 二分类器：general / specialized。

    职责
    ----
    1. 推理：对用户 Query 做二分类，返回 (label, confidence)
    2. 训练：在基座模型上微调，保存到指定目录

    生命周期
    --------
    - 单例模式：进程内只加载一份模型，避免重复占用显存/内存
    - 懒加载：首次调用 get_instance() / get_query_classifier() 时才加载权重

    训练阶段::
        from backend.core.query_classifier import train_classifier
        train_classifier()

    推理阶段::
        from backend.core.query_classifier import test_classifier
        test_classifier()  # 或 QueryClassifier().classify("...")
    """

    # 类级单例缓存，配合 get_instance() 使用
    _instance: Optional["QueryClassifier"] = None

    def __init__(self, model_path: Optional[str] = None):
        """
        初始化分类 pipeline，加载 HuggingFace 模型权重。

        Args:
            model_path:
                - None（默认）→ 加载微调模型（settings.finetuned_classifier_path）
                - 显式路径   → 加载指定模型（训练时用基座，或临时切换其他 checkpoint）
        """
        if model_path:
            # 显式传入路径：训练阶段加载基座，或评估某个 checkpoint
            model_id = _resolve_model_path(model_path)
            base_path, _ = get_classifier_paths()
            # 若路径等于基座路径，标记为未微调（便于日志区分）
            self._is_finetuned = model_id != base_path
        else:
            # 生产默认：加载已微调完成的二分类模型
            _, model_id = get_classifier_paths()
            self._is_finetuned = True

        # 供 train() 复用，避免依赖 HF config._name_or_path（可能带回混用分隔符）
        self._model_id = model_id

        # pipeline device 约定：0 = 第一块 GPU；-1 = CPU
        device = 0 if torch.cuda.is_available() else -1

        self._pipeline = hf_pipeline(
            task="text-classification",
            model=model_id,
            device=device,
            top_k=None,          # 返回全部标签的概率，供 classify() 读取 P(general)
            truncation=True,     # 超长 Query 截断
            max_length=128,      # Query 通常很短，128 token 足够
            model_kwargs={"low_cpu_mem_usage": False},  # 避免 meta 张量 + .to(device) 冲突
        )
        logger.info("query_classifier.loaded", model_id=model_id, finetuned=self._is_finetuned)

    @classmethod
    def get_instance(cls) -> "QueryClassifier":
        """获取类级单例（首次调用时懒加载，后续复用同一实例）。"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ── 训练 ─────────────────────────────────────────────────

    def train(
        self,
        data_path: str,
        output_dir: str,
        epochs: int = 8,
        batch_size: int = 64,
        lr: float = 2e-5,
        max_length: int = 128,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ) -> None:
        """
        在当前已加载的基座模型上微调二分类头，训练完成后保存到 output_dir。

        训练流程
        --------
        JSONL 加载 → 分层切分 → Tokenize → Trainer 微调 → 测试集评估 → 保存

        Args:
            data_path:  训练数据路径（JSONL，每行 {"text": ..., "label": "general/specialized"}）
            output_dir: 微调模型保存目录（可直接用于 QueryClassifier(output_dir) 推理）
            epochs:     最大训练轮数（EarlyStopping 可能提前终止）
            batch_size: 训练批大小
            lr:         学习率（BERT 类模型微调常用 2e-5）
            max_length: Token 最大长度
            val_ratio:  验证集比例（用于 EarlyStopping 和选最优 checkpoint）
            test_ratio: 测试集比例（仅用于最终评估，不参与训练）
            seed:       随机种子（保证数据切分与训练可复现）
        """
        set_seed(seed)

        # ── Step 1：加载并切分数据 ──────────────────────────
        rows = self._load_jsonl(data_path)
        train_rows, val_rows, test_rows = self._stratified_split(
            rows, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
        )
        logger.info(
            "query_classifier.split",
            train=len(train_rows),
            val=len(val_rows),
            test=len(test_rows),
        )

        # ── Step 2：构建 Tokenizer 与分类模型 ─────────────────
        # 使用 __init__ 已规范化的绝对路径，保证训练与推理同一基座
        model_id = self._model_id
        output_dir = _resolve_model_path(output_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

        # num_labels=2：二分类；ignore_mismatched_sizes=True 允许替换随机初始化的分类头
        # （基座可能是预训练模型，原分类头维度与 2 类不匹配）
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            num_labels=2,
            label2id=LABEL2ID,
            id2label=ID2LABEL,
            ignore_mismatched_sizes=True,
        )

        # ── Step 3：构建 HuggingFace Dataset ──────────────────
        def to_dataset(rows_: list[dict]) -> Dataset:
            """将 {"text", "label"} 列表转为 Dataset，label 映射为整数 ID。"""
            return Dataset.from_dict({
                "text": [r["text"] for r in rows_],
                "label": [LABEL2ID[r["label"]] for r in rows_],
            })

        def tokenize(batch):
            """批量分词；truncation + max_length 防止超长样本 OOM。"""
            return tokenizer(batch["text"], truncation=True, max_length=max_length)

        # remove_columns=["text"]：分词后原始文本列不再需要，只保留 input_ids 等
        train_ds = to_dataset(train_rows).map(tokenize, batched=True, remove_columns=["text"])
        val_ds = to_dataset(val_rows).map(tokenize, batched=True, remove_columns=["text"])
        test_ds = to_dataset(test_rows).map(tokenize, batched=True, remove_columns=["text"])

        # ── Step 4：定义评估指标 ──────────────────────────────
        def compute_metrics(eval_pred):
            """
            Trainer 回调：计算 accuracy 与 macro F1。

            选用 macro F1 作为选模指标，避免类别不平衡时 accuracy 虚高。
            """
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            acc = accuracy_score(labels, preds)
            _, _, f1, _ = precision_recall_fscore_support(
                labels, preds, average="macro", zero_division=0
            )
            return {"accuracy": float(acc), "f1_macro": float(f1)}

        # ── Step 5：配置 TrainingArguments ────────────────────
        use_cuda = torch.cuda.is_available()
        # checkpoint 存于 output_dir/_checkpoints，与最终导出目录分离
        checkpoint_dir = str(Path(output_dir) / "_checkpoints")

        # ── 计算 warmup_steps：前 10% 步数线性 warmup，稳定训练初期 ──
        # 单 epoch 步数 = ceil(样本数 / per_device_train_batch_size / gradient_accumulation_steps)
        gradient_accumulation_steps = 1
        steps_per_epoch = math.ceil(
            len(train_ds) / batch_size / gradient_accumulation_steps
        )
        total_steps = max(1, steps_per_epoch * epochs)
        warmup_steps = int(total_steps * 0.1)

        train_args = TrainingArguments(
            output_dir=checkpoint_dir,
            eval_strategy="epoch",           # 每 epoch 在验证集上评估
            save_strategy="epoch",           # 每 epoch 保存 checkpoint
            load_best_model_at_end=True,     # 训练结束自动加载验证集最优模型
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,  # 评估无反向传播，可加大 batch
            learning_rate=lr,
            warmup_steps=warmup_steps,       # 代替已移除的 warmup_ratio
            weight_decay=0.01,               # L2 正则，减轻过拟合
            save_total_limit=1,              # 只保留最新 1 个 checkpoint，节省磁盘
            logging_steps=20,
            fp16=use_cuda,                   # GPU 上启用混合精度加速
            report_to="none",                # 不上报 wandb/tensorboard
            seed=seed,
        )

        trainer = Trainer(
            model=model,
            args=train_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            # DataCollatorWithPadding：同一 batch 内按最长样本动态 padding
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics,
            # patience=2：连续 2 个 epoch 验证集 F1 无提升则早停
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        # ── Step 6：训练 + 测试集最终评估 ─────────────────────
        trainer.train()
        test_metrics = trainer.evaluate(test_ds)
        logger.info("query_classifier.test_metrics", **{
            k: round(v, 4) for k, v in test_metrics.items() if k.startswith("eval_")
        })

        # ── Step 7：导出模型与 tokenizer ────────────────────
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info("query_classifier.saved", output_dir=output_dir)
        print(f"\n✅ 微调完成，模型保存到：{output_dir}")
        print(f"   下次使用：QueryClassifier('{output_dir}')")

    # ── 私有工具方法 ─────────────────────────────────────────

    @staticmethod
    def _load_jsonl(path: str) -> list[dict]:
        """
        读取 JSONL 训练数据，逐行校验格式。

        每行必须包含非空 text 和合法 label（general / specialized）。
        空行跳过；格式错误抛出 ValueError 并标注行号。
        """
        rows: list[dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                obj = json.loads(line)
                text = (obj.get("text") or "").strip()
                label = obj.get("label")

                if not text:
                    raise ValueError(f"第 {line_no} 行 text 为空")
                if label not in LABEL2ID:
                    raise ValueError(f"第 {line_no} 行 label 非法: {label!r}")

                rows.append({"text": text, "label": label})

        if not rows:
            raise ValueError(f"训练数据为空：{path}")
        return rows

    @staticmethod
    def _stratified_split(
        rows: list[dict],
        val_ratio: float,
        test_ratio: float,
        seed: int,
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """
        按标签分层切分 train / val / test，保证各集合类别比例一致。

        切分策略
        --------
        1. 按 label 分桶（general / specialized 各自一组）
        2. 每个桶内独立 shuffle，再按比例切 test → val → train
        3. max(1, int(n * ratio)) 保证小样本时验证/测试集至少 1 条
        4. 最终 train 集整体 shuffle，避免 epoch 内类别扎堆

        Returns:
            (train_rows, val_rows, test_rows)
        """
        random.seed(seed)

        # 按标签分桶
        buckets: dict[str, list[dict]] = {}
        for row in rows:
            buckets.setdefault(row["label"], []).append(row)

        train_rows, val_rows, test_rows = [], [], []

        # 每个类别独立切分，保证 train/val/test 中 general:specialized 比例接近原始分布
        for _label, group in buckets.items():
            random.shuffle(group)
            n = len(group)

            n_test = max(1, int(n * test_ratio))
            n_val = max(1, int(n * val_ratio))

            test_rows.extend(group[:n_test])
            val_rows.extend(group[n_test : n_test + n_val])
            train_rows.extend(group[n_test + n_val :])

        random.shuffle(train_rows)
        return train_rows, val_rows, test_rows

    def classify(self, text: str) -> tuple[str, float]:
        """
        对用户 Query 做 general / specialized 二分类（生产推理入口）。

        Args:
            text: 用户原始问题（通常已由 classify_query_node 清洗联网指令等）

        Returns:
            (label, confidence)
            - label:      "general" 或 "specialized"
            - confidence: 对应标签的 softmax 概率 [0, 1]

        判定规则（保守策略）
        --------------------
            P(general) >= 0.85  →  ("general",     P(general))
            P(general) <  0.85  →  ("specialized", 1 - P(general))

        兜底：pipeline 返回意外标签格式时，保守返回 ("specialized", 0.5)，
        确保不会误跳过 RAG。
        """
        # pipeline 返回格式：[[{"label": "general", "score": 0.92}, {"label": "specialized", "score": 0.08}]]
        # 外层 list 对应 batch 维度（单条输入时取 [0]）
        raw_outputs: list[dict] = self._pipeline(text)[0]

        # 提取 P(general)；兼容 "general" 与 HuggingFace 默认的 "LABEL_0" 两种标签名
        general_score: Optional[float] = None
        for item in raw_outputs:
            lbl = item["label"].lower()
            if lbl in ("general", "label_0"):
                general_score = item["score"]
                break

        if general_score is None:
            # 模型输出格式异常：保守走 specialized，避免漏掉课程问题
            logger.warning(
                "query_classifier.unexpected_labels",
                labels=[x["label"] for x in raw_outputs],
            )
            return "specialized", 0.5

        # 高阈值判定：只有模型非常确信是 general 才跳过 RAG
        if general_score >= GENERAL_CONFIDENCE_THRESHOLD:
            label, confidence = "general", general_score
        else:
            # 未达阈值一律视为 specialized，置信度取 1 - P(general)
            label, confidence = "specialized", 1.0 - general_score

        logger.info(
            "query_classifier.result",
            text_preview=text[:50],
            label=label,
            confidence=round(confidence, 4),
        )
        return label, confidence

    def evaluate_cases(
        self,
        test_cases: list[tuple[str, str]],
    ) -> EvaluateResult:
        """
        对一组 (query, expected_label) 做批量推理评估。

        与 train() 中测试集评估的区别：
        - train() 的 evaluate 在 tokenized 数据上算 accuracy/F1（训练管线内部）
        - 本方法在原始文本上调用 classify()，模拟生产推理路径

        Args:
            test_cases: [(用户问题, 期望标签), ...]

        Returns:
            EvaluateResult，含汇总准确率及逐条 CaseResult
        """
        results: list[CaseResult] = []
        for text, expected in test_cases:
            # 走与生产环境相同的 classify() 路径（含 0.85 阈值判定）
            predicted, confidence = self.classify(text)
            results.append({
                "text": text,
                "expected": expected,
                "predicted": predicted,
                "confidence": confidence,
                "correct": predicted == expected,
            })

        correct = sum(1 for r in results if r["correct"])
        total = len(results)
        return {
            "correct": correct,
            "total": total,
            "accuracy": correct / total if total else 0.0,
            "results": results,
        }


# ── 独立训练 / 测试入口（供脚本或 CLI 调用）──────────────────
# 设计意图：将「训练」与「推理测试」解耦，便于 manual_tests 脚本分别调用，
# 避免每次验证推理都重新加载基座并跑完整 Trainer 流程。

def train_classifier(
    data_path: str | None = None,
    output_dir: str | None = None,
    epochs: int = 8,
    batch_size: int = 64,
) -> str:
    """
    从基座模型微调二分类器并保存（模块级训练入口）。

    流程概要
    --------
    1. 读取 config 中的基座 / 输出路径（可被参数覆盖）
    2. 以基座路径初始化 QueryClassifier（加载 MiniLM 预训练权重）
    3. 调用实例 train() 完成数据切分、Trainer 微调、测试集评估、模型导出

    Args:
        data_path:  训练 JSONL 路径；None 时使用 DEFAULT_TRAINING_DATA
        output_dir: 微调模型保存目录；None 时使用 settings.finetuned_classifier_path
        epochs:     最大训练轮数（EarlyStopping 可能提前终止）
        batch_size: 训练批大小

    Returns:
        微调模型保存目录的绝对路径（可直接传给 QueryClassifier(model_path=...)）
    """
    base_path, finetuned_path = get_classifier_paths()
    data_path = data_path or DEFAULT_TRAINING_DATA
    output_dir = output_dir or finetuned_path

    # TODO 须用基座模型初始化：train() 会替换分类头并在其上微调
    qc = QueryClassifier(model_path=base_path)
    qc.train(
        data_path=data_path,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
    )
    return output_dir


def test_classifier(
    test_cases: list[tuple[str, str]] | None = None,
    model_path: str | None = None,
    *,
    verbose: bool = True,
) -> EvaluateResult:
    """
    加载模型并对测试用例做推理评估（模块级测试入口）。

    流程概要
    --------
    1. 加载微调模型（model_path=None 时读 config 默认路径）
    2. 逐条调用 classify() 推理
    3. 可选打印对比表格（预期 vs 预测 vs 置信度）

    Args:
        test_cases:  (query, expected_label) 列表；None 时使用 DEFAULT_TEST_CASES
        model_path:  指定 checkpoint 路径；None 时加载生产微调模型
        verbose:     True 时打印逐条结果与汇总准确率

    Returns:
        EvaluateResult 结构化结果（便于脚本断言或进一步分析）
    """
    test_cases = test_cases or DEFAULT_TEST_CASES
    # model_path=None → __init__ 自动加载 finetuned_classifier_path
    qc = QueryClassifier(model_path=model_path)
    result = qc.evaluate_cases(test_cases)

    if verbose:
        # 对齐输出：Query 列宽 44，便于中文对齐阅读
        print(f"\n{'Query':<44} {'预期':<12} {'预测':<12} {'置信度'}")
        print("-" * 78)
        for item in result["results"]:
            mark = "✓" if item["correct"] else "✗"
            print(
                f"{item['text']:<44} {item['expected']:<12} "
                f"{item['predicted']:<12} {item['confidence']:.4f}  {mark}"
            )
        print(
            f"\n准确率：{result['correct']}/{result['total']} "
            f"({result['accuracy']:.1%})"
        )

    return result


# ── 模块级单例（供 agents/qa/nodes.py 调用）──────────────────

_classifier: Optional[QueryClassifier] = None

def get_query_classifier() -> QueryClassifier:
    """
    获取 QueryClassifier 模块级单例。

    QA Agent 的 classify_query_node 通过 run_in_executor 在线程池中调用
    classify()，避免同步 CPU/GPU 推理阻塞 asyncio 事件循环。
    """
    global _classifier
    if _classifier is None:
        _classifier = QueryClassifier.get_instance()
    return _classifier


if __name__ == "__main__":
    # 命令行入口：
    #   python -m backend.core.query_classifier          # 默认 test
    #   python -m backend.core.query_classifier train
    #   python -m backend.core.query_classifier test
    import argparse

    parser = argparse.ArgumentParser(description="Query 分类器：训练 / 推理测试")
    parser.add_argument(
        "action",
        nargs="?",
        choices=["train", "test"],
        default="test",
        help="train=微调模型，test=推理评估（默认）",
    )
    parser.add_argument(
        "--data",
        default=None,
        help=f"训练数据 JSONL 路径（默认 {DEFAULT_TRAINING_DATA}）",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="微调模型输出目录（默认读取 config.finetuned_classifier_path）",
    )
    parser.add_argument("--epochs", type=int, default=8, help="最大训练轮数")
    parser.add_argument("--batch-size", type=int, default=64, help="训练批大小")
    args = parser.parse_args()

    if args.action == "train":
        train_classifier(
            data_path=args.data,
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    else:
        # test 动作：加载微调模型，跑 DEFAULT_TEST_CASES 并打印对比表
        test_classifier()
