"""Query 分类器手动测试：微调训练 / 推理评估（可独立运行）。

本脚本是对 backend.core.query_classifier 中 train_classifier / test_classifier
的封装演示，将「训练」与「推理测试」拆成两个独立步骤，便于按需执行：

  - 首次部署：先 train 生成微调模型，再 test 验证效果
  - 日常调试：模型已存在时，仅跑 test 即可（默认行为）
  - 完整回归：all 先训练后立即测试，确认新 checkpoint 可用

运行（项目根目录）：
    python scripts/manual_tests/5_8_test_query_classifier.py train   # 仅训练
    python scripts/manual_tests/5_8_test_query_classifier.py test    # 仅推理测试
    python scripts/manual_tests/5_8_test_query_classifier.py all     # 训练 + 测试
    python scripts/manual_tests/5_8_test_query_classifier.py         # 默认仅推理测试
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── 路径与环境初始化 ──────────────────────────────────────────
# manual_tests 位于 scripts/manual_tests/part_5/，向上三级即为项目根目录
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

# 加载本地环境变量（如 CUDA、模型路径覆盖等）
load_dotenv(ROOT / ".env.local")

from backend.core.query_classifier import (
    DEFAULT_TEST_CASES,
    test_classifier,
    train_classifier,
)


def run_train(epochs: int = 8, batch_size: int = 64) -> str:
    """
    步骤一：从基座 MiniLM 微调二分类模型。

    内部调用 train_classifier()，会自动：
      1. 读取 config 中的基座模型路径（all-MiniLM-L6-v2）
      2. 加载 backend/core/data/training_data.jsonl
      3. 分层切分 train/val/test，Trainer 微调并 EarlyStopping
      4. 导出到 config.finetuned_classifier_path

    Args:
        epochs:     最大训练轮数
        batch_size: 训练批大小

    Returns:
        微调模型保存目录的绝对路径
    """
    print("=" * 60)
    print("步骤一：微调 Query 分类器")
    print("=" * 60)

    output_dir = train_classifier(epochs=epochs, batch_size=batch_size)
    print(f"  模型已保存：{output_dir}")
    print("  ✓ 训练完成\n")
    return output_dir


def run_test() -> None:
    """
    步骤二：加载微调模型，对预设用例做推理评估。

    使用 DEFAULT_TEST_CASES 中的 5 条样例：
      - 2 条 general（通用编程问题，预期跳过 RAG）
      - 3 条 specialized（课程专属问题，预期走知识库）

    输出格式：Query | 预期 | 预测 | 置信度 | ✓/✗
    """
    print("=" * 60)
    print("步骤二：推理评估")
    print("=" * 60)

    # verbose=True 时 test_classifier 会打印逐条对比表
    result = test_classifier(test_cases=DEFAULT_TEST_CASES)
    assert result["total"] > 0, "测试用例不应为空"
    print("  ✓ 推理测试完成\n")


def main() -> None:
    """
    CLI 入口：根据 action 参数决定执行训练、测试或两者。

    action 可选值：
      - train：仅微调（耗时较长，首次或更新训练数据时执行）
      - test：  仅推理（默认，模型已存在时使用）
      - all：   先训练再测试（完整回归流程）
    """
    parser = argparse.ArgumentParser(description="Query 分类器手动测试")
    parser.add_argument(
        "action",
        nargs="?",
        choices=["train", "test", "all"],
        default="test",
        help="train=仅训练，test=仅推理（默认），all=训练后推理",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="训练最大轮数（仅 train / all 时生效）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="训练批大小（仅 train / all 时生效）",
    )
    args = parser.parse_args()

    # 训练与测试互不依赖，可按需单独或串联执行
    if args.action in ("train", "all"):
        run_train(epochs=args.epochs, batch_size=args.batch_size)

    if args.action in ("test", "all"):
        run_test()

if __name__ == "__main__":
    main()
