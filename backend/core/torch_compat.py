"""PyTorch / transformers / accelerate 加载兼容补丁。

解决本项目本地模型（BGE-M3 / Reranker / MiniLM）在 Windows + CPU +
transformers 4.51 + accelerate 1.x 组合下的典型故障：

  NotImplementedError: Cannot copy out of meta tensor; no data!
  Please use torch.nn.Module.to_empty() instead of torch.nn.Module.to()

根因：
  accelerate 安装后，from_pretrained 默认 low_cpu_mem_usage=True，
  权重可能落在 meta 设备；FlagEmbedding / CrossEncoder / pipeline
  随后调用 model.to(device) 时无法从 meta 拷贝数据。

用法：
  在任何 from_pretrained / BGEM3FlagModel / CrossEncoder 之前：
      import backend.core.torch_compat  # noqa: F401
"""

from __future__ import annotations

import importlib.util
import os

# 尽早关闭 accelerate meta device（须在首次加载权重前）
os.environ.setdefault("ACCELERATE_USE_META_DEVICE", "0")

# transformers / torch 安装不完整时（缺 jinja2.compiler、numpy 内部模块等），
# 不能把整个 FastAPI 进程卡死。面试 / 云端 LLM 接口不依赖本地 HF 权重。
try:
    from transformers import PreTrainedModel
    from transformers.utils import import_utils as _tf_iu
except Exception as exc:  # noqa: BLE001 — 缺依赖时降级，不阻断应用启动
    import sys
    print(
        f"[torch_compat] 本地模型补丁未启用（{type(exc).__name__}: {exc}）。"
        "云端 LLM 接口仍可使用。",
        file=sys.stderr,
    )
    _PATCHED = True
else:
    # FlagEmbedding 1.3.x 依赖；transformers>=5 已移除该符号
    if not hasattr(_tf_iu, "is_torch_fx_available"):
        _tf_iu.is_torch_fx_available = (
            lambda: importlib.util.find_spec("torch.fx") is not None
        )

    # 模块级幂等标记（不要依赖 getattr(from_pretrained, ...)，bound method 读不到）
    _PATCHED = False

    if not _PATCHED:
        _orig_from_pretrained = PreTrainedModel.from_pretrained.__func__

        @classmethod
        def _from_pretrained_compat(cls, *args, **kwargs):
            # FlagEmbedding 1.4 传 dtype=；部分 transformers 只认 torch_dtype
            if "dtype" in kwargs and "torch_dtype" not in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
            elif "dtype" in kwargs:
                kwargs.pop("dtype")

            # 强制真实张量分配，禁止 meta 懒加载（与 CrossEncoder.model.to 兼容）
            kwargs.setdefault("low_cpu_mem_usage", False)

            return _orig_from_pretrained(cls, *args, **kwargs)

        PreTrainedModel.from_pretrained = _from_pretrained_compat
        _PATCHED = True
