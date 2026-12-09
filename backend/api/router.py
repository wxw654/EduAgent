# backend/api/router.py
# API 路由总入口

import importlib
import sys

from fastapi import APIRouter

api_router = APIRouter()                              # 总路由

# 本地 HF / datasets / pandas 安装损坏时，个别 Agent 模块会在 import 阶段炸掉。
# 按模块单独挂载：认证和面试仍可启动，供 part_7 可视化页使用。
_SUB_ROUTERS = (
    ("auth",          "/auth",      ["认证"],     True),
    ("unified_chat",  "/chat",      ["AI助手"],   False),
    ("qa",            "/qa",        ["智能问答"], False),
    ("exam",          "/exam",      ["试卷批改"], False),
    ("resume",        "/resume",    ["简历审查"], False),
    ("interview",     "/interview", ["模拟面试"], False),
)

for _name, _prefix, _tags, _required in _SUB_ROUTERS:
    try:
        _mod = importlib.import_module(f"backend.api.v1.{_name}")
        api_router.include_router(_mod.router, prefix=_prefix, tags=_tags)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[router] 跳过 {_prefix}（backend.api.v1.{_name} 导入失败: {exc}）",
            file=sys.stderr,
        )
        if _required:
            raise
