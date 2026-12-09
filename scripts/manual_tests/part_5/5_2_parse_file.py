# scripts/manual_tests/5_2_test_parse_file.py
# 测试 load_document：按文件类型加载 PDF / Markdown 等文档
#
# 运行（项目根目录）：
#   python scripts/manual_tests/5_2_test_parse_file.py

import sys
from pathlib import Path

# 定位项目根目录（part_5 → manual_tests → scripts → 根目录）
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 确保能 import scripts 目录

from scripts.build_knowledge_base import load_document

# TODO ── 测试 1：加载 PDF ──────────────────────────────────────────
print("=== 测试 PDF 加载 ===")

# 使用 Path 拼接并 resolve 为绝对路径，避免相对路径随工作目录变化
# PDF_PATH = (ROOT / "samples" / "sample2.md").resolve()
PDF_PATH = (ROOT / "samples" / "sample1.pdf").resolve()

# load_document 根据扩展名选择对应 Loader（PDF → PyPDFLoader）
pdf_docs = load_document(str(PDF_PATH))

# 打印部分加载结果，便于快速确认内容是否正确
PREVIEW_PAGES = 2      # 预览前几页
PREVIEW_CHARS = 300    # 每页最多打印多少字符

print(f"\n共加载 {len(pdf_docs)} 页")
for i, doc in enumerate(pdf_docs[:PREVIEW_PAGES]):
    page_num = doc.metadata.get("page", i) + 1
    content = doc.page_content.strip()
    preview = content[:PREVIEW_CHARS]
    if len(content) > PREVIEW_CHARS:
        preview += "..."
    print(f"\n--- 第 {page_num} 页（{len(content)} 字符）---")
    print(f"metadata: {doc.metadata}")
    print(preview or "(本页无文本，可能是扫描页或图片页)")

if len(pdf_docs) > PREVIEW_PAGES:
    print(f"\n... 其余 {len(pdf_docs) - PREVIEW_PAGES} 页未展示")

