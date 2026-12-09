import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.build_knowledge_base import load_document, split_documents

file_path = str((ROOT / "samples" / "sample1.pdf").resolve())
# file_path = str((ROOT / "samples" / "sample2.md").resolve())
docs = load_document(file_path)
results = split_documents(docs, file_path)
print(f"共 {len(results)} 个 chunk")
print(results[0])