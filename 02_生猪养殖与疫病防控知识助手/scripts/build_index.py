import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app import config
from app import kb

reset = "--reset" in sys.argv

if reset:
    for chunk in kb.chunks:
        if chunk.get("source") in {"web", "web_sediment"}:
            kb.remove_chunk(chunk["chunk_id"])

summary = kb.build(keep_web=not reset)
print("索引已写入：", config.VECTORS_PATH)
print("片段：", summary["chunk_count"], "文档：", summary["document_count"], "维度：", summary["embedding_dim"])
