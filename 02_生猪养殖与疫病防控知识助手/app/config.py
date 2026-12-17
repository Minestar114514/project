import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
INDEX_DIR = DATA_DIR / "index"
SEDIMENT_DIR = DATA_DIR / "sediment"
REVIEW_DIR = DATA_DIR / "review"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

VECTORS_PATH = INDEX_DIR / "vectors.npy"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
MANIFEST_PATH = INDEX_DIR / "manifest.json"
REVIEW_RECORDS_PATH = REVIEW_DIR / "records.json"

for _d in (DOCS_DIR, INDEX_DIR, SEDIMENT_DIR, REVIEW_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MODEL_DIR = BASE_DIR.parent / "_weights" / "bge-m3-onnx-int8"
ONNX_MODEL_PATH = MODEL_DIR / "model_quantized.onnx"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"

EMBED_DIM = 1024
MAX_SEQ_LEN = 512
EMBED_BATCH_SIZE = 8

SIM_THRESHOLD = 0.5
MIN_KEYWORD_COVERAGE = 0.35
TOP_K = 5

MARKDOWN_PAGE_CHARS = 1800
MAX_CHUNK_CHARS = 620
MIN_CHUNK_CHARS = 60

DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
LLM_TIMEOUT_SECONDS = 20
SEARCH_TIMEOUT_SECONDS = 4
SEARCH_MAX_RESULTS = 3

SEDIMENT_TIE_EPSILON = 0.02

APP_TITLE = "生猪养殖与疫病防控知识助手"
APP_VERSION = "1.0.0"
