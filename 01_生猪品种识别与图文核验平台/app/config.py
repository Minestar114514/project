from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DIR = DATA_DIR / "samples"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"
STATIC_DIR = BASE_DIR / "static"
TEMPLATE_DIR = BASE_DIR / "templates"

WEIGHTS = BASE_DIR.parent / "_weights"
BERT_DIR = WEIGHTS / "bert-base-chinese"
YOLO_WEIGHTS = WEIGHTS / "yolo" / "yolov8n.pt"

EMBED_DIM = 768
MAX_LEN = 64

CLASSIFY_THRESHOLD = 0.55
CONSISTENCY_THRESHOLD = 0.45
RETRIEVAL_THRESHOLD = 0.35
RETRIEVAL_TOP_K = 5

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_UPLOAD_MB = 8

BREEDS = {
    "duroc": {
        "name": "杜洛克猪",
        "aliases": ["杜洛克", "红毛猪", "Duroc"],
        "traits": [
            "全身被毛红棕色",
            "体格粗壮结实",
            "肌肉发达背部宽",
            "耳中等大小略向前倾",
            "四肢粗壮有力",
            "成年体重较大",
        ],
    },
    "landrace": {
        "name": "长白猪",
        "aliases": ["长白", "兰德瑞斯", "Landrace"],
        "traits": [
            "全身被毛白色",
            "体躯特别修长",
            "头小鼻吻直长",
            "耳大向前下垂遮眼",
            "背腰平直",
            "后躯发达",
        ],
    },
    "large_white": {
        "name": "大白猪",
        "aliases": ["大白", "约克夏", "Yorkshire", "Large White"],
        "traits": [
            "全身被毛白色",
            "体格高大匀称",
            "耳大直立略向前",
            "中躯较长",
            "背线微弓",
            "四肢结实",
        ],
    },
    "berkshire": {
        "name": "巴克夏猪",
        "aliases": ["巴克夏", "Berkshire"],
        "traits": [
            "被毛黑色带六白特征",
            "头短额宽",
            "耳小直立稍前倾",
            "体躯短而深",
            "四肢短粗",
            "肉质优良",
        ],
    },
    "pietrain": {
        "name": "皮特兰猪",
        "aliases": ["皮特兰", "Pietrain"],
        "traits": [
            "被毛白色夹黑色斑点",
            "肌肉异常发达",
            "臀部丰满双肌明显",
            "体躯较短",
            "四肢稍细",
            "应激敏感",
        ],
    },
}

BREED_LABELS = list(BREEDS.keys())


def label_to_name(label):
    return BREEDS.get(label, {}).get("name", label)


def ensure_dirs():
    for d in (SAMPLE_DIR, UPLOAD_DIR, INDEX_DIR):
        d.mkdir(parents=True, exist_ok=True)
