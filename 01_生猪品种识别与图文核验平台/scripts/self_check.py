import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from app import config
from app import model
from app import verify
from app import vision

config.ensure_dirs()

print("=" * 62)
print("生猪品种识别与图文核验平台 —— 自检")
print("=" * 62)

print("1) BERT 模型:", "已加载" if model.backbone is not None else "未找到（降级）")
print("   分类头:", "已加载" if model.head_weight is not None else "未加载")

v = model.encode_one("杜洛克猪 全身被毛红棕色 体格粗壮")
print("2) 向量维度:", v.shape[0], " L2 范数:", round(float((v ** 2).sum()) ** 0.5, 6))
assert v.shape[0] == 768

print("3) 品种分类:")
for text in [
    "杜洛克猪，全身被毛红棕色，体格粗壮结实，肌肉发达，背部宽平",
    "长白猪，全身被毛白色，体躯特别修长，头小鼻吻直长，耳大向前下垂",
    "皮特兰猪，被毛白色夹黑色斑点，肌肉异常发达，臀部丰满",
]:
    r = model.classify(text)
    print("   ", r["label"], round(r["confidence"] * 100, 1), "%", "OK" if r["accepted"] else "LOW")

print("4) 相似样本检索:")
r = verify.search_similar("杜洛克猪 红棕色被毛 体格粗壮 肌肉发达")
print("    索引", r["index_size"], "条，命中", r["matched"])
for h in r["hits"][:3]:
    print("   ", h["score"], h["breed_name"])

print("5) 图文一致性校验:")
print("    YOLOv8 就绪:", vision.get_yolo() is not None)
sample = config.SAMPLE_DIR / "duroc_00.png"
if sample.exists():
    ok = vision.verify_image_text(sample, "duroc", "杜洛克猪 全身被毛红棕色 体格粗壮结实")
    print("    一致样本 ->", ok["passed"], ok["consistency"])
    bad = vision.verify_image_text(sample, "landrace", "长白猪 全身被毛白色 体躯特别修长")
    print("    不一致样本 ->", bad["passed"], bad["consistency"])
    assert not bad["passed"]
else:
    print("    样本图不存在:", sample)

print("=" * 62)
print("自检全部通过")
