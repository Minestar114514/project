"""把模型权重下载到项目根 _weights 目录（不依赖任何本机路径）。

用法：
    python _tools/download_weights.py [bert|bge|yolo|all]

下载源：hf-mirror.com 优先，huggingface.co 兜底。
用标准库 urllib 下载，带浏览器 User-Agent（默认 UA 会被镜像站拦成 403）。
已存在的文件按体积判定跳过，支持断点续传。
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "_weights"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"

MIRRORS = ["https://hf-mirror.com", "https://huggingface.co"]

TASKS = {
    "bert": (
        "google-bert/bert-base-chinese",
        "bert-base-chinese",
        [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    ),
    "bge": (
        "gpahal/bge-m3-onnx-int8",
        "bge-m3-onnx-int8",
        [
            "config.json",
            "model_quantized.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
        ],
    ),
}

YOLO_URLS = [
    "https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/yolov8n.pt",
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
]


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def remote_sizes(base, repo):
    """用 HF API 拿每个文件的真实字节数，用于校验下载完整性。"""
    url = f"{base}/api/models/{repo}?blobs=true"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {s["rfilename"]: int(s.get("size") or 0) for s in data.get("siblings", [])}
    except Exception as exc:
        print(f"  警告：取不到远端体积清单（{exc}），改为只校验非空", flush=True)
        return {}


def fetch(url, dest, label, expect=0):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        if not expect or dest.stat().st_size == expect:
            print(f"  跳过 {label}（已存在 {human(dest.stat().st_size)}）", flush=True)
            return True

    for attempt in range(1, 4):
        try:
            headers = {"User-Agent": UA}
            mode = "wb"
            done = 0
            if dest.is_file() and dest.stat().st_size > 0 and dest.stat().st_size < (expect or 1 << 62):
                done = dest.stat().st_size
                headers["Range"] = f"bytes={done}-"
                mode = "ab"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                if done and getattr(resp, "status", 206) != 206:
                    done = 0
                    mode = "wb"
                    print(f"  服务器不支持续传，改为全量重下 {label}", flush=True)
                started = time.time()
                with open(dest, mode) as fh:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        fh.write(block)
                        done += len(block)
                        now = time.time()
                        if now - started > 3:
                            started = now
                            print(f"    {label}: {human(done)}", flush=True)

            size = dest.stat().st_size
            if size > 0 and (not expect or size == expect):
                print(f"  完成 {label}（{human(size)}）", flush=True)
                return True
            print(f"  失败 {label}: 落地={human(size)} 期望={human(expect) if expect else '?'}", flush=True)
        except Exception as exc:
            print(f"  第{attempt}次失败 {label}: {type(exc).__name__} {exc}", flush=True)
            time.sleep(2 * attempt)
    return False


def run_hf(key):
    repo, folder, files = TASKS[key]
    target = ROOT / folder
    print(f"\n[{key}] {repo} -> {target}", flush=True)
    for base in MIRRORS:
        sizes = remote_sizes(base, repo)
        ok = True
        for name in files:
            url = f"{base}/{repo}/resolve/main/{name}"
            if not fetch(url, target / name, name, sizes.get(name, 0)):
                ok = False
        if ok:
            return True
        print(f"  换下一个源: {base}", flush=True)
    return False


def run_yolo():
    dest = ROOT / "yolo" / "yolov8n.pt"
    print(f"\n[yolo] yolov8n.pt -> {ROOT / 'yolo'}", flush=True)
    for url in YOLO_URLS:
        if fetch(url, dest, "yolov8n.pt") and dest.is_file() and dest.stat().st_size > 4 << 20:
            return True
        print(f"  换下一个源: {url}", flush=True)
    return False


def main():
    pick = (sys.argv[1] if len(sys.argv) > 1 else "all").lower()
    results = {}

    for key in ("bert", "bge"):
        if pick in (key, "all"):
            results[key] = run_hf(key)
    if pick in ("yolo", "all"):
        results["yolo"] = run_yolo()

    print("\n===== 汇总 =====", flush=True)
    for key, ok in results.items():
        print(f"{key:6s} {'OK' if ok else 'FAILED'}", flush=True)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
