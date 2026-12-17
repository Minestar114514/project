from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

PORT = int(os.getenv("PORT", "8010"))
ROOT = f"http://127.0.0.1:{PORT}"
PY = sys.executable

results: list[tuple[str, bool, str]] = []

def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    flag = "PASS" if ok else "FAIL"
    print(f"[{flag}] {name}" + (f" — {detail}" if detail else ""), flush=True)

def wait_ready(timeout: float = 180.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = httpx.get(f"{ROOT}/api/health", timeout=3.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.5)
    return False

def main() -> int:
    spawn = "--spawn" in sys.argv
    proc = None

    if spawn:
        print(f"启动服务 127.0.0.1:{PORT} ...", flush=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(BASE)
        proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
            cwd=str(BASE),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    try:
        if not wait_ready():
            print("服务未就绪，尝试读取启动日志：", flush=True)
            if proc and proc.stdout:
                print(proc.stdout.read()[-3000:], flush=True)
            return 1

        h = httpx.get(f"{ROOT}/api/health", timeout=10).json()
        check("GET /api/health", h.get("status") == "ok",
              f"index={h.get('index_size')} yolo={h.get('yolo_ready')}")

        b = httpx.get(f"{ROOT}/api/breeds", timeout=10).json()
        check("GET /api/breeds", b.get("count", 0) >= 5, f"{b.get('count')} 个品种")

        r = httpx.post(f"{ROOT}/api/classify", timeout=60,
                       json={"description": "杜洛克猪，全身被毛红棕色，体格粗壮结实，肌肉发达，背部宽平"})
        c = r.json()
        check("POST /api/classify", c.get("label") == "duroc",
              f"{c.get('breed_name')} conf={c.get('confidence')}")

        r = httpx.post(f"{ROOT}/api/retrieve", timeout=60,
                       json={"description": "长白猪 全身被毛白色 体躯修长", "top_k": 3})
        rt = r.json()
        check("POST /api/retrieve", rt.get("index_size", 0) > 0 and len(rt.get("hits", [])) > 0,
              f"top={rt['hits'][0]['score'] if rt.get('hits') else 'n/a'}")

        sample = BASE / "data" / "samples" / "duroc_00.png"
        if not sample.exists():
            check("POST /api/verify (正例)", False, f"样本图缺失 {sample}")
        else:
            with open(sample, "rb") as f:
                r = httpx.post(
                    f"{ROOT}/api/verify", timeout=120,
                    files={"file": ("duroc_00.png", f, "image/png")},
                    data={"description": "杜洛克猪，全身被毛红棕色，体格粗壮结实，肌肉发达，背部宽平"},
                )
            v = r.json()
            check("POST /api/verify (正例)",
                  r.status_code == 200 and v.get("stage") in ("classified", "need_retry"),
                  f"stage={v.get('stage')} consistency={v.get('consistency', {}).get('consistency')}")

            with open(sample, "rb") as f:
                r2 = httpx.post(
                    f"{ROOT}/api/verify", timeout=120,
                    files={"file": ("duroc_00.png", f, "image/png")},
                    data={"description": "长白猪，全身被毛白色，体躯特别修长，头小鼻吻直长"},
                )
            v2 = r2.json()
            rejected = v2.get("stage") == "rejected" or v2.get("passed") is False
            check("POST /api/verify (负例驳回)", rejected,
                  f"stage={v2.get('stage')} consistency={v2.get('consistency', {}).get('consistency')}")

        for path, keyword in [("/", "档案核验"), ("/breeds", "品种特征")]:
            r = httpx.get(f"{ROOT}{path}", timeout=20)
            check(f"GET {path} 页面渲染",
                  r.status_code == 200 and keyword in r.text,
                  f"{len(r.text)} bytes")

        r = httpx.get(f"{ROOT}/static/style.css", timeout=15)
        check("GET /static/style.css", r.status_code == 200, f"{len(r.text)} bytes")

        total = len(results)
        passed = sum(1 for _, ok, _ in results if ok)
        print("=" * 62)
        print(f"结果：{passed}/{total} 通过")
        print("=" * 62)
        return 0 if passed == total else 1
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

if __name__ == "__main__":
    raise SystemExit(main())
