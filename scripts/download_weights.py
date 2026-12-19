#!/usr/bin/env python3
"""一键下载 Release 权重、校验 SHA256、解压并检查环境。

仅使用 Python 标准库。校验值来自 GitHub Release v1.0.0 资产的 digest 字段
（2026-12-19 核对，见 MODEL_CARD.md）。校验不通过时报错退出且不解压；
已存在且校验通过的文件不会重复下载。

用法：
    python scripts/download_weights.py           # 下载 + 校验 + 解压 + 环境检查
    python scripts/download_weights.py --check   # 只做环境与已下载文件检查
    python scripts/download_weights.py --no-extract
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE_BASE = "https://github.com/gittopthe1/chinese-medical-ner/releases/download/v1.0.0"

ASSETS = [
    {
        "name": "CMeEE_neural_best.zip",
        "size": 385065269,
        "sha256": "c4add4f00417b0332f13dec06d49ac44f40d70d1c9dd52f50f9c0e36a2b328be",
        "extract_to": ROOT / "outputs",
        "expect": ROOT / "outputs" / "best" / "model.pt",
    },
    {
        "name": "bge-small-zh-v1.5-release-v1.0.0.1.zip",
        "size": 56018622,
        "sha256": "24ebfd2c21e7b40fbf5f6e08597edadb22f3f775a6d815d8a47cac00673a97cb",
        "extract_to": ROOT,
        "expect": ROOT / "models" / "bge-small-zh-v1.5",
    },
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, asset: dict) -> bool:
    if not path.exists():
        print(f"[缺失] {path.name}")
        return False
    size = path.stat().st_size
    if size != asset["size"]:
        print(f"[大小不符] {path.name}: {size} != {asset['size']}")
        return False
    actual = sha256_of(path)
    if actual != asset["sha256"]:
        print(f"[SHA256 不符] {path.name}: {actual} != {asset['sha256']}")
        return False
    print(f"[校验通过] {path.name} ({size} bytes)")
    return True


def download(asset: dict, dest: Path) -> None:
    url = f"{RELEASE_BASE}/{asset['name']}"
    print(f"[下载] {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as fh:  # noqa: S310 - 固定 GitHub Release 地址
        total = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
            print(f"\r  {total / 1e6:.1f} / {asset['size'] / 1e6:.1f} MB", end="")
    print()
    tmp.replace(dest)


def safe_extract(zip_path: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            dest = (root / member.filename).resolve()
            if root != dest and root not in dest.parents:
                raise ValueError(f"压缩包内路径越界，拒绝解压: {member.filename}")
        zf.extractall(root)
    print(f"[解压完成] {zip_path.name} -> {target}")


def check_environment() -> bool:
    ok = True
    print(f"Python {platform.python_version()} ({sys.executable})")
    if sys.version_info < (3, 11):
        print("[环境] 需要 Python >= 3.11")
        ok = False
    for module in ("torch", "transformers", "fastapi", "gradio"):
        try:
            __import__(module)
            print(f"[环境] {module} 已安装")
        except ImportError:
            print(f"[环境] {module} 未安装（pip install -r requirements.txt）")
            ok = False
    for asset in ASSETS:
        expect = asset["expect"]
        state = "存在" if expect.exists() else "不存在"
        print(f"[权重] {expect.relative_to(ROOT)} {state}")
        ok = ok and expect.exists()
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只检查环境与已下载文件，不下载")
    parser.add_argument("--no-extract", action="store_true", help="下载并校验后不解压")
    args = parser.parse_args()

    if args.check:
        for asset in ASSETS:
            verify(ROOT / asset["name"], asset)
        return 0 if check_environment() else 1

    for asset in ASSETS:
        dest = ROOT / asset["name"]
        if not verify(dest, asset):
            download(asset, dest)
            if not verify(dest, asset):
                print("校验失败：文件可能损坏或被篡改，已保留原文件且未解压。请删除后重试。")
                return 1
        if not args.no_extract:
            safe_extract(dest, asset["extract_to"])

    return 0 if check_environment() else 1


if __name__ == "__main__":
    raise SystemExit(main())
