#!/usr/bin/env python3
"""下載語者分離所需的模型權重。

兩個模型都可以匿名下載，不需要 HuggingFace token，也不需要接受任何授權條款
（對照組：pyannote.audio 官方權重是 gated model，未授權下載會回 401）。

    python download_models.py

模型會放在本目錄的 models/ 底下，已被 .gitignore 排除。transcribe.py 找不到
模型時也會提示執行本腳本。
"""

from __future__ import annotations

import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"

SEGMENTATION_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
SEGMENTATION_TARGET = MODELS_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"

EMBEDDING_URL = (
    "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/"
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
EMBEDDING_TARGET = MODELS_DIR / "campplus.onnx"

# ONNX 檔案的 magic bytes，用來擋掉「下載到 HTML 錯誤頁」這種常見失敗。
ONNX_MAGIC = b"\x08"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"下載 {url}", file=sys.stderr)
    with urllib.request.urlopen(url) as resp, dest.open("wb") as fh:  # noqa: S310
        shutil.copyfileobj(resp, fh)
    if dest.stat().st_size == 0:
        dest.unlink()
        raise RuntimeError(f"下載到空檔案：{url}")


def _assert_safe_members(tar: tarfile.TarFile) -> None:
    """舊版 Python 沒有 extractall(filter=...) 時，自己擋掉會寫到目錄外的成員。"""
    for member in tar.getmembers():
        target = (MODELS_DIR / member.name).resolve()
        if not str(target).startswith(str(MODELS_DIR.resolve())):
            raise RuntimeError(f"壓縮檔內含可疑路徑，已中止解壓：{member.name}")
        if member.issym() or member.islnk():
            raise RuntimeError(f"壓縮檔內含連結檔，已中止解壓：{member.name}")


def _verify_onnx(path: Path) -> None:
    if not path.exists() or path.stat().st_size < 1024:
        raise RuntimeError(f"{path} 不存在或太小，下載可能失敗")
    with path.open("rb") as fh:
        if not fh.read(1).startswith(ONNX_MAGIC):
            raise RuntimeError(f"{path} 看起來不是 ONNX 檔（可能下載到錯誤頁面），請刪除後重試")


def fetch_segmentation() -> None:
    if SEGMENTATION_TARGET.exists():
        print(f"已存在，略過：{SEGMENTATION_TARGET}", file=sys.stderr)
        return
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "segmentation.tar.bz2"
        _download(SEGMENTATION_URL, archive)
        with tarfile.open(archive, "r:bz2") as tar:
            # filter="data" 擋掉壓縮檔裡的絕對路徑與 ../ 逃逸，
            # 但這個參數是 Python 3.11.4 才加的，舊版要退回不帶參數的呼叫。
            try:
                tar.extractall(MODELS_DIR, filter="data")
            except TypeError:
                _assert_safe_members(tar)
                tar.extractall(MODELS_DIR)
    _verify_onnx(SEGMENTATION_TARGET)
    print(f"✓ {SEGMENTATION_TARGET}", file=sys.stderr)


def fetch_embedding() -> None:
    if EMBEDDING_TARGET.exists():
        print(f"已存在，略過：{EMBEDDING_TARGET}", file=sys.stderr)
        return
    _download(EMBEDDING_URL, EMBEDDING_TARGET)
    _verify_onnx(EMBEDDING_TARGET)
    print(f"✓ {EMBEDDING_TARGET}", file=sys.stderr)


def main() -> int:
    try:
        fetch_segmentation()
        fetch_embedding()
    except Exception as exc:  # noqa: BLE001
        print(f"✗ 模型下載失敗：{exc}", file=sys.stderr)
        return 1
    print("語者分離模型就緒。", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
