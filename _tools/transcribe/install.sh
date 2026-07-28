#!/usr/bin/env bash
# 逐字稿工具的安裝腳本（macOS / Linux）。
#
#   bash _tools/transcribe/install.sh
#
# 會建立虛擬環境、裝好套件、下載語者分離模型，最後跑一次真實音檔驗證整條流程。
# Windows 請改用同目錄的 install.ps1。

set -euo pipefail

TOOL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$TOOL_DIR/../.." && pwd)"
VENV_DIR="$TOOL_DIR/.venv"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
fail() { printf '\n\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

# --- 1. 找一個夠新的 Python ----------------------------------------------
say "[1/5] 檢查 Python"

PYTHON=""
for candidate in python3 python; do
    command -v "$candidate" >/dev/null 2>&1 || continue
    if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' 2>/dev/null; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    fail "找不到 Python 3.9 以上。請先安裝 Python（https://www.python.org/downloads/）後重跑。"
fi
echo "  使用 $($PYTHON --version) ($(command -v "$PYTHON"))"

# --- 2. 虛擬環境 ----------------------------------------------------------
say "[2/5] 建立虛擬環境"
if [ -d "$VENV_DIR" ]; then
    echo "  已存在，沿用：$VENV_DIR"
else
    "$PYTHON" -m venv "$VENV_DIR" || fail "建立虛擬環境失敗。Debian/Ubuntu 可能需要先安裝 python3-venv。"
    echo "  已建立：$VENV_DIR"
fi
VPY="$VENV_DIR/bin/python"

# --- 3. 套件 --------------------------------------------------------------
say "[3/5] 安裝套件（第一次約需數分鐘）"
"$VPY" -m pip install --quiet --upgrade pip
"$VPY" -m pip install --quiet -r "$TOOL_DIR/requirements.txt" || fail "套件安裝失敗，請把上面的錯誤訊息貼給我。"
echo "  完成"

# --- 4. 語者分離模型 ------------------------------------------------------
say "[4/5] 下載語者分離模型（約 33 MB）"
"$VPY" "$TOOL_DIR/download_models.py" || fail "模型下載失敗，請確認網路連線後重跑。"

# --- 5. 實跑驗證 ----------------------------------------------------------
say "[5/5] 用內建音檔實跑驗證（會另外下載 Whisper 權重約 250 MB）"
SAMPLE="$REPO_DIR/images/ForwardTacotron_TTS.wav"
if [ ! -f "$SAMPLE" ]; then
    echo "  找不到測試音檔 $SAMPLE，略過驗證。"
else
    OUT="$TOOL_DIR/.install-check"
    rm -rf "$OUT"
    "$VPY" "$TOOL_DIR/transcribe.py" "$SAMPLE" --outdir "$OUT" || fail "驗證失敗，請把上面的錯誤訊息貼給我。"
    echo
    echo "  辨識結果："
    sed 's/^/    /' "$OUT/ForwardTacotron_TTS.txt"
    rm -rf "$OUT"
fi

cat <<EOF

$(printf '\033[32m✓ 安裝完成\033[0m')

接下來這樣用（每次開新終端機都要先啟用虛擬環境）：

    source "$VENV_DIR/bin/activate"

    # 轉逐字稿，兩位說話者
    python "$TOOL_DIR/transcribe.py" 你的檔案.mp4 --speakers 2

    # 中文演講
    python "$TOOL_DIR/transcribe.py" 你的檔案.m4a --language zh --zh-convert s2twp

    # 翻成中文字幕
    python "$TOOL_DIR/translate_srt.py" transcripts/你的檔案.json

產出會放在你當下所在目錄的 transcripts/ 底下。
完整說明：$TOOL_DIR/README.md
EOF
