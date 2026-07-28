# 影音 → 逐字稿（含語者分離）

把本機影音檔或線上網址轉成逐字稿，輸出 **txt / srt / vtt / json** 四種格式，並以 **A / B / C** 標示不同說話者。可再翻成繁體中文，時間軸與語者標籤原封不動。

全程在本機 CPU 執行：

- **不需要 GPU**
- **不需要系統安裝 ffmpeg** — `faster-whisper` 走 PyAV，其 wheel 自帶 FFmpeg 函式庫，mp4 / mp3 / m4a / webm / wav / ogg 都能直接解碼
- **不需要 HuggingFace token** — 語者分離走 `sherpa-onnx`（ONNX Runtime，也不需要 torch）。對照組：`pyannote.audio` 官方權重是 gated model，未授權下載會回 401

## 系統需求

**Python 3.9 以上**，Windows / macOS / Linux 都可以。所有相依套件在這些平台都有現成的 wheel，`pip install` 不會觸發編譯：

| 平台 | sherpa-onnx | ctranslate2 | PyAV |
|---|---|---|---|
| Windows x64 | ✅ | ✅ | ✅ |
| macOS Apple Silicon | ✅ | ✅ | ✅ |
| macOS Intel | ✅ | ✅ | ✅ |
| Linux x64 | ✅ | ✅ | ✅ |

`faster-whisper`、`yt-dlp`、`opencc-python-reimplemented` 是純 Python，全平台通用。

磁碟空間約需 1 GB：`small` 模型權重約 250 MB、語者分離模型約 33 MB，其餘是套件本身。記憶體 4 GB 以上即可跑 `small`。

## 安裝

一行搞定，腳本會建虛擬環境、裝套件、下載模型，最後用內建音檔實跑一次驗證：

```bash
# macOS / Linux
bash _tools/transcribe/install.sh
```

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File _tools\transcribe\install.ps1
```

看到「✓ 安裝完成」和一段辨識出來的英文句子，就代表整條流程在你機器上是通的。

<details>
<summary>手動安裝</summary>

```bash
python -m venv _tools/transcribe/.venv
source _tools/transcribe/.venv/bin/activate     # Windows 是 .venv\Scripts\activate
pip install -r _tools/transcribe/requirements.txt
python _tools/transcribe/download_models.py
```
</details>

Whisper 權重會在第一次執行時自動下載到 `~/.cache/huggingface`；語者分離模型放在 `_tools/transcribe/models/`。兩者都已被 `.gitignore` 排除。

## 用法

```bash
# 本機檔案
python _tools/transcribe/transcribe.py lecture.mp4

# 指定語者人數（已知是對談就指定，比自動分群穩）
python _tools/transcribe/transcribe.py interview.mp3 --speakers 2

# 中文演講，轉成台灣用語的繁體
python _tools/transcribe/transcribe.py talk.m4a --language zh --zh-convert s2twp

# 線上網址
python _tools/transcribe/transcribe.py "https://example.com/podcast.mp3"

# 不做語者分離
python _tools/transcribe/transcribe.py lecture.mp4 --no-diarize
```

產出預設放在 `transcripts/`（可用 `--outdir` 改）。

### 輸出長什麼樣

`.txt` — 以發言輪次分段：

```
A: Three were to care for the remuda. Five were to move the stray herds
   from the crowds to good feed.

B: I immediately followed in these few steps since I had been joking with Linda.
```

`.srt` — 標準字幕，語者標在句首：

```
6
00:00:11,980 --> 00:00:15,900
[B] I immediately followed in these few
steps since I had been joking with Linda
```

`.vtt` 用 WebVTT 標準的 `<v B>text</v>` 語者標籤（播放器看得懂）。
`.json` 含每個詞的時間戳與語者，是翻譯步驟的輸入。

## 翻成中文

```bash
python _tools/transcribe/translate_srt.py transcripts/lecture.json
```

輸出 `.zh.srt` / `.zh.vtt` / `.zh.txt`，**序號與時間碼完全沿用原檔**，可直接掛回原影片。語者標籤由程式在翻譯後重新套上，不交給模型處理。

兩條路徑：

| 情況 | 行為 |
|---|---|
| 有 `ANTHROPIC_API_KEY`（且已 `pip install anthropic`） | 呼叫 Anthropic API 自動分批翻譯，段數對不上會自動縮小批次重試 |
| 沒有金鑰 | 輸出 `<name>.to-translate.json`，填好 `translations` 陣列後用 `--from-translated` 套回去 |

```bash
# 人工／其他工具翻譯完之後
python _tools/transcribe/translate_srt.py transcripts/lecture.json \
    --from-translated transcripts/lecture.to-translate.json
```

## 模型大小與速度

**無 GPU**，以下是實測（4 核 Intel Xeon 2.8GHz，23.5 秒音檔）。你自己的機器若核心數更多會更快，Apple Silicon 通常明顯快於這個數字：

| 階段 | 實測 | 換算 1 小時音檔 |
|---|---|---|
| 載入 Whisper `small` | 3.0 秒（僅第一次） | — |
| 語音辨識 `small` | 13.4 秒 | 約 34 分鐘 |
| 語者分離 | 3.2 秒 | 約 8 分鐘 |

換算欄是線性外推，短音檔的模型載入成本佔比較高，長檔實際會比外推值略好。`--model` 可選 `tiny` / `base` / `small`（預設）/ `medium` / `large-v3`；`medium` 權重約 770 MB、比 `small` 慢約 3 倍，`large-v3` 在純 CPU 上不建議用於長音檔。**上表只實測過 `small`**，其他尺寸未實測。

## 主要參數

| 參數 | 說明 |
|---|---|
| `--model` | Whisper 模型大小，預設 `small` |
| `--language` | 語言代碼如 `zh`、`en`；預設自動偵測 |
| `--speakers N` | 指定確切語者人數 |
| `--min-speakers` / `--max-speakers` | 自動分群時夾住人數範圍 |
| `--cluster-threshold` | 自動分群閾值，預設 `0.5`，越小分得越細 |
| `--no-diarize` | 關閉語者分離 |
| `--zh-convert s2twp` | 用 OpenCC 把簡體轉成台灣用語繁體（软件→軟體、内存→記憶體） |
| `--txt-timestamps` | 純文字逐字稿每段加上 `[HH:MM:SS]` |
| `--cookies FILE` | Netscape 格式 cookies，供 yt-dlp 下載需登入的網站 |
| `--outdir` | 輸出目錄，預設 `transcripts/` |
| `--threads` | CPU 執行緒數，預設 4 |

## 已知限制

- **語者分離是分群，不是身分辨識。** 標籤是 A / B / C，不會知道「A 是誰」；不同檔案之間的 `A` 也不保證是同一個人。
- **兩人同時說話、背景噪音大** 會降低準確度，這是這類模型的共同限制。
- **超長音檔**：語者分離需要把整段音訊載入記憶體做分群，時間與記憶體會隨長度上升。實測只到 23.5 秒，**長檔未實測**，一小時以上建議先切段。
- **YouTube 在本環境抓不到**：從資料中心 IP 存取會觸發「Sign in to confirm you're not a bot」，需要用 `--cookies` 帶入瀏覽器匯出的 cookies。一般直連的媒體網址（`.mp3` / `.mp4` / `.ogg` 等）可正常下載。

## 測試

```bash
cd _tools/transcribe && python test_transcribe.py
```

純邏輯測試，不需要模型權重也不需要音檔。主要守住兩件事：字幕排版不得掉字（切分、折行、加語者標籤後文字必須與原文逐字相同），以及語者標籤依首次發言順序映射（A 一定是最早開口的人）。
