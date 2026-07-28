# 逐字稿工具的安裝腳本（Windows PowerShell）。
#
#   powershell -ExecutionPolicy Bypass -File _tools\transcribe\install.ps1
#
# 會建立虛擬環境、裝好套件、下載語者分離模型，最後跑一次真實音檔驗證整條流程。
# macOS / Linux 請改用同目錄的 install.sh。

$ErrorActionPreference = "Stop"

$ToolDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoDir = Split-Path -Parent (Split-Path -Parent $ToolDir)
$VenvDir = Join-Path $ToolDir ".venv"

function Say($msg) { Write-Host "`n$msg" -ForegroundColor White }
function Fail($msg) { Write-Host "`n✗ $msg" -ForegroundColor Red; exit 1 }

# --- 1. 找一個夠新的 Python ----------------------------------------------
Say "[1/5] 檢查 Python"

$Python = $null
foreach ($candidate in @("python", "python3", "py")) {
    $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
    if (-not $cmd) { continue }
    & $candidate -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) { $Python = $candidate; break }
}

if (-not $Python) {
    Fail "找不到 Python 3.9 以上。請先從 https://www.python.org/downloads/ 安裝（安裝時記得勾選 Add Python to PATH）後重跑。"
}
Write-Host "  使用 $(& $Python --version)"

# --- 2. 虛擬環境 ----------------------------------------------------------
Say "[2/5] 建立虛擬環境"
if (Test-Path $VenvDir) {
    Write-Host "  已存在，沿用：$VenvDir"
} else {
    & $Python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { Fail "建立虛擬環境失敗。" }
    Write-Host "  已建立：$VenvDir"
}
$VPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VPy)) { Fail "找不到 $VPy，虛擬環境可能沒建好。" }

# --- 3. 套件 --------------------------------------------------------------
Say "[3/5] 安裝套件（第一次約需數分鐘）"
& $VPy -m pip install --quiet --upgrade pip
& $VPy -m pip install --quiet -r (Join-Path $ToolDir "requirements.txt")
if ($LASTEXITCODE -ne 0) { Fail "套件安裝失敗，請把上面的錯誤訊息貼給我。" }
Write-Host "  完成"

# --- 4. 語者分離模型 ------------------------------------------------------
Say "[4/5] 下載語者分離模型（約 33 MB）"
& $VPy (Join-Path $ToolDir "download_models.py")
if ($LASTEXITCODE -ne 0) { Fail "模型下載失敗，請確認網路連線後重跑。" }

# --- 5. 實跑驗證 ----------------------------------------------------------
Say "[5/5] 用內建音檔實跑驗證（會另外下載 Whisper 權重約 250 MB）"
$Sample = Join-Path $RepoDir "images\ForwardTacotron_TTS.wav"
if (-not (Test-Path $Sample)) {
    Write-Host "  找不到測試音檔 $Sample，略過驗證。"
} else {
    $Out = Join-Path $ToolDir ".install-check"
    if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
    & $VPy (Join-Path $ToolDir "transcribe.py") $Sample --outdir $Out
    if ($LASTEXITCODE -ne 0) { Fail "驗證失敗，請把上面的錯誤訊息貼給我。" }
    Write-Host "`n  辨識結果："
    Get-Content (Join-Path $Out "ForwardTacotron_TTS.txt") | ForEach-Object { Write-Host "    $_" }
    Remove-Item -Recurse -Force $Out
}

Write-Host "`n✓ 安裝完成" -ForegroundColor Green
Write-Host @"

接下來這樣用（每次開新終端機都要先啟用虛擬環境）：

    $VenvDir\Scripts\Activate.ps1

    # 轉逐字稿，兩位說話者
    python "$ToolDir\transcribe.py" 你的檔案.mp4 --speakers 2

    # 中文演講
    python "$ToolDir\transcribe.py" 你的檔案.m4a --language zh --zh-convert s2twp

    # 翻成中文字幕
    python "$ToolDir\translate_srt.py" transcripts\你的檔案.json

產出會放在你當下所在目錄的 transcripts\ 底下。
完整說明：$ToolDir\README.md
"@
