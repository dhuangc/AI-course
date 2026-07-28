#!/usr/bin/env python3
"""影音 → 逐字稿（含語者分離）。

把本機影音檔或線上網址轉成逐字稿，輸出 .txt / .srt / .vtt / .json 四種格式，
並以 A / B / C 標示不同說話者。

全程在本機 CPU 執行，不需要 GPU、不需要系統 ffmpeg、不需要 HuggingFace token。

    python transcribe.py lecture.mp4
    python transcribe.py interview.mp3 --speakers 2 --language zh --zh-convert s2twp
    python transcribe.py "https://www.youtube.com/watch?v=..." --model medium

詳見 README.md。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"
SEGMENTATION_MODEL = MODELS_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
EMBEDDING_MODEL = MODELS_DIR / "campplus.onnx"

SAMPLE_RATE = 16000

USER_AGENT = "Mozilla/5.0 (compatible; transcribe.py/1.0; +https://github.com/dhuangc/AI-course)"

# 字幕排版：單行寬度上限（半形字元數，CJK 一字算 2），每段最多 2 行、最長 7 秒。
SUBTITLE_LINE_WIDTH = 42
SUBTITLE_MAX_LINES = 2
SUBTITLE_MAX_DURATION = 7.0

# 句末標點：字幕與段落在這些字元後優先斷開。
SENTENCE_ENDINGS = "。！？!?…."

# 短於此長度且前後語者相同的碎片會被併回鄰段，避免標籤跳動。
MIN_TURN_DURATION = 0.3


# --------------------------------------------------------------------------
# 資料結構
# --------------------------------------------------------------------------


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass
class Turn:
    """一段連續、同一語者的發言。"""

    start: float
    end: float
    speaker: str | None
    words: list[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(w.text for w in self.words).strip()


# --------------------------------------------------------------------------
# 來源解析
# --------------------------------------------------------------------------


def resolve_source(source: str, workdir: Path, cookies: str | None = None) -> Path:
    """把來源（本機路徑或網址）解析成本機檔案路徑。"""
    if not source.startswith(("http://", "https://")):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"找不到檔案：{source}")
        return path

    workdir.mkdir(parents=True, exist_ok=True)
    downloaded = _download_with_ytdlp(source, workdir, cookies)
    if downloaded is not None:
        return downloaded
    return _download_direct(source, workdir)


def _download_with_ytdlp(url: str, workdir: Path, cookies: str | None) -> Path | None:
    """用 yt-dlp 抓最佳音軌。

    刻意不使用 --extract-audio：那會觸發需要系統 ffmpeg 的後處理。
    直接留下 m4a / webm / opus 原始串流，交給 PyAV 解碼即可。
    """
    try:
        import yt_dlp
    except ImportError:
        return None

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(workdir / "%(title).80B.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "postprocessors": [],
    }
    if cookies:
        opts["cookiefile"] = cookies
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            return Path(ydl.prepare_filename(info))
    except Exception as exc:  # noqa: BLE001 - 任何失敗都退回直接下載
        print(f"  yt-dlp 無法處理此網址（{exc}），改為直接下載…", file=sys.stderr)
        return None


def _download_direct(url: str, workdir: Path) -> Path:
    name = url.rstrip("/").split("/")[-1].split("?")[0] or "download"
    dest = workdir / name
    # 不少 CDN（例如 Wikimedia）會直接擋掉 urllib 的預設 User-Agent，
    # 所以這裡明講自己是誰。
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with urllib.request.urlopen(request) as resp, dest.open("wb") as fh:  # noqa: S310
        shutil.copyfileobj(resp, fh)
    if dest.stat().st_size == 0:
        raise RuntimeError(f"下載到的檔案是空的：{url}")
    return dest


# --------------------------------------------------------------------------
# 音訊解碼
# --------------------------------------------------------------------------


def load_audio(path: Path):
    """解碼成 16 kHz 單聲道 float32。

    走 faster-whisper 內建的 PyAV 解碼器，其 wheel 自帶 FFmpeg 函式庫，
    所以系統不需要另外安裝 ffmpeg。同一份 waveform 之後給 ASR 與語者分離共用，
    避免解碼兩次。
    """
    import av
    from faster_whisper.audio import decode_audio

    with av.open(str(path)) as container:
        if not container.streams.audio:
            kinds = ", ".join(sorted({s.type for s in container.streams})) or "無"
            raise RuntimeError(
                f"{path.name} 沒有音訊軌（檔案內的軌道：{kinds}），無法轉逐字稿"
            )

    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)


# --------------------------------------------------------------------------
# 語音辨識
# --------------------------------------------------------------------------


def run_asr(audio, args) -> tuple[list[Word], dict]:
    from faster_whisper import WhisperModel

    print(f"  載入 Whisper 模型 '{args.model}'（首次執行會下載權重）…", file=sys.stderr)
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)

    initial_prompt = args.initial_prompt
    if initial_prompt is None and args.language == "zh":
        # Whisper 的中文輸出常混入簡體，用繁體提示詞引導。
        initial_prompt = "以下是繁體中文的逐字稿。"

    segments, info = model.transcribe(
        audio,
        language=args.language,
        beam_size=args.beam_size,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
    )

    words: list[Word] = []
    for segment in segments:
        if segment.words:
            for w in segment.words:
                words.append(Word(start=w.start, end=w.end, text=w.word))
        else:
            # 極少數情況下拿不到逐字時間戳，退回整段當一個 token。
            words.append(Word(start=segment.start, end=segment.end, text=segment.text))

    meta = {
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "duration": round(info.duration, 3),
    }
    return words, meta


# --------------------------------------------------------------------------
# 語者分離
# --------------------------------------------------------------------------


def run_diarization(audio, args) -> list[tuple[float, float, int]]:
    """回傳 [(start, end, speaker_id), ...]，依開始時間排序。"""
    import sherpa_onnx

    for model_path, hint in (
        (SEGMENTATION_MODEL, "python download_models.py"),
        (EMBEDDING_MODEL, "python download_models.py"),
    ):
        if not model_path.exists():
            raise FileNotFoundError(f"缺少語者分離模型 {model_path}，請先執行：{hint}")

    def diarize(num_clusters: int, threshold: float):
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(SEGMENTATION_MODEL)
                ),
                num_threads=args.threads,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(EMBEDDING_MODEL), num_threads=args.threads
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=num_clusters, threshold=threshold
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not config.validate():
            raise RuntimeError("語者分離設定無效，請檢查模型檔案是否完整")
        return sherpa_onnx.OfflineSpeakerDiarization(config).process(audio).sort_by_start_time()

    if args.speakers:
        result = diarize(args.speakers, args.cluster_threshold)
    else:
        result = diarize(-1, args.cluster_threshold)
        # FastClustering 只吃「固定人數」或「閾值」二選一，
        # 所以 min/max 用「超出範圍就夾住人數重跑一次」來實現。
        found = len({seg.speaker for seg in result})
        clamped = None
        if args.min_speakers and found < args.min_speakers:
            clamped = args.min_speakers
        elif args.max_speakers and found > args.max_speakers:
            clamped = args.max_speakers
        if clamped is not None:
            print(f"  自動分群得到 {found} 位語者，夾到 {clamped} 位後重跑…", file=sys.stderr)
            result = diarize(clamped, args.cluster_threshold)

    return [(seg.start, seg.end, seg.speaker) for seg in result]


# --------------------------------------------------------------------------
# 合併：逐字時間戳 × 語者時間段
# --------------------------------------------------------------------------


def assign_speakers(words: list[Word], turns: list[tuple[float, float, int]]) -> None:
    """就地把每個詞標上語者：取與該詞時間區間重疊最久的語者段。"""
    previous: int | None = None
    for word in words:
        best_id, best_overlap = None, 0.0
        for start, end, speaker_id in turns:
            overlap = min(word.end, end) - max(word.start, start)
            if overlap > best_overlap:
                best_id, best_overlap = speaker_id, overlap
        if best_id is None:
            # 落在所有語者段之外（例如 VAD 邊緣）→ 沿用前一個詞的語者。
            best_id = previous if previous is not None else _nearest_speaker(word, turns)
        word.speaker = best_id
        previous = best_id


def _nearest_speaker(word: Word, turns: list[tuple[float, float, int]]) -> int | None:
    """找時間上最接近的語者段，給開頭就落在段外的詞使用。"""
    best_id, best_distance = None, float("inf")
    center = (word.start + word.end) / 2
    for start, end, speaker_id in turns:
        distance = 0.0 if start <= center <= end else min(abs(center - start), abs(center - end))
        if distance < best_distance:
            best_id, best_distance = speaker_id, distance
    return best_id


def group_into_turns(words: list[Word]) -> list[Turn]:
    """把連續同語者的詞合併成發言輪次。"""
    turns: list[Turn] = []
    for word in words:
        if turns and turns[-1].speaker == word.speaker:
            turns[-1].words.append(word)
            turns[-1].end = word.end
        else:
            turns.append(Turn(start=word.start, end=word.end, speaker=word.speaker, words=[word]))
    return _merge_short_fragments(turns)


def _merge_short_fragments(turns: list[Turn]) -> list[Turn]:
    """把被同一語者前後包夾的極短碎片併回去，避免標籤在句中跳動。"""
    if len(turns) < 3:
        return turns

    merged = [turns[0]]
    index = 1
    while index < len(turns):
        current = turns[index]
        nxt = turns[index + 1] if index + 1 < len(turns) else None
        previous = merged[-1]
        is_fragment = (current.end - current.start) < MIN_TURN_DURATION
        if is_fragment and nxt is not None and previous.speaker == nxt.speaker:
            previous.words.extend(current.words)
            previous.words.extend(nxt.words)
            previous.end = nxt.end
            index += 2
            continue
        if current.speaker == previous.speaker:
            previous.words.extend(current.words)
            previous.end = current.end
        else:
            merged.append(current)
        index += 1
    return merged


def label_speakers(turns: list[Turn]) -> dict[int, str]:
    """依「首次開口順序」把語者編號映射成 A / B / C…，確保 A 是最早發言的人。"""
    mapping: dict[int, str] = {}
    for turn in turns:
        if turn.speaker is not None and turn.speaker not in mapping:
            index = len(mapping)
            mapping[turn.speaker] = chr(ord("A") + index) if index < 26 else f"S{index + 1}"
    for turn in turns:
        turn.speaker = mapping.get(turn.speaker) if turn.speaker is not None else None
        for word in turn.words:
            word.speaker = turn.speaker
    return mapping


# --------------------------------------------------------------------------
# 字幕切分與排版
# --------------------------------------------------------------------------


def display_width(text: str) -> int:
    """全形字算 2、半形算 1，讓字幕行寬在中英文下都合理。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def speaker_prefix(speaker: str | None) -> str:
    return f"[{speaker}] " if speaker else ""


def fits_on_screen(text: str, speaker: str | None) -> bool:
    """這段文字加上語者標籤後，是否塞得進 SUBTITLE_MAX_LINES 行。

    直接拿實際排版用的 wrap_subtitle 當判準，而不是自己估算寬度預算——
    貪婪折行在每次換行都會浪費一點行尾空間，估算會低估行數。
    """
    return len(wrap_subtitle(text, speaker_prefix(speaker))) <= SUBTITLE_MAX_LINES


def split_into_cues(turns: list[Turn]) -> list[Turn]:
    """把發言輪次切成適合字幕的短句。不跨語者合併。

    是否該斷句，是在「加入下一個詞之前」就先用實際排版結果檢查，
    確保每段字幕都塞得進 SUBTITLE_MAX_LINES 行；排版時才不需要截斷、
    也就不會掉字。
    """
    cues: list[Turn] = []

    for turn in turns:
        buffer: list[Word] = []

        def flush(buffer: list[Word], speaker: str | None) -> None:
            if buffer:
                cues.append(
                    Turn(
                        start=buffer[0].start,
                        end=buffer[-1].end,
                        speaker=speaker,
                        words=list(buffer),
                    )
                )

        for word in turn.words:
            if buffer:
                prospective = "".join(w.text for w in (*buffer, word)).strip()
                duration = word.end - buffer[0].start
                if not fits_on_screen(prospective, turn.speaker) or duration > SUBTITLE_MAX_DURATION:
                    flush(buffer, turn.speaker)
                    buffer = []

            buffer.append(word)

            text = "".join(w.text for w in buffer).strip()
            if text.endswith(tuple(SENTENCE_ENDINGS)) and display_width(text) > 12:
                flush(buffer, turn.speaker)
                buffer = []

        flush(buffer, turn.speaker)

    return _merge_tiny_cues(cues)


def _merge_tiny_cues(cues: list[Turn]) -> list[Turn]:
    """把過短的零星字幕併回前一段，避免螢幕上閃一下就消失。"""
    merged: list[Turn] = []
    for cue in cues:
        if merged:
            previous = merged[-1]
            combined = f"{previous.text} {cue.text}"
            fits = fits_on_screen(combined, cue.speaker)
            short = (cue.end - cue.start) < 1.0
            same_speaker = previous.speaker == cue.speaker
            within_duration = (cue.end - previous.start) <= SUBTITLE_MAX_DURATION
            if short and same_speaker and fits and within_duration:
                previous.words.extend(cue.words)
                previous.end = cue.end
                continue
        merged.append(cue)
    return merged


def wrap_subtitle(text: str, prefix: str = "") -> list[str]:
    """把字幕文字折行。永遠不截斷——寧可多一行，也不能掉字。"""
    if display_width(prefix + text) <= SUBTITLE_LINE_WIDTH:
        return [prefix + text]

    # 有空格的語言（英文等）依詞折行；沒有空格的（中日文）依字元折行。
    units = text.split(" ") if " " in text else list(text)
    joiner = " " if " " in text else ""

    lines: list[str] = []
    current = prefix
    for unit in units:
        candidate = f"{current}{joiner}{unit}" if current and current != prefix else current + unit
        if display_width(candidate) > SUBTITLE_LINE_WIDTH and current and current != prefix:
            lines.append(current)
            current = unit
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


# --------------------------------------------------------------------------
# 輸出格式
# --------------------------------------------------------------------------


def format_timestamp(seconds: float, *, comma: bool) -> str:
    if seconds < 0:
        seconds = 0.0
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    separator = "," if comma else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{milliseconds:03d}"


def render_txt(turns: list[Turn], *, with_timestamps: bool) -> str:
    blocks = []
    for turn in turns:
        prefix = ""
        if with_timestamps:
            prefix += f"[{format_timestamp(turn.start, comma=False)[:8]}] "
        if turn.speaker:
            prefix += f"{turn.speaker}: "
        blocks.append(f"{prefix}{turn.text}")
    return "\n\n".join(blocks) + "\n"


def render_srt(cues: list[Turn]) -> str:
    out = []
    for index, cue in enumerate(cues, start=1):
        lines = wrap_subtitle(cue.text, speaker_prefix(cue.speaker))
        start = format_timestamp(cue.start, comma=True)
        end = format_timestamp(cue.end, comma=True)
        out.append(f"{index}\n{start} --> {end}\n" + "\n".join(lines) + "\n")
    return "\n".join(out)


def render_vtt(cues: list[Turn]) -> str:
    out = ["WEBVTT", ""]
    for index, cue in enumerate(cues, start=1):
        lines = wrap_subtitle(cue.text)
        start = format_timestamp(cue.start, comma=False)
        end = format_timestamp(cue.end, comma=False)
        body = "\n".join(lines)
        if cue.speaker:
            # <v Speaker> 是 WebVTT 標準的語者標籤，播放器看得懂。
            body = f"<v {cue.speaker}>{body}</v>"
        out.append(f"{index}\n{start} --> {end}\n{body}\n")
    return "\n".join(out)


def render_json(turns: list[Turn], meta: dict) -> str:
    payload = dict(meta)
    payload["segments"] = [
        {
            "id": index,
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "speaker": turn.speaker,
            "text": turn.text,
            "words": [
                {"start": round(w.start, 3), "end": round(w.end, 3), "word": w.text}
                for w in turn.words
            ],
        }
        for index, turn in enumerate(turns)
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def transcribe(source: str, args) -> dict:
    with tempfile.TemporaryDirectory(prefix="transcribe-") as tmp:
        path = resolve_source(source, Path(tmp), args.cookies)
        print(f"→ {path.name}", file=sys.stderr)

        print("  解碼音訊…", file=sys.stderr)
        audio = load_audio(path)

        words, meta = run_asr(audio, args)
        if not words:
            print("  ⚠ 這個檔案沒有辨識到任何語音", file=sys.stderr)

        if args.zh_convert:
            from opencc import OpenCC

            converter = OpenCC(args.zh_convert)
            for word in words:
                word.text = converter.convert(word.text)

        diarization_meta: dict = {"enabled": False}
        if args.diarize and words:
            print("  語者分離…", file=sys.stderr)
            speaker_turns = run_diarization(audio, args)
            assign_speakers(words, speaker_turns)
            turns = group_into_turns(words)
            mapping = label_speakers(turns)
            diarization_meta = {
                "enabled": True,
                "num_speakers": len(mapping),
                "speakers": sorted(mapping.values()),
                "segmentation_model": SEGMENTATION_MODEL.name,
                "embedding_model": EMBEDDING_MODEL.name,
            }
            print(f"  偵測到 {len(mapping)} 位語者：{', '.join(sorted(mapping.values()))}", file=sys.stderr)
        else:
            turns = group_into_turns(words)

        meta = {
            "source": source,
            "model": args.model,
            **meta,
            "diarization": diarization_meta,
        }

        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        stem = Path(source.split("?")[0]).stem if not source.startswith("http") else path.stem
        cues = split_into_cues(turns)

        written = {}
        for suffix, content in (
            (".txt", render_txt(turns, with_timestamps=args.txt_timestamps)),
            (".srt", render_srt(cues)),
            (".vtt", render_vtt(cues)),
            (".json", render_json(turns, meta)),
        ):
            target = outdir / f"{stem}{suffix}"
            target.write_text(content, encoding="utf-8")
            written[suffix] = target
            print(f"  ✓ {target}", file=sys.stderr)

        return {"meta": meta, "written": written}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="影音 → 逐字稿（含語者分離），輸出 txt / srt / vtt / json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("sources", nargs="+", help="本機影音檔路徑或線上網址（可給多個）")
    parser.add_argument("--outdir", default="transcripts", help="輸出目錄（預設：transcripts）")
    parser.add_argument(
        "--model",
        default="small",
        help="Whisper 模型：tiny/base/small/medium/large-v3（預設 small；無 GPU 時 medium 已相當慢）",
    )
    parser.add_argument("--language", default=None, help="語言代碼如 zh、en；預設自動偵測")
    parser.add_argument("--beam-size", type=int, default=5, help="beam search 寬度（預設 5）")
    parser.add_argument("--threads", type=int, default=4, help="CPU 執行緒數（預設 4）")
    parser.add_argument("--initial-prompt", default=None, help="提示詞，可用來引導用詞與標點")
    parser.add_argument(
        "--zh-convert",
        default=None,
        metavar="CONFIG",
        help="用 OpenCC 轉換中文字體，例如 s2twp（簡轉繁‧台灣用詞）",
    )
    parser.add_argument(
        "--txt-timestamps", action="store_true", help="純文字逐字稿每段加上 [HH:MM:SS] 時間"
    )
    parser.add_argument(
        "--cookies",
        default=None,
        metavar="FILE",
        help="Netscape 格式的 cookies 檔，供 yt-dlp 下載需要登入的網站（YouTube 常需要）",
    )

    group = parser.add_argument_group("語者分離")
    group.add_argument(
        "--no-diarize", dest="diarize", action="store_false", help="關閉語者分離，不標示 A/B/C"
    )
    group.add_argument("--speakers", type=int, default=None, help="指定確切語者人數")
    group.add_argument("--min-speakers", type=int, default=None, help="自動分群時的人數下限")
    group.add_argument("--max-speakers", type=int, default=None, help="自動分群時的人數上限")
    group.add_argument(
        "--cluster-threshold",
        type=float,
        default=0.5,
        help="自動分群閾值，越小分得越細（預設 0.5）",
    )
    parser.set_defaults(diarize=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    failures = 0
    for source in args.sources:
        try:
            transcribe(source, args)
        except Exception as exc:  # noqa: BLE001 - 一個來源失敗不該中斷其他來源
            print(f"✗ {source}：{exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
