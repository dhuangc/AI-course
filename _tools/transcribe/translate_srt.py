#!/usr/bin/env python3
"""把 transcribe.py 產出的逐字稿翻成中文，時間軸與語者標籤原封不動。

    python translate_srt.py transcripts/lecture.json

讀 .json，輸出 .zh.srt / .zh.vtt / .zh.txt。字幕的序號與時間碼完全沿用原檔，
所以翻譯後的字幕可以直接掛回原影片。

翻譯有兩條路：

1. 設了 ANTHROPIC_API_KEY → 呼叫 Anthropic API 自動翻譯（需 pip install anthropic）。
2. 沒有金鑰 → 本腳本輸出 <name>.to-translate.json 後停下，交由人工或其他
   工具翻譯；填好 "translations" 陣列後用 --from-translated 套回去。

語者標籤（A/B/C）不交給模型翻譯，而是在翻譯完成後由程式重新套上，
避免標籤被改寫或漏掉。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from transcribe import Turn, Word, render_srt, render_txt, render_vtt, split_into_cues

MODEL = "claude-opus-5"

# 每批送出的字幕段數。太大容易讓模型漏段，太小則浪費 API 往返。
BATCH_SIZE = 30

# 每批前後各附幾段當上下文（只讀不譯），讓代名詞與專有名詞前後一致。
CONTEXT_SIZE = 3

TRANSLATION_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "翻譯後的中文，順序與輸入的 lines 一一對應",
        }
    },
    "required": ["translations"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """你是專業的影音字幕翻譯。將使用者提供的逐字稿片段翻成**繁體中文（台灣用語）**。

規則：
- 輸入是一個編號的字幕段落陣列，你必須回傳**完全相同數量**的翻譯，順序一一對應。
- 逐段翻譯，不要合併或拆分段落——每段字幕有自己的時間軸，段數必須守住。
- 這是口語逐字稿，會有口誤、重複與不完整的句子；照實翻成自然的中文口語，不要改寫成書面語，也不要自行補充原文沒有的內容。
- 專有名詞、產品名、程式碼識別字保留原文。
- 只翻譯內容本身。若某段已經是中文，原樣回傳。
- 標記為 context 的段落只是前後文參考，**不要**翻譯，也不要出現在輸出中。"""


def load_segments(path: Path) -> tuple[list[Turn], dict]:
    """從 transcribe.py 的 .json 重建發言輪次。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    turns = []
    for segment in payload["segments"]:
        words = [
            Word(start=w["start"], end=w["end"], text=w["word"], speaker=segment.get("speaker"))
            for w in segment.get("words", [])
        ]
        if not words:
            words = [Word(start=segment["start"], end=segment["end"], text=segment["text"])]
        turns.append(
            Turn(
                start=segment["start"],
                end=segment["end"],
                speaker=segment.get("speaker"),
                words=words,
            )
        )
    return turns, payload


def translate_batch(client, lines: list[str], before: list[str], after: list[str]) -> list[str]:
    """翻譯一批字幕，回傳長度必須與 lines 相同。"""
    payload = {
        "context_before": before,
        "lines": [{"index": i, "text": text} for i, text in enumerate(lines)],
        "context_after": after,
    }
    message = client.messages.create(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM_PROMPT,
        output_config={"format": {"type": "json_schema", "schema": TRANSLATION_SCHEMA}},
        messages=[
            {
                "role": "user",
                "content": (
                    f"請翻譯 lines 陣列中的 {len(lines)} 段字幕，"
                    f"回傳同樣 {len(lines)} 個翻譯：\n\n"
                    + json.dumps(payload, ensure_ascii=False, indent=2)
                ),
            }
        ],
    )

    # Opus 5 的安全分類器可能擋下請求，這時 content 會是空的或只有部分內容。
    if message.stop_reason == "refusal":
        raise RuntimeError("模型拒絕翻譯這段內容，請改用人工翻譯路徑（--from-translated）")

    text = "".join(block.text for block in message.content if block.type == "text")
    translations = json.loads(text)["translations"]
    if len(translations) != len(lines):
        raise ValueError(f"模型回傳 {len(translations)} 段，但輸入是 {len(lines)} 段")
    return translations


def translate_all(client, lines: list[str]) -> list[str]:
    """分批翻譯全部字幕；某批段數對不上就對半拆開重試。"""
    results: list[str] = []
    index = 0
    while index < len(lines):
        size = BATCH_SIZE
        while True:
            batch = lines[index : index + size]
            before = lines[max(0, index - CONTEXT_SIZE) : index]
            after = lines[index + size : index + size + CONTEXT_SIZE]
            try:
                results.extend(translate_batch(client, batch, before, after))
                break
            except ValueError as exc:
                if size == 1:
                    raise RuntimeError(f"單段翻譯仍然對不上：{exc}") from exc
                size = max(1, size // 2)
                print(f"  段數對不上（{exc}），縮小到每批 {size} 段重試…", file=sys.stderr)
        index += size
        print(f"  已翻譯 {min(index, len(lines))}/{len(lines)} 段", file=sys.stderr)
    return results


def build_translated_cues(cues: list[Turn], translations: list[str]) -> list[Turn]:
    """用翻譯後的文字建立新的字幕段，時間與語者沿用原本的。"""
    out = []
    for cue, text in zip(cues, translations):
        out.append(
            Turn(
                start=cue.start,
                end=cue.end,
                speaker=cue.speaker,
                words=[Word(start=cue.start, end=cue.end, text=text, speaker=cue.speaker)],
            )
        )
    return out


def group_into_paragraphs(cues: list[Turn]) -> list[Turn]:
    """把連續同語者的字幕併回段落，給純文字檔用。"""
    paragraphs: list[Turn] = []
    for cue in cues:
        if paragraphs and paragraphs[-1].speaker == cue.speaker:
            paragraphs[-1].words.extend(cue.words)
            paragraphs[-1].end = cue.end
        else:
            paragraphs.append(
                Turn(start=cue.start, end=cue.end, speaker=cue.speaker, words=list(cue.words))
            )
    return paragraphs


def write_outputs(cues: list[Turn], stem: Path) -> None:
    for suffix, content in (
        (".zh.txt", render_txt(group_into_paragraphs(cues), with_timestamps=False)),
        (".zh.srt", render_srt(cues)),
        (".zh.vtt", render_vtt(cues)),
    ):
        target = stem.with_suffix("")
        target = target.parent / f"{target.name}{suffix}"
        target.write_text(content, encoding="utf-8")
        print(f"  ✓ {target}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把逐字稿翻成中文，時間軸與語者標籤不變")
    parser.add_argument("json_path", help="transcribe.py 產出的 .json")
    parser.add_argument(
        "--from-translated",
        metavar="FILE",
        default=None,
        help="改用已經填好 translations 的 .to-translate.json 檔套回字幕",
    )
    args = parser.parse_args(argv)

    source = Path(args.json_path)
    turns, _ = load_segments(source)
    cues = split_into_cues(turns)
    lines = [cue.text for cue in cues]
    print(f"共 {len(cues)} 段字幕待翻譯", file=sys.stderr)

    if args.from_translated:
        payload = json.loads(Path(args.from_translated).read_text(encoding="utf-8"))
        translations = payload["translations"]
        if len(translations) != len(cues):
            print(
                f"✗ 翻譯有 {len(translations)} 段，但字幕是 {len(cues)} 段，數量必須一致",
                file=sys.stderr,
            )
            return 1
    elif os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic
        except ImportError:
            print("✗ 需要 anthropic 套件：pip install anthropic", file=sys.stderr)
            return 1
        client = anthropic.Anthropic()
        try:
            translations = translate_all(client, lines)
        except Exception as exc:  # noqa: BLE001
            print(f"✗ 自動翻譯失敗：{exc}", file=sys.stderr)
            return 1
    else:
        stem = source.with_suffix("")
        target = stem.parent / f"{stem.name}.to-translate.json"
        target.write_text(
            json.dumps(
                {
                    "note": "把每一段翻成繁體中文填進 translations，順序與長度都要對齊 lines，"
                    "然後執行：python translate_srt.py <原檔.json> --from-translated <本檔>",
                    "lines": lines,
                    "translations": [],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"  沒有 ANTHROPIC_API_KEY，已輸出待翻譯檔：{target}", file=sys.stderr)
        return 0

    write_outputs(build_translated_cues(cues, translations), source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
