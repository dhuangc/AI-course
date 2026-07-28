#!/usr/bin/env python3
"""transcribe.py 的純邏輯測試，不需要模型權重也不需要音檔。

    python test_transcribe.py

重點在守住兩件事：字幕排版不能掉字，語者標籤要照首次發言順序。
"""

from __future__ import annotations

import sys

from transcribe import (
    SUBTITLE_LINE_WIDTH,
    SUBTITLE_MAX_LINES,
    Turn,
    Word,
    assign_speakers,
    display_width,
    format_timestamp,
    group_into_turns,
    label_speakers,
    render_srt,
    render_vtt,
    speaker_prefix,
    split_into_cues,
    wrap_subtitle,
)

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  ✓ {message}")
    else:
        print(f"  ✗ {message}")
        FAILURES.append(message)


def words_from(text: str, start: float = 0.0, step: float = 0.3) -> list[Word]:
    """把一句英文拆成帶時間戳的詞，模擬 Whisper 的輸出（詞首帶空白）。"""
    out = []
    for index, token in enumerate(text.split(" ")):
        t = start + index * step
        out.append(Word(start=t, end=t + step, text=f" {token}"))
    return out


def test_no_text_lost_in_subtitles() -> None:
    print("字幕排版不得掉字")
    long_text = (
        "there is a way to measure the acute emotional intelligence that has never gone "
        "out of style and it keeps going for quite a while longer than any single "
        "subtitle cue could reasonably hold on screen at once"
    )
    words = words_from(long_text)
    turn = Turn(start=words[0].start, end=words[-1].end, speaker="A", words=words)

    cues = split_into_cues([turn])
    rejoined = "".join(cue.text for cue in cues).replace(" ", "")
    original = turn.text.replace(" ", "")
    check(rejoined == original, "切成字幕後再接回來，與原文逐字相同")

    # 排版（含折行、語者標籤）之後也不能少字。
    srt_body = []
    for line in render_srt(cues).splitlines():
        if line and "-->" not in line and not line.strip().isdigit():
            srt_body.append(line)
    srt_text = "".join(srt_body).replace("[A]", "").replace(" ", "")
    check(srt_text == original, "SRT 檔內的文字與原文逐字相同")

    vtt_text = "".join(
        line
        for line in render_vtt(cues).splitlines()
        if line and "-->" not in line and not line.strip().isdigit() and line != "WEBVTT"
    )
    vtt_text = vtt_text.replace("<v A>", "").replace("</v>", "").replace(" ", "")
    check(vtt_text == original, "VTT 檔內的文字與原文逐字相同")


def test_cues_fit_on_screen() -> None:
    print("字幕不得超過行數與行寬上限")
    long_text = (
        "Three Brandon cruiser told the brand the cast we had collected in the cut of "
        "the afternoon before and then everybody went back to work without saying much"
    )
    cjk_text = "這是一段刻意寫得很長的中文內容用來確認中文字幕在折行之後仍然不會超過兩行的上限" * 2

    for label, text in (("英文", long_text), ("中文", cjk_text)):
        words = words_from(text) if label == "英文" else [
            Word(start=i * 0.2, end=i * 0.2 + 0.2, text=ch) for i, ch in enumerate(text)
        ]
        turn = Turn(start=words[0].start, end=words[-1].end, speaker="A", words=words)
        cues = split_into_cues([turn])
        rendered = [wrap_subtitle(c.text, speaker_prefix(c.speaker)) for c in cues]
        check(
            all(len(lines) <= SUBTITLE_MAX_LINES for lines in rendered),
            f"{label}字幕每段都不超過 {SUBTITLE_MAX_LINES} 行",
        )
        check(
            all(display_width(line) <= SUBTITLE_LINE_WIDTH for lines in rendered for line in lines),
            f"{label}字幕每行寬度都不超過 {SUBTITLE_LINE_WIDTH}",
        )


def test_wrap_never_truncates() -> None:
    print("折行不得截斷")
    text = "x" * 300
    check("".join(wrap_subtitle(text)) == text, "超長無空白字串折行後完整保留")

    cjk = "這是一段很長的中文字幕內容用來測試折行是否會把字弄丟" * 4
    check("".join(wrap_subtitle(cjk)) == cjk, "超長中文字串折行後完整保留")

    prefixed = wrap_subtitle("hello world " * 20, "[A] ")
    check(prefixed[0].startswith("[A] "), "語者標籤加在第一行開頭")
    check(
        all(display_width(line) <= 60 for line in prefixed),
        "含標籤的每一行寬度都在合理範圍",
    )


def test_speaker_labels_follow_first_appearance() -> None:
    print("語者標籤依首次發言順序")
    # 語者編號刻意用 7 先出現、3 後出現，確認 A 給的是先開口的人。
    words = words_from("one two three four five six")
    diarization = [(0.0, 0.9, 7), (0.9, 2.0, 3)]
    assign_speakers(words, diarization)
    turns = group_into_turns(words)
    mapping = label_speakers(turns)

    check(mapping[7] == "A", "最早開口的語者 7 被標成 A")
    check(mapping[3] == "B", "後開口的語者 3 被標成 B")
    check([t.speaker for t in turns] == ["A", "B"], "輪次順序為 A → B")


def test_speaker_assignment_uses_max_overlap() -> None:
    print("語者歸屬取重疊最久者")
    word = Word(start=1.0, end=2.0, text=" hello")
    # 與語者 0 重疊 0.2 秒、與語者 1 重疊 0.8 秒 → 應歸給語者 1。
    assign_speakers([word], [(0.0, 1.2, 0), (1.2, 3.0, 1)])
    check(word.speaker == 1, "重疊 0.8 秒的語者勝過重疊 0.2 秒的語者")

    orphan = Word(start=50.0, end=51.0, text=" stray")
    assign_speakers([orphan], [(0.0, 1.0, 0)])
    check(orphan.speaker == 0, "落在所有語者段之外的詞會歸給最接近的語者")


def test_timestamp_format() -> None:
    print("時間碼格式")
    check(format_timestamp(0, comma=True) == "00:00:00,000", "SRT 用逗號分隔毫秒")
    check(format_timestamp(0, comma=False) == "00:00:00.000", "VTT 用句點分隔毫秒")
    check(format_timestamp(3661.5, comma=True) == "01:01:01,500", "跨小時的時間碼正確")
    check(format_timestamp(-1, comma=True) == "00:00:00,000", "負數時間被夾到 0")


def test_srt_indices_are_sequential() -> None:
    print("SRT 序號與時間軸")
    words = words_from("alpha bravo charlie delta echo foxtrot golf hotel india juliet")
    turn = Turn(start=words[0].start, end=words[-1].end, speaker="A", words=words)
    cues = split_into_cues([turn])
    indices = [
        int(line) for line in render_srt(cues).splitlines() if line.strip().isdigit()
    ]
    check(indices == list(range(1, len(cues) + 1)), "序號從 1 開始連續遞增")
    check(
        all(a.end <= b.start + 1e-6 for a, b in zip(cues, cues[1:])),
        "字幕時間不重疊且遞增",
    )


def main() -> int:
    for test in (
        test_no_text_lost_in_subtitles,
        test_cues_fit_on_screen,
        test_wrap_never_truncates,
        test_speaker_labels_follow_first_appearance,
        test_speaker_assignment_uses_max_overlap,
        test_timestamp_format,
        test_srt_indices_are_sequential,
    ):
        test()
        print()

    if FAILURES:
        print(f"{len(FAILURES)} 項失敗")
        return 1
    print("全部通過")
    return 0


if __name__ == "__main__":
    sys.exit(main())
