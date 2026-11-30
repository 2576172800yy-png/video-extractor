"""字幕解析与清洗模块：支持 WebVTT（HH:MM:SS.mmm 与 MM:SS.mmm）、SRT 与 B 站 JSON 字幕。"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

# 同时兼容 00:01:23.456（带小时）与 01:23.456（不带小时），以及逗号毫秒（SRT）
_TS_PAIR_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]*>")


def _to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    hh = int(h) if h is not None else 0
    return round(hh * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0, 3)


def _clean_line(line: str) -> str:
    unescaped = html.unescape(_TAG_RE.sub("", line))
    return re.sub(r"\s+", " ", unescaped.replace("\xa0", " ")).strip()


def parse_vtt_or_srt(path: str | Path) -> list[dict[str, Any]]:
    """解析 WebVTT / SRT 文件为去重后的时间戳片段列表（支持滚动双行重叠去重）；空字幕安全返回空列表。"""
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    deduped: list[dict[str, Any]] = []
    prev_lines: list[str] = []
    i = 0
    while i < len(lines):
        m = _TS_PAIR_RE.search(lines[i])
        if not m:
            i += 1
            continue
        start = _to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
        end = _to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
        i += 1
        cue_lines: list[str] = []
        while i < len(lines) and lines[i].strip():
            cleaned = _clean_line(lines[i])
            if cleaned and cleaned != "WEBVTT":
                cue_lines.append(cleaned)
            i += 1
        if not cue_lines:
            continue

        # 滚动双行字幕去重：上一条末尾 k 行与本条开头 k 行完全一致时，仅保留新增行
        overlap = 0
        max_k = min(len(prev_lines), len(cue_lines))
        for k in range(max_k, 0, -1):
            if prev_lines[-k:] == cue_lines[:k]:
                overlap = k
                break
        prev_lines = cue_lines
        new_lines = cue_lines[overlap:]
        if not new_lines:
            if deduped:
                deduped[-1]["end"] = max(deduped[-1]["end"], end)
            continue

        text = re.sub(r"\s+", " ", " ".join(new_lines)).strip()
        if not text:
            continue
        if deduped and text == deduped[-1]["text"]:
            deduped[-1]["end"] = max(deduped[-1]["end"], end)
            continue
        deduped.append({"start": start, "end": end, "text": text})
    return deduped


def parse_bili_json_sub(path: str | Path) -> list[dict[str, Any]]:
    """解析 B 站播放器字幕 JSON（含 body: [{from, to, content}]）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
    body = data.get("body") if isinstance(data, dict) else None
    if not isinstance(body, list):
        return []
    out: list[dict[str, Any]] = []
    for item in body:
        if not isinstance(item, dict):
            continue
        text = _clean_line(str(item.get("content", "")))
        if not text:
            continue
        start = round(float(item.get("from", 0.0)), 3)
        end = round(float(item.get("to", start)), 3)
        if out and text == out[-1]["text"]:
            out[-1]["end"] = max(out[-1]["end"], end)
            continue
        out.append({"start": start, "end": end, "text": text})
    return out


def parse_subtitle_file(path: str | Path) -> list[dict[str, Any]]:
    """按扩展名自动分派解析字幕，并执行短句合并。"""
    p = Path(path)
    if not p.is_file():
        return []
    ext = p.suffix.lower()
    if ext == ".json":
        cues = parse_bili_json_sub(p)
    else:
        cues = parse_vtt_or_srt(p)
    return merge_cues(cues)


def merge_cues(cues: list[dict[str, Any]], gap_seconds: float = 1.2, max_chars: int = 120) -> list[dict[str, Any]]:
    """将时间间隔小且未终结句子的相邻碎片合并为完整句段。"""
    if not cues:
        return []
    merged: list[dict[str, Any]] = []
    end_punct = set("。！？!?；;.")
    for c in cues:
        if not merged:
            merged.append(dict(c))
            continue
        last = merged[-1]
        prev_text = last["text"]
        ends_sentence = bool(prev_text) and prev_text[-1] in end_punct
        gap_ok = (c["start"] - last["end"]) <= gap_seconds
        if gap_ok and not ends_sentence and len(prev_text) < max_chars:
            sep = " " if (prev_text and prev_text[-1].isascii() and c["text"] and c["text"][0].isascii()) else ""
            last["text"] = f"{prev_text}{sep}{c['text']}"
            last["end"] = max(last["end"], c["end"])
        else:
            merged.append(dict(c))
    return merged
