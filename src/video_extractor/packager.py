"""交付打包器：代码级时间轴对齐生成 timeline.md、精简 manifest.json 与 transcript.txt。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def build_aligned_blocks(
    segments: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    duration_s: float,
) -> list[dict[str, Any]]:
    """以关键帧时间为锚点划分时间窗，将文稿段落对齐挂载到对应帧（无文稿或无帧时自动降级）。"""
    if not frames:
        return [
            {
                "frame": None,
                "window_start": 0.0,
                "window_end": duration_s,
                "texts": segments,
            }
        ]

    # 计算每一帧的负责区间 [start, end)：用相邻两帧的中点切分，归属感最自然
    blocks: list[dict[str, Any]] = []
    n = len(frames)
    for i, f in enumerate(frames):
        w_start = 0.0 if i == 0 else round((frames[i - 1]["decoded_s"] + f["decoded_s"]) / 2.0, 3)
        w_end = (duration_s + 1.0) if i == n - 1 else round((f["decoded_s"] + frames[i + 1]["decoded_s"]) / 2.0, 3)
        blocks.append({"frame": f, "window_start": w_start, "window_end": w_end, "texts": []})

    for seg in segments:
        mid = (float(seg["start"]) + float(seg["end"])) / 2.0
        placed = False
        for b in blocks:
            if b["window_start"] <= mid < b["window_end"]:
                b["texts"].append(seg)
                placed = True
                break
        if not placed:
            blocks[-1]["texts"].append(seg)
    return blocks


def write_outputs(
    out_dir: Path,
    *,
    source_info: dict[str, Any],
    media_meta: dict[str, Any],
    text_result: dict[str, Any],
    visual_result: dict[str, Any],
    timings: dict[str, float],
) -> dict[str, Path]:
    """输出 timeline.md、manifest.json 与 transcript.txt。"""
    segments: list[dict[str, Any]] = text_result.get("segments") or []
    frames: list[dict[str, Any]] = visual_result.get("frames") or []
    sheets: list[dict[str, Any]] = visual_result.get("sheets") or []
    duration_s = float(media_meta.get("duration_s") or 0.0)

    # 1. transcript.txt（纯时间戳文稿）
    txt_path = out_dir / "transcript.txt"
    if segments:
        txt_lines = [f"[{_fmt_ts(s['start'])} - {_fmt_ts(s['end'])}] {s['text']}" for s in segments]
        txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    else:
        txt_path.write_text(f"# 无口播/无文本（状态: {text_result.get('route')}）\n", encoding="utf-8")

    # 2. timeline.md（供 Agent 两步法阅读：先看 timeline + 拼贴墙，再按需点开单张高清 JPG）
    blocks = build_aligned_blocks(segments, frames, duration_s)
    source_display = source_info.get("canonical_url")
    if not source_display or source_info.get("is_local"):
        source_display = Path(str(source_info.get("video_path") or "")).name
    md_lines = [
        f"# {source_info.get('title') or '视频提取时间轴'}",
        "",
        f"- **来源**：{source_display}",
        f"- **时长 / 分辨率**：{_fmt_ts(duration_s)}（{duration_s:.1f}s） · {media_meta.get('width')}×{media_meta.get('height')} @ {media_meta.get('fps')}fps",
        f"- **文本轨**：`{text_result.get('route')}`（{len(segments)} 段）",
        f"- **视觉轨**：共 {len(frames)} 帧，已打包为 {len(sheets)} 张 3×3 拼贴墙（`sheets/`）",
        "",
        "> **Agent 阅读建议**：先浏览 `sheets/contact_sheet_01.jpg` 等拼贴墙结合下方时间轴定位重点，需要看清小字或界面细节时，再按对应链接打开 `frames/frame_XXX.jpg`。",
        "",
    ]

    if sheets:
        md_lines.append("## 拼贴图墙总览")
        md_lines.append("")
        for s in sheets:
            md_lines.append(
                f"- [{s['file']}](sheets/{s['file']})：覆盖 `#{s['first_index']:03d}`–`#{s['last_index']:03d}`（`{_fmt_ts(s['start_s'])}`–`{_fmt_ts(s['end_s'])}`）"
            )
        md_lines.append("")

    md_lines.append("## 时间轴对齐正文")
    md_lines.append("")
    for b in blocks:
        f = b["frame"]
        if f is not None:
            sheet_ref = f"`{f.get('sheet', '')}` {f.get('grid', '')}"
            md_lines.append(
                f"### [#{f['index']:03d} · {f['timestamp']}]（{f['source']} · {sheet_ref} · [原图](frames/{f['file']})）"
            )
        else:
            md_lines.append("### [全片文稿]")

        if b["texts"]:
            for seg in b["texts"]:
                md_lines.append(f"- `{_fmt_ts(seg['start'])}` {seg['text']}")
        else:
            md_lines.append("- *（该画面窗口内无口播/字幕）*")
        md_lines.append("")

    timeline_path = out_dir / "timeline.md"
    timeline_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 3. manifest.json（精简结构化摘要，绝不塞入数百 KB 原始元数据）
    manifest = {
        "schema": "video-extractor/manifest@1",
        "source": {
            "platform": source_info.get("platform"),
            "title": source_info.get("title"),
            "canonical_url": source_info.get("canonical_url"),
            "bili_provenance": source_info.get("bili_provenance"),
            "fetch_backend": source_info.get("backend"),
        },
        "media": {
            "container": media_meta.get("container"),
            "duration_s": duration_s,
            "width": media_meta.get("width"),
            "height": media_meta.get("height"),
            "fps": media_meta.get("fps"),
            "vcodec": media_meta.get("vcodec"),
            "has_audio": media_meta.get("has_audio"),
            "acodec": media_meta.get("acodec"),
        },
        "routes": {
            "text_route": text_result.get("route"),
            "text_segments": len(segments),
            "asr_device": text_result.get("asr_device"),
            "asr_fallback": text_result.get("asr_fallback", False),
            "asr_fallback_reason": text_result.get("asr_fallback_reason"),
            "wav_backend": text_result.get("wav_backend"),
        },
        "visual_funnel": visual_result.get("funnel"),
        "visual_bytes": visual_result.get("bytes"),
        "timings_s": timings,
        "artifacts": {
            "timeline_md": "timeline.md",
            "transcript_txt": "transcript.txt",
            "frames_dir": "frames",
            "sheets_dir": "sheets",
            "sheets": [s["file"] for s in sheets],
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "timeline": timeline_path,
        "transcript": txt_path,
        "manifest": manifest_path,
    }
