#!/usr/bin/env python3
"""轻量级 2×2 高信息密度视频封面拼图生成器。

功能链路：
1. 从原视频按 4 个关键时间戳精准抽帧（带越界回退保护）；
2. 多帧并集智能去边（去除纯黑/纯白/纯灰边缘，碰到文字笔画即停，含 ≤4px 微边距抗锯齿保护与异常保底）；
3. 保留去边后原比例 2×2 拼接（6px #2B2B2B 分隔线 + 右下角低存在感半透明时间戳）；
4. 限制最大 1920×2200，以 JPEG quality=88 + optimize=True 原子落盘至 assets/<笔记同名>_cover.jpg。
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------- 算法与样式常量 ----------------
EDGE_CHROMA_MEAN_MAX = 14.0
EDGE_CHROMA_P95_MAX = 22.0
LINE_STD_MAX = 6.0
LINE_MEAN_DIFF_MAX = 10.0
PIXEL_DIFF_THRESH = 22.0
OUTLIER_RATIO_MAX = 0.002
OUTLIER_MIN_PIXELS = 2
SAFETY_MARGIN_RATIO = 0.005
SAFETY_MARGIN_MIN_PX = 2
SAFETY_MARGIN_MAX_PX = 4

MIN_KEEP_RATIO = 0.18
MIN_KEEP_PX = 200
MAX_ASPECT_RATIO = 3.5

GAP_PX = 6
DIVIDER_COLOR = (43, 43, 43)  # #2B2B2B
MAX_WIDTH = 1920
MAX_HEIGHT = 2200
JPEG_QUALITY = 88

TEXT_RGBA = (255, 255, 255, 224)  # rgba(255, 255, 255, 0.88)
BG_RGBA = (0, 0, 0, 140)  # rgba(0, 0, 0, 0.55)

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".flv", ".avi", ".m4v"}
IGNORED_EXTS = {".part", ".ytdl", ".vtt", ".srt", ".json", ".jpg", ".jpeg", ".png", ".txt", ".md", ".wav", ".m4a", ".aac"}
_MD_UNSAFE_RE = re.compile(r"[\s#%?()\[\]&]+")

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
    r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def _warn(msg: str) -> None:
    print(f"[WARN] {msg}", file=sys.stderr)


def resolve_ffmpeg(explicit_path: str | None = None) -> str:
    """按显式参数 -> 环境变量 -> PATH -> imageio-ffmpeg 顺序探测可用 ffmpeg。"""
    candidates: list[tuple[str, str]] = []
    if explicit_path:
        candidates.append((explicit_path, "--ffmpeg"))
    env_exe = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if env_exe:
        candidates.append((env_exe, "IMAGEIO_FFMPEG_EXE"))
    which_exe = shutil.which("ffmpeg")
    if which_exe:
        candidates.append((which_exe, "PATH"))
    try:
        import imageio_ffmpeg

        iio_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if iio_exe:
            candidates.append((iio_exe, "imageio-ffmpeg"))
    except Exception:
        pass

    seen: set[str] = set()
    for exe, src in candidates:
        if not exe or exe in seen:
            continue
        seen.add(exe)
        if not Path(exe).is_file() and src != "PATH":
            continue
        try:
            proc = subprocess.run(
                [exe, "-version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10,
            )
            if proc.returncode == 0:
                return exe
        except Exception:
            continue
    raise RuntimeError("未找到可用的 ffmpeg 可执行文件（已检查 PATH 与 imageio-ffmpeg）")


def resolve_video_input(video_arg: str | Path) -> Path:
    """支持传入视频文件路径，或包含 source.* / 视频文件的提取输出目录。"""
    p = Path(video_arg).expanduser().resolve()
    if p.is_file():
        return p
    if not p.is_dir():
        raise FileNotFoundError(f"输入视频路径不存在: {p}")

    search_dirs = [p]
    work_dir = p / "_work"
    if work_dir.is_dir():
        search_dirs.append(work_dir)

    for d in search_dirs:
        for cand in sorted(d.glob("source.*")):
            if cand.is_file() and cand.suffix.lower() in VIDEO_EXTS:
                return cand

    for d in search_dirs:
        for cand in sorted(d.glob("source.*")):
            if cand.is_file() and cand.suffix.lower() not in IGNORED_EXTS:
                return cand

    for d in search_dirs:
        for cand in sorted(d.iterdir()):
            if cand.is_file() and cand.suffix.lower() in VIDEO_EXTS:
                return cand

    raise FileNotFoundError(f"目录中未找到可用视频文件: {p}")


def probe_video_info(video_path: Path, ffmpeg_exe: str) -> dict[str, Any]:
    """优先使用 PyAV 探测视频流与时长，异常时兜底使用 ffmpeg -i。"""
    try:
        import av

        with av.open(str(video_path)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            has_video = bool(v_streams)
            duration_s = float(container.duration / av.time_base) if container.duration else 0.0
            if not has_video:
                raise RuntimeError("输入文件不含视频流，无法生成封面拼图")
            if duration_s > 0:
                return {"has_video": True, "duration_s": round(duration_s, 3)}
    except RuntimeError:
        raise
    except Exception:
        pass

    proc = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=15,
    )
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    has_video = bool(re.search(r"Stream\s+#\d+:\d+.*Video:", stderr_text))
    if not has_video:
        raise RuntimeError("输入文件不含视频流，无法生成封面拼图")

    duration_s = 0.0
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_text)
    if m:
        h, m_, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
        duration_s = round(h * 3600 + m_ * 60 + s, 3)
    return {"has_video": True, "duration_s": duration_s}


def parse_timestamp(raw: str) -> float:
    """解析秒数、MM:SS(.ms) 或 HH:MM:SS(.ms) 为有限非负秒数。"""
    text = raw.strip()
    if not text:
        raise ValueError("时间戳不能为空")
    if ":" not in text:
        val = float(text)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"时间戳必须为有限非负数: {raw}")
        return val

    parts = text.split(":")
    if len(parts) == 2:
        m, s = int(parts[0]), float(parts[1])
        if not math.isfinite(s) or m < 0 or s < 0 or s >= 60:
            raise ValueError(f"MM:SS 时间戳不合法: {raw}")
        return m * 60.0 + s
    if len(parts) == 3:
        h, m, s = int(parts[0]), int(parts[1]), float(parts[2])
        if not math.isfinite(s) or h < 0 or m < 0 or m >= 60 or s < 0 or s >= 60:
            raise ValueError(f"HH:MM:SS 时间戳不合法: {raw}")
        return h * 3600.0 + m * 60.0 + s
    raise ValueError(f"无法识别的时间戳格式: {raw}")


def parse_timestamps_arg(raw_items: list[str]) -> list[float]:
    """解析并校验正好 4 个时间戳，若未升序则自动排序并告警。"""
    tokens: list[str] = []
    for item in raw_items:
        for tok in re.split(r"[\s,，]+", item.strip()):
            if tok:
                tokens.append(tok)
    if len(tokens) != 4:
        raise ValueError(f"需要正好 4 个时间戳，实际收到 {len(tokens)} 个: {tokens}")
    parsed = [parse_timestamp(tok) for tok in tokens]
    if parsed != sorted(parsed):
        _warn(f"传入时间戳未按升序排列，已自动按时间顺序重排: {parsed} -> {sorted(parsed)}")
        parsed = sorted(parsed)
    if len(set(round(t, 3) for t in parsed)) < 4:
        _warn(f"传入时间戳存在重复项，将生成重复画面格: {parsed}")
    return parsed


def format_timestamp(seconds: float) -> str:
    """格式化时间戳：不足 1 小时输出 MM:SS（如 01:42），>= 1 小时输出 H:MM:SS（如 1:05:12）。"""
    total_sec = max(0, int(math.floor(max(0.0, seconds) + 0.5)))
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _run_ffmpeg_single_frame(
    video_path: Path, ts: float, ffmpeg_exe: str, *, fast_seek: bool = True
) -> bytes:
    if fast_seek and ts > 5.0:
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{ts - 3.0:.3f}",
            "-i",
            str(video_path),
            "-ss",
            "3.000",
            "-an",
            "-sn",
            "-dn",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
    else:
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-ss",
            f"{ts:.3f}",
            "-an",
            "-sn",
            "-dn",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg 抽帧失败 (ts={ts:.3f}s): {err or f'exit={proc.returncode}'}")
    return proc.stdout


def extract_frame_ffmpeg(
    video_path: Path, ts: float, duration_s: float, ffmpeg_exe: str
) -> tuple[Image.Image, float, bool]:
    """按时间戳抽取单帧并做越界保护，返回 (RGB Image, 有效时间戳, 是否触发回退)。"""
    effective_ts = max(0.0, ts)
    clamped = False
    if duration_s > 0 and (effective_ts > duration_s or effective_ts > duration_s - 0.15):
        fallback_ts = max(0.0, duration_s - 1.0) if duration_s >= 1.0 else max(0.0, duration_s * 0.5)
        _warn(f"时间戳 {effective_ts:.2f}s 超出或接近视频末尾 ({duration_s:.2f}s)，已自动回退至 {fallback_ts:.2f}s")
        effective_ts = fallback_ts
        clamped = True

    data = _run_ffmpeg_single_frame(video_path, effective_ts, ffmpeg_exe, fast_seek=True)
    if not data and effective_ts > 5.0:
        _warn(f"时间戳 {effective_ts:.2f}s 快速定位输出为空，回退精准顺序解码重试")
        data = _run_ffmpeg_single_frame(video_path, effective_ts, ffmpeg_exe, fast_seek=False)
    if not data and effective_ts > 0.0:
        retry_ts = max(0.0, effective_ts - 0.5)
        _warn(f"时间戳 {effective_ts:.2f}s 抽帧输出为空，尝试回退至 {retry_ts:.2f}s 重试")
        data = _run_ffmpeg_single_frame(video_path, retry_ts, ffmpeg_exe, fast_seek=True)
        if data:
            effective_ts = retry_ts
            clamped = True

    if not data:
        raise RuntimeError(f"FFmpeg 未能在时间戳 {effective_ts:.2f}s 解码出图像帧")

    with Image.open(io.BytesIO(data)) as img:
        return img.convert("RGB"), effective_ts, clamped


def _is_uniform_neutral_line(
    rgb_line: np.ndarray, gray_line: np.ndarray, edge_ref: float | None = None
) -> tuple[bool, float]:
    """判断单行/单列是否为无内容纯黑/纯白/纯灰边缘，碰到文字或内容即返回 False。"""
    chroma = np.max(rgb_line, axis=1) - np.min(rgb_line, axis=1)
    if float(np.mean(chroma)) > EDGE_CHROMA_MEAN_MAX:
        return False, 0.0
    if float(np.percentile(chroma, 95)) > EDGE_CHROMA_P95_MAX:
        return False, 0.0

    ref = float(np.median(gray_line)) if edge_ref is None else edge_ref
    if float(np.std(gray_line)) > LINE_STD_MAX:
        return False, ref
    if edge_ref is not None and abs(float(np.mean(gray_line)) - edge_ref) > LINE_MEAN_DIFF_MAX:
        return False, ref

    outliers = int(np.sum(np.abs(gray_line - ref) > PIXEL_DIFF_THRESH))
    max_outliers = max(OUTLIER_MIN_PIXELS, int(len(gray_line) * OUTLIER_RATIO_MAX))
    if outliers > max_outliers:
        return False, ref
    return True, ref


def _scan_edge_1d(rgb: np.ndarray, gray: np.ndarray, axis: str, reverse: bool) -> int:
    """从指定侧向内扫描，返回首个内容行/列索引（或从末尾起算的内容开区间索引）。"""
    length = gray.shape[0] if axis == "y" else gray.shape[1]
    indices = range(length - 1, -1, -1) if reverse else range(length)
    edge_ref: float | None = None
    stopped_at = length if reverse else 0

    for idx in indices:
        if axis == "y":
            rgb_line = rgb[idx]
            gray_line = gray[idx]
        else:
            rgb_line = rgb[:, idx]
            gray_line = gray[:, idx]

        is_edge, ref = _is_uniform_neutral_line(rgb_line, gray_line, edge_ref)
        if not is_edge:
            stopped_at = idx + 1 if reverse else idx
            break
        if edge_ref is None:
            edge_ref = ref
    else:
        # 整张图在该方向均为纯色空边
        return 0 if reverse else length

    return stopped_at


def _single_frame_content_box(img: Image.Image) -> tuple[int, int, int, int] | None:
    rgb = np.asarray(img, dtype=np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    y1 = _scan_edge_1d(rgb, gray, "y", reverse=False)
    y2 = _scan_edge_1d(rgb, gray, "y", reverse=True)
    x1 = _scan_edge_1d(rgb, gray, "x", reverse=False)
    x2 = _scan_edge_1d(rgb, gray, "x", reverse=True)

    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def compute_union_crop_box(frames: list[Image.Image]) -> dict[str, Any]:
    """计算 4 帧并集安全裁剪框，含微边距抗锯齿保护（≤4px）与异常保底。"""
    w, h = frames[0].size
    boxes = [_single_frame_content_box(f) for f in frames]
    valid_boxes = [b for b in boxes if b is not None]

    if not valid_boxes:
        return {
            "box": (0, 0, w, h),
            "cropped": False,
            "fallback_reason": "all_frames_blank",
        }

    ux1 = min(b[0] for b in valid_boxes)
    uy1 = min(b[1] for b in valid_boxes)
    ux2 = max(b[2] for b in valid_boxes)
    uy2 = max(b[3] for b in valid_boxes)

    raw_cw = max(1, ux2 - ux1)
    raw_ch = max(1, uy2 - uy1)
    pad_x = min(SAFETY_MARGIN_MAX_PX, max(SAFETY_MARGIN_MIN_PX, int(round(raw_cw * SAFETY_MARGIN_RATIO))))
    pad_y = min(SAFETY_MARGIN_MAX_PX, max(SAFETY_MARGIN_MIN_PX, int(round(raw_ch * SAFETY_MARGIN_RATIO))))

    fx1 = max(0, ux1 - pad_x) if ux1 > 0 else 0
    fy1 = max(0, uy1 - pad_y) if uy1 > 0 else 0
    fx2 = min(w, ux2 + pad_x) if ux2 < w else w
    fy2 = min(h, uy2 + pad_y) if uy2 < h else h

    cw = fx2 - fx1
    ch = fy2 - fy1

    fallback_reason: str | None = None
    if cw <= 0 or ch <= 0:
        fallback_reason = "empty_crop_box"
    elif cw < w * MIN_KEEP_RATIO or ch < h * MIN_KEEP_RATIO:
        fallback_reason = "below_min_ratio_18pct"
    elif (w >= MIN_KEEP_PX and cw < MIN_KEEP_PX) or (h >= MIN_KEEP_PX and ch < MIN_KEEP_PX):
        fallback_reason = "below_min_px_200"
    elif (cw / ch) > MAX_ASPECT_RATIO or (cw / ch) < (1.0 / MAX_ASPECT_RATIO):
        fallback_reason = "extreme_aspect_ratio"

    if fallback_reason is not None:
        _warn(f"去边结果触发异常保底 ({fallback_reason}: {cw}x{ch})，已放弃裁剪保留原图 {w}x{h}")
        return {
            "box": (0, 0, w, h),
            "cropped": False,
            "fallback_reason": fallback_reason,
        }

    cropped = (fx1, fy1, fx2, fy2) != (0, 0, w, h)
    return {
        "box": (fx1, fy1, fx2, fy2),
        "cropped": cropped,
        "fallback_reason": None,
    }


def load_watermark_font(font_size: int) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, str]:
    """按 Windows 常用字体 -> 跨平台字体 -> Pillow 默认字体顺序回退加载。"""
    for font_path in FONT_CANDIDATES:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=font_size), font_path
            except Exception:
                continue
    return ImageFont.load_default(size=font_size), "PIL.ImageFont.load_default"


def compose_cover_grid(
    cropped_frames: list[Image.Image], timestamps: list[float]
) -> tuple[Image.Image, dict[str, Any]]:
    """保留原比例拼接 2×2 网格，限制最大 1920×2200，并在右下角渲染半透明时间戳。"""
    cw, ch = cropped_frames[0].size
    scale = min(
        1.0,
        (MAX_WIDTH - GAP_PX) / (cw * 2),
        (MAX_HEIGHT - GAP_PX) / (ch * 2),
    )
    cell_w = max(1, int(round(cw * scale)))
    cell_h = max(1, int(round(ch * scale)))

    if cell_w * 2 + GAP_PX > MAX_WIDTH:
        cell_w = (MAX_WIDTH - GAP_PX) // 2
    if cell_h * 2 + GAP_PX > MAX_HEIGHT:
        cell_h = (MAX_HEIGHT - GAP_PX) // 2

    canvas_w = cell_w * 2 + GAP_PX
    canvas_h = cell_h * 2 + GAP_PX
    canvas = Image.new("RGB", (canvas_w, canvas_h), DIVIDER_COLOR)

    positions = [
        (0, 0),
        (cell_w + GAP_PX, 0),
        (0, cell_h + GAP_PX),
        (cell_w + GAP_PX, cell_h + GAP_PX),
    ]
    for frame, (px, py) in zip(cropped_frames, positions):
        resized = frame if frame.size == (cell_w, cell_h) else frame.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (px, py))

    font_size = max(12, min(42, int(round(cell_h * 0.032))))
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    labels = [format_timestamp(ts) for ts in timestamps]
    # 极窄或极矮网格自适应缩放角标字体，避免跨格溢出
    chosen_layout: tuple[int, Any, str, int, int, int, int] | None = None
    for try_size in range(font_size, 7, -1):
        try_font, try_font_used = load_watermark_font(try_size)
        try_pad_x = max(4, round(try_size * 0.45))
        try_pad_y = max(2, round(try_size * 0.25))
        try_radius = max(3, round(try_size * 0.28))
        try_margin = max(4, min(max(8, round(min(cell_w, cell_h) * 0.022)), cell_w // 6, cell_h // 6))
        max_bw = 0
        max_bh = 0
        for lbl in labels:
            bx0, by0, bx1, by1 = draw.textbbox((0, 0), lbl, font=try_font)
            max_bw = max(max_bw, (bx1 - bx0) + try_pad_x * 2)
            max_bh = max(max_bh, (by1 - by0) + try_pad_y * 2)
        if max_bw + try_margin * 2 <= cell_w and max_bh + try_margin * 2 <= cell_h:
            chosen_layout = (try_size, try_font, try_font_used, try_pad_x, try_pad_y, try_radius, try_margin)
            break

    if chosen_layout is not None:
        font_size, font, font_used, pad_x, pad_y, radius, margin = chosen_layout
        for (px, py), label in zip(positions, labels):
            bx0, by0, bx1, by1 = draw.textbbox((0, 0), label, font=font)
            tw = bx1 - bx0
            th = by1 - by0
            box_w = tw + pad_x * 2
            box_h = th + pad_y * 2

            rx2 = px + cell_w - margin
            ry2 = py + cell_h - margin
            rx1 = rx2 - box_w
            ry1 = ry2 - box_h

            draw.rounded_rectangle([rx1, ry1, rx2, ry2], radius=radius, fill=BG_RGBA)
            text_x = rx1 + pad_x - bx0
            text_y = ry1 + pad_y - by0
            draw.text((text_x, text_y), label, font=font, fill=TEXT_RGBA)
    else:
        font_size = 0
        font_used = "skipped_cell_too_small"
        _warn(f"单格尺寸过小 ({cell_w}x{cell_h})，已跳过右下角时间戳角标绘制以防跨格溢出")

    final_img = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    meta = {
        "cell_size": [cell_w, cell_h],
        "output_size": [canvas_w, canvas_h],
        "font_size": font_size,
        "font_used": font_used,
        "labels": labels,
    }
    return final_img, meta


def _sanitize_cover_stem(stem: str) -> str:
    cleaned = _MD_UNSAFE_RE.sub("_", stem).strip("_")
    return cleaned or "cover"


def resolve_output_path(output_arg: str | None, note_path_arg: str | None) -> tuple[Path, Path | None]:
    """返回 (封面输出路径, 关联笔记路径或None)；推导封面名时自动清洗 Markdown 易裂图字符。"""
    if output_arg:
        out_p = Path(output_arg).expanduser().resolve()
        if _MD_UNSAFE_RE.search(out_p.name):
            _warn(f"显式指定的 --output 文件名含空格或 Markdown 特殊字符: {out_p.name}，引用时请使用返回的 markdown_image")
        return out_p, (Path(note_path_arg).expanduser().resolve() if note_path_arg else None)
    if note_path_arg:
        np_path = Path(note_path_arg).expanduser().resolve()
        safe_stem = _sanitize_cover_stem(np_path.stem)
        if safe_stem != np_path.stem:
            _warn(
                f"笔记文件名含空格或 Markdown 特殊字符 ({np_path.stem})，封面已规范化为 {safe_stem}_cover.jpg；"
                "请同步保持笔记文件名不含空格与 # % ( ) [ ] & 等字符"
            )
        return np_path.parent / "assets" / f"{safe_stem}_cover.jpg", np_path
    raise ValueError("必须指定 --output 或 --note-path 参数之一")


def _build_markdown_ref(output_path: Path, note_path: Path | None) -> tuple[str, str]:
    if note_path is not None:
        try:
            rel = output_path.relative_to(note_path.parent).as_posix()
            rel_path = f"./{rel}" if not rel.startswith(".") else rel
        except ValueError:
            rel_path = f"./assets/{output_path.name}"
    elif output_path.parent.name == "assets":
        rel_path = f"./assets/{output_path.name}"
    else:
        rel_path = f"./{output_path.name}"
    # 仅对路径中可能破坏 CommonMark/Typora 的字符做百分号编码，保留中文与常规标点可读性
    encoded = "".join(quote(ch, safe="/._-~") if _MD_UNSAFE_RE.match(ch) else ch for ch in rel_path)
    return encoded, f"![核心画面导览]({encoded})"


def generate_cover_grid(
    *,
    video_input: str | Path,
    timestamps_raw: list[str],
    output_path: Path,
    note_path: Path | None = None,
    ffmpeg_exe: str | None = None,
) -> dict[str, Any]:
    """执行完整封面拼图流程并原子保存 JPG。"""
    ff_exe = resolve_ffmpeg(ffmpeg_exe)
    video_path = resolve_video_input(video_input)
    probe = probe_video_info(video_path, ff_exe)
    timestamps = parse_timestamps_arg(timestamps_raw)

    extracted: list[tuple[Image.Image, float]] = []
    any_clamped = False
    for ts in timestamps:
        img, eff_ts, clamped = extract_frame_ffmpeg(video_path, ts, probe["duration_s"], ff_exe)
        extracted.append((img, eff_ts))
        any_clamped = any_clamped or clamped

    eff_list = [t for _, t in extracted]
    if eff_list != sorted(eff_list):
        _warn(f"越界/末尾重试后有效时间戳顺序发生变化，已重排为升序: {eff_list} -> {sorted(eff_list)}")
        extracted.sort(key=lambda item: item[1])

    raw_frames = [item[0] for item in extracted]
    effective_ts = [item[1] for item in extracted]

    base_size = raw_frames[0].size
    normalized_frames = [
        f if f.size == base_size else f.resize(base_size, Image.Resampling.LANCZOS) for f in raw_frames
    ]

    crop_info = compute_union_crop_box(normalized_frames)
    box = crop_info["box"]
    cropped_frames = [f.crop(box) for f in normalized_frames] if crop_info["cropped"] else normalized_frames

    grid_img, grid_meta = compose_cover_grid(cropped_frames, effective_ts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".jpg.tmp",
            dir=str(output_path.parent),
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
        grid_img.save(tmp_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    size_bytes = output_path.stat().st_size
    md_path, md_image = _build_markdown_ref(output_path, note_path)
    return {
        "ok": True,
        "video_path": str(video_path),
        "duration_s": probe["duration_s"],
        "source_size": list(base_size),
        "crop_box": list(box),
        "cropped": crop_info["cropped"],
        "crop_fallback_reason": crop_info["fallback_reason"],
        "clamped_timestamps": any_clamped,
        "effective_timestamps_s": [round(t, 3) for t in effective_ts],
        "labels": grid_meta["labels"],
        "cell_size": grid_meta["cell_size"],
        "output_size": grid_meta["output_size"],
        "font_size": grid_meta["font_size"],
        "font_used": grid_meta["font_used"],
        "output_path": str(output_path),
        "markdown_path": md_path,
        "markdown_image": md_image,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 2×2 高信息密度视频封面拼图")
    parser.add_argument("--video", required=True, help="原视频文件路径或包含 source.* 的提取目录")
    parser.add_argument(
        "--timestamps",
        required=True,
        nargs="+",
        help="4 个时间递增的关键时间戳（支持逗号或空格分隔，格式 HH:MM:SS / MM:SS / 秒数）",
    )
    parser.add_argument("--output", default=None, help="目标封面图片完整路径")
    parser.add_argument("--note-path", default=None, help="目标 Markdown 笔记路径（自动推导 assets/<stem>_cover.jpg）")
    parser.add_argument("--ffmpeg", default=None, help="显式指定 ffmpeg 可执行文件路径")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出执行结果")
    args = parser.parse_args(argv)

    try:
        out_path, note_path = resolve_output_path(args.output, args.note_path)
        result = generate_cover_grid(
            video_input=args.video,
            timestamps_raw=args.timestamps,
            output_path=out_path,
            note_path=note_path,
            ffmpeg_exe=args.ffmpeg,
        )
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(
                f"封面生成成功: {result['output_path']} "
                f"({result['output_size'][0]}x{result['output_size'][1]}, {result['size_kb']} KB)"
            )
        return 0
    except Exception as exc:
        _warn(f"封面拼图生成失败，请跳过 Markdown 顶部封面引用（勿写入死链）: {exc}")
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
