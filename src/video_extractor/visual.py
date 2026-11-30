"""视觉轨引擎：PySceneDetect + 低频保底 + pHash 窗口去重（含像素保护门）+ 硬上限截断 + 3x3 拼贴墙。"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scenedetect import ContentDetector, SceneManager, open_video

from video_extractor.media import decode_frames_at_timestamps


def _format_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


_format_mmss = _format_ts


def _load_watermark_font(size: int = 22) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """跨平台字体加载：优先 Pillow 内置可缩放默认字体，不写死任何系统绝对路径。"""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _detect_scene_times(video_path: Path, threshold: float, fps: float, target_fps: float) -> tuple[list[float], int]:
    frame_skip = 0
    if fps > 0 and target_fps > 0 and fps > target_fps:
        frame_skip = max(0, int(round(fps / target_fps)) - 1)
    video = open_video(str(video_path), backend="pyav")
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold))
    sm.detect_scenes(video, show_progress=False, frame_skip=frame_skip)
    scenes = sm.get_scene_list()
    times = [0.0]
    for start_t, _end_t in scenes[1:]:
        times.append(round(float(start_t.seconds), 3))
    return times, frame_skip


def _select_with_budget(
    items: list[dict[str, Any]],
    max_frames: int,
) -> list[dict[str, Any]]:
    """超过硬上限时必保首尾帧，其余按时间均匀分桶并在每桶中择优保留视觉变化分最高的帧。"""
    if len(items) <= max_frames or max_frames <= 0:
        return items
    if max_frames == 1:
        return [items[0]]
    if max_frames == 2:
        return [items[0], items[-1]]

    first = items[0]
    last = items[-1]
    middle = items[1:-1]
    buckets = max_frames - 2
    selected: list[dict[str, Any]] = [first]
    step = len(middle) / buckets
    for b in range(buckets):
        lo = int(math.floor(b * step))
        hi = int(math.floor((b + 1) * step))
        if hi <= lo:
            hi = lo + 1
        chunk = middle[lo:min(hi, len(middle))]
        if chunk:
            best = max(chunk, key=lambda x: (x.get("change_score", 0.0), -x["decoded_s"]))
            selected.append(best)
    selected.append(last)
    return selected


def _build_contact_sheets(
    frames_meta: list[dict[str, Any]],
    frames_dir: Path,
    sheets_dir: Path,
    jpeg_quality: int = 85,
) -> list[dict[str, Any]]:
    """生成 3x3 拼贴图墙，保持画面纵横比并在每格左上角标注 #序号 + 时间戳。"""
    sheets_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 640, 360
    cols, rows = 3, 3
    per_sheet = cols * rows
    font = _load_watermark_font(size=22)

    sheets_meta: list[dict[str, Any]] = []
    for sheet_idx, offset in enumerate(range(0, len(frames_meta), per_sheet), start=1):
        chunk = frames_meta[offset : offset + per_sheet]
        canvas = Image.new("RGB", (cell_w * cols, cell_h * rows), (18, 18, 18))
        draw = ImageDraw.Draw(canvas)
        for pos, fmeta in enumerate(chunk):
            r = pos // cols
            c = pos % cols
            x0, y0 = c * cell_w, r * cell_h
            with Image.open(frames_dir / fmeta["file"]) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((cell_w, cell_h), Image.Resampling.BILINEAR)
                paste_x = x0 + (cell_w - rgb.width) // 2
                paste_y = y0 + (cell_h - rgb.height) // 2
                canvas.paste(rgb, (paste_x, paste_y))

            label = f"#{fmeta['index']} {_format_ts(fmeta['decoded_s'])}"
            bbox = draw.textbbox((x0 + 10, y0 + 8), label, font=font)
            box_r = max(x0 + 168, bbox[2] + 10)
            box_b = max(y0 + 36, bbox[3] + 6)
            draw.rectangle([x0 + 4, y0 + 4, box_r, box_b], fill=(0, 0, 0))
            draw.text((x0 + 10, y0 + 8), label, fill=(255, 220, 60), font=font)
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(70, 70, 70))

            fmeta["sheet"] = f"contact_sheet_{sheet_idx:02d}.jpg"
            fmeta["grid"] = f"R{r + 1}C{c + 1}"

        sheet_name = f"contact_sheet_{sheet_idx:02d}.jpg"
        sheet_path = sheets_dir / sheet_name
        canvas.save(sheet_path, format="JPEG", quality=jpeg_quality)
        sheets_meta.append(
            {
                "file": sheet_name,
                "count": len(chunk),
                "first_index": chunk[0]["index"],
                "last_index": chunk[-1]["index"],
                "start_s": chunk[0]["decoded_s"],
                "end_s": chunk[-1]["decoded_s"],
                "bytes": sheet_path.stat().st_size,
            }
        )
    return sheets_meta


def dedupe_decoded_frames(
    decoded: list[dict[str, Any]],
    *,
    phash_size: int = 8,
    phash_threshold: int = 4,
    pixel_change_guard_pct: float = 1.2,
    dedupe_window: int = 3,
    scene_set: set[float] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """对候选帧执行滑动窗口 pHash + 像素变化保护门去重。

    只要候选帧与窗口内任意已保留帧同时满足 phash_dist <= phash_threshold
    且 changed_px_pct <= pixel_change_guard_pct，即判为重复并丢弃。
    """
    kept_items: list[dict[str, Any]] = []
    dropped_count = 0
    guard_count = 0
    s_set = scene_set or set()

    for item in decoded:
        img: Image.Image = item["image"]
        h = imagehash.phash(img, hash_size=phash_size)
        arr = np.asarray(img, dtype=np.int16)

        best_change = 100.0
        is_duplicate = False
        saw_guarded = False

        if kept_items:
            prev_arr = kept_items[-1]["_arr"]
            if prev_arr.shape == arr.shape:
                diff = np.abs(arr - prev_arr)
                best_change = float(
                    np.count_nonzero(np.max(diff, axis=2) >= 24) / (arr.shape[0] * arr.shape[1]) * 100.0
                )

            window = kept_items[-dedupe_window:] if dedupe_window > 0 else []
            for prev in window:
                dist = int(h - prev["_hash"])
                if dist <= phash_threshold:
                    p_arr = prev["_arr"]
                    if p_arr.shape == arr.shape:
                        p_diff = np.abs(arr - p_arr)
                        chg_pct = float(
                            np.count_nonzero(np.max(p_diff, axis=2) >= 24) / (arr.shape[0] * arr.shape[1]) * 100.0
                        )
                    else:
                        chg_pct = 100.0
                    if chg_pct <= pixel_change_guard_pct:
                        is_duplicate = True
                        break
                    saw_guarded = True

        if is_duplicate:
            dropped_count += 1
            continue

        if saw_guarded:
            guard_count += 1

        req_s = float(item.get("requested_s", item["decoded_s"]))
        src_tag = item.get("source") or ("scene" if round(req_s, 2) in s_set else "interval")
        kept_items.append(
            {
                "decoded_s": item["decoded_s"],
                "source": src_tag,
                "change_score": round(best_change, 3),
                "guarded": saw_guarded,
                "_image": img,
                "_hash": h,
                "_arr": arr,
            }
        )

    return kept_items, dropped_count, guard_count


def extract_visual_assets(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    duration_s: float,
    fps: float,
    scene_threshold: float = 15.0,
    target_fps: float = 2.0,
    interval_seconds: float = 15.0,
    max_frames: int = 72,
    phash_size: int = 8,
    phash_threshold: int = 4,
    pixel_change_guard_pct: float = 1.2,
    dedupe_window: int = 3,
    max_width: int = 960,
    jpeg_quality: int = 85,
) -> dict[str, Any]:
    """执行视觉轨全流程：场景检测 + 动态保底采样 + pHash/像素保护门去重 + 预算截断 + 拼贴图墙。"""
    t0 = time.perf_counter()
    vp = Path(video_path)
    out = Path(out_dir)
    frames_dir = out / "frames"
    sheets_dir = out / "sheets"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # 1. 场景切换检测
    scene_times, frame_skip = _detect_scene_times(vp, scene_threshold, fps, target_fps)

    # 2. 长视频动态放宽保底采样间隔
    eff_interval = float(interval_seconds)
    if duration_s > 0 and eff_interval > 0 and max_frames > 0:
        if (duration_s / eff_interval) > (max_frames * 0.75):
            eff_interval = max(eff_interval, round(duration_s / max(1.0, max_frames * 0.6), 1))

    interval_times: list[float] = []
    if duration_s > 0 and eff_interval > 0:
        count = int(duration_s // eff_interval) + 1
        interval_times = [round(i * eff_interval, 3) for i in range(count) if i * eff_interval < duration_s]

    # 合并并按 0.25s 粒度先合并过于贴近的候选时间戳，减少无效解码
    scene_set = set(round(t, 2) for t in scene_times)
    raw_targets = sorted(set(scene_times + interval_times))
    merged_targets: list[float] = []
    for t in raw_targets:
        if not merged_targets or (t - merged_targets[-1]) >= 0.25:
            merged_targets.append(t)

    # 3. 单遍 PyAV 解码候选帧并缩放
    decoded = decode_frames_at_timestamps(vp, merged_targets, max_width=max_width)
    if not decoded:
        raise RuntimeError("未能从视频中解码出任何有效画面帧")

    # 4. pHash 窗口去重 + 局部像素变化保护门
    kept_items, dropped_count, guard_count = dedupe_decoded_frames(
        decoded,
        phash_size=phash_size,
        phash_threshold=phash_threshold,
        pixel_change_guard_pct=pixel_change_guard_pct,
        dedupe_window=dedupe_window,
        scene_set=scene_set,
    )

    # 5. 硬上限预算截断
    after_dedupe_count = len(kept_items)
    final_items = _select_with_budget(kept_items, max_frames=max_frames)
    budget_dropped = after_dedupe_count - len(final_items)

    # 6. 落盘最终精简 JPG 帧
    frames_meta: list[dict[str, Any]] = []
    frames_bytes = 0
    for idx, item in enumerate(final_items, start=1):
        fname = f"frame_{idx:03d}.jpg"
        fpath = frames_dir / fname
        item["_image"].save(fpath, format="JPEG", quality=jpeg_quality)
        fsize = fpath.stat().st_size
        frames_bytes += fsize
        frames_meta.append(
            {
                "index": idx,
                "file": fname,
                "decoded_s": item["decoded_s"],
                "timestamp": _format_ts(item["decoded_s"]),
                "source": item["source"],
                "change_score": item["change_score"],
                "bytes": fsize,
            }
        )
        item.pop("_image", None)
        item.pop("_arr", None)
        item.pop("_hash", None)

    # 7. 生成 3x3 拼贴墙
    sheets_meta = _build_contact_sheets(frames_meta, frames_dir, sheets_dir, jpeg_quality=jpeg_quality)
    sheets_bytes = sum(s["bytes"] for s in sheets_meta)

    return {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "config": {
            "scene_threshold": scene_threshold,
            "frame_skip": frame_skip,
            "effective_interval_s": eff_interval,
            "max_frames": max_frames,
            "phash_size": phash_size,
            "phash_threshold": phash_threshold,
            "pixel_change_guard_pct": pixel_change_guard_pct,
        },
        "funnel": {
            "scene_detected": len(scene_times),
            "candidates_decoded": len(decoded),
            "dedupe_dropped": dropped_count,
            "pixel_guard_kept": guard_count,
            "after_dedupe": after_dedupe_count,
            "budget_dropped": budget_dropped,
            "final_frames": len(frames_meta),
            "contact_sheets": len(sheets_meta),
        },
        "bytes": {
            "frames_total": frames_bytes,
            "sheets_total": sheets_bytes,
            "all_images_total": frames_bytes + sheets_bytes,
        },
        "frames": frames_meta,
        "sheets": sheets_meta,
    }
