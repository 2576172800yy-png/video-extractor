"""双轨并发主控管线：拉取/探测 -> 并发执行 [文本轨(字幕优先/ASR兜底) || 视觉轨] -> 时间轴对齐打包。"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from video_extractor.asr import transcribe_audio
from video_extractor.fetcher import fetch_source
from video_extractor.media import extract_audio_wav, probe_video
from video_extractor.packager import write_outputs
from video_extractor.subtitles import parse_subtitle_file
from video_extractor.visual import extract_visual_assets


def _run_text_track(
    video_path: Path,
    work_dir: Path,
    subtitle_path: Path | None,
    has_audio: bool,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # 1. 字幕优先
    if subtitle_path is not None and subtitle_path.is_file():
        segments = parse_subtitle_file(subtitle_path)
        if segments:
            return {
                "route": "subtitle",
                "segments": segments,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

    # 2. 无可用字幕且无音轨 -> 跳过 ASR
    if not has_audio:
        return {
            "route": "skipped_no_audio",
            "segments": [],
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    # 3. 音频兜底：切 16kHz mono WAV + faster-whisper（CUDA 优先，推理期缺库自动降级 CPU）
    wav_path = work_dir / "_audio_16k.wav"
    wav_info = extract_audio_wav(video_path, wav_path)
    asr_cfg = cfg["asr"]
    asr_res = transcribe_audio(
        wav_path,
        model_name=str(asr_cfg.get("model", "small")),
        device_pref=str(asr_cfg.get("device", "auto")),
        language=str(asr_cfg.get("language", "")),
        beam_size=int(asr_cfg.get("beam_size", 5)),
        vad_filter=bool(asr_cfg.get("vad_filter", True)),
        model_cache_dir=str(asr_cfg.get("model_cache_dir", "")),
        hf_endpoint=str(cfg["network"].get("hf_endpoint", "")),
    )
    wav_path.unlink(missing_ok=True)
    return {
        "route": "asr",
        "wav_backend": wav_info["backend"],
        "asr_device": f"{asr_res['device']}/{asr_res['compute_type']}",
        "asr_fallback": asr_res["fallback"],
        "asr_fallback_reason": asr_res["fallback_reason"],
        "segments": asr_res["segments"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_pipeline(
    source: str,
    output_dir: str | Path,
    cfg: dict[str, Any],
    *,
    subtitle_file: str | Path | None = None,
    keep_work: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    t_total = time.perf_counter()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 阶段 1：拉取与字幕探测
    _emit("[1/4] 校验输入并拉取源素材...")
    source_info = fetch_source(source, work_dir, cfg, subtitle_file=subtitle_file)
    video_path = Path(source_info["video_path"])

    # 阶段 2：PyAV 探测（替代 ffprobe）
    _emit("[2/4] 探测音视频流信息...")
    t_probe = time.perf_counter()
    media_meta = probe_video(video_path)
    probe_s = round(time.perf_counter() - t_probe, 3)

    # 阶段 3：文本轨与视觉轨双轨并发
    _emit("[3/4] 并发执行文本轨与视觉轨...")
    vis_cfg = cfg["visual"]
    t_parallel = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_text = pool.submit(
            _run_text_track,
            video_path,
            work_dir,
            source_info.get("subtitle_path"),
            bool(media_meta.get("has_audio")),
            cfg,
        )
        fut_vis = pool.submit(
            extract_visual_assets,
            video_path,
            out_dir,
            duration_s=float(media_meta.get("duration_s") or 0.0),
            fps=float(media_meta.get("fps") or 0.0),
            scene_threshold=float(vis_cfg.get("scene_threshold", 15.0)),
            target_fps=float(vis_cfg.get("target_fps", 2.0)),
            interval_seconds=float(vis_cfg.get("interval_seconds", 15.0)),
            max_frames=int(vis_cfg.get("max_frames", 72)),
            phash_size=int(vis_cfg.get("phash_size", 8)),
            phash_threshold=int(vis_cfg.get("phash_threshold", 4)),
            pixel_change_guard_pct=float(vis_cfg.get("pixel_change_guard_pct", 1.2)),
            dedupe_window=int(vis_cfg.get("dedupe_window", 3)),
            max_width=int(vis_cfg.get("max_width", 960)),
            jpeg_quality=int(vis_cfg.get("jpeg_quality", 85)),
        )
        text_result = fut_text.result()
        visual_result = fut_vis.result()
    parallel_s = round(time.perf_counter() - t_parallel, 3)

    # 阶段 4：代码级时间轴对齐打包
    _emit("[4/4] 对齐时间轴并写入交付物...")
    t_pack = time.perf_counter()
    timings = {
        "fetch_s": source_info["elapsed_s"],
        "probe_s": probe_s,
        "text_track_s": text_result["elapsed_s"],
        "visual_track_s": visual_result["elapsed_s"],
        "parallel_wall_s": parallel_s,
        "package_s": 0.0,
        "total_s": 0.0,
    }
    artifacts = write_outputs(
        out_dir,
        source_info=source_info,
        media_meta=media_meta,
        text_result=text_result,
        visual_result=visual_result,
        timings=timings,
    )
    timings["package_s"] = round(time.perf_counter() - t_pack, 3)
    timings["total_s"] = round(time.perf_counter() - t_total, 3)

    # 回写最终耗时到 manifest.json
    m_data = json.loads(artifacts["manifest"].read_text(encoding="utf-8"))
    m_data["timings_s"] = timings
    artifacts["manifest"].write_text(json.dumps(m_data, ensure_ascii=False, indent=2), encoding="utf-8")

    if not keep_work:
        shutil.rmtree(work_dir, ignore_errors=True)
    _emit(f"[完成] 总耗时 {timings['total_s']}s | 文本={text_result['route']} | 帧数={visual_result['funnel']['final_frames']}")
    return m_data
