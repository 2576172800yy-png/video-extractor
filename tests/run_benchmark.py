"""样本量化验收脚本：支持外部传入样本或环境变量，未传入时自动生成合成视频跑通全流程。"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image, ImageDraw

from video_extractor.asr import transcribe_audio
from video_extractor.config import load_config
from video_extractor.pipeline import run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH_OUT = REPO_ROOT / "benchmark_runs"


def _write_synthetic_video(
    video_path: Path,
    *,
    duration_s: int,
    fps: int = 4,
    with_audio: bool = False,
) -> None:
    """使用 Pillow + PyAV 现场生成轻量合成测试视频，不依赖任何外部样本。"""
    width, height = 640, 360
    colors = [(32, 68, 128), (38, 112, 74), (138, 62, 44)]
    with av.open(str(video_path), mode="w") as container:
        v_stream = container.add_stream("libx264", rate=fps)
        v_stream.width = width
        v_stream.height = height
        v_stream.pix_fmt = "yuv420p"

        a_stream = None
        if with_audio:
            a_stream = container.add_stream("aac", rate=16000)
            a_stream.layout = "mono"

        total_frames = duration_s * fps
        seg_len = max(1, total_frames // len(colors))
        for idx in range(total_frames):
            page_idx = min(len(colors) - 1, idx // seg_len)
            img = Image.new("RGB", (width, height), colors[page_idx])
            draw = ImageDraw.Draw(img)
            draw.rectangle([40, 40, width - 40, height - 40], outline=(235, 235, 235), width=3)
            draw.text((70, 90), f"SLIDE {page_idx + 1}", fill=(255, 255, 255))
            draw.text((70, 150), f"T = {idx / fps:.1f}s", fill=(255, 220, 80))
            frame = av.VideoFrame.from_image(img)
            for pkt in v_stream.encode(frame):
                container.mux(pkt)
        for pkt in v_stream.encode():
            container.mux(pkt)

        if a_stream is not None:
            sr = 16000
            chunk_samples = 1024
            total_samples = duration_s * sr
            for start in range(0, total_samples, chunk_samples):
                n = min(chunk_samples, total_samples - start)
                t_arr = (np.arange(n, dtype=np.float32) + start) / sr
                # 极低幅值静音级信号（VAD 会过滤，避免无意义幻觉）
                pcm = (np.sin(2 * math.pi * 220.0 * t_arr) * 0.001).astype(np.float32)
                aframe = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="fltp", layout="mono")
                aframe.sample_rate = sr
                for pkt in a_stream.encode(aframe):
                    container.mux(pkt)
            for pkt in a_stream.encode():
                container.mux(pkt)


def _generate_synthetic_samples(synth_dir: Path) -> list[dict[str, Any]]:
    synth_dir.mkdir(parents=True, exist_ok=True)
    ppt_mp4 = synth_dir / "synth_ppt.mp4"
    ppt_vtt = synth_dir / "synth_ppt.vtt"
    av_mp4 = synth_dir / "synth_screen_audio.mp4"

    _write_synthetic_video(ppt_mp4, duration_s=24, fps=4, with_audio=False)
    ppt_vtt.write_text(
        "WEBVTT\n\n"
        "00:01.000 --> 00:06.000\n第一页合成幻灯片说明。\n\n"
        "00:09.000 --> 00:14.000\n第二页合成幻灯片说明。\n\n"
        "00:17.000 --> 00:22.000\n第三页合成幻灯片说明。\n",
        encoding="utf-8",
    )
    _write_synthetic_video(av_mp4, duration_s=10, fps=4, with_audio=True)

    return [
        {"id": "synth_ppt", "source": str(ppt_mp4), "subtitle_file": str(ppt_vtt)},
        {"id": "synth_screen_audio", "source": str(av_mp4), "subtitle_file": None},
    ]


def _parse_sample_arg(raw: str) -> dict[str, Any]:
    if "=" not in raw:
        raise ValueError(f"--sample 格式应为 ID=SOURCE[::SUBTITLE]，收到: {raw}")
    sample_id, rest = raw.split("=", 1)
    sample_id = sample_id.strip()
    if not sample_id:
        raise ValueError(f"--sample 缺少 ID: {raw}")
    if "::" in rest:
        source, sub = rest.split("::", 1)
        return {"id": sample_id, "source": source.strip(), "subtitle_file": sub.strip() or None}
    return {"id": sample_id, "source": rest.strip(), "subtitle_file": None}


def _load_samples(args: argparse.Namespace, out_root: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    json_path = args.samples_json or os.environ.get("VEXT_BENCHMARK_SAMPLES_JSON", "").strip()
    if json_path:
        p = Path(json_path).expanduser().resolve()
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"samples JSON 必须是数组: {p}")
        samples.extend(loaded)
    if args.sample:
        for raw in args.sample:
            samples.append(_parse_sample_arg(raw))
    if not samples:
        samples = _generate_synthetic_samples(out_root / "_synthetic_inputs")
    return samples


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="video-extractor 样本量化验收脚本")
    parser.add_argument(
        "--sample",
        action="append",
        default=[],
        help="传入待测样本，格式 ID=SOURCE[::SUBTITLE]，可多次指定",
    )
    parser.add_argument(
        "--samples-json",
        default=None,
        help="从 JSON 文件加载样本列表（也可设置环境变量 VEXT_BENCHMARK_SAMPLES_JSON）",
    )
    parser.add_argument(
        "--wav",
        default=None,
        help="可选：传入 16kHz WAV 路径额外记录单次 ASR 耗时（也可设置 VEXT_BENCHMARK_WAV）",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_BENCH_OUT),
        help="验收输出目录（默认 benchmark_runs）",
    )
    parser.add_argument("--keep-work", action="store_true", help="保留 _work 临时目录")
    args = parser.parse_args(argv)

    out_root = Path(args.output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    samples = _load_samples(args, out_root)

    cfg, _ = load_config()
    summary: dict[str, Any] = {"samples": [], "asr_wav": None}

    for item in samples:
        out_dir = out_root / item["id"]
        if out_dir.exists():
            shutil.rmtree(out_dir)

        print(f"=== Running {item['id']} ===", flush=True)
        manifest = run_pipeline(
            item["source"],
            out_dir,
            cfg,
            subtitle_file=item.get("subtitle_file"),
            keep_work=args.keep_work,
        )
        timeline_bytes = (out_dir / "timeline.md").stat().st_size
        manifest_bytes = (out_dir / "manifest.json").stat().st_size
        transcript_bytes = (out_dir / "transcript.txt").stat().st_size
        cookies_leaked = any(out_dir.rglob("*cookies*"))
        row = {
            "id": item["id"],
            "manifest": manifest,
            "deliverable_bytes": {
                "timeline_md": timeline_bytes,
                "manifest_json": manifest_bytes,
                "transcript_txt": transcript_bytes,
                "text_total": timeline_bytes + manifest_bytes,
            },
            "cookies_leaked": cookies_leaked,
            "work_dir_cleaned": not (out_dir / "_work").exists(),
        }
        summary["samples"].append(row)
        print(
            f"  DONE {item['id']}: total={manifest['timings_s']['total_s']}s "
            f"(visual={manifest['timings_s']['visual_track_s']}s) "
            f"route={manifest['routes']['text_route']} ({manifest['routes']['asr_device']}) "
            f"frames={manifest['visual_funnel']['candidates_decoded']}->{manifest['visual_funnel']['final_frames']} "
            f"sheets={manifest['visual_funnel']['contact_sheets']} "
            f"img_mib={round(manifest['visual_bytes']['all_images_total']/1048576, 2)} "
            f"work_cleaned={row['work_dir_cleaned']}",
            flush=True,
        )

    wav_arg = args.wav or os.environ.get("VEXT_BENCHMARK_WAV", "").strip()
    if wav_arg:
        wav_p = Path(wav_arg).expanduser().resolve()
        if wav_p.is_file():
            t0 = time.perf_counter()
            asr_res = transcribe_audio(wav_p, device_pref="auto", language="zh", vad_filter=True)
            summary["asr_wav"] = {
                "file": wav_p.name,
                "wall_s": round(time.perf_counter() - t0, 3),
                "device": asr_res["device"],
                "compute_type": asr_res["compute_type"],
                "load_s": asr_res["load_s"],
                "transcribe_s": asr_res["transcribe_s"],
                "fallback": asr_res["fallback"],
                "segments": len(asr_res["segments"]),
            }

    out_json = out_root / "benchmark_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BENCHMARK SAVED:", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
