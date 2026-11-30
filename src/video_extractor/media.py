"""媒体探测与音视频处理分层引擎：PyAV 探测（免 ffprobe），ffmpeg 优先 + PyAV 自动降级。"""
from __future__ import annotations

import os
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
from PIL import Image


@dataclass
class FfmpegResolution:
    available: bool
    exe: str | None
    source: str | None
    error: str | None = None


def _check_ffmpeg_exe(exe: str) -> tuple[bool, str | None]:
    try:
        p = subprocess.run(
            [exe, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        if p.returncode == 0:
            return True, None
        return False, f"exit={p.returncode}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def resolve_ffmpeg() -> FfmpegResolution:
    """按环境变量 -> 系统 PATH -> imageio-ffmpeg 顺序探测并实测可用的 ffmpeg。"""
    candidates: list[tuple[str, str]] = []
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
    except Exception as exc:
        if not candidates:
            return FfmpegResolution(False, None, None, f"imageio-ffmpeg 探测失败: {exc}")

    seen: set[str] = set()
    last_err = "未找到可用的 ffmpeg"
    for exe, src in candidates:
        if exe in seen:
            continue
        seen.add(exe)
        ok, err = _check_ffmpeg_exe(exe)
        if ok:
            return FfmpegResolution(True, exe, src, None)
        last_err = f"{src} ({exe}) 启动失败: {err}"
    return FfmpegResolution(False, None, None, last_err)


def probe_video(path: str | Path) -> dict[str, Any]:
    """统一使用 PyAV 读取视频/音频流元数据，无需 ffprobe。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"媒体文件不存在: {p}")
    with av.open(str(p)) as container:
        duration_s = round(float(container.duration / av.time_base), 3) if container.duration else 0.0
        v_streams = [s for s in container.streams if s.type == "video"]
        a_streams = [s for s in container.streams if s.type == "audio"]
        v = v_streams[0] if v_streams else None
        a = a_streams[0] if a_streams else None
        fps = 0.0
        if v is not None:
            rate = v.average_rate or v.base_rate
            if rate:
                fps = round(float(rate), 3)
        return {
            "path": str(p),
            "bytes": p.stat().st_size,
            "container": container.format.name,
            "duration_s": duration_s,
            "has_video": bool(v_streams),
            "width": v.codec_context.width if v else None,
            "height": v.codec_context.height if v else None,
            "fps": fps,
            "vcodec": v.codec_context.name if v else None,
            "has_audio": bool(a_streams),
            "acodec": a.codec_context.name if a else None,
            "sample_rate": getattr(a.codec_context, "sample_rate", None) if a else None,
        }


def extract_audio_wav_pyav(src: str | Path, dst: str | Path) -> None:
    """纯 PyAV 降级方案：解码音轨并重采样为 16kHz 单声道 PCM WAV。"""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    with av.open(str(src)) as container, wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                wf.writeframes(rf.to_ndarray().tobytes())
        for rf in resampler.resample(None):
            wf.writeframes(rf.to_ndarray().tobytes())


def extract_audio_wav(src: str | Path, dst: str | Path, timeout: int = 180) -> dict[str, Any]:
    """优先使用可用的 ffmpeg 切 16kHz 单声道 WAV；不可用或失败时自动降级为 PyAV。"""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    ff = resolve_ffmpeg()
    if ff.available and ff.exe:
        try:
            p = subprocess.run(
                [
                    ff.exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(src_p),
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(dst_p),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
            if p.returncode == 0 and dst_p.is_file() and dst_p.stat().st_size > 44:
                return {"backend": f"ffmpeg ({ff.source})", "fallback": False}
        except Exception:
            pass

    extract_audio_wav_pyav(src_p, dst_p)
    return {
        "backend": "pyav",
        "fallback": True,
        "fallback_reason": ff.error or "ffmpeg failed",
    }


def remux_av_pyav(video_path: str | Path, audio_path: str | Path, out_path: str | Path) -> None:
    """无可用外部 ffmpeg 时，使用 PyAV 将分离的视频流与音频流无损合流为 MKV/MP4。"""
    with (
        av.open(str(video_path)) as vc,
        av.open(str(audio_path)) as ac,
        av.open(str(out_path), mode="w") as out,
    ):
        v_in = vc.streams.video[0]
        a_in = ac.streams.audio[0]
        v_out = out.add_stream_from_template(v_in)
        a_out = out.add_stream_from_template(a_in)

        for packet in vc.demux(v_in):
            if packet.dts is None:
                continue
            packet.stream = v_out
            out.mux(packet)

        for packet in ac.demux(a_in):
            if packet.dts is None:
                continue
            packet.stream = a_out
            out.mux(packet)


def mux_streams(video_path: str | Path, audio_path: str | Path, out_path: str | Path, timeout: int = 120) -> str:
    """合并分离的视频流与音频流：优先 ffmpeg copy，失败时自动降级 PyAV remux。"""
    ff = resolve_ffmpeg()
    if ff.available and ff.exe:
        try:
            p = subprocess.run(
                [
                    ff.exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(video_path),
                    "-i",
                    str(audio_path),
                    "-c",
                    "copy",
                    str(out_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
            if p.returncode == 0 and Path(out_path).is_file() and Path(out_path).stat().st_size > 0:
                return f"ffmpeg ({ff.source})"
        except Exception:
            pass
    remux_av_pyav(video_path, audio_path, out_path)
    return "pyav-remux"


def _resize_frame_rgb(frame: av.VideoFrame, max_width: int) -> Image.Image:
    img = frame.to_image().convert("RGB")
    if max_width > 0 and img.width > max_width:
        new_h = max(1, int(round(img.height * max_width / img.width)))
        img = img.resize((max_width, new_h), Image.Resampling.BILINEAR)
    return img


def _decode_frames_sequential(
    video_path: str | Path,
    targets: list[float],
    max_width: int = 960,
) -> list[dict[str, Any]]:
    cursor = 0
    results: list[dict[str, Any]] = []
    last_t: float | None = None
    last_frame: av.VideoFrame | None = None
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            t = float(frame.time)
            last_t = t
            last_frame = frame
            if cursor < len(targets) and t + 1e-4 >= targets[cursor]:
                img = _resize_frame_rgb(frame, max_width)
                results.append({"requested_s": targets[cursor], "decoded_s": round(t, 3), "image": img})
                while cursor < len(targets) and t + 1e-4 >= targets[cursor]:
                    cursor += 1
            if cursor >= len(targets):
                break
        if cursor == len(targets) - 1 and last_frame is not None and last_t is not None:
            if (targets[cursor] - last_t) <= 1.5:
                img = _resize_frame_rgb(last_frame, max_width)
                results.append({"requested_s": targets[cursor], "decoded_s": round(last_t, 3), "image": img})
    return results


def decode_frames_at_timestamps(
    video_path: str | Path,
    timestamps: list[float],
    max_width: int = 960,
    seek_threshold_s: float = 3.0,
) -> list[dict[str, Any]]:
    """使用 PyAV 按需 seek 跳关键帧解码指定时间戳的画面并缩放到目标宽度，失败时自动降级顺序解码。"""
    targets = sorted(set(max(0.0, round(float(t), 3)) for t in timestamps))
    if not targets:
        return []

    cursor = 0
    results: list[dict[str, Any]] = []
    last_t: float | None = None
    last_frame: av.VideoFrame | None = None

    try:
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            frame_iter = container.decode(stream)

            while cursor < len(targets):
                target = targets[cursor]
                need_seek = (last_t is None and target > seek_threshold_s) or (
                    last_t is not None and (target - last_t) > seek_threshold_s
                )
                pending_first: av.VideoFrame | None = None

                if need_seek:
                    seek_us = int(max(0.0, target - 0.15) * av.time_base)
                    container.seek(seek_us, backward=True, any_frame=False)
                    frame_iter = container.decode(stream)
                    for probe in frame_iter:
                        if probe.time is None:
                            continue
                        if float(probe.time) > target + 0.5:
                            back_us = int(max(0.0, target - 5.0) * av.time_base)
                            container.seek(back_us, backward=True, any_frame=False)
                            frame_iter = container.decode(stream)
                            for probe2 in frame_iter:
                                if probe2.time is None:
                                    continue
                                if float(probe2.time) > target + 0.5:
                                    return _decode_frames_sequential(video_path, targets, max_width=max_width)
                                pending_first = probe2
                                break
                        else:
                            pending_first = probe
                        break

                def _iter_current():
                    if pending_first is not None:
                        yield pending_first
                    yield from frame_iter

                matched_or_advanced = False
                for frame in _iter_current():
                    if frame.time is None:
                        continue
                    t = float(frame.time)
                    last_t = t
                    last_frame = frame
                    if t + 1e-4 >= targets[cursor]:
                        img = _resize_frame_rgb(frame, max_width)
                        results.append({"requested_s": targets[cursor], "decoded_s": round(t, 3), "image": img})
                        while cursor < len(targets) and t + 1e-4 >= targets[cursor]:
                            cursor += 1
                        matched_or_advanced = True
                        if cursor >= len(targets):
                            break
                        if (targets[cursor] - t) > seek_threshold_s:
                            break
                if not matched_or_advanced:
                    break

            if cursor == len(targets) - 1 and last_frame is not None and last_t is not None:
                if (targets[cursor] - last_t) <= 1.5:
                    img = _resize_frame_rgb(last_frame, max_width)
                    results.append({"requested_s": targets[cursor], "decoded_s": round(last_t, 3), "image": img})
        return results
    except av.AVError:
        return _decode_frames_sequential(video_path, targets, max_width=max_width)
