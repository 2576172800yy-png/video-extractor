"""本地 ASR 引擎：支持 RTX 4060 CUDA 加速，并在推理期缺 DLL/CUDA 异常时静默降级至 CPU int8。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any


def register_cuda_dll_dirs() -> list[str]:
    """扫描环境中的 nvidia/*/bin 并注册到 Windows DLL 搜索路径与 PATH。"""
    added: list[str] = []
    seen: set[str] = set()
    for base in list(sys.path):
        if not base:
            continue
        nvidia_root = Path(base) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for bin_dir in sorted(nvidia_root.glob("*/bin")):
            if not bin_dir.is_dir():
                continue
            s = str(bin_dir.resolve())
            if s in seen:
                continue
            seen.add(s)
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(s)
            os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")
            added.append(s)
    return added


def find_cached_model_dir(model_name: str, explicit_dir: str = "") -> Path | None:
    """优先查找本地已缓存的 faster-whisper 模型快照目录，避免重复下载。"""
    if explicit_dir:
        p = Path(explicit_dir).expanduser().resolve()
        if (p / "model.bin").is_file():
            return p

    hf_parent = Path.home() / ".cache" / "huggingface" / "hub" / f"models--Systran--faster-whisper-{model_name}" / "snapshots"
    if hf_parent.is_dir():
        for snap in sorted(hf_parent.iterdir()):
            if (snap / "model.bin").is_file():
                return snap
    return None


def _run_transcribe_once(
    audio_path: Path,
    model_ref: str,
    local_only: bool,
    device: str,
    compute_type: str,
    language: str | None,
    beam_size: int,
    vad_filter: bool,
) -> dict[str, Any]:
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    model = WhisperModel(
        model_ref,
        device=device,
        compute_type=compute_type,
        local_files_only=local_only,
    )
    load_s = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    # 注意：WhisperModel 在部分缺少 cublas/cudnn 的机器上初始化不报错，直到迭代 segments 才抛出 DLL 异常
    raw_segments, info = model.transcribe(
        str(audio_path),
        language=language or None,
        beam_size=beam_size,
        vad_filter=vad_filter,
        vad_parameters={"min_silence_duration_ms": 500} if vad_filter else None,
        word_timestamps=False,
    )
    segments: list[dict[str, Any]] = []
    for s in raw_segments:
        text = s.text.strip()
        if not text:
            continue
        segments.append(
            {
                "start": round(float(s.start), 3),
                "end": round(float(s.end), 3),
                "text": text,
            }
        )
    tx_s = round(time.perf_counter() - t1, 3)
    return {
        "device": device,
        "compute_type": compute_type,
        "load_s": load_s,
        "transcribe_s": tx_s,
        "detected_language": getattr(info, "language", None),
        "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
        "segments": segments,
    }


_NON_DEVICE_ERROR_MARKERS = (
    "invalid data found",
    "moov atom not found",
    "corrupt",
    "no such file",
    "could not open",
    "end of file",
    "averror",
)

_CUDA_DEVICE_ERROR_MARKERS = (
    "cuda",
    "cublas",
    "cudnn",
    "nvrtc",
    "curand",
    "cusparse",
    "cusolver",
    "out of memory",
    "oom",
    "dll",
    "shared object",
    ".so",
    "cannot be loaded",
    "is not found",
    "compute type",
    "float16",
    "gpu",
    "driver",
    "device",
)


def _is_cuda_device_error(exc: Exception) -> bool:
    """判断异常是否属于 CUDA / DLL / 显存等设备问题（而非音频损坏或缺失）。"""
    if isinstance(exc, (FileNotFoundError, IsADirectoryError, PermissionError)):
        return False
    msg = f"{type(exc).__name__}: {exc}".lower()
    if any(m in msg for m in _NON_DEVICE_ERROR_MARKERS):
        return False
    return any(m in msg for m in _CUDA_DEVICE_ERROR_MARKERS)


def transcribe_audio(
    audio_path: str | Path,
    *,
    model_name: str = "small",
    device_pref: str = "auto",
    language: str = "",
    beam_size: int = 5,
    vad_filter: bool = True,
    model_cache_dir: str = "",
    hf_endpoint: str = "",
) -> dict[str, Any]:
    """执行本地 ASR 转写；auto 模式下优先 CUDA float16，任何阶段失败自动静默降级至 CPU int8。"""
    audio_p = Path(audio_path)
    if not audio_p.is_file():
        raise FileNotFoundError(f"音频文件不存在: {audio_p}")

    register_cuda_dll_dirs()
    cached = find_cached_model_dir(model_name, model_cache_dir)
    if cached is not None:
        model_ref = str(cached)
        local_only = True
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    else:
        model_ref = model_name
        local_only = False
        if hf_endpoint:
            os.environ["HF_ENDPOINT"] = hf_endpoint

    import ctranslate2

    try:
        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        cuda_count = 0

    lang_arg = language.strip() or None
    fallback_reason: str | None = None

    if device_pref == "cpu" or (device_pref == "auto" and cuda_count <= 0):
        res = _run_transcribe_once(
            audio_p, model_ref, local_only, "cpu", "int8", lang_arg, beam_size, vad_filter
        )
        res["fallback"] = False
        res["fallback_reason"] = None
        return res

    # device_pref == "cuda" 或 auto 且检测到 CUDA 设备
    try:
        res = _run_transcribe_once(
            audio_p, model_ref, local_only, "cuda", "float16", lang_arg, beam_size, vad_filter
        )
        res["fallback"] = False
        res["fallback_reason"] = None
        return res
    except Exception as exc:
        if device_pref == "cuda" or not _is_cuda_device_error(exc):
            raise
        fallback_reason = f"{type(exc).__name__}: {exc}"
        res = _run_transcribe_once(
            audio_p, model_ref, local_only, "cpu", "int8", lang_arg, beam_size, vad_filter
        )
        res["fallback"] = True
        res["fallback_reason"] = fallback_reason
        return res
