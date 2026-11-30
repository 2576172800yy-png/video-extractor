"""开机自检模块：检测 Python、非 ASCII 路径风险、yt-dlp、ffmpeg/PyAV、Node、OpenCV、CUDA 与网络连通性。"""
from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import requests

from video_extractor.asr import find_cached_model_dir, register_cuda_dll_dirs
from video_extractor.config import load_config
from video_extractor.media import resolve_ffmpeg


def _is_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _install_hints() -> dict[str, str]:
    os_name = platform.system()
    if os_name == "Windows":
        return {
            "uv": 'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"',
            "node": "winget install OpenJS.NodeJS.LTS",
            "ffmpeg": "winget install Gyan.FFmpeg",
            "cuda": 'uv pip install --python "$env:USERPROFILE\\.venvs\\video-extractor\\Scripts\\python.exe" -e ".[cuda]"',
            "ascii_venv": 'uv venv --python 3.12 "$env:USERPROFILE\\.venvs\\video-extractor"',
        }
    if os_name == "Darwin":
        return {
            "uv": "curl -LsSf https://astral.sh/uv/install.sh | sh",
            "node": "brew install node",
            "ffmpeg": "brew install ffmpeg",
            "cuda": "macOS 不支持 NVIDIA CUDA，自动使用 CPU int8",
            "ascii_venv": 'uv venv --python 3.12 "$HOME/.venvs/video-extractor"',
        }
    return {
        "uv": "curl -LsSf https://astral.sh/uv/install.sh | sh",
        "node": "sudo apt-get update && sudo apt-get install -y nodejs",
        "ffmpeg": "sudo apt-get update && sudo apt-get install -y ffmpeg",
        "cuda": 'uv pip install --python "$HOME/.venvs/video-extractor/bin/python" -e ".[cuda]"',
        "ascii_venv": 'uv venv --python 3.12 "$HOME/.venvs/video-extractor"',
    }


def _check_cuda_runtime() -> dict[str, Any]:
    dll_dirs = register_cuda_dll_dirs()
    cuda_count = 0
    try:
        import ctranslate2

        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        return {"status": "WARN", "cuda_devices": 0, "detail": f"ctranslate2 查询失败: {exc}", "dll_dirs": dll_dirs}

    if cuda_count <= 0:
        return {"status": "WARN", "cuda_devices": 0, "detail": "未检测到 NVIDIA CUDA 设备，将使用 CPU int8", "dll_dirs": dll_dirs}

    lib_names = ["cublas64_12.dll", "cudnn_ops64_9.dll"] if platform.system() == "Windows" else ["libcublas.so.12", "libcudnn.so.9"]
    loaded: list[str] = []
    missing: list[str] = []
    for name in lib_names:
        try:
            ctypes.CDLL(name)
            loaded.append(name)
        except OSError:
            missing.append(name)

    if missing:
        return {
            "status": "WARN",
            "cuda_devices": cuda_count,
            "loaded": loaded,
            "missing": missing,
            "dll_dirs": dll_dirs,
            "detail": f"检测到 {cuda_count} 张 GPU，但缺少 {', '.join(missing)}；推理时将自动静默降级 CPU int8",
        }
    return {
        "status": "PASS",
        "cuda_devices": cuda_count,
        "loaded": loaded,
        "dll_dirs": dll_dirs,
        "detail": f"检测到 {cuda_count} 张 GPU，CUDA 运行库可正常加载",
    }


def run_doctor(config_path: str | Path | None = None) -> dict[str, Any]:
    cfg, resolved_cfg = load_config(config_path)
    hints = _install_hints()
    checks: list[dict[str, Any]] = []

    # 1. Python 版本与来源
    py_ver = platform.python_version()
    is_codex_cache = "codex-runtimes" in sys.executable.lower() or "codex-runtimes" in sys.base_prefix.lower()
    checks.append(
        {
            "name": "python",
            "status": "WARN" if is_codex_cache else "PASS",
            "value": f"{py_ver} ({sys.executable})",
            "detail": "警告：当前使用 Codex 运行时缓存 Python，建议改用 uv 安装独立官方 Python 3.12" if is_codex_cache else f"base_prefix={sys.base_prefix}",
        }
    )

    # 2. 非 ASCII（中文）路径风险检测
    ff = resolve_ffmpeg()
    path_targets = {
        "sys.executable": sys.executable,
        "sys.prefix": sys.prefix,
        "package_root": str(Path(__file__).resolve().parents[2]),
    }
    if ff.exe:
        path_targets["ffmpeg"] = ff.exe
    non_ascii_items = {k: v for k, v in path_targets.items() if not _is_ascii(v)}
    # 若仅工程源码目录含中文而 venv/ffmpeg 都在纯英文路径，则为 PASS(提示) 或 WARN；若 venv/ffmpeg 含中文，在 Windows 下直接 WARN/FAIL
    critical_non_ascii = {k: v for k, v in non_ascii_items.items() if k in ("sys.executable", "sys.prefix", "ffmpeg")}
    if platform.system() == "Windows" and critical_non_ascii:
        checks.append(
            {
                "name": "ascii_path",
                "status": "FAIL",
                "value": ", ".join(critical_non_ascii.keys()),
                "detail": f"Windows 下虚拟环境或 ffmpeg 位于非 ASCII 路径，极易触发 _ssl / 0xC0000142 DLL 崩溃！建议迁移至英文路径：{hints['ascii_venv']}",
            }
        )
    elif non_ascii_items:
        checks.append(
            {
                "name": "ascii_path",
                "status": "PASS",
                "value": "venv 与二进制均在纯英文路径",
                "detail": f"仅源码目录含非 ASCII 字符（{', '.join(non_ascii_items.keys())}），当前可安全运行",
            }
        )
    else:
        checks.append({"name": "ascii_path", "status": "PASS", "value": "全路径纯 ASCII", "detail": "无编码/DLL 路径风险"})

    # 3. 核心 Python 包核验
    pkg_versions: dict[str, str | None] = {}
    for pkg in ("yt-dlp", "faster-whisper", "av", "scenedetect", "ImageHash", "Pillow", "imageio-ffmpeg"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    # 核查 av 版本锁与真实 import 可加载性
    av_ver = pkg_versions.get("av") or ""
    av_major = int(av_ver.split(".")[0]) if av_ver and av_ver.split(".")[0].isdigit() else 0
    av_ver_ok = 14 <= av_major < 17
    av_import_err: str | None = None
    try:
        import av as _av  # noqa: F401
    except Exception as exc:
        av_import_err = f"{type(exc).__name__}: {exc}"
    av_ok = av_ver_ok and av_import_err is None
    if av_import_err:
        av_detail = f"import av 失败（{av_import_err}）"
    elif not av_ver_ok:
        av_detail = "版本不兼容！faster-whisper 1.2.x 需锁定 av>=14,<17"
    else:
        av_detail = "满足 av>=14,<17 且 import av 正常（兼作免 ffprobe 元数据探测与音频兜底引擎）"
    checks.append(
        {
            "name": "pyav",
            "status": "PASS" if av_ok else "FAIL",
            "value": av_ver or "missing",
            "detail": av_detail,
        }
    )

    try:
        has_full_cv = importlib.metadata.version("opencv-python")
    except importlib.metadata.PackageNotFoundError:
        has_full_cv = None
    try:
        has_headless_cv = importlib.metadata.version("opencv-python-headless")
    except importlib.metadata.PackageNotFoundError:
        has_headless_cv = None
    cv_import_ver: str | None = None
    cv_import_err: str | None = None
    try:
        import cv2

        cv_import_ver = getattr(cv2, "__version__", "unknown")
    except Exception as exc:
        cv_import_err = f"{type(exc).__name__}: {exc}"

    if cv_import_err:
        cv_status = "FAIL"
        cv_detail = f"import cv2 失败（{cv_import_err}），请重装 opencv-python-headless"
    elif has_headless_cv and not has_full_cv:
        cv_status = "PASS"
        cv_detail = "已使用轻量 opencv-python-headless 且 import cv2 正常"
    elif has_headless_cv or has_full_cv:
        cv_status = "WARN"
        cv_detail = "建议卸载完整版 opencv-python，仅保留 opencv-python-headless"
    else:
        cv_status = "FAIL"
        cv_detail = "未检测到 OpenCV，请安装 opencv-python-headless"

    checks.append(
        {
            "name": "opencv",
            "status": cv_status,
            "value": f"cv2={cv_import_ver or 'ERR'}, headless={has_headless_cv}, full={has_full_cv}",
            "detail": cv_detail,
        }
    )

    # 4. yt-dlp 与 Douyin 原生支持
    ytdlp_ver = pkg_versions.get("yt-dlp")
    douyin_ok = False
    try:
        from yt_dlp.extractor import list_extractors

        douyin_ok = any(e.IE_NAME.lower() == "douyin" for e in list_extractors())
    except Exception:
        pass
    if not ytdlp_ver:
        ytdlp_status = "FAIL"
        ytdlp_detail = "未安装 yt-dlp，无法拉取在线视频（仅可使用本地文件）"
    elif douyin_ok:
        ytdlp_status = "PASS"
        ytdlp_detail = "官方原生支持 B 站 / YouTube / Douyin"
    else:
        ytdlp_status = "WARN"
        ytdlp_detail = "当前 yt-dlp 未检测到原生 Douyin 提取器，建议升级至 yt-dlp>=2026.1.1"
    checks.append(
        {
            "name": "yt-dlp",
            "status": ytdlp_status,
            "value": f"{ytdlp_ver or 'missing'} (Douyin={douyin_ok})",
            "detail": ytdlp_detail,
        }
    )

    # 5. ffmpeg 可执行实测
    checks.append(
        {
            "name": "ffmpeg",
            "status": "PASS" if ff.available else "WARN",
            "value": f"{ff.source}: {ff.exe}" if ff.available else "不可用（将自动降级 PyAV）",
            "detail": "实测 -version 退出码 0（注：元数据探测已由 PyAV 替代 ffprobe）" if ff.available else f"{ff.error}；建议安装：{hints['ffmpeg']}",
        }
    )

    # 6. Node.js
    node_exe = shutil.which("node")
    node_ver = None
    if node_exe:
        try:
            p = subprocess.run([node_exe, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
            if p.returncode == 0:
                node_ver = p.stdout.strip()
        except Exception:
            pass
    checks.append(
        {
            "name": "node",
            "status": "PASS" if node_ver else "WARN",
            "value": f"{node_ver} ({node_exe})" if node_ver else "未检测到",
            "detail": "用于 yt-dlp 解算 YouTube JS 挑战" if node_ver else f"缺少 Node 可能导致 YouTube 提取失败，安装：{hints['node']}",
        }
    )

    # 7. CUDA & 本地 ASR 模型缓存
    cuda_info = _check_cuda_runtime()
    cuda_info.setdefault("value", f"{cuda_info.get('cuda_devices', 0)} device(s)")
    if cuda_info["status"] != "PASS" and cuda_info.get("cuda_devices", 0) > 0:
        cuda_info["fix_hint"] = hints["cuda"]
    checks.append({"name": "cuda", **cuda_info})

    model_name = str(cfg["asr"].get("model", "small"))
    cached_model = find_cached_model_dir(model_name, str(cfg["asr"].get("model_cache_dir", "")))
    checks.append(
        {
            "name": "asr_model_cache",
            "status": "PASS" if cached_model else "WARN",
            "value": str(cached_model) if cached_model else f"未命中本地 {model_name} 缓存",
            "detail": "离线可用" if cached_model else "首次无字幕转写时将联网下载模型",
        }
    )

    # 8. 网络与镜像连通性
    net_cfg = cfg["network"]
    proxy = str(net_cfg.get("proxy", ""))
    proxies = {"http": proxy, "https": proxy} if proxy else None
    hf_url = str(net_cfg.get("hf_endpoint") or "https://huggingface.co").rstrip("/")
    req_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "*/*",
    }
    net_results: dict[str, str] = {}
    net_codes: dict[str, int | None] = {}
    for label, test_url in [("bilibili", "https://api.bilibili.com/x/web-interface/nav"), ("hf", hf_url)]:
        try:
            with requests.get(
                test_url,
                headers=req_headers,
                timeout=5,
                proxies=proxies,
                allow_redirects=True,
                stream=True,
            ) as r:
                net_results[label] = f"HTTP {r.status_code}"
                net_codes[label] = r.status_code
        except Exception as exc:
            net_results[label] = f"ERR ({type(exc).__name__})"
            net_codes[label] = None

    all_ok = all(code is not None and code < 400 for code in net_codes.values())
    has_rate_limit = any(code in (403, 412, 429) for code in net_codes.values())
    if all_ok:
        net_status = "PASS"
        net_note = ""
    elif has_rate_limit:
        net_status = "WARN"
        net_note = "；触发站点风控或频率限制（403/412/429），请检查代理或配置 Cookie"
    else:
        net_status = "WARN"
        net_note = "；部分节点返回 5xx 或连接失败，请检查网络或代理配置"

    checks.append(
        {
            "name": "network",
            "status": net_status,
            "value": ", ".join(f"{k}={v}" for k, v in net_results.items()),
            "detail": f"proxy={proxy or 'system/direct'}, config={resolved_cfg or 'default'}{net_note}",
        }
    )

    has_fail = any(c["status"] == "FAIL" for c in checks)
    return {
        "os": f"{platform.system()} {platform.release()}",
        "overall": "FAIL" if has_fail else "READY",
        "config_file": str(resolved_cfg) if resolved_cfg else None,
        "checks": checks,
    }


def format_doctor_text(report: dict[str, Any]) -> str:
    lines = [
        f"=== video-extractor doctor ({report['os']}) | 状态: {report['overall']} ===",
        f"配置文件: {report['config_file'] or '(默认内置配置，未检测到 config.local.toml)'}",
        "",
    ]
    for c in report["checks"]:
        lines.append(f"[{c['status']:4s}] {c['name']:16s}: {c['value']}")
        lines.append(f"       -> {c['detail']}")
        if c.get("fix_hint"):
            lines.append(f"       -> 修复命令: {c['fix_hint']}")
    return "\n".join(lines)
