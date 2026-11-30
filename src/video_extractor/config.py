"""配置加载与日志脱敏模块（支持 config.local.toml 与环境变量合并）。"""
from __future__ import annotations

import copy
import os
import re
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "network": {
        "proxy": "",
        "hf_endpoint": "",
        "socket_timeout": 20,
        "retries": 3,
    },
    "cookies": {
        "mode": "none",  # none | cookies_file | cookies_from_browser
        "cookies_file": "",
        "browser": "chrome",
    },
    "asr": {
        "model": "small",
        "device": "auto",  # auto | cuda | cpu
        "language": "",
        "beam_size": 5,
        "vad_filter": True,
        "model_cache_dir": "",
    },
    "visual": {
        "scene_threshold": 15.0,
        "target_fps": 2.0,
        "interval_seconds": 15.0,
        "max_frames": 72,
        "phash_size": 8,
        "phash_threshold": 4,
        "pixel_change_guard_pct": 1.2,
        "dedupe_window": 3,
        "max_width": 960,
        "jpeg_quality": 85,
    },
    "fetcher": {
        "max_height": 720,
        "max_filesize_mb": 500,
        "sub_langs": ["zh-Hans", "zh", "zh-CN", "zh-Hant", "en"],
        "bili_upos_mirrors": [
            "upos-sz-mirror08c.bilivideo.com",
            "upos-sz-mirrorcos.bilivideo.com",
            "upos-sz-mirrorali.bilivideo.com",
            "upos-sz-mirrorhw.bilivideo.com",
            "upos-sz-mirroraliov.bilivideo.com",
            "upos-hz-mirrorakam.akamaized.net",
        ],
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def find_config_file(explicit_path: str | Path | None = None) -> Path | None:
    """按优先级查找本地配置文件：显式参数 > 当前工作目录 > 包工程根目录 > 用户配置目录。"""
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"指定的配置文件不存在: {p}")
        return p

    pkg_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path.cwd() / "config.local.toml",
        pkg_root / "config.local.toml",
        Path.home() / ".config" / "video-extractor" / "config.local.toml",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_config(explicit_path: str | Path | None = None) -> tuple[dict[str, Any], Path | None]:
    """加载默认配置并与 config.local.toml 及环境变量合并。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg_path = find_config_file(explicit_path)
    if cfg_path is not None:
        raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = _deep_merge(cfg, raw)

    # 环境变量按需兜底（不覆盖用户显式写入的 config.local.toml）
    if not cfg["network"]["hf_endpoint"] and os.environ.get("HF_ENDPOINT"):
        cfg["network"]["hf_endpoint"] = os.environ["HF_ENDPOINT"].strip()
    if not cfg["network"]["proxy"]:
        for env_k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
            if os.environ.get(env_k):
                cfg["network"]["proxy"] = os.environ[env_k].strip()
                break
    return cfg, cfg_path


def sanitize_text(text: str) -> str:
    """脱敏日志中的 URL 凭据与临时签名查询串，防止敏感信息落盘。"""
    text = re.sub(r'(?m)(Invoking http downloader on )"[^"]+"', r'\1"[media URL redacted]"', text)
    text = re.sub(r"(https?://[^\s?\]\)\'\"]+)\?[^\s\]\)\'\"]+", r"\1?[query redacted]", text)
    text = re.sub(r"(https?://)[^\s/@]+:[^\s/@]+@", r"\1[redacted]@", text)
    return text
