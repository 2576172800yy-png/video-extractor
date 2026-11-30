"""视频与字幕拉取层：标准 yt-dlp + B 站分 P 规范化校验 + UPOS 镜像动态兜底 + 三档 Cookie 安全隔离。"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse, urlunparse

import requests

from video_extractor.config import sanitize_text
from video_extractor.media import mux_streams, resolve_ffmpeg

_BVID_RE = re.compile(r"/video/(BV[0-9A-Za-z]{10})(?:/|$)", re.I)


def looks_like_local_path(source: str) -> bool:
    """判断输入更像本地文件路径还是 URL（含 :// 交由 URL 校验）。"""
    s = source.strip()
    if not s or "://" in s:
        return False
    return True


def select_best_subtitle(sub_files: list[Path], sub_langs: list[str]) -> Path | None:
    """按 sub_langs 配置顺序匹配首选字幕，彻底替代按文件名字母序排序。"""
    if not sub_files:
        return None
    ext_rank = {".vtt": 0, ".srt": 1, ".json": 2}
    norm_langs = [lang.strip().lower() for lang in sub_langs if lang and lang.strip()]

    def _score(p: Path) -> tuple[int, int, int, str]:
        parts = p.stem.split(".")
        lang = parts[-1].lower() if len(parts) >= 2 else ""
        match_tier = 2
        lang_idx = len(norm_langs)
        for idx, target in enumerate(norm_langs):
            if lang == target:
                match_tier = 0
                lang_idx = idx
                break
            if lang and (lang.startswith(target + "-") or target.startswith(lang + "-") or target in lang):
                if match_tier > 1:
                    match_tier = 1
                    lang_idx = idx
        return (match_tier, lang_idx, ext_rank.get(p.suffix.lower(), 9), p.name.lower())

    return min(sub_files, key=_score)


def detect_platform(url: str) -> str:
    p = urlparse(url)
    host = (p.hostname or "").lower()
    if p.scheme not in ("http", "https"):
        raise ValueError(f"仅支持 HTTP/HTTPS 链接，收到: {url}")
    if host in ("bilibili.com", "www.bilibili.com", "m.bilibili.com", "b23.tv"):
        return "bilibili"
    if host in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"):
        return "youtube"
    if host in ("douyin.com", "www.douyin.com", "v.douyin.com"):
        return "douyin"
    return "generic"


def normalize_bili_provenance(url: str, meta: dict[str, Any]) -> dict[str, Any]:
    """保留并改进旧版 bili_source：规范化 B 站 BV 号与分 P 信息。"""
    parsed = urlparse(url)
    raw_p = parse_qs(parsed.query).get("p", ["1"])[0]
    try:
        page = max(1, int(raw_p))
    except (TypeError, ValueError):
        page = 1

    bvid = meta.get("id") or ""
    if not re.fullmatch(r"BV[0-9A-Za-z]{10}", str(bvid)):
        m = _BVID_RE.search(parsed.path)
        if m:
            bvid = m.group(1)

    webpage = meta.get("webpage_url") or url
    m_page = parse_qs(urlparse(webpage).query).get("p", [str(page)])[0]
    try:
        resolved_page = max(1, int(m_page))
    except (TypeError, ValueError):
        resolved_page = page

    return {
        "platform": "bilibili",
        "bvid": bvid,
        "page": resolved_page,
        "canonical_url": f"https://www.bilibili.com/video/{bvid}/?p={resolved_page}" if bvid else webpage,
    }


def _build_cookie_args(cfg: dict[str, Any]) -> list[str]:
    cookies_cfg = cfg["cookies"]
    mode = str(cookies_cfg.get("mode", "none")).lower()
    if mode == "none":
        return []
    if mode == "cookies_file":
        cfile = str(cookies_cfg.get("cookies_file", "")).strip()
        if not cfile:
            raise ValueError("cookies.mode='cookies_file' 但未配置 cookies_file 路径")
        cp = Path(cfile).expanduser().resolve()
        if not cp.is_file():
            raise FileNotFoundError(f"指定的 cookies_file 不存在: {cp}")
        return ["--cookies", str(cp)]
    if mode == "cookies_from_browser":
        browser = str(cookies_cfg.get("browser", "chrome")).strip() or "chrome"
        return ["--cookies-from-browser", browser]
    raise ValueError(f"不支持的 cookies.mode: {mode}")


def _run_ytdlp(args: list[str], cfg: dict[str, Any], timeout: int = 180) -> subprocess.CompletedProcess[bytes]:
    net = cfg["network"]
    base = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--ignore-config",
        "--no-cache-dir",
        "--no-playlist",
        "--socket-timeout",
        str(int(net.get("socket_timeout", 20))),
        "--retries",
        str(int(net.get("retries", 3))),
        "--fragment-retries",
        str(int(net.get("retries", 3))),
    ]
    if net.get("proxy"):
        base += ["--proxy", str(net["proxy"])]
    node = shutil.which("node")
    if node:
        base += ["--js-runtimes", f"node:{node}"]
    ff = resolve_ffmpeg()
    if ff.available and ff.exe:
        base += ["--ffmpeg-location", ff.exe]
    base += _build_cookie_args(cfg)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        base + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        env=env,
    )


def _format_ytdlp_error(stderr_text: str) -> str:
    clean = sanitize_text(stderr_text.strip())
    hints: list[str] = []
    low = clean.lower()
    if "dpapi" in low or "could not copy chrome cookie database" in low or "permission denied" in low:
        hints.append("Windows 下 Chrome/Edge 运行时会锁定或 DPAPI 加密 Cookie 数据库，建议改用 cookies_file 模式或先关闭浏览器。")
    if "sign in to confirm" in low or "429" in low:
        hints.append("触发平台反爬/限流，请在 config.local.toml 配置代理或 cookies_file，或改用本地视频输入。")
    if "fresh cookies" in low or "403" in low:
        hints.append("平台要求有效 Cookie（或 CDN 节点拒绝直连）。")
    tail = clean[-600:] if len(clean) > 600 else clean
    if hints:
        return f"{' '.join(hints)} | 原始日志: {tail}"
    return tail


def _download_with_upos_mirrors(
    url: str,
    dst: Path,
    mirrors: list[str],
    referer: str,
    max_bytes: int,
    proxy: str = "",
    total_timeout_s: float = 180.0,
) -> str:
    """用 B 站国内 UPOS 镜像域名轮询流式下载媒体并限制最大字节数与整文件总耗时。"""
    parsed = urlparse(url)
    candidates = [url]
    for host in mirrors:
        if host and host != parsed.hostname:
            candidates.append(urlunparse(parsed._replace(netloc=host)))

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Referer": referer,
        "Origin": "https://www.bilibili.com",
        "Accept": "*/*",
    }
    proxies = {"http": proxy, "https": proxy} if proxy else None
    overall_deadline = time.monotonic() + total_timeout_s
    last_err = "unknown"
    for cand in candidates:
        remaining = overall_deadline - time.monotonic()
        if remaining <= 0:
            if dst.exists():
                dst.unlink(missing_ok=True)
            raise TimeoutError(f"B 站 UPOS 下载超过总耗时上限 ({int(total_timeout_s)}s)")
        req_timeout = (min(15.0, remaining), min(45.0, remaining))
        try:
            with requests.get(cand, headers=headers, timeout=req_timeout, stream=True, proxies=proxies) as r:
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code} on {urlparse(cand).hostname}"
                    continue
                written = 0
                with dst.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if time.monotonic() > overall_deadline:
                            raise TimeoutError(f"B 站 UPOS 下载超过总耗时上限 ({int(total_timeout_s)}s)")
                        if not chunk:
                            continue
                        written += len(chunk)
                        if written > max_bytes:
                            raise ValueError(f"媒体流超过大小上限 ({max_bytes // (1024 * 1024)} MiB)")
                        f.write(chunk)
                if written > 0:
                    return urlparse(cand).hostname or "origin"
        except TimeoutError:
            if dst.exists():
                dst.unlink(missing_ok=True)
            raise
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if dst.exists():
                dst.unlink(missing_ok=True)
    raise RuntimeError(f"B 站 UPOS 镜像兜底全部失败: {last_err}")


def _bili_upos_fallback(
    meta: dict[str, Any],
    work_dir: Path,
    cfg: dict[str, Any],
    need_audio: bool,
) -> Path:
    """从元数据动态挑选最佳 ≤720p 视频流与音频流（不写死 format_id），经 UPOS 镜像下载并合流。"""
    formats = meta.get("formats") or []
    max_h = int(cfg["fetcher"].get("max_height", 720))
    max_bytes = int(cfg["fetcher"].get("max_filesize_mb", 500)) * 1024 * 1024
    mirrors = list(cfg["fetcher"].get("bili_upos_mirrors") or [])
    proxy = str(cfg["network"].get("proxy", ""))
    referer = meta.get("webpage_url") or "https://www.bilibili.com/"

    # 优先选合流；若为 DASH 分离流，则分别挑 <=max_h 最优视频与最优音频
    combined = [
        f for f in formats
        if f.get("url") and f.get("vcodec") not in (None, "none") and f.get("acodec") not in (None, "none")
        and (f.get("height") or 0) <= max_h
    ]
    if combined:
        best = max(combined, key=lambda f: (f.get("height") or 0, f.get("tbr") or 0))
        out_path = work_dir / f"source.{best.get('ext') or 'mp4'}"
        _download_with_upos_mirrors(best["url"], out_path, mirrors, referer, max_bytes, proxy)
        return out_path

    v_cands = [
        f for f in formats
        if f.get("url") and f.get("vcodec") not in (None, "none") and (f.get("height") or 0) <= max_h
    ]
    if not v_cands:
        v_cands = [f for f in formats if f.get("url") and f.get("vcodec") not in (None, "none")]
    if not v_cands:
        raise RuntimeError("元数据中未找到任何可用的视频流")
    v_best = max(v_cands, key=lambda f: (f.get("height") or 0, f.get("tbr") or 0))
    v_tmp = work_dir / f"_v_tmp.{v_best.get('ext') or 'm4s'}"
    _download_with_upos_mirrors(v_best["url"], v_tmp, mirrors, referer, max_bytes, proxy)

    if not need_audio:
        final_v = work_dir / "source.mp4"
        v_tmp.rename(final_v)
        return final_v

    a_cands = [
        f for f in formats
        if f.get("url") and f.get("acodec") not in (None, "none") and f.get("vcodec") in (None, "none")
    ]
    if not a_cands:
        a_cands = [f for f in formats if f.get("url") and f.get("acodec") not in (None, "none")]
    if not a_cands:
        final_v = work_dir / "source.mp4"
        v_tmp.rename(final_v)
        return final_v

    a_best = max(a_cands, key=lambda f: f.get("abr") or f.get("tbr") or 0)
    a_tmp = work_dir / f"_a_tmp.{a_best.get('ext') or 'm4s'}"
    merged = work_dir / "source.mkv"
    try:
        _download_with_upos_mirrors(a_best["url"], a_tmp, mirrors, referer, max_bytes, proxy)
        mux_streams(v_tmp, a_tmp, merged)
    except Exception:
        v_tmp.unlink(missing_ok=True)
        a_tmp.unlink(missing_ok=True)
        merged.unlink(missing_ok=True)
        raise
    v_tmp.unlink(missing_ok=True)
    a_tmp.unlink(missing_ok=True)
    return merged


def fetch_source(
    source: str,
    work_dir: Path,
    cfg: dict[str, Any],
    *,
    subtitle_file: str | Path | None = None,
) -> dict[str, Any]:
    """统一输入处理：支持本地文件或公开 URL，返回媒体路径、字幕路径（如有）与精简元信息。"""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)

    explicit_sub: Path | None = None
    if subtitle_file:
        explicit_sub = Path(subtitle_file).expanduser().resolve()
        if not explicit_sub.is_file():
            raise FileNotFoundError(f"指定的字幕文件不存在: {explicit_sub}")

    # 1. 本地文件直通与不存在本地路径拦截（不复制大媒体）
    candidate_local = Path(source).expanduser()
    if candidate_local.is_file():
        return {
            "is_local": True,
            "platform": "local",
            "title": candidate_local.stem,
            "canonical_url": None,
            "video_path": candidate_local.resolve(),
            "subtitle_path": explicit_sub,
            "sub_source": "local_file" if explicit_sub else None,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "backend": "local-file",
        }
    if candidate_local.is_dir():
        raise IsADirectoryError(f"输入路径是目录而非视频文件: {source}")
    if looks_like_local_path(source):
        raise FileNotFoundError(f"本地文件不存在: {source}")

    # 2. 在线 URL 模式
    plat = detect_platform(source)
    sub_lang_list = list(cfg["fetcher"].get("sub_langs") or ["zh-Hans", "zh", "en"])
    sub_langs = ",".join(sub_lang_list)

    # Step 2a: 探测元数据 + 尝试下载字幕（不下载视频）
    sub_dir = work_dir / "_subs"
    sub_dir.mkdir(parents=True, exist_ok=True)
    p_meta = _run_ytdlp(
        [
            "--dump-single-json",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs",
            sub_langs,
            "--skip-download",
            "-o",
            str(sub_dir / "sub.%(ext)s"),
            source,
        ],
        cfg,
        timeout=60,
    )
    if p_meta.returncode != 0 or not p_meta.stdout.strip():
        err_msg = _format_ytdlp_error(p_meta.stderr.decode("utf-8", errors="replace"))
        raise RuntimeError(f"元数据/字幕探测失败 ({plat}): {err_msg}")

    meta = json.loads(p_meta.stdout.decode("utf-8", errors="replace"))
    bili_info = normalize_bili_provenance(source, meta) if plat == "bilibili" else None
    canonical_url = bili_info["canonical_url"] if bili_info else (meta.get("webpage_url") or source)

    sub_files = [p for p in sub_dir.glob("*") if p.is_file() and p.suffix.lower() in (".vtt", ".srt", ".json")]
    chosen_sub: Path | None = explicit_sub if explicit_sub is not None else select_best_subtitle(sub_files, sub_lang_list)

    # Step 2b: 拉取媒体（<=720p；若已有字幕则不强制音频，但默认拉音视频以便兼容）
    max_h = int(cfg["fetcher"].get("max_height", 720))
    max_mb = int(cfg["fetcher"].get("max_filesize_mb", 500))
    fmt_expr = (
        f"bv*[height<={max_h}]+ba/b[height<={max_h}]/bv*+ba/b"
        if chosen_sub is None
        else f"bv*[height<={max_h}]+ba/bv*[height<={max_h}]/b[height<={max_h}]/b"
    )
    media_tpl = str(work_dir / "source.%(ext)s")
    p_dl = _run_ytdlp(
        [
            "-f",
            fmt_expr,
            "--max-filesize",
            f"{max_mb}M",
            "--no-progress",
            "-o",
            media_tpl,
            source,
        ],
        cfg,
        timeout=240,
    )

    downloaded = [
        p for p in work_dir.glob("source.*") if p.is_file() and p.suffix.lower() not in (".part", ".ytdl", ".vtt", ".srt")
    ]
    backend_used = "yt-dlp"
    if p_dl.returncode == 0 and len(downloaded) == 1:
        video_path = downloaded[0]
    elif plat == "bilibili":
        # 触发 B 站 UPOS 镜像动态兜底
        video_path = _bili_upos_fallback(meta, work_dir, cfg, need_audio=(chosen_sub is None))
        backend_used = "yt-dlp-meta+bili-upos-fallback"
    else:
        err_msg = _format_ytdlp_error(p_dl.stderr.decode("utf-8", errors="replace"))
        raise RuntimeError(f"媒体下载失败 ({plat}): {err_msg}")

    return {
        "is_local": False,
        "platform": plat,
        "title": meta.get("title") or video_path.stem,
        "uploader": meta.get("uploader"),
        "canonical_url": canonical_url,
        "bili_provenance": bili_info,
        "video_path": video_path,
        "subtitle_path": chosen_sub,
        "sub_source": "platform_sub" if (chosen_sub and not subtitle_file) else ("local_file" if chosen_sub else None),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "backend": backend_used,
    }
