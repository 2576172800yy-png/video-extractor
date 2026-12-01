# 子工具原理、参数基线与跨机环境边界（video-extractor）

本文档基于 `video-extractor`（`pyproject.toml` 与 `src/video_extractor/` 源码）逐项核对整理，固化 8 个核心子工具职责、已实测参数基线、上游 GitHub 来源及跨机私有配置边界。

---

## 一、8 个核心子工具清册与上游来源

| 子工具 | 模块位置 | 实测版本 / 协议 | 核心职责 | 关键参数基线 | 触发与降级条件 | GitHub 上游仓库 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `yt-dlp` | `fetcher.py` | `2026.11.23` (`Unlicense`) | 在线视频元数据探测、字幕下载与媒体流拉取 | `--ignore-config --no-cache-dir --no-playlist`；`max_height=720`；`max_filesize_mb=500`；`sub_langs=["zh-Hans","zh","zh-CN","zh-Hant","en"]`；`socket_timeout=20`、`retries=3` | 检测到 `http/https` URL 时触发；自动挂载 `--js-runtimes node:...` 解算 YouTube JS 挑战。若 B 站拉流失败，自动降级至 `_bili_upos_fallback` 轮询 6 个 UPOS 镜像流式下载 | [yt-dlp/yt-dlp](https://github.com/yt-dlp/yt-dlp) |
| `PyAV` (`av`) | `media.py` / `visual.py` | `16.1.0` (`BSD-3-Clause`) | 视频元数据探测（替代 `ffprobe`）、按时间戳关键帧跳读解码、音轨提取与无损合流兜底 | 依赖约束锁定 `av>=14.0.0,<17.0.0`；`seek_threshold_s=3.0`；`max_width=960`（`BILINEAR` 缩放）；`thread_type="AUTO"` | 所有视频必经 `probe_video()` 探测；视觉解码默认使用 `container.seek(target - 0.15s)` 关键帧跳读，遇 `av.AVError` 或 seek 过冲时自动降级为 `_decode_frames_sequential` 顺序解码；无外部 `ffmpeg` 时兜底 16kHz mono WAV 重采样与音视频 `remux` | [PyAV-Org/PyAV](https://github.com/PyAV-Org/PyAV) |
| `imageio-ffmpeg` | `media.py` / `fetcher.py` | `0.8.2` (`BSD-2-Clause`) | 提供免系统安装的内置 `ffmpeg` 二进制兜底 | 按 `IMAGEIO_FFMPEG_EXE` → 系统 `PATH` → `imageio_ffmpeg.get_ffmpeg_exe()` 顺序探测并实测 `-version` | 系统未安装全局 `ffmpeg` 时自动提供 `ffmpeg.exe` 给 `yt-dlp --ffmpeg-location`、WAV 抽取与音视频 `copy` 合流；若 `ffmpeg` 进程不可用则再降级为纯 PyAV | [imageio/imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) |
| `faster-whisper` | `asr.py` | `1.2.1` (`MIT`，底层 `ctranslate2==4.9.1`) | 无可用在线/本地字幕且含音轨时的本地语音转写 | `model="small"`、`device="auto"`、`beam_size=5`、`vad_filter=True`（`min_silence_duration_ms=500`）、`word_timestamps=False` | 仅当字幕轨未命中且 `has_audio=True` 时触发；优先查找本机 HF 缓存快照并设 `HF_HUB_OFFLINE=1`。`auto` 模式下优先 `cuda/float16`，在 `WhisperModel()` 或迭代 `segments` 阶段捕获设备/DLL 异常后静默降级 `cpu/int8` | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) |
| `PySceneDetect` | `visual.py` | `0.7.3` (`BSD-3-Clause`) | 基于内容变化的镜头/PPT 翻页切换检测 | `ContentDetector(threshold=15.0)`、`backend="pyav"`、按 `fps / target_fps`（`target_fps=2.0`）计算 `frame_skip` | 对每个视频必执行一次；对 60fps 视频自动跳过约 29 帧仅按 ~2fps 检测以大幅压缩耗时；输出 `[0.0] + 切换点` 并与动态保底间隔时间戳合并（`0.25s` 粒度去重） | [Breakthrough/PySceneDetect](https://github.com/Breakthrough/PySceneDetect) |
| `opencv-python-headless` | `visual.py`（`scenedetect` 底层） | `5.1.0.95` (`Apache 2.0`) | `PySceneDetect` 颜色空间转换与帧差计算底层引擎 | `pyproject.toml` 通过 `[tool.uv] exclude-dependencies = ["opencv-python"]` 排除完整 GUI 版 | 全程无头运行，不依赖桌面 GUI 库；`doctor` 检查同时存在完整版 `opencv-python` 与 headless 版时会报 `[WARN]` 提示清理 | [opencv/opencv-python](https://github.com/opencv/opencv-python) |
| `imagehash` | `visual.py` | `4.3.2` (`2-clause BSD`) | 候选关键帧感知哈希（pHash）滑动窗口视觉去重 | `phash_size=8`、`phash_threshold=4`、`dedupe_window=3` | 与 `numpy` 计算的像素变化率 `pixel_change_guard_pct=1.2%`（通道最大差值 `>= 24`）叠加使用；仅当同时满足 pHash 距离 `<= 4` 且像素变化率 `<= 1.2%` 时判重丢弃，防止翻页/弹窗等局部变化被误删 | [JohannesBuchner/imagehash](https://github.com/JohannesBuchner/imagehash) |
| `Pillow` | `visual.py` / `media.py` | `13.0.0` (`MIT-CMU`) | 帧缩放、单帧 JPEG 落盘与 3×3 拼贴图墙合成 | `max_width=960`、`jpeg_quality=85`；拼贴墙每格 `640×360`（3×3 共 `1920×1080`）、内建 `ImageFont.load_default(size=22)` 左上角黄字黑底水印 | 视觉轨末尾必经阶段；按 `frames_meta` 顺序每 9 帧拼出一张 `contact_sheet_XX.jpg`，并在 `timeline.md` 中记录 `sheet` 与 `R{r}C{c}` 坐标 | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) |

---

## 二、核心算法与避坑参数基线（已固化）

1. **依赖版本锁与双份 OpenCV 防护**：
   - `pyproject.toml` 锁死 `av>=14.0.0,<17.0.0`（当前 `16.1.0`），避开 `av 19.x` 与 `faster-whisper 1.2.1` 的兼容性冲突。
   - `[tool.uv] exclude-dependencies = ["opencv-python"]` 防止 `scenedetect` 顺带拉入完整版 `opencv-python`；若用户用常规 `pip` 安装，需卸载 `opencv-python` 后重装 `opencv-python-headless`。
2. **CUDA 可选与推理期静默降级**：
   - `[project.optional-dependencies].cuda` 仅作可选扩展（`nvidia-cublas-cu12`、`nvidia-cudnn-cu12`、`nvidia-cuda-nvrtc-cu12`），默认安装保持轻量 CPU 即可运行。
   - Windows 下通过 `register_cuda_dll_dirs()` 把 `nvidia/*/bin` 注册进 `os.add_dll_directory()` 与 `PATH`。
   - **关键坑点**：部分机器缺少 `cublas64_12.dll` / `cudnn_ops64_9.dll` 时，`WhisperModel(...)` 初始化阶段并不报错，直到迭代 `model.transcribe()` 返回的 `segments` 生成器才抛出异常；因此 `asr.py` 将模型加载与迭代全部包在 `_run_transcribe_once()` 内捕获，并通过 `_is_cuda_device_error()` 区分设备/DLL 错误与音频损坏，仅对前者在 `auto` 模式下自动静默降级 `cpu / int8`。
3. **视觉轨漏斗管线**：
   - **场景检测 + 跳帧**：`ContentDetector(threshold=15.0)` + `target_fps=2.0` 跳帧扫描。
   - **动态保底采样**：默认 `interval_seconds=15.0`；若长视频预估保底帧数超过 `max_frames * 0.75`，自动放宽间隔至 `duration_s / (max_frames * 0.6)`，确保后半段不失采样。
   - **双条件窗口去重**：`dedupe_window=3` 滑动窗口内同时判断 `phash_dist <= 4` 与 `pixel_change_guard_pct <= 1.2%`（避免 PPT 局部切字、代码滚动或角落弹窗在 pHash 接近时被误杀）。
   - **预算硬截断**：默认 `max_frames=72`；超出时必保首尾帧，中间按时间均分为 `70` 桶，每桶取 `change_score` 最高帧。
   - **关键帧跳读**：`decode_frames_at_timestamps()` 对间隔 `> 3.0s` 的目标调用 `container.seek(target - 0.15s, backward=True, any_frame=False)`，遇异常或过冲自动退回顺序解码。
4. **字幕优先与多格式清洗（`subtitles.py` + `fetcher.py`）**：
   - `select_best_subtitle()` 严格按 `fetcher.sub_langs` 顺序匹配（精确匹配 > 前缀匹配 > 扩展名 `.vtt > .srt > .json`），替代早期按文件名字母序排序导致误选英文的缺陷。
   - `_TS_PAIR_RE` 同时兼容 `HH:MM:SS.mmm`、`MM:SS.mmm` 与 SRT 逗号毫秒；`_clean_line()` 清除 `<c>` 等标签并执行 `html.unescape` + `\xa0` 归一化；`parse_vtt_or_srt()` 对 YouTube 常见滚动双行字幕做 `prev_lines[-k:] == cue_lines[:k]` 重叠去重；`merge_cues()` 按中英文句末标点（含英文句号 `.`）与 `1.2s` 间隔、`120` 字符上限合并短句。

---

## 三、跨机部署与本地私有配置边界（与通用原理隔离）

以下配置属于各运行环境的本机私有参数，不应硬编码进开源仓库代码或通用算法说明：

| 隔离项 | 推荐通用路径 / 配置方式 | 说明与隔离约定 |
| :--- | :--- | :--- |
| 纯英文虚拟环境 | Windows：`$env:USERPROFILE\.venvs\video-extractor`<br>macOS/Linux：`~/.venvs/video-extractor` | 避开源码父目录非 ASCII 路径在 Windows 下触发 `_ssl` / `imageio-ffmpeg` `0xC0000142` DLL 崩溃 |
| 本地模型缓存 | `~/.cache/huggingface/hub/models--Systran--faster-whisper-small`（或通过 `asr.model_cache_dir` 指定） | 命中时自动启用 `HF_HUB_OFFLINE=1`，无网可离线转写 |
| 本机私有配置 | 当前目录 / 仓库根目录 / `~/.config/video-extractor/config.local.toml` | 已被 `.gitignore` 忽略；用于填入本机 `[network].proxy`、`hf_endpoint` 与 `[cookies]` |
| Cookie 与风控兜底策略 | 推荐导出 Netscape 格式文件至 `~/.config/video-extractor/cookies.txt` | YouTube 429/人机校验或需抓 B 站登录态字幕时，在 `config.local.toml` 中设置 `cookies.mode = "cookies_file"`；遇强风控 403 且直连受限时，可先将视频下载到系统临时目录再以本地路径交给 `vext extract`，完成后清理临时视频 |
