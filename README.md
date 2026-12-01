[简体中文](#简体中文) | [English](#english)

# video-extractor

> 面向 AI Agent 的跨平台双轨视频素材打包器（CLI 命令：`vext`）— 将公开视频链接或本地视频快速整理为时间轴对齐文稿（`timeline.md`）、3×3 关键帧拼贴墙（`sheets/`）、单帧高清图（`frames/`）与精简结构化摘要（`manifest.json`），**不内置大模型 API 调用**。

---

## 简体中文

### 1. 解决什么痛点

- **大幅降低多模态看图 Token 成本**：将视频切分为「带时间轴的 3×3 拼贴墙 + 按需单帧」，Agent 先读 `timeline.md` 与拼贴墙定位重点，仅在遇到密集代码或小字 PPT 时点开对应 `frames/frame_XXX.jpg`，避免整段视频或全量帧直接撑爆上下文。
- **跨平台拉流与本地环境踩坑兜底**：内置字幕优先与 rolling 重叠行去重、B 站 UPOS 镜像自动回退、`ffmpeg → imageio-ffmpeg → PyAV` 音视频处理降级链、CUDA 推理期缺库自动降级 CPU `int8`，以及 `vext doctor` 开机前置体检。

### 2. 架构与双轨流程

```mermaid
flowchart TD
    A["输入：公开 URL（B站/YouTube/抖音）或本地视频路径"] --> B["fetcher.py：拉取元数据、优先匹配字幕"]
    B --> C{"媒体下载成功？"}
    C -- "B站失败自动兜底" --> C1["UPOS 镜像轮询 + ffmpeg/PyAV 合流"]
    C -- "成功" --> D["media.py：PyAV 探测流信息（免 ffprobe）"]
    C1 --> D
    D --> E1["文本轨：subtitles.py 清洗 / asr.py 转写"]
    D --> E2["视觉轨：PySceneDetect + pHash/像素保护门去重 + 3x3 拼贴墙"]
    E1 --> F["packager.py：按关键帧中点时间窗对齐"]
    E2 --> F
    F --> G["输出 timeline.md / transcript.txt / sheets / frames / manifest.json"]
```

### 3. 安装与跨机避坑（推荐 `uv` + 纯英文路径）

> **Windows 关键避坑**：切勿将 Python 虚拟环境建在含中文或非 ASCII 字符的目录中，否则 Python `_ssl` 与 `imageio-ffmpeg` 子进程极易触发 `0xC0000142` DLL 初始化崩溃。

#### 前置可选工具

- **Python 3.12 / 3.13**（推荐通过 [uv](https://docs.astral.sh/uv/) 管理）
- **Node.js（推荐安装）**：用于 `yt-dlp` 解算 YouTube JS 挑战
  - Windows：`winget install OpenJS.NodeJS.LTS`
  - macOS：`brew install node`
  - Linux (Debian/Ubuntu)：`sudo apt-get update && sudo apt-get install -y nodejs`
- **FFmpeg（可选）**：系统已安装全局 `ffmpeg` 时自动优先调用；未安装时自动使用内置 `imageio-ffmpeg`，再不可用则降级为纯 `PyAV`。

#### 克隆与安装

```bash
git clone https://github.com/2576172800yy-png/video-extractor.git
cd video-extractor
```

- **Windows (PowerShell)**：
  ```powershell
  # 1. 创建纯英文路径虚拟环境
  uv venv --python 3.12 "$env:USERPROFILE\.venvs\video-extractor"

  # 2. 安装轻量核心依赖（默认 CPU int8 即可运行）
  uv pip install --python "$env:USERPROFILE\.venvs\video-extractor\Scripts\python.exe" -e .

  # 3. 可选：独立 NVIDIA 显卡用户如需 GPU 加速（约额外占用 1.9 GB；推理期缺库自动降级 CPU）
  uv pip install --python "$env:USERPROFILE\.venvs\video-extractor\Scripts\python.exe" -e ".[cuda]"
  ```
- **macOS / Linux (bash / zsh)**：
  ```bash
  uv venv --python 3.12 "$HOME/.venvs/video-extractor"
  uv pip install --python "$HOME/.venvs/video-extractor/bin/python" -e .
  # Linux 若具备 NVIDIA GPU，可改为：-e ".[cuda]"（macOS 自动使用 CPU int8）
  ```
- **常规 `pip` 用户防双份 OpenCV 提示**：上游 `scenedetect` 默认声明 `opencv-python`。若未使用 `uv`，建议安装后清理一次完整版 OpenCV，仅保留 `opencv-python-headless`：
  ```bash
  pip uninstall -y opencv-python && pip install --force-reinstall opencv-python-headless
  ```

### 4. 使用前必跑：`vext doctor` 开机体检与异常修复

首次安装或更换环境后，请先运行 `vext doctor` 检查本机环境：

```powershell
# Windows（macOS / Linux 替换为 "$HOME/.venvs/video-extractor/bin/vext" doctor）
& "$env:USERPROFILE\.venvs\video-extractor\Scripts\vext.exe" doctor
```

| 检查项 | `[WARN]` / `[FAIL]` 常见原因 | 修复方法（Windows / macOS / Linux） |
| :--- | :--- | :--- |
| `ascii_path` | Windows 下虚拟环境或 `ffmpeg` 位于含中文路径 | 将 venv 重建到纯英文目录（如 `$env:USERPROFILE\.venvs\video-extractor`） |
| `pyav` | `av` 版本不满足 `>=14,<17` 与 `faster-whisper` 冲突 | 使用 `uv pip install -e .` 重新解析依赖锁 |
| `opencv` | 同时装了 `opencv-python` 与 `opencv-python-headless` | 执行 `pip uninstall -y opencv-python && pip install --force-reinstall opencv-python-headless` |
| `yt-dlp` | 版本过旧或缺少原生平台提取器 | 升级 `yt-dlp>=2026.1.1` |
| `ffmpeg` | 未检测到可执行 `ffmpeg`（仅 `[WARN]`，会降级 `PyAV`） | Windows `winget install Gyan.FFmpeg` / macOS `brew install ffmpeg` / Linux `apt install ffmpeg` |
| `node` | 未安装 Node.js，YouTube JS 挑战可能失败 | 按第 3 节安装 Node.js LTS |
| `cuda` | 无独显或未安装 `[cuda]` 扩展（仅 `[WARN]`，不影响使用） | 无需处理，会自动降级 CPU `int8`；N 卡用户按需安装 `-e ".[cuda]"` |
| `asr_model_cache` | 本地尚无 `faster-whisper-small` 缓存 | 首次无字幕转写时自动联网下载；国内网络可配置 `hf_endpoint` |
| `network` | 站点返回 403/412/429 或连接超时 | 检查 `config.local.toml` 中的代理地址、HF 镜像或配置外部 Cookie |

### 5. 按本机情况个性化选配指南

底层通用底座（`yt-dlp`、`PyAV`、`PySceneDetect`、`ImageHash`、`Pillow`）已固化参数，跨机仅需按自身条件选择以下 4 项配置（复制 `config.example.toml` 为 `config.local.toml` 修改）：

| 选配环节 | 适用条件 | 推荐方案与说明 |
| :--- | :--- | :--- |
| **语音加速** | 拥有独立 NVIDIA 显卡且追求高吞吐 | 安装 `.[cuda]` 可选扩展（约 1.9 GB），设 `asr.device = "auto"`（优先 `cuda/float16`，遇 DLL/显存异常静默降级 `cpu/int8`） |
| **语音加速** | 无独显、macOS 或希望最小安装体积 | 直接使用默认轻量安装，保持 CPU `int8` 运行即可 |
| **音视频引擎** | 系统已有全局 `ffmpeg` | 自动优先调用系统 `ffmpeg` |
| **音视频引擎** | 零全局依赖或受限容器环境 | 自动优先内置 `imageio-ffmpeg`，仍不可用时自动降级为纯 `PyAV`（探测元数据已全程由 PyAV 替代 `ffprobe`） |
| **站点鉴权** | 仅提取本地视频或公开免登录视频流 | 保持 `cookies.mode = "none"` 裸跑模式 |
| **站点鉴权** | 需提取受限视频或平台登录态字幕 | 推荐导出 Netscape 格式文件到项目外路径并设 `cookies.mode = "cookies_file"`；Windows 下运行中的 Chrome/Edge 会锁定并 DPAPI 加密 Cookie 数据库，直接用 `cookies_from_browser` 易报错，建议优先使用独立 `cookies_file` |
| **国内网络与镜像** | 需要走本地代理或加速 HuggingFace 模型下载 | 在 `config.local.toml` 的 `[network]` 填入 `proxy`（如 `"http://127.0.0.1:7890"`）与 `hf_endpoint`（如 `"https://hf-mirror.com"`），或通过系统环境变量 `HTTPS_PROXY` / `HF_ENDPOINT` 传入 |

### 6. 快速使用与无样本一键自检

```powershell
# 提取公开视频（progress 打向 stderr，精简 JSON 打向 stdout，完成后自动清理 _work/）
vext extract "https://www.bilibili.com/video/BV16Y41177zr/?p=17" --output-dir "./outputs/demo"

# 提取本地视频并显式传入字幕（命中字幕后自动跳过 ASR）
vext extract "./local.mp4" --subtitle-file "./sub.vtt" --output-dir "./outputs/local_demo"

# 陌生电脑无需下载任何外部测试视频，直接完成单测与合成视频端到端基准验收：
python -m unittest discover -s tests -p "test_*.py" -v
python tests/run_benchmark.py
```

### 7. 可选安装本仓附带的 Agent Skill

本仓库在 `skills/video-extractor/` 附带了开箱即用的 Agent Skill，适合搭配 Claude Code、Codex、Cursor 等支持本地 Skill 的 AI 工具使用：

- `skills/video-extractor/SKILL.md`：串联 `vext doctor` → `vext extract` → 两步看图总结法（先看 `timeline.md` 与 `3×3` 拼贴墙，按需精读单帧）→ 结构化解析 Markdown 归档工作流。
- `skills/video-extractor/scripts/generate_cover_grid.py`：2×2 高清封面拼图生成器（FFmpeg 原片抽帧 + 多帧并集智能去边 + 右下角时间戳角标）。
- `skills/video-extractor/references/subtools-and-algorithms.md`：8 个底层子工具职责、参数基线与降级策略参考。

将 `skills/video-extractor/` 复制到所用 Agent 的 skills 目录（例如 `.agents/skills/video-extractor/` 或 `~/.codex/skills/video-extractor/`）即可启用。

### 8. 上游开源组件与许可证

- 本项目源码采用 [MIT License](LICENSE) 开源。
- 8 个核心底层子工具（`yt-dlp`、`PyAV`、`imageio-ffmpeg`、`faster-whisper`、`PySceneDetect`、`opencv-python-headless`、`ImageHash`、`Pillow`）的详细职责、GitHub 上游仓库链接与各自开源协议请见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## English

### 1. Overview & Motivation

`video-extractor` (`vext`) is a cross-platform dual-track video asset packager built for AI Agents. Instead of feeding raw videos or hundreds of redundant frames into a multimodal LLM, it runs text extraction (subtitle-first with local `faster-whisper` ASR fallback) and visual extraction (`PySceneDetect` + sliding-window `pHash` with a `1.2%` pixel-change guard + `3×3` contact sheets) in parallel, then aligns them into:

- `timeline.md`: keyframe-indexed timeline with aligned transcript segments
- `sheets/contact_sheet_XX.jpg`: `3×3` contact sheets with `#index timestamp` labels for low-token overview
- `frames/frame_XXX.jpg`: deduplicated keyframes for selective high-detail inspection
- `transcript.txt` & `manifest.json`: clean timestamped transcript and concise execution metadata

### 2. Installation & Pre-flight Check (`vext doctor`)

> **Windows Note**: Always create your virtual environment under an ASCII-only path (avoid non-ASCII characters in venv paths to prevent `_ssl` and `imageio-ffmpeg` DLL initialization failures `0xC0000142`).

```bash
git clone https://github.com/2576172800yy-png/video-extractor.git
cd video-extractor
```

```powershell
# Windows (PowerShell) — use "$HOME/.venvs/video-extractor/bin/python" on macOS/Linux
uv venv --python 3.12 "$env:USERPROFILE\.venvs\video-extractor"
uv pip install --python "$env:USERPROFILE\.venvs\video-extractor\Scripts\python.exe" -e .

# Optional NVIDIA CUDA acceleration (~1.9 GB; falls back silently to CPU int8 on missing DLLs)
uv pip install --python "$env:USERPROFILE\.venvs\video-extractor\Scripts\python.exe" -e ".[cuda]"
```

Run `vext doctor` before your first extraction to verify Python, ASCII paths, `PyAV` (`>=14,<17`), `opencv-python-headless`, `yt-dlp`, `ffmpeg` (`PATH` → `imageio-ffmpeg` → `PyAV` fallback), `Node.js` (for YouTube JS challenges), CUDA runtime, local ASR cache, and network connectivity:

```powershell
& "$env:USERPROFILE\.venvs\video-extractor\Scripts\vext.exe" doctor
```

### 3. Configuration & Environment Profiles

Copy `config.example.toml` to `config.local.toml` (git-ignored) to customize:

- **ASR Compute**: Default lightweight install runs on CPU `int8`; NVIDIA GPU users may install `.[cuda]` and keep `asr.device = "auto"`.
- **Audio/Video Backend**: Automatically prefers system `ffmpeg`, falls back to bundled `imageio-ffmpeg`, and uses pure `PyAV` if no `ffmpeg` binary is available.
- **Cookies**: `none` (public streams), `cookies_file` (recommended on Windows because running Chrome/Edge locks and DPAPI-encrypts cookie databases), or `cookies_from_browser`. Never place cookie files inside output directories.
- **Proxy & HuggingFace Mirror**: Set `[network].proxy` / `hf_endpoint` or `HTTPS_PROXY` / `HF_ENDPOINT`.

### 4. Quick Start & Zero-Asset Self-Test

```bash
# Run extraction (progress -> stderr, concise JSON -> stdout, _work/ auto-cleaned)
vext extract "https://www.bilibili.com/video/BV16Y41177zr/?p=17" --output-dir "./outputs/demo"

# Offline unit tests & self-contained synthetic video benchmark (no external media required)
python -m unittest discover -s tests -p "test_*.py" -v
python tests/run_benchmark.py
```

### 5. Optional: Bundled Agent Skill

This repository includes an optional Agent Skill under `skills/video-extractor/` for AI coding/research agents:

- `skills/video-extractor/SKILL.md`: End-to-end orchestration workflow (`vext doctor` -> `vext extract` -> two-step contact-sheet inspection -> structured Markdown note generation).
- `skills/video-extractor/scripts/generate_cover_grid.py`: 2×2 high-res cover grid generator with FFmpeg frame extraction and union border cropping.
- `skills/video-extractor/references/subtools-and-algorithms.md`: Reference for the 8 underlying tools, parameter baselines, and fallback rules.

Copy `skills/video-extractor/` into your agent's skills directory (for example `.agents/skills/video-extractor/` or `~/.codex/skills/video-extractor/`) to enable it.

### 6. License & Third-Party Notices

Licensed under the [MIT License](LICENSE). Upstream repositories and licenses for `yt-dlp`, `PyAV`, `imageio-ffmpeg`, `faster-whisper`, `PySceneDetect`, `opencv-python-headless`, `ImageHash`, and `Pillow` are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
