# Third-Party Notices & Upstream Acknowledgments

本项目自身采用 [MIT License](LICENSE) 开源，仓库内**不包含任何第三方预编译二进制文件、模型权重或外部媒体样本**。所有依赖均在安装阶段通过 `pyproject.toml` 从官方 PyPI/包管理器按需拉取，各核心底层组件及上游开源项目致谢如下：

## 核心 8 个底层子工具清册

| 组件名称 | 承担职责 | 源码模块 | GitHub 上游地址 | 开源协议 |
| :--- | :--- | :--- | :--- | :--- |
| **yt-dlp** | 在线视频元数据探测、字幕下载与多平台媒体流拉取 | `fetcher.py` | https://github.com/yt-dlp/yt-dlp | Unlicense |
| **PyAV (`av`)** | 免 `ffprobe` 媒体流探测、关键帧跳读解码、音轨重采样与无损合流兜底 | `media.py` / `visual.py` | https://github.com/PyAV-Org/PyAV | BSD-3-Clause |
| **imageio-ffmpeg** | 免系统安装的内置 `ffmpeg` 可执行文件分发与兜底 | `media.py` / `fetcher.py` | https://github.com/imageio/imageio-ffmpeg | BSD-2-Clause |
| **faster-whisper** | 无可用字幕时的本地高速语音转写（基于 CTranslate2，支持 CUDA / CPU `int8`） | `asr.py` | https://github.com/SYSTRAN/faster-whisper | MIT |
| **PySceneDetect** | 基于内容变化的镜头切换与幻灯片翻页检测 | `visual.py` | https://github.com/Breakthrough/PySceneDetect | BSD-3-Clause |
| **opencv-python-headless** | `PySceneDetect` 无头模式颜色空间转换与帧差底层计算 | `visual.py` | https://github.com/opencv/opencv-python | Apache-2.0 |
| **ImageHash** | 候选关键帧感知哈希（pHash）滑动窗口相似度去重 | `visual.py` | https://github.com/JohannesBuchner/imagehash | BSD-2-Clause |
| **Pillow** | 关键帧缩放、JPEG 压缩落盘与 3×3 拼贴图墙水印合成 | `visual.py` / `media.py` | https://github.com/python-pillow/Pillow | MIT-CMU |

## 其他直接与底层依赖

| 组件名称 | 用途 | GitHub 上游地址 | 开源协议 |
| :--- | :--- | :--- | :--- |
| **CTranslate2** | `faster-whisper` 底层推理引擎（CPU `int8` / CUDA `float16`） | https://github.com/OpenNMT/CTranslate2 | MIT |
| **NumPy** | 帧像素变化保护门矩阵运算与合成测试音频生成 | `visual.py` / `tests/run_benchmark.py` | BSD-3-Clause |
| **Requests** | B 站 UPOS 镜像流式回退下载与 `vext doctor` 网络连通性检测 | `fetcher.py` / `doctor.py` | Apache-2.0 |
| **NVIDIA CUDA Runtime Wheels**（可选 `[cuda]`） | 可选按需安装的 cuBLAS / cuDNN / NVRTC 运行库（`nvidia-cublas-cu12` 等） | —（NVIDIA 官方 PyPI 分发） | NVIDIA Software License |

> 注：以上各组件版权归其各自作者与维护者所有，使用时请同时遵守对应上游许可证条款及目标视频平台的服务条款与版权规定。
