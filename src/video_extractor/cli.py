"""命令行入口：提供 vext doctor 与 vext extract 子命令。"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from video_extractor.config import load_config
from video_extractor.doctor import format_doctor_text, run_doctor
from video_extractor.pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="vext", description="面向 Agent 的双轨视频素材打包器")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="开机自检环境、非 ASCII 路径、GPU 与网络")
    p_doc.add_argument("--config", default=None, help="指定 config.local.toml 路径")
    p_doc.add_argument("--json", action="store_true", help="以 JSON 格式输出自检结果")
    p_doc.add_argument("--debug", action="store_true", help="异常时打印完整堆栈")

    p_ext = sub.add_parser("extract", help="提取公开视频链接或本地视频为对齐时间轴素材包")
    p_ext.add_argument("source", help="公开视频链接（B站/YouTube/抖音）或本地视频文件路径")
    p_ext.add_argument("--output-dir", required=True, help="输出目录路径")
    p_ext.add_argument("--config", default=None, help="指定 config.local.toml 路径")
    p_ext.add_argument("--subtitle-file", default=None, help="可选：显式指定本地字幕文件（.vtt/.srt/.json）")
    p_ext.add_argument("--max-frames", type=int, default=None, help="覆盖最大关键帧硬上限（默认 72）")
    p_ext.add_argument("--interval", type=float, default=None, help="覆盖保底采样间隔（秒）")
    p_ext.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None, help="覆盖 ASR 推理设备")
    p_ext.add_argument("--cookie-mode", choices=["none", "cookies_file", "cookies_from_browser"], default=None, help="覆盖 Cookie 模式")
    p_ext.add_argument("--keep-work", action="store_true", help="保留 _work 临时目录用于调试")
    p_ext.add_argument("--debug", action="store_true", help="异常时打印完整堆栈")

    args = parser.parse_args(argv)

    try:
        if args.command == "doctor":
            rep = run_doctor(args.config)
            if args.json:
                print(json.dumps(rep, ensure_ascii=False, indent=2))
            else:
                print(format_doctor_text(rep))
            return 0 if rep["overall"] != "FAIL" else 1

        if args.command == "extract":
            cfg, _ = load_config(args.config)
            if args.max_frames is not None:
                cfg["visual"]["max_frames"] = args.max_frames
            if args.interval is not None:
                cfg["visual"]["interval_seconds"] = args.interval
            if args.device is not None:
                cfg["asr"]["device"] = args.device
            if args.cookie_mode is not None:
                cfg["cookies"]["mode"] = args.cookie_mode

            manifest = run_pipeline(
                args.source,
                Path(args.output_dir),
                cfg,
                subtitle_file=args.subtitle_file,
                keep_work=args.keep_work,
                progress_cb=lambda msg: print(msg, file=sys.stderr, flush=True),
            )
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
            return 0
    except KeyboardInterrupt:
        print("[中断] 用户已取消操作", file=sys.stderr)
        return 130
    except Exception as exc:
        if getattr(args, "debug", False):
            traceback.print_exc(file=sys.stderr)
        else:
            print(f"[错误] {exc}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
