"""video-extractor 单元测试（不依赖外网）。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from video_extractor.asr import _is_cuda_device_error
from video_extractor.config import DEFAULT_CONFIG, sanitize_text
from video_extractor.fetcher import fetch_source, normalize_bili_provenance, select_best_subtitle
from video_extractor.packager import _fmt_ts, build_aligned_blocks, write_outputs
from video_extractor.subtitles import parse_subtitle_file
from video_extractor.visual import _select_with_budget, dedupe_decoded_frames


class UnitTests(unittest.TestCase):
    def test_vtt_mmss_and_empty(self):
        with tempfile.TemporaryDirectory() as td:
            p_empty = Path(td) / "empty.vtt"
            p_empty.write_text("WEBVTT\n\n", encoding="utf-8")
            self.assertEqual(parse_subtitle_file(p_empty), [])

            p_mmss = Path(td) / "short.vtt"
            p_mmss.write_text(
                "WEBVTT\n\n00:05.100 --> 00:07.500\n<c>第一句</c>\n\n00:08.000 --> 00:10.000\n第二句。\n",
                encoding="utf-8",
            )
            cues = parse_subtitle_file(p_mmss)
            self.assertEqual(len(cues), 1)
            self.assertEqual(cues[0]["start"], 5.1)
            self.assertEqual(cues[0]["end"], 10.0)
            self.assertIn("第一句", cues[0]["text"])
            self.assertIn("第二句", cues[0]["text"])

    def test_subtitles_english_period_html_and_rolling_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "yt_roll.vtt"
            p.write_text(
                "WEBVTT\n\n"
                "00:01.000 --> 00:02.000\nHello &amp; welcome.\nHow&nbsp;are you\n\n"
                "00:02.100 --> 00:03.500\nHow&nbsp;are you\ndoing today.\n\n"
                "00:03.800 --> 00:05.000\nNext line.\n",
                encoding="utf-8",
            )
            cues = parse_subtitle_file(p)
            # 第一条结尾无英文句号会与第二条去重后的 "doing today." 合并，但第二条以 "." 结束不与第三条合并
            self.assertEqual(len(cues), 2)
            self.assertEqual(cues[0]["text"], "Hello & welcome. How are you doing today.")
            self.assertEqual(cues[1]["text"], "Next line.")

    def test_bili_provenance_bad_page(self):
        info = normalize_bili_provenance("https://www.bilibili.com/video/BV16Y41177zr/?p=abc", {"id": "BV16Y41177zr"})
        self.assertEqual(info["bvid"], "BV16Y41177zr")
        self.assertEqual(info["page"], 1)
        self.assertEqual(info["canonical_url"], "https://www.bilibili.com/video/BV16Y41177zr/?p=1")

    def test_select_best_subtitle_priority(self):
        subs = [
            Path("sub.en.vtt"),
            Path("sub.zh-CN.srt"),
            Path("sub.zh-Hans.vtt"),
        ]
        chosen = select_best_subtitle(subs, ["zh-Hans", "zh", "zh-CN", "en"])
        self.assertEqual(chosen, Path("sub.zh-Hans.vtt"))

    def test_fetch_source_local_missing_and_online_missing_sub(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "_work"
            with self.assertRaises(FileNotFoundError) as ctx_local:
                fetch_source(str(Path(td) / "non_existent_video_12345.mp4"), work, DEFAULT_CONFIG)
            self.assertIn("本地文件不存在", str(ctx_local.exception))

            with self.assertRaises(ValueError) as ctx_scheme:
                fetch_source("ftp://example.com/video.mp4", work, DEFAULT_CONFIG)
            self.assertIn("仅支持 HTTP/HTTPS", str(ctx_scheme.exception))

            with self.assertRaises(FileNotFoundError) as ctx_sub:
                fetch_source(
                    "https://www.bilibili.com/video/BV16Y41177zr/?p=17",
                    work,
                    DEFAULT_CONFIG,
                    subtitle_file=Path(td) / "missing.vtt",
                )
            self.assertIn("指定的字幕文件不存在", str(ctx_sub.exception))

    def test_dedupe_window_does_not_skip_latest_frame(self):
        # 构造 100x100 图像：frame0 -> frame1(局部改动 4% 触发保护门被保留) -> frame2(与 frame1 完全相同)
        img0 = Image.new("RGB", (100, 100), (120, 120, 120))
        ImageDraw.Draw(img0).rectangle([10, 10, 40, 40], fill=(240, 240, 240))

        img1 = img0.copy()
        ImageDraw.Draw(img1).rectangle([70, 70, 90, 90], fill=(10, 10, 10))  # ~4% 变化

        img2 = img1.copy()  # 与 img1 0% 变化，必须被窗口内的 img1 判重丢弃

        img3 = img1.copy()
        ImageDraw.Draw(img3).rectangle([0, 85, 19, 94], fill=(20, 20, 20))  # 20*10=200px = 2.0% > 1.2% 保护门

        decoded = [
            {"requested_s": 0.0, "decoded_s": 0.0, "image": img0},
            {"requested_s": 15.0, "decoded_s": 15.0, "image": img1},
            {"requested_s": 30.0, "decoded_s": 30.0, "image": img2},
            {"requested_s": 45.0, "decoded_s": 45.0, "image": img3},
        ]
        kept, dropped, guarded = dedupe_decoded_frames(
            decoded,
            phash_threshold=16,
            pixel_change_guard_pct=1.2,
            dedupe_window=3,
        )
        self.assertEqual([k["decoded_s"] for k in kept], [0.0, 15.0, 45.0])
        self.assertEqual(dropped, 1)
        self.assertGreaterEqual(guarded, 1)

    def test_budget_keeps_endpoints(self):
        items = [{"decoded_s": float(i), "change_score": float(i % 7)} for i in range(120)]
        kept = _select_with_budget(items, max_frames=72)
        self.assertEqual(len(kept), 72)
        self.assertEqual(kept[0]["decoded_s"], 0.0)
        self.assertEqual(kept[-1]["decoded_s"], 119.0)

    def test_timeline_alignment_and_long_ts(self):
        self.assertEqual(_fmt_ts(3661.0), "01:01:01")
        self.assertEqual(_fmt_ts(82.0), "01:22")
        frames = [
            {"index": 1, "file": "frame_001.jpg", "decoded_s": 0.0, "timestamp": "00:00", "source": "scene", "sheet": "contact_sheet_01.jpg", "grid": "R1C1"},
            {"index": 2, "file": "frame_002.jpg", "decoded_s": 3665.0, "timestamp": "01:01:05", "source": "interval", "sheet": "contact_sheet_01.jpg", "grid": "R1C2"},
        ]
        segs = [
            {"start": 1.0, "end": 4.0, "text": "开头"},
            {"start": 3660.0, "end": 3670.0, "text": "超一小时后段"},
        ]
        blocks = build_aligned_blocks(segs, frames, 3700.0)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0]["texts"][0]["text"], "开头")
        self.assertEqual(blocks[1]["texts"][0]["text"], "超一小时后段")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            artifacts = write_outputs(
                out,
                source_info={"is_local": True, "platform": "local", "title": "demo", "canonical_url": None, "video_path": Path(td) / "secret_dir" / "demo.mp4", "backend": "local-file"},
                media_meta={"duration_s": 3700.0, "width": 1280, "height": 720, "fps": 30.0},
                text_result={"route": "subtitle", "segments": segs},
                visual_result={"frames": frames, "sheets": []},
                timings={"total_s": 1.0},
            )
            md = artifacts["timeline"].read_text(encoding="utf-8")
            self.assertIn("demo.mp4", md)
            self.assertNotIn("secret_dir", md)
            self.assertIn("01:01:00", md)

    def test_asr_error_classification(self):
        self.assertTrue(_is_cuda_device_error(RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")))
        self.assertTrue(_is_cuda_device_error(RuntimeError("CUDA out of memory")))
        self.assertFalse(_is_cuda_device_error(RuntimeError("Invalid data found when processing input")))
        self.assertFalse(_is_cuda_device_error(FileNotFoundError("missing.wav")))

    def test_sanitize_text(self):
        raw = "GET " + "https://" + "demo_user" + ":" + "demo_pw" + "@example.com/a?token=secret123"
        clean = sanitize_text(raw)
        self.assertNotIn("demo_pw", clean)
        self.assertNotIn("secret123", clean)


if __name__ == "__main__":
    unittest.main()
