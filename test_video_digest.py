#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video-AI-Digest v4.2 自动化回归测试套件（单元测试 + 合成场景端到端集成测试）

运行方式：
    python -m unittest test_video_digest.py -v
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = Path(__file__).resolve().parent
SCRIPT_PATH = PROJECT_DIR / "video_digest.py"
SKILL_SCRIPT_PATH = Path.home() / ".gemini" / "config" / "skills" / "video-ai-digest" / "scripts" / "video_digest.py"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import video_digest as vd  # noqa: E402


def _load_font(size: int):
    for p in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _write_video(path: Path, frames_bgr, fps: float = 24.0, fourcc: str = "mp4v") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    # OpenCV VideoWriter 在部分 Windows 构建下对非 ASCII 路径不友好，先写 ASCII 临时文件再 move
    tmp_path = path.parent / f"_tmp_writer_{abs(hash(path.name)) % 100000}{path.suffix}"
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter 打开失败: {tmp_path}")
    for f in frames_bgr:
        writer.write(f)
    writer.release()
    if path.exists():
        path.unlink()
    shutil.move(str(tmp_path), str(path))


def _make_textured_scene(w: int, h: int, bg_rgb=(210, 200, 185), seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), bg_rgb[::-1], dtype=np.uint8)
    for _ in range(36):
        x1 = int(rng.integers(20, w - 60))
        y1 = int(rng.integers(20, h - 60))
        bw = int(rng.integers(24, 90))
        bh = int(rng.integers(24, 80))
        color = tuple(int(c) for c in rng.integers(35, 220, size=3))
        cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), color, thickness=-1)
        cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), (25, 25, 25), thickness=2)
    for _ in range(25):
        cx = int(rng.integers(40, w - 40))
        cy = int(rng.integers(40, h - 40))
        rad = int(rng.integers(10, 32))
        color = tuple(int(c) for c in rng.integers(30, 230, size=3))
        cv2.circle(img, (cx, cy), rad, color, thickness=3)
    return img


def _make_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestVideoDigestUnit(unittest.TestCase):
    def test_format_timestamp_carryover(self):
        self.assertEqual(vd.format_timestamp(0.0), "00:00.000")
        self.assertEqual(vd.format_timestamp(-3.2), "00:00.000")
        self.assertEqual(vd.format_timestamp(float("nan")), "00:00.000")
        self.assertEqual(vd.format_timestamp(59.9999), "01:00.000")
        self.assertEqual(vd.format_timestamp(3599.9999), "01:00:00.000")
        self.assertEqual(vd.format_timestamp(61.5, include_ms=False), "01:01")
        self.assertEqual(vd.format_srt_timestamp(59.9999), "00:01:00,000")
        self.assertEqual(vd.format_srt_timestamp(3599.9999), "01:00:00,000")

    def test_sanitize_fps(self):
        self.assertEqual(vd.sanitize_fps(None), 25.0)
        self.assertEqual(vd.sanitize_fps(0.0), 25.0)
        self.assertEqual(vd.sanitize_fps(-30.0), 25.0)
        self.assertEqual(vd.sanitize_fps(float("nan")), 25.0)
        self.assertEqual(vd.sanitize_fps(float("inf")), 25.0)
        self.assertEqual(vd.sanitize_fps(1000.0), 25.0)
        self.assertAlmostEqual(vd.sanitize_fps(29.97), 29.97, places=2)
        self.assertAlmostEqual(vd.sanitize_fps(60.0), 60.0, places=2)

    def test_parse_subtitle_band(self):
        self.assertEqual(vd.parse_subtitle_band("0.58, 0.82"), (0.58, 0.82))
        for bad in ("0.5", "a,b", "-0.1,0.5", "0.2,1.2", "0.8,0.4", "0.5,0.52", "nan,0.8"):
            with self.assertRaises(ValueError, msg=f"应拒绝非法参数: {bad}"):
                vd.parse_subtitle_band(bad)

    def test_extract_query_terms_balanced(self):
        t1 = vd.extract_query_terms("请问这个视频的防伪备案号和喷头水雾细节是什么呢？")
        self.assertIn("防伪备案号", t1)
        self.assertIn("喷头水雾细节", t1)
        self.assertNotIn("请问", t1)
        self.assertNotIn("什么", t1)

        # 多组超长词段时，所有完整词段都必须保留，不被第一个长词的 2-gram 挤出前 16
        t2 = vd.extract_query_terms("超长第一组测试关键词和超长第二组隐藏菜单以及SPF50防晒喷雾水雾")
        self.assertIn("spf50", t2)
        self.assertIn("超长第一组测试关键词", t2)
        self.assertIn("超长第二组隐藏菜单", t2)
        self.assertIn("防晒喷雾水雾", t2)
        self.assertLessEqual(len(t2), 16)

    def test_subtitle_parsers_and_noise_filter(self):
        srt = (
            "1\n00:00:00,500 --> 00:00:02,000\n<b>注意看</b>第一句\n\n"
            "2\n00:00:02,200 --> 00:00:03,500\n注意看第一句\n\n"
            "3\n00:00:04,000 --> 00:00:05,200\n抖音搜索 明天剪\n\n"
            "4\n00:00:05,500 --> 00:00:06,500\n丶 - 一丿\n\n"
            "5\n00:00:07,000 --> 00:00:09,000\n最后揭晓反转结果\n"
        )
        cues = vd.parse_srt_or_vtt(srt)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].text, "注意看第一句")
        self.assertAlmostEqual(cues[0].end, 3.5, places=2)
        self.assertTrue(cues[0].is_highlight)
        self.assertEqual(cues[1].text, "最后揭晓反转结果")

        ass = (
            "[Events]\n"
            "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\an8}第一行\\N第二行\n"
        )
        acues = vd.parse_ass(ass)
        self.assertEqual(len(acues), 1)
        self.assertIn("第一行", acues[0].text)
        self.assertIn("第二行", acues[0].text)

    def test_grid_layout_selection(self):
        self.assertEqual(vd.choose_optimal_grid_layout(720, 1280, 8, "auto"), (2, 4))
        self.assertEqual(vd.choose_optimal_grid_layout(720, 1280, 6, "auto"), (2, 3))
        self.assertEqual(vd.choose_optimal_grid_layout(1000, 1000, 9, "auto"), (3, 3))
        self.assertEqual(vd.choose_optimal_grid_layout(1920, 1080, 9, "auto"), (3, 3))
        self.assertEqual(vd.choose_optimal_grid_layout(1920, 1080, 6, "auto"), (3, 2))
        self.assertEqual(vd.choose_optimal_grid_layout(1920, 1080, 6, "2x3"), (2, 3))

    def test_analyze_audio_wav_peaks_and_silence(self):
        sr = 16000
        dur = 8.0
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        with tempfile.TemporaryDirectory(prefix="vd_audio_") as td:
            p_sig = Path(td) / "sig.wav"
            rng = np.random.default_rng(7)
            sig = 0.025 * rng.standard_normal(t.size).astype(np.float32)
            # 在 2.5s 和 6.0s 注入两段明显爆音
            sig[(t >= 2.5) & (t < 2.9)] += 0.65 * np.sin(2 * np.pi * 440 * t[(t >= 2.5) & (t < 2.9)])
            sig[(t >= 6.0) & (t < 6.4)] += 0.72 * np.sin(2 * np.pi * 660 * t[(t >= 6.0) & (t < 6.4)])
            _make_wav(p_sig, sig, sr=sr)

            res = vd.analyze_audio_wav(p_sig, backend="test", max_time=dur)
            self.assertTrue(res.has_audio)
            peak_ts = [p.timestamp for p in res.peaks]
            self.assertTrue(any(abs(pt - 2.5) <= 0.35 for pt in peak_ts), f"未命中 2.5s 波峰: {peak_ts}")
            self.assertTrue(any(abs(pt - 6.0) <= 0.35 for pt in peak_ts), f"未命中 6.0s 波峰: {peak_ts}")

            p_sil = Path(td) / "sil.wav"
            _make_wav(p_sil, np.zeros_like(t), sr=sr)
            res_sil = vd.analyze_audio_wav(p_sil, backend="test", max_time=dur)
            self.assertFalse(res_sil.has_audio)

    def test_hybrid_affine_stabilization(self):
        scene = _make_textured_scene(320, 200, seed=123)
        ref = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
        mat = cv2.getRotationMatrix2D((160.0, 100.0), 5.5, 1.06)
        mat[0, 2] += 6.0
        mat[1, 2] -= 4.0
        src = cv2.warpAffine(ref, mat, (320, 200), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        trans_only = vd.align_gray_subpixel(src, ref, allow_affine=False)
        hybrid, mask = vd._align_gray_with_mask(src, ref, allow_affine=True)
        self.assertIsNotNone(mask, "旋转+缩放图像应触发仿射防抖分支")

        err_trans = float(np.mean(cv2.absdiff(trans_only[28:172, 36:284], ref[28:172, 36:284])))
        err_hyb = float(np.mean(cv2.absdiff(hybrid[28:172, 36:284], ref[28:172, 36:284])))
        self.assertLess(err_hyb, err_trans * 0.45, f"仿射残差应远小于纯平移: {err_hyb:.2f} vs {err_trans:.2f}")

    def test_sidecar_subtitles_with_brackets(self):
        with tempfile.TemporaryDirectory(prefix="vd_side_") as td:
            vp = Path(td) / "[B站]测试视频[1080p].mp4"
            vp.write_bytes(b"")
            sp = Path(td) / "[B站]测试视频[1080p].zh.srt"
            sp.write_text("1\n00:00:00,200 --> 00:00:02,000\n方括号文件名外挂字幕\n", encoding="utf-8")
            cues, src = vd.try_sidecar_subtitles(vp)
            self.assertEqual(len(cues), 1)
            self.assertEqual(cues[0].text, "方括号文件名外挂字幕")
            self.assertIn(sp.name, src)

    def test_prepare_subtitle_variants_yellow_stroked(self):
        img = Image.new("RGB", (480, 96), (60, 85, 110))
        draw = ImageDraw.Draw(img)
        font = _load_font(34)
        draw.text((40, 24), "黄色描边字幕测试", font=font, fill=(255, 228, 30), stroke_width=3, stroke_fill=(12, 12, 12))
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        # v4.2 默认单帧原图直喂（RapidOCR 不再做 HSV 硬阈值二值化）
        default_vars = vd.prepare_subtitle_variants([bgr])
        self.assertEqual(len(default_vars), 1, "默认应仅返回 1 张原彩预处理图直喂 RapidOCR")
        # 显式开启二值变体（供 Windows 原生 OCR 兜底）仍生成亮黄字反色增强图
        bin_vars = vd.prepare_subtitle_variants([bgr], include_binary_variants=True)
        self.assertEqual(len(bin_vars), 2, "include_binary_variants=True 时亮黄字黑描边应生成反色增强变体")

    def test_workspace_and_skill_script_in_sync(self):
        if not SKILL_SCRIPT_PATH.exists():
            self.skipTest(f"未安装全局 Skill 脚本，跳过同步校验: {SKILL_SCRIPT_PATH}")
        h1 = hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()
        h2 = hashlib.sha256(SKILL_SCRIPT_PATH.read_bytes()).hexdigest()
        self.assertEqual(h1, h2, "工作区脚本与全局 Skill 内置脚本 SHA256 不一致！")

    def test_adaptive_max_images(self):
        short_p = vd.PRESETS["short"]
        # 普通短视频保持 6 张
        self.assertEqual(vd.compute_adaptive_max_images(short_p, 12.0, 2, 0), 6)
        # 40s + 25 硬切快剪自动扩容到 9 张
        self.assertEqual(vd.compute_adaptive_max_images(short_p, 40.5, 25, 0), 9)
        # 90s + 30 硬切封顶 10 张
        self.assertEqual(vd.compute_adaptive_max_images(short_p, 90.0, 30, 0), 10)

    def test_load_wav_mono_float32_16k(self):
        with tempfile.TemporaryDirectory(prefix="vd_wav_") as td:
            td_p = Path(td)
            # 16kHz 单声道 WAV
            w1 = td_p / "mono16k.wav"
            t1 = np.arange(8000, dtype=np.float32) / 16000.0
            pcm1 = (np.sin(2 * np.pi * 440.0 * t1) * 16384.0).astype("<i2")
            with wave.open(str(w1), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm1.tobytes())
            arr1 = vd._load_wav_mono_float32_16k(w1)
            self.assertIsNotNone(arr1)
            self.assertEqual(arr1.dtype, np.float32)
            self.assertEqual(len(arr1), 8000)
            self.assertAlmostEqual(float(np.max(np.abs(arr1))), 0.5, places=2)

            # 32kHz 立体声 WAV -> 16kHz 单声道
            w2 = td_p / "stereo32k.wav"
            ch_l = np.full(16000, 16384, dtype="<i2")
            ch_r = np.zeros(16000, dtype="<i2")
            interleaved = np.column_stack([ch_l, ch_r]).reshape(-1)
            with wave.open(str(w2), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(32000)
                wf.writeframes(interleaved.tobytes())
            arr2 = vd._load_wav_mono_float32_16k(w2)
            self.assertIsNotNone(arr2)
            self.assertEqual(len(arr2), 8000)
            self.assertAlmostEqual(float(np.mean(arr2)), 0.25, places=2)

    def test_pyav_and_ffmpeg_audio_duration_match(self):
        import importlib.util
        import unittest.mock as mock

        ffmpeg = vd.find_cli_binary("ffmpeg")
        if not ffmpeg or not importlib.util.find_spec("av"):
            self.skipTest("需要同时安装 ffmpeg 与 PyAV")
        with tempfile.TemporaryDirectory(prefix="vd_aud_") as td:
            td_p = Path(td)
            mp4 = td_p / "tone.mp4"
            subprocess.run(
                [
                    ffmpeg, "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=160x120:d=1.6:r=20",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=1.6",
                    "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(mp4),
                ],
                check=True, capture_output=True, timeout=30,
            )
            wav_ff = td_p / "ff.wav"
            wav_av = td_p / "av.wav"
            ok_ff, bk_ff = vd.extract_audio_wav(mp4, wav_ff, td_p)
            self.assertTrue(ok_ff)
            self.assertEqual(bk_ff, "ffmpeg")
            with mock.patch.object(vd, "find_cli_binary", return_value=None):
                ok_av, bk_av = vd.extract_audio_wav(mp4, wav_av, td_p)
            self.assertTrue(ok_av)
            self.assertEqual(bk_av, "PyAV")
            with wave.open(str(wav_ff), "rb") as wf1, wave.open(str(wav_av), "rb") as wf2:
                dur_ff = wf1.getnframes() / wf1.getframerate()
                dur_av = wf2.getnframes() / wf2.getframerate()
            self.assertAlmostEqual(dur_ff, dur_av, delta=0.12, msg=f"ffmpeg={dur_ff:.3f}s vs PyAV={dur_av:.3f}s")

    def test_parse_timecode(self):
        self.assertAlmostEqual(vd.parse_timecode("45.5"), 45.5)
        self.assertAlmostEqual(vd.parse_timecode("01:30"), 90.0)
        self.assertAlmostEqual(vd.parse_timecode("1:02:05.5"), 3725.5)
        self.assertAlmostEqual(vd.parse_timecode(12), 12.0)
        for bad in ("", "-5", "1:2:3:4", "abc", "01:-10"):
            with self.assertRaises(ValueError):
                vd.parse_timecode(bad)

    def test_dynamic_smooth_curves(self):
        short_p = vd.PRESETS["short"]
        # <=45s 保持基准 12 FPS
        self.assertEqual(vd.compute_dynamic_sample_fps(12.0, short_p), 12.0)
        self.assertEqual(vd.compute_dynamic_sample_fps(45.0, short_p), 12.0)
        # 随有效时长平滑单调衰减，无硬阈值断崖
        fps_vals = [vd.compute_dynamic_sample_fps(d, short_p) for d in (45, 90, 180, 450, 900, 1800, 3600, 7200)]
        for a, b in zip(fps_vals, fps_vals[1:]):
            self.assertGreaterEqual(a, b, f"采样帧率应单调不增: {fps_vals}")
        self.assertGreater(fps_vals[-1], 0.3)
        self.assertLess(fps_vals[-1], 0.7)
        # 显式 --sample-fps 优先
        self.assertEqual(vd.compute_dynamic_sample_fps(3600.0, short_p, explicit_fps=5.5), 5.5)

        # OCR 窗口与章节数平滑递增
        ocr_w = [vd.compute_dynamic_ocr_max_windows(d) for d in (15, 60, 300, 1800, 7200)]
        self.assertTrue(all(a <= b for a, b in zip(ocr_w, ocr_w[1:])))
        self.assertGreater(ocr_w[-1], 100)
        ch_n = [vd.compute_dynamic_chapter_count(d) for d in (120, 600, 1800, 7200)]
        self.assertTrue(all(a <= b for a, b in zip(ch_n, ch_n[1:])))
        self.assertGreaterEqual(ch_n[0], 4)
        self.assertLessEqual(ch_n[-1], 24)

        # 平滑模式决策：高密 7 分钟走 index，低密 7 分钟走 digest，--range 始终 digest
        self.assertEqual(vd.resolve_effective_mode("auto", 420.0, 55, 70, "vlog", False), "index")
        self.assertEqual(vd.resolve_effective_mode("auto", 420.0, 5, 10, "vlog", False), "digest")
        self.assertEqual(vd.resolve_effective_mode("auto", 1800.0, 80, 120, "long", True), "digest")
        self.assertEqual(vd.resolve_effective_mode("auto", 1800.0, 20, 40, "slides", False), "digest")

    def test_suppress_static_edge_tokens(self):
        # 模拟右边缘常驻水印（含 OCR 轻微误识变体）+ 居中正常变化字幕 + 偶发动态边缘词
        windows = [
            [("这个叫飓风相机", 0.45), ("并营号:", 0.88)],
            [("正式售价定为20元", 0.48), ("并营导:", 0.89)],
            [("非常大的一个权益", 0.46), ("并营号", 0.87)],
            [("不需要专业调色软件", 0.50), ("并营号;", 0.88)],
            [("偶发飘过贴纸", 0.86), ("快速导出实况图", 0.49), ("并营号:", 0.90)],
            [("收获电影感瞬间", 0.47), ("并营号:", 0.88)],
        ]
        cleaned = vd.suppress_static_edge_tokens(windows)
        joined = [" ".join(x) for x in cleaned]
        for j in joined:
            self.assertNotIn("并营", j, f"高频常驻边缘水印应被剔除: {joined}")
        self.assertIn("这个叫飓风相机", joined[0])
        self.assertIn("快速导出实况图", joined[4])
        self.assertIn("偶发飘过贴纸", joined[4], "低频动态边缘词不应被误删")

    def test_should_augment_ocr_with_asr(self):
        aud_talk = vd.AudioAnalysis(has_audio=True, active_ratio=0.82)
        aud_quiet = vd.AudioAnalysis(has_audio=True, active_ratio=0.18)
        sparse_cues = [vd.SubtitleCue(0.2, 1.0, "第一句"), vd.SubtitleCue(20.0, 21.0, "第二句")]
        dense_cues = [vd.SubtitleCue(i * 2.0, i * 2.0 + 1.8, "这是一段完整的测试字幕内容") for i in range(18)]
        self.assertTrue(vd.should_augment_ocr_with_asr([], aud_quiet, 10.0))
        self.assertTrue(vd.should_augment_ocr_with_asr(sparse_cues, aud_talk, 40.0))
        self.assertFalse(vd.should_augment_ocr_with_asr(dense_cues, aud_talk, 40.0))
        self.assertFalse(vd.should_augment_ocr_with_asr(sparse_cues, aud_quiet, 40.0))

    def test_prepare_subtitle_variants_white_bg_stroked(self):
        img = Image.new("RGB", (480, 96), (248, 248, 248))
        draw = ImageDraw.Draw(img)
        font = _load_font(32)
        draw.text((36, 26), "纯白底细黑描边字幕", font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(15, 15, 15))
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        self.assertEqual(len(vd.prepare_subtitle_variants([bgr])), 1)
        variants = vd.prepare_subtitle_variants([bgr], include_binary_variants=True)
        self.assertGreaterEqual(len(variants), 2, "include_binary_variants=True 时纯白底细描边应生成描边增强变体")

    def test_center_biased_motion_contour_box(self):
        cmap = np.zeros((160, 260), dtype=np.uint8)
        # 边缘与中心放置等面积方块，中心偏置应优先选中心方块
        cmap[4:28, 4:28] = 200
        cmap[68:92, 118:142] = 200
        box, _ = vd._pick_motion_contour_box(cmap, 260, 160, min_contour_px=100.0)
        self.assertIsNotNone(box)
        cx = box[0] + 0.5 * box[2]
        cy = box[1] + 0.5 * box[3]
        self.assertTrue(0.35 <= cx <= 0.65 and 0.35 <= cy <= 0.65, f"应优先选中居中目标，实际中心=({cx:.2f},{cy:.2f})")


class TestVideoDigestE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="vd_e2e_"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def test_demo_short_vertical_with_query(self):
        demo = PROJECT_DIR / "demo_short_vertical.mp4"
        if not demo.exists():
            self.skipTest("demo_short_vertical.mp4 不存在")
        out_dir = self.tmp_root / "short_q"
        res = vd.process_video(demo, out_dir, preset_name="auto", query="防伪细节和喷头水雾", enable_audio=False)
        self.assertEqual(res["preset"], "short")
        self.assertTrue(res["is_vertical"])
        self.assertGreaterEqual(res["images_count"], 3)
        self.assertGreaterEqual(res["dedup_revisits_skipped"], 1)
        self.assertIn("防晒", res["top_title"])
        self.assertGreaterEqual(res["subtitles_count"], 3)
        self.assertIn("防伪细节", res["query_terms"])
        self.assertIn("喷头水雾", res["query_terms"])
        self.assertGreater(res["estimated_frame_reduction_pct"], 80.0)
        # v4.2 默认关闭 motion_curve.png（改为 --debug-plot 按需生成）
        self.assertEqual(res["diagnostic_plot"], "")
        self.assertFalse((out_dir / "motion_curve.png").exists())
        md = Path(res["prompt_markdown"]).read_text(encoding="utf-8")
        self.assertIn("🎯", md)

    def test_demo_vlog_no_false_outro(self):
        demo = PROJECT_DIR / "demo_vlog.mp4"
        if not demo.exists():
            self.skipTest("demo_vlog.mp4 不存在")
        out_dir = self.tmp_root / "vlog_demo"
        res = vd.process_video(demo, out_dir, preset_name="vlog", enable_audio=False)
        self.assertEqual(res["preset"], "vlog")
        self.assertIsNone(res["outro_trimmed_at_sec"], "深绿黑板隐藏菜单结尾不应被误裁")
        self.assertGreater(res["blur_frames_skipped"], 0)
        self.assertGreaterEqual(res["subtitles_count"], 2)
        self.assertTrue(any("_grid" in fn for fn in res["images"]), f"应检出橘猫跳跃拼图: {res['images']}")

    def test_rotation_zoom_camera_no_false_burst(self):
        w, h, fps, dur = 480, 270, 20, 5.5
        base = _make_textured_scene(w + 80, h + 60, bg_rgb=(195, 190, 180), seed=99)
        cx, cy = (w + 80) / 2.0, (h + 60) / 2.0
        frames = []
        for i in range(int(fps * dur)):
            t = i / fps
            angle = 4.2 * math.sin(t * 2.1)
            scale = 1.0 + 0.045 * math.sin(t * 1.7)
            mat = cv2.getRotationMatrix2D((cx, cy), angle, scale)
            mat[0, 2] += 5.0 * math.cos(t * 1.9)
            mat[1, 2] += 3.5 * math.sin(t * 2.3)
            warped = cv2.warpAffine(base, mat, (w + 80, h + 60), borderMode=cv2.BORDER_REPLICATE)
            frames.append(warped[30:30 + h, 40:40 + w])
        vp = self.tmp_root / "rot_zoom.mp4"
        _write_video(vp, frames, fps=fps)

        res = vd.process_video(vp, self.tmp_root / "out_rot", preset_name="vlog", subtitle_mode="none", enable_audio=False)
        grids = [fn for fn in res["images"] if "_grid" in fn]
        self.assertEqual(len(grids), 0, f"纯旋转/缩放运镜的静态场景不应误报动作拼图: {grids}")

    def test_soft_transitions_and_fade_outro(self):
        w, h, fps, dur = 480, 270, 20, 10.0
        s1 = _make_textured_scene(w, h, bg_rgb=(220, 150, 90), seed=1)
        s2 = _make_textured_scene(w, h, bg_rgb=(65, 120, 210), seed=2)
        s3 = _make_textured_scene(w, h, bg_rgb=(85, 180, 110), seed=3)
        black = np.full((h, w, 3), 8, dtype=np.uint8)
        frames = []
        for i in range(int(fps * dur)):
            t = i / fps
            if t < 2.6:
                f = s1
            elif t < 3.6:
                # 交叉溶解 1.0s
                alpha = (t - 2.6) / 1.0
                f = cv2.addWeighted(s1, 1.0 - alpha, s2, alpha, 0)
            elif t < 5.6:
                f = s2
            elif t < 6.0:
                # 淡出到黑
                alpha = (t - 5.6) / 0.4
                f = cv2.addWeighted(s2, 1.0 - alpha, black, alpha, 0)
            elif t < 6.3:
                f = black
            elif t < 6.7:
                # 从黑淡入
                alpha = (t - 6.3) / 0.4
                f = cv2.addWeighted(black, 1.0 - alpha, s3, alpha, 0)
            elif t < 8.0:
                f = s3
            elif t < 8.6:
                # 淡出黑屏片尾
                alpha = (t - 8.0) / 0.6
                f = cv2.addWeighted(s3, 1.0 - alpha, black, alpha, 0)
            else:
                f = black
            frames.append(f)
        vp = self.tmp_root / "soft_fade.mp4"
        _write_video(vp, frames, fps=fps)

        res = vd.process_video(vp, self.tmp_root / "out_soft", preset_name="short", subtitle_mode="none", enable_audio=False)
        self.assertIsNotNone(res["outro_trimmed_at_sec"], "应自动裁掉淡出黑屏静态片尾")
        self.assertGreaterEqual(res["outro_trimmed_at_sec"], 7.6)
        self.assertLessEqual(res["outro_trimmed_at_sec"], 9.2)
        self.assertGreaterEqual(res["soft_cuts_count"], 1, "应检出至少 1 处渐变/淡入淡出软转场")
        self.assertGreaterEqual(res["images_count"], 3, f"三个不同渐变场景应各出定场帧: {res['images']}")

        res_keep = vd.process_video(
            vp, self.tmp_root / "out_soft_keep", preset_name="short", subtitle_mode="none", enable_audio=False, keep_outro=True
        )
        self.assertIsNone(res_keep["outro_trimmed_at_sec"])

    def test_night_dark_video_not_trimmed(self):
        w, h, fps, dur = 480, 270, 20, 7.0
        n1 = np.full((h, w, 3), (20, 14, 12), dtype=np.uint8)
        cv2.circle(n1, (140, 120), 22, (110, 210, 255), -1)
        cv2.rectangle(n1, (260, 90), (340, 170), (200, 140, 70), -1)
        n2 = np.full((h, w, 3), (12, 22, 18), dtype=np.uint8)
        cv2.circle(n2, (330, 130), 25, (255, 190, 110), -1)
        cv2.rectangle(n2, (90, 100), (170, 165), (90, 210, 140), -1)
        frames = [n1 if i / fps < 4.5 else n2 for i in range(int(fps * dur))]
        vp = self.tmp_root / "night_scene.mp4"
        _write_video(vp, frames, fps=fps)

        res = vd.process_video(vp, self.tmp_root / "out_night", preset_name="short", subtitle_mode="none", enable_audio=False)
        self.assertIsNone(res["outro_trimmed_at_sec"], "夜景暗色主体视频不应被误裁片尾")

    def test_yellow_stroked_hard_subs(self):
        if os.name != "nt":
            self.skipTest("仅在 Windows 上验证原生 OCR")
        w, h, fps, dur = 640, 360, 20, 6.0
        font = _load_font(28)
        frames = []
        for i in range(int(fps * dur)):
            t = i / fps
            img = Image.new("RGB", (w, h), (55, 78, 102))
            draw = ImageDraw.Draw(img)
            sx = int((t * 110) % (w + 80)) - 40
            draw.rectangle((sx, 240, sx + 40, 340), fill=(92, 120, 148))
            txt = ""
            if 0.3 <= t < 2.6:
                txt = "今天测评一款黄色字幕效果"
            elif 3.0 <= t < 5.6:
                txt = "最后记住关注不迷路"
            if txt:
                bb = draw.textbbox((0, 0), txt, font=font, stroke_width=3)
                tx = (w - (bb[2] - bb[0])) // 2
                draw.text((tx, int(h * 0.78) - bb[1]), txt, font=font, fill=(255, 225, 25), stroke_width=3, stroke_fill=(10, 10, 10))
            frames.append(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        vp = self.tmp_root / "yellow_sub.mp4"
        _write_video(vp, frames, fps=fps)

        res = vd.process_video(vp, self.tmp_root / "out_ysub", preset_name="short", enable_audio=False)
        self.assertGreaterEqual(res["subtitles_count"], 2, f"应识别到两条黄色描边硬字幕: {res}")

    def test_horizontal_bottom_edge_subtitles_in_fast_cuts(self):
        if os.name != "nt":
            self.skipTest("仅在 Windows 上验证原生 OCR")
        w, h, fps, dur = 640, 360, 20, 6.0
        font = _load_font(22)
        bgs = [(45, 65, 85), (160, 110, 75), (70, 125, 90), (225, 225, 225)]
        subs = ["这个叫飓风相机", "正式售价二十元", "快速导出实况图", "色彩管线不一样"]
        frames = []
        for i in range(int(fps * dur)):
            t = i / fps
            seg = min(3, int(t // 1.5))
            img = Image.new("RGB", (w, h), bgs[seg])
            draw = ImageDraw.Draw(img)
            # 贴底 90%~98% 单行白字黑描边字幕（模拟横屏快剪宣传片）
            txt = subs[seg]
            bb = draw.textbbox((0, 0), txt, font=font, stroke_width=2)
            tx = (w - (bb[2] - bb[0])) // 2
            draw.text((tx, int(h * 0.91) - bb[1]), txt, font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(12, 12, 12))
            frames.append(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        vp = self.tmp_root / "horiz_bot_sub.mp4"
        _write_video(vp, frames, fps=fps)

        res = vd.process_video(vp, self.tmp_root / "out_hbs", preset_name="auto", enable_audio=False)
        self.assertGreaterEqual(res["subtitle_band"][1], 0.98, f"横屏贴底字幕带应覆盖到底部: {res['subtitle_band']}")
        self.assertGreaterEqual(res["subtitles_count"], 3, f"应抓到 >=3 条贴底硬字幕: {res}")

    def test_solid_black_cards_different_text_not_deduped(self):
        w, h, fps = 480, 270, 20
        font = _load_font(48)

        def make_card(label: str) -> np.ndarray:
            img = Image.new("RGB", (w, h), (8, 8, 8))
            draw = ImageDraw.Draw(img)
            draw.text((60, 100), label, font=font, fill=(255, 255, 255))
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        c1 = make_card("¥20 买断")
        mid = _make_textured_scene(w, h, bg_rgb=(180, 140, 100), seed=19)
        c2 = make_card("¥99 包年")
        frames = [c1] * 36 + [mid] * 36 + [c2] * 36
        vp = self.tmp_root / "two_black_cards.mp4"
        _write_video(vp, frames, fps=fps)

        res = vd.process_video(
            vp, self.tmp_root / "out_cards", preset_name="short", subtitle_mode="none", enable_audio=False, keep_outro=True
        )
        self.assertEqual(res["dedup_revisits_skipped"], 0, "文字不同的两张黑底价格卡不应被误去重")
        self.assertGreaterEqual(res["images_count"], 3)

    def test_static_and_tiny_video(self):
        card = _make_textured_scene(320, 240, seed=55)
        vp_static = self.tmp_root / "static.mp4"
        _write_video(vp_static, [card] * 80, fps=20.0)
        r1 = vd.process_video(vp_static, self.tmp_root / "out_static", subtitle_mode="none", enable_audio=False)
        self.assertEqual(r1["images_count"], 1)
        self.assertTrue(r1["images"][0].startswith("01_keyframe_"))

        vp_tiny = self.tmp_root / "tiny.mp4"
        _write_video(vp_tiny, [card] * 12, fps=20.0)
        r2 = vd.process_video(vp_tiny, self.tmp_root / "out_tiny", subtitle_mode="none", enable_audio=False)
        self.assertGreaterEqual(r2["images_count"], 1)

    def test_unicode_path_and_sidecar_sub(self):
        card = _make_textured_scene(360, 240, seed=77)
        vp = self.tmp_root / "测试_中文路径[1080p].mp4"
        _write_video(vp, [card] * 60, fps=20.0)
        sp = self.tmp_root / "测试_中文路径[1080p].zh.srt"
        sp.write_text("1\n00:00:00,200 --> 00:00:02,500\n重点测试中文路径外挂字幕\n", encoding="utf-8")

        res = vd.process_video(vp, self.tmp_root / "输出_中文目录", enable_audio=False)
        self.assertEqual(res["subtitles_count"], 1)
        self.assertIn("外挂字幕", res["subtitle_source"])
        self.assertTrue(Path(res["image_paths"][0]).exists())

    def test_zoom_edge_cases(self):
        card = _make_textured_scene(360, 240, seed=11)
        vp = self.tmp_root / "zoom_src.mp4"
        _write_video(vp, [card] * 100, fps=20.0)  # 5.0s

        # 反序区间 + --zoom-raw
        z_rev = vd.export_zoom_clip(vp, self.tmp_root / "z_out", 3.5, 1.5, num_frames=4, save_raw_frames=True)
        self.assertEqual(z_rev["range_sec"], [1.5, 3.5])
        self.assertEqual(z_rev["frames_count"], 4)
        self.assertEqual(len(z_rev["files"]), 5)  # 4 raw + 1 grid

        # 越界区间 + 单帧
        z_oob = vd.export_zoom_clip(vp, self.tmp_root / "z_out2", 99.0, 120.0, num_frames=1)
        self.assertEqual(z_oob["frames_count"], 1)
        self.assertTrue(Path(z_oob["files"][0]).exists())

    def test_cli_batch_collision_and_fault_tolerance(self):
        bdir = self.tmp_root / "batch_in"
        bdir.mkdir(exist_ok=True)
        card = _make_textured_scene(320, 240, seed=88)
        _write_video(bdir / "same.mp4", [card] * 40, fps=20.0, fourcc="mp4v")
        _write_video(bdir / "same.avi", [card] * 40, fps=20.0, fourcc="MJPG")
        (bdir / "broken.mp4").write_bytes(b"not-a-valid-mp4-file")

        bout = self.tmp_root / "batch_out"
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(bdir), "-o", str(bout), "--subtitle-mode", "none", "--no-audio", "--json"],
            capture_output=True, text=True, encoding="utf-8", timeout=90, check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(len(data), 3)
        by_name = {Path(item["video"]).name: item for item in data}
        self.assertEqual(by_name["broken.mp4"]["status"], "error")
        self.assertEqual(by_name["same.mp4"]["status"], "ok")
        self.assertEqual(by_name["same.avi"]["status"], "ok")
        self.assertNotEqual(by_name["same.mp4"]["output_dir"], by_name["same.avi"]["output_dir"])
        self.assertTrue((bout / "same_mp4" / "manifest.json").exists())
        self.assertTrue((bout / "same_avi" / "manifest.json").exists())
        self.assertTrue((bout / "batch_index.md").exists())
        self.assertTrue((bout / "batch_manifest.json").exists())

    def test_cli_check_env_and_invalid_args(self):
        p_env = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--check-env", "--json"],
            capture_output=True, text=True, encoding="utf-8", timeout=20, check=True,
        )
        env = json.loads(p_env.stdout)
        self.assertTrue(env["core"]["opencv"])
        self.assertIn("optional_enhancers", env)

        p_bad1 = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "dummy.mp4", "--subtitle-band", "0.9,0.2"],
            capture_output=True, text=True, encoding="utf-8", timeout=20,
        )
        self.assertNotEqual(p_bad1.returncode, 0)

        p_bad2 = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "dummy.mp4", "--max-images", "0"],
            capture_output=True, text=True, encoding="utf-8", timeout=20,
        )
        self.assertNotEqual(p_bad2.returncode, 0)

        p_bad3 = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "dummy.mp4", "--range", "00:10", "00:05"],
            capture_output=True, text=True, encoding="utf-8", timeout=20,
        )
        self.assertNotEqual(p_bad3.returncode, 0)

    def test_streaming_scan_mode_low_memory(self):
        w, h, fps = 320, 180, 15
        s1 = _make_textured_scene(w, h, bg_rgb=(210, 120, 80), seed=10)
        s2 = _make_textured_scene(w, h, bg_rgb=(70, 140, 210), seed=20)
        s3 = _make_textured_scene(w, h, bg_rgb=(80, 190, 110), seed=30)
        vp = self.tmp_root / "stream_test.mp4"
        _write_video(vp, [s1] * 30 + [s2] * 30 + [s3] * 30, fps=fps)  # 6s, 90 frames
        preset = dataclasses.replace(vd.PRESETS["short"], sample_fps=10.0)
        metrics, vinfo, _, _ = vd.scan_video_dynamics(vp, preset=preset, stream_threshold=20)
        self.assertTrue(vinfo["streaming_scan"], "超过 stream_threshold 应自动切入流式低内存路径")
        self.assertTrue(all(m.small_gray is None and m.sub_edge_map is None for m in metrics))
        self.assertTrue(all(m.thumb_gray is not None for m in metrics))
        self.assertGreaterEqual(vinfo["hard_cuts_count"], 2)

    def test_slides_preset_same_template_pages(self):
        w, h, fps = 480, 270, 10
        font = _load_font(42)
        pages = []
        for title, body in [
            ("第 1 页：架构概览", "核心流程 A -> B -> C"),
            ("第 2 页：性能数据", "内存下降 98.5%"),
            ("第 3 页：GPU 加速", "RTX 5070 Ti CUDA"),
            ("第 4 页：总结规划", "三层按需下钻闭环"),
        ]:
            img = Image.new("RGB", (w, h), (245, 247, 250))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, w, 46), fill=(30, 64, 140))
            draw.text((26, 78), title, font=font, fill=(15, 23, 42))
            draw.text((26, 152), body, font=font, fill=(51, 65, 85))
            pages.append(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        frames = [p for p in pages for _ in range(25)]  # 4 pages × 2.5s = 10s
        vp = self.tmp_root / "slides_demo.mp4"
        _write_video(vp, frames, fps=fps)
        res = vd.process_video(vp, self.tmp_root / "out_slides", preset_name="slides", subtitle_mode="none", enable_audio=False)
        self.assertEqual(res["preset"], "slides")
        self.assertFalse(any("_grid" in fn for fn in res["images"]), "slides 预设不应生成动作拼图")
        self.assertGreaterEqual(res["images_count"], 4, f"同模板 4 页不同文字 PPT 应全部保留: {res['images']}")

    def test_index_mode_and_range_drilldown(self):
        w, h, fps = 320, 180, 10
        scenes = [
            _make_textured_scene(w, h, bg_rgb=(210, 90, 90), seed=101),
            _make_textured_scene(w, h, bg_rgb=(90, 190, 90), seed=102),
            _make_textured_scene(w, h, bg_rgb=(90, 110, 210), seed=103),
            _make_textured_scene(w, h, bg_rgb=(200, 180, 70), seed=104),
        ]
        frames = [s for s in scenes for _ in range(30)]  # 12s
        vp = self.tmp_root / "chap_demo.mp4"
        _write_video(vp, frames, fps=fps)
        srt = self.tmp_root / "chap_demo.srt"
        srt.write_text(
            "1\n00:00:00,200 --> 00:00:02,500\n第一章开场介绍\n\n"
            "2\n00:00:03,200 --> 00:00:05,500\n第二章核心原理重点\n\n"
            "3\n00:00:06,200 --> 00:00:08,500\n第三章实操演示\n\n"
            "4\n00:00:09,200 --> 00:00:11,500\n第四章总结回顾\n",
            encoding="utf-8",
        )
        # 1) --mode index
        r_idx = vd.process_video(vp, self.tmp_root / "out_idx", mode="index", enable_audio=False, query="核心原理")
        self.assertEqual(r_idx["mode"], "index")
        self.assertGreaterEqual(r_idx["chapters_count"], 2)
        self.assertTrue(Path(r_idx["chapters_json"]).exists())
        self.assertTrue(Path(r_idx["overview_markdown"]).exists())
        self.assertTrue(len(r_idx["contact_sheets"]) >= 1)
        self.assertTrue(Path(r_idx["contact_sheet_paths"][0]).exists())
        ov_txt = Path(r_idx["overview_markdown"]).read_text(encoding="utf-8")
        self.assertIn("--range", ov_txt)
        self.assertIn("🎯", ov_txt)

        # 2) --range 3.0~6.0 局部精读下钻（CLI 测试 MM:SS 格式）
        out_rng = self.tmp_root / "out_rng"
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(vp), "-o", str(out_rng), "--range", "00:03", "00:06", "--mode", "digest", "--no-audio", "--json"],
            capture_output=True, text=True, encoding="utf-8", timeout=60, check=True,
        )
        r_rng = json.loads(proc.stdout)
        self.assertEqual(r_rng["mode"], "digest")
        self.assertEqual(r_rng["range_sec"], [3.0, 6.0])
        self.assertEqual(r_rng["subtitles_count"], 1, f"局部下钻应仅保留区间内字幕: {r_rng}")
        self.assertIn("00m03s", r_rng["images"][0])

    def test_fast_cut_contact_sheet(self):
        w, h, fps = 320, 180, 10
        rng_colors = [
            (220, 60, 60), (60, 210, 60), (60, 80, 220), (220, 200, 50),
            (200, 60, 210), (50, 200, 210), (230, 130, 50), (130, 70, 210),
        ]
        frames = []
        for seg in range(18):  # 17 硬切
            col = rng_colors[seg % len(rng_colors)]
            sc = _make_textured_scene(w, h, bg_rgb=col, seed=200 + seg)
            frames.extend([sc] * 6)  # 0.6s/镜头, 总 10.8s
        vp = self.tmp_root / "fast_cut.mp4"
        _write_video(vp, frames, fps=fps)
        r_on = vd.process_video(vp, self.tmp_root / "out_fc_on", subtitle_mode="none", enable_audio=False, keep_outro=True)
        self.assertGreaterEqual(r_on["hard_cuts_count"], 14)
        self.assertEqual(r_on["contact_sheets"], ["00_contact_sheet.jpg"])
        self.assertTrue(Path(r_on["contact_sheet_paths"][0]).exists())
        r_off = vd.process_video(
            vp, self.tmp_root / "out_fc_off", subtitle_mode="none", enable_audio=False, keep_outro=True, enable_contact_sheet=False
        )
        self.assertEqual(r_off["contact_sheets"], [])

    def test_token_savings_and_comparison_chart(self):
        w, h, fps = 480, 270, 10
        s1 = _make_textured_scene(w, h, bg_rgb=(210, 110, 80), seed=301)
        s2 = _make_textured_scene(w, h, bg_rgb=(80, 140, 210), seed=302)
        vp = self.tmp_root / "tok_demo.mp4"
        _write_video(vp, [s1] * 40 + [s2] * 40, fps=fps)  # 8s, 80 frames
        out_dir = self.tmp_root / "out_tok"
        res = vd.process_video(
            vp, out_dir, subtitle_mode="none", enable_audio=False, comparison_chart=True, debug_stats=True,
        )
        ts = res["token_savings"]
        self.assertIn("gemini_1fps_flat", ts["token_models"])
        self.assertIn("gemini_1fps_tile768", ts["token_models"])
        self.assertIn("openai_high_512", ts["token_models"])
        self.assertIn("claude_vision", ts["token_models"])
        self.assertIn("patch_28x28", ts["token_models"])
        self.assertEqual(ts["raw"]["frames"], 80)
        self.assertGreater(ts["digest"]["images_count"], 0)
        self.assertTrue(res["comparison_chart"] and Path(res["comparison_chart"]).exists())
        self.assertGreater(Path(res["comparison_chart"]).stat().st_size, 10_000)
        md_txt = Path(res["prompt_markdown"]).read_text(encoding="utf-8")
        self.assertIn("上下文 Token 估算", md_txt)

    def test_macro_scene_chapter_segmentation_and_rep_avoid_credits(self):
        # 构造 90s 快剪序列（1 FPS）：前 38s 为场景 A（暖色微抖动快切），后 52s 为场景 B（冷色微抖动快切）
        # 等分点在 45s，但真实跨场景换店突变在 38s；且末尾 86~89s 为暗底高锐度片尾歌单屏
        h_a1 = np.zeros(16, dtype=np.float32); h_a1[1] = 0.7; h_a1[2] = 0.3
        h_a2 = np.zeros(16, dtype=np.float32); h_a2[1] = 0.4; h_a2[3] = 0.6
        h_b1 = np.zeros(16, dtype=np.float32); h_b1[10] = 0.7; h_b1[11] = 0.3
        h_b2 = np.zeros(16, dtype=np.float32); h_b2[10] = 0.4; h_b2[12] = 0.6
        ta = np.full((36, 64), 175, dtype=np.uint8)
        tb = np.full((36, 64), 85, dtype=np.uint8)
        metrics = []
        for t in range(90):
            in_a = t < 38
            hist = (h_a1 if t % 2 == 0 else h_a2) if in_a else (h_b1 if t % 2 == 0 else h_b2)
            thumb = ta if in_a else tb
            is_credit = t >= 86
            metrics.append(
                vd.FrameMetric(
                    frame_idx=t * 30,
                    timestamp=float(t),
                    hist=hist,
                    hist_diff=0.55 if t % 2 == 0 else 0.1,  # 模拟高频快切
                    local_motion=0.2,
                    sharpness=9500.0 if is_credit else (220.0 + (t % 5) * 10.0),
                    thumb_gray=thumb,
                    mean_gray=38.0 if is_credit else (150.0 if in_a else 110.0),
                    std_gray=55.0 if is_credit else 42.0,
                    dark_ratio=0.72 if is_credit else 0.12,
                )
            )
        # 在 45s 等分点放一条跨越句，38s 放句间停顿
        cues = [
            vd.SubtitleCue(34.0, 37.4, "第一家店吃完收尾"),
            vd.SubtitleCue(38.6, 42.0, "来到第二家新店"),
            vd.SubtitleCue(43.5, 47.0, "这句正好跨过机械等分点"),
        ]
        audio = vd.AudioAnalysis(has_audio=True, silence_gaps=[(37.5, 38.5)])
        chaps = vd.segment_video_chapters(metrics, cues, audio, vd.PRESETS["long"], target_chapters=2)
        self.assertEqual(len(chaps), 2)
        self.assertLessEqual(abs(chaps[0].end_sec - 38.0), 2.5, f"章节边界应吸附到真实换店点 38s 而非 45s: {chaps[0].end_sec}")
        self.assertLess(chaps[1].rep_timestamp, 84.0, f"末章代表帧应避开片尾暗底高锐度歌单屏: {chaps[1].rep_timestamp}")

    def test_reuse_subtitles_and_range_frame_reduction_denom(self):
        w, h, fps = 320, 180, 10
        scenes = [
            _make_textured_scene(w, h, bg_rgb=(200, 90, 90), seed=401),
            _make_textured_scene(w, h, bg_rgb=(90, 190, 100), seed=402),
            _make_textured_scene(w, h, bg_rgb=(90, 100, 210), seed=403),
            _make_textured_scene(w, h, bg_rgb=(210, 190, 80), seed=404),
        ]
        vp = self.tmp_root / "reuse_demo.mp4"
        _write_video(vp, [s for s in scenes for _ in range(30)], fps=fps)  # 12s = 120 frames
        cache_dir = self.tmp_root / "idx_cache"
        cache_dir.mkdir(exist_ok=True)
        (cache_dir / "subtitles.srt").write_text(
            "1\n00:00:00,500 --> 00:00:02,200\n第一段复用字幕\n\n"
            "2\n00:00:06,200 --> 00:00:08,400\n第三段复用目标字幕\n",
            encoding="utf-8",
        )
        # 传目录即可自动找到 subtitles.srt，并按 --range 00:06~00:09 精确过滤
        r_dir = vd.process_video(
            vp, self.tmp_root / "out_reuse_dir",
            range_start=6.0, range_end=9.0, mode="digest",
            enable_audio=False, reuse_subtitles=cache_dir,
        )
        self.assertEqual(r_dir["subtitles_count"], 1)
        self.assertIn("复用已有字幕", r_dir["subtitle_source"])
        # 分母应为区间 ~30 帧而非全片 120 帧
        self.assertTrue(r_dir["token_savings"]["is_range_scoped"])
        self.assertLessEqual(r_dir["token_savings"]["raw"]["frames"], 35)
        expected_red = round(max(0.0, (1.0 - r_dir["extracted_frames_total"] / r_dir["token_savings"]["raw"]["frames"]) * 100.0), 2)
        self.assertAlmostEqual(r_dir["estimated_frame_reduction_pct"], expected_red, delta=4.0)

    def test_diagnostic_plot_many_cuts_uniform_sampling(self):
        # 600 处硬切绘图应均匀抽样且不抛异常
        h0 = np.ones(8, dtype=np.float32) / 8.0
        metrics = [
            vd.FrameMetric(frame_idx=i, timestamp=float(i), hist=h0, hist_diff=0.8, local_motion=0.2, sharpness=100.0)
            for i in range(600)
        ]
        out_png = self.tmp_root / "many_cuts.png"
        vd.save_diagnostic_plot(metrics, [], [], vd.AudioAnalysis(), vd.PRESETS["long"], out_png)
        self.assertTrue(out_png.exists() and out_png.stat().st_size > 5_000)

    def test_v42_tile_aware_canvas_and_single_frame_bounds(self):
        # 横屏 3x3、3x4、4x4、4x5 必须严格锁入 1536x768（2 瓦片 = 516 tok）
        for w0, h0 in ((1280, 720), (1920, 1080)):
            for rows, cols in ((2, 2), (3, 3), (3, 4), (4, 4), (4, 5)):
                _, _, cw, ch = vd.solve_tile_aware_canvas(w0, h0, rows, cols, gap=4, max_edge=1536)
                self.assertLessEqual(cw, 1536, f"{w0}x{h0} {rows}x{cols} cw={cw} 越过 1536 瓦片线")
                self.assertLessEqual(ch, 768, f"{w0}x{h0} {rows}x{cols} ch={ch} 越过 768 瓦片线")
                self.assertEqual(vd._tile_tokens(cw, ch, 768, 258), 516)
        # 竖屏 2x4 严格锁入 1536x1536（<=4 瓦片）
        _, _, vw_c, vh_c = vd.solve_tile_aware_canvas(720, 1280, 2, 4, gap=4, max_edge=1536)
        self.assertLessEqual(vw_c, 1536)
        self.assertLessEqual(vh_c, 1536)
        # 单帧：普通定场 <=768（1 瓦片），高细节横屏 <=1536x768（2 瓦片）
        nw_lo, nh_lo = vd.fit_single_frame_to_tiles(1920, 1080, high_detail=False)
        self.assertLessEqual(max(nw_lo, nh_lo), 768)
        self.assertEqual(vd._tile_tokens(nw_lo, nh_lo, 768, 258), 258)
        nw_hi, nh_hi = vd.fit_single_frame_to_tiles(1920, 1080, high_detail=True)
        self.assertLessEqual(nw_hi, 1536)
        self.assertLessEqual(nh_hi, 768)
        self.assertEqual(vd._tile_tokens(nw_hi, nh_hi, 768, 258), 516)

    def test_v42_ocr_conf_weighting_and_2d_corner_box_suppression(self):
        # 高置信度干净句应击败多抠出 2 个低置信度噪声字的劣化变体
        clean_sc = vd.score_ocr_candidate("飓风相机Pro版", conf=0.90)
        noisy_sc = vd.score_ocr_candidate("胞风相机Pro版并营", conf=0.56)
        self.assertGreater(clean_sc, noisy_sc, f"clean={clean_sc:.2f} 应 > noisy={noisy_sc:.2f}")

        # 右下极角反复出现不同乱码（文本毫不相似），2D 空间 Box 聚类应自动剔除
        wins = [
            [("今天开海吃海鲜", 0.48, 0.52, 0.92), ("甲乙", 0.91, 0.80, 0.64)],
            [("海肠捞饭血好吃", 0.50, 0.50, 0.91), ("丙丁", 0.90, 0.82, 0.61)],
            [("皮皮虾特别肥美", 0.49, 0.51, 0.89), ("戊己", 0.92, 0.79, 0.66)],
            [("老板再来一盘", 0.47, 0.53, 0.93), ("庚辛", 0.91, 0.81, 0.62)],
            [("八种海鲜大包子", 0.51, 0.49, 0.90), ("壬癸", 0.90, 0.80, 0.65)],
        ]
        cleaned = vd.suppress_static_edge_tokens(wins)
        for row, bad in zip(cleaned, ("甲乙", "丙丁", "戊己", "庚辛", "壬癸")):
            joined = " ".join(row)
            self.assertNotIn(bad, joined, f"角落高频低置信度水印乱码 {bad} 应被抑制: {cleaned}")
        self.assertIn("海肠捞饭血好吃", " ".join(cleaned[1]))

    def test_v42_hsv_v_channel_and_cross_shot_local_diff(self):
        # 无彩色深灰 vs 亮白 UI 切换，补入 V 通道后距离应显著 > 0.25 且 <= 1.0
        dark_ui = np.full((90, 160, 3), 28, dtype=np.uint8)
        light_ui = np.full((90, 160, 3), 235, dtype=np.uint8)
        hd = vd.hist_distance(vd.compute_block_hsv_hist(dark_ui), vd.compute_block_hsv_hist(light_ui))
        self.assertGreater(hd, 0.25, f"补入亮度 V 通道后黑白 UI 切换距离应显著: {hd}")
        self.assertLessEqual(hd, 1.001)

        # 同背景跨镜头切回，但在中央放一块明显高对比新道具/白板，不应被误去重
        w, h, fps = 480, 270, 15
        bg = _make_textured_scene(w, h, bg_rgb=(170, 165, 155), seed=707)
        mid = _make_textured_scene(w, h, bg_rgb=(60, 130, 210), seed=708)
        bg_prop = bg.copy()
        cv2.rectangle(bg_prop, (150, 70), (330, 195), (250, 250, 250), -1)
        cv2.putText(bg_prop, "NEW", (185, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 15, 15), 4)
        vp = self.tmp_root / "prop_revisit.mp4"
        _write_video(vp, [bg] * 25 + [mid] * 25 + [bg_prop] * 25, fps=fps)
        res = vd.process_video(vp, self.tmp_root / "out_prop", preset_name="short", subtitle_mode="none", enable_audio=False, keep_outro=True)
        self.assertEqual(res["dedup_revisits_skipped"], 0, "切回同背景但局部新增明显白板道具时不应误去重")

    def test_v42_token_budget_zoom_crop_folding_debug_plot_and_no_clip(self):
        # 1) open_clip 已彻底移除
        self.assertFalse(hasattr(vd, "try_clip_query_scoring"))
        self.assertNotIn("open_clip", vd.check_environment()["optional_enhancers"])

        # 2) --zoom-crop 参数校验与实际裁切导出
        self.assertEqual(vd.parse_crop_box("0.1, 0.7, 0.9, 0.98"), (0.1, 0.7, 0.9, 0.98))
        for bad in ("0.1,0.2,0.3", "0.8,0.1,0.2,0.9", "0.1,0.1,0.12,0.9", "-0.1,0,0.5,0.5"):
            with self.assertRaises(ValueError):
                vd.parse_crop_box(bad)

        w, h, fps = 640, 360, 10
        scenes = [_make_textured_scene(w, h, bg_rgb=(40 + i * 30, 220 - i * 25, 100 + (i % 3) * 50), seed=800 + i) for i in range(6)]
        vp = self.tmp_root / "v42_feat.mp4"
        _write_video(vp, [s for s in scenes for _ in range(15)], fps=fps)  # 9s

        zres = vd.export_zoom_clip(vp, self.tmp_root / "z_crop", 0.5, 2.0, num_frames=1, crop_box=(0.25, 0.5, 0.75, 1.0))
        self.assertEqual(zres["crop_box"], [0.25, 0.5, 0.75, 1.0])
        self.assertEqual(zres["crop_px"], [160, 180, 480, 360])
        with Image.open(zres["files"][0]) as pim:
            self.assertEqual(pim.size, (320, 180))

        # 3) --token-budget 强约束 + --debug-plot 按需生成
        r_bud = vd.process_video(
            vp, self.tmp_root / "out_bud", preset_name="short", subtitle_mode="none",
            enable_audio=False, keep_outro=True, token_budget=774, debug_plot=True,
        )
        self.assertLessEqual(r_bud["token_savings"]["token_models"]["gemini_1fps_tile768"]["digest_visual_tokens"], 774)
        self.assertTrue(r_bud["diagnostic_plot"] and Path(r_bud["diagnostic_plot"]).exists())

        # 4) index 层 >120 条字幕默认折叠，inline_all_subs=True 全部展开
        many_cues = [vd.SubtitleCue(i * 0.5, i * 0.5 + 0.4, f"第{i}条测试字幕内容") for i in range(180)]
        chaps = [vd.ChapterInfo(1, 0.0, 45.0, 0, 5.0), vd.ChapterInfo(2, 45.0, 90.0, 450, 50.0)]
        vinfo = {"duration": 90.0, "width": 1280, "height": 720, "is_vertical": False}
        md_fold = vd.build_index_overview_markdown(
            vp, vinfo, vd.PRESETS["long"], chaps, ["01_chapter_sheet_p1.jpg"],
            many_cues, "test", [], vd.AudioAnalysis(), subtitles_srt_path="subtitles.srt",
        )
        md_full = vd.build_index_overview_markdown(
            vp, vinfo, vd.PRESETS["long"], chaps, ["01_chapter_sheet_p1.jpg"],
            many_cues, "test", [], vd.AudioAnalysis(), subtitles_srt_path="subtitles.srt", inline_all_subs=True,
        )
        self.assertIn("已自动折叠", md_fold)
        self.assertLess(len(md_fold), len(md_full) * 0.65)
        self.assertIn("第179条测试字幕内容", md_full)

    def test_v50_single_file_bundle_matches_vd_core(self):
        import build_single_file as bsf  # type: ignore
        expected = bsf.assemble_bundle(bsf.CORE_DIR).encode("utf-8")
        actual = bsf.OUT_FILE.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(actual, expected, "video_digest.py 与 src/vd_core/ 不同步，请运行 python build_single_file.py --sync-skill")

    def test_v50_gb2312_pinyin_and_phonetic_skeleton(self):
        # 核心同音/近音 ASR 混淆对必须拥有极高声韵相似度
        self.assertEqual(vd.text_to_phonetic_skeletons("赤身"), vd.text_to_phonetic_skeletons("刺身"))
        self.assertEqual(vd.text_to_phonetic_skeletons("大连"), vd.text_to_phonetic_skeletons("大脸"))
        self.assertEqual(vd.text_to_phonetic_skeletons("真鲍"), vd.text_to_phonetic_skeletons("蒸饱"))
        self.assertGreaterEqual(vd.phonetic_similarity("真鲍鱼", "蒸饱鱼"), 0.95)
        self.assertEqual(vd.char_to_pinyin("飓"), "ju")
        self.assertEqual(vd.char_to_pinyin("蚝"), "hao")
        self.assertEqual(vd.char_to_pinyin("相"), "xiang")
        self.assertEqual(vd.char_to_pinyin("机"), "ji")
        self.assertEqual(vd.char_to_pinyin("威"), "wei")
        self.assertLess(vd.phonetic_similarity("苹果手机", "火车站台"), 0.45)

    def test_v50_cross_correct_asr_and_dual_track_bm25(self):
        cues = [
            vd.SubtitleCue(10.0, 13.0, "今天来到大脸开海第一网", low_conf_words=[("大脸", 11.0, 11.6, 0.42)]),
            vd.SubtitleCue(28.0, 31.0, "这个金枪鱼刺身非常新鲜"),
            vd.SubtitleCue(50.0, 53.0, "我们大家一起看看普通风景"),
        ]
        vtags = [
            vd.VisualTag(timestamp=11.5, frame_idx=345, text="大连开海节", conf=0.92, region="top"),
            vd.VisualTag(timestamp=29.0, frame_idx=870, text="赤身拼盘", conf=0.90, region="middle"),
            vd.VisualTag(timestamp=72.0, frame_idx=2160, text="8种海鲜大包子 ¥20", conf=0.94, region="middle"),
        ]
        fixed, log = vd.cross_correct_asr_with_visual_ocr(cues, visual_tags=vtags)
        self.assertIn("大连", fixed[0].text)
        self.assertEqual(fixed[0].raw_text, "今天来到大脸开海第一网")
        self.assertIn("赤身", fixed[1].text)
        # 常用安全词不应被误改
        self.assertEqual(fixed[2].text, "我们大家一起看看普通风景")
        self.assertGreaterEqual(len(log), 2)

        # 双轨声韵 BM25：搜“刺身”应近音命中纠偏后的“赤身”，搜“海鲜大包子”应命中纯画面花字轨
        hits_ph = vd.search_dual_track_bm25("刺身", fixed, visual_tags=vtags, window_sec=15.0, stride_sec=7.5)
        self.assertTrue(hits_ph, "声韵 BM25 应能以“刺身”命中“赤身”窗口")
        self.assertTrue(hits_ph[0]["start"] <= 30.0 <= hits_ph[0]["end"])

        hits_tag = vd.search_dual_track_bm25("海鲜大包子", fixed, visual_tags=vtags, window_sec=15.0, stride_sec=7.5)
        self.assertTrue(hits_tag, "双轨 BM25 应能命中“只拍不说”的非底部花字")
        self.assertTrue(hits_tag[0]["start"] <= 72.0 <= hits_tag[0]["end"])
        self.assertTrue(vtags[2].query_hits)

    def test_v50_explainable_scorer_weights_mmr_and_quality_picker(self):
        # 1) 权重解析与无 query 自动归一化
        w_noq, lbl = vd.parse_score_weights("food", preset_name="vlog", has_query=False)
        self.assertEqual(lbl, "food")
        self.assertEqual(w_noq["query"], 0.0)
        self.assertAlmostEqual(sum(w_noq.values()), 1.0, places=3)

        w_cus, lbl_c = vd.parse_score_weights("motion=0.6,tags=0.4", preset_name="short", has_query=True)
        self.assertIn("custom", lbl_c)
        self.assertAlmostEqual(sum(w_cus.values()), 1.0, places=3)
        self.assertGreater(w_cus["motion"], w_cus["audio"])
        with self.assertRaises(ValueError):
            vd.parse_score_weights("bad_dim=0.5")
        with self.assertRaises(ValueError):
            vd.parse_score_weights("unknown_preset_xyz")

        # 2) 0~100 透明评分卡拆解一致性
        sc, bd = vd.score_digest_candidate(
            weights=w_noq,
            hist_diff=0.48,
            shot_dur=3.5,
            frame_quality=0.85,
            motion_val=0.12,
            dwell_val=0.05,
            burst_energy=0.0,
            audio_peaks=[vd.AudioPeak(timestamp=2.0, rms=0.8, onset=0.5)],
            ov_cues=[vd.SubtitleCue(1.0, 3.0, "注意看这个重点细节", is_highlight=True, matched_keywords=["注意看", "重点"])],
            ov_tags=[vd.VisualTag(2.0, 60, "20元永久使用", conf=0.93)],
        )
        self.assertTrue(60.0 <= sc <= 100.0)
        self.assertAlmostEqual(sum(bd.values()), sc, delta=0.6)

        # 3) MMR 去重选帧：压制视觉几乎相同的次高分候选，优先挑出视觉独特的候选
        h_a = np.zeros(972, dtype=np.float32)
        h_a[0] = 1.0
        h_a_dup = h_a.copy()
        h_b = np.zeros(972, dtype=np.float32)
        h_b[50] = 1.0
        fm_a1 = vd.FrameMetric(0, 1.0, h_a, 0.5, 0.0, 100.0, thumb_gray=np.full((36, 64), 40, dtype=np.uint8))
        fm_a2 = vd.FrameMetric(300, 10.0, h_a_dup, 0.5, 0.0, 100.0, thumb_gray=np.full((36, 64), 41, dtype=np.uint8))
        fm_b = vd.FrameMetric(280, 9.5, h_b, 0.5, 0.0, 100.0, thumb_gray=np.full((36, 64), 190, dtype=np.uint8))
        it_a1 = vd.DigestItem("keyframe", 1.0, 1.0, [0], [1.0], score_100=90.0)
        it_a2 = vd.DigestItem("keyframe", 10.0, 10.0, [300], [10.0], score_100=85.0)
        it_b = vd.DigestItem("keyframe", 9.5, 9.5, [280], [9.5], score_100=78.0)
        picked = vd.select_keyframes_mmr(
            [(9.0, it_a1, fm_a1), (8.5, it_a2, fm_a2), (7.8, it_b, fm_b)],
            kf_budget=2, planned_grids=[], grid_metrics=[], t_start_all=0.0, t_end_all=12.0, max_images=2, mmr_lambda=0.55,
        )
        picked_ids = {it.frame_indices[0] for it in picked}
        self.assertEqual(picked_ids, {0, 280}, f"MMR 应选视觉独特帧 280 而非重复帧 300: {picked_ids}")

        # 4) 综合画质挑帧器：锐度接近时优先选正常曝光/构图帧，而非过曝低质帧
        fm_bad = vd.FrameMetric(1, 0.1, h_a, 0.0, 0.0, 120.0, mean_gray=232.0, std_gray=12.0, quality_score=0.18)
        fm_good = vd.FrameMetric(2, 0.2, h_a, 0.0, 0.0, 114.0, mean_gray=126.0, std_gray=52.0, quality_score=0.88)
        best_m, best_q = vd.pick_best_metric([fm_bad, fm_good], quality_weight=0.40)
        self.assertEqual(best_m.frame_idx, 2)
        self.assertGreater(best_q, 70.0)

    def test_v50_blur_double_threshold_and_dwell_change(self):
        # 持续甩头 2.0s（20 帧连续低锐度）导致局部 loc_p75 坍塌时，全局双阈值仍应标为模糊
        sharp = np.array([220.0] * 18 + [28.0] * 20 + [230.0] * 18, dtype=np.float64)
        stds = np.full_like(sharp, 45.0)
        flags, _ = vd._detect_blur_flags(sharp, stds, sample_fps=10.0)
        self.assertGreaterEqual(int(np.sum(flags[18:38])), 16, f"持续甩头段应被双阈值识别为模糊: {int(np.sum(flags[18:38]))}/20")
        self.assertEqual(int(np.sum(flags[:12])), 0)

        # 阶跃驻留差分：UI 弹窗在前->当前出现、当前->后保持静止，三帧 minimum=0 但 dwell_change 显著
        d_prev = np.zeros((100, 160), dtype=np.uint8)
        d_prev[25:75, 40:120] = 180
        d_next = np.zeros((100, 160), dtype=np.uint8)
        m_sc, dw_sc, bbox, _ = vd._compute_motion_and_dwell(d_prev, d_next, 160, 100, min_contour_px=60.0)
        self.assertGreater(dw_sc, 0.50)
        self.assertGreater(m_sc, 0.25)
        self.assertIsNotNone(bbox)

    def test_v50_pyav_and_opencv_decoder_e2e_manifest_fields(self):
        w, h, fps = 480, 270, 12
        scenes = [_make_textured_scene(w, h, bg_rgb=(50 + i * 45, 200 - i * 35, 80 + i * 30), seed=900 + i) for i in range(4)]
        vp = self.tmp_root / "v50_dec.mp4"
        _write_video(vp, [s for s in scenes for _ in range(18)], fps=fps)  # 6s

        r_auto = vd.process_video(
            vp, self.tmp_root / "out_v50_auto", preset_name="short", subtitle_mode="none",
            enable_audio=False, keep_outro=True, weights_spec="food", mmr_lambda=0.65,
        )
        self.assertTrue(r_auto["decoder_backend"].startswith(("pyav:", "opencv")))
        self.assertEqual(r_auto["score_weights_profile"], "food")
        self.assertEqual(r_auto["mmr_lambda"], 0.65)
        self.assertTrue(r_auto["items_scores"])
        self.assertGreater(r_auto["items_scores"][0]["score_100"], 0.0)
        # v5.1 默认纯净模式不向 AI 灌评分小作文与 Token 喜报，开启 debug_stats=True 才展示
        md_clean = Path(r_auto["prompt_markdown"]).read_text(encoding="utf-8")
        self.assertNotIn("分值 `", md_clean)
        self.assertNotIn("上下文 Token 估算", md_clean)
        self.assertTrue(Path(r_auto["notes_markdown"]).is_file())

        r_dbg = vd.process_video(
            vp, self.tmp_root / "out_v50_dbg", preset_name="short", subtitle_mode="none",
            enable_audio=False, keep_outro=True, weights_spec="food", debug_stats=True,
        )
        self.assertIn("分值 `", Path(r_dbg["prompt_markdown"]).read_text(encoding="utf-8"))

        r_cv = vd.process_video(
            vp, self.tmp_root / "out_v50_cv", preset_name="short", subtitle_mode="none",
            enable_audio=False, keep_outro=True, decoder="opencv",
        )
        self.assertEqual(r_cv["decoder_backend"], "opencv")

    def test_v50_visual_tags_filter_bottom_sub_and_static_logo(self):
        # 模拟 RapidOCR 输出：含底部字幕（应过滤）、6/6 帧右上角静态台标（应抑制）与中部动态花字（应保留）
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        anchors = [(i * 30, float(i * 5.0), dummy) for i in range(6)]
        seq_res = []
        for i in range(6):
            items = [
                ([[520, 10], [630, 10], [630, 36], [520, 36]], "频道TV", 0.95),     # 静态角落台标
                ([[180, 310], [460, 310], [460, 345], [180, 345]], f"底部口播第{i}句", 0.92),  # 底部字幕带
            ]
            if i == 2:
                items.append(([[200, 140], [440, 140], [440, 185], [200, 185]], "海鲜大包子 20元", 0.91))
            seq_res.append((items, None))

        call_i = {"k": 0}
        def _fake_engine(_arr):
            out = seq_res[call_i["k"]]
            call_i["k"] += 1
            return out

        from unittest import mock as _mock
        with _mock.patch.object(vd, "_get_rapidocr_engine", return_value=_fake_engine):
            with _mock.patch.object(vd.importlib.util, "find_spec", return_value=object()):
                tags, hws = vd.extract_visual_tags_from_anchors(anchors, sub_band=(0.80, 0.99), max_frames=6)
        texts = [t.text for t in tags]
        self.assertEqual(texts, ["海鲜大包子20元"])
        self.assertEqual(tags[0].region, "middle")
        self.assertTrue(any("20元" in w or "海鲜大包子" in w for w in hws), f"热词提取异常: {hws}")

    def test_v51_chat_preset_hard_image_cap_and_zero_persona_pollution(self):
        w, h, fps = 480, 270, 12
        scenes = [_make_textured_scene(w, h, bg_rgb=(40 + i * 35, 190 - i * 25, 70 + i * 30), seed=950 + i) for i in range(6)]
        vp = self.tmp_root / "chat_demo.mp4"
        _write_video(vp, [s for s in scenes for _ in range(18)], fps=fps)  # 9s, 6 scenes

        res = vd.process_video(
            vp, self.tmp_root / "out_chat", preset_name="chat", max_images=2,
            subtitle_mode="none", enable_audio=False, keep_outro=True,
        )
        self.assertEqual(res["preset"], "chat")
        self.assertLessEqual(res["images_count"], 2)
        self.assertEqual(res["contact_sheets"], [])
        md_txt = Path(res["prompt_markdown"]).read_text(encoding="utf-8")
        self.assertIn("[视频内容参考]", md_txt)
        self.assertNotIn("提问区", md_txt)
        self.assertNotIn("上下文 Token 估算", md_txt)
        self.assertNotIn("分值 `", md_txt)
        notes_txt = Path(res["notes_markdown"]).read_text(encoding="utf-8")
        self.assertIn("](images/", notes_txt)

    def test_v51_sdk_digest_for_chat_openai_content_and_cache_search(self):
        w, h, fps = 480, 270, 10
        s1 = _make_textured_scene(w, h, bg_rgb=(200, 90, 90), seed=961)
        s2 = _make_textured_scene(w, h, bg_rgb=(90, 160, 220), seed=962)
        vp = self.tmp_root / "sdk_demo.mp4"
        _write_video(vp, [s1] * 35 + [s2] * 35, fps=fps)
        # 放一条同目录旁挂字幕供 cache search 验证
        (self.tmp_root / "sdk_demo.srt").write_text(
            "1\n00:00:00,500 --> 00:00:03,000\n今天带大家看大连海鲜大包子二十块钱一个\n\n"
            "2\n00:00:03,500 --> 00:00:06,500\n最后老板送了一盘免费的小菜\n",
            encoding="utf-8",
        )
        out_dir = self.tmp_root / "out_sdk"
        res = vd.digest_for_chat(vp, max_images=2, output_dir=out_dir)
        self.assertEqual(res["status"], "ok")
        self.assertLessEqual(res["images_count"], 2)
        self.assertIn("海鲜大包子", res["text_context"])

        oai_content = vd.build_openai_vision_content(res, user_prompt="哈哈快看这个")
        self.assertEqual(oai_content[0]["type"], "text")
        self.assertIn("哈哈快看这个", oai_content[0]["text"])
        img_parts = [c for c in oai_content if c["type"] == "image_url"]
        self.assertEqual(len(img_parts), res["images_count"])
        self.assertTrue(img_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

        sr = vd.search_video_cache(out_dir, "海鲜大包子")
        self.assertEqual(sr["status"], "ok")
        self.assertGreaterEqual(sr["hits_count"], 1)

    def test_v51_extract_url_from_share_text_and_noise_filters(self):
        dy = "4.89 复制打开抖音，看看【爆笑猫咪反转】 https://v.douyin.com/iYAbCdEf/ 复制此链接"
        self.assertEqual(vd.extract_url_from_text(dy), "https://v.douyin.com/iYAbCdEf/")
        bili = "【神操作】https://b23.tv/abc1234。"
        self.assertEqual(vd.extract_url_from_text(bili), "https://b23.tv/abc1234")
        self.assertIsNone(vd.extract_url_from_text(r"C:\videos\demo.mp4"))

        # 验证花字过滤器拦截顶栏时间 14:59、抖音号 54457390939、短英文噪音 LET，但保留真实中文花字
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        anchors = [(i * 20, float(i * 4.0), dummy) for i in range(4)]
        fake_items = [
            ([[20, 8], [80, 8], [80, 22], [20, 22]], "14:59", 0.98),
            ([[460, 20], [610, 20], [610, 42], [460, 42]], "54457390939", 0.96),
            ([[300, 120], [360, 120], [360, 150], [300, 150]], "LET", 0.90),
            ([[180, 140], [450, 140], [450, 185], [180, 185]], "笑死我了大反转", 0.93),
        ]
        from unittest import mock as _mock
        with _mock.patch.object(vd, "_get_rapidocr_engine", return_value=lambda _a: (fake_items, None)):
            with _mock.patch.object(vd.importlib.util, "find_spec", return_value=object()):
                tags, _ = vd.extract_visual_tags_from_anchors(anchors, sub_band=(0.82, 0.99), max_frames=4)
        self.assertEqual([t.text for t in tags], ["笑死我了大反转"])

    def test_v51_bm25_interval_merge_and_no_phonetic_false_positive(self):
        cues = [
            vd.SubtitleCue(start=10.0, end=14.0, text="老板说这个海鲜大包子皮薄馅大"),
            vd.SubtitleCue(start=18.0, end=22.0, text="里面有赤身和虾仁特别鲜"),
            vd.SubtitleCue(start=120.0, end=126.0, text="这里是一位书法老板在写特价菜生大烤和针帽"),
        ]
        hits = vd.search_dual_track_bm25("刺身 大连海鲜包子", cues, window_sec=15.0, stride_sec=7.5, top_k=6)
        # 10~22s 两个相邻重叠滑窗应合并为单一连续区间，且 120s 书法老板段绝不可被误判为 ≈刺身/≈鲜包
        self.assertEqual(len(hits), 1, f"应合并重叠滑窗并拒绝假阳性，实际: {hits}")
        self.assertLessEqual(hits[0]["start"], 11.0)
        self.assertGreaterEqual(hits[0]["end"], 21.0)
        self.assertIn("刺身", hits[0]["phonetic_hits"])

    def test_v51_external_asr_api_mock_and_sensevoice_tags(self):
        wav_p = self.tmp_root / "tiny_voice.wav"
        t_arr = np.linspace(0.0, 2.0, 32000, dtype=np.float32)
        _make_wav(wav_p, 0.3 * np.sin(2 * np.pi * 300.0 * t_arr), sr=16000)

        class _FakeResp:
            def __init__(self, payload: dict):
                self._b = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            def read(self):
                return self._b
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        from unittest import mock as _mock
        sv_payload = {"text": "<|zh|><|HAPPY|><|LAUGHTER|>哈哈这也太离谱了吧！<|APPLAUSE|>绝了！"}
        with _mock.patch.object(vd.urllib.request, "urlopen", return_value=_FakeResp(sv_payload)):
            cues, src = vd.try_external_asr_api(
                wav_p, max_time=2.0, api_url="https://api.siliconflow.cn/v1",
                api_key="sk-test", api_model="FunAudioLLM/SenseVoiceSmall",
            )
        self.assertIn("SenseVoiceSmall", src)
        joined = " ".join(c.text for c in cues)
        self.assertIn("[笑声]", joined)
        self.assertIn("[掌声]", joined)
        self.assertIn("太离谱", joined)

    def test_v51_compact_json_cli_and_repo_skill_md_portable(self):
        # 1) 验证仓库内置 SKILL.md 存在且不含本机用户名硬编码
        repo_skill = SCRIPT_PATH.parent / "skills" / "video-ai-digest" / "SKILL.md"
        self.assertTrue(repo_skill.is_file())
        skill_txt = repo_skill.read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", skill_txt)
        self.assertIn("--preset chat", skill_txt)

        # 2) 验证 CLI --json stdout 为精简句柄（不含 500 行 items_scores / token_savings 膨胀）
        w, h, fps = 320, 240, 10
        vp = self.tmp_root / "compact_cli.mp4"
        _write_video(vp, [_make_textured_scene(w, h, seed=977)] * 25, fps=fps)
        out_c = self.tmp_root / "out_compact_cli"
        cp = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(vp), "-o", str(out_c), "--preset", "chat", "--subtitle-mode", "none", "--no-audio", "--json"],
            capture_output=True, text=True, check=True, encoding="utf-8", errors="ignore",
        )
        obj = json.loads(cp.stdout)
        self.assertEqual(obj["status"], "ok")
        self.assertEqual(obj["preset"], "chat")
        self.assertNotIn("items_scores", obj)
        self.assertNotIn("token_savings", obj)
        self.assertTrue(Path(obj["manifest_json"]).is_file())


if __name__ == "__main__":
    unittest.main()
