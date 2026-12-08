#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video-AI-Digest v5.1 (专为 AI 群聊助手 / AI 养成与多模态 Agent 打造的超省钱极速看视频引擎)
=========================================================================================
由 `build_single_file.py` 从 `src/vd_core/` 自动拼装生成。
请优先编辑 `src/vd_core/*.py` 后运行 `python build_single_file.py --sync-skill`。

核心能力：
  - `--preset chat` 群聊/养成极速低费模式：1~3 张高密度漫画分镜图 + 零人设污染纯净剧本
  - 一行 Python SDK (`digest_for_chat` / `build_openai_vision_content`) + 轻量薄壳 MCP Server
  - 可选外部极速 ASR API（兼容硅基流动免费 SenseVoice / Groq，无显卡小服务器 1~2 秒出字）
  - PyAV 真实 PTS 高速流式解码 + 零落盘内存 OCR + GPU 批处理本地离线 ASR + 国内镜像自动回退
  - 非底部画面花字轨去噪 + 声画交叉纠偏 + 区间合并双轨声韵 BM25 + 长视频 `index -> --range -> --zoom`
"""

from __future__ import annotations

import argparse
import base64
import bisect
from collections import Counter, deque
import dataclasses
import difflib
import functools
import glob
import importlib.util
import json
import math
import os
import re
import shutil
import site
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_MISSING_CORE_PKGS: List[str] = []
try:
    import cv2
except ImportError:
    _MISSING_CORE_PKGS.append("opencv-python")
try:
    import numpy as np
except ImportError:
    _MISSING_CORE_PKGS.append("numpy")
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    _MISSING_CORE_PKGS.append("Pillow")

if _MISSING_CORE_PKGS:
    print(
        "[Video-AI-Digest] 缺少基础依赖: " + ", ".join(_MISSING_CORE_PKGS) + "\n"
        "请先运行一键安装命令：\n"
        "  pip install -r requirements.txt\n"
        "或最小安装：\n"
        "  pip install " + " ".join(_MISSING_CORE_PKGS),
        file=sys.stderr,
    )
    raise SystemExit(2)


# ----------------------------------------------------------------------------
# [vd_core.config]  (source: src/vd_core/config.py)
# ----------------------------------------------------------------------------
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv"}

# 运行日志函数（--json 模式下自动输出到 stderr，保证 stdout 是纯净 JSON）
_LOG_TO_STDERR = False


def log_info(msg: str) -> None:
    stream = sys.stderr if _LOG_TO_STDERR else sys.stdout
    print(msg, file=stream)


# ============================================================================
# 场景预设配置
# ============================================================================

@dataclasses.dataclass
class PresetConfig:
    name: str
    label: str
    sample_fps: float
    max_images: int
    grid_spec: str
    auto_subtitle_band: bool
    default_sub_band: Tuple[float, float]
    extract_top_title: bool
    top_title_band: Tuple[float, float]
    global_dedup: bool
    dedup_threshold: float
    scene_cut_threshold: float
    abs_motion_floor: float
    min_burst_duration: float
    min_roi_ratio: float
    subtitle_guided: bool
    trim_platform_outro: bool = True
    min_grid_span: float = 1.6
    min_gap_to_fill: float = 2.4
    audio_guided: bool = True
    allow_grids: bool = True


PRESETS: Dict[str, PresetConfig] = {
    "chat": PresetConfig(
        name="chat",
        label="AI 群聊/养成极速低费模式（1~3 张高密度漫画分镜图 + 零人设污染剧本，适配中转站限图数与秒回群聊）",
        sample_fps=6.0,
        max_images=2,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.58, 0.90),
        extract_top_title=True,
        top_title_band=(0.04, 0.22),
        global_dedup=True,
        dedup_threshold=0.14,
        scene_cut_threshold=0.32,
        abs_motion_floor=0.024,
        min_burst_duration=0.40,
        min_roi_ratio=0.005,
        subtitle_guided=True,
        trim_platform_outro=True,
        min_grid_span=1.2,
        min_gap_to_fill=2.5,
        audio_guided=True,
        allow_grids=True,
    ),
    "short": PresetConfig(
        name="short",
        label="短视频模式（抖音/小红书/B站：高采样、竖屏适配、去片尾、自动字幕带、顶部标题、声画联动、全局去重）",
        sample_fps=12.0,
        max_images=6,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.56, 0.87),
        extract_top_title=True,
        top_title_band=(0.04, 0.22),
        global_dedup=True,
        dedup_threshold=0.14,
        scene_cut_threshold=0.32,
        abs_motion_floor=0.022,
        min_burst_duration=0.35,
        min_roi_ratio=0.004,
        subtitle_guided=True,
        trim_platform_outro=True,
        min_grid_span=1.6,
        min_gap_to_fill=2.2,
        audio_guided=True,
    ),
    "vlog": PresetConfig(
        name="vlog",
        label="随手拍 Vlog 模式（混合抗抖、声画联动、均衡采样、保留生活细节）",
        sample_fps=8.0,
        max_images=8,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.74, 0.96),
        extract_top_title=False,
        top_title_band=(0.04, 0.20),
        global_dedup=True,
        dedup_threshold=0.11,
        scene_cut_threshold=0.35,
        abs_motion_floor=0.026,
        min_burst_duration=0.45,
        min_roi_ratio=0.005,
        subtitle_guided=True,
        trim_platform_outro=True,
        min_grid_span=1.8,
        min_gap_to_fill=3.5,
        audio_guided=True,
    ),
    "long": PresetConfig(
        name="long",
        label="长视频模式（低采样+快速Seek提速、强去重、适合测评/教程/会议）",
        sample_fps=3.0,
        max_images=12,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.74, 0.96),
        extract_top_title=False,
        top_title_band=(0.04, 0.18),
        global_dedup=True,
        dedup_threshold=0.15,
        scene_cut_threshold=0.32,
        abs_motion_floor=0.028,
        min_burst_duration=0.80,
        min_roi_ratio=0.005,
        subtitle_guided=True,
        trim_platform_outro=False,
        min_grid_span=2.4,
        min_gap_to_fill=12.0,
        audio_guided=True,
        allow_grids=True,
    ),
    "slides": PresetConfig(
        name="slides",
        label="PPT/网课/会议翻页模式（关闭动作拼图，按画面与版面翻页去重，每页保留 1 张高清单帧 + 同期字幕）",
        sample_fps=1.2,
        max_images=12,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.82, 0.99),
        extract_top_title=False,
        top_title_band=(0.02, 0.16),
        global_dedup=True,
        dedup_threshold=0.06,
        scene_cut_threshold=0.18,
        abs_motion_floor=0.05,
        min_burst_duration=2.0,
        min_roi_ratio=0.01,
        subtitle_guided=True,
        trim_platform_outro=False,
        min_grid_span=3.0,
        min_gap_to_fill=28.0,
        audio_guided=False,
        allow_grids=False,
    ),
}

PLATFORM_NOISE_PATTERNS = (
    r"抖音搜索", r"来抖音", r"发现更多创作者", r"记录美好生活", r"抖音号", r"douyin",
    r"快手号", r"快手搜索", r"小红书号", r"小红书搜索", r"视频号", r"微信搜索",
    r"bilibili", r"哔哩哔哩", r"一键三连", r"剪映", r"capcut", r"tiktok",
    r"^(?:抖音|快手|小红书|微信|微博|b站|西瓜视频|好看视频|腾讯视频|爱奇艺|优酷|kuaishou)$",
    r"^\d{1,2}:\d{2}(?::\d{2})?$",
    r"^\d{5,}$",
    r"^(?:5g|4g|3g|wifi|hd|uhd|4k|hdr|raw|live|pro|let|0\.5x|1x|2x|3x|5x|\d{1,3}%)$",
)

HIGHLIGHT_KEYWORDS = (
    "注意看", "看这个", "快看", "仔细看", "重点", "关键", "结果", "突然", "居然",
    "竟然", "没想到", "反转", "离谱", "变化", "变色", "对比", "区别", "隐藏",
    "秘诀", "教程", "第一步", "第二步", "第三步", "最后", "总结", "避坑", "揭晓",
    "真假", "测评", "打开", "展示", "特写", "看一眼", "吓", "绝了", "推荐",
    "look", "watch", "suddenly", "result", "compare", "secret", "warning", "finally",
)

QUERY_STOPWORDS = {
    "这个", "那个", "视频", "里面", "请问", "帮我", "看看", "一下", "什么", "怎么",
    "如何", "怎样", "哪些", "具体", "详细", "画面", "出现", "以及", "还是", "是不是",
    "是什么", "有什么", "为什么", "表达", "讲了", "说了", "意思", "内容", "主要",
    "有没有", "是否", "可以", "哪里", "哪个", "多少", "时候", "觉得", "分析", "总结",
    "the", "this", "that", "video", "what", "when", "where", "how", "why", "does",
    "is", "are", "was", "were", "in", "on", "of", "to", "for", "and", "or", "with", "about",
}

# 可解释重点打分器（0~100 分）各维度默认权重表（运行时按是否提供 --query 自动归一化）
SCORE_WEIGHT_KEYS: Tuple[str, ...] = ("visual", "motion", "audio", "subtitle", "tags", "query")

SCORE_WEIGHT_PRESETS: Dict[str, Dict[str, float]] = {
    "balanced": {"visual": 0.24, "motion": 0.22, "audio": 0.14, "subtitle": 0.18, "tags": 0.12, "query": 0.10},
    "chat":     {"visual": 0.26, "motion": 0.24, "audio": 0.12, "subtitle": 0.16, "tags": 0.14, "query": 0.08},
    "short":    {"visual": 0.22, "motion": 0.26, "audio": 0.15, "subtitle": 0.15, "tags": 0.14, "query": 0.08},
    "vlog":     {"visual": 0.24, "motion": 0.22, "audio": 0.14, "subtitle": 0.18, "tags": 0.12, "query": 0.10},
    "long":     {"visual": 0.22, "motion": 0.14, "audio": 0.12, "subtitle": 0.24, "tags": 0.16, "query": 0.12},
    "slides":   {"visual": 0.34, "motion": 0.06, "audio": 0.04, "subtitle": 0.28, "tags": 0.18, "query": 0.10},
    "food":     {"visual": 0.24, "motion": 0.18, "audio": 0.12, "subtitle": 0.16, "tags": 0.22, "query": 0.08},
    "action":   {"visual": 0.18, "motion": 0.38, "audio": 0.16, "subtitle": 0.10, "tags": 0.10, "query": 0.08},
    "talk":     {"visual": 0.18, "motion": 0.08, "audio": 0.16, "subtitle": 0.34, "tags": 0.14, "query": 0.10},
}

SCORE_WEIGHT_LABELS_ZH: Dict[str, str] = {
    "visual": "视觉换景",
    "motion": "动作幅度",
    "audio": "音频爆发",
    "subtitle": "字幕信息",
    "tags": "画面花字",
    "query": "提问相关",
}


# ============================================================================
# 数据结构
# ============================================================================

@dataclasses.dataclass
class FrameMetric:
    frame_idx: int
    timestamp: float
    hist: np.ndarray
    hist_diff: float
    local_motion: float
    sharpness: float
    is_blur: bool = False
    is_soft_cut: bool = False
    motion_bbox: Optional[Tuple[float, float, float, float]] = None
    motion_area_ratio: float = 0.0
    sub_edge_map: Optional[np.ndarray] = None
    small_gray: Optional[np.ndarray] = None
    small_bgr: Optional[np.ndarray] = None
    thumb_gray: Optional[np.ndarray] = None
    mean_gray: float = 128.0
    std_gray: float = 40.0
    dark_ratio: float = 0.0
    white_ratio: float = 0.0
    sub_ink_ratio: float = 0.0
    sub_edge_diff: float = 0.0
    query_sim: float = 0.0
    dwell_change: float = 0.0       # 帧间阶跃驻留变化（检测 UI 弹窗/新物体出现后停留）
    exposure_score: float = 0.8     # 曝光均衡度 (0~1)
    color_score: float = 0.5        # 色彩饱和与对比度 (0~1)
    composition_score: float = 0.5  # 中心/三分法梯度构图分 (0~1)
    quality_score: float = 0.5      # 静态画质综合分 (0~1，不含池内相对锐度)


@dataclasses.dataclass
class AudioPeak:
    timestamp: float
    rms: float
    onset: float
    label: str = "音量突增"


@dataclasses.dataclass
class AudioAnalysis:
    has_audio: bool = False
    backend: str = ""
    duration: float = 0.0
    mean_rms: float = 0.0
    active_ratio: float = 0.0
    times: List[float] = dataclasses.field(default_factory=list)
    rms_norm: List[float] = dataclasses.field(default_factory=list)
    peaks: List[AudioPeak] = dataclasses.field(default_factory=list)
    silence_gaps: List[Tuple[float, float]] = dataclasses.field(default_factory=list)
    saved_wav: str = ""


@dataclasses.dataclass
class ChapterInfo:
    chapter_id: int
    start_sec: float
    end_sec: float
    rep_frame_idx: int
    rep_timestamp: float
    cuts_count: int = 0
    audio_peaks_count: int = 0
    subtitle_count: int = 0
    summary_text: str = ""
    keywords: List[str] = dataclasses.field(default_factory=list)
    query_hits: List[str] = dataclasses.field(default_factory=list)
    sheet_filename: str = ""
    cell_index: int = 0


@dataclasses.dataclass
class SubtitleCue:
    start: float
    end: float
    text: str
    is_highlight: bool = False
    matched_keywords: List[str] = dataclasses.field(default_factory=list)
    query_hits: List[str] = dataclasses.field(default_factory=list)
    low_conf_words: List[Tuple[str, float, float, float]] = dataclasses.field(default_factory=list)
    raw_text: str = ""
    corrected_from: List[str] = dataclasses.field(default_factory=list)
    bm25_score: float = 0.0


@dataclasses.dataclass
class VisualTag:
    """非底部画面花字 / 标题 / 价格牌 / 菜名等视觉文字锚点。"""
    timestamp: float
    frame_idx: int
    text: str
    conf: float = 0.0
    bbox_norm: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    region: str = "middle"          # "top" | "middle" | "overlay"
    query_hits: List[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class DigestItem:
    kind: str                 # "keyframe" | "grid" | "revisit"
    start_time: float
    end_time: float
    frame_indices: List[int]
    timestamps: List[float]
    image_filename: str = ""
    description: str = ""
    grid_rows: int = 0
    grid_cols: int = 0
    roi_boxes: Optional[List[Optional[Tuple[float, float, float, float]]]] = None
    revisit_ref: str = ""
    trigger_reason: str = ""
    anchor_hist: Optional[np.ndarray] = None
    priority_score: float = 1.0
    high_detail: bool = False
    score_100: float = 0.0
    score_breakdown: Dict[str, float] = dataclasses.field(default_factory=dict)
    frame_quality: float = 0.0
    mmr_diversity: float = 1.0


# ----------------------------------------------------------------------------
# [vd_core.env_utils]  (source: src/vd_core/env_utils.py)
# ----------------------------------------------------------------------------
# ============================================================================
# 通用工具函数 & 环境自检
# ============================================================================

_BINARY_CACHE: Dict[str, str] = {}
_RAPIDOCR_ENGINE_CACHE: Dict[str, object] = {}
_FASTER_WHISPER_CACHE: Dict[Tuple[str, str], object] = {}
_DLL_DIR_HANDLES: List[object] = []
_NVIDIA_DLL_REGISTERED = False


def _register_nvidia_dll_dirs() -> List[str]:
    """Windows 下自动注册 pip 安装的 nvidia/*/bin DLL 目录（cublas/cudnn/nvrtc 等），保留句柄防 GC 回收。"""
    global _NVIDIA_DLL_REGISTERED
    found_dirs: List[str] = []
    if os.name != "nt":
        return found_dirs
    bases: List[str] = []
    try:
        usp = site.getusersitepackages()
        if isinstance(usp, str):
            bases.append(usp)
    except Exception:
        pass
    try:
        bases.extend(site.getsitepackages())
    except Exception:
        pass
    seen: set[str] = set()
    cur_path = os.environ.get("PATH", "")
    cur_parts = {p.lower() for p in cur_path.split(os.pathsep) if p}
    for base in bases:
        nv_root = Path(base) / "nvidia"
        if not nv_root.is_dir():
            continue
        for bin_dir in sorted(nv_root.glob("*/bin")):
            if not bin_dir.is_dir():
                continue
            ds = str(bin_dir.resolve())
            if ds.lower() in seen:
                continue
            seen.add(ds.lower())
            found_dirs.append(ds)
            if not _NVIDIA_DLL_REGISTERED:
                try:
                    if hasattr(os, "add_dll_directory"):
                        _DLL_DIR_HANDLES.append(os.add_dll_directory(ds))
                except OSError:
                    pass
                if ds.lower() not in cur_parts:
                    cur_path = ds + os.pathsep + cur_path
                    cur_parts.add(ds.lower())
    if not _NVIDIA_DLL_REGISTERED and found_dirs:
        os.environ["PATH"] = cur_path
    _NVIDIA_DLL_REGISTERED = True
    return found_dirs


def detect_gpu_info() -> dict:
    """探测本机可用于 ASR / OCR / 解码的 GPU 加速能力（零侵入、安全降级）。"""
    nv_dirs = _register_nvidia_dll_dirs()
    ct2_cuda = 0
    if importlib.util.find_spec("ctranslate2"):
        try:
            import ctranslate2  # type: ignore
            ct2_cuda = int(ctranslate2.get_cuda_device_count())
        except Exception:
            ct2_cuda = 0

    def _has_dll(dll_name: str) -> bool:
        if os.name != "nt":
            return True
        if shutil.which(dll_name):
            return True
        for d in nv_dirs:
            if (Path(d) / dll_name).exists():
                return True
        return False

    has_cublas12 = _has_dll("cublas64_12.dll")
    has_cudnn9 = _has_dll("cudnn_ops64_9.dll") or _has_dll("cudnn64_9.dll")
    ort_providers: List[str] = []
    if importlib.util.find_spec("onnxruntime"):
        try:
            import onnxruntime as ort  # type: ignore
            ort_providers = list(ort.get_available_providers())
        except Exception:
            ort_providers = []

    hwaccels: List[str] = []
    ffmpeg = find_cli_binary("ffmpeg")
    if ffmpeg:
        try:
            pr = subprocess.run([ffmpeg, "-hide_banner", "-hwaccels"], capture_output=True, text=True, timeout=6)
            for line in (pr.stdout or "").splitlines():
                ln = line.strip()
                if ln and not ln.lower().startswith("hardware acceleration"):
                    hwaccels.append(ln)
        except Exception:
            pass

    cuda_vram_mb = 0
    if ct2_cuda > 0:
        nvsmi = find_cli_binary("nvidia-smi")
        if nvsmi:
            try:
                pr_v = subprocess.run(
                    [nvsmi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3,
                )
                vals = [int(float(ln.strip())) for ln in (pr_v.stdout or "").splitlines() if ln.strip()]
                if vals:
                    cuda_vram_mb = max(vals)
            except Exception:
                cuda_vram_mb = 0

    return {
        "ctranslate2_cuda_devices": ct2_cuda,
        "cuda_vram_mb": cuda_vram_mb,
        "cublas_cu12_available": has_cublas12,
        "cudnn_cu12_available": has_cudnn9,
        "asr_cuda_ready": bool(ct2_cuda > 0 and has_cublas12),
        "onnxruntime_providers": ort_providers,
        "ocr_gpu_ready": any(p in ort_providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")),
        "ffmpeg_hwaccels": hwaccels,
    }


def find_cli_binary(name: str) -> Optional[str]:
    """查找外部命令行工具；Windows 下在当前进程 PATH 未命中时兜底读取用户/系统注册表 PATH。"""
    found = shutil.which(name)
    if found:
        _BINARY_CACHE[name] = found
        return found
    cached = _BINARY_CACHE.get(name)
    if cached and Path(cached).exists():
        return cached
    if os.name == "nt":
        extra_dirs: List[str] = []
        try:
            import winreg  # type: ignore
            for root, subkey in (
                (winreg.HKEY_CURRENT_USER, r"Environment"),
                (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
            ):
                try:
                    with winreg.OpenKey(root, subkey) as key:
                        raw_path, _ = winreg.QueryValueEx(key, "Path")
                    for entry in str(raw_path).split(";"):
                        entry = os.path.expandvars(entry.strip().strip('"'))
                        if entry and entry not in extra_dirs:
                            extra_dirs.append(entry)
                except OSError:
                    continue
        except Exception:
            pass
        try:
            import sysconfig
            user_scripts = sysconfig.get_path("scripts", "nt_user")
            if user_scripts and user_scripts not in extra_dirs:
                extra_dirs.append(user_scripts)
        except Exception:
            pass
        if extra_dirs:
            found = shutil.which(name, path=os.pathsep.join(extra_dirs))
            if found:
                _BINARY_CACHE[name] = found
                return found
    return None


def check_environment() -> dict:
    """检测内置与可选增强组件状态"""
    def has_mod(name: str) -> bool:
        return bool(importlib.util.find_spec(name))

    win_ocr = os.name == "nt"
    win_audio = os.name == "nt"
    ffmpeg_install = (
        "winget install Gyan.FFmpeg" if os.name == "nt"
        else ("brew install ffmpeg" if sys.platform == "darwin" else "sudo apt install ffmpeg")
    )
    ext_asr_url = (os.environ.get("VD_ASR_API_URL") or "").strip()
    status = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "core": {
            "opencv": has_mod("cv2"),
            "numpy": has_mod("numpy"),
            "pillow": has_mod("PIL"),
            "matplotlib": has_mod("matplotlib"),
            "onnxruntime": has_mod("onnxruntime"),
        },
        "native_windows_zero_dep": {
            "windows_ocr": win_ocr,
            "windows_media_transcoder_audio": win_audio,
        },
        "external_asr_api": {
            "configured": bool(ext_asr_url),
            "url": ext_asr_url,
            "model": (os.environ.get("VD_ASR_API_MODEL") or "FunAudioLLM/SenseVoiceSmall").strip(),
        },
        "gpu_acceleration": detect_gpu_info(),
        "optional_enhancers": {
            "rapidocr_onnxruntime": {
                "installed": has_mod("rapidocr_onnxruntime"),
                "benefit": "复杂花字/描边硬字幕 OCR 准确率大幅提升（跨平台）",
                "install": "pip install rapidocr_onnxruntime",
            },
            "faster_whisper": {
                "installed": has_mod("faster_whisper"),
                "benefit": "无字幕视频本地离线高精度语音转文字 (ASR)",
                "install": "pip install faster-whisper",
            },
            "funasr_onnx": {
                "installed": has_mod("funasr_onnx"),
                "benefit": "阿里 SenseVoice ONNX 本地高速语音转文字 + 情绪/笑声标签",
                "install": "pip install funasr-onnx",
            },
            "ffmpeg": {
                "installed": bool(find_cli_binary("ffmpeg")),
                "benefit": "无损抽取 MP4/MKV 内封软字幕流 + 跨平台音轨解码",
                "install": ffmpeg_install,
            },
            "yt-dlp": {
                "installed": bool(find_cli_binary("yt-dlp")),
                "benefit": "直接传入 B站/抖音/小红书/YouTube 链接或分享口令并拉取官方字幕",
                "install": "pip install yt-dlp",
            },
            "pyav": {
                "installed": has_mod("av"),
                "benefit": "音视频真实 PTS 高速解码后端",
                "install": "pip install av",
            },
            "mcp": {
                "installed": bool(has_mod("mcp") or has_mod("fastmcp")),
                "benefit": "启动标准 MCP Server 接入 Cherry Studio / OpenClaw / Claude / Cursor",
                "install": "pip install mcp",
            },
        },
    }
    return status


def sanitize_fps(fps: Optional[float], default: float = 25.0) -> float:
    """规范化异常 FPS 元数据（过滤 None / NaN / Inf / <=0.1 / >240）"""
    if fps is None:
        return default
    try:
        val = float(fps)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val) or val <= 0.1 or val > 240.0:
        return default
    return val


def parse_subtitle_band(spec: str) -> Tuple[float, float]:
    """解析并校验 --subtitle-band y1,y2 参数"""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--subtitle-band 格式无效: '{spec}'，应为 'y1,y2'（例如 0.58,0.82）。")
    try:
        y1, y2 = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise ValueError(f"--subtitle-band 数值无效: '{spec}'，请传入 0~1 之间的小数。") from exc
    if not (math.isfinite(y1) and math.isfinite(y2)) or not (0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"--subtitle-band 范围无效: ({y1}, {y2})，必须满足 0.0 <= y1 < y2 <= 1.0。")
    if y2 - y1 < 0.04:
        raise ValueError(f"--subtitle-band 高度过窄: {y2 - y1:.3f}，至少应 >= 0.04。")
    return (round(y1, 4), round(y2, 4))


def parse_timecode(spec: str | float | int) -> float:
    """解析秒数或 HH:MM:SS(.ms) / MM:SS(.ms) 时间字符串为非负浮点秒数。"""
    if isinstance(spec, (int, float)):
        val = float(spec)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"时间值无效: {spec}")
        return val
    s = str(spec).strip()
    if not s:
        raise ValueError("时间值不能为空。")
    if ":" not in s:
        try:
            val = float(s)
        except ValueError as exc:
            raise ValueError(f"无法解析时间 '{spec}'，支持秒数（如 95.5）或 MM:SS / HH:MM:SS。") from exc
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"时间值必须 >= 0，当前为: '{spec}'")
        return val
    parts = s.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"时间格式无效: '{spec}'，应为 MM:SS 或 HH:MM:SS。")
    try:
        nums = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"时间格式含非数字: '{spec}'") from exc
    if any((not math.isfinite(x)) or x < 0 for x in nums):
        raise ValueError(f"时间各分量必须 >= 0: '{spec}'")
    if len(nums) == 2:
        return nums[0] * 60.0 + nums[1]
    return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]


def compute_dynamic_sample_fps(
    span_duration: float,
    preset: PresetConfig,
    explicit_fps: Optional[float] = None,
) -> float:
    """
    按有效处理时长连续平滑计算扫描帧率（基于对数空间分段线性插值，避免硬阈值一刀切）：
    - 若用户显式传入 --sample-fps，直接尊重
    - <= 45s 短视频/局部 --range 保持预设高采样率
    - 中长视频平滑衰减至 0.35 FPS（2 小时仅约 ~2500 帧）
    """
    if explicit_fps is not None:
        return float(explicit_fps)
    dur = max(0.0, float(span_duration))
    if preset.name == "slides":
        if dur <= 60.0:
            return 1.2
        knots = [(60.0, 1.2), (300.0, 0.75), (1200.0, 0.45), (3600.0, 0.28), (10800.0, 0.20)]
    else:
        base = float(preset.sample_fps)
        if dur <= 45.0:
            return base
        knots = [
            (45.0, base),
            (180.0, min(base, 5.0)),
            (900.0, min(base, 1.8)),
            (3600.0, min(base, 0.65)),
            (10800.0, min(base, 0.35)),
        ]
    for (d0, f0), (d1, f1) in zip(knots[:-1], knots[1:]):
        if dur <= d1:
            t = (math.log1p(dur) - math.log1p(d0)) / max(1e-6, math.log1p(d1) - math.log1p(d0))
            return round(f0 + (f1 - f0) * t, 2)
    return round(knots[-1][1], 2)


def compute_dynamic_ocr_max_windows(content_duration: float) -> int:
    """按有效时长对数平滑缩放硬字幕 OCR 窗口预算（不再固定 65 窗一刀切）。"""
    dur = max(0.0, float(content_duration))
    val = 45.0 + 18.0 * math.log1p(dur / 30.0)
    return int(round(max(45.0, min(180.0, val))))


def compute_dynamic_chapter_count(content_duration: float) -> int:
    """按有效时长平方根平滑计算长视频章节数（4 ~ 24 章），提升 4×4 接触表格位利用率。"""
    dur = max(1.0, float(content_duration))
    return int(max(4, min(24, round(math.sqrt(dur / 14.0)))))


def resolve_effective_mode(
    requested_mode: str,
    content_duration: float,
    total_cuts: int,
    cues_count: int,
    preset_name: str,
    has_range: bool,
) -> str:
    """
    结合时长与信息密度（切镜数、字幕量）平滑决定输出模式（digest vs index），避免机械一刀切。
    - 局部 --range 下钻或 slides 翻页模式默认走 digest
    - 长且信息密集的视频自动先输出 index 章节总览，再按需 --range 下钻
    """
    if requested_mode in ("digest", "index"):
        return requested_mode
    if has_range or preset_name == "slides":
        return "digest"
    if content_duration >= 900.0:
        return "index"
    if content_duration >= 360.0:
        complexity = (content_duration / 600.0) + 0.35 * (total_cuts / 45.0) + 0.25 * (cues_count / 60.0)
        if complexity >= 1.15:
            return "index"
    return "digest"


def format_timestamp(seconds: float, include_ms: bool = True) -> str:
    val = float(seconds)
    if not math.isfinite(val):
        val = 0.0
    total_ms = int(round(max(0.0, val) * 1000.0))
    total_secs, ms = divmod(total_ms, 1000)
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    base = f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours > 0 else f"{minutes:02d}:{secs:02d}"
    return f"{base}.{ms:03d}" if include_ms else base


def format_srt_timestamp(seconds: float) -> str:
    val = float(seconds)
    if not math.isfinite(val):
        val = 0.0
    total_ms = int(round(max(0.0, val) * 1000.0))
    total_secs, ms = divmod(total_ms, 1000)
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def safe_ts_slug(seconds: float) -> str:
    s = format_timestamp(seconds, include_ms=True)
    parts = s.split(":")
    if len(parts) == 3:
        return f"{parts[0]}h{parts[1]}m{parts[2].replace('.', 's')}ms"
    return f"{parts[0]}m{parts[1].replace('.', 's')}ms"


def load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\Deng.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def imwrite_unicode(path: Path, img: np.ndarray, quality: int = 90) -> bool:
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def extract_query_terms(query: str) -> List[str]:
    """零依赖提取中英文查询关键词（优先保留各完整词段，再轮询补充 2-gram，避免长词挤占名额）"""
    if not query or not query.strip():
        return []
    primary: List[str] = []
    bigram_groups: List[List[str]] = []

    def add_unique(dst: List[str], tok: str) -> None:
        if tok and tok not in QUERY_STOPWORDS and tok not in dst:
            dst.append(tok)

    # 英文/数字词
    for tok in re.findall(r"[A-Za-z0-9_]{2,}", query.lower()):
        add_unique(primary, tok)

    # 中文片段（先按常见连接/语气虚词切分，再去双字停用词）
    cn_stopwords = sorted(
        [sw for sw in QUERY_STOPWORDS if re.fullmatch(r"[\u4e00-\u9fff]+", sw)],
        key=len,
        reverse=True,
    )
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", query):
        cleaned = seg
        for sw in cn_stopwords:
            cleaned = cleaned.replace(sw, " ")
        cleaned = re.sub(r"[和与及跟或的了吗呢吧啊呀嘛哦]", " ", cleaned)
        for piece in cleaned.split():
            piece = re.sub(r"^(?:是|有|在|为|把|被|给)+|(?:是|有|在|为)+$", "", piece)
            if len(piece) >= 2:
                add_unique(primary, piece)
            if len(piece) >= 4:
                bgs = [
                    piece[i:i + 2]
                    for i in range(len(piece) - 1)
                    if piece[i:i + 2] not in QUERY_STOPWORDS
                ]
                if bgs:
                    bigram_groups.append(bgs)

    terms = list(primary)
    max_len = max((len(g) for g in bigram_groups), default=0)
    for idx in range(max_len):
        for g in bigram_groups:
            if idx < len(g) and g[idx] not in terms:
                terms.append(g[idx])
                if len(terms) >= 16:
                    return terms
    return terms[:16]


def probe_video_meta(video_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")
    fps = sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
    raw_total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total = int(raw_total) if (raw_total is not None and math.isfinite(raw_total) and raw_total > 0) else 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if w <= 0 or h <= 0:
        ok, frm = cap.read()
        if ok and frm is not None and frm.size > 0:
            h, w = frm.shape[:2]
    cap.release()
    return {
        "native_fps": fps,
        "total_frames": total,
        "width": w,
        "height": h,
        "duration": total / fps if total > 0 else 0.0,
        "is_vertical": h > w * 1.05,
    }


def resolve_preset(preset_name: str, meta: dict, span_duration: Optional[float] = None) -> PresetConfig:
    if preset_name in PRESETS:
        return PRESETS[preset_name]
    eff_dur = float(span_duration) if (span_duration is not None and span_duration > 0) else float(meta.get("duration", 0.0))
    if meta["is_vertical"] and eff_dur <= 300.0:
        return PRESETS["short"]
    if eff_dur <= 180.0:
        return PRESETS["short"]
    if eff_dur > 600.0:
        return PRESETS["long"]
    return PRESETS["vlog"]


def choose_optimal_grid_layout(
    frame_w: int,
    frame_h: int,
    available_samples: int,
    grid_spec: str = "auto",
) -> Tuple[int, int]:
    if grid_spec != "auto":
        r_s, c_s = grid_spec.lower().split("x")
        r, c = max(1, int(r_s)), max(1, int(c_s))
        if available_samples < r * c and r * c > 4:
            return (2, 2) if frame_w >= frame_h else (1, 4)
        return r, c

    aspect = frame_w / max(1, frame_h)
    if aspect < 0.78:
        if available_samples >= 8:
            return (2, 4)
        if available_samples >= 6:
            return (2, 3)
        return (1, min(4, max(2, available_samples)))
    if aspect < 1.25:
        if available_samples >= 9:
            return (3, 3)
        if available_samples >= 6:
            return (2, 3)
        return (2, 2)
    if available_samples >= 9:
        return (3, 3)
    if available_samples >= 6:
        return (3, 2)
    return (2, 2)


def compute_block_hsv_hist(
    bgr_small: np.ndarray,
    grid: Tuple[int, int] = (3, 3),
    mask_bands: Sequence[Tuple[float, float]] = (),
) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    valid_mask = np.full((h, w), 255, dtype=np.uint8)
    for y1_r, y2_r in mask_bands:
        valid_mask[max(0, int(h * y1_r)):min(h, int(h * y2_r)), :] = 0

    gh, gw = grid
    feats = []
    for r in range(gh):
        for c in range(gw):
            ys, ye = r * h // gh, (r + 1) * h // gh
            xs, xe = c * w // gw, (c + 1) * w // gw
            patch = hsv[ys:ye, xs:xe]
            pmask = valid_mask[ys:ye, xs:xe]
            if cv2.countNonZero(pmask) < 16:
                pmask = None
            # 融合 H×S (75% 能量) 与亮度 V (25% 能量)，保持单块 L2 范数=1.0，修复黑白/灰底 UI 与明暗切换失明
            hist_hs = cv2.calcHist([patch], [0, 1], pmask, [12, 8], [0, 180, 0, 256]).flatten()
            cv2.normalize(hist_hs, hist_hs)
            hist_v = cv2.calcHist([patch], [2], pmask, [12], [0, 256]).flatten()
            cv2.normalize(hist_v, hist_v)
            blk_feat = np.concatenate([hist_hs * math.sqrt(0.75), hist_v * math.sqrt(0.25)]).astype(np.float32)
            cv2.normalize(blk_feat, blk_feat)
            feats.append(blk_feat)
    return np.concatenate(feats)


def hist_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(np.linalg.norm(h1 - h2)) / math.sqrt(9.0 * 2.0)


# ============================================================================
# 可选 URL 拉取（yt-dlp：优先复用平台官方字幕）
# ============================================================================

def extract_url_from_text(raw: str) -> Optional[str]:
    """从群聊分享口令（抖音/B站/小红书/快手等）或纯链接文本中清洗并提取第一个合法 http(s) URL。"""
    s = (raw or "").strip()
    if not s:
        return None
    m = re.search(r"https?://[^\s<>\"'\]）)】】]+", s, flags=re.IGNORECASE)
    if not m:
        return None
    url = m.group(0).rstrip(".,;:!?，。；：！？、\"'")
    return url if len(url) >= 10 else None


def download_video_url(
    url_or_text: str,
    target_dir: Path,
    cookies_from_browser: Optional[str] = None,
    max_filesize_mb: int = 350,
) -> Path:
    url = extract_url_from_text(url_or_text) or url_or_text.strip()
    ytdlp = find_cli_binary("yt-dlp")
    if not ytdlp:
        raise RuntimeError(
            "检测到网页链接/分享口令输入，但系统未安装 yt-dlp。请先运行 `pip install yt-dlp` 后重试。"
        )
    dl_dir = target_dir / "_downloaded"
    dl_dir.mkdir(parents=True, exist_ok=True)
    out_tpl = str(dl_dir / "%(id)s.%(ext)s")
    cmd = [
        ytdlp,
        "--no-playlist",
        "-f", "best[ext=mp4][height<=720]/best[ext=mp4][height<=1080]/best[ext=mp4]/best",
        "--write-subs", "--write-auto-subs",
        "--sub-langs", "zh.*,zh-Hans,zh-CN,en.*",
        "--convert-subs", "srt",
        "-o", out_tpl,
    ]
    if max_filesize_mb and max_filesize_mb > 0:
        cmd.extend(["--max-filesize", f"{int(max_filesize_mb)}M"])
    ck = (cookies_from_browser or os.environ.get("VD_COOKIES_FROM_BROWSER") or "").strip()
    if ck:
        cmd.extend(["--cookies-from-browser", ck])
    cmd.append(url)
    log_info(f"[下载] 正在通过 yt-dlp 拉取视频与官方字幕: {url} ...")
    try:
        subprocess.run(cmd, check=True, timeout=300, stdout=subprocess.DEVNULL if _LOG_TO_STDERR else None)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"yt-dlp 下载失败（退出码 {exc.returncode}）。"
            "若是抖音/小红书/B站防风控或需要登录态，可尝试传 `--cookies-from-browser edge`（或 chrome）后重试。"
        ) from exc
    vids = sorted(
        [p for p in dl_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not vids:
        raise RuntimeError("yt-dlp 执行完成，但未找到下载的视频文件（可能因超大小限制或平台需要 Cookie）。")
    return vids[0]


# ============================================================================
# 零依赖中文拼音与模糊声韵骨架工具（可选优先使用 pypinyin）+ 打分权重解析
# ============================================================================

# GB2312 一级常用汉字 (0xB0A1..0xD7F9, 3755 字) 397 音节精确首字对照表
_GB2312_PY_STARTS_RAW = (
    "a啊 ai埃 an鞍 ang肮 ao凹 "
    "ba芭 bai白 ban斑 bang邦 bao苞 bei杯 ben奔 beng崩 bi逼 bian鞭 biao标 bie鳖 bin彬 bing兵 bo玻 bu捕 "
    "ca擦 cai猜 can餐 cang苍 cao操 ce厕 ceng层 cha插 chai拆 chan搀 chang昌 chao超 che车 chen郴 cheng撑 chi吃 chong充 chou抽 chu初 chuai揣 chuan川 chuang疮 chui吹 chun春 chuo戳 ci疵 cong聪 cou凑 cu粗 cuan蹿 cui摧 cun村 cuo磋 "
    "da搭 dai呆 dan耽 dang当 dao刀 de德 deng蹬 di堤 dian颠 diao碉 die跌 ding丁 diu丢 dong东 dou兜 du都 duan端 dui堆 dun吨 duo掇 "
    "e蛾 en恩 er而 "
    "fa发 fan藩 fang芳 fei菲 fen芬 feng丰 fo佛 fou否 fu夫 "
    "ga噶 gai该 gan干 gang冈 gao篙 ge歌 gei给 gen根 geng耕 gong工 gou钩 gu咕 gua刮 guai乖 guan棺 guang光 gui圭 gun辊 guo锅 "
    "ha哈 hai骸 han酣 hang夯 hao壕 he呵 hei嘿 hen痕 heng哼 hong轰 hou喉 hu呼 hua花 huai徊 huan欢 huang荒 hui灰 hun昏 huo豁 "
    "ji击 jia佳 jian歼 jiang僵 jiao焦 jie秸 jin巾 jing荆 jiong炯 jiu揪 ju鞠 juan捐 jue撅 jun军 "
    "ka喀 kai开 kan刊 kang康 kao考 ke坷 ken肯 keng坑 kong空 kou抠 ku枯 kua夸 kuai块 kuan宽 kuang筐 kui亏 kun坤 kuo扩 "
    "la垃 lai莱 lan篮 lang狼 lao捞 le勒 lei雷 leng棱 li厘 lia俩 lian联 liang梁 liao撩 lie列 lin拎 ling玲 liu溜 long龙 lou楼 lu芦 lv驴 luan峦 lue掠 lun抡 luo萝 "
    "ma妈 mai埋 man瞒 mang盲 mao猫 me么 mei玫 men门 meng萌 mi眯 mian棉 miao苗 mie灭 min民 ming鸣 miu谬 mo摸 mou谋 mu母 "
    "na拿 nai乃 nan南 nang囊 nao挠 ne呢 nei馁 nen嫩 neng能 ni妮 nian蔫 niang娘 niao鸟 nie捏 nin您 ning凝 niu牛 nong脓 nu奴 nv女 nuan暖 nue虐 nuo挪 "
    "o哦 ou欧 "
    "pa啪 pai琶 pan攀 pang乓 pao抛 pei呸 pen喷 peng抨 pi砒 pian篇 piao飘 pie撇 pin拼 ping乒 po坡 pou剖 pu扑 "
    "qi期 qia掐 qian扦 qiang枪 qiao橇 qie切 qin钦 qing青 qiong琼 qiu秋 qu趋 quan圈 que缺 qun裙 "
    "ran然 rang瓤 rao饶 re惹 ren壬 reng扔 ri日 rong戎 rou揉 ru儒 ruan软 rui蕊 run闰 ruo若 "
    "sa撒 sai腮 san三 sang丧 sao搔 se瑟 sen森 seng僧 sha莎 shai筛 shan珊 shang伤 shao梢 she奢 shen砷 sheng声 shi湿 shou收 shu蔬 shua刷 shuai摔 shuan栓 shuang霜 shui谁 shun吮 shuo说 si斯 song松 sou搜 su苏 suan酸 sui虽 sun孙 suo蓑 "
    "ta塌 tai胎 tan坍 tang汤 tao掏 te特 teng藤 ti梯 tian天 tiao挑 tie贴 ting厅 tong通 tou偷 tu凸 tuan湍 tui推 tun吞 tuo拖 "
    "wa挖 wai歪 wan豌 wang汪 wei威 wen瘟 weng翁 wo挝 wu呜 "
    "xi悉 xia瞎 xian锨 xiang相 xiao肖 xie楔 xin新 xing星 xiong兄 xiu休 xu墟 xuan轩 xue靴 xun勋 "
    "ya压 yan焉 yang殃 yao邀 ye椰 yi一 yin殷 ying婴 yo哟 yong拥 you幽 yu迂 yuan鸳 yue曰 yun晕 "
    "za匝 zai栽 zan咱 zang脏 zao遭 ze责 zei贼 zen怎 zeng增 zha扎 zhai摘 zhan瞻 zhang彰 zhao招 zhe遮 zhen珍 zheng蒸 zhi脂 zhong中 zhou舟 zhu珠 zhua抓 zhuai拽 zhuan专 zhuang装 zhui椎 zhun谆 zhuo捉 zi兹 zong棕 zou邹 zu租 zuan钻 zui嘴 zun尊 zuo昨"
)

# 常见 GB2312 二级字 / 扩展常用字（餐饮、海鲜、数码、口语）补充表
_EXTRA_HANZI_PY: Dict[str, str] = {
    "飓": "ju", "鱿": "you", "蛎": "li", "蚝": "hao", "螃": "pang", "鲅": "ba",
    "蛏": "cheng", "蚬": "xian", "蛤": "ga", "鳗": "man", "鳝": "shan", "鳕": "xue",
    "鲷": "diao", "鲈": "lu", "鲑": "gui", "鲟": "xun", "鲳": "chang", "鲫": "ji",
    "鲭": "qing", "鲱": "fei", "鳙": "yong", "鲶": "nian", "鳅": "qiu", "鲲": "kun",
    "焖": "men", "焗": "ju", "蘸": "zhan", "涮": "shuan", "焯": "chao", "煸": "bian",
    "熘": "liu", "煨": "wei", "烩": "hui", "炝": "qiang", "卤": "lu", "腌": "yan",
    "酥": "su", "糯": "nuo", "嗦": "suo", "嗑": "ke", "撸": "lu", "炫": "xuan",
    "嗯": "en", "咋": "za", "呗": "bei", "啰": "luo", "哒": "da", "喵": "miao",
    "啵": "bo", "嗨": "hai", "哇": "wa", "嘎": "ga", "钛": "tai", "锂": "li",
    "肽": "tai", "苷": "gan", "孢": "bao", "柚": "you", "柠": "ning", "檬": "meng",
    "榴": "liu", "莓": "mei", "枇": "pi", "杷": "pa", "榛": "zhen", "荞": "qiao",
    "莜": "you", "豉": "chi", "酪": "lao", "馕": "nang", "馍": "mo", "馄": "hun",
    "饨": "tun", "粽": "zong", "粿": "guo", "糍": "ci", "粑": "ba", "饴": "yi",
    "饯": "jian", "脯": "fu", "芙": "fu", "蓉": "rong", "茗": "ming", "茶": "cha",
    "咖": "ka", "啡": "fei", "煲": "bao", "丼": "jing", "鮨": "yi", "豚": "tun",
    "腓": "fei", "腩": "nan", "腱": "jian", "胗": "zhen", "炙": "zhi", "椒": "jiao",
    "茴": "hui", "孜": "zi", "茉": "mo", "莉": "li", "栀": "zhi", "橄": "gan",
    "榄": "lan", "裱": "biao", "飒": "sa", "靓": "liang", "怼": "dui", "囧": "jiong",
    "阈": "yu", "帧": "zhen", "噪": "zao", "畸": "ji", "睿": "rui", "骁": "xiao",
    "麒": "qi", "麟": "lin", "魅": "mei", "曜": "yao", "皓": "hao", "璟": "jing",
    "鑫": "xin", "淼": "miao", "焱": "yan", "垚": "yao", "喆": "zhe", "曦": "xi",
    "岚": "lan", "昕": "xin",
}

_GB2312_CODES_CACHE: Optional[Tuple[List[int], List[str]]] = None
_HAS_PYPINYIN: Optional[bool] = None


def _get_gb2312_py_table() -> Tuple[List[int], List[str]]:
    global _GB2312_CODES_CACHE
    if _GB2312_CODES_CACHE is None:
        pairs: List[Tuple[int, str]] = []
        for tok in _GB2312_PY_STARTS_RAW.split():
            py, ch = tok[:-1], tok[-1]
            try:
                b = ch.encode("gb2312")
                pairs.append(((b[0] << 8) | b[1], py))
            except Exception:
                continue
        pairs.sort(key=lambda x: x[0])
        _GB2312_CODES_CACHE = ([c for c, _ in pairs], [p for _, p in pairs])
    return _GB2312_CODES_CACHE


@functools.lru_cache(maxsize=4096)
def char_to_pinyin(ch: str) -> str:
    """将单个汉字转为无声调拼音（优先可选 pypinyin，零依赖回退 GB2312 397 音节表 + 常用扩展表）。"""
    global _HAS_PYPINYIN
    if not ch:
        return ""
    if "a" <= ch.lower() <= "z" or "0" <= ch <= "9":
        return ch.lower()
    if not ("\u4e00" <= ch <= "\u9fff"):
        return ""
    if _HAS_PYPINYIN is None:
        _HAS_PYPINYIN = bool(importlib.util.find_spec("pypinyin"))
    if _HAS_PYPINYIN:
        try:
            from pypinyin import Style, lazy_pinyin  # type: ignore
            res = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
            if res and res[0]:
                return res[0].lower().replace("ü", "v")
        except Exception:
            pass
    if ch in _EXTRA_HANZI_PY and len(ch) == 1:
        return _EXTRA_HANZI_PY[ch]
    try:
        b = ch.encode("gb2312")
        code = (b[0] << 8) | b[1]
        if 0xB0A1 <= code <= 0xD7F9:
            codes, pys = _get_gb2312_py_table()
            idx = bisect.bisect_right(codes, code) - 1
            if 0 <= idx < len(pys):
                return pys[idx]
    except Exception:
        pass
    return ch


def pinyin_to_skeleton(py: str) -> str:
    """将无声调拼音归一化为中文模糊声韵骨架（合并平翘舌、前后鼻音、n/l、f/h、r/l 等常见 ASR 混淆）。"""
    s = (py or "").strip().lower().replace("ü", "v")
    if not s:
        return ""
    if not s.isascii():
        return s
    # 声母归并
    for src, dst in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if s.startswith(src):
            s = dst + s[len(src):]
            break
    if s.startswith("n") and len(s) > 1:
        s = "l" + s[1:]
    elif s.startswith("r") and len(s) > 1 and s != "ri":
        s = "l" + s[1:]
    elif s.startswith("f") and len(s) > 1:
        s = "h" + s[1:]
    # 韵母归并（前后鼻音 & 常见方言近韵）
    for src, dst in (("iang", "ian"), ("uang", "uan"), ("iong", "ion"), ("ang", "an"), ("eng", "en"), ("ing", "in")):
        if s.endswith(src) and len(s) > len(src) - 1:
            s = s[:-len(src)] + dst
            break
    return s


def text_to_phonetic_skeletons(text: str) -> List[str]:
    """将中英文文本转为声韵骨架 token 序列（每个汉字 1 个音节骨架，连续英数字保留小写词）。"""
    out: List[str] = []
    buf: List[str] = []
    for ch in (text or ""):
        if ch.isascii() and ch.isalnum():
            buf.append(ch.lower())
        else:
            if buf:
                out.append("".join(buf))
                buf.clear()
            if "\u4e00" <= ch <= "\u9fff":
                sk = pinyin_to_skeleton(char_to_pinyin(ch))
                if sk:
                    out.append(sk)
    if buf:
        out.append("".join(buf))
    return out


def phonetic_similarity(text_a: str, text_b: str) -> float:
    """
    计算两段短词的综合声韵相似度 [0, 1]：
    - 精确同骨架音节序列返回 >= 0.96（如 `赤身` vs `刺身`、`大连` vs `大脸`、`真鲍` vs `蒸饱`）；
    - 不同长度或音节差异按音节级 + 字符级模糊骨架编辑相似度平滑衰减。
    """
    sa = text_to_phonetic_skeletons(text_a)
    sb = text_to_phonetic_skeletons(text_b)
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    # 若音节数相同，逐音节比对模糊骨架编辑比
    if len(sa) == len(sb):
        per_syl = [
            1.0 if x == y else (0.0 if (not x.isascii() or not y.isascii()) else difflib.SequenceMatcher(None, x, y).ratio())
            for x, y in zip(sa, sb)
        ]
        # 严格惩罚完全不相关的单音节
        avg_s = sum(per_syl) / len(per_syl)
        min_s = min(per_syl)
        return round(0.72 * avg_s + 0.28 * min_s, 4)
    # 音节数差 1 时允许局部编辑距离比较（差 >=2 直接大幅衰减）
    if abs(len(sa) - len(sb)) > 1:
        return round(difflib.SequenceMatcher(None, sa, sb).ratio() * 0.65, 4)
    seq_r = difflib.SequenceMatcher(None, " ".join(sa), " ".join(sb)).ratio()
    tok_r = difflib.SequenceMatcher(None, sa, sb).ratio()
    return round(0.55 * tok_r + 0.45 * seq_r, 4)


def parse_score_weights(
    spec: Optional[str] = None,
    preset_name: str = "balanced",
    has_query: bool = False,
) -> Tuple[Dict[str, float], str]:
    """
    解析重点打分器权重配置（支持预设名如 `food`/`action`/`talk`/`slides`，
    或逗号分隔覆盖如 `motion=0.4,tags=0.3`，自动归一化至总和 1.0）。
    无 `--query` 时将 `query` 权重按比例重分配到其余 5 维，保持 0~100 满刻度。
    返回: (normalized_weights_dict, profile_label)
    """
    base_key = preset_name if preset_name in SCORE_WEIGHT_PRESETS else "balanced"
    weights = dict(SCORE_WEIGHT_PRESETS[base_key])
    label = base_key

    raw = (spec or "").strip().lower()
    if raw and raw != "auto":
        if raw in SCORE_WEIGHT_PRESETS:
            weights = dict(SCORE_WEIGHT_PRESETS[raw])
            label = raw
        else:
            custom_parts: List[str] = []
            for seg in raw.split(","):
                item = seg.strip()
                if not item:
                    continue
                if "=" not in item:
                    if item in SCORE_WEIGHT_PRESETS:
                        weights = dict(SCORE_WEIGHT_PRESETS[item])
                        label = item
                        continue
                    valid_presets = "/".join(SCORE_WEIGHT_PRESETS.keys())
                    valid_keys = ",".join(SCORE_WEIGHT_KEYS)
                    raise ValueError(
                        f"无效的 --weights 配置: {spec!r}。请使用预设名 ({valid_presets}) 或 key=val ({valid_keys})。"
                    )
                k, v_str = item.split("=", 1)
                k = k.strip()
                if k not in SCORE_WEIGHT_KEYS:
                    raise ValueError(f"未知权重维度 {k!r}，可选维度: {', '.join(SCORE_WEIGHT_KEYS)}")
                try:
                    v = float(v_str.strip())
                except ValueError as exc:
                    raise ValueError(f"权重值必须为数字: {item!r}") from exc
                if not math.isfinite(v) or v < 0.0:
                    raise ValueError(f"权重值必须 >= 0: {item!r}")
                weights[k] = v
                custom_parts.append(f"{k}={v:g}")
            if custom_parts:
                label = f"{label}+custom({','.join(custom_parts)})"

    if not has_query:
        weights["query"] = 0.0
    total = sum(max(0.0, float(weights.get(k, 0.0))) for k in SCORE_WEIGHT_KEYS)
    if total <= 1e-9:
        weights = dict(SCORE_WEIGHT_PRESETS["balanced"])
        if not has_query:
            weights["query"] = 0.0
        total = sum(weights.values())
    norm = {k: round(max(0.0, float(weights.get(k, 0.0))) / total, 4) for k in SCORE_WEIGHT_KEYS}
    return norm, label


# ----------------------------------------------------------------------------
# [vd_core.audio_asr]  (source: src/vd_core/audio_asr.py)
# ----------------------------------------------------------------------------
# ============================================================================
# 音频通道：零依赖音轨提取 + RMS/Onset 高能波峰检测 + 可选本地 ASR
# ============================================================================

def _trim_wav_inplace(wav_path: Path, start_sec: float, end_sec: Optional[float]) -> bool:
    """按 [start_sec, end_sec] 裁剪 16-bit PCM WAV（就地替换，低内存分块复制）。"""
    try:
        tmp_out = wav_path.with_suffix(".trim.wav")
        with wave.open(str(wav_path), "rb") as src:
            sr = src.getframerate() or 16000
            ch = src.getnchannels() or 1
            sw = src.getsampwidth()
            total = src.getnframes()
            s_frm = max(0, min(total, int(round(max(0.0, start_sec) * sr))))
            e_frm = total if end_sec is None else max(s_frm, min(total, int(round(max(0.0, end_sec) * sr))))
            if e_frm <= s_frm:
                return False
            src.setpos(s_frm)
            rem = e_frm - s_frm
            with wave.open(str(tmp_out), "wb") as dst:
                dst.setnchannels(ch)
                dst.setsampwidth(sw)
                dst.setframerate(sr)
                chunk_frames = sr * 30
                while rem > 0:
                    data = src.readframes(min(chunk_frames, rem))
                    if not data:
                        break
                    dst.writeframes(data)
                    rem -= len(data) // max(1, ch * sw)
        if tmp_out.exists() and tmp_out.stat().st_size > 1024:
            tmp_out.replace(wav_path)
            return True
        tmp_out.unlink(missing_ok=True)
    except Exception:
        pass
    return False


def extract_audio_wav(
    video_path: Path,
    out_wav: Path,
    scratch_dir: Path,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    duration_hint: float = 0.0,
) -> Tuple[bool, str]:
    """
    从视频提取 16kHz 单声道 16-bit PCM WAV（支持 --range 区间裁剪与随视频时长动态放大的超时）：
    1. ffmpeg（如已安装）
    2. PyAV（如已安装，流式写入 WAV 不占全片内存）
    3. Windows 原生 WinRT MediaTranscoder（零第三方依赖！）
    """
    has_start = start_sec is not None and start_sec > 0.01
    has_end = end_sec is not None and end_sec > 0.0
    span_hint = max(0.0, (end_sec - (start_sec or 0.0)) if (has_end and end_sec is not None) else duration_hint)
    dyn_timeout = max(90, min(1800, int(round(span_hint * 0.45 + 90.0))))

    ffmpeg = find_cli_binary("ffmpeg")
    if ffmpeg:
        try:
            cmd = [ffmpeg, "-y", "-v", "error"]
            if has_start:
                cmd.extend(["-ss", f"{float(start_sec):.3f}"])
            cmd.extend(["-i", str(video_path)])
            if has_end:
                dur_arg = max(0.1, float(end_sec) - (float(start_sec) if has_start else 0.0))
                cmd.extend(["-t", f"{dur_arg:.3f}"])
            cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(out_wav)])
            subprocess.run(cmd, capture_output=True, timeout=dyn_timeout, check=True)
            if out_wav.exists() and out_wav.stat().st_size > 1024:
                return True, "ffmpeg"
        except Exception:
            pass

    if importlib.util.find_spec("av"):
        try:
            import av  # type: ignore
            with av.open(str(video_path)) as container:
                if container.streams.audio:
                    astream = container.streams.audio[0]
                    if has_start and astream.time_base is not None:
                        try:
                            seek_ts = int(max(0.0, float(start_sec) - 0.5) / float(astream.time_base))
                            container.seek(seek_ts, stream=astream, backward=True)
                        except Exception:
                            pass
                    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
                    wrote_samples = 0
                    s_bound = float(start_sec) if has_start else 0.0
                    e_bound = float(end_sec) if has_end else float("inf")
                    with wave.open(str(out_wav), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(16000)
                        for frame in container.decode(audio=0):
                            ft = float(frame.pts * frame.time_base) if (frame.pts is not None and frame.time_base is not None) else None
                            if ft is not None:
                                fdur = (frame.samples / float(frame.sample_rate)) if (frame.sample_rate and frame.samples) else 0.0
                                if has_start and ft + fdur < s_bound:
                                    continue
                                if has_end and ft > e_bound:
                                    break
                            for rf in resampler.resample(frame):
                                # 使用 to_ndarray() 避免 planes[0] 行对齐 padding 字节拉长音频时长
                                arr = rf.to_ndarray().reshape(-1).astype("<i2", copy=False)
                                if arr.size > 0:
                                    wf.writeframes(arr.tobytes())
                                    wrote_samples += int(arr.size)
                        for rf in resampler.resample(None):
                            arr = rf.to_ndarray().reshape(-1).astype("<i2", copy=False)
                            if arr.size > 0:
                                wf.writeframes(arr.tobytes())
                                wrote_samples += int(arr.size)
                    if wrote_samples > 512 and out_wav.exists() and out_wav.stat().st_size > 1024:
                        return True, "PyAV"
                    out_wav.unlink(missing_ok=True)
        except Exception:
            out_wav.unlink(missing_ok=True)

    if os.name == "nt":
        ps_file = scratch_dir / "_extract_audio_winrt.ps1"
        in_esc = str(video_path).replace("'", "''")
        out_esc = str(out_wav).replace("'", "''")
        winrt_timeout = max(120, min(1800, int(round(max(duration_hint, span_hint) * 0.6 + 120.0))))
        ps_code = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Transcoding.MediaTranscoder,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.Transcoding.PrepareTranscodeResult,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.MediaProperties.MediaEncodingProfile,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.MediaProperties.AudioEncodingQuality,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.MediaProperties.AudioEncodingProperties,Windows.Foundation,ContentType=WindowsRuntime]

$asTaskOp = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}})[0]
$asTaskProg = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncActionWithProgress`1'
}})[0]

function AwaitOp($t, $rt) {{
    $nt = $asTaskOp.MakeGenericMethod($rt).Invoke($null, @($t))
    $nt.Wait(-1) | Out-Null
    return $nt.Result
}}
function AwaitActProg($t) {{
    $nt = $asTaskProg.MakeGenericMethod([double]).Invoke($null, @($t))
    $nt.Wait(-1) | Out-Null
}}

$inFs = [System.IO.File]::OpenRead('{in_esc}')
$outFs = [System.IO.File]::Create('{out_esc}')
try {{
    $inStream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($inFs)
    $outStream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($outFs)
    $profile = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateWav([Windows.Media.MediaProperties.AudioEncodingQuality]::Low)
    $profile.Audio = [Windows.Media.MediaProperties.AudioEncodingProperties]::CreatePcm(16000, 1, 16)
    $tc = New-Object Windows.Media.Transcoding.MediaTranscoder
    $prep = AwaitOp ($tc.PrepareStreamTranscodeAsync($inStream, $outStream, $profile)) ([Windows.Media.Transcoding.PrepareTranscodeResult])
    if ($prep.CanTranscode) {{
        AwaitActProg ($prep.TranscodeAsync())
    }}
}} finally {{
    $inFs.Dispose()
    $outFs.Dispose()
}}
"""
        try:
            ps_file.write_text(ps_code, encoding="utf-8-sig")
            subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file)],
                capture_output=True, timeout=winrt_timeout, check=False,
            )
            if out_wav.exists() and out_wav.stat().st_size > 1024:
                if has_start or has_end:
                    _trim_wav_inplace(out_wav, float(start_sec or 0.0), end_sec)
                if out_wav.exists() and out_wav.stat().st_size > 1024:
                    return True, "Windows MediaTranscoder"
        except Exception:
            pass
        finally:
            if ps_file.exists():
                ps_file.unlink(missing_ok=True)

    return False, ""


def analyze_audio_wav(
    wav_path: Path,
    backend: str,
    max_time: float,
    time_offset: float = 0.0,
) -> AudioAnalysis:
    """
    流式分块计算 0.1s 粒度 RMS 音量包络、短时突增波峰 (Onset) 与 VAD 静音停顿区间。
    每次仅读取 60 秒 PCM（< 4MB 内存），轻松支持数小时长视频。
    """
    rms_chunks: List[np.ndarray] = []
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate() or 16000
            ch = wf.getnchannels() or 1
            sw = wf.getsampwidth()
            total_frames = wf.getnframes()
            if sw != 2 or total_frames < int(sr * 0.3):
                return AudioAnalysis()
            dur = total_frames / float(sr)
            rel_max = max(0.0, max_time - time_offset) if max_time > time_offset else (max_time if time_offset <= 0 else dur)
            usable_frames = min(total_frames, int(round(rel_max * sr))) if (max_time > 0 and rel_max > 0) else total_frames
            hop = max(1, int(round(sr * 0.10)))  # 0.1s 步长
            bins_per_chunk = 600  # 60 秒/块
            frames_per_chunk = hop * bins_per_chunk
            rem = usable_frames
            carry = np.empty(0, dtype=np.float32)
            while rem > 0:
                to_read = min(frames_per_chunk, rem)
                raw = wf.readframes(to_read)
                if not raw:
                    break
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if ch > 1:
                    valid = (arr.size // ch) * ch
                    arr = arr[:valid].reshape(-1, ch).mean(axis=1)
                rem -= arr.size
                if carry.size > 0:
                    arr = np.concatenate([carry, arr])
                n_b = arr.size // hop
                if n_b > 0:
                    blk = arr[:n_b * hop].reshape(n_b, hop)
                    rms_chunks.append(np.sqrt(np.mean(blk * blk, axis=1) + 1e-12).astype(np.float32))
                carry = arr[n_b * hop:]
    except Exception:
        return AudioAnalysis()

    if not rms_chunks:
        return AudioAnalysis()
    rms = np.concatenate(rms_chunks)
    n_bins = int(rms.size)
    if n_bins < 4:
        return AudioAnalysis()

    mean_rms = float(np.mean(rms))
    p95 = float(np.percentile(rms, 95))
    if p95 < 0.008:
        # 几乎纯静音音轨
        return AudioAnalysis(has_audio=False, backend=backend, duration=round(dur, 2))

    rms_norm = np.clip(rms / max(1e-6, p95), 0.0, 1.4)
    active_thresh = max(0.012, mean_rms * 0.45)
    active_ratio = float(np.mean(rms > active_thresh))

    # 向量化计算短时突增 Onset：当前 0.2s 均值 - 前 0.6s 局部基线
    csum = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(rms_norm, dtype=np.float64)])
    idx_arr = np.arange(n_bins)
    cur_end = np.minimum(n_bins, idx_arr + 2)
    prev_start = np.maximum(0, idx_arr - 6)
    cur_mean = (csum[cur_end] - csum[idx_arr]) / np.maximum(1, cur_end - idx_arr)
    prev_mean = (csum[idx_arr] - csum[prev_start]) / np.maximum(1, idx_arr - prev_start)
    onset = np.maximum(0.0, cur_mean - prev_mean).astype(np.float32)
    onset[:2] = 0.0

    # 非极大值抑制提取独立音频高能波峰（上限随有效时长平滑缩放：短视频 <=8，长视频 <=24）
    max_peaks = max(8, min(24, int(round(6.0 + 2.5 * math.log1p(max(0.0, dur) / 60.0)))))
    min_gap_bins = max(16, int(round(min(8.0, max(1.6, dur / (max_peaks * 3.5))) * 10)))
    onset_thresh = max(0.28, float(np.median(onset) + 1.8 * np.std(onset)))
    raw_peaks: List[Tuple[float, int]] = []
    for i in range(2, n_bins - 1):
        if onset[i] >= onset_thresh and rms_norm[i] >= 0.45:
            if onset[i] >= onset[i - 1] and onset[i] >= onset[i + 1]:
                raw_peaks.append((float(onset[i]), i))
    raw_peaks.sort(reverse=True)

    peaks: List[AudioPeak] = []
    chosen_bins: List[int] = []
    for val, bi in raw_peaks:
        if any(abs(bi - cb) < min_gap_bins for cb in chosen_bins):
            continue
        chosen_bins.append(bi)
        lbl = "强音量爆发" if val >= 0.55 else "音量突增"
        peaks.append(AudioPeak(
            timestamp=round(time_offset + bi * 0.10, 2),
            rms=round(float(rms_norm[bi]), 3),
            onset=round(val, 3),
            label=lbl,
        ))
        if len(peaks) >= max_peaks:
            break
    peaks.sort(key=lambda p: p.timestamp)

    # 轻量 VAD 静音停顿检测（连续 >= 0.7s 低能量谷值，供章节边界对齐）
    silence_thresh = max(0.008, min(active_thresh * 0.85, float(np.percentile(rms, 22)) * 1.15))
    is_silent = rms <= silence_thresh
    silence_gaps: List[Tuple[float, float]] = []
    si = 0
    while si < n_bins:
        if is_silent[si]:
            sj = si
            while sj + 1 < n_bins and is_silent[sj + 1]:
                sj += 1
            if (sj - si + 1) >= 7:  # >= 0.7s
                silence_gaps.append((round(time_offset + si * 0.10, 2), round(time_offset + (sj + 1) * 0.10, 2)))
            si = sj + 1
        else:
            si += 1

    # 超长视频对用于绘图的曲线序列温和降采样（<= 2400 点），降低内存与绘图耗时
    if n_bins > 2400:
        plot_idxs = np.linspace(0, n_bins - 1, 2400, dtype=int)
        times_out = [round(time_offset + int(pi) * 0.10, 2) for pi in plot_idxs]
        rms_out = [round(float(rms_norm[int(pi)]), 4) for pi in plot_idxs]
    else:
        times_out = [round(time_offset + i * 0.10, 2) for i in range(n_bins)]
        rms_out = [round(float(v), 4) for v in rms_norm]

    return AudioAnalysis(
        has_audio=True,
        backend=backend,
        duration=round(dur, 2),
        mean_rms=round(mean_rms, 4),
        active_ratio=round(active_ratio, 3),
        times=times_out,
        rms_norm=rms_out,
        peaks=peaks,
        silence_gaps=silence_gaps,
    )


def _load_wav_mono_float32_16k(wav_path: Path) -> Optional[np.ndarray]:
    """用标准库读取 16-bit PCM WAV 并转为 16kHz 单声道 float32 数组（绕开 faster-whisper 与 PyAV 19+ 的 decode_audio 兼容问题）。"""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if sw != 2 or nch <= 0 or sr <= 0 or nframes <= 0:
                return None
            raw = wf.readframes(nframes)
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if nch > 1:
            valid = (len(samples) // nch) * nch
            if valid <= 0:
                return None
            samples = samples[:valid].reshape(-1, nch).mean(axis=1)
        if sr != 16000 and len(samples) > 1:
            target_len = max(1, int(round(len(samples) * (16000.0 / float(sr)))))
            src_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
            dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            samples = np.interp(dst_x, src_x, samples).astype(np.float32)
        return np.ascontiguousarray(samples, dtype=np.float32)
    except Exception:
        return None


_FASTER_WHISPER_BATCHED_CACHE: Dict[Tuple[str, str], object] = {}


def _is_faster_whisper_cached(model_name: str) -> bool:
    """纯本地检查 faster-whisper 模型是否已存在 HF 缓存（绝不触发联网请求）。"""
    if Path(model_name).exists():
        return True
    try:
        from faster_whisper.utils import _MODELS  # type: ignore
        repo_id = _MODELS.get(model_name, model_name)
    except Exception:
        repo_id = f"Systran/faster-whisper-{model_name}" if "/" not in model_name else model_name
    hf_root = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
    repo_dir = hf_root / ("models--" + repo_id.replace("/", "--"))
    snap_dir = repo_dir / "snapshots"
    if not snap_dir.is_dir():
        return False
    for sub in snap_dir.iterdir():
        if sub.is_dir() and (sub / "model.bin").is_file():
            return True
    return False


def resolve_effective_asr_model(asr_model: str, device: str = "auto") -> Tuple[str, str]:
    """
    解析实际使用的 faster-whisper 模型名，返回 (model_name, note)：
    - 用户显式指定具体模型名（如 small / medium / turbo / large-v3-turbo）时原样保留；
    - `auto` 模式下：GPU 显存 >= 6GB 时优先选用已缓存的 `large-v3-turbo`；若尚未缓存但已有 `small`/`medium`，
      则优先复用本地缓存避免离线/无代理阻塞，并给出可一键升级 `large-v3-turbo` 的提示。
    """
    req = (asr_model or "auto").strip()
    if req.lower() == "turbo":
        return "large-v3-turbo", "用户指定 turbo"
    if req.lower() != "auto":
        return req, ""

    use_gpu = False
    vram_mb = 0
    if device in ("auto", "cuda"):
        try:
            gi = detect_gpu_info()
            use_gpu = bool(gi.get("asr_cuda_ready"))
            vram_mb = int(gi.get("cuda_vram_mb") or 0)
        except Exception:
            use_gpu = False

    if use_gpu and vram_mb >= 5800:
        if _is_faster_whisper_cached("large-v3-turbo"):
            return "large-v3-turbo", f"GPU {vram_mb}MB 自动启用已缓存 large-v3-turbo"
        for fb in ("medium", "small"):
            if _is_faster_whisper_cached(fb):
                return fb, f"GPU {vram_mb}MB 复用已缓存 {fb}（可传 --asr-model large-v3-turbo 首次下载启用 Turbo）"
        return "large-v3-turbo", f"GPU {vram_mb}MB 首选 large-v3-turbo（失败自动回退 small）"

    for fb in ("small", "base", "tiny"):
        if _is_faster_whisper_cached(fb):
            return fb, ""
    return "small", ""


def _load_faster_whisper_model(model_name: str, dev: str, compute_type: str) -> object:
    """优先从本地 HF 缓存加载 WhisperModel（免联网校验），未命中再联网下载并自动支持国内镜像回退。"""
    from faster_whisper import WhisperModel  # type: ignore
    cache_key = (model_name, f"{dev}:{compute_type}")
    cached = _FASTER_WHISPER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        model = WhisperModel(model_name, device=dev, compute_type=compute_type, local_files_only=True)
    except Exception:
        log_info(f"      [ASR] 本地未缓存 faster-whisper ({model_name})，正在首次下载模型 ...")
        try:
            model = WhisperModel(model_name, device=dev, compute_type=compute_type)
        except Exception as dl_exc:
            if not (os.environ.get("HF_ENDPOINT") or "").strip():
                log_info(f"      [ASR] 直连 HuggingFace 失败 ({dl_exc})，自动切换国内镜像 https://hf-mirror.com 重试 ...")
                os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
                model = WhisperModel(model_name, device=dev, compute_type=compute_type)
            else:
                raise
    _FASTER_WHISPER_CACHE[cache_key] = model
    return model


def _normalize_sensevoice_tags(text: str) -> str:
    """将 SenseVoice 等模型输出的情绪/音频事件标记转为易读中文提示，帮助 AI 群聊助手看懂笑点与氛围。"""
    if not text:
        return ""
    tag_map = {
        "LAUGHTER": "[笑声]",
        "APPLAUSE": "[掌声]",
        "BGM": "[BGM]",
        "CRY": "[哭声]",
        "SNEEZE": "[打喷嚏]",
        "COUGH": "[咳嗽]",
        "HAPPY": "[开心]",
        "SAD": "[难过]",
        "ANGRY": "[生气]",
        "SURPRISED": "[惊讶]",
    }

    def _repl(m: re.Match) -> str:
        key = m.group(1).strip().upper()
        return tag_map.get(key, "")

    cleaned = re.sub(r"<\|([^|]+)\|>", _repl, text)
    cleaned = re.sub(r"(\[(?:BGM|开心|难过|生气|惊讶|笑声|掌声|哭声)\])\1+", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def try_external_asr_api(
    wav_path: Path,
    max_time: float,
    api_url: str = "",
    api_key: str = "",
    api_model: str = "",
    lang: str = "zh",
    time_offset: float = 0.0,
    timeout_sec: float = 45.0,
) -> Tuple[List[SubtitleCue], str]:
    """
    可选外部极速 ASR API（纯标准库 urllib multipart 上传，零第三方依赖）：
    兼容 OpenAI `/v1/audio/transcriptions` 协议（如硅基流动免费 SenseVoiceSmall、Groq Whisper Turbo、OpenAI Whisper）。
    让无显卡的 2 核小水管 Bot 服务器也能 1~2 秒拿精准中文台词（SenseVoice 还自带 [笑声]/[掌声]/[惊讶] 氛围标签）。
    """
    url = (api_url or os.environ.get("VD_ASR_API_URL") or "").strip()
    key = (api_key or os.environ.get("VD_ASR_API_KEY") or "").strip()
    model = (api_model or os.environ.get("VD_ASR_API_MODEL") or "FunAudioLLM/SenseVoiceSmall").strip()
    if not url:
        return [], ""
    if not wav_path.exists() or wav_path.stat().st_size < 128:
        return [], ""

    # 若只传了 base_url（如 https://api.siliconflow.cn/v1），自动补全端点
    if not re.search(r"/audio/transcriptions/?$", url, flags=re.I):
        url = url.rstrip("/") + "/audio/transcriptions"

    wav_bytes = wav_path.read_bytes()
    boundary = f"----VideoAIDigest{uuid.uuid4().hex}"
    fields: List[Tuple[str, str]] = [("model", model)]
    if lang and lang != "auto":
        fields.append(("language", lang))
    # SenseVoice 部分平台不认 verbose_json，Whisper 类端点优先请求 verbose_json 拿精确分段
    if "sensevoice" not in model.lower():
        fields.append(("response_format", "verbose_json"))

    body_parts: List[bytes] = []
    for k, v in fields:
        body_parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    body_parts.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"file\"; filename=\"{wav_path.name}\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
    )
    body_parts.append(wav_bytes)
    body_parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(body_parts)

    headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "User-Agent": "Video-AI-Digest/5.1",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    log_info(f"      [ASR-API] 调用外部极速语音接口 ({model}) 转写音轨 ...")
    try:
        with urllib.request.urlopen(req, timeout=max(10.0, float(timeout_sec))) as resp:
            raw_resp = resp.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        log_info(f"      [ASR-API] 外部接口调用失败，将自动回退本地路径: {exc}")
        return [], ""

    try:
        data = json.loads(raw_resp)
    except Exception:
        txt = _normalize_sensevoice_tags(raw_resp)
        if not txt:
            return [], ""
        return [SubtitleCue(start=time_offset, end=max(time_offset + 0.5, max_time), text=txt)], f"外部极速ASR ({model})"

    cues: List[SubtitleCue] = []
    segs = data.get("segments") if isinstance(data, dict) else None
    if isinstance(segs, list) and segs:
        for s in segs:
            txt = _normalize_sensevoice_tags(str(s.get("text") or ""))
            if not txt:
                continue
            st = time_offset + float(s.get("start", 0.0) or 0.0)
            et = time_offset + float(s.get("end", st - time_offset + 0.5) or (st - time_offset + 0.5))
            if max_time > time_offset:
                if st >= max_time:
                    continue
                et = min(et, max_time)
            cues.append(SubtitleCue(start=st, end=max(st + 0.05, et), text=txt))
    else:
        full_txt = _normalize_sensevoice_tags(str(data.get("text") or "")) if isinstance(data, dict) else ""
        if full_txt:
            parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;])", full_txt) if p.strip()]
            if not parts:
                parts = [full_txt]
            tot_len = max(1, sum(len(p) for p in parts))
            span = max(0.5, (max_time - time_offset) if max_time > time_offset else 10.0)
            cur_t = time_offset
            for p in parts:
                nxt_t = min(time_offset + span, cur_t + span * (len(p) / tot_len))
                cues.append(SubtitleCue(start=cur_t, end=max(cur_t + 0.1, nxt_t), text=p))
                cur_t = nxt_t

    if cues:
        return merge_duplicate_cues(cues), f"外部极速ASR ({model})"
    return [], ""


def _check_speech_presence_wav(
    wav_path: Path,
    audio_arr: Optional[np.ndarray] = None,
    min_speech_sec: Optional[float] = None,
) -> Tuple[bool, float, str]:
    """
    前置轻量人声 VAD 门控：在冷启动 Whisper 模型前快速筛除纯 BGM / 纯环境音。
    返回 (has_speech, speech_sec, method)。
    优先使用 faster-whisper 内置 Silero VAD ONNX（CPU 毫秒级）；不可用时回退频带能量调制启发式。
    """
    samples = audio_arr if audio_arr is not None else _load_wav_mono_float32_16k(wav_path)
    if samples is None or samples.size < 1600:
        return False, 0.0, "empty"
    dur = float(samples.size) / 16000.0
    need_sec = float(min_speech_sec) if min_speech_sec is not None else (0.45 if dur <= 30.0 else 0.60)

    # 1) 优先：Silero VAD ONNX（随 faster-whisper 自带，免加载 Whisper 大模型）
    if importlib.util.find_spec("faster_whisper"):
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps  # type: ignore
            probe = samples
            if dur > 180.0:
                seg_n = 30 * 16000
                mid_s = max(0, (samples.size - seg_n) // 2)
                tail_s = max(0, samples.size - seg_n)
                probe = np.ascontiguousarray(
                    np.concatenate([samples[:seg_n], samples[mid_s:mid_s + seg_n], samples[tail_s:tail_s + seg_n]]),
                    dtype=np.float32,
                )
            vad_opts = VadOptions(threshold=0.52, min_speech_duration_ms=260, min_silence_duration_ms=600)
            ts_list = get_speech_timestamps(probe, vad_options=vad_opts, sampling_rate=16000)
            speech_sec = sum(max(0, int(seg["end"]) - int(seg["start"])) for seg in ts_list) / 16000.0
            return (speech_sec >= need_sec), round(speech_sec, 2), "silero-vad"
        except Exception:
            pass

    # 2) 回退：轻量人声频带 (300~3400Hz) 能量占比 + 短时帧能量调制波动
    try:
        win = 1600  # 0.1s
        n_win = min(600, samples.size // win)
        if n_win < 4:
            return True, dur, "fallback-short"
        step_w = max(1, (samples.size // win) // n_win)
        idxs = np.arange(0, samples.size - win + 1, win * step_w)[:n_win]
        frames = np.stack([samples[i:i + win] for i in idxs], axis=0)
        spec = np.abs(np.fft.rfft(frames * np.hanning(win)[None, :], axis=1)) ** 2
        freqs = np.fft.rfftfreq(win, d=1.0 / 16000.0)
        tot_e = np.sum(spec, axis=1) + 1e-12
        band_e = np.sum(spec[:, (freqs >= 300.0) & (freqs <= 3400.0)], axis=1)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        p90 = float(np.percentile(rms, 90))
        if p90 < 0.01:
            return False, 0.0, "band-vad"
        voice_like = (rms >= max(0.012, p90 * 0.22)) & ((band_e / tot_e) >= 0.35)
        est_sec = float(np.mean(voice_like)) * dur
        return (est_sec >= need_sec), round(est_sec, 2), "band-vad"
    except Exception:
        return True, dur, "fallback-err"


def _split_long_asr_segment(
    seg: object,
    time_offset: float,
    max_time: float,
    low_conf_thresh: float = 0.62,
    max_seg_dur: float = 8.0,
    max_seg_chars: int = 30,
) -> List[SubtitleCue]:
    """
    将 BatchedInferencePipeline 吐出的 20~30s 长 Segment 利用 word_timestamps 细分为 2~6s 自然短句，
    同时保留每句的低置信度词表 `low_conf_words` 并过滤明显复读机幻觉尾巴。
    """
    raw_txt = str(getattr(seg, "text", "") or "").strip()
    if not raw_txt:
        return []
    seg_st = time_offset + float(getattr(seg, "start", 0.0))
    seg_et_raw = time_offset + float(getattr(seg, "end", seg_st - time_offset))
    seg_et = min(seg_et_raw, max_time) if max_time > time_offset else seg_et_raw
    if max_time > time_offset and seg_st >= max_time:
        return []

    def _dedup_repeat_tail(s: str) -> str:
        # 压缩 Whisper 偶发单字/双字 >=5 连复读（如 "肥肥肥肥肥肥肥" -> "肥"），并过滤静音段回声 initial_prompt
        s = re.sub(r"([\u4e00-\u9fff])\1{4,}", r"\1", s)
        s = re.sub(r"([\u4e00-\u9fff]{2})\1{3,}", r"\1", s)
        s = s.strip()
        if not s:
            return ""
        sn = re.sub(r"[\s，。！？、,.!?:：;；]+", "", s)
        if sn in (
            "以下是普通话简体中文口播内容", "以下是普通话简体中文", "普通话简体中文口播内容",
            "请使用简体中文并加标点", "请使用简体中文", "请使用简", "简体中文", "并加标点",
            "以下是普通话简体中文并加标点", "字幕由amaraorg社区提供",
        ):
            return ""
        return s

    raw_words = list(getattr(seg, "words", None) or ())
    if (seg_et - seg_st) <= max_seg_dur and len(raw_txt) <= max_seg_chars:
        low_ws: List[Tuple[str, float, float, float]] = []
        for wobj in raw_words:
            wt = str(getattr(wobj, "word", "") or "").strip()
            wp = float(getattr(wobj, "probability", 1.0) or 0.0)
            if wt and wp < low_conf_thresh and len(normalize_sub_text(wt)) >= 1:
                ws = time_offset + float(getattr(wobj, "start", seg_st - time_offset))
                we = time_offset + float(getattr(wobj, "end", seg_et - time_offset))
                low_ws.append((wt, round(ws, 3), round(we, 3), round(wp, 3)))
        low_ws.sort(key=lambda x: x[3])
        cleaned = _dedup_repeat_tail(raw_txt)
        return [SubtitleCue(start=seg_st, end=max(seg_st + 0.05, seg_et), text=cleaned, low_conf_words=low_ws[:6])] if cleaned else []

    if not raw_words:
        # 无词级时间戳时按标点线性插值拆句
        parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;，,])", raw_txt) if p.strip()]
        if len(parts) <= 1:
            cleaned = _dedup_repeat_tail(raw_txt)
            return [SubtitleCue(start=seg_st, end=max(seg_st + 0.05, seg_et), text=cleaned)] if cleaned else []
        tot_len = max(1, sum(len(p) for p in parts))
        cur_t = seg_st
        span = max(0.2, seg_et - seg_st)
        out_p: List[SubtitleCue] = []
        for p in parts:
            nxt_t = min(seg_et, cur_t + span * (len(p) / tot_len))
            cp = _dedup_repeat_tail(p)
            if cp:
                out_p.append(SubtitleCue(start=cur_t, end=max(cur_t + 0.05, nxt_t), text=cp))
            cur_t = nxt_t
        return out_p

    out: List[SubtitleCue] = []
    buf_txt: List[str] = []
    buf_low: List[Tuple[str, float, float, float]] = []
    buf_st: Optional[float] = None
    prev_we: Optional[float] = None

    def _flush(end_t: float) -> None:
        nonlocal buf_st
        if not buf_txt or buf_st is None:
            buf_txt.clear()
            buf_low.clear()
            buf_st = None
            return
        st_f = buf_st
        et_f = min(end_t, max_time) if max_time > time_offset else end_t
        joined = _dedup_repeat_tail("".join(buf_txt))
        if joined and (max_time <= time_offset or st_f < max_time):
            buf_low.sort(key=lambda x: x[3])
            out.append(SubtitleCue(start=st_f, end=max(st_f + 0.05, et_f), text=joined, low_conf_words=buf_low[:6]))
        buf_txt.clear()
        buf_low.clear()
        buf_st = None

    for wobj in raw_words:
        wt_raw = str(getattr(wobj, "word", "") or "")
        wt = wt_raw.strip()
        if not wt:
            continue
        ws = time_offset + float(getattr(wobj, "start", seg_st - time_offset))
        we = time_offset + float(getattr(wobj, "end", ws - time_offset + 0.05))
        wp = float(getattr(wobj, "probability", 1.0) or 0.0)
        # 词间明显静音停顿 >= 0.50s 先断句
        if prev_we is not None and buf_txt and (ws - prev_we) >= 0.50 and sum(len(x) for x in buf_txt) >= 4:
            _flush(prev_we)
        if buf_st is None:
            buf_st = ws
        buf_txt.append(wt_raw if (wt_raw[:1].isascii() and wt_raw[:1].isspace() and buf_txt and buf_txt[-1][-1:].isascii()) else wt)
        if wp < low_conf_thresh and len(normalize_sub_text(wt)) >= 1:
            buf_low.append((wt, round(ws, 3), round(we, 3), round(wp, 3)))
        prev_we = we

        cur_chars = sum(len(x) for x in buf_txt)
        cur_dur = we - buf_st
        ends_strong = wt.endswith(("。", "！", "？", "!", "?", "；", ";"))
        ends_comma = wt.endswith(("，", ","))
        if (ends_strong and cur_chars >= 4) or (ends_comma and (cur_chars >= 12 or cur_dur >= 3.2)) or cur_chars >= max_seg_chars or cur_dur >= max_seg_dur:
            _flush(we)

    if buf_txt and prev_we is not None:
        _flush(prev_we)
    return out


def try_local_asr(
    wav_path: Path,
    max_time: float,
    lang: str = "zh",
    device: str = "auto",
    asr_model: str = "auto",
    time_offset: float = 0.0,
    enable_vad_gate: bool = True,
    hotwords: Sequence[str] = (),
    use_batched: bool = True,
    batch_size: int = 12,
    collect_low_conf: bool = True,
    low_conf_thresh: float = 0.62,
) -> Tuple[List[SubtitleCue], str]:
    """
    本地离线 ASR（v5.0：前置 Silero VAD 门控 + GPU 显存自适应模型 + BatchedInferencePipeline 批处理
    + 视觉花字热词/initial_prompt 注入 + 词级低置信度采集 + 关闭 condition_on_previous_text 防滚雪球）：
    1. faster_whisper (CUDA float16 优先，自动回退 CPU int8)
    2. openai whisper
    3. funasr_onnx (SenseVoiceSmall)
    """
    audio_input = _load_wav_mono_float32_16k(wav_path)
    audio_dur = (float(audio_input.size) / 16000.0) if (audio_input is not None and audio_input.size > 0) else 0.0
    if enable_vad_gate and audio_input is not None:
        has_sp, sp_sec, vad_method = _check_speech_presence_wav(wav_path, audio_arr=audio_input)
        if not has_sp:
            log_info(f"      [ASR] 前置人声门控 ({vad_method}) 仅检出 {sp_sec:.2f}s 疑似语音，跳过模型冷启动。")
            return [], ""

    if importlib.util.find_spec("faster_whisper"):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        _register_nvidia_dll_dirs()
        eff_model, model_note = resolve_effective_asr_model(asr_model, device=device)
        if model_note:
            log_info(f"      [ASR] {model_note}")

        # 仅保留克制的高质量短专词 (2~6 字) 注入 hotwords，绝不把长句/片尾歌单词塞进 initial_prompt 诱发幻觉
        clean_hw = [
            w.strip() for w in hotwords
            if w and 2 <= len(w.strip()) <= 6 and not re.search(r"bgm|歌单|感谢|鸣谢|音乐|片尾|订阅|关注|点赞", w, flags=re.I)
        ][:12]
        transcribe_kwargs: Dict[str, object] = {
            "language": lang if lang != "auto" else None,
            "vad_filter": True,
            "condition_on_previous_text": False,
            "word_timestamps": bool(collect_low_conf),
            "hallucination_silence_threshold": 1.5,
        }
        if clean_hw:
            transcribe_kwargs["hotwords"] = " ".join(clean_hw)[:120]
        if lang == "zh":
            transcribe_kwargs["initial_prompt"] = "以下是普通话简体中文口播内容。"

        model_try_list = [eff_model]
        if (asr_model or "").strip().lower() == "auto" and eff_model == "large-v3-turbo":
            model_try_list.append("small")

        candidates: List[Tuple[str, str]] = []
        if device in ("auto", "cuda"):
            gpu_ok = False
            try:
                import ctranslate2  # type: ignore
                gpu_ok = int(ctranslate2.get_cuda_device_count()) > 0
            except Exception:
                gpu_ok = False
            if gpu_ok:
                candidates.append(("cuda", "float16"))
        candidates.append(("cpu", "int8"))

        src_audio = audio_input if audio_input is not None else str(wav_path)
        for cur_model in model_try_list:
            for dev, ctype in candidates:
                try:
                    use_batch_now = bool(use_batched and dev == "cuda" and audio_dur >= 20.0)
                    tag = f"{dev.upper()} {ctype}" + (f" batched×{batch_size}" if use_batch_now else "")
                    cached_hit = (cur_model, f"{dev}:{ctype}") in _FASTER_WHISPER_CACHE
                    verb = "复用" if cached_hit else "调用"
                    hw_tip = f", 热词 {len(clean_hw)} 个" if clean_hw else ""
                    log_info(f"      [ASR] {verb} faster-whisper ({cur_model}, {tag}{hw_tip}) 转写音轨 ...")
                    model = _load_faster_whisper_model(cur_model, dev, ctype)

                    segments = None
                    if use_batch_now:
                        try:
                            from faster_whisper import BatchedInferencePipeline  # type: ignore
                            bkey = (cur_model, f"{dev}:{ctype}")
                            pipe = _FASTER_WHISPER_BATCHED_CACHE.get(bkey)
                            if pipe is None:
                                pipe = BatchedInferencePipeline(model=model)
                                _FASTER_WHISPER_BATCHED_CACHE[bkey] = pipe
                            segments, _ = pipe.transcribe(  # type: ignore[attr-defined]
                                src_audio, batch_size=max(2, int(batch_size)), **transcribe_kwargs
                            )
                        except Exception as b_exc:
                            log_info(f"      [ASR] BatchedInferencePipeline 回退单流转写: {b_exc}")
                            tag = f"{dev.upper()} {ctype}"
                            segments = None

                    if segments is None:
                        segments, _ = model.transcribe(src_audio, **transcribe_kwargs)  # type: ignore[attr-defined]

                    cues: List[SubtitleCue] = []
                    next_prog_pct = 20
                    for s in segments:
                        cues.extend(
                            _split_long_asr_segment(
                                s,
                                time_offset=time_offset,
                                max_time=max_time,
                                low_conf_thresh=low_conf_thresh,
                            )
                        )
                        if dev == "cpu" and audio_dur >= 20.0:
                            cur_pos = float(getattr(s, "end", 0.0) or 0.0)
                            pct = int(min(100.0, (cur_pos / max(1.0, audio_dur)) * 100.0))
                            if pct >= next_prog_pct:
                                log_info(
                                    f"      [ASR] CPU 转写进度 {pct}% "
                                    f"({format_timestamp(cur_pos, False)}/{format_timestamp(audio_dur, False)}) ..."
                                )
                                next_prog_pct = ((pct // 20) + 1) * 20
                    if cues:
                        return merge_duplicate_cues(cues), f"本地语音转写 (faster-whisper/{cur_model}, {tag})"
                    return [], ""
                except Exception as exc:
                    _FASTER_WHISPER_CACHE.pop((cur_model, f"{dev}:{ctype}"), None)
                    _FASTER_WHISPER_BATCHED_CACHE.pop((cur_model, f"{dev}:{ctype}"), None)
                    if dev == "cuda":
                        log_info(f"      [ASR] CUDA 执行失败，自动回退 CPU int8: {exc}")
                        continue
                    log_info(f"      [ASR] faster-whisper ({cur_model}) 执行跳过: {exc}")

    if importlib.util.find_spec("whisper"):
        try:
            import whisper  # type: ignore
            w_dev = "cuda" if device == "cuda" else None
            log_info("      [ASR] 调用 openai-whisper (base) 转写音轨 ...")
            model = whisper.load_model("base", device=w_dev) if w_dev else whisper.load_model("base")
            res = model.transcribe(str(wav_path), language=lang if lang != "auto" else None)
            cues = [
                SubtitleCue(
                    start=time_offset + float(s["start"]),
                    end=min(time_offset + float(s["end"]), max_time),
                    text=str(s["text"]).strip(),
                )
                for s in (res.get("segments") or [])
                if str(s.get("text", "")).strip() and (time_offset + float(s["start"])) < max_time
            ]
            if cues:
                return merge_duplicate_cues(cues), "本地语音转写 (openai-whisper)"
        except Exception as exc:
            log_info(f"      [ASR] whisper 执行跳过: {exc}")

    if importlib.util.find_spec("funasr_onnx"):
        try:
            from funasr_onnx import SenseVoiceSmall  # type: ignore
            log_info("      [ASR] 调用 SenseVoiceSmall (funasr-onnx) 转写音轨 ...")
            model = SenseVoiceSmall("iic/SenseVoiceSmall", quantize=True)
            res = model(str(wav_path), language="auto")
            text = re.sub(r"<\|[^|]+\|>", "", " ".join(map(str, res))).strip()
            if text:
                return [SubtitleCue(start=time_offset, end=max_time, text=text)], "本地语音转写 (SenseVoice ONNX)"
        except Exception as exc:
            log_info(f"      [ASR] funasr-onnx 执行跳过: {exc}")

    return [], ""


# ----------------------------------------------------------------------------
# [vd_core.video_scan]  (source: src/vd_core/video_scan.py)
# ----------------------------------------------------------------------------
# ============================================================================
# 第一阶段：低分辨率快速扫描 + 去片尾 + 自动字幕带 + 亚像素三帧差分
# ============================================================================

N_ROW_STRIPS = 40
_KERNEL_OPEN_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_KERNEL_CLOSE_5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
_KERNEL_DILATE_11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
_KERNEL_DILATE_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@functools.lru_cache(maxsize=16)
def _get_hann_window(w: int, h: int) -> np.ndarray:
    return cv2.createHanningWindow((w, h), cv2.CV_32F)


def _align_gray_with_mask(
    src_gray: np.ndarray,
    ref_gray: np.ndarray,
    allow_affine: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    混合防抖对齐：
    1. 优先极速亚像素 phaseCorrelate（纯平移，缓存 Hanning 窗）
    2. 仅当平移后中心残差仍偏高时，自动触发稀疏光流 + RANSAC 4-DOF 相似变换（抗旋转/推拉缩放）
       仅当内点占优、运镜幅度合理且残差显著下降时采纳，并返回有效像素掩码消除边缘条纹。
    """
    h, w = ref_gray.shape
    hann = _get_hann_window(w, h)
    (dx, dy), response = cv2.phaseCorrelate(src_gray.astype(np.float32), ref_gray.astype(np.float32), hann)
    if response >= 0.12 and abs(dx) <= w * 0.22 and abs(dy) <= h * 0.22:
        mat_t = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        trans_aligned = cv2.warpAffine(
            src_gray, mat_t, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    else:
        trans_aligned = src_gray

    if not allow_affine or h < 48 or w < 48:
        return trans_aligned, None

    py, px = max(4, int(h * 0.08)), max(4, int(w * 0.08))
    trans_err = float(np.mean(cv2.absdiff(trans_aligned[py:h - py, px:w - px], ref_gray[py:h - py, px:w - px])))
    if trans_err < 5.5:
        return trans_aligned, None

    pts_src = cv2.goodFeaturesToTrack(src_gray, maxCorners=80, qualityLevel=0.025, minDistance=10, blockSize=5)
    if pts_src is None or len(pts_src) < 12:
        return trans_aligned, None

    pts_dst, status, _ = cv2.calcOpticalFlowPyrLK(
        src_gray, ref_gray, pts_src, None,
        winSize=(15, 15), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if pts_dst is None or status is None:
        return trans_aligned, None

    ok_mask = status.ravel() == 1
    good_src = pts_src[ok_mask].reshape(-1, 2)
    good_dst = pts_dst[ok_mask].reshape(-1, 2)
    if len(good_src) < 12:
        return trans_aligned, None

    mat_a, inliers = cv2.estimateAffinePartial2D(
        good_src, good_dst, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=500, confidence=0.98
    )
    if mat_a is None or inliers is None:
        return trans_aligned, None

    inlier_cnt = int(np.sum(inliers))
    if inlier_cnt < 10 or (inlier_cnt / len(good_src)) < 0.50:
        return trans_aligned, None

    a00, a01, tx = float(mat_a[0, 0]), float(mat_a[0, 1]), float(mat_a[0, 2])
    a10, a11, ty = float(mat_a[1, 0]), float(mat_a[1, 1]), float(mat_a[1, 2])
    scale = math.hypot(a00, a10)
    angle_deg = abs(math.degrees(math.atan2(a10, a00)))
    shift = math.hypot(tx, ty)
    if not (0.86 <= scale <= 1.16) or angle_deg > 14.0 or shift > max(w, h) * 0.28:
        return trans_aligned, None

    aff_aligned = cv2.warpAffine(
        src_gray, mat_a, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    valid_mask = cv2.warpAffine(
        np.full((h, w), 255, dtype=np.uint8), mat_a, (w, h),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    valid_mask = cv2.erode(valid_mask, _KERNEL_OPEN_3)
    inner_mask = valid_mask[py:h - py, px:w - px] > 0
    if int(np.sum(inner_mask)) < int(0.55 * inner_mask.size):
        return trans_aligned, None

    aff_diff_inner = cv2.absdiff(aff_aligned[py:h - py, px:w - px], ref_gray[py:h - py, px:w - px])
    aff_err = float(np.mean(aff_diff_inner[inner_mask]))
    if aff_err < trans_err * 0.78 and (trans_err - aff_err) >= 1.5:
        return aff_aligned, valid_mask
    return trans_aligned, None


def align_gray_subpixel(src_gray: np.ndarray, ref_gray: np.ndarray, allow_affine: bool = True) -> np.ndarray:
    aligned, _ = _align_gray_with_mask(src_gray, ref_gray, allow_affine=allow_affine)
    return aligned


def compute_masked_absdiff(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    ignore_bands: Sequence[Tuple[float, float]] = (),
    allow_affine: bool = True,
    skip_align: bool = False,
) -> np.ndarray:
    if skip_align:
        aligned_a, valid_mask = gray_a, None
    else:
        aligned_a, valid_mask = _align_gray_with_mask(gray_a, gray_b, allow_affine=allow_affine)
    diff = cv2.absdiff(cv2.GaussianBlur(aligned_a, (3, 3), 0), cv2.GaussianBlur(gray_b, (3, 3), 0))
    if valid_mask is not None:
        diff = cv2.bitwise_and(diff, valid_mask)
    h, w = diff.shape
    pad_x, pad_y = max(3, int(w * 0.05)), max(3, int(h * 0.05))
    diff[:pad_y, :] = 0
    diff[h - pad_y:, :] = 0
    diff[:, :pad_x] = 0
    diff[:, w - pad_x:] = 0
    for y1_r, y2_r in ignore_bands:
        diff[max(0, int(h * y1_r)):min(h, int(h * y2_r)), :] = 0
    return cv2.morphologyEx(diff, cv2.MORPH_OPEN, _KERNEL_OPEN_3)


def compute_frame_quality_metrics(
    small_bgr: np.ndarray,
    gray: np.ndarray,
    dark_ratio: Optional[float] = None,
    white_ratio: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """
    计算单帧静态视觉质量（零新依赖，毫秒级），返回:
      (exposure_score, color_score, composition_score, static_quality_score) 均在 [0, 1]。
    - exposure_score: 曝光居中度 + 动态对比度 + 惩罚大面积死黑/过曝裁切
    - color_score:    适度饱和度与 RG/YB 色彩丰富度（对黑白 PPT/文字卡温和保底）
    - composition_score: Sobel 梯度在中心与三分法黄金区域的聚焦占比
    """
    if small_bgr.size == 0 or gray.size == 0:
        return 0.5, 0.5, 0.5, 0.5

    mean_g = float(np.mean(gray))
    std_g = float(np.std(gray))
    if dark_ratio is None:
        dark_ratio = float(np.mean(gray < 42))
    if white_ratio is None:
        white_ratio = float(np.mean(gray > 234))

    # 1) 曝光均衡分：理想均值 65~192，极端过暗/过曝平滑衰减
    if 65.0 <= mean_g <= 192.0:
        bright_term = 1.0
    elif mean_g < 65.0:
        bright_term = max(0.08, mean_g / 65.0)
    else:
        bright_term = max(0.08, (255.0 - mean_g) / 63.0)
    contrast_term = min(1.0, std_g / 46.0)
    clip_pen = min(0.65, max(0.0, dark_ratio - 0.55) * 1.15 + max(0.0, white_ratio - 0.55) * 1.15)
    exposure = max(0.05, min(1.0, (0.58 * bright_term + 0.42 * contrast_term) * (1.0 - clip_pen)))

    # 2) 色彩丰富度：适度饱和度 + 简化 Hasler-Süsstrunk 对手色
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    sat_p70 = float(np.percentile(hsv[:, :, 1], 70)) / 255.0
    # 过饱和荧光噪点(>0.88)略微回落，黑白高对比文档保底 0.42
    if sat_p70 <= 0.62:
        sat_term = 0.35 + (sat_p70 / 0.62) * 0.65
    else:
        sat_term = max(0.62, 1.0 - (sat_p70 - 0.62) * 0.85)
    b_ch = small_bgr[:, :, 0].astype(np.float32)
    g_ch = small_bgr[:, :, 1].astype(np.float32)
    r_ch = small_bgr[:, :, 2].astype(np.float32)
    rg = r_ch - g_ch
    yb = 0.5 * (r_ch + g_ch) - b_ch
    colorfulness = math.sqrt(float(np.var(rg) + np.var(yb))) / 65.0
    color_sc = max(0.20, min(1.0, 0.55 * sat_term + 0.45 * min(1.0, colorfulness)))
    if std_g >= 42.0 and sat_p70 < 0.08:
        color_sc = max(color_sc, 0.45)

    # 3) 构图聚焦分：三分法黄金框 [0.16..0.84, 0.14..0.86] 与四个三分交点周围梯度占比
    gh, gw = gray.shape
    if gh >= 16 and gw >= 16:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        total_e = float(np.sum(mag)) + 1e-6
        y1, y2 = int(gh * 0.14), max(int(gh * 0.14) + 1, int(gh * 0.86))
        x1, x2 = int(gw * 0.16), max(int(gw * 0.16) + 1, int(gw * 0.84))
        inner_ratio = float(np.sum(mag[y1:y2, x1:x2])) / total_e
        # 四个三分交点带 (1/3, 2/3) 邻域能量
        rx, ry = max(2, gw // 8), max(2, gh // 8)
        thirds_e = 0.0
        for ty_r in (0.33, 0.67):
            cy = int(gh * ty_r)
            for tx_r in (0.33, 0.67):
                cx = int(gw * tx_r)
                thirds_e += float(np.sum(mag[max(0, cy - ry):min(gh, cy + ry), max(0, cx - rx):min(gw, cx + rx)]))
        thirds_ratio = min(1.0, (thirds_e / total_e) * 1.45)
        # 均匀图像 inner_ratio 约 0.49；主体在中心/三分线通常 >= 0.62
        comp_sc = max(0.15, min(1.0, 0.62 * min(1.0, inner_ratio / 0.72) + 0.38 * thirds_ratio))
    else:
        comp_sc = 0.5

    static_q = round(max(0.0, min(1.0, 0.46 * exposure + 0.28 * comp_sc + 0.26 * color_sc)), 4)
    return round(exposure, 4), round(color_sc, 4), round(comp_sc, 4), static_q


def _compute_motion_and_dwell(
    d_prev: Optional[np.ndarray],
    d_next: Optional[np.ndarray],
    small_w: int,
    small_h: int,
    min_contour_px: float,
    is_slides: bool = False,
) -> Tuple[float, float, Optional[Tuple[float, float, float, float]], float]:
    """
    统一三帧差分与帧间阶跃驻留差分计算（消除流式/非流式重复，并修复 UI 弹窗/新道具驻留失明）。
    返回: (motion_score, dwell_change, best_box, area_ratio)
    """
    dwell_change = 0.0
    if d_prev is not None and d_next is not None:
        score_map = np.minimum(d_prev, d_next)
        # 阶跃驻留：前帧到当前帧显著变化 (>=28)，且当前帧到后帧保持稳定 (<=14)
        dwell_map = np.where((d_prev >= 28) & (d_next <= 14), d_prev, 0).astype(np.uint8)
        d_flat = dwell_map.ravel()
        d_topk = max(1, int(d_flat.size * 0.02))
        dwell_change = float(np.mean(np.partition(d_flat, -d_topk)[-d_topk:])) / 255.0
        # 仅在驻留变化显著且不是全画面统一闪屏（变化面积 < 68%）时计入
        dwell_area = float(np.count_nonzero(dwell_map)) / max(1, dwell_map.size)
        if dwell_area > 0.68:
            dwell_change *= 0.25
        elif dwell_change >= 0.14 or (is_slides and dwell_change >= 0.07):
            score_map = np.maximum(score_map, (dwell_map.astype(np.float32) * (0.85 if is_slides else 0.58)).astype(np.uint8))
    elif d_prev is not None:
        score_map = d_prev
    elif d_next is not None:
        score_map = d_next
    else:
        return 0.0, 0.0, None, 0.0

    clean_map = np.where(score_map >= 24, score_map, 0).astype(np.uint8)
    flat = clean_map.ravel()
    top_k = max(1, int(flat.size * 0.02))
    m_score = float(np.mean(np.partition(flat, -top_k)[-top_k:])) / 255.0
    best_box, best_area = _pick_motion_contour_box(clean_map, small_w, small_h, min_contour_px)
    if best_box is None:
        m_score *= 0.25
    return m_score, dwell_change, best_box, (best_area / max(1, small_w * small_h))


def _detect_blur_flags(
    sharp_arr: np.ndarray,
    std_arr: Optional[np.ndarray],
    sample_fps: float,
    min_win_r: int = 3,
) -> Tuple[np.ndarray, List[int]]:
    """
    局部相对 + 全局防坍塌双阈值模糊检测：
    - 常规运动模糊：低于局部 ±0.8s 窗 75 分位的 48%
    - 持续甩头 >=1.5s 防坍塌：当局部 P75 本身跌破全片 P60 的 36% 且当前帧 < 全片 P60 的 24%
      （排除低纹理纯色卡 std < 18）时同样判定为模糊，避免 loc_p75 随持续糊帧坍塌导致逃逸。
    """
    n = int(sharp_arr.size)
    if n == 0:
        return np.zeros(0, dtype=bool), []

    is_blur_local = np.zeros(n, dtype=bool)
    win_r = max(min_win_r, int(round(max(1.0, sample_fps) * 0.8)))
    loc_p75s = np.empty(n, dtype=np.float64)
    for i in range(n):
        lp = float(np.percentile(sharp_arr[max(0, i - win_r):min(n, i + win_r + 1)], 75))
        loc_p75s[i] = lp
        if lp > 12.0 and sharp_arr[i] < lp * 0.48:
            is_blur_local[i] = True

    is_blur = is_blur_local.copy()
    if n >= 16:
        global_p60 = float(np.percentile(sharp_arr, 60))
        if global_p60 > 38.0:
            for i in range(n):
                if is_blur[i]:
                    continue
                if std_arr is not None and float(std_arr[i]) < 18.0:
                    continue
                if loc_p75s[i] < global_p60 * 0.36 and sharp_arr[i] < global_p60 * 0.24:
                    is_blur[i] = True
            # 若全局兜底误伤超过 72% 的帧（如极简片/低纹理录屏），安全退回局部相对判定
            if int(np.sum(is_blur)) > int(n * 0.72):
                is_blur = is_blur_local.copy()

    sharp_positions = [i for i in range(n) if not is_blur[i]]
    if len(sharp_positions) < 2:
        is_blur[:] = False
        sharp_positions = list(range(n))
    return is_blur, sharp_positions


def _init_scan_dims(w_val: int, h_val: int) -> Tuple[int, int, int, int, int, int]:
    """返回 (small_w, small_h, mid_w, mid_h, anchor_w, anchor_h)。"""
    if w_val >= h_val:
        sw = 260
        sh = max(96, int(round(h_val * (sw / max(1, w_val)))))
    else:
        sh = 300
        sw = max(120, int(round(w_val * (sh / max(1, h_val)))))
    ms = min(1.0, 480.0 / max(1, max(w_val, h_val)))
    mw = max(64, int(round(w_val * ms)))
    mh = max(64, int(round(h_val * ms)))
    a_s = min(1.0, 640.0 / max(1, max(w_val, h_val)))
    aw = max(96, int(round(w_val * a_s)))
    ah = max(96, int(round(h_val * a_s)))
    return sw, sh, mw, mh, aw, ah


def _gen_frames_pyav(
    video_path: Path,
    target_fps: float,
    r_start: float,
    r_end: float,
    skip_mode: str,
    meta_out: dict,
    anchor_times: Optional[Sequence[float]] = None,
    anchor_out: Optional[List[Tuple[int, float, np.ndarray]]] = None,
):
    """
    PyAV 真实 PTS 流式生成器，逐帧 yield (frame_idx_approx, pts_sec, mid_bgr)。
    利用 libswscale 在 C 层直接降采样并转 BGR24，避免全分辨率 1080p/4K 色彩转换。
    """
    import av  # type: ignore

    dt = 1.0 / max(0.08, float(target_fps))
    is_nonkey = (skip_mode == "NONKEY")
    anc_targets = sorted(float(t) for t in (anchor_times or ()))
    anc_ptr = 0

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise RuntimeError("PyAV 未发现视频流")
        vs = container.streams.video[0]
        vs.thread_type = "AUTO"
        if skip_mode in ("NONREF", "NONKEY"):
            try:
                vs.codec_context.skip_frame = skip_mode
            except Exception:
                skip_mode = "DEFAULT"
                is_nonkey = False

        rate = vs.average_rate or vs.guessed_rate or vs.base_rate
        nfps = sanitize_fps(float(rate)) if rate else sanitize_fps(meta_out.get("native_fps", 25.0))
        w = int(vs.width or meta_out.get("width") or 0)
        h = int(vs.height or meta_out.get("height") or 0)
        tb = float(vs.time_base) if vs.time_base else (1.0 / max(1.0, nfps))
        dur = 0.0
        if vs.duration is not None and vs.time_base is not None:
            dur = max(dur, float(vs.duration * vs.time_base))
        if container.duration is not None:
            dur = max(dur, float(container.duration) / float(av.time_base))
        if dur <= 0.0:
            dur = float(meta_out.get("duration") or 0.0)
        total_f = int(vs.frames or 0)
        if total_f <= 0 and dur > 0:
            total_f = int(round(dur * nfps))

        meta_out["native_fps"] = nfps
        meta_out["width"] = w
        meta_out["height"] = h
        meta_out["duration"] = dur
        meta_out["total_frames"] = total_f
        meta_out["decoder_backend"] = f"pyav:{skip_mode.lower()}"

        _, _, mw, mh, aw, ah = _init_scan_dims(max(1, w), max(1, h)) if (w > 0 and h > 0) else (260, 146, 480, 270, 640, 360)

        if r_start > 0.35:
            seek_ts = int(max(0.0, r_start - 0.15) * av.time_base)
            try:
                container.seek(seek_ts, backward=True, any_frame=False)
            except Exception:
                pass

        eps = 0.45 / max(1.0, nfps)
        next_t = max(0.0, r_start)
        dec_i = 0
        last_pts = -1.0
        vfr_deltas: List[float] = []

        for frame in container.decode(vs):
            if w <= 0 or h <= 0:
                w, h = int(frame.width), int(frame.height)
                meta_out["width"] = w
                meta_out["height"] = h
                _, _, mw, mh, aw, ah = _init_scan_dims(w, h)

            raw_pts = frame.pts if frame.pts is not None else frame.dts
            if raw_pts is not None:
                pts_s = float(raw_pts * tb)
            else:
                pts_s = r_start + dec_i / max(1.0, nfps)
            dec_i += 1

            if pts_s < last_pts + 1e-5:
                continue
            if last_pts >= 0.0 and not is_nonkey and skip_mode == "DEFAULT" and len(vfr_deltas) < 120:
                vfr_deltas.append(pts_s - last_pts)
            last_pts = pts_s

            if pts_s < r_start - eps:
                continue
            if math.isfinite(r_end) and pts_s > r_end + eps:
                break

            # 判断是否命中稀疏锚点 OCR 槽位（即使不在常规 dt 上，NONKEY 也会顺手捕获）
            want_anchor = False
            if anchor_out is not None and anc_ptr < len(anc_targets) and pts_s >= anc_targets[anc_ptr] - max(eps, 0.25):
                want_anchor = True
                while anc_ptr < len(anc_targets) and pts_s >= anc_targets[anc_ptr] - max(eps, 0.25):
                    anc_ptr += 1

            if is_nonkey:
                # NONKEY 仅解 I 帧：全部保留（除非 I 帧极密 < dt * 0.45）
                take = (pts_s >= next_t - eps) or (dec_i == 1)
                if take:
                    next_t = pts_s + dt * 0.45
            else:
                take = (pts_s >= next_t - eps)
                if take:
                    if pts_s - next_t > dt * 2.0:
                        next_t = pts_s + dt
                    else:
                        next_t += dt

            if not take and not want_anchor:
                continue

            fidx = max(0, int(round(pts_s * nfps)))
            if total_f > 0:
                fidx = min(total_f - 1, fidx)

            if want_anchor and anchor_out is not None:
                if w > aw or h > ah:
                    abgr = frame.reformat(width=aw, height=ah, format="bgr24").to_ndarray()
                else:
                    abgr = frame.to_ndarray(format="bgr24")
                anchor_out.append((fidx, pts_s, abgr))

            if take:
                if w > mw or h > mh:
                    mbgr = frame.reformat(width=mw, height=mh, format="bgr24").to_ndarray()
                else:
                    mbgr = frame.to_ndarray(format="bgr24")
                yield fidx, pts_s, mbgr

        if len(vfr_deltas) >= 12:
            d_arr = np.array(vfr_deltas, dtype=np.float64)
            med_d = float(np.median(d_arr))
            if med_d > 0 and float(np.std(d_arr)) / med_d > 0.15:
                meta_out["is_vfr_detected"] = True


def _gen_frames_opencv(
    video_path: Path,
    target_fps: float,
    r_start: float,
    r_end: float,
    meta_out: dict,
    anchor_times: Optional[Sequence[float]] = None,
    anchor_out: Optional[List[Tuple[int, float, np.ndarray]]] = None,
):
    """
    OpenCV 回退帧流生成器（严守红线：绝不在 step < 90 帧时盲目 cap.set(POS_FRAMES) 避免 GOP 回退重解）。
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")
    try:
        nfps = sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
        raw_total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total_f = int(raw_total) if (raw_total is not None and math.isfinite(raw_total) and raw_total > 0) else 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        dur = total_f / nfps if total_f > 0 else 0.0

        meta_out["native_fps"] = nfps
        meta_out["width"] = w
        meta_out["height"] = h
        meta_out["duration"] = dur
        meta_out["total_frames"] = total_f
        meta_out["decoder_backend"] = "opencv"

        start_frame = max(0, int(round(r_start * nfps)))
        end_frame = int(math.ceil(r_end * nfps)) if math.isfinite(r_end) else 0
        if total_f > 0 and end_frame > 0:
            end_frame = min(total_f, end_frame)

        step = max(1, int(round(nfps / max(0.08, target_fps))))
        # 仅当步长足够大 (>= max(90, 3.0 * fps)，大于常见 GOP) 时才启用跳跃 Seek
        use_jump = total_f > 0 and step >= max(90, int(round(nfps * 3.0)))
        meta_out["jump_seek_used"] = use_jump
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        _, _, mw, mh, aw, ah = _init_scan_dims(max(1, w), max(1, h)) if (w > 0 and h > 0) else (260, 146, 480, 270, 640, 360)
        anc_targets = sorted(float(t) for t in (anchor_times or ()))
        anc_ptr = 0

        frame_idx = start_frame
        sample_i = 0
        while True:
            if sample_i > 0 and step > 1:
                if use_jump:
                    if total_f > 0 and frame_idx >= total_f:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                else:
                    cur = frame_idx - step + 1
                    eof = False
                    for _ in range(step - 1):
                        if end_frame > 0 and cur >= end_frame:
                            eof = True
                            break
                        if not cap.grab():
                            eof = True
                            break
                        cur += 1
                    if eof:
                        break
            if end_frame > 0 and frame_idx >= end_frame:
                break
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            if w <= 0 or h <= 0:
                h, w = frame.shape[:2]
                meta_out["width"] = w
                meta_out["height"] = h
                _, _, mw, mh, aw, ah = _init_scan_dims(w, h)
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts = (frame_idx / nfps)
            if pos_ms is not None and math.isfinite(pos_ms) and pos_ms > 0:
                pts_cv = float(pos_ms) / 1000.0
                if abs(pts_cv - ts) <= max(2.0, dur * 0.05 + 0.5):
                    ts = pts_cv
            if anchor_out is not None and anc_ptr < len(anc_targets) and ts >= anc_targets[anc_ptr] - 0.25:
                abgr = cv2.resize(frame, (aw, ah), interpolation=cv2.INTER_AREA) if (w > aw or h > ah) else frame.copy()
                anchor_out.append((frame_idx, ts, abgr))
                while anc_ptr < len(anc_targets) and ts >= anc_targets[anc_ptr] - 0.25:
                    anc_ptr += 1
            mbgr = cv2.resize(frame, (mw, mh), interpolation=cv2.INTER_AREA) if (w > mw or h > mh) else frame
            yield frame_idx, ts, mbgr
            sample_i += 1
            frame_idx += step
    finally:
        cap.release()


def _frame_dark_white_ratios(bgr: np.ndarray) -> Tuple[float, float]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    dark_ratio = float(np.mean(hsv[:, :, 2] < 48))
    white_ratio = float(np.mean((hsv[:, :, 2] > 238) & (hsv[:, :, 1] < 22)))
    return dark_ratio, white_ratio


def detect_platform_outro_cutoff(
    raw_smalls: Sequence[np.ndarray],
    raw_grays: Sequence[np.ndarray],
    raw_times: Sequence[float],
    scene_cut_thresh: float = 0.30,
) -> Optional[int]:
    """
    自动检测抖音/快手/小红书/剪映等末尾纯暗黑/纯白静态引导片尾页：
    - 路径 A：硬切进入的暗色/纯白静态片尾（带正文亮度保护，不误裁暗黑/夜景/纯白 PPT 正文）
    - 路径 B：淡出（fade-out）进入的极暗/极白低纹理静态片尾
    """
    n = len(raw_smalls)
    if n < 12:
        return None
    total_dur = raw_times[-1] - raw_times[0]
    if total_dur < 4.5:
        return None

    # 抽样评估正文前半段亮度基线，防止误裁夜景或全白底 PPT 视频
    body_end = max(4, int(n * 0.55))
    body_idxs = np.linspace(0, body_end - 1, min(14, body_end), dtype=int)
    body_darks, body_whites = [], []
    for bi in body_idxs:
        dr, wr = _frame_dark_white_ratios(raw_smalls[int(bi)])
        body_darks.append(dr)
        body_whites.append(wr)
    body_dark_med = float(np.median(body_darks))
    body_white_med = float(np.median(body_whites))

    min_cut_t = max(3.0, raw_times[0] + total_dur * 0.55, raw_times[-1] - 6.5)
    max_cut_t = raw_times[-1] - 0.8
    if min_cut_t >= max_cut_t:
        return None

    # 路径 A：硬切进入的平台片尾
    cand_cut: Optional[int] = None
    prev_h = compute_block_hsv_hist(raw_smalls[-1])
    for i in range(n - 2, 0, -1):
        if raw_times[i] < min_cut_t - 0.5:
            break
        cur_h = compute_block_hsv_hist(raw_smalls[i])
        if hist_distance(cur_h, prev_h) >= scene_cut_thresh:
            if min_cut_t <= raw_times[i + 1] <= max_cut_t:
                cand_cut = i + 1
                break
        prev_h = cur_h

    if cand_cut is not None and n - cand_cut >= 4:
        tail_start = min(n - 1, cand_cut + 2)
        tail_grays = raw_grays[tail_start:]
        is_static = True
        if len(tail_grays) >= 2:
            step_diffs = [float(np.mean(cv2.absdiff(tail_grays[k], tail_grays[k + 1]))) for k in range(len(tail_grays) - 1)]
            if float(np.median(step_diffs)) > 2.8:
                is_static = False
        if is_static:
            rep_bgr = raw_smalls[(tail_start + n - 1) // 2]
            dark_ratio, white_ratio = _frame_dark_white_ratios(rep_bgr)
            if dark_ratio >= 0.68 and body_dark_med < 0.55:
                return cand_cut
            if white_ratio >= 0.68 and body_white_med < 0.55:
                return cand_cut

    # 路径 B：淡出（fade-out）进入的极暗/极白低纹理静态片尾
    end_t = raw_times[-1]
    stable_start = n - 1
    while stable_start > 0 and (end_t - raw_times[stable_start]) < 1.0:
        stable_start -= 1
    if n - stable_start < 4 or raw_times[stable_start] < min_cut_t:
        return None

    end_dark, end_white = _frame_dark_white_ratios(raw_smalls[-1])
    mode = ""
    if end_dark >= 0.84 and body_dark_med < 0.45:
        mode = "dark"
    elif end_white >= 0.84 and body_white_med < 0.45:
        mode = "white"
    if not mode:
        return None

    tail_grays = raw_grays[stable_start:]
    step_diffs = [float(np.mean(cv2.absdiff(tail_grays[k], tail_grays[k + 1]))) for k in range(len(tail_grays) - 1)]
    if step_diffs and float(np.median(step_diffs)) > 2.2:
        return None

    # 保护富含文字的深色黑板/菜单/白底 PPT 结尾：检查中心纹理边密度
    rep_g = raw_grays[(stable_start + n - 1) // 2]
    edges = np.abs(cv2.Sobel(rep_g, cv2.CV_32F, 1, 0, ksize=3)) > 48.0
    if float(np.mean(edges)) > 0.022:
        return None

    # 确认稳定段全段均为极暗/极白
    for k in range(stable_start, n):
        dr, wr = _frame_dark_white_ratios(raw_smalls[k])
        val = dr if mode == "dark" else wr
        if val < 0.80:
            return None

    # 向前追溯淡出起点
    fade_cut = stable_start
    while fade_cut > 0 and raw_times[fade_cut - 1] >= max(min_cut_t, end_t - min(6.5, total_dur * 0.38)):
        dr, wr = _frame_dark_white_ratios(raw_smalls[fade_cut - 1])
        val = dr if mode == "dark" else wr
        if val < 0.55:
            break
        fade_cut -= 1

    if fade_cut >= 6 and (end_t - raw_times[fade_cut]) >= 1.0 and (end_t - raw_times[fade_cut]) <= total_dur * 0.38:
        return fade_cut
    return None


def detect_soft_transitions(
    hists: Sequence[np.ndarray],
    raw_grays: Sequence[np.ndarray],
    raw_times: Sequence[float],
    sharp_positions: Sequence[int],
    is_cut_sharp: np.ndarray,
    scene_cut_thresh: float,
    raw_means: Optional[Sequence[float]] = None,
    raw_stds: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    检测渐变/软转场（淡入淡出黑/白场 + 交叉溶解 Cross-dissolve），补充硬切分镜检测。
    同时支持流式低内存模式（直接传入 raw_means / raw_stds，无需常驻 raw_grays 图像）。
    """
    m_cnt = len(sharp_positions)
    is_soft = np.zeros(m_cnt, dtype=bool)
    if m_cnt < 4:
        return is_soft

    def _mean_at(idx: int) -> float:
        return float(raw_means[idx]) if raw_means is not None else float(np.mean(raw_grays[idx]))

    def _std_at(idx: int) -> float:
        return float(raw_stds[idx]) if raw_stds is not None else float(np.std(raw_grays[idx]))

    times = np.array([raw_times[i] for i in sharp_positions], dtype=np.float64)
    means = np.array([_mean_at(i) for i in sharp_positions], dtype=np.float64)
    stds = np.array([_std_at(i) for i in sharp_positions], dtype=np.float64)

    chosen_times: List[float] = []

    def can_place(t_val: float) -> bool:
        for ct in chosen_times:
            if abs(t_val - ct) < 1.3:
                return False
        return True

    # 类型 0：检查跨越低清晰度间隔（黑/白场或 50/50 溶解导致 Laplacian 骤降）的候选硬切，重分类为软转场
    for k in range(1, m_cnt):
        if not is_cut_sharp[k]:
            continue
        pi, ci = sharp_positions[k - 1], sharp_positions[k]
        span_dt = raw_times[ci] - raw_times[pi]
        if ci - pi < 3 or span_dt < 0.30 or span_dt > 2.8:
            continue
        mid_range = range(pi + 1, ci)
        has_blank_mid = any(
            ((_mean_at(j) < 24.0) or (_mean_at(j) > 234.0))
            and _std_at(j) < 26.0
            for j in mid_range
        )
        hd_total = hist_distance(hists[pi], hists[ci])
        step_hds = [hist_distance(hists[j], hists[j + 1]) for j in range(pi, ci)]
        max_step = max(step_hds) if step_hds else hd_total
        mid_i = (pi + ci) // 2
        is_smooth_dissolve = (
            max_step < max(scene_cut_thresh * 0.85, hd_total * 0.65)
            and hist_distance(hists[pi], hists[mid_i]) >= hd_total * 0.20
            and hist_distance(hists[mid_i], hists[ci]) >= hd_total * 0.20
        )
        if has_blank_mid or is_smooth_dissolve:
            is_cut_sharp[k] = False
            is_soft[k] = True
            chosen_times.append(float(raw_times[ci]))

    def has_cut_between(a: int, b: int) -> bool:
        return bool(np.any(is_cut_sharp[a + 1:b + 1]) or np.any(is_soft[a + 1:b + 1]))

    # 类型 1：未触发模糊剔除的淡出至黑/白场再淡入 (Fade-through-black / white)
    is_blank = ((means < 24.0) | (means > 234.0)) & (stds < 26.0)
    k = 1
    while k < m_cnt - 1:
        if is_blank[k]:
            k_end = k
            while k_end + 1 < m_cnt and is_blank[k_end + 1]:
                k_end += 1
            dur_blank = times[k_end] - times[k]
            if dur_blank <= 2.2:
                prev_k = k - 1
                while prev_k > 0 and (is_blank[prev_k] or times[k] - times[prev_k] < 0.45):
                    if times[k] - times[prev_k] > 1.6:
                        break
                    prev_k -= 1
                next_k = k_end + 1
                while next_k < m_cnt - 1 and (is_blank[next_k] or times[next_k] - times[k_end] < 0.45):
                    if times[next_k] - times[k_end] > 1.6:
                        break
                    next_k += 1
                if (
                    prev_k >= 0 and next_k < m_cnt
                    and (not is_blank[prev_k]) and (not is_blank[next_k])
                    and not has_cut_between(prev_k, next_k)
                ):
                    hd = hist_distance(hists[sharp_positions[prev_k]], hists[sharp_positions[next_k]])
                    if hd >= scene_cut_thresh * 0.70 and can_place(times[k_end]):
                        cut_k = min(m_cnt - 1, k_end + 1)
                        is_soft[cut_k] = True
                        chosen_times.append(float(times[cut_k]))
            k = k_end + 1
        else:
            k += 1

    # 类型 2：连续清晰帧上的交叉溶解 (Cross-dissolve)
    cand_dissolves: List[Tuple[float, int]] = []
    dissolve_thresh = max(0.32, scene_cut_thresh * 1.05)
    for a in range(1, m_cnt - 3):
        b = a + 2
        while b < m_cnt - 1 and (times[b] - times[a]) < 0.75:
            b += 1
        if b >= m_cnt - 1 or (times[b] - times[a]) > 1.70:
            continue
        if has_cut_between(a, b):
            continue
        hd_ab = hist_distance(hists[sharp_positions[a]], hists[sharp_positions[b]])
        if hd_ab < dissolve_thresh:
            continue
        pre = a - 1
        while pre > 0 and (times[a] - times[pre]) < 0.30:
            pre -= 1
        post = b + 1
        while post < m_cnt - 1 and (times[post] - times[b]) < 0.30:
            post += 1
        if has_cut_between(pre, a) or has_cut_between(b, post):
            continue
        hd_pre = hist_distance(hists[sharp_positions[pre]], hists[sharp_positions[a]])
        hd_post = hist_distance(hists[sharp_positions[b]], hists[sharp_positions[post]])
        if hd_pre > 0.16 or hd_post > 0.16:
            continue
        mid = (a + b) // 2
        hd_am = hist_distance(hists[sharp_positions[a]], hists[sharp_positions[mid]])
        hd_mb = hist_distance(hists[sharp_positions[mid]], hists[sharp_positions[b]])
        if hd_am < hd_ab * 0.20 or hd_mb < hd_ab * 0.20:
            continue
        # 真正的全屏交叉溶解应引起 3×3 多数分块同步漂移（过滤背景单辆过车/局部遮挡）
        ha = hists[sharp_positions[a]].reshape(9, -1)
        hb = hists[sharp_positions[b]].reshape(9, -1)
        blk_dists = np.linalg.norm(ha - hb, axis=1) / math.sqrt(2.0)
        if int(np.sum(blk_dists >= 0.28)) >= 5:
            cand_dissolves.append((hd_ab, mid))

    cand_dissolves.sort(reverse=True)
    for _, mid in cand_dissolves:
        if can_place(float(times[mid])):
            is_soft[mid] = True
            chosen_times.append(float(times[mid]))

    return is_soft


def auto_detect_subtitle_band(
    gray_frames: Sequence[np.ndarray],
    is_vertical: bool,
    fallback_band: Tuple[float, float],
) -> Tuple[Tuple[float, float], bool]:
    if len(gray_frames) < 6:
        return fallback_band, False

    search_y1 = 0.55 if is_vertical else 0.66
    search_y2 = 0.87 if is_vertical else 1.00
    h, w = gray_frames[0].shape
    # 横屏探测阶段使用居中 16%~80% 区域，避开两侧/右下角平台水印干扰
    cx1 = int(w * (0.08 if is_vertical else 0.16))
    cx2 = int(w * (0.82 if is_vertical else 0.80))
    top_end = max(8, int(h * 0.52))

    # 快剪视频采样更多帧，保证能收集到足够的“同镜头相邻帧对”
    idxs = np.linspace(0, len(gray_frames) - 1, min(85, len(gray_frames)), dtype=int)
    strip_edges, strip_diffs = [], []
    prev_grad: Optional[np.ndarray] = None
    prev_top: Optional[np.ndarray] = None

    pair_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
    for k in idxs:
        g_full = gray_frames[int(k)]
        roi = g_full[:, cx1:cx2]
        top_roi = g_full[:top_end, cx1:cx2]
        # 笔画正负双边缘配对校验：真实文字笔画两侧同时存在正/负水平梯度，过滤人物轮廓/背景单侧长边
        gx_signed = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        pos_e = (gx_signed > 52.0).astype(np.uint8)
        neg_e = (gx_signed < -52.0).astype(np.uint8)
        near_neg = cv2.dilate(neg_e, pair_kernel)
        near_pos = cv2.dilate(pos_e, pair_kernel)
        gx_bin = (((pos_e & near_neg) | (neg_e & near_pos)) > 0).astype(np.float32)
        strips = np.array_split(np.mean(gx_bin, axis=1), N_ROW_STRIPS)
        strip_edges.append(np.array([float(np.mean(s)) for s in strips], dtype=np.float32))
        if prev_grad is not None and prev_top is not None:
            # 跳过跨硬切镜头帧对，避免快剪全画面突变淹没底部字幕切换信号
            top_delta = float(np.mean(cv2.absdiff(top_roi, prev_top)))
            if top_delta <= 26.0:
                dstrips = np.array_split(np.mean(np.abs(gx_bin - prev_grad), axis=1), N_ROW_STRIPS)
                strip_diffs.append(np.array([float(np.mean(s)) for s in dstrips], dtype=np.float32))
        prev_grad = gx_bin
        prev_top = top_roi

    edge_mat = np.stack(strip_edges, axis=0)
    mean_edge = np.mean(edge_mat, axis=0)
    if len(strip_diffs) >= 4:
        diff_mat = np.stack(strip_diffs, axis=0)
        # 双边缘配对已滤除大部分背景运动；静止字幕换句占比低，结合 p95 与“极静+单次强换句阶跃”
        p95_diff = np.percentile(diff_mat, 95, axis=0)
        max_diff = np.max(diff_mat, axis=0)
        med_diff = np.median(diff_mat, axis=0)
        spike_counts = np.sum(diff_mat > np.maximum(0.018, med_diff * 2.5), axis=0)
        multi_switch = (mean_edge > 0.035) & (p95_diff > 0.020) & (med_diff < 0.040) & (spike_counts >= 2)
        single_strong_switch = (mean_edge > 0.12) & (med_diff < 0.015) & (max_diff >= 0.12)
        is_sub_like = multi_switch | single_strong_switch
        eff_jump = np.where(multi_switch, p95_diff, max_diff * 0.70)
        temporal_switch = np.where(is_sub_like, eff_jump / (med_diff + 0.028), 0.0)
    else:
        temporal_switch = np.zeros(N_ROW_STRIPS, dtype=np.float32)

    score = mean_edge * temporal_switch
    s_lo = int(search_y1 * N_ROW_STRIPS)
    s_hi = min(N_ROW_STRIPS, int(math.ceil(search_y2 * N_ROW_STRIPS)))
    win_strips = max(4, int(round((0.14 if is_vertical else 0.11) * N_ROW_STRIPS)))

    best_score, best_start = 0.0, s_lo
    for s in range(s_lo, max(s_lo + 1, s_hi - win_strips + 1)):
        sc = float(np.sum(score[s:s + win_strips]))
        if sc > best_score:
            best_score, best_start = sc, s

    if best_score < (0.14 if is_vertical else 0.11):
        # 兜底：横屏极速快剪中，若底部 84%~100% 居中区域在多数帧持续出现显著高于上方邻域的文字竖边
        if not is_vertical:
            bot_lo = int(0.84 * N_ROW_STRIPS)
            ref_lo = int(0.68 * N_ROW_STRIPS)
            bot_presence = np.mean(edge_mat[:, bot_lo:] > 0.035, axis=0)
            ref_edge = float(np.median(mean_edge[ref_lo:bot_lo]))
            peak_rel = int(np.argmax(mean_edge[bot_lo:]))
            peak_edge = float(mean_edge[bot_lo + peak_rel])
            if float(bot_presence[peak_rel]) >= 0.55 and peak_edge >= max(0.065, ref_edge * 1.9):
                center_s = bot_lo + peak_rel
                y1 = max(0.78, (center_s - 2) / N_ROW_STRIPS)
                y2 = min(1.0, (center_s + 3) / N_ROW_STRIPS)
                return (round(y1, 3), round(y2, 3)), True
        return fallback_band, False

    y1 = max(search_y1 - 0.015, (best_start - 1) / N_ROW_STRIPS)
    y2_cap = 0.98 if is_vertical else 1.0
    y2 = min(y2_cap, (best_start + win_strips + 1) / N_ROW_STRIPS)
    return (round(y1, 3), round(y2, 3)), True


def _pick_motion_contour_box(
    clean_map: np.ndarray,
    small_w: int,
    small_h: int,
    min_contour_px: float,
) -> Tuple[Optional[Tuple[float, float, float, float]], float]:
    """从三帧差分图中挑选主体运动红框，引入温和的中心偏置权重以降低边缘过路车辆/杂物误框。"""
    _, mask = cv2.threshold(clean_map, 28, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL_CLOSE_5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box: Optional[Tuple[float, float, float, float]] = None
    best_area = 0.0
    best_weighted = 0.0
    inv_w = 1.0 / max(1, small_w)
    inv_h = 1.0 / max(1, small_h)
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_contour_px:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if min(bw, bh) <= 4 and max(bw, bh) / max(1, min(bw, bh)) > 10:
            continue
        cx_norm = (bx + 0.5 * bw) * inv_w
        cy_norm = (by + 0.5 * bh) * inv_h
        dist = math.hypot(cx_norm - 0.5, cy_norm - 0.5)
        center_weight = 0.55 + 0.45 * (1.0 - min(1.0, dist / 0.72))
        weighted = area * center_weight
        if weighted > best_weighted:
            best_weighted = weighted
            best_area = area
            best_box = (bx * inv_w, by * inv_h, bw * inv_w, bh * inv_h)
    return best_box, best_area


def _make_thumb_gray(gray: np.ndarray) -> np.ndarray:
    """生成 64×36 uint8 极紧凑灰度缩略图（~2.3 KB/帧），用于长视频低内存精细去重与纯色卡判定。"""
    if gray.shape[0] <= 36 and gray.shape[1] <= 64:
        return gray.copy()
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)


def _detect_tail_outro_streaming(
    tail_smalls: Sequence[np.ndarray],
    tail_grays: Sequence[np.ndarray],
    tail_times: Sequence[float],
    body_dark_med: float,
    body_white_med: float,
    total_dur: float,
    scene_cut_thresh: float,
) -> Optional[float]:
    """流式低内存版本的片尾检测：仅依赖尾部 ~8s 环形队列与前半段亮度中位数标量。"""
    n_t = len(tail_smalls)
    if n_t < 6 or total_dur < 4.5:
        return None
    end_t = tail_times[-1]
    min_cut_t = max(3.0, end_t - min(6.5, total_dur * 0.40))
    max_cut_t = end_t - 0.8
    if min_cut_t >= max_cut_t:
        return None
    prev_h = compute_block_hsv_hist(tail_smalls[-1])
    cand: Optional[int] = None
    for i in range(n_t - 2, -1, -1):
        if tail_times[i] < min_cut_t - 0.5:
            break
        cur_h = compute_block_hsv_hist(tail_smalls[i])
        if hist_distance(cur_h, prev_h) >= scene_cut_thresh and min_cut_t <= tail_times[i + 1] <= max_cut_t:
            cand = i + 1
            break
        prev_h = cur_h
    if cand is not None and n_t - cand >= 3:
        ts = min(n_t - 1, cand + 1)
        tg = tail_grays[ts:]
        if len(tg) < 2 or float(np.median([float(np.mean(cv2.absdiff(tg[k], tg[k + 1]))) for k in range(len(tg) - 1)])) <= 2.8:
            dr, wr = _frame_dark_white_ratios(tail_smalls[(ts + n_t - 1) // 2])
            if (dr >= 0.68 and body_dark_med < 0.55) or (wr >= 0.68 and body_white_med < 0.55):
                return float(tail_times[cand])
    return None


def _finalize_scan_metrics(
    *,
    raw_indices: List[int],
    raw_times: List[float],
    raw_sharp: List[float],
    raw_means: List[float],
    raw_stds: List[float],
    raw_darks: List[float],
    raw_whites: List[float],
    raw_exp: List[float],
    raw_col: List[float],
    raw_comp: List[float],
    raw_qual: List[float],
    hists: List[np.ndarray],
    thumbs: List[np.ndarray],
    local_motions: Sequence[float],
    dwell_changes: Sequence[float],
    motion_bboxes: Sequence[Optional[Tuple[float, float, float, float]]],
    motion_areas: Sequence[float],
    sub_inks: Sequence[float],
    sub_ediffs: Sequence[float],
    sub_edge_maps: Optional[Sequence[Optional[np.ndarray]]],
    raw_grays: Optional[Sequence[Optional[np.ndarray]]],
    kept_bgrs: Sequence[Optional[np.ndarray]],
    is_blur: np.ndarray,
    hist_diffs: np.ndarray,
    is_soft_full: np.ndarray,
) -> List[FrameMetric]:
    n = len(raw_indices)
    return [
        FrameMetric(
            frame_idx=raw_indices[i],
            timestamp=raw_times[i],
            hist=hists[i],
            hist_diff=float(hist_diffs[i]),
            local_motion=float(local_motions[i]),
            sharpness=float(raw_sharp[i]),
            is_blur=bool(is_blur[i]),
            is_soft_cut=bool(is_soft_full[i]),
            motion_bbox=motion_bboxes[i],
            motion_area_ratio=float(motion_areas[i]),
            sub_edge_map=sub_edge_maps[i] if sub_edge_maps is not None else None,
            small_gray=raw_grays[i] if raw_grays is not None else None,
            small_bgr=kept_bgrs[i],
            thumb_gray=thumbs[i],
            mean_gray=float(raw_means[i]),
            std_gray=float(raw_stds[i]),
            dark_ratio=float(raw_darks[i]),
            white_ratio=float(raw_whites[i]),
            sub_ink_ratio=float(sub_inks[i]),
            sub_edge_diff=float(sub_ediffs[i]),
            dwell_change=float(dwell_changes[i]),
            exposure_score=float(raw_exp[i]),
            color_score=float(raw_col[i]),
            composition_score=float(raw_comp[i]),
            quality_score=float(raw_qual[i]),
        )
        for i in range(n)
    ]


def _compute_cuts_and_soft(
    hists: Sequence[np.ndarray],
    raw_grays: Sequence[np.ndarray],
    raw_times: Sequence[float],
    sharp_positions: Sequence[int],
    scene_cut_threshold: float,
    n: int,
    raw_means: Optional[Sequence[float]] = None,
    raw_stds: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """统一硬切与软转场检测，返回 (hist_diffs, is_cut_sharp, is_soft_sharp, is_soft_full)。"""
    hist_diffs = np.zeros(n, dtype=np.float64)
    m_cnt = len(sharp_positions)
    is_cut_sharp = np.zeros(m_cnt, dtype=bool)
    for k in range(1, m_cnt):
        pi, ci = sharp_positions[k - 1], sharp_positions[k]
        hd = hist_distance(hists[pi], hists[ci])
        hist_diffs[ci] = hd
        if hd >= scene_cut_threshold:
            is_cut_sharp[k] = True
    is_soft_sharp = detect_soft_transitions(
        hists, raw_grays, raw_times, sharp_positions, is_cut_sharp, scene_cut_threshold,
        raw_means=raw_means, raw_stds=raw_stds,
    )
    is_soft_full = np.zeros(n, dtype=bool)
    for k in range(m_cnt):
        if is_soft_sharp[k]:
            is_soft_full[sharp_positions[k]] = True
    return hist_diffs, is_cut_sharp, is_soft_sharp, is_soft_full


def scan_video_dynamics(
    video_path: Path,
    preset: PresetConfig,
    manual_sub_band: Optional[Tuple[float, float]] = None,
    keep_small_bgr: bool = False,
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
    stream_threshold: int = 720,
    prefer_keyframe_scan: bool = False,
    decoder: str = "auto",
    anchor_count: int = 0,
    anchor_out: Optional[List[Tuple[int, float, np.ndarray]]] = None,
) -> Tuple[List[FrameMetric], dict, Tuple[float, float], bool]:
    """
    统一视频动力学扫描引擎（v5.0）：
    - 优先 PyAV 真实 PTS 解码（常规 skip_frame=NONREF，长片 index 支持 NONKEY I 帧极速扫描 + 大 GOP 自动回退），
      不可用时自动平滑回退 OpenCV；
    - 消除流式/非流式双路径重复逻辑，共享模糊双阈值、三帧差分+驻留阶跃、帧质量评估与转场检测；
    - 支持扫描期顺手驻留 16~20 帧 640px 稀疏锚点图 (`anchor_out`)，零额外 Seek 供全幅花字 OCR 使用。
    """
    meta_probe = probe_video_meta(video_path)
    native_fps = sanitize_fps(meta_probe.get("native_fps", 25.0))
    total_frames = int(meta_probe.get("total_frames") or 0)
    width = int(meta_probe.get("width") or 0)
    height = int(meta_probe.get("height") or 0)
    duration = float(meta_probe.get("duration") or (total_frames / native_fps if total_frames > 0 else 0.0))

    has_range = (range_start is not None) or (range_end is not None)
    r_start = max(0.0, float(range_start or 0.0))
    if duration > 0:
        r_start = min(r_start, max(0.0, duration - 0.1))
    r_end = float(range_end) if range_end is not None else (duration if duration > 0 else float("inf"))
    if duration > 0:
        r_end = min(r_end, duration)
    if has_range and math.isfinite(r_end) and r_end <= r_start:
        raise ValueError(f"--range 区间无效: 起点 {r_start:.2f}s 必须小于终点 {r_end:.2f}s（视频总长 {duration:.2f}s）。")

    span_sec = (r_end - r_start) if math.isfinite(r_end) else max(0.0, duration - r_start)
    target_fps = max(0.15, float(preset.sample_fps))
    step = max(1, int(round(native_fps / target_fps)))
    est_samples = int(math.ceil(span_sec * target_fps)) if span_sec > 0 else (stream_threshold + 1)
    use_streaming = (est_samples > stream_threshold)

    # 规划稀疏全幅 OCR 锚点时间戳（避开头尾片头/片尾演职员表与 BGM 歌单屏）
    anchor_times: List[float] = []
    if anchor_out is not None and anchor_count > 0 and span_sec >= 2.0:
        lo_t = r_start + min(12.0, span_sec * 0.04)
        hi_t = (r_end if math.isfinite(r_end) else r_start + span_sec) - min(50.0, max(1.8, span_sec * 0.06))
        if hi_t <= lo_t + 0.3:
            lo_t, hi_t = r_start, (r_end if math.isfinite(r_end) else r_start + span_sec)
        n_anc = max(2, min(int(anchor_count), max(2, int(span_sec / 0.8))))
        anchor_times = [float(x) for x in np.linspace(lo_t, hi_t, num=n_anc)]

    has_pyav = bool(importlib.util.find_spec("av")) and decoder in ("auto", "pyav")
    # 长视频 index 模式 (prefer_keyframe_scan=True) 直接尝试 NONKEY 仅解 I 帧，大 GOP 自动回退 NONREF
    use_nonkey = bool(has_pyav and prefer_keyframe_scan and span_sec >= 180.0 and target_fps <= 2.5)
    skip_modes: List[Tuple[str, str]] = []
    if has_pyav:
        if use_nonkey:
            skip_modes.append(("pyav", "NONKEY"))
        skip_modes.append(("pyav", "NONREF" if step >= 2 else "DEFAULT"))
    if decoder in ("auto", "opencv") or not skip_modes:
        skip_modes.append(("opencv", "DEFAULT"))

    is_slides = (preset.name == "slides")

    def _run_decode_pass(backend: str, skip_mode: str, stream_mode: bool):
        dec_meta: dict = {
            "native_fps": native_fps,
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "duration": duration,
            "decoder_backend": backend,
            "jump_seek_used": False,
            "is_vfr_detected": False,
        }
        local_anchors: Optional[List[Tuple[int, float, np.ndarray]]] = [] if (anchor_out is not None and anchor_times) else None
        if backend == "pyav":
            gen = _gen_frames_pyav(
                video_path, target_fps=target_fps, r_start=r_start, r_end=r_end,
                skip_mode=skip_mode, meta_out=dec_meta, anchor_times=anchor_times, anchor_out=local_anchors,
            )
        else:
            gen = _gen_frames_opencv(
                video_path, target_fps=target_fps, r_start=r_start, r_end=r_end,
                meta_out=dec_meta, anchor_times=anchor_times, anchor_out=local_anchors,
            )

        raw_indices: List[int] = []
        raw_times: List[float] = []
        raw_sharp: List[float] = []
        raw_means: List[float] = []
        raw_stds: List[float] = []
        raw_darks: List[float] = []
        raw_whites: List[float] = []
        raw_exp: List[float] = []
        raw_col: List[float] = []
        raw_comp: List[float] = []
        raw_qual: List[float] = []
        thumbs: List[np.ndarray] = []
        kept_bgrs: List[Optional[np.ndarray]] = []
        # 流式专用缓冲
        hists_s: List[np.ndarray] = []
        sub_inks_s: List[float] = []
        sub_ediffs_s: List[float] = []
        motions_s: List[float] = []
        dwells_s: List[float] = []
        bboxes_s: List[Optional[Tuple[float, float, float, float]]] = []
        areas_s: List[float] = []
        sub_probe_grays: List[np.ndarray] = []
        tail_cap = max(10, min(60, int(round(max(0.5, target_fps) * 8.0))))
        tail_smalls: Deque[np.ndarray] = deque(maxlen=tail_cap)
        tail_grays: Deque[np.ndarray] = deque(maxlen=tail_cap)
        tail_times: Deque[float] = deque(maxlen=tail_cap)
        win_buf: Deque[Tuple[int, float, np.ndarray, np.ndarray]] = deque(maxlen=3)
        prev_sub_edge: Optional[np.ndarray] = None
        stream_ignore: List[Tuple[float, float]] = []
        sub_hint: Tuple[float, float] = (0.74, 0.98)
        # 精确双阶段专用缓冲
        raw_grays_d: List[np.ndarray] = []
        raw_smalls_d: List[np.ndarray] = []

        probe_stride = max(1, est_samples // 85)
        clip_stride = max(1, est_samples // 160) if keep_small_bgr else 0
        sw = sh = 0
        w_eff = width
        h_eff = height
        is_vert = (h_eff > w_eff * 1.05) if (w_eff > 0 and h_eff > 0) else False

        for sample_i, (got_idx, ts, mid_bgr) in enumerate(gen):
            if sample_i == 0 or sw <= 0:
                w_eff = int(dec_meta.get("width") or mid_bgr.shape[1])
                h_eff = int(dec_meta.get("height") or mid_bgr.shape[0])
                is_vert = h_eff > w_eff * 1.05
                sw, sh, _, _, _, _ = _init_scan_dims(w_eff, h_eff)
                if stream_mode:
                    orient_fb = preset.default_sub_band if (is_vert or preset.name != "short") else (0.80, 1.00)
                    sub_hint = manual_sub_band if manual_sub_band is not None else orient_fb
                    if is_vert:
                        stream_ignore = [(0.0, 0.14), (0.88, 1.0)]
                    if manual_sub_band is not None:
                        stream_ignore.append(manual_sub_band)
                    elif not is_vert:
                        stream_ignore.append((0.84, 1.0))

            mid_gray = cv2.cvtColor(mid_bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(mid_gray, cv2.CV_64F).var())
            small = cv2.resize(mid_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            gray = cv2.resize(mid_gray, (sw, sh), interpolation=cv2.INTER_AREA)
            dr, wr = _frame_dark_white_ratios(small)
            exp_s, col_s, cmp_s, q_s = compute_frame_quality_metrics(small, gray, dark_ratio=dr, white_ratio=wr)

            raw_indices.append(got_idx)
            raw_times.append(ts)
            raw_sharp.append(sharpness)
            raw_means.append(float(np.mean(gray)))
            raw_stds.append(float(np.std(gray)))
            raw_darks.append(dr)
            raw_whites.append(wr)
            raw_exp.append(exp_s)
            raw_col.append(col_s)
            raw_comp.append(cmp_s)
            raw_qual.append(q_s)
            thumbs.append(_make_thumb_gray(gray))

            if stream_mode:
                hv = compute_block_hsv_hist(small, mask_bands=stream_ignore)
                hists_s.append(hv)
                kept_bgrs.append(small.copy() if (keep_small_bgr and clip_stride > 0 and sample_i % clip_stride == 0) else None)
                motions_s.append(0.0)
                dwells_s.append(0.0)
                bboxes_s.append(None)
                areas_s.append(0.0)

                sy1_h, sy2_h = int(sh * sub_hint[0]), int(sh * sub_hint[1])
                sx1_h, sx2_h = int(sw * 0.06), int(sw * (0.84 if is_vert else 0.94))
                sp = gray[sy1_h:sy2_h, sx1_h:sx2_h]
                if sp.size > 0:
                    cur_edge = (np.abs(cv2.Sobel(sp, cv2.CV_32F, 1, 0, ksize=3)) > 52.0).astype(np.uint8) * 255
                    sub_inks_s.append(float(np.count_nonzero(cur_edge)) / max(1, cur_edge.size))
                    if prev_sub_edge is not None and prev_sub_edge.shape == cur_edge.shape:
                        sub_ediffs_s.append(float(np.mean(cv2.absdiff(prev_sub_edge, cur_edge))) / 255.0)
                    else:
                        sub_ediffs_s.append(0.0)
                    prev_sub_edge = cur_edge
                else:
                    sub_inks_s.append(0.0)
                    sub_ediffs_s.append(0.0)

                if sample_i % probe_stride == 0 and len(sub_probe_grays) < 85:
                    sub_probe_grays.append(gray)
                if preset.trim_platform_outro and not has_range:
                    tail_smalls.append(small)
                    tail_grays.append(gray)
                    tail_times.append(ts)

                win_buf.append((sample_i, ts, gray, hv))
                if len(win_buf) == 3:
                    (_, _, g_p, h_p), (ci, _, g_c, h_c), (_, _, g_n, h_n) = win_buf[0], win_buf[1], win_buf[2]
                    if hist_distance(h_p, h_c) < preset.scene_cut_threshold:
                        cut_next = hist_distance(h_c, h_n) >= preset.scene_cut_threshold
                        d_p = compute_masked_absdiff(g_p, g_c, stream_ignore, allow_affine=(not is_slides), skip_align=is_slides)
                        d_n = compute_masked_absdiff(g_n, g_c, stream_ignore, allow_affine=(not is_slides), skip_align=is_slides) if not cut_next else None
                        ms, dw, bx, ar = _compute_motion_and_dwell(d_p, d_n, sw, sh, sw * sh * preset.min_roi_ratio, is_slides=is_slides)
                        motions_s[ci], dwells_s[ci], bboxes_s[ci], areas_s[ci] = ms, dw, bx, ar
            else:
                raw_grays_d.append(gray)
                raw_smalls_d.append(small)
                kept_bgrs.append(small if keep_small_bgr else None)

        return {
            "meta": dec_meta, "anchors": local_anchors, "sw": sw, "sh": sh, "w": w_eff, "h": h_eff, "is_vert": is_vert,
            "indices": raw_indices, "times": raw_times, "sharp": raw_sharp,
            "means": raw_means, "stds": raw_stds, "darks": raw_darks, "whites": raw_whites,
            "exp": raw_exp, "col": raw_col, "comp": raw_comp, "qual": raw_qual,
            "thumbs": thumbs, "kept_bgrs": kept_bgrs, "stream_mode": stream_mode,
            "hists_s": hists_s, "sub_inks_s": sub_inks_s, "sub_ediffs_s": sub_ediffs_s,
            "motions_s": motions_s, "dwells_s": dwells_s, "bboxes_s": bboxes_s, "areas_s": areas_s,
            "sub_probe_grays": sub_probe_grays, "tail_smalls": list(tail_smalls),
            "tail_grays": list(tail_grays), "tail_times": list(tail_times), "stream_ignore": stream_ignore,
            "raw_grays_d": raw_grays_d, "raw_smalls_d": raw_smalls_d,
        }

    pack = None
    last_err: Optional[Exception] = None
    for backend, smode in skip_modes:
        try:
            # NONKEY 仅解 I 帧，始终用流式低内存以保极限速度与低内存
            cand = _run_decode_pass(backend, smode, stream_mode=(use_streaming or smode == "NONKEY"))
            n_got = len(cand["indices"])
            if n_got == 0:
                continue
            if smode == "NONKEY":
                # 防超大 GOP（例如 30s 才 1 个 I 帧导致章节/镜头丢失）：平均间隔 > 8s 自动回退 NONREF
                min_kf_needed = max(12, int(span_sec / 8.0))
                if n_got < min_kf_needed:
                    log_info(f"      [解码] NONKEY 仅检出 {n_got} 个 I 帧（GOP 偏大），自动切换 NONREF 常规扫描 ...")
                    continue
            pack = cand
            break
        except Exception as exc:
            last_err = exc
            if backend == "pyav":
                continue

    if pack is None or not pack["indices"]:
        raise RuntimeError(f"未能从视频（或指定 --range 区间）中解码出任何帧" + (f": {last_err}" if last_err else ""))

    if anchor_out is not None and pack["anchors"]:
        anchor_out.clear()
        anchor_out.extend(pack["anchors"])

    dec_meta = pack["meta"]
    native_fps = sanitize_fps(dec_meta.get("native_fps", native_fps))
    width = int(pack["w"] or width)
    height = int(pack["h"] or height)
    is_vertical = bool(pack["is_vert"])
    small_w, small_h = int(pack["sw"]), int(pack["sh"])
    stream_mode = bool(pack["stream_mode"])

    raw_indices = pack["indices"]
    raw_times = pack["times"]
    raw_sharp = pack["sharp"]
    raw_means = pack["means"]
    raw_stds = pack["stds"]
    raw_darks = pack["darks"]
    raw_whites = pack["whites"]
    raw_exp = pack["exp"]
    raw_col = pack["col"]
    raw_comp = pack["comp"]
    raw_qual = pack["qual"]
    thumbs = pack["thumbs"]
    kept_bgrs = pack["kept_bgrs"]

    n = len(raw_indices)
    total_frames = int(dec_meta.get("total_frames") or total_frames)
    if total_frames <= 0:
        total_frames = max(raw_indices[-1] + 1, int(round(raw_times[-1] * native_fps)) + 1)
    duration = float(dec_meta.get("duration") or duration or (total_frames / native_fps))
    orig_duration = duration if duration > 0 else raw_times[-1]

    # 0. 自动裁片尾（局部 --range 不裁）
    outro_start_time: Optional[float] = None
    if preset.trim_platform_outro and not has_range:
        cut_pos: Optional[int] = None
        if stream_mode:
            if len(pack["tail_smalls"]) >= 6:
                body_end = max(4, int(n * 0.55))
                cut_t = _detect_tail_outro_streaming(
                    pack["tail_smalls"], pack["tail_grays"], pack["tail_times"],
                    float(np.median(raw_darks[:body_end])), float(np.median(raw_whites[:body_end])),
                    raw_times[-1] - raw_times[0],
                    scene_cut_thresh=max(0.26, preset.scene_cut_threshold - 0.04),
                )
                if cut_t is not None:
                    cp = next((k for k in range(n) if raw_times[k] >= cut_t), n)
                    if 6 <= cp < n:
                        cut_pos = cp
        else:
            cp = detect_platform_outro_cutoff(
                pack["raw_smalls_d"], pack["raw_grays_d"], raw_times,
                scene_cut_thresh=max(0.26, preset.scene_cut_threshold - 0.04),
            )
            if cp is not None and 6 <= cp < n:
                cut_pos = cp

        if cut_pos is not None:
            outro_start_time = float(raw_times[cut_pos])
            common_lists = [
                raw_indices, raw_times, raw_sharp, raw_means, raw_stds, raw_darks, raw_whites,
                raw_exp, raw_col, raw_comp, raw_qual, thumbs, kept_bgrs,
            ]
            extra_lists = (
                [pack["hists_s"], pack["sub_inks_s"], pack["sub_ediffs_s"], pack["motions_s"], pack["dwells_s"], pack["bboxes_s"], pack["areas_s"]]
                if stream_mode
                else [pack["raw_grays_d"], pack["raw_smalls_d"]]
            )
            for lst in common_lists + extra_lists:
                del lst[cut_pos:]
            if anchor_out is not None:
                anchor_out[:] = [a for a in anchor_out if a[1] < outro_start_time]
            n = len(raw_indices)

    # 1. 双阈值模糊检测（局部相对 + 全局防持续甩头坍塌）
    sharp_arr = np.array(raw_sharp, dtype=np.float64)
    std_arr = np.array(raw_stds, dtype=np.float64)
    eff_fps_actual = n / max(0.25, raw_times[-1] - raw_times[0]) if n >= 2 else target_fps
    is_blur, sharp_positions = _detect_blur_flags(sharp_arr, std_arr, sample_fps=min(target_fps, max(0.5, eff_fps_actual)), min_win_r=(3 if stream_mode else 4))

    # 2. 动态字幕带探测
    orient_fb = preset.default_sub_band if (is_vertical or preset.name != "short") else (0.80, 1.00)
    if manual_sub_band is not None:
        sub_band, sub_auto_found = manual_sub_band, False
    elif preset.auto_subtitle_band:
        probe_pool = pack["sub_probe_grays"] if stream_mode else [pack["raw_grays_d"][i] for i in sharp_positions]
        if len(probe_pool) >= (6 if stream_mode else 1):
            sub_band, sub_auto_found = auto_detect_subtitle_band(probe_pool, is_vertical=is_vertical, fallback_band=orient_fb)
        else:
            sub_band, sub_auto_found = orient_fb, False
    else:
        sub_band, sub_auto_found = orient_fb, False

    if stream_mode:
        ignore_bands = pack["stream_ignore"]
        hists = pack["hists_s"]
        hist_diffs, is_cut_sharp, is_soft_sharp, is_soft_full = _compute_cuts_and_soft(
            hists, (), raw_times, sharp_positions, preset.scene_cut_threshold, n,
            raw_means=raw_means, raw_stds=raw_stds,
        )
        metrics = _finalize_scan_metrics(
            raw_indices=raw_indices, raw_times=raw_times, raw_sharp=raw_sharp,
            raw_means=raw_means, raw_stds=raw_stds, raw_darks=raw_darks, raw_whites=raw_whites,
            raw_exp=raw_exp, raw_col=raw_col, raw_comp=raw_comp, raw_qual=raw_qual,
            hists=hists, thumbs=thumbs, local_motions=pack["motions_s"], dwell_changes=pack["dwells_s"],
            motion_bboxes=pack["bboxes_s"], motion_areas=pack["areas_s"],
            sub_inks=pack["sub_inks_s"], sub_ediffs=pack["sub_ediffs_s"],
            sub_edge_maps=None, raw_grays=None, kept_bgrs=kept_bgrs,
            is_blur=is_blur, hist_diffs=hist_diffs, is_soft_full=is_soft_full,
        )
    else:
        raw_grays = pack["raw_grays_d"]
        raw_smalls = pack["raw_smalls_d"]
        ignore_bands = []
        if manual_sub_band is not None or sub_auto_found or (not preset.auto_subtitle_band):
            ignore_bands.append(sub_band)
        if is_vertical:
            ignore_bands.append((0.0, 0.14))
            ignore_bands.append((0.88, 1.0))

        hists = [compute_block_hsv_hist(sm, mask_bands=ignore_bands) for sm in raw_smalls]
        hist_diffs, is_cut_sharp, is_soft_sharp, is_soft_full = _compute_cuts_and_soft(
            hists, raw_grays, raw_times, sharp_positions, preset.scene_cut_threshold, n,
        )
        any_cut_sharp = is_cut_sharp | is_soft_sharp
        m_cnt = len(sharp_positions)

        local_motions = np.zeros(n, dtype=np.float64)
        dwell_changes = np.zeros(n, dtype=np.float64)
        motion_bboxes: List[Optional[Tuple[float, float, float, float]]] = [None] * n
        motion_areas = np.zeros(n, dtype=np.float64)
        target_dt = 0.16
        min_cpx = small_w * small_h * preset.min_roi_ratio

        for k in range(m_cnt):
            ci = sharp_positions[k]
            if any_cut_sharp[k]:
                continue
            t_c = raw_times[ci]
            pk = -1
            for j in range(k - 1, -1, -1):
                if any_cut_sharp[j + 1]:
                    break
                pk = j
                if t_c - raw_times[sharp_positions[j]] >= target_dt:
                    break
            nk = -1
            for j in range(k + 1, m_cnt):
                if any_cut_sharp[j]:
                    break
                nk = j
                if raw_times[sharp_positions[j]] - t_c >= target_dt:
                    break
            d_p = compute_masked_absdiff(raw_grays[sharp_positions[pk]], raw_grays[ci], ignore_bands, allow_affine=(not is_slides), skip_align=is_slides) if pk >= 0 else None
            d_n = compute_masked_absdiff(raw_grays[sharp_positions[nk]], raw_grays[ci], ignore_bands, allow_affine=(not is_slides), skip_align=is_slides) if nk >= 0 else None
            ms, dw, bx, ar = _compute_motion_and_dwell(d_p, d_n, small_w, small_h, min_cpx, is_slides=is_slides)
            local_motions[ci], dwell_changes[ci], motion_bboxes[ci], motion_areas[ci] = ms, dw, bx, ar

        for i in range(n):
            if is_blur[i]:
                li = i - 1
                while li >= 0 and is_blur[li]:
                    li -= 1
                ri = i + 1
                while ri < n and is_blur[ri]:
                    ri += 1
                if li >= 0 and ri < n and hist_diffs[ri] < preset.scene_cut_threshold:
                    local_motions[i] = 0.5 * (local_motions[li] + local_motions[ri])
                elif li >= 0:
                    local_motions[i] = local_motions[li]

        sy1, sy2 = int(small_h * sub_band[0]), int(small_h * sub_band[1])
        sx1, sx2 = int(small_w * 0.06), int(small_w * (0.84 if is_vertical else 0.94))
        sub_inks: List[float] = []
        sub_ediffs: List[float] = []
        sub_ems: List[np.ndarray] = []
        prev_em: Optional[np.ndarray] = None
        for i in range(n):
            sp = raw_grays[i][sy1:sy2, sx1:sx2]
            gx = np.abs(cv2.Sobel(sp, cv2.CV_32F, 1, 0, ksize=3)) if sp.size > 0 else np.zeros((1, 1), dtype=np.float32)
            em = (gx > 52.0).astype(np.uint8) * 255
            sub_inks.append(float(np.count_nonzero(em)) / max(1, em.size))
            sub_ediffs.append(float(np.mean(cv2.absdiff(prev_em, em))) / 255.0 if (prev_em is not None and prev_em.shape == em.shape) else 0.0)
            sub_ems.append(em)
            prev_em = em

        metrics = _finalize_scan_metrics(
            raw_indices=raw_indices, raw_times=raw_times, raw_sharp=raw_sharp,
            raw_means=raw_means, raw_stds=raw_stds, raw_darks=raw_darks, raw_whites=raw_whites,
            raw_exp=raw_exp, raw_col=raw_col, raw_comp=raw_comp, raw_qual=raw_qual,
            hists=hists, thumbs=thumbs, local_motions=local_motions, dwell_changes=dwell_changes,
            motion_bboxes=motion_bboxes, motion_areas=motion_areas,
            sub_inks=sub_inks, sub_ediffs=sub_ediffs,
            sub_edge_maps=sub_ems, raw_grays=raw_grays, kept_bgrs=kept_bgrs,
            is_blur=is_blur, hist_diffs=hist_diffs, is_soft_full=is_soft_full,
        )

    eff_span = float(max(0.0, raw_times[-1] - raw_times[0]))
    video_info = {
        "native_fps": native_fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "is_vertical": is_vertical,
        "duration": orig_duration,
        "content_start": float(raw_times[0]),
        "content_duration": float(raw_times[-1]),
        "effective_span": eff_span,
        "range_sec": [round(r_start, 2), round(r_end if math.isfinite(r_end) else raw_times[-1], 2)] if has_range else None,
        "outro_trimmed_at": outro_start_time,
        "sampled_count": n,
        "blur_count": int(np.sum(is_blur)),
        "hard_cuts_count": int(np.sum(is_cut_sharp)),
        "soft_cuts_count": int(np.sum(is_soft_sharp)),
        "ignore_bands": ignore_bands,
        "streaming_scan": stream_mode,
        "jump_seek_used": bool(dec_meta.get("jump_seek_used", False)),
        "decoder_backend": str(dec_meta.get("decoder_backend", "opencv")),
        "is_vfr_detected": bool(dec_meta.get("is_vfr_detected", False)),
        "effective_sample_fps": round(n / max(0.1, eff_span), 2) if (eff_span > 0.5 and str(dec_meta.get("decoder_backend", "")).endswith("nonkey")) else round(native_fps / max(1, step), 2),
    }
    return metrics, video_info, sub_band, sub_auto_found


# ============================================================================
# 智能 Seek + 顺序抽取器（支持 PyAV 真实 PTS 稀疏回抽 + OpenCV 精确帧号回退）
# ============================================================================

def extract_frames_by_timestamps(video_path: Path, timestamps: Sequence[float]) -> Dict[float, np.ndarray]:
    """基于 PyAV 真实 PTS 快速稀疏回抽高清帧（适合花字/低置信度词微回查与 VFR 长片）。"""
    ordered = sorted({round(max(0.0, float(t)), 3) for t in timestamps})
    if not ordered:
        return {}
    out: Dict[float, np.ndarray] = {}
    if importlib.util.find_spec("av"):
        try:
            import av  # type: ignore
            with av.open(str(video_path)) as container:
                if container.streams.video:
                    vs = container.streams.video[0]
                    vs.thread_type = "AUTO"
                    tb = float(vs.time_base) if vs.time_base else (1.0 / 30.0)
                    for t_req in ordered:
                        try:
                            container.seek(int(max(0.0, t_req - 0.12) * av.time_base), backward=True, any_frame=False)
                        except Exception:
                            pass
                        best_arr: Optional[np.ndarray] = None
                        best_err = 1e9
                        for frame in container.decode(vs):
                            raw_pts = frame.pts if frame.pts is not None else frame.dts
                            if raw_pts is None:
                                continue
                            pts_s = float(raw_pts * tb)
                            err = abs(pts_s - t_req)
                            if err < best_err:
                                best_err = err
                                best_arr = frame.to_ndarray(format="bgr24")
                            if pts_s >= t_req:
                                break
                            if pts_s - t_req > 2.0:
                                break
                        if best_arr is not None:
                            out[t_req] = best_arr
            if len(out) == len(ordered):
                return out
        except Exception:
            pass

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return out
    try:
        nfps = sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
        for t_req in ordered:
            if t_req in out:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t_req * nfps))))
            ok, frm = cap.read()
            if ok and frm is not None and frm.size > 0:
                out[t_req] = frm
    finally:
        cap.release()
    return out


def extract_exact_frames(video_path: Path, needed_indices: Sequence[int]) -> Dict[int, np.ndarray]:
    targets = sorted({int(i) for i in needed_indices if int(i) >= 0})
    if not targets:
        return {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    native_fps = sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
    seek_jump_thresh = max(150, int(round(native_fps * 6.0)))

    result: Dict[int, np.ndarray] = {}
    ptr = 0
    curr = 0
    last_target = targets[-1]

    while curr <= last_target and ptr < len(targets):
        tgt = targets[ptr]
        if tgt - curr >= seek_jump_thresh:
            prev_curr = curr
            safe_pos = max(curr, tgt - 15)
            cap.set(cv2.CAP_PROP_POS_FRAMES, safe_pos)
            actual_raw = cap.get(cv2.CAP_PROP_POS_FRAMES)
            actual = int(round(actual_raw)) if (actual_raw is not None and math.isfinite(actual_raw)) else safe_pos
            if actual > tgt:
                retry_pos = max(prev_curr, tgt - 90)
                cap.set(cv2.CAP_PROP_POS_FRAMES, retry_pos)
                retry_raw = cap.get(cv2.CAP_PROP_POS_FRAMES)
                actual = int(round(retry_raw)) if (retry_raw is not None and math.isfinite(retry_raw)) else retry_pos
                if actual > tgt:
                    cap.release()
                    cap = cv2.VideoCapture(str(video_path))
                    if not cap.isOpened():
                        return result
                    actual = 0
            curr = max(0, actual)
        while curr < tgt:
            if not cap.grab():
                cap.release()
                return result
            curr += 1
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        result[curr] = frame
        curr += 1
        ptr += 1

    cap.release()
    return result


# ----------------------------------------------------------------------------
# [vd_core.subtitles_ocr]  (source: src/vd_core/subtitles_ocr.py)
# ----------------------------------------------------------------------------
# ============================================================================
# 第二阶段：多通道字幕提取（外挂 -> 内封软字幕 -> 硬字幕 OCR -> 本地 ASR）
# ============================================================================

def normalize_sub_text(text: str) -> str:
    return re.sub(r"[\s，。！？、,.!?:：;；“”\"'‘’（）()\[\]【】·~—\-_|/\\]+", "", text).lower()


def clean_ocr_text(text: str) -> str:
    t = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text or "")
    t = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[0-9A-Za-z，。！？、：；])", "", t)
    t = re.sub(r"(?<=[0-9A-Za-z，。！？、：；])\s+(?=[\u4e00-\u9fff])", "", t)
    # 剥离偶尔并入字幕带右下角的抖音/快手号水印尾巴
    t = re.sub(r"(?:^|\s)[抖音快手]{2}号[:：]?\s*[A-Za-z0-9_.\-]+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def score_ocr_candidate(text: str, conf: Optional[float] = None) -> float:
    t = clean_ocr_text(text)
    if not t:
        return -1.0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    alnum = len(re.findall(r"[A-Za-z0-9]", t))
    noise = len(re.findall(r"[^\u4e00-\u9fffA-Za-z0-9，。！？、,.!?:：;；“”\"'（）()【】%℃·\- ]", t))
    if cjk == 0 and alnum < 3:
        return 0.0
    base = cjk * 2.2 + alnum * 0.9 - noise * 2.5
    if conf is not None:
        c_clamped = max(0.0, min(1.0, float(conf)))
        weight = max(0.20, min(1.25, 0.35 + 0.95 * (c_clamped ** 1.6)))
        return base * weight
    return base


def is_platform_noise_text(text: str) -> bool:
    norm = normalize_sub_text(text)
    if not norm:
        return True
    if re.fullmatch(r"[一丨丶丿乙亅十卜厂二三]+", norm):
        return True
    for pat in PLATFORM_NOISE_PATTERNS:
        if re.search(pat, norm, flags=re.IGNORECASE) and len(norm) <= 18:
            return True
    return False


def annotate_cues(cues: List[SubtitleCue], query_terms: Sequence[str] = ()) -> List[SubtitleCue]:
    for c in cues:
        low = c.text.lower()
        c.matched_keywords = [kw for kw in HIGHLIGHT_KEYWORDS if kw in low]
        c.query_hits = [qt for qt in query_terms if qt in low]
        c.is_highlight = bool(c.matched_keywords or c.query_hits)
    return cues


def merge_duplicate_cues(cues: Sequence[SubtitleCue], sim_threshold: float = 0.78) -> List[SubtitleCue]:
    merged: List[SubtitleCue] = []
    for cue in cues:
        txt = clean_ocr_text(cue.text)
        norm_curr = normalize_sub_text(txt)
        if len(norm_curr) < 2 or is_platform_noise_text(txt):
            continue
        if merged:
            prev = merged[-1]
            norm_prev = normalize_sub_text(prev.text)
            sim = difflib.SequenceMatcher(None, norm_prev, norm_curr).ratio()
            is_substr = (len(norm_curr) >= 4 and norm_curr in norm_prev) or (
                len(norm_prev) >= 4 and norm_prev in norm_curr
            )
            gap = cue.start - prev.end
            # 相邻极近（<=0.8s）的短句放宽模糊阈值，避免硬字幕单帧错字连出多条重复句
            eff_thresh = min(sim_threshold, 0.66) if (gap <= 0.8 and max(len(norm_prev), len(norm_curr)) <= 16) else sim_threshold
            if gap <= 1.2 and (sim >= eff_thresh or is_substr):
                prev.end = max(prev.end, cue.end)
                if score_ocr_candidate(txt) > score_ocr_candidate(prev.text):
                    prev.text = txt
                if cue.low_conf_words:
                    combined_lw = list(prev.low_conf_words) + list(cue.low_conf_words)
                    combined_lw.sort(key=lambda x: x[3])
                    prev.low_conf_words = combined_lw[:6]
                continue
        merged.append(
            SubtitleCue(
                start=cue.start,
                end=cue.end,
                text=txt,
                low_conf_words=list(cue.low_conf_words),
                raw_text=cue.raw_text,
                corrected_from=list(cue.corrected_from),
                bm25_score=cue.bm25_score,
            )
        )
    return annotate_cues(merged)


def parse_srt_or_vtt(content: str) -> List[SubtitleCue]:
    content = content.replace("\ufeff", "").replace("\r\n", "\n")
    time_pat = re.compile(
        r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})"
    )
    tag_pat = re.compile(r"<[^>]+>|\{\\[^}]+\}")
    cues: List[SubtitleCue] = []
    for blk in re.split(r"\n\s*\n", content.strip()):
        lines = [ln.strip() for ln in blk.split("\n") if ln.strip()]
        m, t_idx = None, -1
        for i, ln in enumerate(lines):
            m = time_pat.search(ln)
            if m:
                t_idx = i
                break
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = m.groups()
        start = int(h1 or 0) * 3600 + int(m1) * 60 + int(s1) + int(ms1) / 1000.0
        end = int(h2 or 0) * 3600 + int(m2) * 60 + int(s2) + int(ms2) / 1000.0
        txt = " ".join([tag_pat.sub("", ln).strip() for ln in lines[t_idx + 1:]]).strip()
        if txt:
            cues.append(SubtitleCue(start=start, end=end, text=txt))
    return merge_duplicate_cues(cues)


def parse_ass(content: str) -> List[SubtitleCue]:
    tag_pat = re.compile(r"\{\\[^}]*\}")
    cues: List[SubtitleCue] = []
    for line in content.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line[len("Dialogue:"):].split(",", 9)
        if len(parts) < 10:
            continue
        try:
            sh, sm, ss = parts[1].strip().split(":")
            eh, em, es = parts[2].strip().split(":")
            start = int(sh) * 3600 + int(sm) * 60 + float(ss)
            end = int(eh) * 3600 + int(em) * 60 + float(es)
        except ValueError:
            continue
        txt = tag_pat.sub("", parts[9].strip()).replace("\\N", " ").replace("\\n", " ").strip()
        if txt:
            cues.append(SubtitleCue(start=start, end=end, text=txt))
    cues.sort(key=lambda c: c.start)
    return merge_duplicate_cues(cues)


def try_sidecar_subtitles(video_path: Path) -> Tuple[List[SubtitleCue], str]:
    stem, parent = video_path.stem, video_path.parent
    escaped_stem = glob.escape(stem)
    for ext in (".srt", ".vtt", ".ass", ".ssa"):
        cand = parent / f"{stem}{ext}"
        if not cand.exists():
            matches = sorted(parent.glob(f"{escaped_stem}.*{ext}"))
            cand = matches[0] if matches else cand
        if cand.exists():
            for enc in ("utf-8", "utf-8-sig", "gb18030", "utf-16"):
                try:
                    raw = cand.read_text(encoding=enc)
                    cues = parse_ass(raw) if ext in (".ass", ".ssa") else parse_srt_or_vtt(raw)
                    if cues:
                        return cues, f"外挂字幕 ({cand.name})"
                    break
                except UnicodeDecodeError:
                    continue
    return [], ""


def try_embedded_soft_subtitles(video_path: Path, scratch_dir: Optional[Path] = None) -> Tuple[List[SubtitleCue], str]:
    ffmpeg, ffprobe = find_cli_binary("ffmpeg"), find_cli_binary("ffprobe")
    if not ffmpeg or not ffprobe:
        return [], ""
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "s", "-show_entries", "stream=index", "-of", "json", str(video_path)],
            capture_output=True, text=True, encoding="utf-8", timeout=15,
        )
        if not (json.loads(proc.stdout or "{}").get("streams") or []):
            return [], ""
        with tempfile.TemporaryDirectory(dir=str(scratch_dir or video_path.parent), prefix=".sub_tmp_") as tmpdir:
            out_srt = Path(tmpdir) / "extracted.srt"
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(video_path), "-map", "0:s:0", str(out_srt)],
                capture_output=True, timeout=30, check=True,
            )
            if out_srt.exists():
                cues = parse_srt_or_vtt(out_srt.read_text(encoding="utf-8", errors="ignore"))
                if cues:
                    return cues, "内封软字幕轨 (ffmpeg)"
    except Exception:
        pass
    return [], ""


def _get_rapidocr_engine(device: str = "auto") -> object:
    """获取缓存的 RapidOCR 实例；若 onnxruntime 支持 CUDA/DirectML 且未指定 cpu，则自动启用 GPU。"""
    from rapidocr_onnxruntime import RapidOCR  # type: ignore
    key = "cpu" if device == "cpu" else "auto"
    if key in _RAPIDOCR_ENGINE_CACHE:
        return _RAPIDOCR_ENGINE_CACHE[key]
    if key != "cpu":
        _register_nvidia_dll_dirs()
        try:
            import onnxruntime as ort  # type: ignore
            provs = set(ort.get_available_providers())
            if "CUDAExecutionProvider" in provs:
                eng = RapidOCR(det_use_cuda=True, cls_use_cuda=True, rec_use_cuda=True)
                _RAPIDOCR_ENGINE_CACHE[key] = eng
                return eng
            if "DmlExecutionProvider" in provs:
                eng = RapidOCR(det_use_dml=True, cls_use_dml=True, rec_use_dml=True)
                _RAPIDOCR_ENGINE_CACHE[key] = eng
                return eng
        except Exception:
            pass
    eng = RapidOCR()
    _RAPIDOCR_ENGINE_CACHE[key] = eng
    return eng


def _unpack_ocr_token(tok: Tuple) -> Tuple[str, float, float, float]:
    """统一解包 OCR 词块元组，向后兼容 (text, cx) / (text, cx, cy) / (text, cx, cy, conf)。"""
    n = len(tok)
    txt = str(tok[0])
    cx = float(tok[1]) if n >= 2 else 0.5
    cy = float(tok[2]) if n >= 3 else 0.5
    conf = float(tok[3]) if n >= 4 else 0.85
    return txt, cx, cy, conf


def suppress_static_edge_tokens(
    window_token_lists: Sequence[Sequence[Tuple]],
    min_windows: int = 5,
    min_ratio: float = 0.35,
) -> List[List[str]]:
    """
    无硬编码坐标/平台名的「高频常驻边缘词块 + 2D 空间角落 Box 聚类抑制」：
    1. 文本相似聚类：统计跨时间窗在左右边缘（cx < 0.28 或 cx > 0.72）反复出现且文本相似的短词块；
    2. 空间角落 Box 聚类：当携带 (cx, cy, conf) 时，若极角区（cx < 0.16 或 cx > 0.84）同一物理位置
       在 >=45% 窗口反复出现低中置信度短词（如半透明水印每帧被 OCR 错认成不同乱码），自动剔除；
    动态水印或低频正常字幕词块不做误删。
    """
    n_win = len(window_token_lists)
    if n_win < min_windows:
        return [[_unpack_ocr_token(tok)[0] for tok in toks] for toks in window_token_lists]

    has_2d_coords = any(len(tok) >= 3 for toks in window_token_lists for tok in toks)

    # 1) 文本相似度聚类
    clusters: List[Tuple[str, str, set[int]]] = []  # (side, rep_norm, win_ids)
    # 2) 极角 2D 空间 Box 聚类: [side, sum_cx, sum_cy, sum_conf, count, win_ids]
    box_clusters: List[List[object]] = []
    for wi, toks in enumerate(window_token_lists):
        for raw_tok in toks:
            txt, cx, cy, conf = _unpack_ocr_token(raw_tok)
            if 0.28 <= cx <= 0.72:
                continue
            side = "L" if cx < 0.28 else "R"
            norm = normalize_sub_text(txt)
            if not (1 <= len(norm) <= 14):
                continue
            matched_ci = -1
            for ci, (c_side, c_rep, _) in enumerate(clusters):
                if c_side != side:
                    continue
                if norm == c_rep or (len(norm) >= 2 and len(c_rep) >= 2 and (norm in c_rep or c_rep in norm)):
                    matched_ci = ci
                    break
                if max(len(norm), len(c_rep)) >= 2:
                    if difflib.SequenceMatcher(None, norm, c_rep).ratio() >= 0.62:
                        matched_ci = ci
                        break
            if matched_ci >= 0:
                clusters[matched_ci][2].add(wi)
            else:
                clusters.append((side, norm, {wi}))

            if has_2d_coords and (cx < 0.16 or cx > 0.84) and len(norm) <= 10:
                matched_bi = -1
                for bi, bc in enumerate(box_clusters):
                    if bc[0] != side:
                        continue
                    cnt_b = int(bc[4])  # type: ignore[arg-type]
                    mcx = float(bc[1]) / cnt_b  # type: ignore[arg-type]
                    mcy = float(bc[2]) / cnt_b  # type: ignore[arg-type]
                    if abs(cx - mcx) <= 0.06 and abs(cy - mcy) <= 0.16:
                        matched_bi = bi
                        break
                if matched_bi >= 0:
                    bc = box_clusters[matched_bi]
                    bc[1] = float(bc[1]) + cx  # type: ignore[arg-type]
                    bc[2] = float(bc[2]) + cy  # type: ignore[arg-type]
                    bc[3] = float(bc[3]) + conf  # type: ignore[arg-type]
                    bc[4] = int(bc[4]) + 1  # type: ignore[arg-type]
                    bc[5].add(wi)  # type: ignore[attr-defined]
                else:
                    box_clusters.append([side, cx, cy, conf, 1, {wi}])

    min_hits = max(4, int(math.ceil(n_win * min_ratio)))
    static_reps: List[Tuple[str, str]] = [
        (side, rep) for side, rep, wids in clusters if len(wids) >= min_hits
    ]
    min_box_hits = max(4, int(math.ceil(n_win * max(0.45, min_ratio))))
    static_boxes: List[Tuple[str, float, float]] = []
    for bc in box_clusters:
        wids = bc[5]  # type: ignore[assignment]
        cnt_b = int(bc[4])  # type: ignore[arg-type]
        mean_conf = float(bc[3]) / max(1, cnt_b)  # type: ignore[arg-type]
        if len(wids) >= min_box_hits and mean_conf < 0.88:  # type: ignore[arg-type]
            static_boxes.append((str(bc[0]), float(bc[1]) / cnt_b, float(bc[2]) / cnt_b))  # type: ignore[arg-type]

    if not static_reps and not static_boxes:
        return [[_unpack_ocr_token(tok)[0] for tok in toks] for toks in window_token_lists]

    def _is_static_edge(txt: str, cx: float, cy: float) -> bool:
        if 0.28 <= cx <= 0.72:
            return False
        side = "L" if cx < 0.28 else "R"
        norm = normalize_sub_text(txt)
        if not (1 <= len(norm) <= 16):
            return False
        for s_side, s_rep in static_reps:
            if s_side != side:
                continue
            if norm == s_rep:
                return True
            if len(norm) >= 2 and len(s_rep) >= 2 and (norm in s_rep or s_rep in norm):
                return True
            if difflib.SequenceMatcher(None, norm, s_rep).ratio() >= 0.62:
                return True
        if has_2d_coords and (cx < 0.16 or cx > 0.84) and len(norm) <= 12:
            for b_side, bcx, bcy in static_boxes:
                if b_side == side and abs(cx - bcx) <= 0.065 and abs(cy - bcy) <= 0.18:
                    return True
        return False

    cleaned: List[List[str]] = []
    for toks in window_token_lists:
        kept: List[str] = []
        for raw_tok in toks:
            txt, cx, cy, _ = _unpack_ocr_token(raw_tok)
            if not _is_static_edge(txt, cx, cy):
                kept.append(txt)
        cleaned.append(kept)
    return cleaned


def _parse_rapidocr_result(
    res: object,
    img_w: float,
    img_h: float,
    min_conf: float = 0.58,
) -> List[Tuple[str, float, float, float]]:
    """解析 RapidOCR 单帧结果，返回按从左到右排序的 [(text, cx_norm, cy_norm, rec_score), ...]。"""
    if not res:
        return []
    parsed: List[Tuple[float, str, float, float]] = []
    for item in res:  # type: ignore[attr-defined]
        conf = float(item[2])
        if conf < min_conf:
            continue
        txt = str(item[1] or "").strip()
        if not txt:
            continue
        # 过滤极短且置信度偏低的背景纹理幻觉词
        norm_len = len(normalize_sub_text(txt))
        if norm_len <= 1 and conf < 0.72:
            continue
        box = item[0]
        try:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            cx_norm = max(0.0, min(1.0, (sum(xs) / max(1, len(xs))) / max(1.0, img_w)))
            cy_norm = max(0.0, min(1.0, (sum(ys) / max(1, len(ys))) / max(1.0, img_h)))
        except Exception:
            cx_norm, cy_norm = 0.5, 0.5
        parsed.append((cx_norm, txt, cy_norm, conf))
    parsed.sort(key=lambda x: x[0])
    return [(t, cx, cy, cf) for cx, t, cy, cf in parsed]


def batch_ocr_arrays_with_boxes(
    images_bgr: Sequence[np.ndarray],
    lang_tag: str = "zh-Hans-CN",
    device: str = "auto",
    scratch_dir: Optional[Path] = None,
) -> Tuple[List[List[Tuple[str, float, float, float]]], str]:
    """
    零落盘批量 OCR：直接向 RapidOCR 喂内存 BGR ndarray，消灭临时 PNG 编码写盘与读盘开销。
    仅在 RapidOCR 不可用或异常时才惰性落盘回退 Windows 原生 OCR。
    返回 [(text, cx_norm, cy_norm, rec_score), ...] 列表。
    """
    if not images_bgr:
        return [], "none"

    try:
        engine = _get_rapidocr_engine(device=device)
        all_tokens: List[List[Tuple[str, float, float, float]]] = []
        for arr in images_bgr:
            if arr is None or arr.size == 0:
                all_tokens.append([])
                continue
            ih, iw = float(arr.shape[0]), float(arr.shape[1])
            res, _ = engine(arr)  # type: ignore[operator]
            all_tokens.append(_parse_rapidocr_result(res, iw, ih))
        return all_tokens, "RapidOCR"
    except ImportError:
        pass
    except Exception as exc:
        log_info(f"      [OCR] RapidOCR 执行异常，回退系统 OCR: {exc}")

    # 惰性落盘回退 Windows 原生 OCR
    tmp_parent = str(scratch_dir) if scratch_dir is not None else None
    with tempfile.TemporaryDirectory(dir=tmp_parent, prefix=".ocr_tmp_") as tmpdir:
        tmp_path = Path(tmpdir)
        crop_paths: List[Path] = []
        for i, arr in enumerate(images_bgr):
            cp = tmp_path / f"ocr_{i:04d}.png"
            imwrite_unicode(cp, arr)
            crop_paths.append(cp)
        texts, eng = _batch_ocr_windows_native(crop_paths, lang_tag=lang_tag)
    return [[(t, 0.5, 0.5, 0.80)] if t else [] for t in texts], eng


def batch_ocr_images_with_boxes(
    crop_paths: Sequence[Path],
    lang_tag: str = "zh-Hans-CN",
    device: str = "auto",
) -> Tuple[List[List[Tuple[str, float]]], str]:
    """批量 OCR（文件路径兼容接口），返回每张图的 [(text, cx_norm), ...] 词块列表。"""
    if not crop_paths:
        return [], "none"

    try:
        engine = _get_rapidocr_engine(device=device)
        all_tokens: List[List[Tuple[str, float]]] = []
        for p in crop_paths:
            img_arr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_arr is None or img_arr.size == 0:
                res, _ = engine(str(p))  # type: ignore[operator]
                toks4 = _parse_rapidocr_result(res, 1.0, 1.0)
            else:
                ih, iw = float(img_arr.shape[0]), float(img_arr.shape[1])
                res, _ = engine(img_arr)  # type: ignore[operator]
                toks4 = _parse_rapidocr_result(res, iw, ih)
            all_tokens.append([(t, cx) for t, cx, _, _ in toks4])
        return all_tokens, "RapidOCR"
    except ImportError:
        pass
    except Exception as exc:
        log_info(f"      [OCR] RapidOCR 执行异常，回退系统 OCR: {exc}")

    texts, eng = _batch_ocr_windows_native(crop_paths, lang_tag=lang_tag)
    return [[(t, 0.5)] if t else [] for t in texts], eng


def batch_ocr_images(
    crop_paths: Sequence[Path],
    lang_tag: str = "zh-Hans-CN",
    device: str = "auto",
) -> Tuple[List[str], str]:
    if not crop_paths:
        return [], "none"
    tok_lists, eng = batch_ocr_images_with_boxes(crop_paths, lang_tag=lang_tag, device=device)
    return [clean_ocr_text(" ".join(t for t, _ in toks)) for toks in tok_lists], eng


def _batch_ocr_windows_native(crop_paths: Sequence[Path], lang_tag: str = "zh-Hans-CN") -> Tuple[List[str], str]:
    if os.name == "nt":
        manifest_dir = crop_paths[0].parent
        list_file = manifest_dir / "ocr_inputs.json"
        out_file = manifest_dir / "ocr_outputs.json"
        list_file.write_text(json.dumps([str(p) for p in crop_paths], ensure_ascii=False), encoding="utf-8")

        ps_script = rf"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language,Windows.Foundation,ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}})[0]

function Await($WinRtTask, $ResultType) {{
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}}

$lang = New-Object Windows.Globalization.Language('{lang_tag}')
if (-not [Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($lang)) {{
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}} else {{
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
}}

if ($null -eq $engine) {{
    '[]' | Set-Content -LiteralPath '{str(out_file).replace("'", "''")}' -Encoding UTF8
    exit 0
}}

$paths = Get-Content -LiteralPath '{str(list_file).replace("'", "''")}' -Raw -Encoding UTF8 | ConvertFrom-Json
$results = New-Object System.Collections.Generic.List[string]

foreach ($p in $paths) {{
    $fs = [System.IO.File]::OpenRead($p)
    try {{
        $winrtStream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($winrtStream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $ocrRes = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    }} finally {{
        $fs.Dispose()
    }}
    $results.Add($ocrRes.Text)
}}

ConvertTo-Json -InputObject @($results) -Compress | Set-Content -LiteralPath '{str(out_file).replace("'", "''")}' -Encoding UTF8
"""
        ps_file = manifest_dir / "run_win_ocr.ps1"
        ps_file.write_text(ps_script, encoding="utf-8-sig")
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file)],
                capture_output=True, timeout=180, check=True,
            )
            if out_file.exists():
                raw_json = json.loads(out_file.read_text(encoding="utf-8-sig"))
                if isinstance(raw_json, str):
                    raw_json = [raw_json]
                if len(raw_json) == len(crop_paths):
                    return [clean_ocr_text(t or "") for t in raw_json], "Windows 原生 OCR"
                if not raw_json:
                    log_info("      [OCR] Windows 原生 OCR 未检测到可用语言包，已自动跳过硬字幕识别。")
                    return ["" for _ in crop_paths], "Windows 原生 OCR (无可用语言包)"
        except Exception as exc:
            log_info(f"      [OCR] Windows 原生 OCR 执行异常，已降级跳过: {exc}")
            return ["" for _ in crop_paths], "Windows 原生 OCR (已跳过)"

    return ["" for _ in crop_paths], "none"


def prepare_subtitle_variants(
    crops: Sequence[np.ndarray],
    include_binary_variants: bool = False,
) -> List[np.ndarray]:
    """
    v4.2 字幕 OCR 预处理：
    - 彻底废除跨帧像素级 np.median（动态背景/换句时撕裂笔画）；改选单帧最清晰原图直喂。
    - 默认 include_binary_variants=False 仅输出 1 张适度缩放 + 柔和留白的原彩 BGR 图，
      避免 HSV 硬阈值二值化把半透明水印/高光噪点抠进文本区，同时 CPU OCR 耗时直降 2~3×。
    - 仅在回退 Windows 原生 OCR 或显式调用时生成可选增强变体。
    """
    if len(crops) == 1:
        base = crops[0]
    else:
        base = max(
            crops,
            key=lambda c: float(cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            if (c is not None and c.size > 0)
            else -1.0,
        )

    h0, w0 = base.shape[:2]
    # RapidOCR (DBNet) 对超扁长条 (w/h > 3.5) 存在感受野坍塌与跨框粘连：
    # 1) 将宽度收敛到 <= 720px（过矮 360p 条适度放大保字高）；
    # 2) 上下补柔和暗边留白使画布纵横比 <= 2.8:1，兼顾 CPU 速度与检测召回/分离精度。
    max_w = 720.0
    if w0 > max_w:
        scale = max_w / float(w0)
    elif h0 < 56:
        scale = min(max_w / max(1.0, float(w0)), 112.0 / max(1.0, float(h0)))
    else:
        scale = 1.0

    def scale_pad(img: np.ndarray, border_val: Tuple[int, int, int]) -> np.ndarray:
        if abs(scale - 1.0) > 0.03:
            nw = max(32, int(round(img.shape[1] * scale)))
            nh = max(24, int(round(img.shape[0] * scale)))
            interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            resized = cv2.resize(img, (nw, nh), interpolation=interp)
        else:
            resized = img
        rh, rw = resized.shape[:2]
        min_canvas_h = max(rh + 32, min(320, int(round(rw / 2.65)))) if not include_binary_variants else (rh + 32)
        pad_y = max(16, (min_canvas_h - rh) // 2)
        return cv2.copyMakeBorder(resized, pad_y, pad_y, 18, 18, cv2.BORDER_CONSTANT, value=border_val)

    variants = [scale_pad(base, (24, 24, 24))]
    if not include_binary_variants:
        return variants

    hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_white = (v_ch >= 185) & (s_ch <= 95)
    is_yellow = (h_ch >= 14) & (h_ch <= 42) & (s_ch >= 85) & (v_ch >= 185)
    is_cyan = (h_ch >= 78) & (h_ch <= 105) & (s_ch >= 75) & (v_ch >= 185)
    bright_mask = (is_white | is_yellow | is_cyan).astype(np.uint8) * 255
    dark_mask = (v_ch <= 110).astype(np.uint8) * 255
    near_dark = cv2.dilate(dark_mask, _KERNEL_DILATE_11)
    text_region = cv2.dilate(cv2.bitwise_and(bright_mask, near_dark), _KERNEL_DILATE_3)
    ink_ratio = float(np.count_nonzero(text_region)) / max(1, text_region.size)
    if 0.008 <= ink_ratio <= 0.42:
        val_f = v_ch.astype(np.float32)
        soft_inv = np.clip((248.0 - val_f) * 1.55, 0.0, 255.0).astype(np.uint8)
        doc = np.where(text_region > 0, soft_inv, 255).astype(np.uint8)
        variants.append(scale_pad(cv2.cvtColor(doc, cv2.COLOR_GRAY2BGR), (255, 255, 255)))

    pure_white_bg = float(np.mean((v_ch >= 225) & (s_ch <= 35)))
    dark_stroke_ratio = float(np.mean(v_ch <= 95))
    if pure_white_bg >= 0.32 and 0.006 <= dark_stroke_ratio <= 0.18:
        stroke_bin = (v_ch <= 105).astype(np.uint8) * 255
        stroke_closed = cv2.morphologyEx(stroke_bin, cv2.MORPH_CLOSE, _KERNEL_OPEN_3)
        white_doc = cv2.bitwise_not(stroke_closed)
        variants.append(scale_pad(cv2.cvtColor(white_doc, cv2.COLOR_GRAY2BGR), (255, 255, 255)))
    return variants


def should_augment_ocr_with_asr(
    ocr_cues: Sequence[SubtitleCue],
    audio: AudioAnalysis,
    effective_span: float,
) -> bool:
    """
    判断在 --asr auto 模式下，硬字幕 OCR 结果是否覆盖严重残缺、值得用本地 ASR 补全协同。
    """
    if not audio.has_audio:
        return False
    if not ocr_cues:
        return True
    if effective_span < 15.0 or audio.active_ratio < 0.42:
        return False
    covered_dur = sum(max(0.0, c.end - c.start) for c in ocr_cues)
    cov_ratio = covered_dur / max(1.0, effective_span)
    total_chars = sum(len(normalize_sub_text(c.text)) for c in ocr_cues)
    chars_per_10s = total_chars / max(1.0, effective_span / 10.0)
    return (cov_ratio < 0.28) or (chars_per_10s < 20.0)


def extract_hard_subs_and_title(
    video_path: Path,
    metrics: Sequence[FrameMetric],
    video_info: dict,
    sub_band: Tuple[float, float],
    preset: PresetConfig,
    need_hard_subs: bool,
    ocr_lang: str = "zh-Hans-CN",
    scratch_dir: Optional[Path] = None,
    sub_band_strict: bool = True,
    device: str = "auto",
) -> Tuple[List[SubtitleCue], str, str]:
    sharp_metrics = [m for m in metrics if not m.is_blur] or list(metrics)
    is_vertical = bool(video_info.get("is_vertical"))
    eff_span = float(
        video_info.get("effective_span")
        or (sharp_metrics[-1].timestamp - sharp_metrics[0].timestamp if len(sharp_metrics) >= 2 else 0.0)
    )
    max_ocr_wins = compute_dynamic_ocr_max_windows(eff_span)

    sub_windows: List[Tuple[float, float, List[int]]] = []
    if need_hard_subs and sharp_metrics:
        ink_ratios = [
            (
                float(np.count_nonzero(m.sub_edge_map)) / max(1, m.sub_edge_map.size)
                if m.sub_edge_map is not None
                else float(m.sub_ink_ratio)
            )
            for m in sharp_metrics
        ]
        ink_thresh = 0.012 if (sub_band_strict or not is_vertical) else 0.018
        has_ink = [r >= ink_thresh for r in ink_ratios]
        sample_dt = max(0.08, (sharp_metrics[-1].timestamp - sharp_metrics[0].timestamp) / max(1, len(sharp_metrics) - 1))

        i, m_len = 0, len(sharp_metrics)
        while i < m_len:
            if not has_ink[i]:
                i += 1
                continue
            j = i
            while j + 1 < m_len and has_ink[j + 1]:
                e_a, e_b = sharp_metrics[j].sub_edge_map, sharp_metrics[j + 1].sub_edge_map
                if e_a is not None and e_b is not None:
                    ediff = float(np.mean(cv2.absdiff(e_a, e_b))) / 255.0
                else:
                    ediff = float(sharp_metrics[j + 1].sub_edge_diff)
                cut_with_text_change = (
                    sharp_metrics[j + 1].hist_diff >= preset.scene_cut_threshold and ediff >= 0.032
                )
                if ediff >= 0.055 or cut_with_text_change or (sharp_metrics[j + 1].timestamp - sharp_metrics[i].timestamp >= 2.2):
                    break
                j += 1
            win_slice = sharp_metrics[i:j + 1]
            win_st = win_slice[0].timestamp
            win_et = win_slice[-1].timestamp + sample_dt
            # 前置过滤 <0.25s 的瞬态运动碎窗，避免送入 OCR 空转
            if (win_et - win_st) >= 0.25:
                # 仅选窗口内最清晰单帧（避开跨帧 median 撕裂笔画，解码量直接降 3×）
                best_m = max(win_slice, key=lambda x: x.sharpness)
                sub_windows.append((win_st, win_et, [best_m.frame_idx]))
            i = j + 1

    # v4.2 无条件首轮内存微探针短路（不再被 sub_band_strict 误报一票否决）：
    # 窗口数 > 6 时先均匀探针 4~5 窗，命中有效字幕再全量提取，无字幕视频立省 85%+ OCR 耗时
    full_sub_windows = list(sub_windows)
    probe_mode = len(full_sub_windows) > 6
    if probe_mode:
        n_probe = 5 if sub_band_strict else 6
        lo_p = max(0, int(round((len(full_sub_windows) - 1) * 0.06)))
        hi_p = min(len(full_sub_windows) - 1, int(round((len(full_sub_windows) - 1) * 0.94)))
        if hi_p <= lo_p:
            lo_p, hi_p = 0, len(full_sub_windows) - 1
        probe_pos = sorted({int(x) for x in np.linspace(lo_p, hi_p, n_probe, dtype=int)})
        first_windows = [full_sub_windows[pi] for pi in probe_pos]
    else:
        probe_pos = []
        if len(full_sub_windows) > max_ocr_wins:
            keep_pos = sorted({int(x) for x in np.linspace(0, len(full_sub_windows) - 1, max_ocr_wins, dtype=int)})
            first_windows = [full_sub_windows[ki] for ki in keep_pos]
        else:
            first_windows = full_sub_windows

    title_indices: List[int] = []
    if preset.extract_top_title and is_vertical and len(sharp_metrics) >= 3:
        for frac in (0.15, 0.50, 0.85):
            title_indices.append(sharp_metrics[int(frac * (len(sharp_metrics) - 1))].frame_idx)

    needed = list(title_indices)
    for _, _, idxs in first_windows:
        needed.extend(idxs)
    if not needed:
        return [], "", ""

    w_full, h_full = video_info["width"], video_info["height"]
    # 放宽横屏左右裁切（不硬砍角标区，改由跨窗文本+2D 空间角落 Box 聚类抑制静态水印）
    sx1 = int(w_full * 0.04)
    sx2 = int(w_full * (0.86 if is_vertical else 0.96))
    sy1, sy2 = int(h_full * sub_band[0]), int(h_full * sub_band[1])
    # RapidOCR 原图直喂精度最高；仅在未装 RapidOCR 将回退 Windows 原生 OCR 时启用二值增强变体
    use_binary_variants = not bool(importlib.util.find_spec("rapidocr_onnxruntime"))

    def _mean_conf(toks: Sequence[Tuple[str, float, float, float]]) -> float:
        if not toks:
            return 0.0
        w_sum = sum(max(1, len(normalize_sub_text(t))) for t, _, _, _ in toks)
        return sum(max(1, len(normalize_sub_text(t))) * cf for t, _, _, cf in toks) / max(1, w_sum)

    def _run_window_ocr(
        win_list: Sequence[Tuple[float, float, List[int]]],
        fmap: Dict[int, np.ndarray],
        extra_title_idxs: Sequence[int] = (),
    ) -> Tuple[List[Tuple[float, float, List[Tuple[str, float, float, float]]]], List[str], str]:
        img_arrays: List[np.ndarray] = []
        sub_variant_slices: List[Tuple[float, float, int, int]] = []
        for st, et, idxs in win_list:
            crops = [fmap[fi][sy1:sy2, sx1:sx2] for fi in idxs if fi in fmap and fmap[fi][sy1:sy2, sx1:sx2].size > 0]
            if not crops:
                continue
            p_start = len(img_arrays)
            for var_img in prepare_subtitle_variants(crops, include_binary_variants=use_binary_variants):
                img_arrays.append(var_img)
            sub_variant_slices.append((st, et, p_start, len(img_arrays)))

        title_variant_slices: List[Tuple[int, int]] = []
        if extra_title_idxs:
            ty1, ty2 = int(h_full * preset.top_title_band[0]), int(h_full * preset.top_title_band[1])
            for fi in extra_title_idxs:
                frm = fmap.get(fi)
                if frm is None:
                    continue
                tc = frm[ty1:ty2, int(w_full * 0.04):int(w_full * 0.96)]
                if tc.size == 0:
                    continue
                t_start = len(img_arrays)
                for var_img in prepare_subtitle_variants([tc], include_binary_variants=use_binary_variants):
                    img_arrays.append(var_img)
                title_variant_slices.append((t_start, len(img_arrays)))

        tok_lists, eng = batch_ocr_arrays_with_boxes(
            img_arrays,
            lang_tag=ocr_lang,
            device=device,
            scratch_dir=scratch_dir or video_path.parent,
        )
        out_win_tokens: List[Tuple[float, float, List[Tuple[str, float, float, float]]]] = []
        for st, et, p_start, p_end in sub_variant_slices:
            best_toks: List[Tuple[str, float, float, float]] = []
            best_sc = -1e9
            for ci, k in enumerate(range(p_start, p_end)):
                toks = tok_lists[k]
                if not toks:
                    continue
                joined = clean_ocr_text(" ".join(t for t, _, _, _ in toks))
                sc = score_ocr_candidate(joined, conf=_mean_conf(toks)) + (0.6 if ci == 0 else 0.0)
                if sc > best_sc:
                    best_sc, best_toks = sc, toks
            if best_toks and best_sc >= 3.5:
                out_win_tokens.append((st, et, best_toks))

        out_tcands: List[str] = []
        for t_start, t_end in title_variant_slices:
            best_t, best_tsc = "", -1e9
            for vi, k in enumerate(range(t_start, t_end)):
                toks = tok_lists[k]
                joined = clean_ocr_text(" ".join(t for t, _, _, _ in toks))
                if not joined:
                    continue
                sc = score_ocr_candidate(joined, conf=_mean_conf(toks)) + (0.6 if vi == 0 else 0.0)
                if sc > best_tsc:
                    best_tsc, best_t = sc, joined
            if best_tsc >= 4.0 and not is_platform_noise_text(best_t):
                out_tcands.append(best_t)
        return out_win_tokens, out_tcands, eng

    def _tokens_to_cues(
        win_tok_items: Sequence[Tuple[float, float, List[Tuple[str, float, float, float]]]]
    ) -> List[SubtitleCue]:
        if not win_tok_items:
            return []
        # 逐词块先剔除独立平台水印框（如“抖音号：xxx”），避免与居中正常字幕拼成一句
        filtered_items = [
            (st, et, [tok for tok in orig_toks if not is_platform_noise_text(tok[0])])
            for st, et, orig_toks in win_tok_items
        ]
        suppressed = suppress_static_edge_tokens([item[2] for item in filtered_items])
        res_cues: List[SubtitleCue] = []
        for (st, et, orig_toks), kept_parts in zip(filtered_items, suppressed):
            txt = clean_ocr_text(" ".join(kept_parts))
            if not txt:
                continue
            kept_set = set(kept_parts)
            kept_confs = [cf for t, _, _, cf in orig_toks if t in kept_set]
            m_conf = (sum(kept_confs) / len(kept_confs)) if kept_confs else None
            if score_ocr_candidate(txt, conf=m_conf) >= 3.5:
                res_cues.append(SubtitleCue(start=st, end=et, text=txt))
        return res_cues

    frame_map = extract_exact_frames(video_path, needed)
    win_tokens, t_cands, engine_name = _run_window_ocr(
        first_windows, frame_map, extra_title_idxs=title_indices
    )
    if probe_mode:
        probe_cues = _tokens_to_cues(win_tokens)
        probe_valid = [
            c for c in merge_duplicate_cues(probe_cues)
            if score_ocr_candidate(c.text) >= 4.5 and len(normalize_sub_text(c.text)) >= 3
        ]
        probe_high_conf = any(
            _mean_conf(toks) >= 0.78 and len(normalize_sub_text("".join(t for t, _, _, _ in toks))) >= 3
            and not is_platform_noise_text(" ".join(t for t, _, _, _ in toks))
            for _, _, toks in win_tokens
        )
        should_expand = (len(probe_valid) >= 1 and (sub_band_strict or probe_high_conf)) or (len(probe_valid) >= 2)
        if should_expand:
            probe_set = set(probe_pos)
            rem_windows = [full_sub_windows[k] for k in range(len(full_sub_windows)) if k not in probe_set]
            rem_cap = max(45, max_ocr_wins - len(probe_pos))
            if len(rem_windows) > rem_cap:
                keep_r = sorted({int(x) for x in np.linspace(0, len(rem_windows) - 1, rem_cap, dtype=int)})
                rem_windows = [rem_windows[kr] for kr in keep_r]
            rem_needed = [fi for _, _, idxs in rem_windows for fi in idxs if fi not in frame_map]
            if rem_needed:
                frame_map.update(extract_exact_frames(video_path, rem_needed))
            more_tokens, _, eng2 = _run_window_ocr(rem_windows, frame_map)
            if eng2 and eng2 != "none":
                engine_name = eng2
            win_tokens.extend(more_tokens)
            win_tokens.sort(key=lambda item: item[0])
            sub_band_strict = True
        else:
            log_info(f"      [OCR] 首轮 {len(first_windows)} 窗微探针未命中有效硬字幕，已短路跳过其余 {len(full_sub_windows) - len(first_windows)} 窗。")
            win_tokens = []

    raw_cues = _tokens_to_cues(win_tokens)
    cues = merge_duplicate_cues(raw_cues)
    if cues and (not sub_band_strict):
        cues = [c for c in cues if (c.end - c.start >= 0.25 and len(normalize_sub_text(c.text)) >= 3)]

    top_title = ""
    if len(t_cands) >= 2:
        for a_i in range(len(t_cands)):
            for b_i in range(a_i + 1, len(t_cands)):
                sim = difflib.SequenceMatcher(None, normalize_sub_text(t_cands[a_i]), normalize_sub_text(t_cands[b_i])).ratio()
                if sim >= 0.78:
                    top_title = max((t_cands[a_i], t_cands[b_i]), key=score_ocr_candidate)
                    break
            if top_title:
                break

    src_label = f"画面硬字幕 ({engine_name})" if cues else ""
    return cues, src_label, top_title


# ============================================================================
# v5.0 声画多模态语义：稀疏全幅花字轨 (visual_tags) + 交叉纠偏 + 双轨声韵 BM25
# ============================================================================

_SAFE_COMMON_WORDS: Set[str] = {
    "我们", "你们", "他们", "她们", "它们", "这个", "那个", "这些", "那些", "这里", "那里",
    "什么", "怎么", "为什么", "因为", "所以", "但是", "可是", "而且", "或者", "如果", "虽然",
    "已经", "就是", "不是", "没有", "可以", "应该", "需要", "觉得", "知道", "看到", "大家",
    "现在", "今天", "明天", "昨天", "时候", "时间", "东西", "地方", "问题", "一起", "一下",
    "非常", "特别", "真的", "其实", "然后", "接着", "最后", "首先", "一点", "很多", "所有",
    "自己", "这样", "那样", "比较", "还是", "还有", "可能", "肯定", "一定", "直接", "开始",
}


def extract_hotwords_from_texts(
    texts: Sequence[str],
    max_words: int = 32,
) -> List[str]:
    """从画面花字、常驻标题与硬字幕中提炼高质量视觉热词（2~10 字专有名词/价格/品牌词）。"""
    freq: Counter = Counter()
    for raw in texts:
        t = clean_ocr_text(raw)
        if not t or is_platform_noise_text(t):
            continue
        # 1) 数字+常见单位（如 20元、8种、128GB、360度）
        for m in re.findall(r"(?:[¥￥$]\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:元|块|万|千|亿|种|个|斤|两|克|kg|g|ml|l|gb|tb|fps|hz|mm|cm|m|%|折|秒|分钟|小时|年))", t, flags=re.I):
            tok = re.sub(r"\s+", "", m)
            if 2 <= len(tok) <= 10:
                freq[tok] += 2
        # 2) 中英混合品牌词（如 飓风相机Pro、iPhone16Pro、Log视频）
        for m in re.findall(r"[\u4e00-\u9fff]{1,6}[A-Za-z][A-Za-z0-9]{1,8}|[A-Za-z][A-Za-z0-9]{1,10}[\u4e00-\u9fff]{1,4}", t):
            if 2 <= len(m) <= 12 and not is_platform_noise_text(m):
                freq[m] += 3
        # 3) 独立中文词段（避开纯停用词与过长整句）
        for seg in re.findall(r"[\u4e00-\u9fff]{2,10}", t):
            if seg in _SAFE_COMMON_WORDS or seg in QUERY_STOPWORDS or is_platform_noise_text(seg):
                continue
            if len(seg) <= 8:
                freq[seg] += 2 if 2 <= len(seg) <= 5 else 1
        # 4) 纯英文专词
        for ew in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,14}", t):
            if ew.lower() not in QUERY_STOPWORDS and not is_platform_noise_text(ew):
                freq[ew] += 1

    ranked = sorted(freq.items(), key=lambda kv: (kv[1], 1 if 2 <= len(kv[0]) <= 6 else 0, len(kv[0])), reverse=True)
    out: List[str] = []
    for tok, _ in ranked:
        if any(tok != prev and tok in prev and len(prev) <= len(tok) + 2 for prev in out):
            continue
        out.append(tok)
        if len(out) >= max_words:
            break
    return out


def extract_visual_tags_from_anchors(
    anchor_frames: Sequence[Tuple[int, float, np.ndarray]],
    sub_band: Tuple[float, float],
    is_vertical: bool = False,
    device: str = "auto",
    max_frames: int = 20,
    min_conf: float = 0.62,
) -> Tuple[List[VisualTag], List[str]]:
    """
    稀疏全幅 OCR 锚点扫花字（零额外 Seek / 零磁盘落盘）：
    - 识别 16~20 帧 640px 锚点图中的**非底部字幕带**文字（菜名、价格牌、标题花字、PPT 关键词）；
    - 自动剔除平台水印词与跨帧静止的角落台标/Logo（>=55% 帧在同一角落反复出现）；
    - 返回: (visual_tags, hotwords)
    """
    if not anchor_frames or not importlib.util.find_spec("rapidocr_onnxruntime"):
        return [], []

    try:
        engine = _get_rapidocr_engine(device=device)
    except Exception:
        return [], []

    frames = list(anchor_frames)
    if len(frames) > max_frames:
        idxs = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[int(i)] for i in idxs]

    sb_lo = max(0.0, float(sub_band[0]) - 0.025)
    sb_hi = min(1.0, float(sub_band[1]) + 0.025)

    per_frame_raw: List[Tuple[int, float, List[Tuple[str, float, Tuple[float, float, float, float], float, float]]]] = []
    # 记录贴边缘文本出现帧数以抑制静态台标/水印
    edge_clusters: List[Dict[str, Any]] = []

    for fidx, ts, arr in frames:
        if arr is None or arr.size == 0:
            continue
        ih, iw = float(arr.shape[0]), float(arr.shape[1])
        try:
            res, _ = engine(arr)  # type: ignore[operator]
        except Exception:
            continue
        if not res:
            continue
        # 跳过典型暗底满屏演职员表 / 片尾 BGM 歌单屏（避免污染花字轨与 ASR 热词）
        if len(res) >= 8:  # type: ignore[arg-type]
            dark_r = float(np.mean(cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) < 42))
            if dark_r >= 0.62:
                continue
        joined_probe = " ".join(str(it[1] or "") for it in res[:6])  # type: ignore[index]
        if re.search(r"(?:感谢以下|好听的\s*bgm|演职员|配乐列表|bgm\s*歌单)", joined_probe, flags=re.I):
            continue
        hits: List[Tuple[str, float, Tuple[float, float, float, float], float, float]] = []
        seen_in_frame: Set[str] = set()
        for item in res:  # type: ignore[attr-defined]
            conf = float(item[2])
            if conf < min_conf:
                continue
            txt = clean_ocr_text(str(item[1] or ""))
            norm = normalize_sub_text(txt)
            if len(norm) < 2 or is_platform_noise_text(txt):
                continue
            # 过滤纯数字乱码 / 手机时间 / 抖音号（保留含单位/价格符号的数字如 ¥20、20元）
            if re.fullmatch(r"\d+(?:[:：.\-/]\d+)*", txt.strip()) or re.fullmatch(r"\d{1,3}", norm) or re.fullmatch(r"\d{5,}", norm):
                continue
            # 过滤单汉字重复或纯符号
            if len(set(norm)) == 1 and len(norm) >= 3:
                continue
            # 过滤无汉字且极短或低置信度残缺英文乱码（如 LET / ppleLog）
            has_cjk = bool(re.search(r"[\u4e00-\u9fff]", txt))
            if not has_cjk:
                if len(norm) <= 3 and not re.search(r"[¥￥$%]|\d+[a-z]{1,3}$", norm):
                    continue
                if conf < 0.80:
                    continue
            try:
                xs = [float(pt[0]) / max(1.0, iw) for pt in item[0]]
                ys = [float(pt[1]) / max(1.0, ih) for pt in item[0]]
                x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
                y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            except Exception:
                x1, y1, x2, y2, cx, cy = 0.2, 0.3, 0.8, 0.4, 0.5, 0.35

            # 排除底部硬字幕带（只收非底部花字 / 标题 / 价格牌 / 中部浮字）
            if sb_lo <= cy <= sb_hi and (y2 - y1) < 0.22:
                continue
            # 竖屏/横屏极端顶栏状态条（手机时间/信号/电池）与底部操作条过滤
            if is_vertical and (cy < 0.045 or cy > 0.91):
                continue
            if (not is_vertical) and cy < 0.06 and len(norm) <= 6:
                continue
            if norm in seen_in_frame:
                continue
            seen_in_frame.add(norm)
            hits.append((txt, conf, (round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)), cx, cy))

            is_edge = (cx <= 0.22 or cx >= 0.78 or cy <= 0.12 or cy >= 0.88)
            # 过滤抖音/快手边角放大镜搜索作者水印（🔍 常被 OCR 识别为前缀 'Q'，如 "Q明天.剪" / "Q刚风影片"）
            if is_edge and re.fullmatch(r"[Qq][\u4e00-\u9fffA-Za-z0-9._\-]{1,14}", txt.strip()):
                continue
            if is_edge:
                placed = False
                for cl in edge_clusters:
                    dist = math.hypot(cx - cl["cx"], cy - cl["cy"])
                    sim = difflib.SequenceMatcher(None, norm, cl["norm"]).ratio()
                    if dist <= 0.12 and sim >= 0.72:
                        cl["count"] += 1
                        placed = True
                        break
                if not placed:
                    edge_clusters.append({"norm": norm, "cx": cx, "cy": cy, "count": 1})

        per_frame_raw.append((fidx, float(ts), hits))

    n_valid = max(1, len(frames))
    static_thresh = max(3, int(math.ceil(n_valid * 0.52)))
    static_edges = [cl for cl in edge_clusters if cl["count"] >= static_thresh]

    def _is_static_logo(norm_t: str, cx: float, cy: float) -> bool:
        for cl in static_edges:
            if math.hypot(cx - cl["cx"], cy - cl["cy"]) <= 0.14:
                if difflib.SequenceMatcher(None, norm_t, cl["norm"]).ratio() >= 0.72:
                    return True
        return False

    tags: List[VisualTag] = []
    all_raw_texts: List[str] = []
    for fidx, ts, hits in per_frame_raw:
        for txt, conf, box, cx, cy in hits:
            norm = normalize_sub_text(txt)
            if _is_static_logo(norm, cx, cy):
                continue
            if score_ocr_candidate(txt, conf=conf) < 2.2:
                continue
            all_raw_texts.append(txt)
            # 相邻 12s 内去重同一花字（保留置信度更高的）
            dup = False
            for prev in reversed(tags):
                if ts - prev.timestamp > 12.0:
                    break
                if difflib.SequenceMatcher(None, norm, normalize_sub_text(prev.text)).ratio() >= 0.82:
                    if conf > prev.conf:
                        prev.text = txt
                        prev.conf = round(conf, 3)
                    dup = True
                    break
            if dup:
                continue
            region = "top" if cy < 0.22 else ("middle" if cy <= 0.72 else "overlay")
            tags.append(
                VisualTag(
                    timestamp=round(ts, 2),
                    frame_idx=int(fidx),
                    text=txt,
                    conf=round(conf, 3),
                    bbox_norm=box,
                    region=region,
                )
            )

    hotwords_src = [
        vt.text for vt in tags
        if vt.conf >= 0.80 and 2 <= len(normalize_sub_text(vt.text)) <= 10 and re.search(r"[\u4e00-\u9fff]", vt.text)
    ]
    hotwords = extract_hotwords_from_texts(hotwords_src, max_words=16)
    return tags, hotwords


def micro_recheck_low_conf_cues(
    video_path: Path,
    cues: Sequence[SubtitleCue],
    sub_band: Tuple[float, float],
    is_vertical: bool = False,
    max_frames: int = 12,
    device: str = "auto",
) -> List[Tuple[float, str, float]]:
    """
    对 ASR 低置信度词所在的 <=12 个代表时刻做局部高清帧微回查（零落盘内存 RapidOCR），
    返回 [(timestamp, ocr_text, conf), ...] 供声画交叉纠偏使用。
    """
    if not cues or max_frames <= 0 or not importlib.util.find_spec("rapidocr_onnxruntime"):
        return []
    # 挑出含最低置信度词且互不拥挤 (>=2.5s) 的时刻
    cand_pts: List[Tuple[float, float]] = []  # (prob, mid_ts)
    for c in cues:
        if not c.low_conf_words:
            continue
        best_w = min(c.low_conf_words, key=lambda x: x[3])
        if len(normalize_sub_text(best_w[0])) < 1:
            continue
        cand_pts.append((float(best_w[3]), 0.5 * (float(best_w[1]) + float(best_w[2]))))
    if not cand_pts:
        return []
    cand_pts.sort(key=lambda x: x[0])

    picked_ts: List[float] = []
    for _, ts in cand_pts:
        if any(abs(ts - pt) < 2.5 for pt in picked_ts):
            continue
        picked_ts.append(round(ts, 3))
        if len(picked_ts) >= max_frames:
            break
    if not picked_ts:
        return []

    frames_map = extract_frames_by_timestamps(video_path, picked_ts)
    if not frames_map:
        return []

    crops: List[np.ndarray] = []
    crop_ts: List[float] = []
    for ts in picked_ts:
        frm = frames_map.get(ts)
        if frm is None or frm.size == 0:
            continue
        fh, fw = frm.shape[:2]
        y1 = max(0, int(fh * max(0.0, sub_band[0] - 0.03)))
        y2 = min(fh, int(fh * min(1.0, sub_band[1] + 0.02)))
        x1 = int(fw * 0.04)
        x2 = int(fw * (0.88 if is_vertical else 0.96))
        if y2 - y1 < 12 or x2 - x1 < 24:
            continue
        sub_crop = frm[y1:y2, x1:x2]
        variants = prepare_subtitle_variants([sub_crop], include_binary_variants=False)
        if variants:
            crops.append(variants[0])
            crop_ts.append(ts)

    if not crops:
        return []
    tok_lists, _ = batch_ocr_arrays_with_boxes(crops, device=device)
    rechecked: List[Tuple[float, str, float]] = []
    for ts, toks in zip(crop_ts, tok_lists):
        kept_t: List[str] = []
        confs: List[float] = []
        for raw in toks:
            t, _, _, cf = _unpack_ocr_token(raw)
            ct = clean_ocr_text(t)
            if ct and not is_platform_noise_text(ct):
                kept_t.append(ct)
                confs.append(float(cf))
        if kept_t:
            joined = clean_ocr_text(" ".join(kept_t))
            avg_c = sum(confs) / max(1, len(confs))
            if len(normalize_sub_text(joined)) >= 2 and avg_c >= 0.65:
                rechecked.append((ts, joined, round(avg_c, 3)))
    return rechecked


def cross_correct_asr_with_visual_ocr(
    cues: List[SubtitleCue],
    visual_tags: Sequence[VisualTag] = (),
    ocr_ref_cues: Sequence[SubtitleCue] = (),
    recheck_texts: Sequence[Tuple[float, str, float]] = (),
    sim_threshold: float = 0.86,
) -> Tuple[List[SubtitleCue], List[dict]]:
    """
    声画交叉纠偏（纯确定性、宁缺毋滥、完整审计）：
    利用同时间窗硬字幕 / 低置信度微回查 OCR / 画面花字 (`visual_tags`) 作为视觉真值词库，
    通过中文模糊声韵骨架匹配修正 ASR 同音/近音误听（如 `刺身→赤身`、`大脸→大连`、`蒸饱→真鲍`）。
    返回: (updated_cues, correction_log)
    """
    if not cues or (not visual_tags and not ocr_ref_cues and not recheck_texts):
        return cues, []

    # 收集视觉证据条目: (start_t, end_t, cjk_tokens, conf, source_tag)
    evidences: List[Tuple[float, float, List[str], float, str]] = []
    global_tag_counts: Counter = Counter()

    def _cjk_pieces(txt: str) -> List[str]:
        ct = clean_ocr_text(txt)
        if not ct or is_platform_noise_text(ct):
            return []
        pieces: List[str] = []
        for seg in re.findall(r"[\u4e00-\u9fff]{2,8}", ct):
            if seg not in _SAFE_COMMON_WORDS and not is_platform_noise_text(seg):
                pieces.append(seg)
            # 对 4~8 字词组补充 2~3 字子词以便匹配同音短词（如 "大连开海" -> "大连"）
            if 4 <= len(seg) <= 8:
                for n_g in (2, 3):
                    for k in range(0, len(seg) - n_g + 1):
                        sub = seg[k:k + n_g]
                        if sub not in _SAFE_COMMON_WORDS:
                            pieces.append(sub)
        return list(dict.fromkeys(pieces))

    for vt in visual_tags:
        if vt.conf < 0.70:
            continue
        pcs = _cjk_pieces(vt.text)
        if pcs:
            evidences.append((vt.timestamp - 12.0, vt.timestamp + 12.0, pcs, vt.conf, "花字OCR"))
            for p in pcs:
                if 2 <= len(p) <= 5:
                    global_tag_counts[p] += 1

    for oc in ocr_ref_cues:
        pcs = _cjk_pieces(oc.text)
        if pcs:
            evidences.append((oc.start - 2.5, oc.end + 2.5, pcs, 0.85, "硬字幕OCR"))

    for ts, txt, cf in recheck_texts:
        if cf < 0.68:
            continue
        pcs = _cjk_pieces(txt)
        if pcs:
            evidences.append((ts - 3.0, ts + 3.0, pcs, cf, "微回查OCR"))

    # 全片高频 (>=2 次) 视觉专词作为次级词典（仅在命中 ASR 低置信度词或 3+ 字完全同骨架时允许替换）
    global_high_terms = [tok for tok, cnt in global_tag_counts.items() if cnt >= 2 and 2 <= len(tok) <= 5]

    correction_log: List[dict] = []
    for cue in cues:
        orig = cue.text
        if not orig or len(normalize_sub_text(orig)) < 2:
            continue
        mid_t = 0.5 * (cue.start + cue.end)
        low_char_set = "".join(normalize_sub_text(w[0]) for w in cue.low_conf_words)

        # 局部时间窗候选词（按置信度与词长降序优先匹配更长的词）
        local_cands: List[Tuple[str, float, str, bool]] = []  # (word, conf, src, is_local)
        seen_w: Set[str] = set()
        for es, ee, pcs, cf, src in evidences:
            if es <= mid_t <= ee:
                for p in pcs:
                    if p not in seen_w:
                        seen_w.add(p)
                        local_cands.append((p, cf, src, True))
        for gt in global_high_terms:
            if gt not in seen_w:
                seen_w.add(gt)
                local_cands.append((gt, 0.80, "全片高频花字", False))

        if not local_cands:
            continue
        local_cands.sort(key=lambda x: (1 if x[3] else 0, len(x[0]), x[1]), reverse=True)

        updated = orig
        applied_spans: List[Tuple[int, int]] = []
        for v_word, v_conf, v_src, is_local in local_cands:
            if v_word in updated:
                continue
            v_len = len(v_word)
            if v_len < 2 or v_len > 6:
                continue
            v_skel = text_to_phonetic_skeletons(v_word)
            if len(v_skel) != v_len:
                continue

            # 在 updated 的纯汉字连续段上滑窗查找等长同音/近音词
            for m in re.finditer(r"[\u4e00-\u9fff]{2,}", updated):
                seg_txt = m.group(0)
                seg_off = m.start()
                if len(seg_txt) < v_len:
                    continue
                for i in range(0, len(seg_txt) - v_len + 1):
                    g_s, g_e = seg_off + i, seg_off + i + v_len
                    if any(not (g_e <= as_ or g_s >= ae_) for as_, ae_ in applied_spans):
                        continue
                    a_word = seg_txt[i:i + v_len]
                    if a_word == v_word or a_word in _SAFE_COMMON_WORDS:
                        continue
                    a_skel = text_to_phonetic_skeletons(a_word)
                    exact_skel = (a_skel == v_skel)
                    psim = 1.0 if exact_skel else phonetic_similarity(a_word, v_word)

                    # 严苛门槛：防止误伤正常中文词
                    has_low_overlap = bool(low_char_set and any(ch in low_char_set for ch in a_word))
                    if is_local:
                        ok_fix = exact_skel or (v_len >= 3 and psim >= sim_threshold) or (has_low_overlap and psim >= 0.82)
                    else:
                        ok_fix = (exact_skel and (has_low_overlap or v_len >= 3))
                    if not ok_fix:
                        continue

                    updated = updated[:g_s] + v_word + updated[g_e:]
                    applied_spans.append((g_s, g_e))
                    note = f"{a_word}->{v_word}({v_src},sim={psim:.2f})"
                    cue.corrected_from.append(note)
                    correction_log.append({
                        "timestamp": round(cue.start, 2),
                        "ts": format_timestamp(cue.start, False),
                        "from": a_word,
                        "to": v_word,
                        "source": v_src,
                        "phonetic_sim": round(psim, 3),
                        "visual_conf": round(v_conf, 3),
                    })
                    break

        if updated != orig:
            if not cue.raw_text:
                cue.raw_text = orig
            cue.text = updated

    return cues, correction_log


def _tokenize_for_bm25(text: str) -> Tuple[List[str], List[str]]:
    """返回 (字面词/2-gram 列表, 模糊声韵骨架词/2-gram 列表)。"""
    norm = normalize_sub_text(text)
    if not norm:
        return [], []
    lex: List[str] = []
    # 英数字词
    for ew in re.findall(r"[a-z0-9]{2,}", norm):
        lex.append(ew)
    # 中文 2-gram 与单字（保留完整短词命中能力）
    for seg in re.findall(r"[\u4e00-\u9fff]+", norm):
        if len(seg) == 1:
            lex.append(seg)
        else:
            for k in range(len(seg) - 1):
                lex.append(seg[k:k + 2])
            if 2 <= len(seg) <= 5:
                lex.append(seg)

    skels = text_to_phonetic_skeletons(text)
    ph: List[str] = []
    for k in range(len(skels) - 1):
        ph.append(f"{skels[k]}_{skels[k + 1]}")
    if len(skels) == 1 and len(skels[0]) >= 2:
        ph.append(skels[0])
    return lex, ph


def search_dual_track_bm25(
    query: str,
    cues: Sequence[SubtitleCue],
    visual_tags: Sequence[VisualTag] = (),
    window_sec: float = 15.0,
    stride_sec: float = 7.5,
    top_k: int = 8,
) -> List[dict]:
    """
    15 秒滑窗双轨（字幕 + 画面花字）声韵 BM25 检索器：
    - 兼顾字面精确命中与中文模糊声韵骨架命中（例如搜“刺身”命中“赤身”，搜“大连”命中“大脸”）；
    - 花字轨 (`visual_tags`) 额外给予 1.35× 权重，支持检索“只拍不说”的价格/菜名/标题；
    - 同时回写 `cue.bm25_score`、`cue.query_hits` 与 `tag.query_hits`。
    """
    q_terms = extract_query_terms(query)
    if not q_terms or (not cues and not visual_tags):
        return []

    t_vals: List[float] = [c.start for c in cues] + [c.end for c in cues] + [vt.timestamp for vt in visual_tags]
    t_min, t_max = min(t_vals), max(t_vals)
    span = max(0.5, t_max - t_min)
    win = min(float(window_sec), max(4.0, span))
    stride = min(float(stride_sec), max(2.0, win * 0.5))

    windows: List[Tuple[float, float]] = []
    cur = t_min
    while cur <= t_max + 1e-6:
        windows.append((cur, min(t_max + 0.1, cur + win)))
        if cur + win >= t_max:
            break
        cur += stride

    docs_lex: List[Counter] = []
    docs_ph: List[Counter] = []
    win_cues: List[List[SubtitleCue]] = []
    win_tags: List[List[VisualTag]] = []
    for ws, we in windows:
        wc = [c for c in cues if c.end >= ws and c.start <= we]
        wt = [vt for vt in visual_tags if ws <= vt.timestamp <= we]
        cl: Counter = Counter()
        cp: Counter = Counter()
        for c in wc:
            lx, ph = _tokenize_for_bm25(c.text)
            cl.update(lx)
            cp.update(ph)
        for vt in wt:
            lx, ph = _tokenize_for_bm25(vt.text)
            for tok in lx:
                cl[tok] += 1.35
            for tok in ph:
                cp[tok] += 1.35
        docs_lex.append(cl)
        docs_ph.append(cp)
        win_cues.append(wc)
        win_tags.append(wt)

    n_docs = max(1, len(windows))
    avgdl_l = sum(sum(d.values()) for d in docs_lex) / n_docs + 1e-6
    avgdl_p = sum(sum(d.values()) for d in docs_ph) / n_docs + 1e-6

    q_lex: List[str] = []
    q_ph: List[str] = []
    q_term_skels: Dict[str, List[str]] = {}
    q_term_raw_py: Dict[str, List[str]] = {}
    # 识别哪些是查询原始主词 vs 4+字长词自动拆出的跨界 2-gram（禁止无意义跨界 2-gram 做模糊拼音扩招）
    raw_primary_pieces = {
        p.lower() for p in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", query or "")
    }
    phonetic_eligible: Set[str] = set()
    for qt in q_terms:
        lx, ph = _tokenize_for_bm25(qt)
        q_lex.extend(lx)
        # 仅当 qt 是独立词（或位于长词首尾的自然子词）时允许进入声韵近音通道，杜绝“大连海鲜包子”切出“连海/鲜包”误伤全片
        is_primary = (qt in raw_primary_pieces) or any(
            (len(rp) >= 4 and (rp.startswith(qt) or rp.endswith(qt))) for rp in raw_primary_pieces
        )
        if is_primary:
            phonetic_eligible.add(qt)
            q_ph.extend(ph)
            q_term_skels[qt] = text_to_phonetic_skeletons(qt)
            q_term_raw_py[qt] = [char_to_pinyin(ch) for ch in qt if "\u4e00" <= ch <= "\u9fff"]
    q_lex = list(dict.fromkeys(q_lex))
    q_ph = list(dict.fromkeys(q_ph))

    def _bm25_channel(q_toks: Sequence[str], docs: Sequence[Counter], avgdl: float, k1: float = 1.2, b: float = 0.65) -> List[float]:
        scores = [0.0] * len(docs)
        for qt in q_toks:
            df = sum(1 for d in docs if d.get(qt, 0) > 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for i, d in enumerate(docs):
                tf = float(d.get(qt, 0))
                if tf <= 0:
                    continue
                dl = float(sum(d.values()))
                scores[i] += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
        return scores

    sc_lex = _bm25_channel(q_lex, docs_lex, avgdl_l)
    sc_ph = _bm25_channel(q_ph, docs_ph, avgdl_p)

    # 同步回写 VisualTag 与 SubtitleCue 的字面 / 严格声韵近音命中（宁缺毋滥，杜绝假阳性）
    def _match_terms_on_text(txt: str) -> Tuple[List[str], List[str]]:
        low = txt.lower()
        t_cjk = [ch for ch in txt if "\u4e00" <= ch <= "\u9fff"]
        t_sk = [pinyin_to_skeleton(char_to_pinyin(ch)) for ch in t_cjk]
        t_raw = [char_to_pinyin(ch) for ch in t_cjk]
        exact_h: List[str] = []
        ph_h: List[str] = []
        for qt in q_terms:
            if qt in low:
                exact_h.append(qt)
            elif qt in phonetic_eligible:
                qsk = q_term_skels.get(qt) or []
                qraw = q_term_raw_py.get(qt) or []
                if len(qsk) >= 2 and len(qsk) == len(qraw) and len(t_sk) >= len(qsk):
                    for pos_i in range(0, len(t_sk) - len(qsk) + 1):
                        if t_sk[pos_i:pos_i + len(qsk)] == qsk:
                            # 额外核验原始拼音相似度，允许平翘舌/前后鼻音/同音错字，但拦截声韵过远的误撞
                            cand_raw = t_raw[pos_i:pos_i + len(qsk)]
                            raw_sim = difflib.SequenceMatcher(None, "_".join(qraw), "_".join(cand_raw)).ratio()
                            if raw_sim >= (0.72 if len(qsk) == 2 else 0.65):
                                ph_h.append(qt)
                                break
        return exact_h, ph_h

    for vt in visual_tags:
        eh, ph = _match_terms_on_text(vt.text)
        merged_h = list(dict.fromkeys(eh + [f"≈{p}" for p in ph]))
        if merged_h:
            vt.query_hits = merged_h

    for c in cues:
        eh, ph = _match_terms_on_text(c.text)
        merged_h = list(dict.fromkeys(list(c.query_hits) + eh + [f"≈{p}" for p in ph]))
        if merged_h:
            c.query_hits = merged_h
            c.is_highlight = True

    ranked_raw: List[dict] = []
    for i, (ws, we) in enumerate(windows):
        comb = sc_lex[i] + 0.45 * sc_ph[i]
        if comb <= 0.08:
            continue
        exact_hits: List[str] = []
        ph_hits: List[str] = []
        for c in win_cues[i]:
            eh, ph = _match_terms_on_text(c.text)
            exact_hits.extend(eh)
            ph_hits.extend(ph)
            if comb > c.bm25_score:
                c.bm25_score = round(comb, 3)
        for vt in win_tags[i]:
            eh, ph = _match_terms_on_text(vt.text)
            exact_hits.extend(eh)
            ph_hits.extend(ph)
        if not exact_hits and not ph_hits:
            continue
        ranked_raw.append({
            "start": round(ws, 2),
            "end": round(we, 2),
            "start_ts": format_timestamp(ws, False),
            "end_ts": format_timestamp(we, False),
            "score": round(comb, 3),
            "lex_score": round(sc_lex[i], 3),
            "phonetic_score": round(sc_ph[i], 3),
            "matched_terms": list(dict.fromkeys(exact_hits))[:6],
            "phonetic_hits": [p for p in dict.fromkeys(ph_hits) if p not in exact_hits][:6],
            "cue_snippets": [c.text[:48] for c in win_cues[i][:3]],
            "tag_snippets": [vt.text[:32] for vt in win_tags[i][:4]],
        })

    ranked_raw.sort(key=lambda r: r["score"], reverse=True)
    # 重叠/相邻滑窗强制合并（Interval Merge + NMS）：消除 05:39~05:54 与 05:47~06:02 重复占坑
    merged: List[dict] = []
    for cand in ranked_raw:
        merged_into = False
        for prev in merged:
            gap = max(cand["start"] - prev["end"], prev["start"] - cand["end"])
            new_s = min(cand["start"], prev["start"])
            new_e = max(cand["end"], prev["end"])
            if gap <= 3.0 and (new_e - new_s) <= max(35.0, win * 2.4):
                prev["start"] = round(new_s, 2)
                prev["end"] = round(new_e, 2)
                prev["start_ts"] = format_timestamp(new_s, False)
                prev["end_ts"] = format_timestamp(new_e, False)
                prev["score"] = round(max(prev["score"], cand["score"]), 3)
                prev["lex_score"] = round(max(prev["lex_score"], cand["lex_score"]), 3)
                prev["phonetic_score"] = round(max(prev["phonetic_score"], cand["phonetic_score"]), 3)
                prev["matched_terms"] = list(dict.fromkeys(prev["matched_terms"] + cand["matched_terms"]))[:6]
                prev["phonetic_hits"] = [
                    p for p in dict.fromkeys(prev["phonetic_hits"] + cand["phonetic_hits"])
                    if p not in prev["matched_terms"]
                ][:6]
                prev["cue_snippets"] = list(dict.fromkeys(prev["cue_snippets"] + cand["cue_snippets"]))[:3]
                prev["tag_snippets"] = list(dict.fromkeys(prev["tag_snippets"] + cand["tag_snippets"]))[:4]
                merged_into = True
                break
        if not merged_into:
            merged.append(cand)

    merged.sort(key=lambda r: r["score"], reverse=True)
    return merged[:top_k]


# ----------------------------------------------------------------------------
# [vd_core.planner_render]  (source: src/vd_core/planner_render.py)
# ----------------------------------------------------------------------------
# ============================================================================
# 第三阶段：视觉 + 字幕 + 音频 + Query 联合抽帧规划
# ============================================================================

def pick_sharpest_metric(candidates: Sequence[FrameMetric]) -> FrameMetric:
    sharp_only = [m for m in candidates if not m.is_blur]
    pool = sharp_only if sharp_only else list(candidates)
    non_blank = [
        m for m in pool
        if (
            (20.0 < float(np.mean(m.small_gray)) < 238.0 or float(np.std(m.small_gray)) >= 20.0)
            if m.small_gray is not None
            else (20.0 < m.mean_gray < 238.0 or m.std_gray >= 20.0)
        )
    ]
    if non_blank:
        pool = non_blank
    return max(pool, key=lambda m: m.sharpness)


def pick_best_metric(
    candidates: Sequence[FrameMetric],
    quality_weight: float = 0.38,
) -> Tuple[FrameMetric, float]:
    """
    综合质量代表帧挑帧器（v5.0）：
    结合池内相对清晰度 (Laplacian) + 曝光均衡 + 构图三分法聚焦 + 色彩丰富度。
    当候选帧锐度接近时优先选曝光正常、构图端正、色彩通透的帧；若锐度大幅落后 (<45% max) 仍会被惩罚。
    返回: (best_metric, quality_0_to_100)
    """
    if len(candidates) <= 1:
        m0 = candidates[0]
        q0 = round(max(10.0, min(100.0, 52.0 + 48.0 * float(getattr(m0, "quality_score", 0.5)))), 1)
        return m0, q0

    sharp_only = [m for m in candidates if not m.is_blur]
    pool = sharp_only if sharp_only else list(candidates)
    non_blank = [
        m for m in pool
        if (
            (20.0 < float(np.mean(m.small_gray)) < 238.0 or float(np.std(m.small_gray)) >= 20.0)
            if m.small_gray is not None
            else (20.0 < m.mean_gray < 238.0 or m.std_gray >= 20.0)
        )
    ]
    if non_blank:
        pool = non_blank

    s_vals = np.array([max(0.0, float(m.sharpness)) for m in pool], dtype=np.float64)
    p90 = float(np.percentile(s_vals, 90)) if s_vals.size >= 3 else float(s_vals.max() or 1.0)
    s_max = float(s_vals.max() or 1.0)
    denom = max(1e-6, p90)
    qw = max(0.0, min(0.7, float(quality_weight)))

    best_m = pool[0]
    best_sc = -1e9
    for m in pool:
        s_raw = max(0.0, float(m.sharpness))
        s_norm = min(1.18, s_raw / denom)
        if s_max > 25.0 and s_raw < s_max * 0.45:
            s_norm *= 0.55
        static_q = float(getattr(m, "quality_score", 0.5))
        comb = (1.0 - qw) * min(1.0, s_norm / 1.08) + qw * static_q
        if comb > best_sc:
            best_sc = comb
            best_m = m

    q_100 = round(max(0.0, min(100.0, best_sc * 100.0)), 1)
    return best_m, q_100


def tags_overlapping(
    visual_tags: Sequence[VisualTag],
    start: float,
    end: float,
    pad: float = 1.8,
) -> List[VisualTag]:
    if not visual_tags:
        return []
    return [vt for vt in visual_tags if (start - pad) <= vt.timestamp <= (end + pad)]


def score_digest_candidate(
    *,
    weights: Dict[str, float],
    hist_diff: float,
    shot_dur: float,
    frame_quality: float,
    motion_val: float,
    dwell_val: float,
    burst_energy: float,
    audio_peaks: Sequence[AudioPeak],
    ov_cues: Sequence[SubtitleCue],
    ov_tags: Sequence[VisualTag],
    bm25_local_max: float = 0.0,
    is_grid: bool = False,
) -> Tuple[float, Dict[str, float]]:
    """
    统一可解释重点打分器（0~100 分 + 6 维透明拆解）。
    所有单维原始分归一化到 [0, 1] 后按 weights 加权求和，便于在 Markdown/JSON 中直观解释“为何选这一帧”。
    """
    # 1) visual: 入镜换景幅度 + 镜头有效驻留时长 + 静态画质
    cut_term = min(1.0, max(0.0, hist_diff) / 0.55)
    dur_term = min(1.0, math.log1p(max(0.0, shot_dur) / 1.4) / math.log1p(5.5))
    qual_term = max(0.0, min(1.0, frame_quality))
    v_raw = min(1.0, 0.36 * cut_term + 0.36 * dur_term + 0.28 * qual_term + (0.08 if is_grid else 0.0))

    # 2) motion: 局部运动幅度 / 阶跃驻留变化 / 动作拼图能量
    if is_grid:
        m_raw = min(1.0, 0.42 + 0.58 * (math.log1p(max(0.0, burst_energy) * 14.0) / math.log1p(12.0)))
    else:
        peak_mv = max(max(0.0, motion_val), max(0.0, dwell_val) * 0.90)
        m_raw = min(1.0, peak_mv / 0.16)

    # 3) audio: 区间内音频突增强度与波峰密度
    if audio_peaks:
        max_onset = max(float(p.onset) for p in audio_peaks)
        a_raw = min(1.0, 0.45 + 0.40 * min(1.0, max_onset / 0.55) + 0.15 * min(1.0, (len(audio_peaks) - 1) / 2.0))
    else:
        a_raw = 0.08

    # 4) subtitle: 字幕信息密度 + 高亮关键词
    if ov_cues:
        char_cnt = sum(len(normalize_sub_text(c.text)) for c in ov_cues)
        kw_cnt = sum(len(c.matched_keywords) for c in ov_cues)
        s_raw = min(1.0, 0.28 + 0.37 * min(1.0, char_cnt / 28.0) + 0.35 * min(1.0, kw_cnt / 2.0))
    else:
        s_raw = 0.0

    # 5) tags: 非底部画面花字 / 标题 / 价格牌命中
    if ov_tags:
        max_cf = max(float(vt.conf) for vt in ov_tags)
        t_raw = min(1.0, 0.48 * min(1.0, max_cf) + 0.52 * min(1.0, len(ov_tags) / 2.5))
    else:
        t_raw = 0.0

    # 6) query: 提问字面/声韵命中 + 15s 双轨 BM25 得分
    q_cue_hits = sum(len(c.query_hits) for c in ov_cues)
    q_tag_hits = sum(len(vt.query_hits) for vt in ov_tags)
    cue_bm = max((float(c.bm25_score) for c in ov_cues), default=0.0)
    bm_top = max(float(bm25_local_max), cue_bm)
    if q_cue_hits or q_tag_hits or bm_top > 0.05:
        q_raw = min(1.0, 0.45 * min(1.0, (q_cue_hits + 1.3 * q_tag_hits) / 2.0) + 0.55 * min(1.0, bm_top / 3.2))
    else:
        q_raw = 0.0

    raw_map = {
        "visual": v_raw,
        "motion": m_raw,
        "audio": a_raw,
        "subtitle": s_raw,
        "tags": t_raw,
        "query": q_raw,
    }
    breakdown: Dict[str, float] = {}
    total_100 = 0.0
    for k in SCORE_WEIGHT_KEYS:
        wk = max(0.0, float(weights.get(k, 0.0)))
        if wk <= 1e-6:
            continue
        contrib = round(100.0 * wk * raw_map[k], 1)
        breakdown[k] = contrib
        total_100 += 100.0 * wk * raw_map[k]
    return round(max(0.0, min(100.0, total_100)), 1), breakdown


def _visual_similarity_pair(m_a: FrameMetric, m_b: FrameMetric) -> float:
    """计算两帧视觉相似度 [0, 1]（融合 3×3 HSV+V 块直方图距离与轻量缩略图 L1 相似度，供 MMR 去重使用）。"""
    hd = hist_distance(m_a.hist, m_b.hist)
    hist_sim = max(0.0, min(1.0, 1.0 - hd / 0.58))
    if m_a.thumb_gray is not None and m_b.thumb_gray is not None:
        ta, tb = m_a.thumb_gray, m_b.thumb_gray
        if ta.shape != tb.shape:
            tb = cv2.resize(tb, (ta.shape[1], ta.shape[0]), interpolation=cv2.INTER_AREA)
        l1 = float(np.mean(np.abs(ta.astype(np.float32) - tb.astype(np.float32)))) / 255.0
        thumb_sim = max(0.0, min(1.0, 1.0 - l1 / 0.34))
        return round(0.68 * hist_sim + 0.32 * thumb_sim, 4)
    return round(hist_sim, 4)


def select_keyframes_mmr(
    candidates: Sequence[Tuple[float, DigestItem, FrameMetric]],
    kf_budget: int,
    planned_grids: Sequence[DigestItem],
    grid_metrics: Sequence[FrameMetric],
    t_start_all: float,
    t_end_all: float,
    max_images: int,
    mmr_lambda: float = 0.68,
) -> List[DigestItem]:
    """
    MMR（最大边际相关性）× 时间覆盖度 联合选帧算法：
      mmr_score = λ * (rel_norm * time_cov) - (1 - λ) * max_visual_sim(cand, selected)
    既保证选到高分重点帧、时间轴分布均匀，又避免同一道菜/同一个人跨镜头反复占满名额。
    """
    if len(candidates) <= kf_budget:
        chosen_all: List[DigestItem] = []
        refs = list(grid_metrics)
        for _, it, fm in candidates:
            msim = max((_visual_similarity_pair(fm, rm) for rm in refs), default=0.0)
            it.mmr_diversity = round(max(0.0, min(1.0, 1.0 - msim)), 3)
            chosen_all.append(it)
            refs.append(fm)
        return chosen_all

    lam = max(0.10, min(1.0, float(mmr_lambda)))
    total_span = max(1.0, t_end_all - t_start_all)
    ideal_gap = max(2.0, total_span / max(2, max_images))
    max_w = max((max(1e-6, float(x[0])) for x in candidates), default=1.0)

    anchors: List[Tuple[float, float]] = [(g.start_time, g.end_time) for g in planned_grids]
    selected_metrics: List[FrameMetric] = list(grid_metrics)
    remaining = list(candidates)
    selected_kfs: List[DigestItem] = []

    while len(selected_kfs) < kf_budget and remaining:
        best_idx = 0
        best_mmr = -1e9
        best_div = 1.0
        for ci, (w_val, it_c, fm_c) in enumerate(remaining):
            rel = max(0.0, min(1.0, float(w_val) / max_w))
            tc = it_c.start_time
            if anchors:
                min_d = min(
                    0.0 if (a_s <= tc <= a_e) else min(abs(tc - a_s), abs(tc - a_e))
                    for a_s, a_e in anchors
                )
                cov_factor = 0.42 + 0.58 * min(1.0, min_d / ideal_gap)
                if min_d < 1.1:
                    cov_factor *= 0.55
            else:
                cov_factor = 1.0
            max_sim = max((_visual_similarity_pair(fm_c, sm) for sm in selected_metrics), default=0.0)
            mmr_sc = lam * (rel * cov_factor) - (1.0 - lam) * max_sim
            if mmr_sc > best_mmr:
                best_mmr = mmr_sc
                best_idx = ci
                best_div = max(0.0, min(1.0, 1.0 - max_sim))
        _, picked_it, picked_fm = remaining.pop(best_idx)
        picked_it.mmr_diversity = round(best_div, 3)
        selected_kfs.append(picked_it)
        anchors.append((picked_it.start_time, picked_it.end_time))
        selected_metrics.append(picked_fm)

    return selected_kfs


def cues_overlapping(cues: Sequence[SubtitleCue], start: float, end: float, pad: float = 0.20) -> List[SubtitleCue]:
    if end - start >= 0.4:
        return [c for c in cues if (min(c.end, end) - max(c.start, start)) >= 0.25]
    return [c for c in cues if c.end >= start - pad and c.start <= end + pad]


def audio_peaks_in(audio: AudioAnalysis, start: float, end: float, pad: float = 0.25) -> List[AudioPeak]:
    if not audio.has_audio or not audio.peaks:
        return []
    return [p for p in audio.peaks if start - pad <= p.timestamp <= end + pad]


def compute_adaptive_max_images(
    preset: PresetConfig,
    content_duration: float,
    hard_cuts: int,
    soft_cuts: int,
) -> int:
    """未手动指定 --max-images 时，根据有效时长与镜头切换密度温和扩容图片预算"""
    base = preset.max_images
    total_cuts = hard_cuts + soft_cuts
    if preset.name == "chat":
        # 群聊/养成模式严控预算：<=20s 保持基础张数(默认2)，稍长中片最多温和升到 3 张，绝不打爆 API
        if content_duration >= 45.0 or total_cuts >= 14:
            return min(3, max(base, 2) + 1)
        return max(1, min(3, base))
    if preset.name == "short":
        bonus = (
            (1 if content_duration >= 28.0 else 0)
            + (1 if content_duration >= 55.0 else 0)
            + (1 if total_cuts >= 10 else 0)
            + (1 if total_cuts >= 18 else 0)
        )
        return min(10, base + bonus)
    if preset.name == "slides":
        bonus = int(min(6, round(max(0, total_cuts - 6) * 0.45)))
        return min(18, base + bonus)
    if preset.name == "vlog":
        bonus = (
            (1 if content_duration >= 120.0 else 0)
            + (1 if total_cuts >= 12 else 0)
            + (2 if total_cuts >= 24 else 0)
        )
        return min(12, base + bonus)
    dur_bonus = int(min(4, round(math.log1p(max(0.0, content_duration) / 600.0) * 1.8)))
    cut_bonus = 2 if total_cuts >= 35 else (1 if total_cuts >= 20 else 0)
    return min(18, base + max(dur_bonus, cut_bonus))


def plan_chat_digest(
    metrics: Sequence[FrameMetric],
    video_info: dict,
    cues: Sequence[SubtitleCue],
    audio: AudioAnalysis,
    preset: PresetConfig,
    max_images: int = 2,
    grid_spec: str = "auto",
    visual_tags: Sequence[VisualTag] = (),
    bm25_hits: Sequence[dict] = (),
) -> List[DigestItem]:
    """
    专为 AI 群聊助手 / AI 养成设计的极速低费选帧规划器（硬控 1~3 张图看懂全片与反转）：
    - 第 1 张：全片高密度时序漫画拼图（3×3 横屏 9 格 / 2×4 竖屏 8 格），强制保开头铺垫 +
      高能动作/切镜/花字中段 + 结尾最后 1.5s 反转定格，让 AI 一张图看懂整个故事与笑点；
    - 第 2~N 张（max_images >= 2）：按视觉差异与重点度补充 1~2 张高清特写单帧（看清花字/表情/反转细节）。
    """
    if not metrics:
        return []
    budget = max(1, int(max_images))
    clean = [m for m in metrics if not m.is_blur] or list(metrics)
    vw = int(video_info.get("width") or 1280)
    vh = int(video_info.get("height") or 720)
    t_start = clean[0].timestamp
    t_end = clean[-1].timestamp
    span = max(0.1, t_end - t_start)

    # 1) 全片时序漫画分镜拼图：强制覆盖全片节奏 + 结尾反转
    rows, cols = choose_optimal_grid_layout(vw, vh, len(clean), grid_spec=grid_spec)
    target_cells = min(len(clean), rows * cols)
    if target_cells < 2:
        rep = pick_sharpest_metric(clean)
        return [DigestItem(
            kind="keyframe",
            start_time=rep.timestamp,
            end_time=rep.timestamp,
            frame_indices=[rep.frame_idx],
            timestamps=[rep.timestamp],
            anchor_hist=rep.hist,
            description="视频清晰代表帧",
            trigger_reason="极短视频单帧",
            priority_score=5.0,
            high_detail=True,
            score_100=85.0,
        )]

    # 按时间均匀切分为 target_cells 个时间槽，每槽挑信息量最高且最清晰的一帧；
    # 槽 0 靠前保开头，最后一槽锁定在末尾 1.5s 内保结局反转！
    grid_metrics: List[FrameMetric] = []
    used_fidxs: Set[int] = set()
    slot_step = span / float(target_cells)

    def _slot_importance(m: FrameMetric) -> float:
        ov_q = 1.0 if any(c.query_hits and c.start - 0.4 <= m.timestamp <= c.end + 0.4 for c in cues) else 0.0
        ov_kw = 0.6 if any(c.is_highlight and c.start - 0.3 <= m.timestamp <= c.end + 0.3 for c in cues) else 0.0
        ov_vt = 0.7 if any(abs(vt.timestamp - m.timestamp) <= 1.2 for vt in visual_tags) else 0.0
        ov_ap = 0.5 if audio_peaks_in(audio, m.timestamp - 0.35, m.timestamp + 0.35, pad=0.0) else 0.0
        return (
            1.4 * float(m.hist_diff)
            + 2.5 * float(m.local_motion)
            + 2.0 * float(m.dwell_change)
            + ov_q + ov_kw + ov_vt + ov_ap
            + 0.25 * float(getattr(m, "quality_score", 0.5))
        )

    for s_idx in range(target_cells):
        lo = t_start + s_idx * slot_step
        hi = t_start + (s_idx + 1) * slot_step
        if s_idx == target_cells - 1:
            tail_lo = max(lo, t_end - min(1.8, span * 0.16))
            pool = [m for m in clean if m.timestamp >= tail_lo and m.frame_idx not in used_fidxs]
            if not pool:
                pool = [m for m in clean if m.timestamp >= lo and m.frame_idx not in used_fidxs]
        else:
            pool = [m for m in clean if lo <= m.timestamp <= hi and m.frame_idx not in used_fidxs]
        if not pool:
            # 最近未选帧兜底
            mid_t = 0.5 * (lo + hi)
            rem = [m for m in clean if m.frame_idx not in used_fidxs]
            if not rem:
                break
            chosen = min(rem, key=lambda m: abs(m.timestamp - mid_t))
        else:
            # 槽内挑前 3 个高信息量候选中最清晰的一帧
            pool_sorted = sorted(pool, key=_slot_importance, reverse=True)
            chosen = pick_sharpest_metric(pool_sorted[:min(3, len(pool_sorted))])
        grid_metrics.append(chosen)
        used_fidxs.add(chosen.frame_idx)

    grid_metrics.sort(key=lambda m: m.timestamp)
    while len(grid_metrics) < rows * cols and rows > 1:
        rows -= 1
    actual_n = min(len(grid_metrics), rows * cols)
    grid_metrics = grid_metrics[:actual_n]

    story_grid = DigestItem(
        kind="grid",
        start_time=grid_metrics[0].timestamp,
        end_time=grid_metrics[-1].timestamp,
        frame_indices=[m.frame_idx for m in grid_metrics],
        timestamps=[m.timestamp for m in grid_metrics],
        grid_rows=rows,
        grid_cols=cols,
        roi_boxes=[m.motion_bbox for m in grid_metrics],
        anchor_hist=grid_metrics[len(grid_metrics) // 2].hist,
        description=f"全片剧情时序漫画拼图 ({rows}×{cols})",
        trigger_reason="全片剧情节奏与结尾反转总览",
        priority_score=10.0,
        high_detail=True,
        score_100=90.0,
    )

    items: List[DigestItem] = [story_grid]
    extra_kfs = budget - 1
    if extra_kfs <= 0:
        return items

    # 2) 补充 1~2 张高清特写单帧：优先看清花字吐槽 / 高能台词 / 提问命中 / 结尾反转 / 最高潮画面
    scored_pool: List[Tuple[float, FrameMetric, str]] = []
    # 均匀降采样候选池以保证速度
    cand_src = clean if len(clean) <= 120 else [clean[int(i)] for i in np.linspace(0, len(clean) - 1, 120, dtype=int)]
    bm25_top = bm25_hits[0] if bm25_hits else None
    for m in cand_src:
        sc = _slot_importance(m)
        reason_tags: List[str] = []
        if bm25_top and float(bm25_top.get("start", 1e9)) <= m.timestamp <= float(bm25_top.get("end", -1.0)):
            sc += 2.2
            reason_tags.append("提问聚焦画面")
        if any(abs(vt.timestamp - m.timestamp) <= 1.2 for vt in visual_tags):
            sc += 0.8
            reason_tags.append("画面文字特写")
        if m.timestamp >= t_end - min(2.2, span * 0.18):
            sc += 0.65
            reason_tags.append("结尾关键画面")
        if any(c.is_highlight and c.start - 0.3 <= m.timestamp <= c.end + 0.3 for c in cues):
            reason_tags.append("高能台词瞬间")
        if audio_peaks_in(audio, m.timestamp - 0.35, m.timestamp + 0.35, pad=0.0):
            reason_tags.append("声音高潮")
        reason = " + ".join(reason_tags[:2]) if reason_tags else "全片高光清晰特写"
        scored_pool.append((sc, m, reason))

    scored_pool.sort(key=lambda x: x[0], reverse=True)
    picked_kfs: List[FrameMetric] = []
    min_sep = max(1.5, span * 0.22)
    for sc, m, reason in scored_pool:
        if len(picked_kfs) >= extra_kfs:
            break
        if any(abs(m.timestamp - pm.timestamp) < min_sep for pm in picked_kfs):
            continue
        if any(hist_distance(m.hist, pm.hist) < 0.16 and local_visual_diff(m, pm) < 0.06 for pm in picked_kfs):
            continue
        # 局部 0.3s 窗口挑最锐利帧
        near = [x for x in clean if abs(x.timestamp - m.timestamp) <= 0.30] or [m]
        best_m = pick_sharpest_metric(near)
        picked_kfs.append(best_m)
        items.append(DigestItem(
            kind="keyframe",
            start_time=best_m.timestamp,
            end_time=best_m.timestamp,
            frame_indices=[best_m.frame_idx],
            timestamps=[best_m.timestamp],
            anchor_hist=best_m.hist,
            description="高光特写清晰单帧",
            trigger_reason=reason,
            priority_score=round(float(sc), 3),
            high_detail=True,
            score_100=85.0,
        ))

    return items


def plan_visual_digest(
    metrics: Sequence[FrameMetric],
    video_info: dict,
    cues: Sequence[SubtitleCue],
    audio: AudioAnalysis,
    preset: PresetConfig,
    max_images: int,
    grid_spec: str = "auto",
    visual_tags: Sequence[VisualTag] = (),
    score_weights: Optional[Dict[str, float]] = None,
    mmr_lambda: float = 0.68,
    bm25_hits: Sequence[dict] = (),
) -> List[DigestItem]:
    if not metrics:
        return []
    if preset.name == "chat":
        return plan_chat_digest(
            metrics=metrics,
            video_info=video_info,
            cues=cues,
            audio=audio,
            preset=preset,
            max_images=max_images,
            grid_spec=grid_spec,
            visual_tags=visual_tags,
            bm25_hits=bm25_hits,
        )

    has_query_sig = bool(bm25_hits) or any(c.query_hits for c in cues) or any(vt.query_hits for vt in visual_tags)
    if score_weights is None:
        eff_weights, _ = parse_score_weights(None, preset_name=preset.name, has_query=has_query_sig)
    else:
        eff_weights = dict(score_weights)

    def _bm25_at(st: float, et: float) -> float:
        best_b = 0.0
        for bh in bm25_hits:
            if float(bh.get("end", -1.0)) >= st and float(bh.get("start", 1e9)) <= et:
                best_b = max(best_b, float(bh.get("score", 0.0)))
        return best_b

    n = len(metrics)
    hist_diffs = np.array([m.hist_diff for m in metrics], dtype=np.float64)
    motion_arr = np.array([m.local_motion for m in metrics], dtype=np.float64)
    scene_cut_mask = (hist_diffs >= preset.scene_cut_threshold) | np.array([m.is_soft_cut for m in metrics], dtype=bool)

    k_sz = min(5, max(1, int(round(preset.sample_fps * 0.35))))
    smooth_motion = np.convolve(motion_arr, np.ones(k_sz) / k_sz, mode="same") if k_sz > 1 else motion_arr.copy()

    burst_thresh = max(preset.abs_motion_floor, float(np.median(smooth_motion) + 0.85 * np.std(smooth_motion)))
    bridge_gap = max(2, int(round(preset.sample_fps * 0.45)))
    active_mask = (smooth_motion >= burst_thresh) & (~scene_cut_mask)

    burst_ranges: List[Tuple[int, int, float, str]] = []
    i = 0
    while i < n:
        if active_mask[i]:
            j = i
            while j + 1 < n:
                found_next = -1
                for step_k in range(1, bridge_gap + 1):
                    cand_j = j + step_k
                    if cand_j >= n or scene_cut_mask[cand_j]:
                        break
                    if active_mask[cand_j]:
                        found_next = cand_j
                        break
                if found_next < 0:
                    break
                j = found_next

            valid_roi_cnt = sum(1 for k in range(i, j + 1) if (not metrics[k].is_blur) and metrics[k].motion_bbox is not None)
            dur = metrics[j].timestamp - metrics[i].timestamp
            if dur >= preset.min_burst_duration and valid_roi_cnt >= 3:
                energy = float(np.sum(smooth_motion[i:j + 1]))
                tags = ["高能连续动作"]
                if preset.subtitle_guided and cues:
                    ov = cues_overlapping(cues, metrics[i].timestamp, metrics[j].timestamp)
                    qhits = sorted({q for c in ov for q in c.query_hits})
                    kws = sorted({kw for c in ov for kw in c.matched_keywords})
                    if qhits:
                        energy *= 1.80
                        tags.append(f"提问命中（{'/'.join(qhits[:2])}）")
                    elif kws:
                        energy *= 1.45
                        tags.append(f"字幕关键词（{'/'.join(kws[:2])}）")
                if preset.audio_guided and audio_peaks_in(audio, metrics[i].timestamp, metrics[j].timestamp):
                    energy *= 1.30
                    tags.append("音频波峰")
                burst_ranges.append((i, j, energy, " + ".join(tags)))
            i = j + 1
        else:
            i += 1

    total_cuts = int(video_info.get("hard_cuts_count", 0)) + int(video_info.get("soft_cuts_count", 0))
    if not preset.allow_grids:
        max_grids = 0
    elif max_images >= 6 and total_cuts >= 12:
        # 高密度快剪视频限制拼图占比，把更多名额留给分散覆盖各镜头的高清单帧
        max_grids = max(1, min(4, max_images // 3))
    else:
        max_grids = max(1, max_images // 2) if max_images >= 2 else 1
    selected_bursts = sorted(burst_ranges, key=lambda x: x[2], reverse=True)[:max_grids] if max_grids > 0 else []
    selected_bursts.sort(key=lambda x: x[0])

    planned_grids: List[DigestItem] = []
    covered_mask = np.zeros(n, dtype=bool)
    ignore_bands = video_info.get("ignore_bands") or ()

    def local_visual_diff(m_a: FrameMetric, m_b: FrameMetric) -> float:
        if m_a.small_gray is not None and m_b.small_gray is not None:
            d = compute_masked_absdiff(m_a.small_gray, m_b.small_gray, ignore_bands=ignore_bands)
        elif m_a.thumb_gray is not None and m_b.thumb_gray is not None:
            ta, tb = m_a.thumb_gray, m_b.thumb_gray
            if ta.shape != tb.shape:
                tb = cv2.resize(tb, (ta.shape[1], ta.shape[0]), interpolation=cv2.INTER_AREA)
            d = cv2.absdiff(ta, tb)
            if ignore_bands:
                th = d.shape[0]
                for y1, y2 in ignore_bands:
                    d[max(0, int(th * y1)):min(th, int(th * y2)), :] = 0
        else:
            return hist_distance(m_a.hist, m_b.hist)
        clean = np.where(d >= 24, d, 0).astype(np.uint8)
        flat = clean.ravel()
        top_k = max(1, int(flat.size * 0.025))
        return float(np.mean(np.partition(flat, -top_k)[-top_k:])) / 255.0

    # slides 翻页模式：补充检测同背景板 PPT 仅文字/图表变更的翻页边界
    if preset.name == "slides":
        for k in range(1, n):
            if scene_cut_mask[k] or metrics[k].is_blur:
                continue
            prev_k = k - 1
            while prev_k > 0 and metrics[prev_k].is_blur:
                prev_k -= 1
            if local_visual_diff(metrics[prev_k], metrics[k]) >= 0.055:
                scene_cut_mask[k] = True

    for bi, (s_i, e_i, b_energy, reason) in enumerate(selected_bursts):
        left_limit = 0
        for k in range(s_i, 0, -1):
            if scene_cut_mask[k] or covered_mask[k - 1]:
                left_limit = k
                break
        right_limit = n - 1
        next_s = selected_bursts[bi + 1][0] - 1 if bi + 1 < len(selected_bursts) else n - 1
        for k in range(e_i + 1, min(n, next_s + 1)):
            if scene_cut_mask[k]:
                right_limit = k - 1
                break
            right_limit = k

        exp_s, exp_e = s_i, e_i
        while (metrics[exp_e].timestamp - metrics[exp_s].timestamp) < preset.min_grid_span:
            moved = False
            if exp_s > left_limit:
                exp_s -= 1
                moved = True
            if (metrics[exp_e].timestamp - metrics[exp_s].timestamp) < preset.min_grid_span and exp_e < right_limit:
                exp_e += 1
                moved = True
            if not moved:
                break

        covered_mask[exp_s:exp_e + 1] = True
        sub_metrics = [metrics[k] for k in range(exp_s, exp_e + 1) if not metrics[k].is_blur] or list(metrics[exp_s:exp_e + 1])

        span_dur = max(0.01, sub_metrics[-1].timestamp - sub_metrics[0].timestamp)
        effective_samples = min(len(sub_metrics), max(2, int(span_dur / 0.16) + 1))
        rows, cols = choose_optimal_grid_layout(video_info["width"], video_info["height"], effective_samples, grid_spec)
        bins = np.array_split(np.arange(len(sub_metrics)), min(rows * cols, len(sub_metrics)))
        chosen_pairs = [pick_best_metric([sub_metrics[idx] for idx in b], quality_weight=0.28) for b in bins if len(b) > 0]
        chosen = [p[0] for p in chosen_pairs]
        avg_fq = round(sum(p[1] for p in chosen_pairs) / max(1, len(chosen_pairs)), 1)
        g_st, g_et = chosen[0].timestamp, chosen[-1].timestamp
        g_cues = cues_overlapping(cues, g_st, g_et) if (preset.subtitle_guided and cues) else []
        g_peaks = audio_peaks_in(audio, g_st, g_et) if preset.audio_guided else []
        g_tags = tags_overlapping(visual_tags, g_st, g_et)
        g_sc100, g_bd = score_digest_candidate(
            weights=eff_weights,
            hist_diff=max((m.hist_diff for m in sub_metrics), default=0.0),
            shot_dur=max(0.2, g_et - g_st),
            frame_quality=avg_fq / 100.0,
            motion_val=max((m.local_motion for m in sub_metrics), default=0.0),
            dwell_val=max((m.dwell_change for m in sub_metrics), default=0.0),
            burst_energy=float(b_energy),
            audio_peaks=g_peaks,
            ov_cues=g_cues,
            ov_tags=g_tags,
            bm25_local_max=_bm25_at(g_st, g_et),
            is_grid=True,
        )
        if g_tags and "画面花字" not in reason:
            reason = f"{reason} + 画面花字（{g_tags[0].text[:10]}）"

        planned_grids.append(
            DigestItem(
                kind="grid",
                start_time=g_st,
                end_time=g_et,
                frame_indices=[m.frame_idx for m in chosen],
                timestamps=[m.timestamp for m in chosen],
                grid_rows=rows,
                grid_cols=cols,
                roi_boxes=[m.motion_bbox for m in chosen],
                description=f"时序动作拼图 ({rows}×{cols}，共 {len(chosen)} 帧)",
                trigger_reason=reason,
                priority_score=round(max(2.5, g_sc100 / 12.0 + 1.5), 3),
                high_detail=True,
                score_100=g_sc100,
                score_breakdown=g_bd,
                frame_quality=avg_fq,
                mmr_diversity=1.0,
            )
        )

    shot_ids = np.cumsum(scene_cut_mask.astype(np.int32))
    steady_shots: List[Tuple[int, int]] = []
    idx = 0
    while idx < n:
        if not covered_mask[idx]:
            end_i = idx
            while end_i + 1 < n and not covered_mask[end_i + 1] and not scene_cut_mask[end_i + 1]:
                end_i += 1
            if metrics[end_i].timestamp - metrics[idx].timestamp >= 0.25 or not planned_grids:
                steady_shots.append((idx, end_i))
            idx = end_i + 1
        else:
            idx += 1

    kf_budget = max(1, max_images - len(planned_grids))
    unique_candidates: List[Tuple[float, DigestItem, FrameMetric]] = []
    revisit_items: List[DigestItem] = []
    seen_pool: List[Tuple[DigestItem, FrameMetric, int]] = []

    metric_by_fidx: Dict[int, FrameMetric] = {m.frame_idx: m for m in metrics}
    grid_endpoints: List[FrameMetric] = []
    for g in planned_grids:
        for fi in (g.frame_indices[0], g.frame_indices[-1]):
            gm = metric_by_fidx.get(fi)
            if gm is not None:
                grid_endpoints.append(gm)

    def _is_solid_card(m: FrameMetric) -> bool:
        if m.small_gray is not None:
            g = m.small_gray
            return float(np.mean(g < 48)) >= 0.52 or float(np.mean(g > 228)) >= 0.52
        return m.dark_ratio >= 0.52 or m.white_ratio >= 0.52

    for s_i, e_i in steady_shots:
        shot_metrics = metrics[s_i:e_i + 1]
        rep, rep_fq = pick_best_metric(shot_metrics, quality_weight=0.38)
        cur_shot_id = int(shot_ids[s_i])
        shot_dur = metrics[e_i].timestamp - metrics[s_i].timestamp

        # 跳过紧邻已有拼图首/尾格且画面高度重复的静态碎片（避免 keyframe 重复 grid #1 / #N）
        dup_with_grid = False
        for gm in grid_endpoints:
            if abs(rep.timestamp - gm.timestamp) <= 1.0:
                if hist_distance(rep.hist, gm.hist) < max(preset.dedup_threshold, 0.18):
                    if local_visual_diff(rep, gm) < 0.065:
                        dup_with_grid = True
                        break
        if dup_with_grid:
            continue

        matched_item: Optional[DigestItem] = None
        if preset.global_dedup and seen_pool:
            rep_solid = _is_solid_card(rep)
            for prev_it, prev_m, prev_sid in seen_pool:
                if hist_distance(rep.hist, prev_m.hist) < preset.dedup_threshold:
                    ldiff = local_visual_diff(rep, prev_m)
                    if cur_shot_id != prev_sid:
                        # 跨镜头去重统一校验局部像素差，防止切回同背景时误杀新道具/新板书/新文字卡
                        if preset.name == "slides":
                            if ldiff >= 0.045:
                                continue
                        elif rep_solid or _is_solid_card(prev_m):
                            if ldiff >= 0.085:
                                continue
                        elif ldiff >= 0.115:
                            continue
                        matched_item = prev_it
                        break
                    if ldiff < 0.045:
                        matched_item = prev_it
                        break

        if matched_item is not None:
            revisit_items.append(
                DigestItem(
                    kind="revisit",
                    start_time=metrics[s_i].timestamp,
                    end_time=metrics[e_i].timestamp,
                    frame_indices=[rep.frame_idx],
                    timestamps=[rep.timestamp],
                    anchor_hist=rep.hist,
                    description="重复切回镜头（已自动去重省流）",
                    trigger_reason=f"与 {format_timestamp(matched_item.start_time, False)} 画面高度相似",
                )
            )
            continue

        tags: List[str] = []
        has_q_or_kw = False
        ov_cues: List[SubtitleCue] = []
        if preset.subtitle_guided and cues:
            ov_cues = cues_overlapping(cues, metrics[s_i].timestamp, metrics[e_i].timestamp)
            qhits = sorted({q for c in ov_cues for q in c.query_hits})
            kws = sorted({kw for c in ov_cues for kw in c.matched_keywords})
            if qhits:
                has_q_or_kw = True
                tags.append(f"提问命中（{'/'.join(qhits[:2])}）")
            elif kws:
                has_q_or_kw = True
                tags.append(f"字幕关键词（{'/'.join(kws[:2])}）")
        ov_peaks = audio_peaks_in(audio, metrics[s_i].timestamp, metrics[e_i].timestamp) if preset.audio_guided else []
        if ov_peaks:
            tags.append("音频波峰")
        ov_vtags = tags_overlapping(visual_tags, metrics[s_i].timestamp, metrics[e_i].timestamp)
        if ov_vtags:
            vt_q = sorted({q for vt in ov_vtags for q in vt.query_hits})
            if vt_q:
                has_q_or_kw = True
                tags.append(f"花字命中（{'/'.join(vt_q[:2])}）")
            else:
                tags.append(f"画面花字（{ov_vtags[0].text[:10]}）")
        max_dw = max((m.dwell_change for m in shot_metrics), default=0.0)
        if max_dw >= 0.14 and not ov_vtags:
            tags.append("驻留新元素")

        sc100, bd = score_digest_candidate(
            weights=eff_weights,
            hist_diff=max(float(metrics[s_i].hist_diff), float(rep.hist_diff)),
            shot_dur=shot_dur,
            frame_quality=rep_fq / 100.0,
            motion_val=max((m.local_motion for m in shot_metrics), default=0.0),
            dwell_val=max_dw,
            burst_energy=0.0,
            audio_peaks=ov_peaks,
            ov_cues=ov_cues,
            ov_tags=ov_vtags,
            bm25_local_max=_bm25_at(metrics[s_i].timestamp, metrics[e_i].timestamp),
            is_grid=False,
        )
        weight = max(0.8, sc100 / 10.0) + (2.4 if has_q_or_kw else 0.0)

        is_hd_kf = bool(preset.name == "slides" or has_q_or_kw or _is_solid_card(rep))
        reason = ("重点镜头 + " + " + ".join(tags)) if tags else "独立镜头高清定场帧"
        item = DigestItem(
            kind="keyframe",
            start_time=rep.timestamp,
            end_time=rep.timestamp,
            frame_indices=[rep.frame_idx],
            timestamps=[rep.timestamp],
            anchor_hist=rep.hist,
            description="高清重点单帧（保留文字与微细节）" if is_hd_kf else "定场单帧（Tile-Aware 768px 紧凑版）",
            trigger_reason=reason,
            priority_score=round(float(weight), 3),
            high_detail=is_hd_kf,
            score_100=sc100,
            score_breakdown=bd,
            frame_quality=rep_fq,
        )
        seen_pool.append((item, rep, cur_shot_id))
        unique_candidates.append((weight, item, rep))

    # 补充 1：高能字幕 / 提问命中锚点帧
    if len(unique_candidates) < kf_budget and preset.subtitle_guided and cues:
        ordered_cues = sorted(cues, key=lambda c: (len(c.query_hits), len(c.matched_keywords)), reverse=True)
        for c in ordered_cues:
            if len(unique_candidates) >= kf_budget or not c.is_highlight:
                break
            mid_t = 0.5 * (c.start + c.end)
            if any(it.start_time - 1.2 <= mid_t <= it.end_time + 1.2 for it in ([x[1] for x in unique_candidates] + planned_grids)):
                continue
            win = [m for m in metrics if c.start <= m.timestamp <= c.end]
            if not win:
                continue
            rep, rep_fq = pick_best_metric(win, quality_weight=0.35)
            if preset.global_dedup and any(
                hist_distance(rep.hist, pm.hist) < preset.dedup_threshold and local_visual_diff(rep, pm) < 0.045
                for _, pm, _ in seen_pool
            ):
                continue
            ov_vtags = tags_overlapping(visual_tags, c.start, c.end)
            sc100, bd = score_digest_candidate(
                weights=eff_weights,
                hist_diff=float(rep.hist_diff),
                shot_dur=max(0.5, c.end - c.start),
                frame_quality=rep_fq / 100.0,
                motion_val=float(rep.local_motion),
                dwell_val=float(rep.dwell_change),
                burst_energy=0.0,
                audio_peaks=audio_peaks_in(audio, c.start, c.end) if preset.audio_guided else [],
                ov_cues=[c],
                ov_tags=ov_vtags,
                bm25_local_max=max(float(c.bm25_score), _bm25_at(c.start, c.end)),
                is_grid=False,
            )
            if c.query_hits:
                reason = f"提问关键词触发（{'/'.join(c.query_hits[:2])}）"
                w_sc = max(4.0, sc100 / 10.0 + 2.0)
            else:
                reason = f"字幕关键词触发（{'/'.join(c.matched_keywords[:2])}）"
                w_sc = max(2.2, sc100 / 10.0 + 0.6)
            item = DigestItem(
                kind="keyframe",
                start_time=rep.timestamp,
                end_time=rep.timestamp,
                frame_indices=[rep.frame_idx],
                timestamps=[rep.timestamp],
                anchor_hist=rep.hist,
                description="字幕锚点高清帧",
                trigger_reason=reason,
                priority_score=round(float(w_sc), 3),
                high_detail=True,
                score_100=sc100,
                score_breakdown=bd,
                frame_quality=rep_fq,
            )
            seen_pool.append((item, rep, -1))
            unique_candidates.append((w_sc, item, rep))

    # 补充 2：长空窗补帧（优先：次级动作波峰 -> 音频突变波峰 -> 局部细节变化最显著帧）
    selected_metric_refs: List[FrameMetric] = [x[2] for x in unique_candidates]
    for g in planned_grids:
        for fi in (g.frame_indices[0], g.frame_indices[-1]):
            m_hit = next((m for m in metrics if m.frame_idx == fi), None)
            if m_hit is not None:
                selected_metric_refs.append(m_hit)

    t_start_all, t_end_all = metrics[0].timestamp, metrics[-1].timestamp
    tried_gaps: List[Tuple[float, float]] = []
    while len(unique_candidates) < kf_budget:
        occupied = sorted(
            [(it.start_time, it.end_time) for it in ([x[1] for x in unique_candidates] + planned_grids + revisit_items)],
            key=lambda p: p[0],
        )
        gaps: List[Tuple[float, float, float]] = []
        cursor = t_start_all
        for os_t, oe_t in occupied:
            if os_t - cursor >= preset.min_gap_to_fill:
                gaps.append((os_t - cursor, cursor, os_t))
            cursor = max(cursor, oe_t)
        if t_end_all - cursor >= preset.min_gap_to_fill:
            gaps.append((t_end_all - cursor, cursor, t_end_all))

        gaps = [g for g in gaps if not any(abs(g[1] - tg[0]) < 0.2 and abs(g[2] - tg[1]) < 0.2 for tg in tried_gaps)]
        if not gaps:
            break

        gaps.sort(key=lambda g: g[0], reverse=True)
        _, gs, ge = gaps[0]
        tried_gaps.append((gs, ge))

        span = ge - gs
        left_pad = min(0.20, span * 0.10) if gs <= t_start_all + 0.05 else min(0.95, span * 0.28)
        right_pad = min(0.20, span * 0.10) if ge >= t_end_all - 0.05 else min(0.95, span * 0.28)
        pool = [m for m in metrics if (gs + left_pad <= m.timestamp <= ge - right_pad) and not m.is_blur]
        if not pool:
            continue

        peak_m = max(pool, key=lambda m: m.local_motion)
        a_peaks = audio_peaks_in(audio, gs + left_pad, ge - right_pad, pad=0.0) if preset.audio_guided else []
        if peak_m.local_motion >= preset.abs_motion_floor:
            near_pk = [m for m in pool if abs(m.timestamp - peak_m.timestamp) <= 0.25] or [peak_m]
            cand_m = pick_sharpest_metric(near_pk)
            gap_reason = "长空窗次级动作波峰补帧"
        elif a_peaks:
            best_ap = max(a_peaks, key=lambda p: p.onset)
            near_win = [m for m in pool if abs(m.timestamp - best_ap.timestamp) <= 0.35] or pool
            cand_m = pick_sharpest_metric(near_win)
            gap_reason = f"长空窗音频高能补帧（{best_ap.label}）"
        else:
            mid_pool = [m for m in pool if gs + (ge - gs) * 0.25 <= m.timestamp <= ge - (ge - gs) * 0.25] or pool
            if len(mid_pool) > 24:
                step_idxs = np.linspace(0, len(mid_pool) - 1, 24, dtype=int)
                mid_pool = [mid_pool[int(si)] for si in step_idxs]
            cand_m = max(mid_pool, key=lambda m: min((local_visual_diff(m, rm) for rm in selected_metric_refs), default=0.0))
            gap_reason = "长空窗细节演变补帧"

        min_ldiff = min((local_visual_diff(cand_m, rm) for rm in selected_metric_refs), default=1.0)
        if min_ldiff < 0.045 and cand_m.local_motion < preset.abs_motion_floor * 1.4:
            continue

        g_fq = round(max(10.0, min(100.0, 52.0 + 48.0 * float(getattr(cand_m, "quality_score", 0.5)))), 1)
        g_cues_gap = cues_overlapping(cues, cand_m.timestamp - 0.8, cand_m.timestamp + 0.8) if cues else []
        g_vtags_gap = tags_overlapping(visual_tags, cand_m.timestamp - 1.2, cand_m.timestamp + 1.2)
        g_sc100, g_bd = score_digest_candidate(
            weights=eff_weights,
            hist_diff=float(cand_m.hist_diff),
            shot_dur=max(0.5, min(4.0, ge - gs)),
            frame_quality=g_fq / 100.0,
            motion_val=float(cand_m.local_motion),
            dwell_val=float(cand_m.dwell_change),
            burst_energy=0.0,
            audio_peaks=a_peaks,
            ov_cues=g_cues_gap,
            ov_tags=g_vtags_gap,
            bm25_local_max=_bm25_at(gs, ge),
            is_grid=False,
        )
        item = DigestItem(
            kind="keyframe",
            start_time=cand_m.timestamp,
            end_time=cand_m.timestamp,
            frame_indices=[cand_m.frame_idx],
            timestamps=[cand_m.timestamp],
            anchor_hist=cand_m.hist,
            description="定场单帧（补齐空窗细节）",
            trigger_reason=gap_reason,
            priority_score=round(max(1.2, g_sc100 / 12.0), 3),
            high_detail=bool(preset.name == "slides"),
            score_100=g_sc100,
            score_breakdown=g_bd,
            frame_quality=g_fq,
        )
        unique_candidates.append((max(1.2, g_sc100 / 12.0), item, cand_m))
        selected_metric_refs.append(cand_m)

    # MMR（最大边际相关性）× 时间覆盖度 联合选帧：兼顾重要度、时间分散与视觉多样性去重
    selected_kfs = select_keyframes_mmr(
        candidates=unique_candidates,
        kf_budget=kf_budget,
        planned_grids=planned_grids,
        grid_metrics=grid_endpoints,
        t_start_all=t_start_all,
        t_end_all=t_end_all,
        max_images=max_images,
        mmr_lambda=mmr_lambda,
    )

    all_items = planned_grids + selected_kfs + revisit_items
    all_items.sort(key=lambda it: it.start_time)
    return all_items


# ============================================================================
# 第四阶段：高清渲染 + 多区间放大镜精读 (--zoom)
# ============================================================================

def draw_badge_on_bgr(
    bgr: np.ndarray,
    label: str,
    roi_norm: Optional[Tuple[float, float, float, float]] = None,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    out = bgr.copy()
    if roi_norm is not None:
        rx, ry, rw, rh = roi_norm
        pad = 0.012
        cv2.rectangle(
            out,
            (max(0, int((rx - pad) * w)), max(0, int((ry - pad) * h))),
            (min(w - 1, int((rx + rw + pad) * w)), min(h - 1, int((ry + rh + pad) * h))),
            (35, 55, 255),
            max(2, int(round(min(w, h) * 0.006))),
        )

    pil_img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img, "RGBA")
    font_size = max(15, min(32, int(round(min(w, h) * 0.052))))
    font = load_cjk_font(font_size)
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px, py = int(font_size * 0.42), int(font_size * 0.25)
    margin = max(6, int(min(w, h) * 0.02))

    draw.rounded_rectangle(
        (margin, margin, margin + tw + px * 2, margin + th + py * 2),
        radius=6, fill=(0, 0, 0, 200), outline=(255, 215, 0, 235), width=2,
    )
    draw.text((margin + px, margin + py - bbox[1]), label, font=font, fill=(255, 255, 255, 255))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def parse_crop_box(spec: str) -> Tuple[float, float, float, float]:
    """解析 --zoom-crop 归一化裁剪框 'x1,y1,x2,y2'（范围 [0, 1]，宽高均 >= 0.05）。"""
    parts = [p.strip() for p in str(spec or "").split(",")]
    if len(parts) != 4:
        raise ValueError(f"--zoom-crop 格式应为 'x1,y1,x2,y2'（4 个 0~1 小数），当前为: {spec!r}")
    try:
        x1, y1, x2, y2 = (float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"--zoom-crop 包含非法数值: {spec!r}") from exc
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError(f"--zoom-crop 不能包含 NaN/Inf: {spec!r}")
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"--zoom-crop 必须满足 0<=x1<x2<=1 且 0<=y1<y2<=1，当前为: {spec!r}")
    if (x2 - x1) < 0.05 or (y2 - y1) < 0.05:
        raise ValueError(f"--zoom-crop 宽高比例均需 >= 0.05，当前为: {spec!r}")
    return (round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4))


def fit_single_frame_to_tiles(
    w: int,
    h: int,
    high_detail: bool = False,
    max_single_edge: int = 1536,
    tile_size: int = 768,
) -> Tuple[int, int]:
    """
    Tile-Aware 单帧尺寸求解器（严格 math.floor 向下取整，绝不越过 768/1536 瓦片悬崖线）：
    - 普通非文字定场帧 (high_detail=False)：严格锁入 768×768（1 瓦片 = 258 tok）；
    - 文字/重点高细节帧 (high_detail=True)：横屏锁入 1536×768（2 瓦片），竖屏锁入 768×1536（2 瓦片），
      接近正方形锁入 1536×1536（仅缩小不放大）。
    """
    w = max(1, int(w))
    h = max(1, int(h))
    if not high_detail or max_single_edge <= tile_size:
        cap = min(tile_size, max(64, int(max_single_edge)))
        max_w, max_h = cap, cap
    else:
        cap = min(tile_size * 2, max(tile_size, int(max_single_edge)))
        ratio = h / float(w)
        if ratio <= 0.68:
            max_w, max_h = cap, tile_size
        elif ratio >= 1.47:
            max_w, max_h = tile_size, cap
        else:
            max_w, max_h = cap, cap

    scale = min(1.0, max_w / float(w), max_h / float(h))
    nw = max(1, min(max_w, int(math.floor(w * scale))))
    nh = max(1, min(max_h, int(math.floor(h * scale))))
    return nw, nh


def solve_tile_aware_canvas(
    w0: int,
    h0: int,
    rows: int,
    cols: int,
    gap: int = 4,
    max_edge: int = 1536,
    tile_size: int = 768,
) -> Tuple[int, int, int, int]:
    """
    Tile-Aware 拼图/接触表反向画布求解器（无独立 48px 装饰顶栏，严格 math.floor 防越界）：
    - 黄金公倍数 768 / 1536 同时对齐 Gemini (2×768)、OpenAI (3×512) 与 Claude (<=1568)。
    - 横屏宽画布 (raw_ratio <= 0.65) 锁入 1536×768（2 瓦片 = 516 tok，较旧版 6 瓦片立省 66.7%）；
    - 极窄高画布 (raw_ratio >= 1.55) 锁入 768×1536（2 瓦片 = 516 tok）；
    - 其余布局（如 3×2 横屏、2×4 竖屏）锁入 1536×1536（4 瓦片 = 1,032 tok）。
    返回 (cell_w, cell_h, canvas_w, canvas_h)。
    """
    w0 = max(1, int(w0))
    h0 = max(1, int(h0))
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    gap = max(0, int(gap))

    if max_edge <= tile_size:
        cap = max(64, int(max_edge))
        max_w, max_h = cap, cap
    else:
        cap = min(tile_size * 2, max(tile_size, int(max_edge)))
        raw_ratio = (rows * h0) / max(1.0, float(cols * w0))
        if raw_ratio <= 0.65:
            max_w, max_h = cap, tile_size
        elif raw_ratio >= 1.55:
            max_w, max_h = tile_size, cap
        else:
            max_w, max_h = cap, cap

    avail_w = max(cols * 16, max_w - (cols + 1) * gap)
    avail_h = max(rows * 16, max_h - (rows + 1) * gap)
    scale = min(1.0, avail_w / float(cols * w0), avail_h / float(rows * h0))
    cell_w = max(16, int(math.floor(w0 * scale)))
    cell_h = max(16, int(math.floor(h0 * scale)))
    canvas_w = cols * cell_w + (cols + 1) * gap
    canvas_h = rows * cell_h + (rows + 1) * gap
    if canvas_w > max_w:
        cell_w = max(16, cell_w - int(math.ceil((canvas_w - max_w) / float(cols))))
        canvas_w = cols * cell_w + (cols + 1) * gap
    if canvas_h > max_h:
        cell_h = max(16, cell_h - int(math.ceil((canvas_h - max_h) / float(rows))))
        canvas_h = rows * cell_h + (rows + 1) * gap
    return cell_w, cell_h, canvas_w, canvas_h


def _estimate_item_tile768_tokens(
    it: DigestItem,
    vw: int,
    vh: int,
    max_single_edge: int = 1536,
    max_grid_edge: int = 1536,
) -> int:
    """预估单个 DigestItem 渲染后的 Gemini 768 瓦片视觉 Token 数。"""
    if it.kind == "keyframe":
        nw, nh = fit_single_frame_to_tiles(vw, vh, high_detail=it.high_detail, max_single_edge=max_single_edge)
        return _tile_tokens(nw, nh, tile_size=768, tok_per_tile=258)
    if it.kind == "grid":
        cnt = max(1, len(it.frame_indices))
        rows = it.grid_rows or 2
        cols = it.grid_cols or int(math.ceil(cnt / float(rows)))
        _, _, cw, ch = solve_tile_aware_canvas(vw, vh, rows, cols, gap=4, max_edge=max_grid_edge)
        return _tile_tokens(cw, ch, tile_size=768, tok_per_tile=258)
    return 0


def apply_visual_token_budget(
    items: List[DigestItem],
    vw: int,
    vh: int,
    token_budget: int,
    max_single_edge: int = 1536,
    max_grid_edge: int = 1536,
    force_high_detail: bool = False,
) -> Tuple[List[DigestItem], dict]:
    """
    基于 768 瓦片视觉 Token 预算的贪心背包控制：
    1. 若未超预算，原样保留；
    2. 超预算时先将低优先级 high_detail keyframe 降档为 768px（1 瓦片）；
    3. 仍超预算时按 priority_score / cost_tokens 性价比挑选最高价值图项（至少保留 1 张），保持时间有序。
    """
    budget = max(258, int(token_budget))
    renderable = [it for it in items if it.kind in ("keyframe", "grid")]
    revisits = [it for it in items if it.kind == "revisit"]
    if not renderable:
        return items, {"budget": budget, "estimated_visual_tokens": 0, "dropped_count": 0, "downgraded_count": 0}

    def _total_cost(seq: Sequence[DigestItem]) -> int:
        return sum(_estimate_item_tile768_tokens(it, vw, vh, max_single_edge, max_grid_edge) for it in seq)

    initial_cost = _total_cost(renderable)
    downgraded = 0
    if initial_cost > budget and not force_high_detail:
        # 优先降档优先级较低的高细节单帧（516 -> 258 tok）
        hd_kfs = sorted(
            [it for it in renderable if it.kind == "keyframe" and it.high_detail],
            key=lambda it: it.priority_score,
        )
        for it in hd_kfs:
            if _total_cost(renderable) <= budget:
                break
            it.high_detail = False
            downgraded += 1

    if _total_cost(renderable) <= budget:
        final_cost = _total_cost(renderable)
        return items, {
            "budget": budget,
            "initial_visual_tokens": initial_cost,
            "estimated_visual_tokens": final_cost,
            "dropped_count": 0,
            "downgraded_count": downgraded,
        }

    # 按性价比（priority_score / tokens）贪心装包，保底保留 1 张最高分项
    scored = []
    for it in renderable:
        cost = max(258, _estimate_item_tile768_tokens(it, vw, vh, max_single_edge, max_grid_edge))
        ratio = max(0.05, float(it.priority_score)) / (cost / 258.0)
        scored.append((ratio, float(it.priority_score), cost, it))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

    kept: List[DigestItem] = []
    used = 0
    for _, _, cost, it in scored:
        if used + cost <= budget:
            kept.append(it)
            used += cost
    if not kept:
        # 预算极紧时保留优先级最高的 1 项
        best_it = max(renderable, key=lambda it: it.priority_score)
        if best_it.kind == "keyframe":
            best_it.high_detail = False
        kept = [best_it]
        used = _estimate_item_tile768_tokens(best_it, vw, vh, max_single_edge, max_grid_edge)

    dropped = len(renderable) - len(kept)
    out = kept + revisits
    out.sort(key=lambda it: it.start_time)
    return out, {
        "budget": budget,
        "initial_visual_tokens": initial_cost,
        "estimated_visual_tokens": used,
        "dropped_count": dropped,
        "downgraded_count": downgraded,
    }


def render_digest_images(
    video_path: Path,
    items: List[DigestItem],
    images_dir: Path,
    max_single_edge: int = 1536,
    max_grid_edge: int = 1536,
    highlight_roi: bool = True,
    dedup_ref_max_dist: float = 0.22,
    prefetched_frames: Optional[Dict[int, np.ndarray]] = None,
    force_high_detail_keyframes: bool = False,
) -> List[DigestItem]:
    images_dir.mkdir(parents=True, exist_ok=True)
    renderable = [it for it in items if it.kind in ("keyframe", "grid")]
    needed_all = [fi for it in renderable for fi in it.frame_indices]
    if prefetched_frames is not None:
        missing = [fi for fi in needed_all if fi not in prefetched_frames]
        frame_map = dict(prefetched_frames)
        if missing:
            frame_map.update(extract_exact_frames(video_path, missing))
    else:
        frame_map = extract_exact_frames(video_path, needed_all)

    rendered_kfs: List[Tuple[str, np.ndarray]] = []
    seq_no = 1
    out_items: List[DigestItem] = []

    for it in items:
        if it.kind == "revisit":
            if rendered_kfs and it.anchor_hist is not None:
                best_fn, best_h = min(rendered_kfs, key=lambda p: hist_distance(it.anchor_hist, p[1]))
                if hist_distance(it.anchor_hist, best_h) <= dedup_ref_max_dist:
                    it.revisit_ref = best_fn
            out_items.append(it)
            continue

        frames = [frame_map[fi] for fi in it.frame_indices if fi in frame_map]
        if not frames:
            continue

        if it.kind == "keyframe":
            raw = frames[0]
            h, w = raw.shape[:2]
            use_hd = bool(force_high_detail_keyframes or it.high_detail)
            nw, nh = fit_single_frame_to_tiles(w, h, high_detail=use_hd, max_single_edge=max_single_edge)
            if nw < w or nh < h:
                raw = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA)
            fname = f"{seq_no:02d}_keyframe_{safe_ts_slug(it.start_time)}.jpg"
            imwrite_unicode(images_dir / fname, draw_badge_on_bgr(raw, f"重点帧 | {format_timestamp(it.start_time)}"), quality=92)
            it.image_filename = fname
            if it.anchor_hist is not None:
                rendered_kfs.append((fname, it.anchor_hist))
            out_items.append(it)
            seq_no += 1

        elif it.kind == "grid":
            count = len(frames)
            rows = it.grid_rows or 2
            cols = it.grid_cols or int(math.ceil(count / rows))
            # 裁掉全空尾行（如 --zoom-frames 2 选中 2x2 布局时自动收缩为 1x2，避免底部大片黑边浪费瓦片）
            rows = max(1, min(rows, int(math.ceil(count / float(max(1, cols))))))
            it.grid_rows = rows
            it.grid_cols = cols
            h0, w0 = frames[0].shape[:2]
            gap = 4
            cell_w, cell_h, canvas_w, canvas_h = solve_tile_aware_canvas(
                w0, h0, rows, cols, gap=gap, max_edge=max_grid_edge
            )
            canvas = np.full((canvas_h, canvas_w, 3), 22, dtype=np.uint8)

            for k, frm in enumerate(frames):
                r, c = divmod(k, cols)
                if r >= rows:
                    break
                resized = cv2.resize(frm, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
                roi = it.roi_boxes[k] if (highlight_roi and it.roi_boxes and k < len(it.roi_boxes)) else None
                cell_img = draw_badge_on_bgr(resized, f"#{k + 1}  {format_timestamp(it.timestamps[k])}", roi_norm=roi)
                y1, x1 = gap + r * (cell_h + gap), gap + c * (cell_w + gap)
                canvas[y1:y1 + cell_h, x1:x1 + cell_w] = cell_img

            fname = f"{seq_no:02d}_grid{rows}x{cols}_{safe_ts_slug(it.start_time)}-{safe_ts_slug(it.end_time)}.jpg"
            imwrite_unicode(images_dir / fname, canvas, quality=90)
            it.image_filename = fname
            out_items.append(it)
            seq_no += 1

    return out_items


def render_contact_sheet(
    video_path: Path,
    entries: Sequence[Tuple[int, str]],
    out_path: Path,
    header_title: str,
    is_vertical: bool = False,
    max_canvas_edge: int = 1536,
    prefetched_frames: Optional[Dict[int, np.ndarray]] = None,
) -> Optional[Path]:
    """将若干 (frame_idx, badge_label) 渲染为 Tile-Aware 无顶栏高信息密度总览接触表 (Contact Sheet)。"""
    _ = header_title  # 标题信息保留在 Markdown 清单中，释放顶栏像素避免越过 768px 瓦片线
    if not entries:
        return None
    needed = [fi for fi, _ in entries]
    if prefetched_frames is not None:
        missing = [fi for fi in needed if fi not in prefetched_frames]
        fmap = dict(prefetched_frames)
        if missing:
            fmap.update(extract_exact_frames(video_path, missing))
    else:
        fmap = extract_exact_frames(video_path, needed)
    valid = [(fmap[fi], lbl) for fi, lbl in entries if fi in fmap]
    if not valid:
        return None

    count = len(valid)
    if is_vertical:
        cols = min(count, 6 if count > 12 else (5 if count > 8 else 4))
    else:
        cols = min(count, 5 if count > 16 else (4 if count > 6 else 3))
    rows = max(1, int(math.ceil(count / max(1, cols))))

    h0, w0 = valid[0][0].shape[:2]
    gap = 4
    cell_w, cell_h, canvas_w, canvas_h = solve_tile_aware_canvas(
        w0, h0, rows, cols, gap=gap, max_edge=max_canvas_edge
    )
    canvas = np.full((canvas_h, canvas_w, 3), 20, dtype=np.uint8)

    for k, (frm, lbl) in enumerate(valid):
        r, c = divmod(k, cols)
        if r >= rows:
            break
        resized = cv2.resize(frm, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cell_img = draw_badge_on_bgr(resized, lbl)
        y1 = gap + r * (cell_h + gap)
        x1 = gap + c * (cell_w + gap)
        canvas[y1:y1 + cell_h, x1:x1 + cell_w] = cell_img

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if imwrite_unicode(out_path, canvas, quality=88):
        return out_path
    return None


def build_shot_overview_sheet(
    video_path: Path,
    metrics: Sequence[FrameMetric],
    video_info: dict,
    preset: PresetConfig,
    images_dir: Path,
) -> Optional[str]:
    """
    为高密度快剪（>=14 处转场）或较长视频（>=120s）生成 1 张分镜总览接触表 (00_contact_sheet.jpg)，
    仅多占 1 张图上下文即可让 AI 看清全片 12~20 个独立镜头全貌。
    """
    if not metrics:
        return None
    total_cuts = int(video_info.get("hard_cuts_count", 0)) + int(video_info.get("soft_cuts_count", 0))
    eff_span = float(video_info.get("effective_span") or (metrics[-1].timestamp - metrics[0].timestamp))
    if total_cuts < 14 and eff_span < 120.0:
        return None

    # 切分独立镜头并取每镜头最清晰代表帧
    shots: List[List[FrameMetric]] = []
    cur: List[FrameMetric] = []
    for m in metrics:
        if cur and (m.hist_diff >= preset.scene_cut_threshold or m.is_soft_cut):
            shots.append(cur)
            cur = [m]
        else:
            cur.append(m)
    if cur:
        shots.append(cur)

    target_n = 20 if (total_cuts >= 20 or eff_span >= 300.0) else 16
    reps: List[FrameMetric] = []
    if len(shots) >= 8:
        idxs = sorted({int(x) for x in np.linspace(0, len(shots) - 1, min(target_n, len(shots)), dtype=int)})
        reps = [pick_sharpest_metric(shots[i]) for i in idxs]
    else:
        sharp_pool = [m for m in metrics if not m.is_blur] or list(metrics)
        bins = np.array_split(np.arange(len(sharp_pool)), min(target_n, len(sharp_pool)))
        reps = [pick_sharpest_metric([sharp_pool[int(i)] for i in b]) for b in bins if len(b) > 0]

    if len(reps) < 6:
        return None
    entries = [(m.frame_idx, f"S{i + 1} {format_timestamp(m.timestamp, include_ms=False)}") for i, m in enumerate(reps)]
    fname = "00_contact_sheet.jpg"
    header = (
        f"全片分镜总览表（共 {len(entries)} 格，覆盖 {total_cuts} 处转场 | "
        f"{format_timestamp(metrics[0].timestamp, False)} ~ {format_timestamp(metrics[-1].timestamp, False)}）"
    )
    saved = render_contact_sheet(
        video_path, entries, images_dir / fname, header_title=header, is_vertical=bool(video_info.get("is_vertical"))
    )
    return fname if saved is not None else None


def _compute_macro_scene_shifts(metrics: Sequence[FrameMetric], half_win_sec: float) -> np.ndarray:
    """
    基于前缀和在 O(N) 时间内计算每个采样点前后各 half_win_sec 秒的跨窗口场景阶跃度。
    用于在高密度快剪 vlog 中区分「同店内部快切」与「换店/换场景突变」。
    """
    n = len(metrics)
    shifts = np.zeros(n, dtype=np.float32)
    if n < 6:
        return shifts

    times = np.array([float(m.timestamp) for m in metrics], dtype=np.float64)
    # 1) 颜色直方图滑窗均值 L1 距离（HSV 分布对色温/灯光/室内外换店极敏感）
    has_hist = all(m.hist is not None and m.hist.size == metrics[0].hist.size for m in metrics)
    if has_hist:
        h_mat = np.stack([m.hist.reshape(-1).astype(np.float32, copy=False) for m in metrics], axis=0)
        h_csum = np.vstack([np.zeros((1, h_mat.shape[1]), dtype=np.float64), np.cumsum(h_mat, axis=0, dtype=np.float64)])
    else:
        h_csum = None

    # 2) 64x36 灰度缩略图滑窗均值差（捕捉构图/明暗环境切换）
    has_thumb = all(m.thumb_gray is not None and m.thumb_gray.shape == metrics[0].thumb_gray.shape for m in metrics)
    if has_thumb:
        t_mat = np.stack([m.thumb_gray.reshape(-1).astype(np.float32, copy=False) for m in metrics], axis=0) / 255.0
        t_csum = np.vstack([np.zeros((1, t_mat.shape[1]), dtype=np.float64), np.cumsum(t_mat, axis=0, dtype=np.float64)])
    else:
        t_csum = None

    left_idx = np.searchsorted(times, times - half_win_sec, side="left")
    right_idx = np.searchsorted(times, times + half_win_sec, side="right")

    for i in range(1, n - 1):
        li = int(left_idx[i])
        ri = int(right_idx[i])
        lc = i - li
        rc = ri - i
        if lc < 2 or rc < 2:
            continue
        score = 0.0
        if h_csum is not None:
            hl = (h_csum[i] - h_csum[li]) / float(lc)
            hr = (h_csum[ri] - h_csum[i]) / float(rc)
            sl = float(hl.sum()) + 1e-8
            sr = float(hr.sum()) + 1e-8
            hl_n = hl / sl
            hr_n = hr / sr
            hist_l1 = 0.5 * float(np.abs(hl_n - hr_n).sum())
            score += 0.72 * hist_l1
        if t_csum is not None:
            tl = (t_csum[i] - t_csum[li]) / float(lc)
            tr = (t_csum[ri] - t_csum[i]) / float(rc)
            thumb_l1 = float(np.abs(tl - tr).mean())
            score += 0.28 * min(1.0, thumb_l1 * 2.5)
        shifts[i] = float(score)
    return shifts


def _pick_chapter_rep_metric(
    win_m: Sequence[FrameMetric],
    is_last_chapter: bool = False,
) -> FrameMetric:
    """
    为章节挑选最具代表性的清晰实拍帧：
    - 避开模糊帧与纯黑/纯白帧；
    - 最后一章若足够长，优先避开末尾片尾演职员表 / BGM 歌单屏；
    - 对暗底高锐度（典型片尾字幕/歌单屏）帧做降权。
    """
    if len(win_m) <= 1:
        return win_m[0]
    cs = float(win_m[0].timestamp)
    ce = float(win_m[-1].timestamp)
    dur = max(0.0, ce - cs)
    pool = list(win_m)

    # 最后一章优先排除末尾片尾区间（至少 6s 或 6% 章长）
    if is_last_chapter and dur >= 25.0:
        tail_guard = min(dur * 0.20, max(6.0, dur * 0.06))
        trimmed = [m for m in pool if m.timestamp <= ce - tail_guard]
        if len(trimmed) >= 2:
            pool = trimmed

    sharp_only = [m for m in pool if not m.is_blur]
    if sharp_only:
        pool = sharp_only

    non_blank = [
        m for m in pool
        if (
            (22.0 < float(np.mean(m.small_gray)) < 236.0 or float(np.std(m.small_gray)) >= 22.0)
            if m.small_gray is not None
            else (22.0 < m.mean_gray < 236.0 or m.std_gray >= 22.0)
        )
    ]
    if non_blank:
        pool = non_blank

    # 若存在正常曝光帧，优先排除高暗占比（常见于黑底白字歌单/片尾卡）
    well_lit = [m for m in pool if m.dark_ratio < 0.55 and m.white_ratio < 0.72]
    if well_lit:
        pool = well_lit

    sharp_vals = np.array([max(0.0, float(m.sharpness)) for m in pool], dtype=np.float64)
    p90 = float(np.percentile(sharp_vals, 90)) if sharp_vals.size >= 3 else float(sharp_vals.max() or 1.0)
    denom = max(1e-6, p90)
    mid = 0.5 * (cs + ce)
    half = max(1e-6, 0.5 * dur)

    def _rep_score(m: FrameMetric) -> float:
        # 锐度封顶抑制 + 曝光/构图/色彩综合画质加权，避免满屏小字歌单或过曝边缘帧碾压实拍画面
        s_norm = min(1.22, max(0.0, float(m.sharpness)) / denom)
        pos_dist = abs(float(m.timestamp) - mid) / half
        center_bonus = 1.0 - 0.14 * min(1.0, pos_dist)
        dark_pen = 0.55 if m.dark_ratio >= 0.42 else 1.0
        static_q = float(getattr(m, "quality_score", 0.55))
        qual_factor = 0.72 + 0.56 * max(0.0, min(1.0, static_q))
        return s_norm * center_bonus * dark_pen * qual_factor

    return max(pool, key=_rep_score)


def _is_inside_cue(t: float, cues: Sequence[SubtitleCue], margin: float = 0.16) -> bool:
    for c in cues:
        if c.start + margin < t < c.end - margin:
            return True
        if c.start > t:
            break
    return False


def segment_video_chapters(
    metrics: Sequence[FrameMetric],
    cues: Sequence[SubtitleCue],
    audio: AudioAnalysis,
    preset: PresetConfig,
    target_chapters: Optional[int] = None,
) -> List[ChapterInfo]:
    """
    结合跨窗口场景色温/环境突变（macro_scene_shift）+ 视觉转场（硬切/软转场）
    + 音频 VAD 静音停顿 + 字幕句间停顿（并惩罚句内切割），
    将中长视频平滑切分为语义更完整的自然章节（4 ~ 24 章）。
    """
    if not metrics:
        return []
    t_start = float(metrics[0].timestamp)
    t_end = float(metrics[-1].timestamp)
    span = max(0.1, t_end - t_start)
    n_chap = target_chapters if (target_chapters is not None and target_chapters >= 1) else compute_dynamic_chapter_count(span)
    if span < 8.0 or len(metrics) < 4:
        n_chap = 1
    else:
        n_chap = max(2, min(n_chap, max(2, len(metrics) // 3)))

    step_t = span / float(n_chap)
    # 计算跨窗口长程场景突变：窗口随单章时长自适应（4s ~ 22s）
    half_win = max(4.0, min(22.0, step_t * 0.14))
    macro_shifts = _compute_macro_scene_shifts(metrics, half_win_sec=half_win)
    nonzero_shifts = macro_shifts[macro_shifts > 1e-4]
    shift_med = float(np.median(nonzero_shifts)) if nonzero_shifts.size >= 4 else 0.0
    shift_p90 = float(np.percentile(nonzero_shifts, 90)) if nonzero_shifts.size >= 4 else 1.0
    shift_scale = max(0.05, shift_p90 - shift_med)

    sorted_cues = sorted(cues, key=lambda c: c.start) if cues else []
    silence_mids = [0.5 * (gs + ge) for gs, ge in (audio.silence_gaps or ()) if t_start < 0.5 * (gs + ge) < t_end]
    cue_gap_mids: List[Tuple[float, float]] = []
    for ci in range(len(sorted_cues) - 1):
        gap = sorted_cues[ci + 1].start - sorted_cues[ci].end
        if gap >= 0.5:
            mid_c = 0.5 * (sorted_cues[ci].end + sorted_cues[ci + 1].start)
            if t_start < mid_c < t_end:
                cue_gap_mids.append((mid_c, gap))

    # 统计硬切密度：若属于高密快剪（平均 < 4s/刀），大幅降低普通单刀硬切底分，突出跨场景突变与停顿共现
    raw_cut_count = sum(1 for m in metrics[1:] if m.hist_diff >= preset.scene_cut_threshold and not m.is_soft_cut)
    fast_cut_mode = (span >= 30.0) and (raw_cut_count / max(1.0, span) >= 0.25)

    def _near_silence_bonus(t: float) -> float:
        for sm in silence_mids:
            if abs(sm - t) <= 1.4:
                return 1.35
        return 0.0

    def _near_cue_gap_bonus(t: float) -> float:
        best_g = 0.0
        for cm, g in cue_gap_mids:
            if abs(cm - t) <= 1.2:
                best_g = max(best_g, min(1.5, 0.75 + g * 0.35))
        return best_g

    # 收集候选边界 (timestamp, score)
    cand_bounds: List[Tuple[float, float]] = []
    for idx in range(1, len(metrics)):
        m = metrics[idx]
        m_shift = float(macro_shifts[idx])
        shift_z = max(0.0, (m_shift - shift_med) / shift_scale)
        is_hard = (m.hist_diff >= preset.scene_cut_threshold and not m.is_soft_cut)
        is_soft = bool(m.is_soft_cut)
        if is_hard:
            base_sc = (1.1 + min(0.8, m.hist_diff)) if fast_cut_mode else (2.8 + min(1.4, m.hist_diff))
            macro_bonus = min(3.8, shift_z * (2.6 if fast_cut_mode else 1.2))
            sc = base_sc + macro_bonus + _near_silence_bonus(m.timestamp) + _near_cue_gap_bonus(m.timestamp)
            if sorted_cues and _is_inside_cue(m.timestamp, sorted_cues):
                sc *= 0.58
            cand_bounds.append((m.timestamp, sc))
        elif is_soft:
            macro_bonus = min(3.0, shift_z * 2.0)
            sc = 2.4 + macro_bonus + _near_silence_bonus(m.timestamp) + _near_cue_gap_bonus(m.timestamp)
            if sorted_cues and _is_inside_cue(m.timestamp, sorted_cues):
                sc *= 0.65
            cand_bounds.append((m.timestamp, sc))
        elif fast_cut_mode and shift_z >= 1.15 and 1 < idx < len(metrics) - 1:
            # 局部跨窗口突变峰值点（即便未触发单帧阈值，如渐变换店/空镜过渡）
            if m_shift >= macro_shifts[idx - 1] and m_shift >= macro_shifts[idx + 1]:
                sc = 1.2 + min(3.6, shift_z * 2.4) + _near_silence_bonus(m.timestamp) + _near_cue_gap_bonus(m.timestamp)
                if sorted_cues and _is_inside_cue(m.timestamp, sorted_cues):
                    sc *= 0.60
                cand_bounds.append((m.timestamp, sc))

    for gs, ge in (audio.silence_gaps or ()):
        mid_g = 0.5 * (gs + ge)
        if t_start < mid_g < t_end:
            sc = 1.6 + min(1.5, (ge - gs) * 0.55) + _near_cue_gap_bonus(mid_g)
            cand_bounds.append((mid_g, sc))
    for mid_c, gap in cue_gap_mids:
        if gap >= 0.6:
            sc = 1.4 + min(1.4, gap * 0.45) + _near_silence_bonus(mid_c)
            cand_bounds.append((mid_c, sc))

    # 快剪模式下放宽搜索窗并减轻距离惩罚，让章节边界真正吸附到换店/换场景突变点而非死守等分点
    search_ratio = 0.42 if fast_cut_mode else 0.34
    dist_weight = 0.28 if fast_cut_mode else 0.50
    min_chap_gap = step_t * (0.38 if fast_cut_mode else 0.35)

    cuts: List[float] = [t_start]
    for k in range(1, n_chap):
        ideal = t_start + k * step_t
        lo = max(cuts[-1] + min_chap_gap, ideal - step_t * search_ratio)
        hi = min(t_end - min_chap_gap, ideal + step_t * search_ratio)
        best_t = ideal
        best_sc = 0.0
        for bt, bsc in cand_bounds:
            if lo <= bt <= hi:
                dist_pen = 1.0 - dist_weight * (abs(bt - ideal) / max(1e-6, step_t * search_ratio))
                sc = bsc * dist_pen
                if sc > best_sc:
                    best_sc, best_t = sc, bt
        if best_t > cuts[-1] + 0.5 and best_t < t_end - 0.5:
            cuts.append(round(best_t, 2))
    cuts.append(t_end)

    chapters: List[ChapterInfo] = []
    n_total_ch = len(cuts) - 1
    for cid in range(n_total_ch):
        cs, ce = cuts[cid], cuts[cid + 1]
        win_m = [m for m in metrics if cs <= m.timestamp <= ce]
        if not win_m:
            win_m = [min(metrics, key=lambda m: abs(m.timestamp - 0.5 * (cs + ce)))]
        rep = _pick_chapter_rep_metric(win_m, is_last_chapter=(cid == n_total_ch - 1))
        ch_cuts = sum(1 for m in win_m if (m.hist_diff >= preset.scene_cut_threshold or m.is_soft_cut))
        ch_peaks = len(audio_peaks_in(audio, cs, ce, pad=0.0))
        ov = [c for c in cues if min(c.end, ce) - max(c.start, cs) >= 0.15]
        kws = sorted({kw for c in ov for kw in c.matched_keywords})[:4]
        qhits = sorted({qh for c in ov for qh in c.query_hits})[:4]
        # 优先拼入命中提问/关键词的句子，再补首尾代表句
        prioritized = [c for c in ov if c.query_hits or c.matched_keywords]
        snippet_pool = (prioritized[:2] + [c for c in ov if c not in prioritized][:2]) if ov else []
        snippet_pool.sort(key=lambda c: c.start)
        raw_sum = " / ".join(c.text for c in snippet_pool)
        if len(raw_sum) > 150:
            raw_sum = raw_sum[:147].rstrip() + "..."
        chapters.append(
            ChapterInfo(
                chapter_id=cid + 1,
                start_sec=round(cs, 2),
                end_sec=round(ce, 2),
                rep_frame_idx=rep.frame_idx,
                rep_timestamp=round(rep.timestamp, 2),
                cuts_count=ch_cuts,
                audio_peaks_count=ch_peaks,
                subtitle_count=len(ov),
                summary_text=raw_sum,
                keywords=kws,
                query_hits=qhits,
            )
        )
    return chapters


def export_zoom_clip(
    video_path: Path,
    output_dir: Path,
    start_sec: float,
    end_sec: float,
    num_frames: int = 8,
    save_raw_frames: bool = False,
    crop_box: Optional[Tuple[float, float, float, float]] = None,
) -> dict:
    if start_sec > end_sec:
        start_sec, end_sec = end_sec, start_sec
    num_frames = max(1, min(36, int(num_frames)))
    if crop_box is not None:
        cx1, cy1, cx2, cy2 = (float(v) for v in crop_box)
        if not (0.0 <= cx1 < cx2 <= 1.0 and 0.0 <= cy1 < cy2 <= 1.0 and (cx2 - cx1) >= 0.05 and (cy2 - cy1) >= 0.05):
            raise ValueError(f"crop_box 无效: {crop_box}")

    meta = probe_video_meta(video_path)
    fps = meta["native_fps"]
    has_known_total = meta["total_frames"] > 0 and meta["duration"] > 0
    if has_known_total:
        s_t = max(0.0, min(start_sec, max(0.0, meta["duration"] - 0.05)))
        e_t = max(s_t + 0.05, min(end_sec, meta["duration"]))
        s_idx = min(meta["total_frames"] - 1, max(0, int(round(s_t * fps))))
        e_idx = min(meta["total_frames"] - 1, max(s_idx, int(round(e_t * fps))))
    else:
        s_t = max(0.0, start_sec)
        e_t = max(s_t + 0.1, end_sec)
        s_idx = int(round(s_t * fps))
        e_idx = max(s_idx, int(round(e_t * fps)))

    crop_tag = (
        f"_crop_{int(round(crop_box[0]*100))}-{int(round(crop_box[1]*100))}-{int(round(crop_box[2]*100))}-{int(round(crop_box[3]*100))}"
        if crop_box is not None
        else ""
    )
    zoom_dir = output_dir / f"zoom_{safe_ts_slug(s_t)}-{safe_ts_slug(e_t)}{crop_tag}"
    zoom_dir.mkdir(parents=True, exist_ok=True)

    all_range = list(range(s_idx, e_idx + 1))
    # 长 zoom 区间先均匀限流避免一次把几百帧塞满内存
    max_probe = max(60, num_frames * 6)
    if len(all_range) > max_probe:
        all_range = sorted({int(x) for x in np.linspace(s_idx, e_idx, max_probe, dtype=int)})
    frame_map = extract_exact_frames(video_path, all_range)
    if not frame_map and s_idx > 0:
        # 尾部总帧数元数据略偏大时，回退 1 秒补抓最后一帧
        fallback_s = max(0, s_idx - int(round(fps)))
        frame_map = extract_exact_frames(video_path, list(range(fallback_s, s_idx + 1)))
        if frame_map:
            last_fi = max(frame_map.keys())
            all_range = [last_fi]
    if not frame_map:
        raise RuntimeError(f"无法在区间 [{s_t:.2f}s, {e_t:.2f}s] 内解码出任何帧: {video_path}")

    crop_px_info: Optional[List[int]] = None
    if crop_box is not None:
        cx1, cy1, cx2, cy2 = crop_box
        cropped_map: Dict[int, np.ndarray] = {}
        for fi, frm in frame_map.items():
            fh, fw = frm.shape[:2]
            px1 = max(0, min(fw - 2, int(round(cx1 * fw))))
            py1 = max(0, min(fh - 2, int(round(cy1 * fh))))
            px2 = max(px1 + 2, min(fw, int(round(cx2 * fw))))
            py2 = max(py1 + 2, min(fh, int(round(cy2 * fh))))
            cropped_map[fi] = np.ascontiguousarray(frm[py1:py2, px1:px2])
            if crop_px_info is None:
                crop_px_info = [px1, py1, px2, py2]
        frame_map = cropped_map

    valid_range = [fi for fi in all_range if fi in frame_map]
    bins = np.array_split(valid_range, min(num_frames, max(1, len(valid_range))))
    chosen_idx: List[int] = []
    for b in bins:
        cands = [int(x) for x in b if int(x) in frame_map]
        if not cands:
            continue
        best_i = max(
            cands,
            key=lambda fi: float(cv2.Laplacian(cv2.cvtColor(frame_map[fi], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()),
        )
        chosen_idx.append(best_i)

    saved_paths: List[str] = []
    if save_raw_frames:
        for k, fi in enumerate(chosen_idx, start=1):
            ts = fi / fps
            fn = f"zoom_{k:02d}_{safe_ts_slug(ts)}.jpg"
            imwrite_unicode(zoom_dir / fn, draw_badge_on_bgr(frame_map[fi], f"放大 #{k} | {format_timestamp(ts)}"), quality=95)
            saved_paths.append(str(zoom_dir / fn))

    sample_h, sample_w = frame_map[chosen_idx[0]].shape[:2]
    w_eff = sample_w if crop_box is not None else (meta["width"] or sample_w)
    h_eff = sample_h if crop_box is not None else (meta["height"] or sample_h)
    if len(chosen_idx) == 1:
        item = DigestItem(
            kind="keyframe",
            start_time=chosen_idx[0] / fps,
            end_time=chosen_idx[0] / fps,
            frame_indices=chosen_idx,
            timestamps=[chosen_idx[0] / fps],
            description="局部放大高清单帧",
            high_detail=True,
        )
    else:
        rows, cols = choose_optimal_grid_layout(w_eff, h_eff, len(chosen_idx), grid_spec="auto")
        item = DigestItem(
            kind="grid",
            start_time=chosen_idx[0] / fps,
            end_time=chosen_idx[-1] / fps,
            frame_indices=chosen_idx,
            timestamps=[fi / fps for fi in chosen_idx],
            grid_rows=rows,
            grid_cols=cols,
            description="局部放大高清拼图",
            high_detail=True,
        )
    rendered = render_digest_images(
        video_path, [item], zoom_dir,
        max_single_edge=1536, max_grid_edge=1536,
        highlight_roi=False, prefetched_frames=frame_map,
        force_high_detail_keyframes=True,
    )
    for r in rendered:
        if r.image_filename:
            saved_paths.append(str(zoom_dir / r.image_filename))

    res = {
        "video": str(video_path),
        "zoom_dir": str(zoom_dir),
        "range_sec": [round(s_t, 3), round(e_t, 3)],
        "crop_box": list(crop_box) if crop_box is not None else None,
        "crop_px": crop_px_info,
        "frames_count": len(chosen_idx),
        "files": saved_paths,
    }
    (zoom_dir / "zoom_manifest.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


# ----------------------------------------------------------------------------
# [vd_core.report_cli]  (source: src/vd_core/report_cli.py)
# ----------------------------------------------------------------------------
# ============================================================================
# 第五阶段：声画诊断曲线图 & AI 导读包导出
# ============================================================================

def save_diagnostic_plot(
    metrics: Sequence[FrameMetric],
    items: Sequence[DigestItem],
    cues: Sequence[SubtitleCue],
    audio: AudioAnalysis,
    preset: PresetConfig,
    out_png: Path,
    chapters: Optional[Sequence[ChapterInfo]] = None,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        if len(metrics) > 2400:
            p_idxs = np.linspace(0, len(metrics) - 1, 2400, dtype=int)
            xs = [metrics[int(i)].timestamp for i in p_idxs]
            ys = [metrics[int(i)].local_motion for i in p_idxs]
        else:
            xs = [m.timestamp for m in metrics]
            ys = [m.local_motion for m in metrics]
        cuts = [m.timestamp for m in metrics if m.hist_diff >= preset.scene_cut_threshold and not m.is_soft_cut]
        soft_cuts = [m.timestamp for m in metrics if m.is_soft_cut]

        fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=140)
        ax.plot(xs, ys, color="#2563eb", linewidth=1.6, label="三帧差分局部运动")
        ax.fill_between(xs, ys, color="#93c5fd", alpha=0.22)
        ax.axhline(preset.abs_motion_floor, color="#94a3b8", linestyle=":", linewidth=1.0, label="运动门槛")

        ax2 = None
        if audio.has_audio and audio.times:
            ax2 = ax.twinx()
            ax2.plot(audio.times, audio.rms_norm, color="#9333ea", alpha=0.42, linewidth=1.1, label="音频 RMS 能量")
            ax2.set_ylabel("归一化音量", color="#7e22ce", fontsize=9)
            ax2.set_ylim(0, 1.55)
            ax2.tick_params(axis="y", labelcolor="#7e22ce", labelsize=8)
            for pi, pk in enumerate(audio.peaks):
                ax2.plot(pk.timestamp, pk.rms, "o", color="#a855f7", markersize=4.5,
                         label="音频突增波峰" if pi == 0 else None)

        cut_alpha = 0.14 if len(cuts) > 80 else 0.42
        cut_lbl, soft_lbl, grid_lbl, kf_lbl, rev_lbl, kw_lbl, ch_lbl = False, False, False, False, False, False, False
        plot_cuts = cuts if len(cuts) <= 400 else [cuts[i] for i in np.linspace(0, len(cuts) - 1, 400, dtype=int)]
        plot_soft = soft_cuts if len(soft_cuts) <= 200 else [soft_cuts[i] for i in np.linspace(0, len(soft_cuts) - 1, 200, dtype=int)]
        for ct in plot_cuts:
            ax.axvline(ct, color="#dc2626", alpha=cut_alpha, linewidth=0.9, label="硬切转场" if not cut_lbl else None)
            cut_lbl = True
        for st in plot_soft:
            ax.axvline(st, color="#ec4899", alpha=0.50, linestyle="-.", linewidth=1.0, label="渐变软转场" if not soft_lbl else None)
            soft_lbl = True
        if chapters:
            for ch in chapters[1:]:
                ax.axvline(ch.start_sec, color="#0d9488", alpha=0.72, linestyle="--", linewidth=1.2, label="章节边界" if not ch_lbl else None)
                ch_lbl = True
        for it in items:
            if it.kind == "grid":
                ax.axvspan(it.start_time, it.end_time, color="#f97316", alpha=0.26, label="动作拼图区间" if not grid_lbl else None)
                grid_lbl = True
            elif it.kind == "keyframe":
                ax.axvline(it.start_time, color="#16a34a", linestyle="--", linewidth=1.5, label="高清重点单帧" if not kf_lbl else None)
                kf_lbl = True
            elif it.kind == "revisit":
                ax.axvspan(it.start_time, it.end_time, color="#64748b", alpha=0.14, label="全局去重回切" if not rev_lbl else None)
                rev_lbl = True
        for c in cues:
            if c.is_highlight:
                ax.plot(0.5 * (c.start + c.end), preset.abs_motion_floor * 0.25, "^", color="#eab308", markersize=6,
                        label="字幕/提问锚点" if not kw_lbl else None)
                kw_lbl = True

        ax.set_xlabel("时间 (秒)")
        ax.set_ylabel("局部运动强度")
        ax.set_title(f"声画动态变化率与自适应抽帧分布（预设：{preset.name}）")
        ax.grid(True, alpha=0.22)
        h1, l1 = ax.get_legend_handles_labels()
        if ax2 is not None:
            h2, l2 = ax2.get_legend_handles_labels()
            h1, l1 = h1 + h2, l1 + l2
        ax.legend(h1, l1, loc="upper left", fontsize=7.5, ncol=3, framealpha=0.86)
        fig.tight_layout()
        fig.savefig(str(out_png))
        plt.close(fig)
    except Exception:
        pass


def _estimate_text_tokens(text: str) -> int:
    """保守估算中英文混合文本 Token 数（CJK ~0.8 tok/字，其余字符 ~0.3 tok）。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return int(round(cjk * 0.8 + other * 0.3))


def _tile_tokens(w: int, h: int, tile_size: int = 768, tok_per_tile: int = 258) -> int:
    if w <= 0 or h <= 0:
        return tok_per_tile
    if w <= tile_size // 2 and h <= tile_size // 2:
        return tok_per_tile
    return max(1, math.ceil(w / float(tile_size)) * math.ceil(h / float(tile_size))) * tok_per_tile


def _patch_tokens(w: int, h: int, patch: int = 28) -> int:
    if w <= 0 or h <= 0:
        return 1
    return max(1, math.ceil(w / float(patch)) * math.ceil(h / float(patch)))


def _openai_high_detail_tokens(w: int, h: int) -> int:
    """OpenAI Vision detail:high 计费公式：fit 2048 -> 短边<=768 -> 85 + 170 * 512px 瓦片数。"""
    if w <= 0 or h <= 0:
        return 85
    wf, hf = float(w), float(h)
    if max(wf, hf) > 2048.0:
        s = 2048.0 / max(wf, hf)
        wf *= s
        hf *= s
    if min(wf, hf) > 768.0:
        s = 768.0 / min(wf, hf)
        wf *= s
        hf *= s
    tiles = max(1, math.ceil(wf / 512.0) * math.ceil(hf / 512.0))
    return 85 + 170 * tiles


def _claude_vision_tokens(w: int, h: int) -> int:
    """Claude Vision 计费公式：长边<=1568 -> ceil(w' * h' / 750)。"""
    if w <= 0 or h <= 0:
        return 1
    wf, hf = float(w), float(h)
    if max(wf, hf) > 1568.0:
        s = 1568.0 / max(wf, hf)
        wf *= s
        hf *= s
    return max(1, int(math.ceil((wf * hf) / 750.0)))


def estimate_vlm_token_savings(
    video_path: Path,
    video_info: dict,
    image_paths: Sequence[Path],
    markdown_text: str,
    extracted_frames_total: int,
    has_audio: bool = True,
) -> dict:
    """
    基于实测文件大小、分辨率与帧数，计算原视频 vs 预处理产物的多口径压缩率与 VLM Token 估算。
    支持整片与 --range 局部下钻（下钻时按区间原生帧数与按时长比例估算的等效原片体积对比）。
    """
    vw = max(1, int(video_info.get("width") or 1))
    vh = max(1, int(video_info.get("height") or 1))
    full_dur = max(0.1, float(video_info.get("duration") or 0.1))
    native_fps = max(1.0, float(video_info.get("native_fps") or 25.0))
    full_frames = max(1, int(video_info.get("total_frames") or round(full_dur * native_fps)))
    range_sec = video_info.get("range_sec")
    has_range = bool(range_sec and len(range_sec) == 2)
    eff_span = max(0.1, float(video_info.get("effective_span") or full_dur)) if has_range else full_dur
    span_frames = max(1, min(full_frames, int(round(eff_span * native_fps)))) if has_range else full_frames
    fps1_frames = max(1, int(math.ceil(eff_span)))

    full_video_bytes = video_path.stat().st_size if video_path.exists() else 0
    eff_raw_bytes = int(round(full_video_bytes * min(1.0, eff_span / full_dur))) if has_range else full_video_bytes

    img_bytes = 0
    img_pixels = 0
    vis_tok_flat = 0
    vis_tok_tile768 = 0
    vis_tok_patch28 = 0
    vis_tok_openai = 0
    vis_tok_claude = 0
    valid_imgs = 0
    for p in image_paths:
        pp = Path(p)
        if not pp.exists():
            continue
        sz = pp.stat().st_size
        img_bytes += sz
        valid_imgs += 1
        im_w, im_h = 0, 0
        try:
            with Image.open(pp) as pim:
                im_w, im_h = pim.size
        except Exception:
            im = imread_unicode(pp)
            if im is not None:
                im_h, im_w = im.shape[:2]
        img_pixels += im_w * im_h
        vis_tok_flat += 258
        vis_tok_tile768 += _tile_tokens(im_w, im_h, tile_size=768, tok_per_tile=258)
        vis_tok_patch28 += _patch_tokens(im_w, im_h, patch=28)
        vis_tok_openai += _openai_high_detail_tokens(im_w, im_h)
        vis_tok_claude += _claude_vision_tokens(im_w, im_h)

    text_bytes = len(markdown_text.encode("utf-8")) if markdown_text else 0
    text_tok = _estimate_text_tokens(markdown_text)
    total_digest_bytes = img_bytes + text_bytes

    raw_pixels_all = span_frames * vw * vh
    raw_pixels_1fps = fps1_frames * vw * vh

    def _pct(new_v: float, base_v: float) -> float:
        if base_v <= 0:
            return 0.0
        return round((1.0 - new_v / base_v) * 100.0, 2)

    def _ratio(base_v: float, new_v: float) -> float:
        if new_v <= 0:
            return 0.0
        return round(base_v / new_v, 2)

    aud_tok = int(round(eff_span * 32.0)) if has_audio else 0
    base_gemini_1fps = fps1_frames * 258 + aud_tok
    base_patch28_1fps = fps1_frames * _patch_tokens(vw, vh, patch=28) + aud_tok
    base_openai_1fps = fps1_frames * _openai_high_detail_tokens(vw, vh) + aud_tok
    base_claude_1fps = fps1_frames * _claude_vision_tokens(vw, vh) + aud_tok

    def _model_row(base_t: int, vis_t: int, txt_t: int) -> dict:
        tot_t = vis_t + txt_t
        return {
            "baseline_tokens": int(base_t),
            "digest_visual_tokens": int(vis_t),
            "digest_text_tokens": int(txt_t),
            "digest_total_tokens": int(tot_t),
            "saved_pct": _pct(tot_t, base_t),
            "ratio_x": _ratio(base_t, tot_t),
        }

    return {
        "is_range_scoped": has_range,
        "duration_sec": round(eff_span, 2),
        "raw": {
            "bytes": int(eff_raw_bytes),
            "mb": round(eff_raw_bytes / (1024.0 * 1024.0), 3),
            "full_video_mb": round(full_video_bytes / (1024.0 * 1024.0), 3),
            "frames": int(span_frames),
            "full_video_frames": int(full_frames),
            "fps1_frames": int(fps1_frames),
            "pixels_mp": round(raw_pixels_all / 1e6, 2),
            "fps1_pixels_mp": round(raw_pixels_1fps / 1e6, 2),
        },
        "digest": {
            "images_count": int(valid_imgs),
            "frames_included": int(extracted_frames_total),
            "image_bytes": int(img_bytes),
            "text_bytes": int(text_bytes),
            "total_bytes": int(total_digest_bytes),
            "total_mb": round(total_digest_bytes / (1024.0 * 1024.0), 3),
            "pixels_mp": round(img_pixels / 1e6, 2),
            "text_chars": len(markdown_text),
            "text_tokens_est": int(text_tok),
        },
        "reduction_pct": {
            "size_vs_raw": _pct(total_digest_bytes, eff_raw_bytes),
            "frames_vs_raw": _pct(extracted_frames_total, span_frames),
            "frames_vs_1fps": _pct(extracted_frames_total, fps1_frames),
            "pixels_vs_raw": _pct(img_pixels, raw_pixels_all),
            "pixels_vs_1fps": _pct(img_pixels, raw_pixels_1fps),
        },
        "token_models": {
            "gemini_1fps_flat": _model_row(base_gemini_1fps, vis_tok_flat, text_tok),
            "gemini_1fps_tile768": _model_row(base_gemini_1fps, vis_tok_tile768, text_tok),
            "openai_high_512": _model_row(base_openai_1fps, vis_tok_openai, text_tok),
            "claude_vision": _model_row(base_claude_1fps, vis_tok_claude, text_tok),
            "patch_28x28": _model_row(base_patch28_1fps, vis_tok_patch28, text_tok),
        },
        "note": "体积/帧数/像素为实测值；Token 为估算值（1 FPS 基线含 32 aud/s；Gemini 768 瓦片=258/片，OpenAI high=85+170×512片，Claude=ceil(w'h'/750)，Qwen 28×28 块；文本中文 0.8/其余 0.3 tok）。",
    }


def save_optimization_comparison_chart(
    video_name: str,
    video_info: dict,
    token_savings: dict,
    out_png: Path,
    mode: str = "digest",
) -> Optional[Path]:
    """生成单视频 4 面板高清对比图（体积 / 帧数 / 多口径 Token / 总像素）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        raw = token_savings["raw"]
        dig = token_savings["digest"]
        red = token_savings["reduction_pct"]
        tm = token_savings["token_models"]
        tm_flat = tm["gemini_1fps_flat"]
        tm_tile = tm["gemini_1fps_tile768"]
        tm_p28 = tm["patch_28x28"]

        fig = plt.figure(figsize=(14.4, 8.8), dpi=160, facecolor="#0f172a")
        gs = fig.add_gridspec(2, 2, left=0.10, right=0.96, top=0.735, bottom=0.10, wspace=0.28, hspace=0.40)

        scope_tag = "局部区间 (--range)" if token_savings.get("is_range_scoped") else "全片"
        dur_str = format_timestamp(token_savings.get("duration_sec", 0.0), include_ms=False)
        fig.text(0.045, 0.935, f"Video-AI-Digest  |  原始视频 vs 预处理优化对比 ({mode})", fontsize=19, fontweight="bold", color="#f8fafc")
        fig.text(
            0.045, 0.901,
            f"视频：{video_name}（{video_info.get('width')}x{video_info.get('height')}，{scope_tag} {dur_str}，{raw['frames']:,} 帧，原片 {raw['mb']:.2f} MB）",
            fontsize=10.0, color="#94a3b8",
        )

        def _fmt_delta(p: float) -> str:
            if p < 0:
                return f"+{abs(p):.1f}%"
            if p >= 99.99:
                return f"↓{p:.3f}%"
            if p >= 99.9:
                return f"↓{p:.2f}%"
            return f"↓{p:.1f}%"

        sz_col = "#f87171" if red["size_vs_raw"] < 0 else "#22d3ee"
        tile_col = "#f87171" if tm_tile["saved_pct"] < 0 else "#a78bfa"
        kpis = [
            ("传输体积变化", _fmt_delta(red["size_vs_raw"]), f"{raw['mb']:.2f} MB → {dig['total_mb']:.2f} MB", sz_col),
            ("视觉帧数压缩 (vs 原片)", _fmt_delta(red["frames_vs_raw"]), f"{raw['frames']:,} → {dig['frames_included']:,} 帧 (vs 1FPS {_fmt_delta(red['frames_vs_1fps'])})", "#34d399"),
            ("Token 变化 (768 瓦片)", _fmt_delta(tm_tile["saved_pct"]), f"~{tm_tile['baseline_tokens']:,} → ~{tm_tile['digest_total_tokens']:,} tok", tile_col),
            ("Token 变化 (28x28 块)", _fmt_delta(tm_p28["saved_pct"]), f"~{tm_p28['baseline_tokens']:,} → ~{tm_p28['digest_total_tokens']:,} tok", "#fbbf24"),
        ]
        for i, (lbl, big, sub, col) in enumerate(kpis):
            x0 = 0.045 + i * 0.233
            fig.patches.append(
                FancyBboxPatch(
                    (x0, 0.812), 0.219, 0.068,
                    boxstyle="round,pad=0.004,rounding_size=0.01",
                    transform=fig.transFigure, facecolor="#1e293b", edgecolor=col, linewidth=1.3,
                )
            )
            fig.text(x0 + 0.010, 0.861, lbl, fontsize=8.6, color="#cbd5e1")
            fig.text(x0 + 0.010, 0.834, big, fontsize=16.5, fontweight="bold", color=col)
            fig.text(x0 + 0.010, 0.818, sub, fontsize=7.4, color="#94a3b8")

        def _style(ax, title: str, sub: str):
            ax.set_facecolor("#1e293b")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#334155")
            ax.tick_params(colors="#cbd5e1", labelsize=8.8)
            ax.grid(axis="x", color="#334155", linestyle="--", linewidth=0.6, alpha=0.65)
            ax.set_axisbelow(True)
            ax.set_title(title, loc="left", fontsize=11.6, fontweight="bold", color="#f8fafc", pad=18)
            ax.text(0.0, 1.028, sub, transform=ax.transAxes, fontsize=8.0, color="#94a3b8")

        # 1. File size
        ax1 = fig.add_subplot(gs[0, 0])
        _style(ax1, "1. 传输文件体积对比 (MB)", "实测原 MP4 vs 导出 JPG + 导读 Markdown")
        v1 = [max(0.001, raw["mb"]), max(0.001, dig["total_mb"])]
        l1 = ["原始 MP4" + ("\n(区间按比例)" if token_savings.get("is_range_scoped") else ""), f"预处理产物\n({dig['images_count']}图+文档)"]
        b1 = ax1.barh([0, 1], v1, color=["#ef4444", "#10b981" if red["size_vs_raw"] >= 0 else "#f59e0b"], height=0.50)
        if max(v1) / min(v1) >= 20.0:
            ax1.set_xscale("log")
            ax1.set_xlim(min(v1) * 0.4, max(v1) * 8.0)
            ax1.set_xlabel("体积 (MB，对数刻度 log10)", color="#94a3b8", fontsize=8.6)
        else:
            ax1.set_xlim(0, max(v1) * 1.45)
            ax1.set_xlabel("体积 (MB，线性刻度)", color="#94a3b8", fontsize=8.6)
        ax1.set_yticks([0, 1])
        ax1.set_yticklabels(l1)
        ax1.invert_yaxis()
        for idx_b, (bar, v) in enumerate(zip(b1, v1)):
            tag = " (基线)" if idx_b == 0 else f" ({_fmt_delta(red['size_vs_raw'])})"
            xp = v * 1.15 if ax1.get_xscale() == "log" else v + max(v1) * 0.03
            ax1.text(xp, bar.get_y() + bar.get_height() / 2, f"{v:.2f} MB{tag}", va="center", fontsize=8.5, fontweight="bold", color="#f8fafc")

        # 2. Frames
        ax2 = fig.add_subplot(gs[0, 1])
        _style(ax2, "2. 输入视觉帧数对比 (对数刻度)", "原片全帧 vs 1 FPS 常规抽帧 vs 预处理精选画格")
        v2 = [max(1, raw["frames"]), max(1, raw["fps1_frames"]), max(1, dig["frames_included"])]
        l2 = ["原片全部帧", "常规 1 FPS", f"预处理 ({mode})"]
        b2 = ax2.barh([0, 1, 2], v2, color=["#ef4444", "#fb923c", "#10b981"], height=0.52)
        ax2.set_xscale("log")
        ax2.set_xlim(max(0.5, min(v2) * 0.45), max(v2) * 18.0)
        ax2.set_yticks([0, 1, 2])
        ax2.set_yticklabels(l2)
        ax2.invert_yaxis()
        ax2.set_xlabel("帧 / 画格数 (log10)", color="#94a3b8", fontsize=8.6)
        for idx_b, (bar, v) in enumerate(zip(b2, v2)):
            tag = " (原片)" if idx_b == 0 else f" ({_fmt_delta((1 - v / max(1, raw['frames'])) * 100)})"
            ax2.text(v * 1.16, bar.get_y() + bar.get_height() / 2, f"{v:,} 帧{tag}", va="center", fontsize=8.3, fontweight="bold", color="#f8fafc")

        # 3. Multi-model Token comparison
        ax3 = fig.add_subplot(gs[1, 0])
        tm_oai = tm.get("openai_high_512")
        tm_cld = tm.get("claude_vision")
        m_items = [
            ("Gemini\n单图258", tm_flat),
            ("Gemini\n768瓦片", tm_tile),
        ]
        if tm_oai:
            m_items.append(("OpenAI\nHigh512", tm_oai))
        if tm_cld:
            m_items.append(("Claude\nVision", tm_cld))
        m_items.append(("Qwen-VL\n28x28", tm_p28))
        _style(ax3, f"3. {len(m_items)} 种 VLM 口径 Token 估算 (千 tok)", "对比原生 1 FPS+音轨 vs 预处理（视觉+字幕文本）")
        m_labels = [lbl for lbl, _ in m_items]
        base_vals = [row["baseline_tokens"] / 1000.0 for _, row in m_items]
        dig_vis = [row["digest_visual_tokens"] / 1000.0 for _, row in m_items]
        dig_txt = [row["digest_text_tokens"] / 1000.0 for _, row in m_items]
        n_m = len(m_items)
        xm = np.arange(n_m)
        wb = 0.36 if n_m <= 3 else 0.38
        ax3.grid(axis="x", visible=False)
        ax3.grid(axis="y", color="#334155", linestyle="--", linewidth=0.6, alpha=0.65)
        ax3.bar(xm - wb / 2, base_vals, wb, color="#ef4444", label="原生 1 FPS + 音轨")
        ax3.bar(xm + wb / 2, dig_vis, wb, color="#8b5cf6", label="预处理 · 视觉")
        ax3.bar(xm + wb / 2, dig_txt, wb, bottom=dig_vis, color="#06b6d4", label="预处理 · 文本/字幕")
        ymax3 = max(max(base_vals), max(v + t for v, t in zip(dig_vis, dig_txt)), 0.1)
        ax3.set_ylim(0, ymax3 * 1.36)
        ax3.set_xticks(xm)
        ax3.set_xticklabels(m_labels, fontsize=7.8 if n_m >= 5 else 8.8)
        ax3.set_ylabel("估算 Token (k)", color="#94a3b8", fontsize=8.6)
        for i in range(n_m):
            dt = dig_vis[i] + dig_txt[i]
            sp = m_items[i][1]["saved_pct"]
            ax3.text(xm[i] - wb / 2, base_vals[i] + ymax3 * 0.02, f"{base_vals[i]:.0f}k" if base_vals[i] >= 100 else f"{base_vals[i]:.1f}k", ha="center", fontsize=6.6 if n_m >= 5 else 7.6, color="#fca5a5", fontweight="bold")
            ax3.text(xm[i] + wb / 2, dt + ymax3 * 0.02, f"{dt:.1f}k\n({_fmt_delta(sp)})", ha="center", fontsize=6.2 if n_m >= 5 else 7.2, color="#c4b5fd", fontweight="bold")
        ax3.legend(loc="upper left", ncol=3, frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.0)

        # 4. Total pixels
        ax4 = fig.add_subplot(gs[1, 1])
        _style(ax4, "4. 输入总像素量对比 (MP，对数刻度)", "1 MP = 100 万像素（按实际 JPEG 宽高统计）")
        v4 = [max(0.01, raw["pixels_mp"]), max(0.01, raw["fps1_pixels_mp"]), max(0.01, dig["pixels_mp"])]
        l4 = ["原片全帧像素", "1 FPS 抽帧像素", f"预处理 ({dig['images_count']}图)"]
        b4 = ax4.barh([0, 1, 2], v4, color=["#ef4444", "#fb923c", "#38bdf8"], height=0.52)
        ax4.set_xscale("log")
        ax4.set_xlim(max(0.005, min(v4) * 0.45), max(v4) * 18.0)
        ax4.set_yticks([0, 1, 2])
        ax4.set_yticklabels(l4)
        ax4.invert_yaxis()
        ax4.set_xlabel("百万像素 MP (log10)", color="#94a3b8", fontsize=8.6)
        for idx_b, (bar, v) in enumerate(zip(b4, v4)):
            tag = " (原片)" if idx_b == 0 else f" ({_fmt_delta((1 - v / max(0.01, raw['pixels_mp'])) * 100)})"
            ax4.text(v * 1.16, bar.get_y() + bar.get_height() / 2, f"{v:,.2f} MP{tag}", va="center", fontsize=8.3, fontweight="bold", color="#f8fafc")

        fig.text(0.045, 0.028, f"口径说明：{token_savings['note']}", fontsize=7.8, color="#64748b")
        fig.savefig(str(out_png), dpi=160, facecolor="#0f172a")
        plt.close(fig)
        return out_png
    except Exception:
        return None


def export_subtitles_srt(cues: Sequence[SubtitleCue], srt_path: Path) -> None:
    lines: List[str] = []
    for idx, c in enumerate(cues, start=1):
        lines.extend([str(idx), f"{format_srt_timestamp(c.start)} --> {format_srt_timestamp(c.end)}", c.text, ""])
    srt_path.write_text("\n".join(lines), encoding="utf-8")


def _format_score_tag(it: DigestItem) -> str:
    """将 0~100 透明评分卡格式化为紧凑单行提示。"""
    if it.score_100 <= 0.0:
        return ""
    top_parts = sorted(
        ((SCORE_WEIGHT_LABELS_ZH.get(k, k), v) for k, v in (it.score_breakdown or {}).items() if v >= 1.5),
        key=lambda x: x[1],
        reverse=True,
    )[:4]
    bd_txt = "+".join(f"{lbl}{val:.0f}" for lbl, val in top_parts)
    q_txt = f" | 画质{it.frame_quality:.0f}" if it.frame_quality > 0 else ""
    return f" | **分值 `{it.score_100:.1f}/100`** ({bd_txt}{q_txt})" if bd_txt else f" | **分值 `{it.score_100:.1f}/100`**{q_txt}"


def build_index_overview_markdown(
    video_path: Path,
    video_info: dict,
    preset: PresetConfig,
    chapters: Sequence[ChapterInfo],
    sheet_files: Sequence[str],
    cues: Sequence[SubtitleCue],
    subtitle_source: str,
    ocr_ref_cues: Sequence[SubtitleCue],
    audio: AudioAnalysis,
    query: str = "",
    asr_hint: str = "",
    token_savings: Optional[dict] = None,
    subtitles_srt_path: str = "",
    inline_all_subs: bool = False,
    max_inline_subs: int = 120,
    visual_tags: Sequence[VisualTag] = (),
    asr_corrections: Sequence[dict] = (),
    bm25_hits: Sequence[dict] = (),
    include_debug_stats: bool = False,
    auto_drilldown_image: str = "",
) -> str:
    """生成长视频分层索引模式 (--mode index) 的总览导读文档（默认极简无噪音，--debug-stats 时附加跑分统计）。"""
    dur = format_timestamp(video_info.get("duration", 0.0), include_ms=False)
    orient = "竖屏" if video_info.get("is_vertical") else "横屏"
    lines = [
        f"# 视频章节总览：`{video_path.name}`",
        "",
        "## 一、视频概览",
        f"- 时长：`{dur}` | `{video_info.get('width')}x{video_info.get('height')}`（{orient}）| 共 **{len(chapters)} 个章节**",
        f"- 总览接触表：" + "、".join(f"`{fn}`" for fn in sheet_files),
    ]
    if auto_drilldown_image:
        lines.append(f"- **提问自动聚焦拼图**：`{auto_drilldown_image}`（已针对下方 BM25 Top-1 命中段自动抽取高清画面）")
    if audio.has_audio:
        lines.append(
            f"- 音轨：有效发声占比 `{audio.active_ratio:.0%}` | 音量突增 **{len(audio.peaks)}** 处"
        )
    if include_debug_stats and token_savings:
        raw_s = token_savings["raw"]
        dig_s = token_savings["digest"]
        red_s = token_savings["reduction_pct"]
        t_tile = token_savings["token_models"]["gemini_1fps_tile768"]
        t_p28 = token_savings["token_models"]["patch_28x28"]
        sz_txt = f"省 {red_s['size_vs_raw']:.2f}%" if red_s["size_vs_raw"] >= 0 else f"增 {abs(red_s['size_vs_raw']):.1f}%"
        tile_txt = f"省 **{t_tile['saved_pct']:.1f}%**" if t_tile["saved_pct"] >= 0 else f"增 **{abs(t_tile['saved_pct']):.1f}%**"
        p28_txt = f"省 **{t_p28['saved_pct']:.1f}%**" if t_p28["saved_pct"] >= 0 else f"增 **{abs(t_p28['saved_pct']):.1f}%**"
        lines.append(
            f"- 上下文与体积估算：体积 `{raw_s['mb']:.2f} MB → {dig_s['total_mb']:.2f} MB`（{sz_txt}）"
            f" | Token（768 瓦片）`~{t_tile['baseline_tokens']:,} → ~{t_tile['digest_total_tokens']:,}`（{tile_txt}）"
            f" | Token（28×28 块）{p28_txt}"
        )
    if query:
        lines.append(f"- 关注问题：`{query}`（带 🎯 为命中章节）")

    lines.extend([
        "",
        "## 二、章节目录（按需下钻）",
        "| 章节 | 时间范围 | 图表格位 | 切镜/音峰 | 字幕摘录 / 关键词 | 下钻精读命令 |",
        "| :---: | :---: | :---: | :---: | :--- | :--- |",
    ])
    for ch in chapters:
        mark = " 🎯" if ch.query_hits else (" ★" if ch.keywords else "")
        ts_span = f"`{format_timestamp(ch.start_sec, False)} ~ {format_timestamp(ch.end_sec, False)}`"
        loc = f"`{ch.sheet_filename}` #{ch.cell_index}" if ch.sheet_filename else "-"
        stat = f"{ch.cuts_count} / {ch.audio_peaks_count}"
        sum_txt = (ch.summary_text or "_（无字幕）_").replace("|", "\\|")
        if ch.query_hits:
            sum_txt = f"**[命中: {'/'.join(ch.query_hits)}]** " + sum_txt
        elif ch.keywords:
            sum_txt = f"_({'/'.join(ch.keywords)})_ " + sum_txt
        cmd = f"`--range {format_timestamp(ch.start_sec, False)} {format_timestamp(ch.end_sec, False)} --mode digest`"
        lines.append(f"| **Ch{ch.chapter_id}**{mark} | {ts_span} | {loc} | {stat} | {sum_txt} | {cmd} |")

    subs_folded = (not inline_all_subs) and (len(cues) > max_inline_subs)
    if subs_folded:
        lines.extend([
            "",
            f"## 三、精选字幕锚点骨架（已自动折叠：共 **{len(cues)}** 条完整字幕保存在 `{Path(subtitles_srt_path).name if subtitles_srt_path else 'subtitles.srt'}`）",
            f"> 为防止超长视频首层文本 Token 爆炸，默认仅内联提问命中 🎯 / 高亮关键词 ★ 与各章首尾锚点句；如需展开全量字幕请读取 `{subtitles_srt_path or 'subtitles.srt'}` 或加 `--inline-all-subs`。",
        ])
        picked_ids: set[int] = set()
        # 1) 优先全部 query 命中句
        for ci, c in enumerate(cues):
            if c.query_hits:
                picked_ids.add(ci)
        # 2) 每章首句与尾句各保留 1 条锚点
        for ch in chapters:
            ch_idxs = [ci for ci, c in enumerate(cues) if min(c.end, ch.end_sec) - max(c.start, ch.start_sec) >= 0.15]
            if ch_idxs:
                picked_ids.add(ch_idxs[0])
                picked_ids.add(ch_idxs[-1])
        # 3) 补入高亮关键词句（总上限 80 条）
        hl_idxs = [ci for ci, c in enumerate(cues) if c.is_highlight and ci not in picked_ids]
        if len(hl_idxs) > 45:
            hl_idxs = [hl_idxs[int(k)] for k in np.linspace(0, len(hl_idxs) - 1, 45, dtype=int)]
        for ci in hl_idxs:
            if len(picked_ids) >= 80:
                break
            picked_ids.add(ci)
        # 4) 若高亮与章节首尾不足 28 条，适度均匀补采骨架句（避免过密插省略行反增 Token）
        if len(picked_ids) < 28:
            for k in np.linspace(0, len(cues) - 1, 24, dtype=int):
                picked_ids.add(int(k))
                if len(picked_ids) >= 32:
                    break
        shown_idxs = sorted(picked_ids)[:80]
        lines.append("```text")
        prev_ci = -1
        for ci in shown_idxs:
            if prev_ci >= 0 and ci - prev_ci > 1:
                lines.append(f"...(+{ci - prev_ci - 1}条)...")
            c = cues[ci]
            mark = " 🎯" if c.query_hits else (" ★" if c.is_highlight else "")
            lines.append(f"[{format_timestamp(c.start, False)} - {format_timestamp(c.end, False)}] {c.text}{mark}")
            prev_ci = ci
        if prev_ci >= 0 and prev_ci < len(cues) - 1:
            lines.append(f"...(+{len(cues) - 1 - prev_ci}条)...")
        lines.append("```")
    else:
        lines.extend(["", f"## 三、完整字幕骨架（来源：{subtitle_source}）"])
        if cues:
            lines.append("```text")
            for c in cues:
                mark = " 🎯" if c.query_hits else (" ★" if c.is_highlight else "")
                lines.append(f"[{format_timestamp(c.start, False)} - {format_timestamp(c.end, False)}] {c.text}{mark}")
            lines.append("```")
        else:
            lines.append(f"_（{subtitle_source}）_" + (f"  \n> 提示：{asr_hint}" if asr_hint else ""))

    if bm25_hits:
        lines.extend([
            "",
            "### 🎯 双轨声韵 BM25 高相关时间窗（15s 滑窗：字幕 + 画面花字，支持近音命中 `≈`）",
            "| 排名 | 时间窗 | 相关分 | 命中词 | 摘录 | 快捷下钻 |",
            "| :---: | :---: | :---: | :--- | :--- | :--- |",
        ])
        for rk, bh in enumerate(bm25_hits[:6], start=1):
            m_all = list(bh.get("matched_terms") or []) + [f"≈{p}" for p in (bh.get("phonetic_hits") or [])]
            snip = " / ".join((bh.get("tag_snippets") or [])[:1] + (bh.get("cue_snippets") or [])[:1]).replace("|", "\\|")
            lines.append(
                f"| #{rk} | `{bh['start_ts']}~{bh['end_ts']}` | `{bh['score']:.2f}` | {'、'.join(m_all[:4]) or '-'} | {snip[:60]} | `--range {bh['start_ts']} {bh['end_ts']} --mode digest` |"
            )

    if visual_tags:
        lines.extend([
            "",
            f"### 画面花字 / 视觉标签轨（`visual_tags`，共 {len(visual_tags)} 条非底部文字）",
            "```text",
        ])
        for vt in visual_tags[:28]:
            q_mk = " 🎯" if vt.query_hits else ""
            lines.append(f"[{format_timestamp(vt.timestamp, False)}|{vt.region}] {vt.text} ({vt.conf:.2f}){q_mk}")
        lines.append("```")

    if asr_corrections:
        lines.extend([
            "",
            f"### 声画交叉纠偏日志（已自动修正 {len(asr_corrections)} 处同音/近音词）",
            "```text",
        ])
        for cor in asr_corrections[:20]:
            lines.append(f"[{cor['ts']}] {cor['from']} -> {cor['to']}  ({cor['source']}, sim={cor['phonetic_sim']:.2f})")
        lines.append("```")

    if ocr_ref_cues:
        lines.extend([
            "",
            "### 画面硬字幕 / 专有名词参考（可用于纠正 ASR 同音错字）",
            "```text",
        ])
        for c in ocr_ref_cues[:40]:
            lines.append(f"[{format_timestamp(c.start, False)}] {c.text}")
        lines.append("```")

    reuse_tip = (
        f"（可加 `--reuse-subtitles \"{subtitles_srt_path}\"` 跳过重跑转写）"
        if subtitles_srt_path
        else ""
    )
    lines.extend([
        "",
        f"> 如需细看某段画面，运行 `--range START END --mode digest`{reuse_tip}；局部 1~3 秒放大用 `--zoom START END`。",
    ])
    return "\n".join(lines) + "\n"


def build_chat_context_markdown(
    video_name: str,
    video_info: dict,
    items: Sequence[DigestItem],
    cues: Sequence[SubtitleCue],
    top_title: str = "",
    audio: Optional[AudioAnalysis] = None,
    visual_tags: Sequence[VisualTag] = (),
    query: str = "",
) -> str:
    """
    专为 AI 群聊助手 / AI 养成打造的「零人设污染」纯净看片剧本：
    - 绝不包含“请按时间线客观总结”的指令注入（把说话风格 100% 留给 Bot 自己的人设）；
    - 绝不包含 Token 省流喜报、0~100 打分拆解等噪音；
    - 仅以极简、客观、高密度的时间轴形式提供【画面图片说明 + 台词对白 + 画面文字/吐槽花字】。
    """
    dur = format_timestamp(video_info.get("duration", 0.0), include_ms=False)
    orient = "竖屏" if video_info.get("is_vertical") else "横屏"
    img_items = [it for it in items if it.kind in ("keyframe", "grid")]
    lines = [
        f"[视频内容参考] 文件：{video_name}（时长 {dur}，{orient}）",
    ]
    if top_title:
        lines.append(f"视频顶部标题：{top_title}")
    if query:
        lines.append(f"用户特别关注：{query}")

    lines.append("")
    lines.append("【画面顺序】（拼图请按格内 #1→#2→... 从左到右、从上到下顺着时间看）")
    for idx, it in enumerate(img_items, start=1):
        ov = cues_overlapping(cues, it.start_time, it.end_time, pad=0.25)
        sub_inline = " / ".join(c.text for c in ov[:3])
        if it.kind == "grid":
            span_txt = f"{format_timestamp(it.start_time, False)}~{format_timestamp(it.end_time, False)}"
            lines.append(f"图{idx} `{it.image_filename}`：全片时序分镜拼图 ({it.grid_rows}×{it.grid_cols}, {span_txt})")
        else:
            ts_txt = format_timestamp(it.start_time, False)
            sub_part = f" | 同期台词：「{sub_inline}」" if sub_inline else ""
            lines.append(f"图{idx} `{it.image_filename}`：{ts_txt} 清晰特写帧（{it.trigger_reason}）{sub_part}")

    if cues:
        lines.append("")
        lines.append("【视频台词/字幕】")
        for c in cues[:80]:
            lines.append(f"[{format_timestamp(c.start, False)}] {c.text}")
        if len(cues) > 80:
            lines.append(f"...（其余 {len(cues) - 80} 句见字幕文件）")
    elif audio and audio.has_audio:
        lines.append("")
        lines.append("【音频】无明显人声对白（主要为 BGM/环境音，请直接结合画面动作与表情理解）")

    if visual_tags:
        lines.append("")
        lines.append("【画面文字/花字】")
        for vt in visual_tags[:16]:
            lines.append(f"[{format_timestamp(vt.timestamp, False)}] {vt.text}")

    return "\n".join(lines) + "\n"


def build_human_notes_markdown(
    video_name: str,
    video_info: dict,
    items: Sequence[DigestItem],
    cues: Sequence[SubtitleCue],
    visual_tags: Sequence[VisualTag] = (),
    contact_sheets: Sequence[str] = (),
    top_title: str = "",
) -> str:
    """生成带相对路径内嵌图片 `![](images/xxx.jpg)` 的人类可读图文笔记（Obsidian / VS Code 开箱直看）。"""
    dur = format_timestamp(video_info.get("duration", 0.0), include_ms=False)
    lines = [
        f"# {top_title or video_name}",
        "",
        f"> 时长 `{dur}` | 分辨率 `{video_info.get('width')}x{video_info.get('height')}`",
        "",
    ]
    for cs in contact_sheets:
        lines.extend([f"## 全片分镜总览", "", f"![总览接触表](images/{cs})", ""])

    img_items = [it for it in items if it.kind in ("keyframe", "grid") and it.image_filename]
    if img_items:
        lines.append("## 精选画面时间轴")
        lines.append("")
        for idx, it in enumerate(img_items, start=1):
            ts_lbl = (
                f"{format_timestamp(it.start_time, False)} ~ {format_timestamp(it.end_time, False)}"
                if it.kind == "grid"
                else format_timestamp(it.start_time, False)
            )
            lines.append(f"### {idx}. `{ts_lbl}` — {it.trigger_reason}")
            lines.append("")
            lines.append(f"![{it.image_filename}](images/{it.image_filename})")
            ov = cues_overlapping(cues, it.start_time, it.end_time, pad=0.25)
            if ov:
                lines.append("")
                for c in ov[:4]:
                    lines.append(f"- `[{format_timestamp(c.start, False)}]` {c.text}")
            lines.append("")

    if visual_tags:
        lines.extend(["## 画面花字 / 关键文字", ""])
        for vt in visual_tags[:24]:
            lines.append(f"- `[{format_timestamp(vt.timestamp, False)}]` {vt.text}")
        lines.append("")

    if cues:
        lines.extend(["## 完整字幕记录", ""])
        for c in cues:
            lines.append(f"- `[{format_timestamp(c.start, False)}]` {c.text}")
        lines.append("")

    return "\n".join(lines)


def build_compact_json_payload(summary: dict) -> dict:
    """面向 Agent / Bot 的紧凑 stdout JSON 句柄（<30 行，避免 500 行全量 manifest 导致上下文双重付账）。"""
    if summary.get("status") == "error":
        return summary
    return {
        "status": summary.get("status", "ok"),
        "mode": summary.get("mode", "digest"),
        "preset": summary.get("preset", ""),
        "video": summary.get("video", ""),
        "duration_sec": summary.get("duration_sec", 0.0),
        "range_sec": summary.get("range_sec"),
        "output_dir": summary.get("output_dir", ""),
        "images_count": summary.get("images_count", 0),
        "images": summary.get("images", []),
        "image_paths": summary.get("image_paths", []),
        "contact_sheets": summary.get("contact_sheets", []),
        "auto_drilldown_image": summary.get("auto_drilldown_image", ""),
        "subtitles_count": summary.get("subtitles_count", 0),
        "subtitles_srt": summary.get("subtitles_srt", ""),
        "visual_tags_count": summary.get("visual_tags_count", 0),
        "visual_tags": [
            {"ts": format_timestamp(float(vt.get("timestamp", 0.0)), False), "text": vt.get("text", "")}
            for vt in (summary.get("visual_tags") or [])[:12]
        ],
        "bm25_hits": [
            {
                "range": f"{h.get('start_ts')}~{h.get('end_ts')}",
                "score": h.get("score"),
                "terms": h.get("matched_terms") or h.get("phonetic_hits") or [],
            }
            for h in (summary.get("bm25_hits") or [])[:5]
        ],
        "prompt_markdown": summary.get("prompt_markdown", ""),
        "notes_markdown": summary.get("notes_markdown", ""),
        "manifest_json": str(Path(summary.get("output_dir", "")) / "manifest.json") if summary.get("output_dir") else "",
        "elapsed_sec": summary.get("elapsed_sec", 0.0),
    }


def build_ai_prompt_markdown(
    video_name: str,
    video_info: dict,
    preset: PresetConfig,
    items: Sequence[DigestItem],
    cues: Sequence[SubtitleCue],
    subtitle_source: str,
    top_title: str,
    sub_band: Tuple[float, float],
    audio: AudioAnalysis,
    query: str = "",
    asr_hint: str = "",
    contact_sheet_name: str = "",
    ocr_ref_cues: Sequence[SubtitleCue] = (),
    token_savings: Optional[dict] = None,
    visual_tags: Sequence[VisualTag] = (),
    asr_corrections: Sequence[dict] = (),
    bm25_hits: Sequence[dict] = (),
    weights_profile: str = "",
    include_debug_stats: bool = False,
) -> str:
    if preset.name == "chat" and not include_debug_stats:
        return build_chat_context_markdown(
            video_name=video_name,
            video_info=video_info,
            items=items,
            cues=cues,
            top_title=top_title,
            audio=audio,
            visual_tags=visual_tags,
            query=query,
        )

    dur = format_timestamp(video_info.get("duration", 0.0), include_ms=False)
    orient = "竖屏" if video_info.get("is_vertical") else "横屏"
    img_items = [it for it in items if it.kind in ("keyframe", "grid")]
    revisit_cnt = sum(1 for it in items if it.kind == "revisit")
    range_sec = video_info.get("range_sec")

    lines = [
        f"# 视频图文剧本：`{video_name}`",
        "",
        "## 一、视频信息",
        f"- 原视频：`{dur}` | `{video_info.get('width')}x{video_info.get('height')}`（{orient}）| 主图 **{len(img_items)}** 张"
        + (f" + 分镜总览表 `{contact_sheet_name}`" if contact_sheet_name else "")
        + (f"（省略 {revisit_cnt} 处重复镜头）" if revisit_cnt else ""),
        "- 拼图 (`grid`) 请按格内 `#1 → #2 → ...`（从左到右、从上到下）依时间顺序阅读。",
    ]
    if range_sec:
        lines.append(
            f"- 局部精读区间：`{format_timestamp(range_sec[0], False)} ~ {format_timestamp(range_sec[1], False)}`（绝对时间戳）"
        )
    if include_debug_stats and token_savings:
        t_flat = token_savings["token_models"]["gemini_1fps_flat"]
        t_tile = token_savings["token_models"]["gemini_1fps_tile768"]
        t_oai = token_savings["token_models"].get("openai_high_512")
        t_cld = token_savings["token_models"].get("claude_vision")
        t_p28 = token_savings["token_models"]["patch_28x28"]
        raw_s = token_savings["raw"]
        dig_s = token_savings["digest"]
        def _sd(v: float) -> str:
            return f"省 {v:.1f}%" if v >= 0 else f"增 {abs(v):.1f}%"
        extra_m = ""
        if t_oai:
            extra_m += f" | OpenAI512 `~{t_oai['digest_total_tokens']:,}`（{_sd(t_oai['saved_pct'])}）"
        if t_cld:
            extra_m += f" | Claude `~{t_cld['digest_total_tokens']:,}`（{_sd(t_cld['saved_pct'])}）"
        lines.append(
            f"- **上下文 Token 估算**：体积 `{raw_s['mb']:.2f} → {dig_s['total_mb']:.2f} MB`"
            f" | Gemini单图 `~{t_flat['baseline_tokens']:,} → ~{t_flat['digest_total_tokens']:,}`（{_sd(t_flat['saved_pct'])}）"
            f" | 768瓦片 `~{t_tile['digest_total_tokens']:,}`（{_sd(t_tile['saved_pct'])}）"
            f"{extra_m}"
            f" | 28×28块（{_sd(t_p28['saved_pct'])}）"
        )
    if video_info.get("outro_trimmed_at") is not None:
        lines.append(f"- 已跳过平台片尾：`{format_timestamp(video_info['outro_trimmed_at'], False)} ~ {dur}`")
    if top_title:
        lines.append(f"- 画面顶部标题：`{top_title}`")
    if audio.has_audio:
        pk_str = "、".join([f"`{format_timestamp(p.timestamp, False)}`" for p in audio.peaks[:5]]) or "整体平稳"
        lines.append(f"- 音轨：发声占比 `{audio.active_ratio:.0%}` | 音量突增点：{pk_str}")
        if audio.saved_wav:
            lines.append(f"- 已导出音轨：`{audio.saved_wav}`")
    if query:
        lines.append(f"- 关注问题：`{query}`")

    lines.extend(["", "## 二、图文同步时间轴"])
    if contact_sheet_name:
        lines.append(f"0. **`{contact_sheet_name}`** — 全片分镜总览接触表")
    img_no = 1
    for it in items:
        ov = cues_overlapping(cues, it.start_time, it.end_time, pad=0.25)
        sub_inline = " / ".join([c.text for c in ov])
        sub_note = f"  \n  > 同期字幕：“{sub_inline}”" if sub_inline else ""

        sc_tag = _format_score_tag(it) if include_debug_stats else ""
        if it.kind == "keyframe":
            lines.append(f"{img_no}. **`{it.image_filename}`** — `{format_timestamp(it.start_time)}`{sc_tag} | _{it.trigger_reason}_{sub_note}")
            img_no += 1
        elif it.kind == "grid":
            lines.append(
                f"{img_no}. **`{it.image_filename}`** — {it.description} | "
                f"`{format_timestamp(it.start_time)} ~ {format_timestamp(it.end_time)}`{sc_tag} | _{it.trigger_reason}_{sub_note}"
            )
            img_no += 1
        elif it.kind == "revisit":
            ref_txt = f"与 `{it.revisit_ref}` 相似" if it.revisit_ref else "与前序镜头相似"
            lines.append(
                f"- _[去重省略] `{format_timestamp(it.start_time, False)} ~ {format_timestamp(it.end_time, False)}` "
                f"画面切回（{ref_txt}）_{sub_note}"
            )

    lines.extend(["", f"## 三、字幕时间轴（{subtitle_source}）"])
    if cues:
        lines.append("```text")
        for c in cues:
            mark = " 🎯" if c.query_hits else (" ★" if c.is_highlight else "")
            lines.append(f"[{format_timestamp(c.start, False)} - {format_timestamp(c.end, False)}] {c.text}{mark}")
        lines.append("```")
    else:
        lines.append(f"_（{subtitle_source}）_" + (f"  \n> 提示：{asr_hint}" if asr_hint else ""))

    if bm25_hits:
        lines.extend(["", "### 🎯 高相关命中时间段", "```text"])
        for rk, bh in enumerate(bm25_hits[:5], start=1):
            m_all = list(bh.get("matched_terms") or []) + [f"≈{p}" for p in (bh.get("phonetic_hits") or [])]
            lines.append(f"#{rk} [{bh['start_ts']}~{bh['end_ts']}] score={bh['score']:.2f} 命中={','.join(m_all[:4])}")
        lines.append("```")

    if visual_tags:
        lines.extend(["", f"### 画面花字 / 视觉文字（共 {len(visual_tags)} 条）", "```text"])
        for vt in visual_tags[:24]:
            q_mk = " 🎯" if vt.query_hits else ""
            lines.append(f"[{format_timestamp(vt.timestamp, False)}|{vt.region}] {vt.text}{q_mk}")
        lines.append("```")

    if include_debug_stats and asr_corrections:
        lines.extend(["", f"### 声画交叉纠偏日志（自动修正 {len(asr_corrections)} 处）", "```text"])
        for cor in asr_corrections[:16]:
            lines.append(f"[{cor['ts']}] {cor['from']} -> {cor['to']} ({cor['source']}, sim={cor['phonetic_sim']:.2f})")
        lines.append("```")

    if ocr_ref_cues:
        lines.extend([
            "",
            "### 画面硬字幕参考",
            "```text",
        ])
        for c in ocr_ref_cues[:30]:
            lines.append(f"[{format_timestamp(c.start, False)}] {c.text}")
        lines.append("```")

    if include_debug_stats:
        lines.extend(["", "## 四、提问区"])
        if query:
            lines.append(f"1. **优先回答用户问题**：{query}")
        else:
            lines.append("1. 用简洁的时间线概括这段视频讲了什么、核心结论/反转是什么？")
    return "\n".join(lines) + "\n"


def process_video(
    video_path: Path,
    output_dir: Path,
    preset_name: str = "auto",
    max_images: Optional[int] = None,
    sample_fps: Optional[float] = None,
    grid_spec: Optional[str] = None,
    subtitle_mode: str = "auto",
    manual_sub_band: Optional[Tuple[float, float]] = None,
    ocr_lang: str = "zh-Hans-CN",
    highlight_roi: bool = True,
    disable_top_title: bool = False,
    keep_outro: bool = False,
    query: str = "",
    enable_audio: bool = True,
    save_audio: bool = False,
    asr_mode: str = "auto",
    asr_lang: str = "zh",
    asr_model: str = "auto",
    device: str = "auto",
    mode: str = "auto",
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
    enable_contact_sheet: bool = True,
    reuse_subtitles: Optional[Path] = None,
    comparison_chart: bool = False,
    debug_plot: bool = False,
    token_budget: Optional[int] = None,
    inline_all_subs: bool = False,
    weights_spec: Optional[str] = None,
    mmr_lambda: float = 0.68,
    enable_visual_tags: bool = True,
    enable_cross_correct: bool = True,
    decoder: str = "auto",
    asr_api_url: str = "",
    asr_api_key: str = "",
    asr_api_model: str = "",
    debug_stats: bool = False,
    auto_drilldown: bool = True,
) -> dict:
    t0 = time.perf_counter()
    if max_images is not None and max_images < 1:
        raise ValueError(f"--max-images 必须 >= 1，当前为: {max_images}")
    if token_budget is not None and token_budget < 258:
        raise ValueError(f"--token-budget 必须 >= 258（至少 1 个视觉瓦片），当前为: {token_budget}")
    if sample_fps is not None and (not math.isfinite(sample_fps) or sample_fps <= 0):
        raise ValueError(f"--sample-fps 必须 > 0，当前为: {sample_fps}")
    if not (0.10 <= float(mmr_lambda) <= 1.0):
        raise ValueError(f"--mmr-lambda 必须在 [0.1, 1.0] 之间，当前为: {mmr_lambda}")

    has_range = (range_start is not None) or (range_end is not None)
    meta = probe_video_meta(video_path)
    full_dur = float(meta.get("duration") or 0.0)
    if has_range:
        rs_val = max(0.0, float(range_start or 0.0))
        re_val = float(range_end) if range_end is not None else full_dur
        if full_dur > 0 and re_val > full_dur:
            re_val = full_dur
        if re_val <= rs_val and (full_dur > 0 or range_end is not None):
            raise ValueError(f"--range 区间无效: {rs_val:.2f}s ~ {re_val:.2f}s（视频总长 {full_dur:.2f}s）。")
        span_est = max(0.5, re_val - rs_val) if re_val > rs_val else full_dur
    else:
        rs_val, re_val = None, None
        span_est = full_dur

    base_preset = resolve_preset(preset_name, meta, span_duration=span_est if has_range else None)
    dyn_fps = compute_dynamic_sample_fps(span_est, base_preset, explicit_fps=sample_fps)
    preset = dataclasses.replace(
        base_preset,
        sample_fps=dyn_fps,
        max_images=max_images if max_images is not None else base_preset.max_images,
        grid_spec=grid_spec if grid_spec is not None else base_preset.grid_spec,
        extract_top_title=False if disable_top_title else base_preset.extract_top_title,
        trim_platform_outro=False if (keep_outro or has_range) else base_preset.trim_platform_outro,
        audio_guided=enable_audio and base_preset.audio_guided,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    if images_dir.exists():
        shutil.rmtree(images_dir)

    range_note = f" | 区间 {format_timestamp(rs_val or 0.0, False)}~{format_timestamp(re_val or full_dur, False)}" if has_range else ""
    score_weights, weights_profile = parse_score_weights(
        weights_spec, preset_name=preset.name, has_query=bool(query and query.strip())
    )
    want_nonkey = bool(
        (mode == "index" and sample_fps is None and span_est >= 180.0 and preset.name != "slides")
        or (mode == "auto" and (not has_range) and sample_fps is None and span_est >= 420.0 and preset.name != "slides")
    )
    want_vtags = bool(
        enable_visual_tags
        and subtitle_mode != "none"
        and span_est >= 4.0
        and importlib.util.find_spec("rapidocr_onnxruntime")
    )
    if want_vtags:
        if preset.name == "chat":
            dyn_anchor_cnt = max(4, min(6, int(round(3.0 + span_est / 20.0))))
        else:
            dyn_anchor_cnt = max(4, min(18, int(round(3.5 + 3.2 * math.log1p(max(0.0, span_est) / 15.0)))))
    else:
        dyn_anchor_cnt = 0
    anchor_frames: List[Tuple[int, float, np.ndarray]] = []

    log_info(
        f"[配置] 预设: {preset.name} | {'竖屏' if meta['is_vertical'] else '横屏'} {meta['width']}x{meta['height']} "
        f"| {meta['duration']:.1f}s{range_note} | 设备: {device} | 权重: {weights_profile}"
    )
    log_info(f"[1/4] 亚像素防抖扫描 + 三帧差分/驻留阶跃 + 自动字幕带探测 ({preset.sample_fps} FPS) ...")
    metrics, video_info, sub_band, sub_auto = scan_video_dynamics(
        video_path,
        preset=preset,
        manual_sub_band=manual_sub_band,
        keep_small_bgr=False,
        range_start=rs_val,
        range_end=re_val,
        prefer_keyframe_scan=want_nonkey,
        decoder=decoder,
        anchor_count=dyn_anchor_cnt,
        anchor_out=anchor_frames if dyn_anchor_cnt > 0 else None,
    )
    band_tag = "自动探测" if sub_auto else ("手动指定" if manual_sub_band else "预设默认（未屏蔽运动区）" if preset.auto_subtitle_band else "预设默认")
    outro_note = f" | 已裁片尾 ({video_info['outro_trimmed_at']:.1f}s~{video_info['duration']:.1f}s)" if video_info.get("outro_trimmed_at") is not None else ""
    dec_note = f" | {video_info.get('decoder_backend', 'opencv')}"
    stream_tag = " | 流式低内存" + ("+跳跃Seek" if video_info.get("jump_seek_used") else "") if video_info.get("streaming_scan") else ""
    log_info(
        f"      采样 {video_info['sampled_count']} 帧（跳过 {video_info['blur_count']} 帧模糊帧）"
        f"| 字幕带: {sub_band[0]:.0%}~{sub_band[1]:.0%} ({band_tag}){dec_note}{outro_note}{stream_tag}"
    )

    content_start = float(video_info.get("content_start", 0.0))
    content_end = float(video_info.get("content_duration", 0.0))
    effective_span = float(video_info.get("effective_span") or max(0.0, content_end - content_start))
    audio_offset = float(rs_val or 0.0) if has_range else 0.0

    # 音频通道提取与流式分块分析（支持 --range 精准截取与动态超时）
    audio = AudioAnalysis()
    tmp_wav = output_dir / "audio_16k.wav"
    wav_created = False
    if enable_audio or save_audio or asr_mode in ("force", "prefer"):
        ok_wav, audio_backend = extract_audio_wav(
            video_path,
            tmp_wav,
            scratch_dir=output_dir,
            start_sec=rs_val if has_range else None,
            end_sec=re_val if has_range else (video_info["outro_trimmed_at"] if video_info.get("outro_trimmed_at") else None),
            duration_hint=effective_span or full_dur,
        )
        if ok_wav:
            wav_created = True
            audio = analyze_audio_wav(tmp_wav, backend=audio_backend, max_time=content_end, time_offset=audio_offset)
            if audio.has_audio:
                log_info(
                    f"      [音频] {audio_backend} 提取成功 | 发声占比 {audio.active_ratio:.0%} "
                    f"| 突增波峰 {len(audio.peaks)} 个 | 静音停顿 {len(audio.silence_gaps)} 处"
                )
                if save_audio:
                    audio.saved_wav = str(tmp_wav)

    log_info(f"[2/4] 提取视频字幕与常驻标题 (模式: {subtitle_mode}, ASR: {asr_mode}) ...")
    cues: List[SubtitleCue] = []
    ocr_ref_cues: List[SubtitleCue] = []
    visual_tags: List[VisualTag] = []
    visual_hotwords: List[str] = []
    asr_corrections: List[dict] = []
    sub_source = ""
    top_title = ""
    asr_hint = ""
    has_local_asr = any(importlib.util.find_spec(m) for m in ("faster_whisper", "whisper", "funasr_onnx"))
    has_ext_asr = bool((asr_api_url or os.environ.get("VD_ASR_API_URL") or "").strip())
    has_any_asr = has_local_asr or has_ext_asr
    used_asr_primary = False

    def _run_asr_pipeline(enable_vad_gate_now: bool, hw_list: Sequence[str]) -> Tuple[List[SubtitleCue], str]:
        if has_ext_asr:
            if enable_vad_gate_now:
                has_sp, sp_sec, vad_m = _check_speech_presence_wav(tmp_wav)
                if not has_sp:
                    log_info(f"      [ASR] 前置人声门控 ({vad_m}) 仅检出 {sp_sec:.2f}s 疑似语音，跳过外部 ASR 请求。")
                    return [], ""
            ext_cues, ext_src = try_external_asr_api(
                tmp_wav,
                max_time=content_end,
                api_url=asr_api_url,
                api_key=asr_api_key,
                api_model=asr_api_model,
                lang=asr_lang,
                time_offset=audio_offset,
            )
            if ext_cues:
                return ext_cues, ext_src
        if has_local_asr:
            return try_local_asr(
                tmp_wav, max_time=content_end, lang=asr_lang, device=device, asr_model=asr_model,
                time_offset=audio_offset, enable_vad_gate=enable_vad_gate_now, hotwords=hw_list,
            )
        return [], ""

    if anchor_frames:
        visual_tags, visual_hotwords = extract_visual_tags_from_anchors(
            anchor_frames, sub_band=sub_band, is_vertical=bool(video_info.get("is_vertical")),
            device=device, max_frames=dyn_anchor_cnt,
        )
        anchor_frames.clear()
        if visual_tags:
            log_info(
                f"      [花字轨] 稀疏全幅 OCR 捕获 {len(visual_tags)} 条非底部花字"
                + (f" | 视觉热词: {', '.join(visual_hotwords[:6])}" if visual_hotwords else "")
            )

    reused_sub_loaded = False
    if reuse_subtitles is not None:
        rp = Path(reuse_subtitles)
        if rp.is_dir():
            cand_srt = rp / "subtitles.srt"
            if cand_srt.exists():
                rp = cand_srt
        if not rp.exists() or not rp.is_file():
            raise FileNotFoundError(f"--reuse-subtitles 指定的字幕文件不存在: {reuse_subtitles}")
        raw_sub_txt = rp.read_text(encoding="utf-8", errors="ignore")
        parsed_reuse = parse_srt_or_vtt(raw_sub_txt)
        if parsed_reuse:
            cues = parsed_reuse
            sub_source = f"复用已有字幕 ({rp.name})"
            reused_sub_loaded = True
            log_info(f"      [字幕复用] 已从 {rp.name} 加载 {len(cues)} 条字幕（跳过 OCR/ASR）")

    if not reused_sub_loaded and subtitle_mode in ("auto", "sidecar"):
        cues, sub_source = try_sidecar_subtitles(video_path)
    if not reused_sub_loaded and not cues and subtitle_mode in ("auto", "soft"):
        cues, sub_source = try_embedded_soft_subtitles(video_path, scratch_dir=output_dir)

    if cues and has_range:
        r_lo = float(rs_val) if rs_val is not None else content_start
        r_hi = float(re_val) if re_val is not None else content_end
        cues = [c for c in cues if min(c.end, r_hi) - max(c.start, r_lo) > 0.05]

    # ASR 优先路径（--asr prefer、已配极速外部 ASR 的 chat 模式、或较长口播视频跳过海量 OCR 直出完整转写）
    prefer_asr_now = (
        not reused_sub_loaded
        and not cues
        and subtitle_mode == "auto"
        and wav_created
        and has_any_asr
        and (
            (asr_mode == "prefer" and audio.active_ratio >= 0.12)
            or (asr_mode == "auto" and has_ext_asr and preset.name == "chat" and audio.has_audio and audio.active_ratio >= 0.12)
            or (asr_mode == "auto" and effective_span >= 240.0 and audio.has_audio and audio.active_ratio >= 0.30)
        )
    )
    if prefer_asr_now:
        asr_cues, asr_src = _run_asr_pipeline(enable_vad_gate_now=True, hw_list=visual_hotwords)
        if asr_cues:
            cues, sub_source = asr_cues, asr_src
            used_asr_primary = True

    need_hard = (not reused_sub_loaded) and ((subtitle_mode == "hard") or (subtitle_mode == "auto" and not cues))
    need_title = preset.extract_top_title and subtitle_mode != "none"
    hard_cues_raw: List[SubtitleCue] = []
    if need_hard or need_title:
        hard_cues, hard_src, top_title = extract_hard_subs_and_title(
            video_path, metrics, video_info, sub_band=sub_band, preset=preset,
            need_hard_subs=need_hard, ocr_lang=ocr_lang, scratch_dir=output_dir,
            sub_band_strict=(sub_auto or manual_sub_band is not None or not preset.auto_subtitle_band),
            device=device,
        )
        if need_hard and hard_cues:
            hard_cues_raw = hard_cues
            cues, sub_source = hard_cues, hard_src

    # 本地/外部 ASR 兜底 & OCR+ASR 协同补全（高发声视频硬字幕残缺时自动互补，保留 OCR 供专有名词纠偏）
    need_asr_augment = (
        (not reused_sub_loaded)
        and asr_mode == "auto"
        and subtitle_mode == "auto"
        and bool(hard_cues_raw)
        and has_any_asr
        and should_augment_ocr_with_asr(hard_cues_raw, audio, effective_span)
    )
    should_asr = (not reused_sub_loaded) and (
        (asr_mode == "force")
        or (asr_mode == "auto" and not cues and subtitle_mode != "none" and audio.has_audio)
        or (asr_mode == "prefer" and not cues and subtitle_mode != "none" and audio.has_audio)
        or need_asr_augment
    )
    if should_asr and wav_created:
        if need_asr_augment:
            log_info(f"      [字幕协同] 检测到高发声视频硬字幕 OCR 仅覆盖 {len(hard_cues_raw)} 条，自动启用 ASR 补全并保留 OCR 参考 ...")
        combined_hw = list(visual_hotwords)
        extra_hw_src = ([top_title] if top_title else []) + [c.text for c in hard_cues_raw[:40]]
        if extra_hw_src:
            for hw in extract_hotwords_from_texts(extra_hw_src, max_words=16):
                if hw not in combined_hw:
                    combined_hw.append(hw)
        asr_cues, asr_src = _run_asr_pipeline(enable_vad_gate_now=(asr_mode != "force"), hw_list=combined_hw)
        if asr_cues:
            if hard_cues_raw:
                ocr_ref_cues = [c for c in hard_cues_raw if score_ocr_candidate(c.text) >= 5.0]
                sub_source = f"{asr_src} + 画面硬字幕参考 ({len(ocr_ref_cues)} 条)"
            else:
                sub_source = asr_src
            cues = asr_cues
            used_asr_primary = True
        elif audio.has_audio and not cues:
            if has_any_asr:
                asr_hint = "已运行 ASR，但未检出有效人声字幕（可能为纯音乐/环境音；可加 `--save-audio` 导出音轨复核）。"
            else:
                asr_hint = "检测到有效音轨但未配置 ASR；可安装 `pip install faster-whisper` 或配置环境变量 `VD_ASR_API_URL` 接入极速语音接口。"

    # 声画交叉纠偏闭环：低置信度词微回查 (<=12 帧) + 模糊声韵骨架编辑距离对齐
    if enable_cross_correct and used_asr_primary and cues:
        recheck_rows: List[Tuple[float, str, float]] = []
        if subtitle_mode != "none" and importlib.util.find_spec("rapidocr_onnxruntime") and any(c.low_conf_words for c in cues):
            recheck_rows = micro_recheck_low_conf_cues(
                video_path, cues, sub_band=sub_band, is_vertical=bool(video_info.get("is_vertical")),
                max_frames=12, device=device,
            )
        if visual_tags or ocr_ref_cues or recheck_rows:
            cues, asr_corrections = cross_correct_asr_with_visual_ocr(
                cues, visual_tags=visual_tags, ocr_ref_cues=ocr_ref_cues, recheck_texts=recheck_rows,
            )
            if asr_corrections:
                sample_fx = "、".join(f"{x['from']}→{x['to']}" for x in asr_corrections[:4])
                log_info(f"      [声画纠偏] 自动修正 {len(asr_corrections)} 处同音/近音词（{sample_fx}）")

    # 若用户不需要保留 WAV，清理临时文件
    if wav_created and not save_audio and tmp_wav.exists():
        tmp_wav.unlink(missing_ok=True)

    query_terms = extract_query_terms(query)
    cues = annotate_cues(cues, query_terms=query_terms)
    bm25_hits: List[dict] = []
    if query_terms and (cues or visual_tags):
        bm25_hits = search_dual_track_bm25(query, cues, visual_tags=visual_tags, window_sec=15.0, stride_sec=7.5, top_k=8)
        if bm25_hits:
            log_info(f"      [双轨BM25] 命中 {len(bm25_hits)} 个高相关 15s 滑窗（Top1: {bm25_hits[0]['start_ts']}~{bm25_hits[0]['end_ts']}, score={bm25_hits[0]['score']:.2f}）")

    if subtitle_mode == "none" and not cues:
        sub_source = "已关闭字幕提取"
    elif not sub_source:
        sub_source = "未检出有效字幕"

    if cues:
        export_subtitles_srt(cues, output_dir / "subtitles.srt")
    subtitles_srt_str = str(output_dir / "subtitles.srt") if cues else ""

    total_cuts = int(video_info.get("hard_cuts_count", 0)) + int(video_info.get("soft_cuts_count", 0))
    eff_mode = resolve_effective_mode(
        requested_mode=mode,
        content_duration=effective_span,
        total_cuts=total_cuts,
        cues_count=len(cues),
        preset_name=preset.name,
        has_range=has_range,
    )
    total_frames = max(1, int(video_info.get("total_frames") or 0))
    native_fps_eff = max(1.0, float(video_info.get("native_fps") or 25.0))
    denom_frames = (
        max(1, min(total_frames, int(round(effective_span * native_fps_eff))))
        if (has_range and effective_span > 0)
        else total_frames
    )
    prompt_path = output_dir / "prompt_for_ai.md"

    # ---- 分支 A：长视频分层章节总览模式 (--mode index) ----
    if eff_mode == "index":
        log_info(f"[3/4] 长视频分层索引模式：平滑切分章节并渲染 4×4 总览接触表 ...")
        chapters = segment_video_chapters(metrics, cues, audio, preset)
        images_dir.mkdir(parents=True, exist_ok=True)
        sheet_files: List[str] = []
        per_sheet = 16
        for page_i in range(0, len(chapters), per_sheet):
            chunk = chapters[page_i:page_i + per_sheet]
            page_no = page_i // per_sheet + 1
            s_name = f"{page_no:02d}_chapter_sheet_p{page_no}.jpg"
            entries = []
            for local_idx, ch in enumerate(chunk, start=1):
                ch.sheet_filename = s_name
                ch.cell_index = local_idx
                lbl = f"Ch{ch.chapter_id} {format_timestamp(ch.start_sec, False)}-{format_timestamp(ch.end_sec, False)}"
                entries.append((ch.rep_frame_idx, lbl))
            hdr = (
                f"章节总览接触表 P{page_no}（Ch{chunk[0].chapter_id}~Ch{chunk[-1].chapter_id} / 共 {len(chapters)} 章）| "
                f"{video_path.name}"
            )
            saved = render_contact_sheet(
                video_path, entries, images_dir / s_name, header_title=hdr, is_vertical=bool(video_info.get("is_vertical"))
            )
            if saved is not None:
                sheet_files.append(s_name)

        log_info("[4/4] 生成 chapters.json 与 overview.md" + ("（+ 声画诊断图）" if debug_plot else "") + " ...")
        diag_plot_str = ""
        if debug_plot:
            dp_path = output_dir / "motion_curve.png"
            save_diagnostic_plot(metrics, [], cues, audio, preset, dp_path, chapters=chapters)
            if dp_path.exists():
                diag_plot_str = str(dp_path)
        chapters_payload = [
            {
                **dataclasses.asdict(ch),
                "start_ts": format_timestamp(ch.start_sec, False),
                "end_ts": format_timestamp(ch.end_sec, False),
                "duration_sec": round(ch.end_sec - ch.start_sec, 2),
                "drilldown_args": ["--range", format_timestamp(ch.start_sec, False), format_timestamp(ch.end_sec, False), "--mode", "digest"],
            }
            for ch in chapters
        ]
        chapters_json_path = output_dir / "chapters.json"
        chapters_json_path.write_text(json.dumps(chapters_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        auto_drill_name = ""
        if auto_drilldown and query.strip() and bm25_hits and float(bm25_hits[0].get("score", 0.0)) >= 1.5:
            top_h = bm25_hits[0]
            ds, de = float(top_h["start"]), float(top_h["end"])
            if de > ds:
                n_dd = 6
                dd_ts = [round(ds + (de - ds) * (k + 0.5) / n_dd, 3) for k in range(n_dd)]
                dd_fps = max(1.0, float(video_info.get("native_fps") or 25.0))
                dd_entries = [(max(0, int(round(t * dd_fps))), f"#{k + 1} {format_timestamp(t, False)}") for k, t in enumerate(dd_ts)]
                dd_out = images_dir / "auto_drilldown_top1.jpg"
                saved_dd = render_contact_sheet(
                    video_path, dd_entries, dd_out,
                    header_title=f"自动聚焦 {top_h['start_ts']}~{top_h['end_ts']}",
                    is_vertical=bool(video_info.get("is_vertical")),
                )
                if saved_dd is not None:
                    auto_drill_name = saved_dd.name
                    log_info(f"      [自动下钻] 已针对 Top1 命中段 ({top_h['start_ts']}~{top_h['end_ts']}) 顺带抽出聚焦拼图: {auto_drill_name}")

        img_list_all = list(sheet_files) + ([auto_drill_name] if auto_drill_name else [])
        img_abs = [str(images_dir / fn) for fn in img_list_all]
        extracted_frames_total = len(chapters) + (4 if auto_drill_name else 0)
        frame_reduction_pct = round(max(0.0, (1.0 - extracted_frames_total / denom_frames) * 100.0), 2)

        overview_md_draft = build_index_overview_markdown(
            video_path, video_info, preset, chapters, sheet_files, cues, sub_source, ocr_ref_cues, audio,
            query=query, asr_hint=asr_hint, subtitles_srt_path=subtitles_srt_str, inline_all_subs=inline_all_subs,
            visual_tags=visual_tags, asr_corrections=asr_corrections, bm25_hits=bm25_hits,
            include_debug_stats=debug_stats, auto_drilldown_image=auto_drill_name,
        )
        token_savings = estimate_vlm_token_savings(
            video_path, video_info, [images_dir / fn for fn in img_list_all],
            overview_md_draft, extracted_frames_total, has_audio=audio.has_audio,
        )
        overview_md = build_index_overview_markdown(
            video_path, video_info, preset, chapters, sheet_files, cues, sub_source, ocr_ref_cues, audio,
            query=query, asr_hint=asr_hint, token_savings=token_savings, subtitles_srt_path=subtitles_srt_str,
            inline_all_subs=inline_all_subs,
            visual_tags=visual_tags, asr_corrections=asr_corrections, bm25_hits=bm25_hits,
            include_debug_stats=debug_stats, auto_drilldown_image=auto_drill_name,
        )
        overview_path = output_dir / "overview.md"
        overview_path.write_text(overview_md, encoding="utf-8")
        prompt_path.write_text(overview_md, encoding="utf-8")

        notes_path = output_dir / "notes.md"
        notes_md = build_human_notes_markdown(
            video_path.name, video_info, [], cues, visual_tags=visual_tags,
            contact_sheets=img_list_all, top_title=top_title,
        )
        notes_path.write_text(notes_md, encoding="utf-8")

        comp_chart_path_str = ""
        if comparison_chart:
            saved_cmp = save_optimization_comparison_chart(
                video_path.name, video_info, token_savings, output_dir / "optimization_comparison.png", mode="index"
            )
            if saved_cmp is not None:
                comp_chart_path_str = str(saved_cmp)

        elapsed_sec = round(time.perf_counter() - t0, 2)
        summary = {
            "status": "ok",
            "mode": "index",
            "video": str(video_path),
            "preset": preset.name,
            "resolution": f"{video_info['width']}x{video_info['height']}",
            "is_vertical": video_info["is_vertical"],
            "duration_sec": round(video_info["duration"], 2),
            "content_duration_sec": round(content_end, 2),
            "effective_span_sec": round(effective_span, 2),
            "range_sec": video_info.get("range_sec"),
            "outro_trimmed_at_sec": round(video_info["outro_trimmed_at"], 2) if video_info.get("outro_trimmed_at") is not None else None,
            "total_frames": int(video_info.get("total_frames") or 0),
            "effective_sample_fps": video_info.get("effective_sample_fps", preset.sample_fps),
            "streaming_scan": bool(video_info.get("streaming_scan", False)),
            "jump_seek_used": bool(video_info.get("jump_seek_used", False)),
            "decoder_backend": video_info.get("decoder_backend", "opencv"),
            "is_vfr_detected": bool(video_info.get("is_vfr_detected", False)),
            "blur_frames_skipped": video_info["blur_count"],
            "hard_cuts_count": video_info.get("hard_cuts_count", 0),
            "soft_cuts_count": video_info.get("soft_cuts_count", 0),
            "device": device,
            "asr_model": asr_model,
            "audio": {
                "has_audio": audio.has_audio,
                "backend": audio.backend,
                "active_ratio": audio.active_ratio,
                "peaks": [dataclasses.asdict(p) for p in audio.peaks],
                "silence_gaps_count": len(audio.silence_gaps),
                "saved_wav": audio.saved_wav,
            },
            "subtitle_band": list(sub_band),
            "subtitle_band_auto_detected": sub_auto,
            "top_title": top_title,
            "query": query,
            "query_terms": query_terms,
            "max_images_budget": len(img_list_all),
            "images_count": len(img_list_all),
            "contact_sheets": sheet_files,
            "contact_sheet_paths": [str(images_dir / fn) for fn in sheet_files],
            "auto_drilldown_image": str(images_dir / auto_drill_name) if auto_drill_name else "",
            "extracted_frames_total": extracted_frames_total,
            "estimated_frame_reduction_pct": frame_reduction_pct,
            "dedup_revisits_skipped": 0,
            "images": img_list_all,
            "image_paths": img_abs,
            "chapters_count": len(chapters),
            "chapters_json": str(chapters_json_path),
            "overview_markdown": str(overview_path),
            "notes_markdown": str(notes_path),
            "subtitles_count": len(cues),
            "subtitles_srt": subtitles_srt_str,
            "ocr_reference_count": len(ocr_ref_cues),
            "visual_tags_count": len(visual_tags),
            "visual_tags": [dataclasses.asdict(vt) for vt in visual_tags[:80]],
            "visual_hotwords": visual_hotwords,
            "asr_corrections_count": len(asr_corrections),
            "asr_corrections": asr_corrections[:50],
            "bm25_hits": bm25_hits,
            "score_weights_profile": weights_profile,
            "score_weights": score_weights,
            "mmr_lambda": float(mmr_lambda),
            "subtitle_source": sub_source,
            "asr_hint": asr_hint,
            "token_savings": token_savings,
            "subtitles_folded": bool((not inline_all_subs) and len(cues) > 120),
            "comparison_chart": comp_chart_path_str,
            "elapsed_sec": elapsed_sec,
            "output_dir": str(output_dir),
            "prompt_markdown": str(prompt_path),
            "diagnostic_plot": diag_plot_str,
        }
        (output_dir / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    # ---- 分支 B：精读浓缩模式 (--mode digest，含快剪/中长视频总览接触表) ----
    effective_max_images = (
        preset.max_images
        if max_images is not None
        else compute_adaptive_max_images(
            preset,
            content_duration=effective_span,
            hard_cuts=int(video_info.get("hard_cuts_count", 0)),
            soft_cuts=int(video_info.get("soft_cuts_count", 0)),
        )
    )
    budget_note = f"上限 {effective_max_images} 张图" + (
        f"（按时长/切镜密度由 {preset.max_images} 自动扩容）" if effective_max_images != preset.max_images else ""
    )
    log_info(f"[3/4] 视觉 + 音频 + 字幕联合规划 ({budget_note}" + (f", query词={query_terms[:5]}" if query_terms else "") + ") ...")
    planned = plan_visual_digest(
        metrics, video_info, cues=cues, audio=audio, preset=preset,
        max_images=effective_max_images, grid_spec=preset.grid_spec,
        visual_tags=visual_tags, score_weights=score_weights,
        mmr_lambda=mmr_lambda, bm25_hits=bm25_hits,
    )
    budget_report: Optional[dict] = None
    skip_cs_for_budget = False
    if token_budget is not None:
        planned, budget_report = apply_visual_token_budget(
            planned,
            vw=int(video_info.get("width") or 1280),
            vh=int(video_info.get("height") or 720),
            token_budget=token_budget,
            force_high_detail=(preset.name == "slides"),
        )
        if budget_report["estimated_visual_tokens"] + 516 > token_budget:
            skip_cs_for_budget = True
        if budget_report.get("dropped_count") or budget_report.get("downgraded_count"):
            log_info(
                f"      [Token 预算] 上限 {token_budget} tok：降档 {budget_report['downgraded_count']} 帧、"
                f"裁剪 {budget_report['dropped_count']} 项 -> 预计视觉 {budget_report['estimated_visual_tokens']} tok"
            )
    rendered = render_digest_images(
        video_path,
        planned,
        images_dir=images_dir,
        highlight_roi=highlight_roi,
        dedup_ref_max_dist=max(0.20, preset.dedup_threshold * 1.45),
        force_high_detail_keyframes=(preset.name == "slides"),
    )

    rendered_img_count = sum(1 for it in rendered if it.image_filename)
    skip_cs_short_range = bool(has_range and effective_span < 180.0 and rendered_img_count >= 8)
    contact_sheet_name = ""
    if enable_contact_sheet and preset.name not in ("slides", "chat") and (not skip_cs_for_budget) and (not skip_cs_short_range):
        cs = build_shot_overview_sheet(video_path, metrics, video_info, preset, images_dir)
        if cs:
            contact_sheet_name = cs
            log_info(f"      [总览表] 已附加全片分镜总览接触表: {cs}")
    elif skip_cs_short_range and enable_contact_sheet:
        log_info(f"      [总览表] 短 --range 区间 ({effective_span:.0f}s) 已有 {rendered_img_count} 张主图，自动跳过冗余接触表省流。")

    log_info("[4/4] 生成纯净 AI 剧本与人类图文笔记 notes.md" + ("（+ 声画诊断图）" if debug_plot else "") + " ...")
    diag_plot_str = ""
    if debug_plot:
        dp_path = output_dir / "motion_curve.png"
        save_diagnostic_plot(metrics, rendered, cues, audio, preset, dp_path)
        if dp_path.exists():
            diag_plot_str = str(dp_path)

    img_items = [it for it in rendered if it.image_filename]
    img_files = [it.image_filename for it in img_items]
    img_abs = [str(images_dir / fn) for fn in img_files]
    cs_list = [contact_sheet_name] if contact_sheet_name else []
    cs_abs = [str(images_dir / fn) for fn in cs_list]
    revisit_cnt = sum(1 for it in rendered if it.kind == "revisit")
    extracted_frames_total = sum(len(it.frame_indices) for it in img_items)
    frame_reduction_pct = round(max(0.0, (1.0 - extracted_frames_total / denom_frames) * 100.0), 2)

    all_out_img_paths = [images_dir / fn for fn in (cs_list + img_files)]
    prompt_md_draft = build_ai_prompt_markdown(
        video_path.name, video_info, preset, rendered, cues, sub_source, top_title, sub_band, audio,
        query=query, asr_hint=asr_hint, contact_sheet_name=contact_sheet_name, ocr_ref_cues=ocr_ref_cues,
        visual_tags=visual_tags, asr_corrections=asr_corrections, bm25_hits=bm25_hits, weights_profile=weights_profile,
        include_debug_stats=debug_stats,
    )
    token_savings = estimate_vlm_token_savings(
        video_path, video_info, all_out_img_paths,
        prompt_md_draft, extracted_frames_total, has_audio=audio.has_audio,
    )
    prompt_md = build_ai_prompt_markdown(
        video_path.name, video_info, preset, rendered, cues, sub_source, top_title, sub_band, audio,
        query=query, asr_hint=asr_hint, contact_sheet_name=contact_sheet_name, ocr_ref_cues=ocr_ref_cues,
        token_savings=token_savings,
        visual_tags=visual_tags, asr_corrections=asr_corrections, bm25_hits=bm25_hits, weights_profile=weights_profile,
        include_debug_stats=debug_stats,
    )
    prompt_path.write_text(prompt_md, encoding="utf-8")

    notes_path = output_dir / "notes.md"
    notes_md = build_human_notes_markdown(
        video_path.name, video_info, rendered, cues, visual_tags=visual_tags,
        contact_sheets=cs_list, top_title=top_title,
    )
    notes_path.write_text(notes_md, encoding="utf-8")

    comp_chart_path_str = ""
    if comparison_chart:
        saved_cmp = save_optimization_comparison_chart(
            video_path.name, video_info, token_savings, output_dir / "optimization_comparison.png", mode="digest"
        )
        if saved_cmp is not None:
            comp_chart_path_str = str(saved_cmp)

    elapsed_sec = round(time.perf_counter() - t0, 2)
    summary = {
        "status": "ok",
        "mode": "digest",
        "video": str(video_path),
        "preset": preset.name,
        "resolution": f"{video_info['width']}x{video_info['height']}",
        "is_vertical": video_info["is_vertical"],
        "duration_sec": round(video_info["duration"], 2),
        "content_duration_sec": round(content_end, 2),
        "effective_span_sec": round(effective_span, 2),
        "range_sec": video_info.get("range_sec"),
        "outro_trimmed_at_sec": round(video_info["outro_trimmed_at"], 2) if video_info.get("outro_trimmed_at") is not None else None,
        "total_frames": int(video_info.get("total_frames") or 0),
        "effective_sample_fps": video_info.get("effective_sample_fps", preset.sample_fps),
        "streaming_scan": bool(video_info.get("streaming_scan", False)),
        "jump_seek_used": bool(video_info.get("jump_seek_used", False)),
        "decoder_backend": video_info.get("decoder_backend", "opencv"),
        "is_vfr_detected": bool(video_info.get("is_vfr_detected", False)),
        "blur_frames_skipped": video_info["blur_count"],
        "hard_cuts_count": video_info.get("hard_cuts_count", 0),
        "soft_cuts_count": video_info.get("soft_cuts_count", 0),
        "device": device,
        "asr_model": asr_model,
        "audio": {
            "has_audio": audio.has_audio,
            "backend": audio.backend,
            "active_ratio": audio.active_ratio,
            "peaks": [dataclasses.asdict(p) for p in audio.peaks],
            "silence_gaps_count": len(audio.silence_gaps),
            "saved_wav": audio.saved_wav,
        },
        "subtitle_band": list(sub_band),
        "subtitle_band_auto_detected": sub_auto,
        "top_title": top_title,
        "query": query,
        "query_terms": query_terms,
        "max_images_budget": effective_max_images,
        "images_count": len(img_files),
        "contact_sheets": cs_list,
        "contact_sheet_paths": cs_abs,
        "extracted_frames_total": extracted_frames_total,
        "estimated_frame_reduction_pct": frame_reduction_pct,
        "dedup_revisits_skipped": revisit_cnt,
        "images": img_files,
        "image_paths": img_abs,
        "chapters_count": 0,
        "chapters_json": "",
        "overview_markdown": "",
        "notes_markdown": str(notes_path),
        "auto_drilldown_image": "",
        "subtitles_count": len(cues),
        "subtitles_srt": subtitles_srt_str,
        "ocr_reference_count": len(ocr_ref_cues),
        "visual_tags_count": len(visual_tags),
        "visual_tags": [dataclasses.asdict(vt) for vt in visual_tags[:80]],
        "visual_hotwords": visual_hotwords,
        "asr_corrections_count": len(asr_corrections),
        "asr_corrections": asr_corrections[:50],
        "bm25_hits": bm25_hits,
        "score_weights_profile": weights_profile,
        "score_weights": score_weights,
        "mmr_lambda": float(mmr_lambda),
        "items_scores": [
            {
                "image": it.image_filename,
                "kind": it.kind,
                "start_sec": round(it.start_time, 2),
                "end_sec": round(it.end_time, 2),
                "score_100": it.score_100,
                "breakdown": it.score_breakdown,
                "frame_quality": it.frame_quality,
                "mmr_diversity": it.mmr_diversity,
                "high_detail": it.high_detail,
                "reason": it.trigger_reason,
            }
            for it in img_items
        ],
        "subtitle_source": sub_source,
        "asr_hint": asr_hint,
        "token_savings": token_savings,
        "token_budget_report": budget_report,
        "comparison_chart": comp_chart_path_str,
        "elapsed_sec": elapsed_sec,
        "output_dir": str(output_dir),
        "prompt_markdown": str(prompt_path),
        "diagnostic_plot": diag_plot_str,
    }
    (output_dir / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ============================================================================
# CLI 入口（支持单文件 / 目录批量 / URL 链接 / 多区间 --zoom / --check-env）
# ============================================================================

def main() -> None:
    global _LOG_TO_STDERR
    parser = argparse.ArgumentParser(
        description="Video-AI-Digest v5.1：专为 AI 群聊助手 / AI 养成与多模态 Agent 打造的超省钱极速看视频引擎"
    )
    parser.add_argument("target", nargs="?", type=str, help="视频路径、视频目录，或抖音/B站/小红书分享口令/网页链接")
    parser.add_argument("-o", "--output", type=Path, default=None, help="输出目录（默认 output/<视频名>）")
    parser.add_argument("--preset", type=str, default="auto", choices=["auto", "chat", "short", "vlog", "long", "slides"], help="场景预设：chat（群聊/养成极速1~3图，零人设污染）| auto | short | vlog | long | slides")
    parser.add_argument("--query", type=str, default="", help="按用户提问聚焦抽帧与检索（支持中英文与同音近音命中）")
    parser.add_argument("--max-images", type=int, default=None, help="最大输出图片数（群聊/中转站建议 1~3）")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "digest", "index"], help="输出模式：auto | digest（浓缩精读）| index（长视频章节总览）")
    parser.add_argument("--range", nargs=2, type=str, metavar=("START", "END"), default=None, help="只看指定时间区间（如 03:45 06:15）")
    parser.add_argument(
        "--zoom", nargs=2, type=str, action="append", metavar=("START", "END"),
        help="局部放大镜：导出 [START, END] 高清拼图（支持多次传入）",
    )
    parser.add_argument("--zoom-crop", type=str, default=None, help="放大镜局部裁剪框（归一化 x1,y1,x2,y2）")
    parser.add_argument("--json", action="store_true", help="向 stdout 输出紧凑 JSON 句柄（<30行，适合 Bot/Agent）")
    parser.add_argument("--check-env", action="store_true", help="检查本地环境、GPU 与可选组件状态")

    api_grp = parser.add_argument_group("语音转写与在线链接（无显卡小服务器推荐）")
    api_grp.add_argument("--asr", type=str, default="auto", choices=["auto", "prefer", "off", "force"], help="ASR 策略：auto | prefer | force | off")
    api_grp.add_argument("--asr-api-url", type=str, default="", help="外部 OpenAI 兼容语音转写接口 URL（或设环境变量 VD_ASR_API_URL，如硅基流动免费 SenseVoice）")
    api_grp.add_argument("--asr-api-key", type=str, default="", help="外部语音转写接口 API Key（或设环境变量 VD_ASR_API_KEY）")
    api_grp.add_argument("--asr-api-model", type=str, default="", help="外部语音转写模型名（默认 FunAudioLLM/SenseVoiceSmall，或设 VD_ASR_API_MODEL）")
    api_grp.add_argument("--asr-model", type=str, default="auto", choices=["auto", "tiny", "base", "small", "medium", "turbo", "large-v3-turbo"], help="本地 faster-whisper 模型尺寸（默认 auto）")
    api_grp.add_argument("--asr-lang", type=str, default="zh", help="ASR 语言代码（默认 zh，可设 auto/en）")
    api_grp.add_argument("--cookies-from-browser", type=str, default="", help="yt-dlp 读取浏览器 Cookie（如 edge/chrome，解决抖音/小红书风控）")

    adv_grp = parser.add_argument_group("高级调参与调试选项（一般无需手动指定）")
    adv_grp.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="本地推理加速设备")
    adv_grp.add_argument("--token-budget", type=int, default=None, help="视觉 Token 预算上限（按 768 瓦片口径 >=258）")
    adv_grp.add_argument("--sample-fps", type=float, default=None, help="覆盖动态扫描帧率")
    adv_grp.add_argument("--grid", type=str, default=None, choices=["auto", "2x2", "2x3", "2x4", "3x2", "3x3", "4x3"], help="覆盖动作拼图布局")
    adv_grp.add_argument("--no-contact-sheet", action="store_true", help="关闭附加分镜总览接触表")
    adv_grp.add_argument("--reuse-subtitles", type=Path, default=None, help="复用已有 SRT/VTT 字幕文件或首层输出目录")
    adv_grp.add_argument("--inline-all-subs", action="store_true", help="index 模式强制展开全部字幕")
    adv_grp.add_argument("--no-auto-drilldown", action="store_true", help="关闭 index 模式带 --query 时的自动 Top-1 聚焦拼图")
    adv_grp.add_argument("--debug-stats", action="store_true", help="在导读 Markdown 中附加 5 口径 Token 估算与 0~100 评分拆解（默认关闭以防污染 AI 上下文）")
    adv_grp.add_argument("--json-full", action="store_true", help="配合 --json 输出全量 manifest.json（默认仅输出紧凑句柄）")
    adv_grp.add_argument("--comparison-chart", action="store_true", help="生成多口径优化对比图 optimization_comparison.png")
    adv_grp.add_argument("--debug-plot", action="store_true", help="生成声画动态诊断曲线图 motion_curve.png")
    adv_grp.add_argument("--subtitle-mode", type=str, default="auto", choices=["auto", "sidecar", "soft", "hard", "none"], help="字幕提取模式")
    adv_grp.add_argument("--subtitle-band", type=str, default=None, help="手动指定硬字幕纵向比例范围，如 0.58,0.82")
    adv_grp.add_argument("--no-top-title", action="store_true", help="关闭短视频顶部常驻大标题提取")
    adv_grp.add_argument("--keep-outro", action="store_true", help="保留末尾平台片尾页")
    adv_grp.add_argument("--no-audio", action="store_true", help="关闭音频能量分析")
    adv_grp.add_argument("--save-audio", action="store_true", help="在输出目录保留 16kHz 单声道 audio_16k.wav")
    adv_grp.add_argument("--ocr-lang", type=str, default="zh-Hans-CN", help="Windows OCR 语言标签")
    adv_grp.add_argument("--no-roi-box", action="store_true", help="关闭动作网格图内的三帧差分红框")
    adv_grp.add_argument("--weights", type=str, default="auto", help="重点打分器权重预设或 k=v 覆盖")
    adv_grp.add_argument("--mmr-lambda", type=float, default=0.68, help="MMR 去重选帧平衡系数 [0.1~1.0]")
    adv_grp.add_argument("--no-visual-tags", action="store_true", help="关闭非底部画面花字轨提取")
    adv_grp.add_argument("--no-cross-correct", action="store_true", help="关闭声画交叉纠偏")
    adv_grp.add_argument("--decoder", type=str, default="auto", choices=["auto", "pyav", "opencv"], help="视频扫描解码后端")
    adv_grp.add_argument("--zoom-frames", type=int, default=8, help="每个放大镜区间抽取帧数（默认 8）")
    adv_grp.add_argument("--zoom-raw", action="store_true", help="放大镜模式同时保存单张无损原帧")

    args = parser.parse_args()
    _LOG_TO_STDERR = bool(args.json)

    if args.check_env:
        env = check_environment()
        if args.json:
            print(json.dumps(env, ensure_ascii=False, indent=2))
        else:
            print(f"Python {env['python']} ({env['platform']})")
            print("核心依赖   :", env["core"])
            print("Windows零依赖:", env["native_windows_zero_dep"])
            print("GPU 加速   :", env.get("gpu_acceleration", {}))
            print("\n可选增强组件：")
            for k, v in env["optional_enhancers"].items():
                mark = "✅ 已安装" if v["installed"] else "⬜ 未安装"
                print(f"  - {k:<22} {mark} | {v['benefit']}" + ("" if v["installed"] else f" -> {v['install']}"))
        return

    if not args.target:
        parser.error("请提供输入视频路径、目录路径或 URL（或使用 --check-env 自检环境）。")

    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images 必须为 >= 1 的整数。")
    if args.token_budget is not None and args.token_budget < 258:
        parser.error("--token-budget 必须为 >= 258 的整数（至少 1 个视觉瓦片）。")
    if args.sample_fps is not None and (not math.isfinite(args.sample_fps) or args.sample_fps <= 0):
        parser.error("--sample-fps 必须为 > 0 的数值。")
    if args.zoom_frames is not None and args.zoom_frames < 1:
        parser.error("--zoom-frames 必须为 >= 1 的整数。")
    if not (0.10 <= float(args.mmr_lambda) <= 1.0):
        parser.error("--mmr-lambda 必须在 [0.1, 1.0] 之间。")
    if args.weights and args.weights.strip().lower() != "auto":
        try:
            parse_score_weights(args.weights)
        except ValueError as exc:
            parser.error(str(exc))

    parsed_zoom_crop: Optional[Tuple[float, float, float, float]] = None
    if args.zoom_crop:
        try:
            parsed_zoom_crop = parse_crop_box(args.zoom_crop)
        except ValueError as exc:
            parser.error(str(exc))

    manual_band = None
    if args.subtitle_band:
        try:
            manual_band = parse_subtitle_band(args.subtitle_band)
        except ValueError as exc:
            parser.error(str(exc))

    range_start_sec: Optional[float] = None
    range_end_sec: Optional[float] = None
    if args.range:
        try:
            range_start_sec = parse_timecode(args.range[0])
            range_end_sec = parse_timecode(args.range[1])
            if range_end_sec <= range_start_sec:
                raise ValueError(f"--range 终点 ({args.range[1]}) 必须大于起点 ({args.range[0]})。")
        except ValueError as exc:
            parser.error(str(exc))

    parsed_zooms: List[Tuple[float, float]] = []
    if args.zoom:
        try:
            parsed_zooms = [(parse_timecode(s), parse_timecode(e)) for s, e in args.zoom]
        except ValueError as exc:
            parser.error(f"--zoom 参数无效: {exc}")

    # 1. URL 链接或抖音/B站/小红书群聊分享口令输入
    extracted_url = extract_url_from_text(args.target)
    target_path_probe = Path(args.target)
    is_url = bool(extracted_url and not target_path_probe.exists())
    if is_url:
        base_out = args.output.resolve() if args.output else (Path.cwd() / "output" / "url_video")
        video_path = download_video_url(
            extracted_url or args.target.strip(),
            base_out,
            cookies_from_browser=args.cookies_from_browser or None,
        )
        targets = [video_path]
        is_batch = False
    else:
        p = Path(args.target).resolve()
        if not p.exists():
            raise FileNotFoundError(f"找不到输入路径: {p}")
        if p.is_dir():
            targets = sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS])
            if not targets:
                raise RuntimeError(f"目录中未找到支持的视频文件: {p}")
            is_batch = True
        else:
            targets = [p]
            is_batch = False

    # 2. 多区间放大镜模式
    if parsed_zooms:
        if is_batch:
            raise ValueError("--zoom 仅支持单个视频文件。")
        vp = targets[0]
        out_dir = args.output.resolve() if args.output else (Path.cwd() / "output" / vp.stem)
        zoom_results = [
            export_zoom_clip(
                vp, out_dir, s, e,
                num_frames=args.zoom_frames, save_raw_frames=args.zoom_raw, crop_box=parsed_zoom_crop,
            )
            for s, e in parsed_zooms
        ]
        if args.json:
            print(json.dumps({"mode": "zoom", "results": zoom_results}, ensure_ascii=False, indent=2))
        else:
            for r in zoom_results:
                print(f"放大镜精读已导出 ({r['range_sec'][0]}s ~ {r['range_sec'][1]}s): {r['zoom_dir']}")
                print(f"  文件: {r['files']}")
        return

    # 3. 单视频或批量目录处理
    summaries: List[dict] = []
    batch_root = (args.output.resolve() if args.output else (Path.cwd() / "output" / Path(args.target).resolve().name)) if is_batch else None
    stem_counts: Dict[str, int] = {}
    if is_batch:
        for vp in targets:
            key = vp.stem.lower()
            stem_counts[key] = stem_counts.get(key, 0) + 1

    for idx_v, vp in enumerate(targets, start=1):
        if is_batch:
            log_info(f"\n========== [{idx_v}/{len(targets)}] 批量处理: {vp.name} ==========")
            folder_name = f"{vp.stem}_{vp.suffix.lstrip('.').lower()}" if stem_counts.get(vp.stem.lower(), 0) > 1 else vp.stem
            out_dir = batch_root / folder_name  # type: ignore[operator]
        else:
            out_dir = args.output.resolve() if args.output else (Path.cwd() / "output" / vp.stem)

        try:
            s = process_video(
                video_path=vp,
                output_dir=out_dir,
                preset_name=args.preset,
                max_images=args.max_images,
                sample_fps=args.sample_fps,
                grid_spec=args.grid,
                subtitle_mode=args.subtitle_mode,
                manual_sub_band=manual_band,
                ocr_lang=args.ocr_lang,
                highlight_roi=not args.no_roi_box,
                disable_top_title=args.no_top_title,
                keep_outro=args.keep_outro,
                query=args.query,
                enable_audio=not args.no_audio,
                save_audio=args.save_audio,
                asr_mode=args.asr,
                asr_lang=args.asr_lang,
                asr_model=args.asr_model,
                device=args.device,
                mode=args.mode,
                range_start=range_start_sec,
                range_end=range_end_sec,
                enable_contact_sheet=not args.no_contact_sheet,
                reuse_subtitles=args.reuse_subtitles,
                comparison_chart=args.comparison_chart,
                debug_plot=args.debug_plot,
                token_budget=args.token_budget,
                inline_all_subs=args.inline_all_subs,
                weights_spec=args.weights,
                mmr_lambda=args.mmr_lambda,
                enable_visual_tags=not args.no_visual_tags,
                enable_cross_correct=not args.no_cross_correct,
                decoder=args.decoder,
                asr_api_url=args.asr_api_url,
                asr_api_key=args.asr_api_key,
                asr_api_model=args.asr_api_model,
                debug_stats=args.debug_stats,
                auto_drilldown=not args.no_auto_drilldown,
            )
            summaries.append(s)
        except Exception as exc:
            if not is_batch:
                raise
            log_info(f"      [错误] 跳过失败视频 {vp.name}: {exc}")
            summaries.append({
                "status": "error",
                "video": str(vp),
                "output_dir": str(out_dir),
                "error": str(exc),
            })

    if is_batch and batch_root is not None:
        batch_root.mkdir(parents=True, exist_ok=True)
        (batch_root / "batch_manifest.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        ok_cnt = sum(1 for s in summaries if s.get("status") != "error")
        err_cnt = len(summaries) - ok_cnt
        md_lines = [
            f"# 批量视频浓缩索引（共 {len(summaries)} 个视频：成功 {ok_cnt} / 失败 {err_cnt}）",
            "",
        ]
        for s in summaries:
            if s.get("status") == "error":
                md_lines.append(f"- ❌ **`{Path(s['video']).name}`**（处理失败：`{s.get('error', '')}`）")
            else:
                md_lines.append(
                    f"- ✅ **`{Path(s['video']).name}`**（{s['duration_sec']}s, `{s['preset']}`, {s['images_count']} 图, "
                    f"{s['subtitles_count']} 字幕, {s.get('elapsed_sec', 0)}s）→ `{s['prompt_markdown']}`"
                )
        (batch_root / "batch_index.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if args.json:
        if args.json_full:
            out_obj = summaries if is_batch else summaries[0]
        else:
            out_obj = [build_compact_json_payload(s) for s in summaries] if is_batch else build_compact_json_payload(summaries[0])
        print(json.dumps(out_obj, ensure_ascii=False, indent=2))
    else:
        for s in summaries:
            if s.get("status") == "error":
                print(f"\n================ 处理失败: {Path(s['video']).name} ================")
                print(f"错误原因   : {s.get('error', '')}")
                continue
            print("\n================ 处理完成 ================")
            print(f"输出模式   : {s.get('mode', 'digest')} | 预设: {s['preset']} ({s['resolution']}, {s['duration_sec']}s, 有效扫描 {s.get('effective_sample_fps', '-')} FPS, 耗时 {s.get('elapsed_sec', 0)}s)")
            print(f"转场检测   : 硬切 {s.get('hard_cuts_count', 0)} 处 / 渐变软转场 {s.get('soft_cuts_count', 0)} 处")
            print(f"输出目录   : {s['output_dir']}")
            if s.get("mode") == "index":
                print(f"章节索引   : 共 {s.get('chapters_count', 0)} 章 -> {s.get('chapters_json', '')}")
                print(f"总览接触表 : {s.get('contact_sheets', [])}")
                if s.get("auto_drilldown_image"):
                    print(f"自动聚焦图 : {s['auto_drilldown_image']}")
            else:
                print(f"生成图片数 : {s['images_count']} 张（精选 {s.get('extracted_frames_total', 0)} 帧，去重省略 {s['dedup_revisits_skipped']} 处回切）")
                print(f"图片列表   : {s['images']}")
                if s.get("contact_sheets"):
                    print(f"分镜总览表 : {s['contact_sheets']}")
            if s["audio"]["has_audio"]:
                print(f"音频分析   : {s['audio']['backend']} | 发声占比 {s['audio']['active_ratio']:.0%} | 突增波峰 {len(s['audio']['peaks'])} 个")
            if s["top_title"]:
                print(f"常驻标题   : {s['top_title']}")
            print(f"提取字幕数 : {s['subtitles_count']} 条 ({s['subtitle_source']})")
            if s.get("visual_tags_count"):
                print(f"画面花字轨 : {s['visual_tags_count']} 条" + (f" | 热词: {', '.join((s.get('visual_hotwords') or [])[:6])}" if s.get("visual_hotwords") else ""))
            if s.get("asr_corrections_count"):
                print(f"声画纠偏   : 自动修正 {s['asr_corrections_count']} 处同音/近音词")
            if s.get("bm25_hits"):
                b0 = s["bm25_hits"][0]
                print(f"双轨BM25   : 命中 {len(s['bm25_hits'])} 个合并区间 (Top1: {b0['start_ts']}~{b0['end_ts']}, score={b0['score']:.2f})")
            if s["asr_hint"]:
                print(f"ASR 提示   : {s['asr_hint']}")
            ts = s.get("token_savings")
            if ts:
                tt = ts["token_models"]["gemini_1fps_tile768"]
                tp = ts["token_models"]["patch_28x28"]
                tt_s = f"省 {tt['saved_pct']:.1f}%" if tt["saved_pct"] >= 0 else f"增 {abs(tt['saved_pct']):.1f}%"
                tp_s = f"省 {tp['saved_pct']:.1f}%" if tp["saved_pct"] >= 0 else f"增 {abs(tp['saved_pct']):.1f}%"
                print(
                    f"Token 估算 : 体积 {ts['raw']['mb']:.2f}->{ts['digest']['total_mb']:.2f} MB "
                    f"| 768瓦片 ~{tt['baseline_tokens']:,}->~{tt['digest_total_tokens']:,} ({tt_s}) "
                    f"| 28x28块 ({tp_s})"
                )
            if s.get("comparison_chart"):
                print(f"优化对比图 : {s['comparison_chart']}")
            print(f"AI 导读文档: {s['prompt_markdown']}")
            if s.get("notes_markdown"):
                print(f"图文笔记   : {s['notes_markdown']}")


# ----------------------------------------------------------------------------
# [vd_core.sdk]  (source: src/vd_core/sdk.py)
# ----------------------------------------------------------------------------
def digest_for_chat(
    target: str | Path,
    max_images: int = 2,
    query: str = "",
    output_dir: Optional[str | Path] = None,
    asr_mode: str = "auto",
    asr_api_url: str = "",
    asr_api_key: str = "",
    asr_api_model: str = "",
    cookies_from_browser: str = "",
    mode: str = "auto",
    reuse_subtitles: Optional[str | Path] = None,
    device: str = "auto",
    preset: str = "chat",
) -> dict:
    """
    面向 AI 群聊助手 / AI 养成（OneBot/NapCat/AstrBot/NoneBot/Koishi/OpenClaw）的一行接入入口：
    - 支持传入本地视频文件，或直接传入抖音/B站/小红书群聊分享口令/网页链接；
    - 默认使用 `preset="chat"`（硬控 1~3 张高密度漫画分镜图 + 零人设污染纯净看片剧本）；
    - 返回结构化字典，可直接配合 `build_openai_vision_content()` 喂给任意 OpenAI 兼容多模态大模型。
    """
    raw_target = str(target).strip()
    extracted_url = extract_url_from_text(raw_target)
    probe_p = Path(raw_target)

    if extracted_url and not probe_p.exists():
        url_slug = f"url_{abs(hash(extracted_url)) % 1000000:06d}"
        out_dir = Path(output_dir).resolve() if output_dir else (Path(tempfile.gettempdir()) / "video_ai_digest" / url_slug)
        video_path = download_video_url(
            extracted_url,
            out_dir,
            cookies_from_browser=cookies_from_browser or None,
        )
    else:
        video_path = probe_p.resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"找不到输入视频文件: {video_path}")
        if output_dir is not None:
            out_dir = Path(output_dir).resolve()
        else:
            st = video_path.stat()
            cache_slug = f"{video_path.stem[:32]}_{st.st_size}_{int(st.st_mtime)}"
            cache_slug = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", cache_slug)
            out_dir = Path(tempfile.gettempdir()) / "video_ai_digest" / cache_slug

    summary = process_video(
        video_path=video_path,
        output_dir=out_dir,
        preset_name=preset,
        max_images=max(1, int(max_images)) if max_images is not None else None,
        query=query,
        asr_mode=asr_mode,
        device=device,
        mode=mode,
        enable_contact_sheet=(preset != "chat"),
        reuse_subtitles=Path(reuse_subtitles) if reuse_subtitles else None,
        asr_api_url=asr_api_url,
        asr_api_key=asr_api_key,
        asr_api_model=asr_api_model,
        debug_stats=False,
        auto_drilldown=True,
    )
    prompt_file = Path(summary["prompt_markdown"])
    text_ctx = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else ""

    return {
        "status": summary.get("status", "ok"),
        "mode": summary.get("mode", "digest"),
        "preset": summary.get("preset", preset),
        "video": summary.get("video", str(video_path)),
        "duration_sec": summary.get("duration_sec", 0.0),
        "images_count": summary.get("images_count", 0),
        "image_paths": list(summary.get("image_paths") or []),
        "auto_drilldown_image": summary.get("auto_drilldown_image", ""),
        "text_context": text_ctx,
        "subtitles_count": summary.get("subtitles_count", 0),
        "subtitles_srt": summary.get("subtitles_srt", ""),
        "visual_tags": [
            {"ts": format_timestamp(float(vt.get("timestamp", 0.0)), False), "text": vt.get("text", "")}
            for vt in (summary.get("visual_tags") or [])[:16]
        ],
        "bm25_hits": list(summary.get("bm25_hits") or [])[:5],
        "output_dir": summary.get("output_dir", str(out_dir)),
        "prompt_markdown": summary.get("prompt_markdown", ""),
        "notes_markdown": summary.get("notes_markdown", ""),
        "elapsed_sec": summary.get("elapsed_sec", 0.0),
    }


def build_openai_vision_content(
    digest_result: dict,
    user_prompt: str = "",
    detail: str = "auto",
    max_images: Optional[int] = None,
) -> List[dict]:
    """
    将 `digest_for_chat()` 的返回结果一键转为 OpenAI / DeepSeek / 中转站标准多模态 `content` 数组，
    可直接放入 `messages=[{"role": "user", "content": content}]` 发送给任意看图大模型。
    """
    text_parts: List[str] = []
    if user_prompt and user_prompt.strip():
        text_parts.append(user_prompt.strip())
    ctx = str(digest_result.get("text_context") or "").strip()
    if ctx:
        text_parts.append(ctx)

    content: List[dict] = [{"type": "text", "text": "\n\n".join(text_parts)}]
    img_paths = list(digest_result.get("image_paths") or [])
    if max_images is not None and max_images > 0:
        img_paths = img_paths[:int(max_images)]

    for p_str in img_paths:
        p = Path(p_str)
        if not p.is_file():
            continue
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime};base64,{b64}",
                "detail": detail,
            },
        })
    return content


def search_video_cache(
    cache_dir: str | Path,
    query: str,
    top_k: int = 5,
) -> dict:
    """
    零视觉 Token、毫秒级离线检索已消化的视频缓存目录（读取 manifest.json + subtitles.srt）：
    适合群友追问“视频里哪段提到 xxx”或 MCP `search_video` 原语，免重跑解码与 ASR。
    """
    cdir = Path(cache_dir).resolve()
    manifest_p = cdir / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"缓存目录缺少 manifest.json: {cdir}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    cues: List[SubtitleCue] = []
    srt_p = Path(manifest.get("subtitles_srt") or (cdir / "subtitles.srt"))
    if srt_p.is_file():
        cues = parse_srt_or_vtt(srt_p.read_text(encoding="utf-8", errors="ignore"))

    vtags: List[VisualTag] = []
    for raw_vt in (manifest.get("visual_tags") or []):
        if isinstance(raw_vt, dict) and raw_vt.get("text"):
            vtags.append(
                VisualTag(
                    timestamp=float(raw_vt.get("timestamp", 0.0)),
                    frame_idx=int(raw_vt.get("frame_idx", 0)),
                    text=str(raw_vt.get("text", "")),
                    conf=float(raw_vt.get("conf", 0.8)),
                    region=str(raw_vt.get("region", "middle")),
                )
            )

    hits = search_dual_track_bm25(query, cues, visual_tags=vtags, window_sec=15.0, stride_sec=7.5, top_k=max(1, int(top_k)))
    return {
        "status": "ok",
        "cache_dir": str(cdir),
        "video": manifest.get("video", ""),
        "query": query,
        "hits_count": len(hits),
        "hits": hits,
        "subtitles_srt": str(srt_p) if srt_p.is_file() else "",
    }


if __name__ == "__main__":
    main()
