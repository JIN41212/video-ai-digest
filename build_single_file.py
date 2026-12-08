#!/usr/bin/env python3
"""
Video-AI-Digest 单文件构建器。

将 `src/vd_core/` 下的模块化源码按确定性顺序拼装为单文件 `video_digest.py`，
兼顾模块化可维护性与零门槛单文件分发 / `unittest` `mock.patch.object` 兼容性。

用法：
  python build_single_file.py               # 重新生成 video_digest.py
  python build_single_file.py --check       # 仅校验 video_digest.py 是否与 src/vd_core 一致
  python build_single_file.py --sync-skill  # 生成后同步到 ~/.gemini/config/skills/video-ai-digest/scripts/
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import re
import sys
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parent
CORE_DIR = ROOT_DIR / "src" / "vd_core"
OUT_FILE = ROOT_DIR / "video_digest.py"
DEFAULT_SKILL_FILE = Path.home() / ".gemini" / "config" / "skills" / "video-ai-digest" / "scripts" / "video_digest.py"

# 确定性拼接顺序（保证所有顶层常量、数据类、工具函数在被调用前清晰定义）
MODULE_ORDER: Tuple[str, ...] = (
    "config.py",
    "env_utils.py",
    "audio_asr.py",
    "video_scan.py",
    "subtitles_ocr.py",
    "planner_render.py",
    "report_cli.py",
)

HEADER_MARKER_START = "# <VD_DEV_HEADER_START>"
HEADER_MARKER_END = "# <VD_DEV_HEADER_END>"

BUNDLE_HEADER = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video-AI-Digest v5.0 (SlowFast 分层多模态视频取证与检索引擎 — 单文件分发版)
==========================================================================
由 `build_single_file.py` 从 `src/vd_core/` 自动拼装生成。
请优先编辑 `src/vd_core/*.py` 后运行 `python build_single_file.py --sync-skill`。

核心能力：
  - PyAV 真实 PTS 高速流式解码（NONREF / NONKEY I 帧扫描 + VFR 防漂移）
  - 零落盘内存 RapidOCR + Silero VAD 门控 GPU 批处理 ASR (BatchedInferencePipeline)
  - 非底部画面花字轨 (`visual_tags`) + 声画交叉纠偏 + 零依赖拼音声韵骨架 BM25 检索
  - 可解释 0~100 重点打分器 (`--weights`) + MMR 去重选帧 + 构图/曝光/色彩综合挑帧
  - Tile-Aware 768/1536px 黄金瓦片画布 + `--token-budget` + `--zoom-crop` 局部放大镜
  - `index -> --range -> --zoom` 三层按需下钻闭环与 5 口径 Token 节省估算
"""

from __future__ import annotations

import argparse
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
import wave
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
'''

_DEV_HEADER_RE = re.compile(
    rf"^{re.escape(HEADER_MARKER_START)}.*?^{re.escape(HEADER_MARKER_END)}\r?\n?",
    flags=re.MULTILINE | re.DOTALL,
)


def strip_dev_header(source: str) -> str:
    """移除子模块顶部仅用于 IDE/独立语法检查的声明区块。"""
    cleaned = _DEV_HEADER_RE.sub("", source)
    return cleaned.strip("\r\n")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assemble_bundle(core_dir: Path = CORE_DIR) -> str:
    """按 MODULE_ORDER 拼接生成完整的单文件源码（统一 LF 行尾）。"""
    parts: List[str] = [BUNDLE_HEADER.rstrip("\n")]
    for fname in MODULE_ORDER:
        mod_path = core_dir / fname
        if not mod_path.is_file():
            raise FileNotFoundError(f"缺少核心模块文件: {mod_path}")
        raw = mod_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        body = strip_dev_header(raw)
        if not body:
            continue
        banner = (
            f"\n\n# ----------------------------------------------------------------------------\n"
            f"# [vd_core.{mod_path.stem}]  (source: src/vd_core/{fname})\n"
            f"# ----------------------------------------------------------------------------\n"
        )
        parts.append(banner + body)

    bundle = "\n".join(parts).rstrip("\n") + "\n"
    return bundle


def validate_bundle(bundle: str, label: str = "video_digest.py") -> Tuple[int, int]:
    """AST 语法检查 + 顶层函数/类重名检查。返回 (行数, 顶层符号数)。"""
    tree = ast.parse(bundle, filename=label)
    seen: Dict[str, int] = {}
    dups: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in seen:
                dups.append(f"{node.name} (L{seen[node.name]} & L{node.lineno})")
            else:
                seen[node.name] = node.lineno
    if dups:
        raise ValueError(f"{label} 存在重复顶层定义: {', '.join(dups)}")
    return len(bundle.splitlines()), len(seen)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="从 src/vd_core/ 构建单文件 video_digest.py")
    parser.add_argument("--check", action="store_true", help="仅校验 video_digest.py 是否与 src/vd_core/ 完全一致")
    parser.add_argument("--sync-skill", action="store_true", help="构建后同步复制到本地 Antigravity Skill 目录")
    parser.add_argument("--skill-path", type=Path, default=DEFAULT_SKILL_FILE, help="自定义 Skill 目标脚本路径")
    parser.add_argument("--out", type=Path, default=OUT_FILE, help="输出单文件路径")
    args = parser.parse_args(argv)

    bundle = assemble_bundle(CORE_DIR)
    n_lines, n_syms = validate_bundle(bundle, label=args.out.name)
    bundle_bytes = bundle.encode("utf-8")
    digest = sha256_bytes(bundle_bytes)

    if args.check:
        if not args.out.is_file():
            print(f"[FAIL] 输出文件不存在: {args.out}", file=sys.stderr)
            return 1
        cur_bytes = args.out.read_bytes().replace(b"\r\n", b"\n")
        if cur_bytes != bundle_bytes:
            print(
                f"[FAIL] {args.out.name} 与 src/vd_core/ 不同步！请运行 `python build_single_file.py`。\n"
                f"  expected sha256: {digest[:16]}...\n"
                f"  actual   sha256: {sha256_bytes(cur_bytes)[:16]}...",
                file=sys.stderr,
            )
            return 1
        print(f"[OK] {args.out.name} 与 src/vd_core/ 完全同步 ({n_lines} 行, {n_syms} 符号, sha256={digest[:12]})")
        return 0

    args.out.write_bytes(bundle_bytes)
    print(f"[BUILD] 已生成 {args.out} ({n_lines} 行, {len(bundle_bytes):,} B, {n_syms} 顶层符号, sha256={digest[:12]})")

    if args.sync_skill:
        args.skill_path.parent.mkdir(parents=True, exist_ok=True)
        args.skill_path.write_bytes(bundle_bytes)
        print(f"[SYNC]  已同步 {args.skill_path} (sha256={digest[:12]})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
