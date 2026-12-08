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
REPO_SKILL_MD = ROOT_DIR / "skills" / "video-ai-digest" / "SKILL.md"
DEFAULT_SKILL_MD = Path.home() / ".gemini" / "config" / "skills" / "video-ai-digest" / "SKILL.md"

# 确定性拼接顺序（保证所有顶层常量、数据类、工具函数在被调用前清晰定义）
MODULE_ORDER: Tuple[str, ...] = (
    "config.py",
    "env_utils.py",
    "audio_asr.py",
    "video_scan.py",
    "subtitles_ocr.py",
    "planner_render.py",
    "report_cli.py",
    "sdk.py",
)

HEADER_MARKER_START = "# <VD_DEV_HEADER_START>"
HEADER_MARKER_END = "# <VD_DEV_HEADER_END>"

BUNDLE_HEADER = r'''#!/usr/bin/env python3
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

    bundle = "\n".join(parts).rstrip("\n") + '\n\n\nif __name__ == "__main__":\n    main()\n'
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
        if REPO_SKILL_MD.is_file():
            skill_md_dst = args.skill_path.parent.parent / "SKILL.md"
            skill_md_bytes = REPO_SKILL_MD.read_bytes().replace(b"\r\n", b"\n")
            skill_md_dst.write_bytes(skill_md_bytes)
            print(f"[SYNC]  已同步 {skill_md_dst}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
