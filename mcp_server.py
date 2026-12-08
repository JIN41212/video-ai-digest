#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video-AI-Digest 轻量无状态 MCP Server（薄壳设计，复用磁盘缓存，无后台显存泄漏风险）
==================================================================================
专为 AI 养成 / 群聊助手框架与多模态客户端打造：
  - Cherry Studio / OpenClaw / AstrBot / Claude Desktop / Cursor / Antigravity

安装依赖：
  pip install mcp

启动（stdio 模式，供 MCP 客户端配置直接拉起）：
  python mcp_server.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import video_digest as vd  # noqa: E402


def _create_mcp_server():
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore
    except ImportError:
        try:
            from fastmcp import FastMCP  # type: ignore
        except ImportError as exc:
            raise SystemExit(
                "未检测到 MCP SDK。请先运行 `pip install mcp`（或 `pip install fastmcp`）后再启动 mcp_server.py。"
            ) from exc

    mcp = FastMCP("video-ai-digest")

    @mcp.tool()
    def watch_video(
        target: str,
        style: str = "chat",
        max_images: int = 2,
        query: str = "",
        cookies_from_browser: str = "",
    ) -> str:
        """
        极速看懂本地视频或群聊分享链接/口令（抖音/B站/小红书/YouTube）。
        - style="chat"（默认）：群聊/养成极速低费模式，硬控 1~3 张高密度分镜图 + 零人设污染剧本；
        - style="auto"：按视频长短自动切换精读或长视频章节总览；
        返回 JSON，含 image_paths（可直接查看图片）、text_context（干净剧情台词与花字）及 output_dir（可用于后续 search_video / inspect_range）。
        """
        preset_use = style if style in ("chat", "auto", "short", "vlog", "long", "slides") else "chat"
        res = vd.digest_for_chat(
            target=target,
            max_images=max(1, int(max_images)),
            query=query,
            cookies_from_browser=cookies_from_browser,
            preset=preset_use,
        )
        return json.dumps(res, ensure_ascii=False, indent=2)

    @mcp.tool()
    def search_video(cache_dir: str, query: str, top_k: int = 5) -> str:
        """
        零视觉 Token、毫秒级搜索已看过的视频（支持字幕 + 画面花字 + 同音近音检索）。
        传入 watch_video 返回的 output_dir 和要找的关键词，直接返回精准时间段与台词摘录。
        """
        res = vd.search_video_cache(cache_dir=cache_dir, query=query, top_k=top_k)
        return json.dumps(res, ensure_ascii=False, indent=2)

    @mcp.tool()
    def inspect_range(
        video_path: str,
        start: str,
        end: str,
        query: str = "",
        reuse_dir: str = "",
        max_images: int = 4,
    ) -> str:
        """
        针对视频的指定时间段（如 start="03:45", end="06:15"）下钻抽高清帧细看细节。
        传入上次 watch_video 的 output_dir 作为 reuse_dir，可秒级复用已有字幕免重跑语音转写。
        """
        vp = Path(video_path).resolve()
        rs = vd.parse_timecode(start)
        re_s = vd.parse_timecode(end)
        slug = f"range_{int(rs)}_{int(re_s)}"
        out_dir = (Path(reuse_dir).resolve() / slug) if reuse_dir else (vp.parent / f"{vp.stem}_{slug}")
        summary = vd.process_video(
            video_path=vp,
            output_dir=out_dir,
            preset_name="auto",
            max_images=max(1, int(max_images)),
            query=query,
            mode="digest",
            range_start=rs,
            range_end=re_s,
            reuse_subtitles=Path(reuse_dir).resolve() if reuse_dir else None,
            debug_stats=False,
        )
        compact = vd.build_compact_json_payload(summary)
        pf = Path(summary["prompt_markdown"])
        compact["text_context"] = pf.read_text(encoding="utf-8") if pf.exists() else ""
        return json.dumps(compact, ensure_ascii=False, indent=2)

    @mcp.tool()
    def zoom_frames(
        video_path: str,
        start: str,
        end: str,
        frames: int = 6,
        crop_box: str = "",
    ) -> str:
        """
        局部光学放大镜：把视频 [start, end] 1~5 秒的高清原帧拼成一张大图。
        可选 crop_box="x1,y1,x2,y2"（0~1 归一化坐标）裁剪原画局部看清角落价格牌、报错码或小字。
        """
        vp = Path(video_path).resolve()
        rs = vd.parse_timecode(start)
        re_s = vd.parse_timecode(end)
        parsed_crop = vd.parse_crop_box(crop_box) if (crop_box and crop_box.strip()) else None
        out_dir = Path(vd.tempfile.gettempdir()) / "video_ai_digest" / f"zoom_{vp.stem[:24]}"
        res: Dict[str, Any] = vd.export_zoom_clip(
            vp,
            out_dir,
            rs,
            re_s,
            num_frames=max(1, int(frames)),
            save_raw_frames=False,
            crop_box=parsed_crop,
        )
        return json.dumps(res, ensure_ascii=False, indent=2)

    return mcp


def main() -> None:
    mcp = _create_mcp_server()
    mcp.run()


if __name__ == "__main__":
    main()
