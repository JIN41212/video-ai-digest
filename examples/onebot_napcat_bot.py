#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 群聊助手 / AI 养成机器人 30 行对接示范
========================================
适用于：OneBot v11 / NapCat / AstrBot / NoneBot2 / Koishi / LangBot / 自建桌面赛博搭子

核心效果：
  1. 群友发来一条视频（本地 .mp4，或直接转发抖音/B站/小红书分享口令）；
  2. `digest_for_chat()` 自动把视频压成 1~2 张高密度漫画分镜图 + 零人设污染的干净台词剧本；
  3. `build_openai_vision_content()` 一键转成任意 OpenAI 兼容看图接口格式，
     带着你的 AI 人设（猫娘 / 损友 / 赛博搭子）自然接梗回群聊！

无显卡小服务器提速贴士：
  设置环境变量即可 1~2 秒拿精准中文台词（硅基流动免费 SenseVoice 还自带 [笑声]/[掌声] 标签）：
    export VD_ASR_API_URL="https://api.siliconflow.cn/v1/audio/transcriptions"
    export VD_ASR_API_KEY="sk-你的key"
    export VD_ASR_API_MODEL="FunAudioLLM/SenseVoiceSmall"
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from video_digest import build_openai_vision_content, digest_for_chat  # noqa: E402


def reply_to_group_video(
    video_or_share_text: str,
    user_message: str = "快看这个视频！评价一下",
    persona_prompt: str = "你是群里的搞笑毒舌搭子，说话简短接地气、能接梗，绝对不要像新闻联播一样分一二三点写报告。",
    max_images: int = 2,
) -> str:
    """收到群视频或分享口令后，用 1~2 张图让你的 AI 自然回一句话。"""
    # 1. 极速压成 1~2 张漫画分镜图 + 零人设污染看片剧本
    digest = digest_for_chat(
        target=video_or_share_text,
        max_images=max_images,
        query=user_message,
    )
    print(f"[看片完成] 时长 {digest['duration_sec']}s | 生成 {digest['images_count']} 张图 | 耗时 {digest['elapsed_sec']}s")

    # 2. 一键组装标准 OpenAI Vision `content`（兼容中转站 / OpenAI / Qwen-VL / Gemini / Claude）
    vision_content = build_openai_vision_content(digest, user_prompt=user_message)

    api_base = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    api_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    model = (os.environ.get("OPENAI_VISION_MODEL") or "gpt-4o-mini").strip()

    if not api_key:
        return (
            "（未配置 OPENAI_API_KEY，以下展示将直接发给大模型的纯净剧本与图片列表）\n"
            f"图片: {digest['image_paths']}\n\n{digest['text_context']}"
        )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": persona_prompt},
            {"role": "user", "content": vision_content},
        ],
        "max_tokens": 300,
    }
    req = urllib.request.Request(
        f"{api_base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


if __name__ == "__main__":
    sample = sys.argv[1] if len(sys.argv) > 1 else str(ROOT_DIR / "demo_short_vertical.mp4")
    msg = sys.argv[2] if len(sys.argv) > 2 else "哈哈快看这个，发生了啥？"
    print(reply_to_group_video(sample, user_message=msg))
