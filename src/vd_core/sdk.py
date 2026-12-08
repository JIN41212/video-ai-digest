# <VD_DEV_HEADER_START>
# -*- coding: utf-8 -*-
"""vd_core.sdk — 面向 AI 群聊助手 / AI 养成 / MCP 的极简 Python SDK

由 `build_single_file.py` 拼装至顶层单文件 `video_digest.py`。
"""
from __future__ import annotations
# <VD_DEV_HEADER_END>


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
