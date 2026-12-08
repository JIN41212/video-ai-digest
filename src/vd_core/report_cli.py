# <VD_DEV_HEADER_START>
# -*- coding: utf-8 -*-
"""vd_core.report_cli — 诊断图、5 口径 Token 统计、Markdown/SRT 导出、process_video 与 CLI 入口

由 `build_single_file.py` 拼装至顶层单文件 `video_digest.py`。
"""
from __future__ import annotations
# <VD_DEV_HEADER_END>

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
