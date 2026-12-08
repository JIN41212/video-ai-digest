# <VD_DEV_HEADER_START>
# -*- coding: utf-8 -*-
"""vd_core.planner_render — 可解释重点打分器、MMR 去重选帧、Tile-Aware 渲染、章节与 Zoom 导出

由 `build_single_file.py` 拼装至顶层单文件 `video_digest.py`。
"""
from __future__ import annotations
# <VD_DEV_HEADER_END>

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
