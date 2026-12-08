# <VD_DEV_HEADER_START>
# -*- coding: utf-8 -*-
"""vd_core.video_scan — PyAV 真实 PTS 高速流式解码、CV 防盲区指标与帧质量评估

由 `build_single_file.py` 拼装至顶层单文件 `video_digest.py`。
"""
from __future__ import annotations
# <VD_DEV_HEADER_END>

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
