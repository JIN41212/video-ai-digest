# <VD_DEV_HEADER_START>
# -*- coding: utf-8 -*-
"""vd_core.subtitles_ocr — 零落盘内存 OCR、非底部花字轨、声画交叉纠偏与双轨 BM25 检索

由 `build_single_file.py` 拼装至顶层单文件 `video_digest.py`。
"""
from __future__ import annotations
# <VD_DEV_HEADER_END>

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
