# <VD_DEV_HEADER_START>
# -*- coding: utf-8 -*-
"""vd_core.env_utils — 环境与 GPU 探测、时间码/动态参数、直方图、拼音声韵工具

由 `build_single_file.py` 拼装至顶层单文件 `video_digest.py`。
"""
from __future__ import annotations
# <VD_DEV_HEADER_END>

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
