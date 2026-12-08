# <VD_DEV_HEADER_START>
# -*- coding: utf-8 -*-
"""vd_core.audio_asr — 音轨提取与能量分析、Silero/FFT VAD 门控、GPU 批处理 ASR

由 `build_single_file.py` 拼装至顶层单文件 `video_digest.py`。
"""
from __future__ import annotations
# <VD_DEV_HEADER_END>

# ============================================================================
# 音频通道：零依赖音轨提取 + RMS/Onset 高能波峰检测 + 可选本地 ASR
# ============================================================================

def _trim_wav_inplace(wav_path: Path, start_sec: float, end_sec: Optional[float]) -> bool:
    """按 [start_sec, end_sec] 裁剪 16-bit PCM WAV（就地替换，低内存分块复制）。"""
    try:
        tmp_out = wav_path.with_suffix(".trim.wav")
        with wave.open(str(wav_path), "rb") as src:
            sr = src.getframerate() or 16000
            ch = src.getnchannels() or 1
            sw = src.getsampwidth()
            total = src.getnframes()
            s_frm = max(0, min(total, int(round(max(0.0, start_sec) * sr))))
            e_frm = total if end_sec is None else max(s_frm, min(total, int(round(max(0.0, end_sec) * sr))))
            if e_frm <= s_frm:
                return False
            src.setpos(s_frm)
            rem = e_frm - s_frm
            with wave.open(str(tmp_out), "wb") as dst:
                dst.setnchannels(ch)
                dst.setsampwidth(sw)
                dst.setframerate(sr)
                chunk_frames = sr * 30
                while rem > 0:
                    data = src.readframes(min(chunk_frames, rem))
                    if not data:
                        break
                    dst.writeframes(data)
                    rem -= len(data) // max(1, ch * sw)
        if tmp_out.exists() and tmp_out.stat().st_size > 1024:
            tmp_out.replace(wav_path)
            return True
        tmp_out.unlink(missing_ok=True)
    except Exception:
        pass
    return False


def extract_audio_wav(
    video_path: Path,
    out_wav: Path,
    scratch_dir: Path,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    duration_hint: float = 0.0,
) -> Tuple[bool, str]:
    """
    从视频提取 16kHz 单声道 16-bit PCM WAV（支持 --range 区间裁剪与随视频时长动态放大的超时）：
    1. ffmpeg（如已安装）
    2. PyAV（如已安装，流式写入 WAV 不占全片内存）
    3. Windows 原生 WinRT MediaTranscoder（零第三方依赖！）
    """
    has_start = start_sec is not None and start_sec > 0.01
    has_end = end_sec is not None and end_sec > 0.0
    span_hint = max(0.0, (end_sec - (start_sec or 0.0)) if (has_end and end_sec is not None) else duration_hint)
    dyn_timeout = max(90, min(1800, int(round(span_hint * 0.45 + 90.0))))

    ffmpeg = find_cli_binary("ffmpeg")
    if ffmpeg:
        try:
            cmd = [ffmpeg, "-y", "-v", "error"]
            if has_start:
                cmd.extend(["-ss", f"{float(start_sec):.3f}"])
            cmd.extend(["-i", str(video_path)])
            if has_end:
                dur_arg = max(0.1, float(end_sec) - (float(start_sec) if has_start else 0.0))
                cmd.extend(["-t", f"{dur_arg:.3f}"])
            cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(out_wav)])
            subprocess.run(cmd, capture_output=True, timeout=dyn_timeout, check=True)
            if out_wav.exists() and out_wav.stat().st_size > 1024:
                return True, "ffmpeg"
        except Exception:
            pass

    if importlib.util.find_spec("av"):
        try:
            import av  # type: ignore
            with av.open(str(video_path)) as container:
                if container.streams.audio:
                    astream = container.streams.audio[0]
                    if has_start and astream.time_base is not None:
                        try:
                            seek_ts = int(max(0.0, float(start_sec) - 0.5) / float(astream.time_base))
                            container.seek(seek_ts, stream=astream, backward=True)
                        except Exception:
                            pass
                    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
                    wrote_samples = 0
                    s_bound = float(start_sec) if has_start else 0.0
                    e_bound = float(end_sec) if has_end else float("inf")
                    with wave.open(str(out_wav), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(16000)
                        for frame in container.decode(audio=0):
                            ft = float(frame.pts * frame.time_base) if (frame.pts is not None and frame.time_base is not None) else None
                            if ft is not None:
                                fdur = (frame.samples / float(frame.sample_rate)) if (frame.sample_rate and frame.samples) else 0.0
                                if has_start and ft + fdur < s_bound:
                                    continue
                                if has_end and ft > e_bound:
                                    break
                            for rf in resampler.resample(frame):
                                # 使用 to_ndarray() 避免 planes[0] 行对齐 padding 字节拉长音频时长
                                arr = rf.to_ndarray().reshape(-1).astype("<i2", copy=False)
                                if arr.size > 0:
                                    wf.writeframes(arr.tobytes())
                                    wrote_samples += int(arr.size)
                        for rf in resampler.resample(None):
                            arr = rf.to_ndarray().reshape(-1).astype("<i2", copy=False)
                            if arr.size > 0:
                                wf.writeframes(arr.tobytes())
                                wrote_samples += int(arr.size)
                    if wrote_samples > 512 and out_wav.exists() and out_wav.stat().st_size > 1024:
                        return True, "PyAV"
                    out_wav.unlink(missing_ok=True)
        except Exception:
            out_wav.unlink(missing_ok=True)

    if os.name == "nt":
        ps_file = scratch_dir / "_extract_audio_winrt.ps1"
        in_esc = str(video_path).replace("'", "''")
        out_esc = str(out_wav).replace("'", "''")
        winrt_timeout = max(120, min(1800, int(round(max(duration_hint, span_hint) * 0.6 + 120.0))))
        ps_code = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Transcoding.MediaTranscoder,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.Transcoding.PrepareTranscodeResult,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.MediaProperties.MediaEncodingProfile,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.MediaProperties.AudioEncodingQuality,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.MediaProperties.AudioEncodingProperties,Windows.Foundation,ContentType=WindowsRuntime]

$asTaskOp = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}})[0]
$asTaskProg = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncActionWithProgress`1'
}})[0]

function AwaitOp($t, $rt) {{
    $nt = $asTaskOp.MakeGenericMethod($rt).Invoke($null, @($t))
    $nt.Wait(-1) | Out-Null
    return $nt.Result
}}
function AwaitActProg($t) {{
    $nt = $asTaskProg.MakeGenericMethod([double]).Invoke($null, @($t))
    $nt.Wait(-1) | Out-Null
}}

$inFs = [System.IO.File]::OpenRead('{in_esc}')
$outFs = [System.IO.File]::Create('{out_esc}')
try {{
    $inStream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($inFs)
    $outStream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($outFs)
    $profile = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateWav([Windows.Media.MediaProperties.AudioEncodingQuality]::Low)
    $profile.Audio = [Windows.Media.MediaProperties.AudioEncodingProperties]::CreatePcm(16000, 1, 16)
    $tc = New-Object Windows.Media.Transcoding.MediaTranscoder
    $prep = AwaitOp ($tc.PrepareStreamTranscodeAsync($inStream, $outStream, $profile)) ([Windows.Media.Transcoding.PrepareTranscodeResult])
    if ($prep.CanTranscode) {{
        AwaitActProg ($prep.TranscodeAsync())
    }}
}} finally {{
    $inFs.Dispose()
    $outFs.Dispose()
}}
"""
        try:
            ps_file.write_text(ps_code, encoding="utf-8-sig")
            subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file)],
                capture_output=True, timeout=winrt_timeout, check=False,
            )
            if out_wav.exists() and out_wav.stat().st_size > 1024:
                if has_start or has_end:
                    _trim_wav_inplace(out_wav, float(start_sec or 0.0), end_sec)
                if out_wav.exists() and out_wav.stat().st_size > 1024:
                    return True, "Windows MediaTranscoder"
        except Exception:
            pass
        finally:
            if ps_file.exists():
                ps_file.unlink(missing_ok=True)

    return False, ""


def analyze_audio_wav(
    wav_path: Path,
    backend: str,
    max_time: float,
    time_offset: float = 0.0,
) -> AudioAnalysis:
    """
    流式分块计算 0.1s 粒度 RMS 音量包络、短时突增波峰 (Onset) 与 VAD 静音停顿区间。
    每次仅读取 60 秒 PCM（< 4MB 内存），轻松支持数小时长视频。
    """
    rms_chunks: List[np.ndarray] = []
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate() or 16000
            ch = wf.getnchannels() or 1
            sw = wf.getsampwidth()
            total_frames = wf.getnframes()
            if sw != 2 or total_frames < int(sr * 0.3):
                return AudioAnalysis()
            dur = total_frames / float(sr)
            rel_max = max(0.0, max_time - time_offset) if max_time > time_offset else (max_time if time_offset <= 0 else dur)
            usable_frames = min(total_frames, int(round(rel_max * sr))) if (max_time > 0 and rel_max > 0) else total_frames
            hop = max(1, int(round(sr * 0.10)))  # 0.1s 步长
            bins_per_chunk = 600  # 60 秒/块
            frames_per_chunk = hop * bins_per_chunk
            rem = usable_frames
            carry = np.empty(0, dtype=np.float32)
            while rem > 0:
                to_read = min(frames_per_chunk, rem)
                raw = wf.readframes(to_read)
                if not raw:
                    break
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if ch > 1:
                    valid = (arr.size // ch) * ch
                    arr = arr[:valid].reshape(-1, ch).mean(axis=1)
                rem -= arr.size
                if carry.size > 0:
                    arr = np.concatenate([carry, arr])
                n_b = arr.size // hop
                if n_b > 0:
                    blk = arr[:n_b * hop].reshape(n_b, hop)
                    rms_chunks.append(np.sqrt(np.mean(blk * blk, axis=1) + 1e-12).astype(np.float32))
                carry = arr[n_b * hop:]
    except Exception:
        return AudioAnalysis()

    if not rms_chunks:
        return AudioAnalysis()
    rms = np.concatenate(rms_chunks)
    n_bins = int(rms.size)
    if n_bins < 4:
        return AudioAnalysis()

    mean_rms = float(np.mean(rms))
    p95 = float(np.percentile(rms, 95))
    if p95 < 0.008:
        # 几乎纯静音音轨
        return AudioAnalysis(has_audio=False, backend=backend, duration=round(dur, 2))

    rms_norm = np.clip(rms / max(1e-6, p95), 0.0, 1.4)
    active_thresh = max(0.012, mean_rms * 0.45)
    active_ratio = float(np.mean(rms > active_thresh))

    # 向量化计算短时突增 Onset：当前 0.2s 均值 - 前 0.6s 局部基线
    csum = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(rms_norm, dtype=np.float64)])
    idx_arr = np.arange(n_bins)
    cur_end = np.minimum(n_bins, idx_arr + 2)
    prev_start = np.maximum(0, idx_arr - 6)
    cur_mean = (csum[cur_end] - csum[idx_arr]) / np.maximum(1, cur_end - idx_arr)
    prev_mean = (csum[idx_arr] - csum[prev_start]) / np.maximum(1, idx_arr - prev_start)
    onset = np.maximum(0.0, cur_mean - prev_mean).astype(np.float32)
    onset[:2] = 0.0

    # 非极大值抑制提取独立音频高能波峰（上限随有效时长平滑缩放：短视频 <=8，长视频 <=24）
    max_peaks = max(8, min(24, int(round(6.0 + 2.5 * math.log1p(max(0.0, dur) / 60.0)))))
    min_gap_bins = max(16, int(round(min(8.0, max(1.6, dur / (max_peaks * 3.5))) * 10)))
    onset_thresh = max(0.28, float(np.median(onset) + 1.8 * np.std(onset)))
    raw_peaks: List[Tuple[float, int]] = []
    for i in range(2, n_bins - 1):
        if onset[i] >= onset_thresh and rms_norm[i] >= 0.45:
            if onset[i] >= onset[i - 1] and onset[i] >= onset[i + 1]:
                raw_peaks.append((float(onset[i]), i))
    raw_peaks.sort(reverse=True)

    peaks: List[AudioPeak] = []
    chosen_bins: List[int] = []
    for val, bi in raw_peaks:
        if any(abs(bi - cb) < min_gap_bins for cb in chosen_bins):
            continue
        chosen_bins.append(bi)
        lbl = "强音量爆发" if val >= 0.55 else "音量突增"
        peaks.append(AudioPeak(
            timestamp=round(time_offset + bi * 0.10, 2),
            rms=round(float(rms_norm[bi]), 3),
            onset=round(val, 3),
            label=lbl,
        ))
        if len(peaks) >= max_peaks:
            break
    peaks.sort(key=lambda p: p.timestamp)

    # 轻量 VAD 静音停顿检测（连续 >= 0.7s 低能量谷值，供章节边界对齐）
    silence_thresh = max(0.008, min(active_thresh * 0.85, float(np.percentile(rms, 22)) * 1.15))
    is_silent = rms <= silence_thresh
    silence_gaps: List[Tuple[float, float]] = []
    si = 0
    while si < n_bins:
        if is_silent[si]:
            sj = si
            while sj + 1 < n_bins and is_silent[sj + 1]:
                sj += 1
            if (sj - si + 1) >= 7:  # >= 0.7s
                silence_gaps.append((round(time_offset + si * 0.10, 2), round(time_offset + (sj + 1) * 0.10, 2)))
            si = sj + 1
        else:
            si += 1

    # 超长视频对用于绘图的曲线序列温和降采样（<= 2400 点），降低内存与绘图耗时
    if n_bins > 2400:
        plot_idxs = np.linspace(0, n_bins - 1, 2400, dtype=int)
        times_out = [round(time_offset + int(pi) * 0.10, 2) for pi in plot_idxs]
        rms_out = [round(float(rms_norm[int(pi)]), 4) for pi in plot_idxs]
    else:
        times_out = [round(time_offset + i * 0.10, 2) for i in range(n_bins)]
        rms_out = [round(float(v), 4) for v in rms_norm]

    return AudioAnalysis(
        has_audio=True,
        backend=backend,
        duration=round(dur, 2),
        mean_rms=round(mean_rms, 4),
        active_ratio=round(active_ratio, 3),
        times=times_out,
        rms_norm=rms_out,
        peaks=peaks,
        silence_gaps=silence_gaps,
    )


def _load_wav_mono_float32_16k(wav_path: Path) -> Optional[np.ndarray]:
    """用标准库读取 16-bit PCM WAV 并转为 16kHz 单声道 float32 数组（绕开 faster-whisper 与 PyAV 19+ 的 decode_audio 兼容问题）。"""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if sw != 2 or nch <= 0 or sr <= 0 or nframes <= 0:
                return None
            raw = wf.readframes(nframes)
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if nch > 1:
            valid = (len(samples) // nch) * nch
            if valid <= 0:
                return None
            samples = samples[:valid].reshape(-1, nch).mean(axis=1)
        if sr != 16000 and len(samples) > 1:
            target_len = max(1, int(round(len(samples) * (16000.0 / float(sr)))))
            src_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
            dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            samples = np.interp(dst_x, src_x, samples).astype(np.float32)
        return np.ascontiguousarray(samples, dtype=np.float32)
    except Exception:
        return None


_FASTER_WHISPER_BATCHED_CACHE: Dict[Tuple[str, str], object] = {}


def _is_faster_whisper_cached(model_name: str) -> bool:
    """纯本地检查 faster-whisper 模型是否已存在 HF 缓存（绝不触发联网请求）。"""
    if Path(model_name).exists():
        return True
    try:
        from faster_whisper.utils import _MODELS  # type: ignore
        repo_id = _MODELS.get(model_name, model_name)
    except Exception:
        repo_id = f"Systran/faster-whisper-{model_name}" if "/" not in model_name else model_name
    hf_root = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
    repo_dir = hf_root / ("models--" + repo_id.replace("/", "--"))
    snap_dir = repo_dir / "snapshots"
    if not snap_dir.is_dir():
        return False
    for sub in snap_dir.iterdir():
        if sub.is_dir() and (sub / "model.bin").is_file():
            return True
    return False


def resolve_effective_asr_model(asr_model: str, device: str = "auto") -> Tuple[str, str]:
    """
    解析实际使用的 faster-whisper 模型名，返回 (model_name, note)：
    - 用户显式指定具体模型名（如 small / medium / turbo / large-v3-turbo）时原样保留；
    - `auto` 模式下：GPU 显存 >= 6GB 时优先选用已缓存的 `large-v3-turbo`；若尚未缓存但已有 `small`/`medium`，
      则优先复用本地缓存避免离线/无代理阻塞，并给出可一键升级 `large-v3-turbo` 的提示。
    """
    req = (asr_model or "auto").strip()
    if req.lower() == "turbo":
        return "large-v3-turbo", "用户指定 turbo"
    if req.lower() != "auto":
        return req, ""

    use_gpu = False
    vram_mb = 0
    if device in ("auto", "cuda"):
        try:
            gi = detect_gpu_info()
            use_gpu = bool(gi.get("asr_cuda_ready"))
            vram_mb = int(gi.get("cuda_vram_mb") or 0)
        except Exception:
            use_gpu = False

    if use_gpu and vram_mb >= 5800:
        if _is_faster_whisper_cached("large-v3-turbo"):
            return "large-v3-turbo", f"GPU {vram_mb}MB 自动启用已缓存 large-v3-turbo"
        for fb in ("medium", "small"):
            if _is_faster_whisper_cached(fb):
                return fb, f"GPU {vram_mb}MB 复用已缓存 {fb}（可传 --asr-model large-v3-turbo 首次下载启用 Turbo）"
        return "large-v3-turbo", f"GPU {vram_mb}MB 首选 large-v3-turbo（失败自动回退 small）"

    for fb in ("small", "base", "tiny"):
        if _is_faster_whisper_cached(fb):
            return fb, ""
    return "small", ""


def _load_faster_whisper_model(model_name: str, dev: str, compute_type: str) -> object:
    """优先从本地 HF 缓存加载 WhisperModel（免联网校验），未命中再联网下载并自动支持国内镜像回退。"""
    from faster_whisper import WhisperModel  # type: ignore
    cache_key = (model_name, f"{dev}:{compute_type}")
    cached = _FASTER_WHISPER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        model = WhisperModel(model_name, device=dev, compute_type=compute_type, local_files_only=True)
    except Exception:
        log_info(f"      [ASR] 本地未缓存 faster-whisper ({model_name})，正在首次下载模型 ...")
        try:
            model = WhisperModel(model_name, device=dev, compute_type=compute_type)
        except Exception as dl_exc:
            if not (os.environ.get("HF_ENDPOINT") or "").strip():
                log_info(f"      [ASR] 直连 HuggingFace 失败 ({dl_exc})，自动切换国内镜像 https://hf-mirror.com 重试 ...")
                os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
                model = WhisperModel(model_name, device=dev, compute_type=compute_type)
            else:
                raise
    _FASTER_WHISPER_CACHE[cache_key] = model
    return model


def _normalize_sensevoice_tags(text: str) -> str:
    """将 SenseVoice 等模型输出的情绪/音频事件标记转为易读中文提示，帮助 AI 群聊助手看懂笑点与氛围。"""
    if not text:
        return ""
    tag_map = {
        "LAUGHTER": "[笑声]",
        "APPLAUSE": "[掌声]",
        "BGM": "[BGM]",
        "CRY": "[哭声]",
        "SNEEZE": "[打喷嚏]",
        "COUGH": "[咳嗽]",
        "HAPPY": "[开心]",
        "SAD": "[难过]",
        "ANGRY": "[生气]",
        "SURPRISED": "[惊讶]",
    }

    def _repl(m: re.Match) -> str:
        key = m.group(1).strip().upper()
        return tag_map.get(key, "")

    cleaned = re.sub(r"<\|([^|]+)\|>", _repl, text)
    cleaned = re.sub(r"(\[(?:BGM|开心|难过|生气|惊讶|笑声|掌声|哭声)\])\1+", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def try_external_asr_api(
    wav_path: Path,
    max_time: float,
    api_url: str = "",
    api_key: str = "",
    api_model: str = "",
    lang: str = "zh",
    time_offset: float = 0.0,
    timeout_sec: float = 45.0,
) -> Tuple[List[SubtitleCue], str]:
    """
    可选外部极速 ASR API（纯标准库 urllib multipart 上传，零第三方依赖）：
    兼容 OpenAI `/v1/audio/transcriptions` 协议（如硅基流动免费 SenseVoiceSmall、Groq Whisper Turbo、OpenAI Whisper）。
    让无显卡的 2 核小水管 Bot 服务器也能 1~2 秒拿精准中文台词（SenseVoice 还自带 [笑声]/[掌声]/[惊讶] 氛围标签）。
    """
    url = (api_url or os.environ.get("VD_ASR_API_URL") or "").strip()
    key = (api_key or os.environ.get("VD_ASR_API_KEY") or "").strip()
    model = (api_model or os.environ.get("VD_ASR_API_MODEL") or "FunAudioLLM/SenseVoiceSmall").strip()
    if not url:
        return [], ""
    if not wav_path.exists() or wav_path.stat().st_size < 128:
        return [], ""

    # 若只传了 base_url（如 https://api.siliconflow.cn/v1），自动补全端点
    if not re.search(r"/audio/transcriptions/?$", url, flags=re.I):
        url = url.rstrip("/") + "/audio/transcriptions"

    wav_bytes = wav_path.read_bytes()
    boundary = f"----VideoAIDigest{uuid.uuid4().hex}"
    fields: List[Tuple[str, str]] = [("model", model)]
    if lang and lang != "auto":
        fields.append(("language", lang))
    # SenseVoice 部分平台不认 verbose_json，Whisper 类端点优先请求 verbose_json 拿精确分段
    if "sensevoice" not in model.lower():
        fields.append(("response_format", "verbose_json"))

    body_parts: List[bytes] = []
    for k, v in fields:
        body_parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    body_parts.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"file\"; filename=\"{wav_path.name}\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
    )
    body_parts.append(wav_bytes)
    body_parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(body_parts)

    headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "User-Agent": "Video-AI-Digest/5.1",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    log_info(f"      [ASR-API] 调用外部极速语音接口 ({model}) 转写音轨 ...")
    try:
        with urllib.request.urlopen(req, timeout=max(10.0, float(timeout_sec))) as resp:
            raw_resp = resp.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        log_info(f"      [ASR-API] 外部接口调用失败，将自动回退本地路径: {exc}")
        return [], ""

    try:
        data = json.loads(raw_resp)
    except Exception:
        txt = _normalize_sensevoice_tags(raw_resp)
        if not txt:
            return [], ""
        return [SubtitleCue(start=time_offset, end=max(time_offset + 0.5, max_time), text=txt)], f"外部极速ASR ({model})"

    cues: List[SubtitleCue] = []
    segs = data.get("segments") if isinstance(data, dict) else None
    if isinstance(segs, list) and segs:
        for s in segs:
            txt = _normalize_sensevoice_tags(str(s.get("text") or ""))
            if not txt:
                continue
            st = time_offset + float(s.get("start", 0.0) or 0.0)
            et = time_offset + float(s.get("end", st - time_offset + 0.5) or (st - time_offset + 0.5))
            if max_time > time_offset:
                if st >= max_time:
                    continue
                et = min(et, max_time)
            cues.append(SubtitleCue(start=st, end=max(st + 0.05, et), text=txt))
    else:
        full_txt = _normalize_sensevoice_tags(str(data.get("text") or "")) if isinstance(data, dict) else ""
        if full_txt:
            parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;])", full_txt) if p.strip()]
            if not parts:
                parts = [full_txt]
            tot_len = max(1, sum(len(p) for p in parts))
            span = max(0.5, (max_time - time_offset) if max_time > time_offset else 10.0)
            cur_t = time_offset
            for p in parts:
                nxt_t = min(time_offset + span, cur_t + span * (len(p) / tot_len))
                cues.append(SubtitleCue(start=cur_t, end=max(cur_t + 0.1, nxt_t), text=p))
                cur_t = nxt_t

    if cues:
        return merge_duplicate_cues(cues), f"外部极速ASR ({model})"
    return [], ""


def _check_speech_presence_wav(
    wav_path: Path,
    audio_arr: Optional[np.ndarray] = None,
    min_speech_sec: Optional[float] = None,
) -> Tuple[bool, float, str]:
    """
    前置轻量人声 VAD 门控：在冷启动 Whisper 模型前快速筛除纯 BGM / 纯环境音。
    返回 (has_speech, speech_sec, method)。
    优先使用 faster-whisper 内置 Silero VAD ONNX（CPU 毫秒级）；不可用时回退频带能量调制启发式。
    """
    samples = audio_arr if audio_arr is not None else _load_wav_mono_float32_16k(wav_path)
    if samples is None or samples.size < 1600:
        return False, 0.0, "empty"
    dur = float(samples.size) / 16000.0
    need_sec = float(min_speech_sec) if min_speech_sec is not None else (0.45 if dur <= 30.0 else 0.60)

    # 1) 优先：Silero VAD ONNX（随 faster-whisper 自带，免加载 Whisper 大模型）
    if importlib.util.find_spec("faster_whisper"):
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps  # type: ignore
            probe = samples
            if dur > 180.0:
                seg_n = 30 * 16000
                mid_s = max(0, (samples.size - seg_n) // 2)
                tail_s = max(0, samples.size - seg_n)
                probe = np.ascontiguousarray(
                    np.concatenate([samples[:seg_n], samples[mid_s:mid_s + seg_n], samples[tail_s:tail_s + seg_n]]),
                    dtype=np.float32,
                )
            vad_opts = VadOptions(threshold=0.52, min_speech_duration_ms=260, min_silence_duration_ms=600)
            ts_list = get_speech_timestamps(probe, vad_options=vad_opts, sampling_rate=16000)
            speech_sec = sum(max(0, int(seg["end"]) - int(seg["start"])) for seg in ts_list) / 16000.0
            return (speech_sec >= need_sec), round(speech_sec, 2), "silero-vad"
        except Exception:
            pass

    # 2) 回退：轻量人声频带 (300~3400Hz) 能量占比 + 短时帧能量调制波动
    try:
        win = 1600  # 0.1s
        n_win = min(600, samples.size // win)
        if n_win < 4:
            return True, dur, "fallback-short"
        step_w = max(1, (samples.size // win) // n_win)
        idxs = np.arange(0, samples.size - win + 1, win * step_w)[:n_win]
        frames = np.stack([samples[i:i + win] for i in idxs], axis=0)
        spec = np.abs(np.fft.rfft(frames * np.hanning(win)[None, :], axis=1)) ** 2
        freqs = np.fft.rfftfreq(win, d=1.0 / 16000.0)
        tot_e = np.sum(spec, axis=1) + 1e-12
        band_e = np.sum(spec[:, (freqs >= 300.0) & (freqs <= 3400.0)], axis=1)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        p90 = float(np.percentile(rms, 90))
        if p90 < 0.01:
            return False, 0.0, "band-vad"
        voice_like = (rms >= max(0.012, p90 * 0.22)) & ((band_e / tot_e) >= 0.35)
        est_sec = float(np.mean(voice_like)) * dur
        return (est_sec >= need_sec), round(est_sec, 2), "band-vad"
    except Exception:
        return True, dur, "fallback-err"


def _split_long_asr_segment(
    seg: object,
    time_offset: float,
    max_time: float,
    low_conf_thresh: float = 0.62,
    max_seg_dur: float = 8.0,
    max_seg_chars: int = 30,
) -> List[SubtitleCue]:
    """
    将 BatchedInferencePipeline 吐出的 20~30s 长 Segment 利用 word_timestamps 细分为 2~6s 自然短句，
    同时保留每句的低置信度词表 `low_conf_words` 并过滤明显复读机幻觉尾巴。
    """
    raw_txt = str(getattr(seg, "text", "") or "").strip()
    if not raw_txt:
        return []
    seg_st = time_offset + float(getattr(seg, "start", 0.0))
    seg_et_raw = time_offset + float(getattr(seg, "end", seg_st - time_offset))
    seg_et = min(seg_et_raw, max_time) if max_time > time_offset else seg_et_raw
    if max_time > time_offset and seg_st >= max_time:
        return []

    def _dedup_repeat_tail(s: str) -> str:
        # 压缩 Whisper 偶发单字/双字 >=5 连复读（如 "肥肥肥肥肥肥肥" -> "肥"），并过滤静音段回声 initial_prompt
        s = re.sub(r"([\u4e00-\u9fff])\1{4,}", r"\1", s)
        s = re.sub(r"([\u4e00-\u9fff]{2})\1{3,}", r"\1", s)
        s = s.strip()
        if not s:
            return ""
        sn = re.sub(r"[\s，。！？、,.!?:：;；]+", "", s)
        if sn in (
            "以下是普通话简体中文口播内容", "以下是普通话简体中文", "普通话简体中文口播内容",
            "请使用简体中文并加标点", "请使用简体中文", "请使用简", "简体中文", "并加标点",
            "以下是普通话简体中文并加标点", "字幕由amaraorg社区提供",
        ):
            return ""
        return s

    raw_words = list(getattr(seg, "words", None) or ())
    if (seg_et - seg_st) <= max_seg_dur and len(raw_txt) <= max_seg_chars:
        low_ws: List[Tuple[str, float, float, float]] = []
        for wobj in raw_words:
            wt = str(getattr(wobj, "word", "") or "").strip()
            wp = float(getattr(wobj, "probability", 1.0) or 0.0)
            if wt and wp < low_conf_thresh and len(normalize_sub_text(wt)) >= 1:
                ws = time_offset + float(getattr(wobj, "start", seg_st - time_offset))
                we = time_offset + float(getattr(wobj, "end", seg_et - time_offset))
                low_ws.append((wt, round(ws, 3), round(we, 3), round(wp, 3)))
        low_ws.sort(key=lambda x: x[3])
        cleaned = _dedup_repeat_tail(raw_txt)
        return [SubtitleCue(start=seg_st, end=max(seg_st + 0.05, seg_et), text=cleaned, low_conf_words=low_ws[:6])] if cleaned else []

    if not raw_words:
        # 无词级时间戳时按标点线性插值拆句
        parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;，,])", raw_txt) if p.strip()]
        if len(parts) <= 1:
            cleaned = _dedup_repeat_tail(raw_txt)
            return [SubtitleCue(start=seg_st, end=max(seg_st + 0.05, seg_et), text=cleaned)] if cleaned else []
        tot_len = max(1, sum(len(p) for p in parts))
        cur_t = seg_st
        span = max(0.2, seg_et - seg_st)
        out_p: List[SubtitleCue] = []
        for p in parts:
            nxt_t = min(seg_et, cur_t + span * (len(p) / tot_len))
            cp = _dedup_repeat_tail(p)
            if cp:
                out_p.append(SubtitleCue(start=cur_t, end=max(cur_t + 0.05, nxt_t), text=cp))
            cur_t = nxt_t
        return out_p

    out: List[SubtitleCue] = []
    buf_txt: List[str] = []
    buf_low: List[Tuple[str, float, float, float]] = []
    buf_st: Optional[float] = None
    prev_we: Optional[float] = None

    def _flush(end_t: float) -> None:
        nonlocal buf_st
        if not buf_txt or buf_st is None:
            buf_txt.clear()
            buf_low.clear()
            buf_st = None
            return
        st_f = buf_st
        et_f = min(end_t, max_time) if max_time > time_offset else end_t
        joined = _dedup_repeat_tail("".join(buf_txt))
        if joined and (max_time <= time_offset or st_f < max_time):
            buf_low.sort(key=lambda x: x[3])
            out.append(SubtitleCue(start=st_f, end=max(st_f + 0.05, et_f), text=joined, low_conf_words=buf_low[:6]))
        buf_txt.clear()
        buf_low.clear()
        buf_st = None

    for wobj in raw_words:
        wt_raw = str(getattr(wobj, "word", "") or "")
        wt = wt_raw.strip()
        if not wt:
            continue
        ws = time_offset + float(getattr(wobj, "start", seg_st - time_offset))
        we = time_offset + float(getattr(wobj, "end", ws - time_offset + 0.05))
        wp = float(getattr(wobj, "probability", 1.0) or 0.0)
        # 词间明显静音停顿 >= 0.50s 先断句
        if prev_we is not None and buf_txt and (ws - prev_we) >= 0.50 and sum(len(x) for x in buf_txt) >= 4:
            _flush(prev_we)
        if buf_st is None:
            buf_st = ws
        buf_txt.append(wt_raw if (wt_raw[:1].isascii() and wt_raw[:1].isspace() and buf_txt and buf_txt[-1][-1:].isascii()) else wt)
        if wp < low_conf_thresh and len(normalize_sub_text(wt)) >= 1:
            buf_low.append((wt, round(ws, 3), round(we, 3), round(wp, 3)))
        prev_we = we

        cur_chars = sum(len(x) for x in buf_txt)
        cur_dur = we - buf_st
        ends_strong = wt.endswith(("。", "！", "？", "!", "?", "；", ";"))
        ends_comma = wt.endswith(("，", ","))
        if (ends_strong and cur_chars >= 4) or (ends_comma and (cur_chars >= 12 or cur_dur >= 3.2)) or cur_chars >= max_seg_chars or cur_dur >= max_seg_dur:
            _flush(we)

    if buf_txt and prev_we is not None:
        _flush(prev_we)
    return out


def try_local_asr(
    wav_path: Path,
    max_time: float,
    lang: str = "zh",
    device: str = "auto",
    asr_model: str = "auto",
    time_offset: float = 0.0,
    enable_vad_gate: bool = True,
    hotwords: Sequence[str] = (),
    use_batched: bool = True,
    batch_size: int = 12,
    collect_low_conf: bool = True,
    low_conf_thresh: float = 0.62,
) -> Tuple[List[SubtitleCue], str]:
    """
    本地离线 ASR（v5.0：前置 Silero VAD 门控 + GPU 显存自适应模型 + BatchedInferencePipeline 批处理
    + 视觉花字热词/initial_prompt 注入 + 词级低置信度采集 + 关闭 condition_on_previous_text 防滚雪球）：
    1. faster_whisper (CUDA float16 优先，自动回退 CPU int8)
    2. openai whisper
    3. funasr_onnx (SenseVoiceSmall)
    """
    audio_input = _load_wav_mono_float32_16k(wav_path)
    audio_dur = (float(audio_input.size) / 16000.0) if (audio_input is not None and audio_input.size > 0) else 0.0
    if enable_vad_gate and audio_input is not None:
        has_sp, sp_sec, vad_method = _check_speech_presence_wav(wav_path, audio_arr=audio_input)
        if not has_sp:
            log_info(f"      [ASR] 前置人声门控 ({vad_method}) 仅检出 {sp_sec:.2f}s 疑似语音，跳过模型冷启动。")
            return [], ""

    if importlib.util.find_spec("faster_whisper"):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        _register_nvidia_dll_dirs()
        eff_model, model_note = resolve_effective_asr_model(asr_model, device=device)
        if model_note:
            log_info(f"      [ASR] {model_note}")

        # 仅保留克制的高质量短专词 (2~6 字) 注入 hotwords，绝不把长句/片尾歌单词塞进 initial_prompt 诱发幻觉
        clean_hw = [
            w.strip() for w in hotwords
            if w and 2 <= len(w.strip()) <= 6 and not re.search(r"bgm|歌单|感谢|鸣谢|音乐|片尾|订阅|关注|点赞", w, flags=re.I)
        ][:12]
        transcribe_kwargs: Dict[str, object] = {
            "language": lang if lang != "auto" else None,
            "vad_filter": True,
            "condition_on_previous_text": False,
            "word_timestamps": bool(collect_low_conf),
            "hallucination_silence_threshold": 1.5,
        }
        if clean_hw:
            transcribe_kwargs["hotwords"] = " ".join(clean_hw)[:120]
        if lang == "zh":
            transcribe_kwargs["initial_prompt"] = "以下是普通话简体中文口播内容。"

        model_try_list = [eff_model]
        if (asr_model or "").strip().lower() == "auto" and eff_model == "large-v3-turbo":
            model_try_list.append("small")

        candidates: List[Tuple[str, str]] = []
        if device in ("auto", "cuda"):
            gpu_ok = False
            try:
                import ctranslate2  # type: ignore
                gpu_ok = int(ctranslate2.get_cuda_device_count()) > 0
            except Exception:
                gpu_ok = False
            if gpu_ok:
                candidates.append(("cuda", "float16"))
        candidates.append(("cpu", "int8"))

        src_audio = audio_input if audio_input is not None else str(wav_path)
        for cur_model in model_try_list:
            for dev, ctype in candidates:
                try:
                    use_batch_now = bool(use_batched and dev == "cuda" and audio_dur >= 20.0)
                    tag = f"{dev.upper()} {ctype}" + (f" batched×{batch_size}" if use_batch_now else "")
                    cached_hit = (cur_model, f"{dev}:{ctype}") in _FASTER_WHISPER_CACHE
                    verb = "复用" if cached_hit else "调用"
                    hw_tip = f", 热词 {len(clean_hw)} 个" if clean_hw else ""
                    log_info(f"      [ASR] {verb} faster-whisper ({cur_model}, {tag}{hw_tip}) 转写音轨 ...")
                    model = _load_faster_whisper_model(cur_model, dev, ctype)

                    segments = None
                    if use_batch_now:
                        try:
                            from faster_whisper import BatchedInferencePipeline  # type: ignore
                            bkey = (cur_model, f"{dev}:{ctype}")
                            pipe = _FASTER_WHISPER_BATCHED_CACHE.get(bkey)
                            if pipe is None:
                                pipe = BatchedInferencePipeline(model=model)
                                _FASTER_WHISPER_BATCHED_CACHE[bkey] = pipe
                            segments, _ = pipe.transcribe(  # type: ignore[attr-defined]
                                src_audio, batch_size=max(2, int(batch_size)), **transcribe_kwargs
                            )
                        except Exception as b_exc:
                            log_info(f"      [ASR] BatchedInferencePipeline 回退单流转写: {b_exc}")
                            tag = f"{dev.upper()} {ctype}"
                            segments = None

                    if segments is None:
                        segments, _ = model.transcribe(src_audio, **transcribe_kwargs)  # type: ignore[attr-defined]

                    cues: List[SubtitleCue] = []
                    next_prog_pct = 20
                    for s in segments:
                        cues.extend(
                            _split_long_asr_segment(
                                s,
                                time_offset=time_offset,
                                max_time=max_time,
                                low_conf_thresh=low_conf_thresh,
                            )
                        )
                        if dev == "cpu" and audio_dur >= 20.0:
                            cur_pos = float(getattr(s, "end", 0.0) or 0.0)
                            pct = int(min(100.0, (cur_pos / max(1.0, audio_dur)) * 100.0))
                            if pct >= next_prog_pct:
                                log_info(
                                    f"      [ASR] CPU 转写进度 {pct}% "
                                    f"({format_timestamp(cur_pos, False)}/{format_timestamp(audio_dur, False)}) ..."
                                )
                                next_prog_pct = ((pct // 20) + 1) * 20
                    if cues:
                        return merge_duplicate_cues(cues), f"本地语音转写 (faster-whisper/{cur_model}, {tag})"
                    return [], ""
                except Exception as exc:
                    _FASTER_WHISPER_CACHE.pop((cur_model, f"{dev}:{ctype}"), None)
                    _FASTER_WHISPER_BATCHED_CACHE.pop((cur_model, f"{dev}:{ctype}"), None)
                    if dev == "cuda":
                        log_info(f"      [ASR] CUDA 执行失败，自动回退 CPU int8: {exc}")
                        continue
                    log_info(f"      [ASR] faster-whisper ({cur_model}) 执行跳过: {exc}")

    if importlib.util.find_spec("whisper"):
        try:
            import whisper  # type: ignore
            w_dev = "cuda" if device == "cuda" else None
            log_info("      [ASR] 调用 openai-whisper (base) 转写音轨 ...")
            model = whisper.load_model("base", device=w_dev) if w_dev else whisper.load_model("base")
            res = model.transcribe(str(wav_path), language=lang if lang != "auto" else None)
            cues = [
                SubtitleCue(
                    start=time_offset + float(s["start"]),
                    end=min(time_offset + float(s["end"]), max_time),
                    text=str(s["text"]).strip(),
                )
                for s in (res.get("segments") or [])
                if str(s.get("text", "")).strip() and (time_offset + float(s["start"])) < max_time
            ]
            if cues:
                return merge_duplicate_cues(cues), "本地语音转写 (openai-whisper)"
        except Exception as exc:
            log_info(f"      [ASR] whisper 执行跳过: {exc}")

    if importlib.util.find_spec("funasr_onnx"):
        try:
            from funasr_onnx import SenseVoiceSmall  # type: ignore
            log_info("      [ASR] 调用 SenseVoiceSmall (funasr-onnx) 转写音轨 ...")
            model = SenseVoiceSmall("iic/SenseVoiceSmall", quantize=True)
            res = model(str(wav_path), language="auto")
            text = re.sub(r"<\|[^|]+\|>", "", " ".join(map(str, res))).strip()
            if text:
                return [SubtitleCue(start=time_offset, end=max_time, text=text)], "本地语音转写 (SenseVoice ONNX)"
        except Exception as exc:
            log_info(f"      [ASR] funasr-onnx 执行跳过: {exc}")

    return [], ""
