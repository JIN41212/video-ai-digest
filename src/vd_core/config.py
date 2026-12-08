# <VD_DEV_HEADER_START>
# -*- coding: utf-8 -*-
"""vd_core.config — 全局常量、场景预设、打分权重与数据类

由 `build_single_file.py` 拼装至顶层单文件 `video_digest.py`。
"""
from __future__ import annotations
# <VD_DEV_HEADER_END>

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv"}

# 运行日志函数（--json 模式下自动输出到 stderr，保证 stdout 是纯净 JSON）
_LOG_TO_STDERR = False


def log_info(msg: str) -> None:
    stream = sys.stderr if _LOG_TO_STDERR else sys.stdout
    print(msg, file=stream)


# ============================================================================
# 场景预设配置
# ============================================================================

@dataclasses.dataclass
class PresetConfig:
    name: str
    label: str
    sample_fps: float
    max_images: int
    grid_spec: str
    auto_subtitle_band: bool
    default_sub_band: Tuple[float, float]
    extract_top_title: bool
    top_title_band: Tuple[float, float]
    global_dedup: bool
    dedup_threshold: float
    scene_cut_threshold: float
    abs_motion_floor: float
    min_burst_duration: float
    min_roi_ratio: float
    subtitle_guided: bool
    trim_platform_outro: bool = True
    min_grid_span: float = 1.6
    min_gap_to_fill: float = 2.4
    audio_guided: bool = True
    allow_grids: bool = True


PRESETS: Dict[str, PresetConfig] = {
    "chat": PresetConfig(
        name="chat",
        label="AI 群聊/养成极速低费模式（1~3 张高密度漫画分镜图 + 零人设污染剧本，适配中转站限图数与秒回群聊）",
        sample_fps=6.0,
        max_images=2,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.58, 0.90),
        extract_top_title=True,
        top_title_band=(0.04, 0.22),
        global_dedup=True,
        dedup_threshold=0.14,
        scene_cut_threshold=0.32,
        abs_motion_floor=0.024,
        min_burst_duration=0.40,
        min_roi_ratio=0.005,
        subtitle_guided=True,
        trim_platform_outro=True,
        min_grid_span=1.2,
        min_gap_to_fill=2.5,
        audio_guided=True,
        allow_grids=True,
    ),
    "short": PresetConfig(
        name="short",
        label="短视频模式（抖音/小红书/B站：高采样、竖屏适配、去片尾、自动字幕带、顶部标题、声画联动、全局去重）",
        sample_fps=12.0,
        max_images=6,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.56, 0.87),
        extract_top_title=True,
        top_title_band=(0.04, 0.22),
        global_dedup=True,
        dedup_threshold=0.14,
        scene_cut_threshold=0.32,
        abs_motion_floor=0.022,
        min_burst_duration=0.35,
        min_roi_ratio=0.004,
        subtitle_guided=True,
        trim_platform_outro=True,
        min_grid_span=1.6,
        min_gap_to_fill=2.2,
        audio_guided=True,
    ),
    "vlog": PresetConfig(
        name="vlog",
        label="随手拍 Vlog 模式（混合抗抖、声画联动、均衡采样、保留生活细节）",
        sample_fps=8.0,
        max_images=8,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.74, 0.96),
        extract_top_title=False,
        top_title_band=(0.04, 0.20),
        global_dedup=True,
        dedup_threshold=0.11,
        scene_cut_threshold=0.35,
        abs_motion_floor=0.026,
        min_burst_duration=0.45,
        min_roi_ratio=0.005,
        subtitle_guided=True,
        trim_platform_outro=True,
        min_grid_span=1.8,
        min_gap_to_fill=3.5,
        audio_guided=True,
    ),
    "long": PresetConfig(
        name="long",
        label="长视频模式（低采样+快速Seek提速、强去重、适合测评/教程/会议）",
        sample_fps=3.0,
        max_images=12,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.74, 0.96),
        extract_top_title=False,
        top_title_band=(0.04, 0.18),
        global_dedup=True,
        dedup_threshold=0.15,
        scene_cut_threshold=0.32,
        abs_motion_floor=0.028,
        min_burst_duration=0.80,
        min_roi_ratio=0.005,
        subtitle_guided=True,
        trim_platform_outro=False,
        min_grid_span=2.4,
        min_gap_to_fill=12.0,
        audio_guided=True,
        allow_grids=True,
    ),
    "slides": PresetConfig(
        name="slides",
        label="PPT/网课/会议翻页模式（关闭动作拼图，按画面与版面翻页去重，每页保留 1 张高清单帧 + 同期字幕）",
        sample_fps=1.2,
        max_images=12,
        grid_spec="auto",
        auto_subtitle_band=True,
        default_sub_band=(0.82, 0.99),
        extract_top_title=False,
        top_title_band=(0.02, 0.16),
        global_dedup=True,
        dedup_threshold=0.06,
        scene_cut_threshold=0.18,
        abs_motion_floor=0.05,
        min_burst_duration=2.0,
        min_roi_ratio=0.01,
        subtitle_guided=True,
        trim_platform_outro=False,
        min_grid_span=3.0,
        min_gap_to_fill=28.0,
        audio_guided=False,
        allow_grids=False,
    ),
}

PLATFORM_NOISE_PATTERNS = (
    r"抖音搜索", r"来抖音", r"发现更多创作者", r"记录美好生活", r"抖音号", r"douyin",
    r"快手号", r"快手搜索", r"小红书号", r"小红书搜索", r"视频号", r"微信搜索",
    r"bilibili", r"哔哩哔哩", r"一键三连", r"剪映", r"capcut", r"tiktok",
    r"^(?:抖音|快手|小红书|微信|微博|b站|西瓜视频|好看视频|腾讯视频|爱奇艺|优酷|kuaishou)$",
    r"^\d{1,2}:\d{2}(?::\d{2})?$",
    r"^\d{5,}$",
    r"^(?:5g|4g|3g|wifi|hd|uhd|4k|hdr|raw|live|pro|let|0\.5x|1x|2x|3x|5x|\d{1,3}%)$",
)

HIGHLIGHT_KEYWORDS = (
    "注意看", "看这个", "快看", "仔细看", "重点", "关键", "结果", "突然", "居然",
    "竟然", "没想到", "反转", "离谱", "变化", "变色", "对比", "区别", "隐藏",
    "秘诀", "教程", "第一步", "第二步", "第三步", "最后", "总结", "避坑", "揭晓",
    "真假", "测评", "打开", "展示", "特写", "看一眼", "吓", "绝了", "推荐",
    "look", "watch", "suddenly", "result", "compare", "secret", "warning", "finally",
)

QUERY_STOPWORDS = {
    "这个", "那个", "视频", "里面", "请问", "帮我", "看看", "一下", "什么", "怎么",
    "如何", "怎样", "哪些", "具体", "详细", "画面", "出现", "以及", "还是", "是不是",
    "是什么", "有什么", "为什么", "表达", "讲了", "说了", "意思", "内容", "主要",
    "有没有", "是否", "可以", "哪里", "哪个", "多少", "时候", "觉得", "分析", "总结",
    "the", "this", "that", "video", "what", "when", "where", "how", "why", "does",
    "is", "are", "was", "were", "in", "on", "of", "to", "for", "and", "or", "with", "about",
}

# 可解释重点打分器（0~100 分）各维度默认权重表（运行时按是否提供 --query 自动归一化）
SCORE_WEIGHT_KEYS: Tuple[str, ...] = ("visual", "motion", "audio", "subtitle", "tags", "query")

SCORE_WEIGHT_PRESETS: Dict[str, Dict[str, float]] = {
    "balanced": {"visual": 0.24, "motion": 0.22, "audio": 0.14, "subtitle": 0.18, "tags": 0.12, "query": 0.10},
    "chat":     {"visual": 0.26, "motion": 0.24, "audio": 0.12, "subtitle": 0.16, "tags": 0.14, "query": 0.08},
    "short":    {"visual": 0.22, "motion": 0.26, "audio": 0.15, "subtitle": 0.15, "tags": 0.14, "query": 0.08},
    "vlog":     {"visual": 0.24, "motion": 0.22, "audio": 0.14, "subtitle": 0.18, "tags": 0.12, "query": 0.10},
    "long":     {"visual": 0.22, "motion": 0.14, "audio": 0.12, "subtitle": 0.24, "tags": 0.16, "query": 0.12},
    "slides":   {"visual": 0.34, "motion": 0.06, "audio": 0.04, "subtitle": 0.28, "tags": 0.18, "query": 0.10},
    "food":     {"visual": 0.24, "motion": 0.18, "audio": 0.12, "subtitle": 0.16, "tags": 0.22, "query": 0.08},
    "action":   {"visual": 0.18, "motion": 0.38, "audio": 0.16, "subtitle": 0.10, "tags": 0.10, "query": 0.08},
    "talk":     {"visual": 0.18, "motion": 0.08, "audio": 0.16, "subtitle": 0.34, "tags": 0.14, "query": 0.10},
}

SCORE_WEIGHT_LABELS_ZH: Dict[str, str] = {
    "visual": "视觉换景",
    "motion": "动作幅度",
    "audio": "音频爆发",
    "subtitle": "字幕信息",
    "tags": "画面花字",
    "query": "提问相关",
}


# ============================================================================
# 数据结构
# ============================================================================

@dataclasses.dataclass
class FrameMetric:
    frame_idx: int
    timestamp: float
    hist: np.ndarray
    hist_diff: float
    local_motion: float
    sharpness: float
    is_blur: bool = False
    is_soft_cut: bool = False
    motion_bbox: Optional[Tuple[float, float, float, float]] = None
    motion_area_ratio: float = 0.0
    sub_edge_map: Optional[np.ndarray] = None
    small_gray: Optional[np.ndarray] = None
    small_bgr: Optional[np.ndarray] = None
    thumb_gray: Optional[np.ndarray] = None
    mean_gray: float = 128.0
    std_gray: float = 40.0
    dark_ratio: float = 0.0
    white_ratio: float = 0.0
    sub_ink_ratio: float = 0.0
    sub_edge_diff: float = 0.0
    query_sim: float = 0.0
    dwell_change: float = 0.0       # 帧间阶跃驻留变化（检测 UI 弹窗/新物体出现后停留）
    exposure_score: float = 0.8     # 曝光均衡度 (0~1)
    color_score: float = 0.5        # 色彩饱和与对比度 (0~1)
    composition_score: float = 0.5  # 中心/三分法梯度构图分 (0~1)
    quality_score: float = 0.5      # 静态画质综合分 (0~1，不含池内相对锐度)


@dataclasses.dataclass
class AudioPeak:
    timestamp: float
    rms: float
    onset: float
    label: str = "音量突增"


@dataclasses.dataclass
class AudioAnalysis:
    has_audio: bool = False
    backend: str = ""
    duration: float = 0.0
    mean_rms: float = 0.0
    active_ratio: float = 0.0
    times: List[float] = dataclasses.field(default_factory=list)
    rms_norm: List[float] = dataclasses.field(default_factory=list)
    peaks: List[AudioPeak] = dataclasses.field(default_factory=list)
    silence_gaps: List[Tuple[float, float]] = dataclasses.field(default_factory=list)
    saved_wav: str = ""


@dataclasses.dataclass
class ChapterInfo:
    chapter_id: int
    start_sec: float
    end_sec: float
    rep_frame_idx: int
    rep_timestamp: float
    cuts_count: int = 0
    audio_peaks_count: int = 0
    subtitle_count: int = 0
    summary_text: str = ""
    keywords: List[str] = dataclasses.field(default_factory=list)
    query_hits: List[str] = dataclasses.field(default_factory=list)
    sheet_filename: str = ""
    cell_index: int = 0


@dataclasses.dataclass
class SubtitleCue:
    start: float
    end: float
    text: str
    is_highlight: bool = False
    matched_keywords: List[str] = dataclasses.field(default_factory=list)
    query_hits: List[str] = dataclasses.field(default_factory=list)
    low_conf_words: List[Tuple[str, float, float, float]] = dataclasses.field(default_factory=list)
    raw_text: str = ""
    corrected_from: List[str] = dataclasses.field(default_factory=list)
    bm25_score: float = 0.0


@dataclasses.dataclass
class VisualTag:
    """非底部画面花字 / 标题 / 价格牌 / 菜名等视觉文字锚点。"""
    timestamp: float
    frame_idx: int
    text: str
    conf: float = 0.0
    bbox_norm: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    region: str = "middle"          # "top" | "middle" | "overlay"
    query_hits: List[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class DigestItem:
    kind: str                 # "keyframe" | "grid" | "revisit"
    start_time: float
    end_time: float
    frame_indices: List[int]
    timestamps: List[float]
    image_filename: str = ""
    description: str = ""
    grid_rows: int = 0
    grid_cols: int = 0
    roi_boxes: Optional[List[Optional[Tuple[float, float, float, float]]]] = None
    revisit_ref: str = ""
    trigger_reason: str = ""
    anchor_hist: Optional[np.ndarray] = None
    priority_score: float = 1.0
    high_detail: bool = False
    score_100: float = 0.0
    score_breakdown: Dict[str, float] = dataclasses.field(default_factory=dict)
    frame_quality: float = 0.0
    mmr_diversity: float = 1.0
