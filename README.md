# Video-AI-Digest v5.0：纯本地确定性视频取证与分层检索引擎

无需上传完整原视频，用纯本地预处理将任意长度视频浓缩为 **Tile-Aware 瓦片对齐的高清重点单帧（`keyframe`）+ 时序动作拼图（`grid`）+ 无顶栏分镜/章节总览接触表 + 非底部画面花字轨（`visual_tags`）+ 音频能量/静音停顿 + 声画交叉纠偏协同字幕**，适配任意支持识图的多模态大模型（Gemini / GPT / Claude / Qwen-VL / DeepSeek+VLM 等），支持 **`index → --range → --zoom` 三层按需下钻闭环**。

> **快速安装（Python 3.10+）**：
> ```bash
> pip install opencv-python numpy pillow
> # 推荐：解锁 PyAV 真实 PTS 高速解码与本地 GPU 批处理 ASR
> pip install faster-whisper
> # 推荐：解锁零落盘内存 OCR、非底部花字轨与声画交叉纠偏
> pip install rapidocr_onnxruntime
> # 如需 --comparison-chart 或 --debug-plot 绘图：
> pip install matplotlib
> ```
> 可选封装为 Antigravity 全局本地 Skill（`~/.gemini/config/skills/video-ai-digest/`）。

---

## 一、v5.0 架构与核心升级

- **模块化源码 + 单文件分发双形态**：核心代码按职责拆分为 `src/vd_core/` 下 7 个子模块（`config` / `env_utils` / `audio_asr` / `video_scan` / `subtitles_ocr` / `planner_render` / `report_cli`），通过 `python build_single_file.py --sync-skill` 一键拼装为零门槛单文件 `video_digest.py` 并同步至本地 Skill 目录。
- **PyAV 真实 `PTS` 高速流式解码器（`--decoder auto|pyav|opencv`）**：常规扫描启用 `skip_frame="NONREF"` 跳过非参考 B 帧，超长视频 `index` 模式自动启用 `skip_frame="NONKEY"` 仅解 I 帧 + libswscale C 层直出降采样（大 GOP 自动回退 `NONREF`），22 分钟 382 MB 实拍视频视觉扫描提速 **6×+**，同时以真实 `frame.pts * time_base` 根治手机/录屏 VFR 音画漂移。
- **CV 防盲区增强 & 综合画质挑帧**：
  - 统一流式/非流式后处理逻辑；新增 **帧间阶跃驻留差分 (`dwell_change`)**，解决三帧差分 `minimum` 对 UI 弹窗/新道具出现后停留失明的盲区；`slides` 模式下关闭防抖对齐防上下滚动被抵消。
  - 新增 **局部相对 + 全局防坍塌双阈值模糊检测**，解决运动相机持续甩头 `>=1.5s` 时 `loc_p75` 坍塌导致糊帧逃逸。
  - 升级代表帧挑帧器：结合池内相对锐度 + **曝光均衡 + 三分法构图聚焦 + 色彩丰富度**（`0~100` 画质分），锐度接近时优先选曝光正常、构图端正的实拍帧。
- **非底部画面花字轨 (`visual_tags`) + 声画交叉纠偏 + 双轨声韵 BM25**：
  - 扫描期平滑动态驻留 4~18 帧 `640px` 稀疏锚点（零额外 Seek / 零写盘），抽出**非底部花字**（菜名、价格牌、标题）并自动抑制静态角落台标，提炼专属视觉热词表。
  - GPU 端自动启用 `faster-whisper` **`BatchedInferencePipeline(batch_size=12)`**，注入视觉 `hotwords` + `initial_prompt`，关闭 `condition_on_previous_text` 防滚雪球，采集词级低置信度词；`--asr-model auto` 在 GPU `>=6GB` 时优先复用已缓存 `large-v3-turbo`（未缓存时平滑复用已缓存 `small` 避免离线阻塞）。
  - 对低置信度词做 `<=12` 帧高清局部微回查，联合零依赖 **GB2312 397 音节拼音 + 模糊声韵骨架**（合并平翘舌/前后鼻音/`n/l`/`f/h`）做宁缺毋滥的同音/近音纠偏（如 `刺身→赤身`、`大脸→大连`、`蒸饱→真鲍`），保留完整 `raw_text` 与 `asr_corrections` 审计日志。
  - `--query` 升级为 **15 秒滑窗双轨（字幕 + 花字）声韵 BM25 检索**，支持搜“刺身”近音命中“赤身”，也能直接搜中“只拍不说”的价格牌/菜名花字。
- **可解释 `0~100` 重点打分器（`--weights`）+ MMR 去重选帧（`--mmr-lambda`）**：
  - 每张主图均输出透明 `0~100` 评分卡与 6 维拆解（视觉换景 / 动作幅度 / 音频爆发 / 字幕信息 / 画面花字 / 提问相关），支持 8 套场景权重预设（`balanced`/`short`/`vlog`/`long`/`slides`/`food`/`action`/`talk`）或自定义 `motion=0.4,tags=0.3`。
  - 候选帧超预算时启用 **MMR（最大边际相关性）× 时间覆盖度** 联合选帧，压制视觉重复的同场景/同菜品镜头，优先保留真正的新画面。
- **Tile-Aware 黄金瓦片画布 + 5 口径 Token 节省估算**：
  - 严格 `math.floor` 锁入 `768 / 1536px` 边界，无独立装饰顶栏与空尾行；支持 `--token-budget`、`--zoom-crop x1,y1,x2,y2`、`index` 字幕 `>120` 条自动折叠、`--comparison-chart` 5 口径对比图（Gemini 单图 / Gemini 768 瓦片 / OpenAI High-512 / Claude Vision / Qwen 28×28）。

---

## 二、场景预设（`--preset`）与输出模式（`--mode`）

| 预设 | 适用场景 | 核心策略 |
| :--- | :--- | :--- |
| `auto`（默认） | 自动识别 | 按有效处理时长（含 `--range` 区间）动态选择预设与平滑采样率 |
| `short` | 抖音 / 小红书 / 微信 / B站短视频 | 基准 `12 FPS`、竖屏 `2×4`/`2×3`、自动裁片尾、自适应扩容预算（`6→10` 张）+ MMR 选帧 |
| `vlog` | 手机随手拍 / 美食探店 / 生活记录 | 基准 `8 FPS`、混合防抖 + 软转场检测 + 声画联动 |
| `long` | 测评 / 教程 / 会议长视频 | 对数平滑低采样 + `PyAV` 流式低内存、强去重 |
| `slides` | PPT / 网课 / 会议录屏 | 关闭动作拼图与防抖对齐，按直方图 + 驻留差分/局部像素差抓同模板文字翻页 |

| 输出模式 | 说明 |
| :--- | :--- |
| `auto`（默认） | 结合有效时长与信息密度平滑决策；长且信息密集自动先出 `index`，局部 `--range` 与 `slides` 默认走 `digest` |
| `digest` | 精读浓缩模式（`keyframe` + `grid` + 分镜总览接触表 + 透明 `0~100` 评分卡） |
| `index` | 长视频章节总览模式（`chapters.json` + `overview.md` + `4×4` 章节接触表 + 花字轨 + 下钻命令） |

---

## 三、常用命令

```powershell
# 1. 环境与 GPU 加速自检（含 CUDA 显存探测）
python video_digest.py --check-env

# 2. 自适应处理任意视频（短视频出 digest，长视频自动出 index 章节总览）
python video_digest.py "你的视频.mp4" --preset auto --json

# 3. 美食探店 / 运动 / 口播场景权重 + MMR 多样性调节
python video_digest.py "探店.mp4" --weights food --mmr-lambda 0.60
python video_digest.py "测评.mp4" --weights "motion=0.35,subtitle=0.35,tags=0.30"

# 4. 长视频章节索引 + 复用字幕秒级下钻 + 光学裁剪放大 + 5 口径对比图
python video_digest.py "长视频.mp4" --mode index --comparison-chart -o output\long_idx
python video_digest.py "长视频.mp4" --range 12:30 15:00 --mode digest --reuse-subtitles output\long_idx -o output\long_ch5
python video_digest.py "长视频.mp4" --zoom 13:12.5 13:16.0 --zoom-frames 4 --zoom-crop 0.05,0.68,0.95,0.99 -o output\long_ch5

# 5. 双轨声韵 BM25 定向检索（支持同音/近音命中与纯画面花字命中）
python video_digest.py "开海vlog.mp4" --mode index --query "刺身和海鲜大包子"

# 6. 指定 ASR 模型（默认 auto；有 >=6GB GPU 可首次下载 large-v3-turbo）
python video_digest.py "口播.mp4" --asr prefer --asr-model large-v3-turbo --device auto

# 7. Token 预算上限 / 诊断曲线 / 关闭花字轨或纠偏 / 切换解码器
python video_digest.py "短视频.mp4" --token-budget 2064 --debug-plot
python video_digest.py "视频.mp4" --no-visual-tags --no-cross-correct --decoder opencv

# 8. 开发者：修改 src/vd_core/*.py 后重新构建单文件并校验同步 + 跑 52 项测试
python build_single_file.py --sync-skill
python build_single_file.py --check
python -m unittest test_video_digest.py -v
```

---

## 四、可选进阶依赖

| 组件 | 安装命令 | 效果 |
| :--- | :--- | :--- |
| `rapidocr_onnxruntime` | `pip install rapidocr_onnxruntime` | 零落盘硬字幕 OCR + 非底部花字轨 + 低置信度词微回查 |
| `faster-whisper`（含 `av`） | `pip install faster-whisper` | `PyAV` 真实 PTS 高速解码 + Silero VAD + GPU 批处理 ASR |
| `nvidia-cublas-cu12` / `cudnn` | `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` | 解锁 NVIDIA GPU CUDA `float16` 批处理转写 |
| `pypinyin` | `pip install pypinyin` | 可选扩展拼音库（未装时自动使用内置零依赖 GB2312 397 音节表） |
| `ffmpeg` | `winget install Gyan.FFmpeg` | 内封软字幕流抽取 + 高速区间音轨解码 |
| `yt-dlp` | `pip install yt-dlp` | 直接输入网页链接并优先复用官方字幕 |
