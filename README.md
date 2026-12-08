# Video-AI-Digest v4.2：纯本地确定性视频取证与分层检索引擎

无需上传完整原视频，用纯本地预处理将任意长度视频浓缩为 **Tile-Aware 瓦片对齐的高清重点单帧（`keyframe`）+ 时序动作拼图（`grid`）+ 无顶栏分镜/章节总览接触表 + 音频能量/静音停顿 + 零落盘内存 OCR / VAD 门控 GPU ASR 协同字幕**，适配任意支持识图的多模态大模型（Gemini / GPT / Claude / Qwen-VL / DeepSeek+VLM 等），支持 **`index → --range → --zoom` 三层按需下钻闭环**。

> **快速安装（Python 3.10+）**：
> ```bash
> pip install opencv-python numpy pillow
> # 如需 --comparison-chart 或 --debug-plot 绘图：
> pip install matplotlib
> ```
> 可选封装为 Antigravity 全局本地 Skill（`~/.gemini/config/skills/video-ai-digest/`）。

---

## 一、场景预设（`--preset`）与输出模式（`--mode`）

| 预设 | 适用场景 | 核心策略 |
| :--- | :--- | :--- |
| `auto`（默认） | 自动识别 | 按有效处理时长（含 `--range` 区间）动态选择预设与平滑采样率 |
| `short` | 抖音 / 小红书 / 微信 / B站短视频 | 基准 `12 FPS`、竖屏 `2×4`/`2×3`、自动裁片尾、自适应扩容预算（`6→10` 张）+ 覆盖度分散选帧 |
| `vlog` | 手机随手拍 / 宠物 / 生活记录 | 基准 `8 FPS`、混合防抖（抗平移/旋转/推拉）+ 软转场检测 + 声画联动 |
| `long` | 测评 / 教程 / 会议长视频 | 对数平滑低采样 + 流式低内存 + 自动跳跃 Seek、强去重 |
| `slides` | PPT / 网课 / 会议录屏 | 关闭动作拼图，基于直方图 + 缩略图局部像素差识别同模板文字翻页，每页保留 1 张高清单帧 |

| 输出模式 | 说明 |
| :--- | :--- |
| `auto`（默认） | 结合有效时长与信息密度（切镜数、字幕量）平滑决策；长且信息密集自动先出 `index`，局部 `--range` 与 `slides` 默认走 `digest` |
| `digest` | 精读浓缩模式（`keyframe` + `grid` + 快剪/中长视频自动附加 `00_contact_sheet.jpg`） |
| `index` | 长视频章节总览模式（输出 `chapters.json` + `overview.md` + 1~2 张 `4×4` 章节接触表 + 完整字幕骨架与下钻命令） |

---

## 二、核心能力（v4.2）

1. **平滑连续动态策略（拒绝 10 分钟一刀切）**：采样 FPS、跳跃 Seek 切换、OCR 窗口预算（`45→180` 窗）、音频提取超时、音频波峰上限与章节数（`4→24` 章）均按有效处理时长连续平滑缩放；下钻 `--range` 局部区间时自动恢复高采样率。
2. **统一流式低内存扫描 & 增强 CV 特征**：采样帧数超过阈值自动无缝切入滑窗流式路径，仅保留 `64×36` 紧凑灰度缩略图（~2.3 KB/帧）与标量特征，1~2 小时视频内存 `< 50 MB`；分块 HSV 直方图融合 **亮度 `V` 通道（25% 能量）** 避免黑白/灰底 UI 失明；跨镜头全局去重统一校验 `local_visual_diff`，避免同背景切回误杀新道具/板书。
3. **Tile-Aware 视觉编码 & `--token-budget`**：使用 `math.floor` 反向求解器将画布严格锁入 **`768 / 1536px`** 黄金瓦片边界（同时对齐 Gemini `2×768`、OpenAI `3×512` 与 Claude `<=1568`），移除独立装饰顶栏与拼图全空尾行；普通定场单帧紧凑为 `768px`（1 瓦片），文字卡/高亮/PPT 自动保留 `1536×768`（2 瓦片）；支持 `--token-budget` 按性价比自动降档与裁剪。
4. **GPU 自动加速 & 前置 Silero VAD 门控（`--device auto|cuda|cpu`）**：Windows 下自动注册 `nvidia/*/bin`（cuBLAS / cuDNN / NVRTC）DLL；`faster-whisper` 优先命中本地缓存秒开并关闭 `condition_on_previous_text` 防长视频错字滚雪球，异常平滑回退 `CPU int8`；调用 ASR 前先用轻量 Silero VAD（不可用时回退频带 VAD）拦截纯 BGM/环境音，免除无效冷启动。
5. **零落盘内存 OCR 管道 + 水印自适应抑制**：
   - 外挂字幕（`.srt/.vtt/.ass`）→ 内封软字幕（`ffmpeg`）→ 硬字幕 OCR（`RapidOCR` 内存 `ndarray` 直喂，无临时 PNG 落盘；无 RapidOCR 时惰性回退 Windows 原生 OCR）→ 本地 ASR（`faster-whisper` / `openai-whisper` / `funasr-onnx`）。
   - 双边缘笔画配对字幕带探测 + 硬切联合切窗 + 无条件首轮微探针短路 + DBNet 纵横比留白适配（`<=720px` 宽、纵横比 `<=2.65:1`）+ `rec_score` 置信度加权。
   - 不硬编码死切水印坐标，通过跨窗文本相似度 + **2D 极角空间 Box 聚类** 自动剔除边缘常驻水印与误识乱码。
6. **跨窗口场景突变切章 & 三层按需下钻**：
   - 长视频 `index` 模式基于前缀和 `O(N)` 滑窗色温/缩略图阶跃区分同店快切与换场，惩罚句内切割，代表帧避开片尾暗底歌单屏；`>120` 条字幕默认折叠内联（全量留存 `subtitles.srt`，加 `--inline-all-subs` 可展开）。
   - `<180s` 且已有 `>=8` 张主图的 `--range` 区间自动跳过冗余接触表；`--reuse-subtitles` 直接复用首层字幕免重跑 ASR；`--zoom` 新增 **`--zoom-crop x1,y1,x2,y2`** 局部光学放大镜。
7. **5 口径 VLM Token 节省统计 & 可选对比图**：每次运行自动在 JSON / Markdown 中输出 **Gemini 单图 `258` / Gemini `768` 瓦片 / OpenAI High-`512` / Claude Vision / Qwen `28×28` 块** 5 种口径与实测体积/帧数/像素对比；加 `--comparison-chart` 输出 4 面板 `optimization_comparison.png`；`motion_curve.png` 默认关闭（加 `--debug-plot` 按需生成，省去 `~1.2s` matplotlib 冷启动）。

---

## 三、常用命令

```powershell
# 1. 环境与 GPU 加速自检
python video_digest.py --check-env

# 2. 自适应处理任意视频（短视频出 digest，长视频自动出 index 章节总览）
python video_digest.py "你的视频.mp4" --preset auto --json

# 3. PPT / 网课 / 会议翻页去重
python video_digest.py "网课录屏.mp4" --preset slides

# 4. 强制生成长视频章节索引 + 复用字幕秒级下钻局部区间 + 光学裁剪放大 + 5 口径对比图
python video_digest.py "长视频.mp4" --mode index --comparison-chart -o output\long_idx
python video_digest.py "长视频.mp4" --range 12:30 15:00 --mode digest --reuse-subtitles output\long_idx -o output\long_ch5
python video_digest.py "长视频.mp4" --zoom 13:12.5 13:16.0 --zoom-frames 4 --zoom-crop 0.05,0.68,0.95,0.99 -o output\long_ch5

# 5. 设置视觉 Token 预算上限 / 按需输出声画诊断曲线 / 展开 index 全部字幕
python video_digest.py "短视频.mp4" --token-budget 2064 --debug-plot
python video_digest.py "长视频.mp4" --mode index --inline-all-subs

# 6. 指定 ASR 策略 / 模型尺寸 / 设备
python video_digest.py "口播.mp4" --asr prefer --asr-model small --device auto

# 7. 带具体问题定向抽帧 / 批量目录处理
python video_digest.py "测评.mp4" --query "防伪备案号和喷头水雾细节"
python video_digest.py "D:\Videos\clips" -o output\batch_clips

# 8. 运行 45 项自动化回归测试套件
python -m unittest test_video_digest.py -v
```

---

## 四、可选进阶依赖

| 组件 | 安装命令 | 效果 |
| :--- | :--- | :--- |
| `rapidocr_onnxruntime` | `pip install rapidocr_onnxruntime` | 复杂花字/描边硬字幕 OCR 准确率提升 + 词块坐标 |
| `faster-whisper`（含 `av`） | `pip install faster-whisper` | 本地离线高精度 ASR + PyAV 音视频解码 |
| `nvidia-cublas-cu12` / `cudnn` | `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` | 解锁 NVIDIA GPU CUDA `float16` 极速转写 |
| `ffmpeg` | `winget install Gyan.FFmpeg` | 内封软字幕流抽取 + 高速区间音轨解码 |
| `yt-dlp` | `pip install yt-dlp` | 直接输入网页链接并优先复用官方字幕 |
