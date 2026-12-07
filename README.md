# Video-AI-Digest v4.1：轻量 VideoAgent 视频浓缩与长视频分层索引工具

无需上传完整原视频，用纯本地预处理将任意长度视频浓缩为 **高清重点单帧（`keyframe`）+ 黄金比例时序动作拼图（`grid`）+ 分镜/章节总览接触表 + 音频能量/静音停顿 + OCR/ASR 协同字幕**，节省 **85%~98%** 上下文，适配任意支持识图的多模态大模型（Gemini / GPT / Claude / Qwen-VL 等）。

已同步封装为 **Antigravity 全局本地 Skill**：`C:\Users\qianj\.gemini\config\skills\video-ai-digest\SKILL.md`，支持 **`index → --range → --zoom` 三层按需下钻闭环**。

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

## 二、核心能力（v4.1）

1. **平滑连续动态策略（拒绝 10 分钟一刀切）**：采样 FPS、跳跃 Seek 切换、OCR 窗口预算（`45→180` 窗）、音频提取超时、音频波峰上限与章节数（`4→24` 章）均按有效处理时长连续平滑缩放；下钻 `--range` 局部区间时自动恢复高采样率。
2. **统一流式低内存扫描**：采样帧数超过阈值自动无缝切入滑窗流式路径，仅保留 `64×36` 紧凑灰度缩略图（~2.3 KB/帧）与标量特征，1~2 小时视频内存稳定在 `< 50 MB`；运动红框加入中心偏置权重降低边缘干扰。
3. **GPU 自动加速（`--device auto|cuda|cpu`）**：Windows 下自动注册 `nvidia/*/bin`（cuBLAS / cuDNN / NVRTC）DLL；`faster-whisper` 优先命中本地缓存秒开，有可用 CUDA 时自动使用 `float16` 加速（如 RTX 5070 Ti），异常平滑回退 `CPU int8`；`RapidOCR` 自动适配 CUDA/DirectML Provider。
4. **流式分块音频 + VAD 静音停顿**：按 60 秒分块流式计算 0.1s RMS/Onset 包络（3 小时 WAV 内存 `< 4 MB`）并检出 `>= 0.7s` 静音停顿供章节对齐；支持 `--range` 精准截取局部音轨。
5. **四路字幕 + 高频常驻边缘词块抑制 + OCR/ASR 协同互补**：
   - 外挂字幕（`.srt/.vtt/.ass`）→ 内封软字幕（`ffmpeg`）→ 硬字幕 OCR（`RapidOCR` / Windows 原生 OCR，含白/亮黄/亮青描边与纯白底细描边专用增强）→ 本地 ASR（`faster-whisper` / `openai-whisper` / `funasr-onnx`）。
   - 不硬编码死切水印坐标，而是通过跨时间窗统计自动抑制左右边缘高频常驻词块（含稳定 OCR 误识变体）。
   - `--asr auto` 下高发声视频若硬字幕 OCR 覆盖残缺，自动运行本地 ASR 补全完整口播，并保留画面 OCR 原文作为专有名词纠偏参考；`--asr prefer` 可在长口播视频中直出语音转写。
6. **跨窗口场景突变切章 & 快剪总览接触表 & 三层按需下钻**：
   - 长视频 `index` 模式基于前缀和 `O(N)` 滑窗色温/缩略图阶跃（`macro_scene_shift`）区分同店内部快切与跨场景换场，惩罚句内切割，代表帧自动避开片尾歌单/暗底文字屏。
   - 转场 `>= 14` 或有效时长 `>= 120s` 时自动附加 `00_contact_sheet.jpg`（`--no-contact-sheet` 可关闭）；`--range` 与 `--zoom` 均支持秒数、`MM:SS` 与 `HH:MM:SS`，并支持 `--reuse-subtitles` 直接复用首层字幕免重跑 ASR。
7. **多口径 VLM Token 节省统计 & 优化对比图**：每次运行自动在 JSON / Markdown 中输出 3 种主流计费口径（Gemini 单图 `258` / `768×768` 瓦片 / `28×28` 像素块）与体积/帧数/像素对比；加 `--comparison-chart` 自动输出 4 面板高清图 `optimization_comparison.png`。

---

## 三、常用命令

```powershell
# 1. 环境与 GPU 加速自检
python video_digest.py --check-env

# 2. 自适应处理任意视频（短视频出 digest，长视频自动出 index 章节总览）
python video_digest.py "你的视频.mp4" --preset auto --json

# 3. PPT / 网课 / 会议翻页去重
python video_digest.py "网课录屏.mp4" --preset slides

# 4. 强制生成长视频章节索引 + 复用字幕秒级下钻局部区间 + 局部放大 + 生成优化对比图
python video_digest.py "长视频.mp4" --mode index --comparison-chart -o output\long_idx
python video_digest.py "长视频.mp4" --range 12:30 15:00 --mode digest --reuse-subtitles output\long_idx -o output\long_ch5
python video_digest.py "长视频.mp4" --zoom 13:12.5 13:16.0 --zoom-frames 8 -o output\long_ch5

# 5. 指定 ASR 策略 / 模型尺寸 / 设备
python video_digest.py "口播.mp4" --asr prefer --asr-model small --device auto

# 6. 带具体问题定向抽帧 / 批量目录处理
python video_digest.py "测评.mp4" --query "防伪备案号和喷头水雾细节"
python video_digest.py "D:\Videos\clips" -o output\batch_clips

# 7. 运行 41 项自动化回归测试套件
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
| `open_clip` | `pip install open_clip_torch` | `--query` 启用 CLIP 视觉语义定向抽帧 |
