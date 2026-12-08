---
name: video-ai-digest
description: Use this skill whenever the user asks to watch, react to, summarize, understand, fact-check, or locate specific moments/text/actions in a local video file (.mp4/.mov/.mkv/.avi/.webm), a video folder, or a video share link/text (Douyin/Bilibili/Xiaohongshu/YouTube). Compresses videos into 1-3 high-density comic storyboards (--preset chat, zero persona pollution) or hierarchical index -> --range -> --zoom drilldowns for long videos.
---

# Video-AI-Digest (v5.1)

用于让 AI 快速、省钱、准确地“看懂”本地视频或抖音/B站/小红书分享链接。

## 核心脚本位置

脚本位于本 Skill 目录下的 `scripts/video_digest.py`（从本 `SKILL.md` 所在目录相对定位，无需写死用户名路径）。

## 何时使用与 5 把核心快刀

1. **日常看视频 / 群聊接梗 / AI 伴侣互动（默认首选，极速 1~3 张图、零人设污染）**
   ```bash
   python scripts/video_digest.py "<视频路径或分享口令>" --preset chat --max-images 2 --json -o "<临时输出目录>"
   ```
   - 硬控输出 1~2 张图（全片剧情时序拼图 + 高光/反转特写帧）和极简干净剧本，绝不带报告腔或多余统计噪声。

2. **带着具体问题看视频（定向聚焦 + 自动搜台词/画面花字 + 同音近音命中）**
   ```bash
   python scripts/video_digest.py "<视频路径>" --query "<用户问题>" --json -o "<临时输出目录>"
   ```
   - 长视频（>6 分钟）会自动输出章节总览接触表；若问题明确命中，会自动顺带抽出 Top-1 聚焦拼图 `auto_drilldown_top1.jpg`。

3. **长视频局部精读下钻（复用已有字幕，秒级出高清帧）**
   ```bash
   python scripts/video_digest.py "<视频路径>" --range 03:45 06:15 --mode digest --reuse-subtitles "<首层输出目录>" --json -o "<下钻输出目录>"
   ```

4. **1~5 秒局部放大镜（看清微动作、报错码、角落价格牌小字）**
   ```bash
   python scripts/video_digest.py "<视频路径>" --zoom 00:08 00:11 --zoom-crop 0.1,0.75,0.9,0.99 --json -o "<输出目录>"
   ```

5. **PPT / 网课 / 会议录屏翻页模式**
   ```bash
   python scripts/video_digest.py "<视频路径>" --preset slides --json -o "<输出目录>"
   ```

## 执行与阅读纪律

- **绝不污染用户原始视频目录**：始终通过 `-o` 指定临时目录或工作区 `output/` 子目录。
- **遵循紧凑 JSON 句柄**：加 `--json` 后 stdout 仅输出 <30 行核心句柄；优先用 `read_file` 读取返回的 `prompt_markdown` 与 `image_paths`（图 1 拼图按格内 `#1 → #2 → ...` 从左到右、从上到下顺着时间看）。
- **保持自然对话人设**：输出剧本已去除报告指令模板，请直接按当前对话氛围自然回复用户，不要照搬术语或机械分点。
- **无显卡环境极速语音**：如设置了环境变量 `VD_ASR_API_URL` / `VD_ASR_API_KEY`，会自动优先走外部极速语音接口（如 SenseVoice / Groq）；否则自动走本地 OCR / ASR。
