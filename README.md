# Video-AI-Digest (v5.1)

**专为 AI 群聊助手、AI 养成（赛博搭子）与多模态 Agent 打造的超省钱极速看视频插件。**

把群友发的搞笑反转短视频、游戏操作、探店 Vlog 或抖音/B站/小红书分享口令，几秒内压成 **1~3 张高密度时序漫画拼图 + 零人设污染的干净台词/花字剧本**——哪怕接的是**不支持传 `.mp4`、限制单次图数**的便宜看图模型或中转站，也能让你的 AI 真正看懂梗、看懂反转、花极少的钱自然接话。

---

## 为什么做这个插件？

养过 QQ/微信群聊 Bot（AstrBot / NoneBot / Koishi / NapCat / LangBot）或 AI 伴侣（OpenClaw / Cherry Studio / Antigravity / SillyTavern）的人，一定踩过这 3 个坑：
1. **模型不收视频或太贵**：很多 API 中转站根本不能直传 `.mp4`，直传也按秒烧钱或动辄 `413` 超大小限制。
2. **瞎抽帧会让 AI 变成尬聊瞎子**：每秒抽 1 帧把钱包打爆；只抽 2 张又漏掉结局反转、听不到台词，AI 看完一知半解硬夸。
3. **重型报告提示词毁人设**：传统视频总结工具塞一堆“一、核心概述；二、时间轴分析”，把好好的猫娘/损友 Bot 直接带偏成正经新闻播音员。

**Video-AI-Digest v5.1 的解法：**
- **群聊/养成极速模式 (`--preset chat`)**：硬控 **1~3 张图**（1 张全片剧情时序漫画拼图必保开头与最后 1.5s 反转 + 1~2 张高光特写帧），单次看片成本压到几分钱，兼容所有限图数中转站。
- **零人设污染输出**：默认彻底砍掉给 AI 的“省流统计喜报”“评分小作文”和“固定阅读理解题”，只喂干净的画面、台词与去噪后的画面吐槽花字，**100% 保留你的 Bot 人设**。
- **无显卡 2 核小服务器也能 1~2 秒听懂中文**：既支持本地离线 GPU/CPU `faster-whisper`（自动支持 `hf-mirror` 国内镜像 + CPU 实时进度），也原生内置**零依赖外部极速 ASR 接口**（兼容硅基流动免费 `FunAudioLLM/SenseVoiceSmall`、Groq Whisper 等，还能带出 `[笑声][掌声][惊讶]` 情绪标签！）。
- **三种零门槛接入形态**：**3 行 Python SDK**（直接生成 OpenAI Vision `content`）、**标准薄壳 MCP Server**、**极简 CLI & Agent Skill**；同时保留长视频（20 分钟~3 小时）的 `index → --range → --zoom` 分层下钻与原画局部放大镜。

---

## 3 分钟快速上手

### 1. 一键安装

```bash
git clone https://github.com/JIN41212/video-ai-digest.git
cd video-ai-digest

# 基础安装（群聊看图 + PyAV 极速解码 + 画面花字/硬字幕 OCR）
pip install -r requirements.txt

# 如需本地离线语音转写 / 抖音B站链接下载 / MCP Server，装完整版：
pip install -r requirements-full.txt
```

自检当前环境、GPU 与可选组件状态：
```bash
python video_digest.py --check-env
```

---

## 3 种接入方式（挑你最顺手的）

### 方式 A：3 行 Python 接进你的群聊机器人（AstrBot / NoneBot / Koishi / NapCat）

```python
from video_digest import digest_for_chat, build_openai_vision_content

# 1. 支持直接传本地 .mp4，或直接把群友发的抖音/B站/小红书分享口令扔进来！
digest = digest_for_chat("group_funny.mp4", max_images=2)

# 2. 一键转成标准 OpenAI Vision `content` 数组（兼容中转站 / Qwen-VL / GPT-4o-mini / Claude / Gemini）
content = build_openai_vision_content(digest, user_prompt="哈哈快看这个，评价一下")
# 直接放进 client.chat.completions.create(messages=[{"role": "system", "content": 你的猫娘或损友人设}, {"role": "user", "content": content}])
```

> 完整可直接运行的群聊机器人示例见 [`examples/onebot_napcat_bot.py`](examples/onebot_napcat_bot.py)。

### 方式 B：标准 MCP Server（一键接入 Cherry Studio / OpenClaw / Claude Desktop / Cursor / Antigravity）

```bash
pip install mcp
```

在客户端 MCP 配置中加入：
```json
{
  "mcpServers": {
    "video-ai-digest": {
      "command": "python",
      "args": ["/你的路径/video-ai-digest/mcp_server.py"]
    }
  }
}
```
提供 4 个干净工具：
- `watch_video`：群聊极速看片（1~2 张图 + 干净剧本）或长视频章节总览，支持直接丢分享口令；
- `search_video`：零视觉 Token、毫秒级搜已看视频的台词与画面花字（支持同音近音）；
- `inspect_range`：复用已有字幕，秒级下钻指定时间段看高清细节；
- `zoom_frames`：局部原画光学放大镜（支持 `crop_box` 看清角落小字/价格牌/报错码）。

### 方式 C：命令行极速使用（5 把快刀）

```bash
# 1. 群聊/养成极速模式（最多 2 张图，零人设污染）
python video_digest.py demo_short_vertical.mp4 --preset chat --max-images 2

# 2. 直接丢抖音/B站/小红书分享口令（防风控可加 --cookies-from-browser edge）
python video_digest.py "4.89 复制打开抖音，看看【xxx】 https://v.douyin.com/xxxxx/" --preset chat

# 3. 带问题看长视频（自动输出章节总览 + Top-1 命中段自动聚焦拼图）
python video_digest.py long_vlog.mp4 --query "海鲜包子多少钱"

# 4. 长视频局部下钻精读（复用字幕跳过重跑语音）
python video_digest.py long_vlog.mp4 --range 03:45 06:15 --mode digest --reuse-subtitles output/long_vlog

# 5. 1~5 秒局部光学放大镜（可裁剪画面指定区域看清小字）
python video_digest.py demo_vlog.mp4 --zoom 00:08 00:11 --zoom-crop 0.1,0.75,0.9,0.99
```

每次运行除了生成极简 AI 剧本 `prompt_for_ai.md` 外，还会自动生成带内嵌截图的人类可读图文笔记 **`notes.md`**（用 VS Code / Obsidian 点开就能直接看图读文字）。

---

## 无显卡小服务器必看：1 秒免费语音转写配置

如果你的机器人跑在 **2 核 4G 无显卡 Linux VPS** 或轻薄本上，不用下载 1.5GB 本地模型——只需配置 3 个环境变量，即可接入任意 OpenAI 兼容语音转写接口（推荐硅基流动免费 `FunAudioLLM/SenseVoiceSmall`，**1~2 秒出精准中文 + `[笑声][掌声][惊讶]` 氛围标签**）：

```bash
# Linux / macOS
export VD_ASR_API_URL="https://api.siliconflow.cn/v1/audio/transcriptions"
export VD_ASR_API_KEY="sk-你的APIKey"
export VD_ASR_API_MODEL="FunAudioLLM/SenseVoiceSmall"
```

```powershell
# Windows PowerShell
$env:VD_ASR_API_URL = "https://api.siliconflow.cn/v1/audio/transcriptions"
$env:VD_ASR_API_KEY = "sk-你的APIKey"
$env:VD_ASR_API_MODEL = "FunAudioLLM/SenseVoiceSmall"
```

> 如果你有 NVIDIA 显卡（或想 100% 纯本地离线运行），不设环境变量即自动走本地 `faster-whisper`（RTX 显卡自动启 GPU 批处理，国内网络自动支持 `hf-mirror` 镜像回退，纯 CPU 也有实时百分比进度提示）。

---

<details>
<summary><b>展开查看：架构目录、开发者工作流与底层核心特性</b></summary>

### 仓库结构
- `src/vd_core/`：模块化核心源码（`config.py` / `env_utils.py` / `audio_asr.py` / `video_scan.py` / `subtitles_ocr.py` / `planner_render.py` / `report_cli.py` / `sdk.py`）
- `build_single_file.py`：确定性拼装单文件 `video_digest.py` 并校验同步
- `video_digest.py`：零依赖模块拼装后的单文件入口（便于直接拷贝集成）
- `mcp_server.py`：无状态薄壳 MCP Server
- `skills/video-ai-digest/SKILL.md`：可直接安装到 Antigravity / Claude Code 等 Agent 的 Skill 说明
- `examples/onebot_napcat_bot.py`：群聊机器人 30 行接入示范

### 底层核心特性
- **Tile-Aware 黄金瓦片对齐（`768 / 1536 px`）**：严格向下取整不越瓦片悬崖线，兼容 Gemini / OpenAI / Claude / Qwen-VL 计费规则。
- **PyAV 真实 PTS 高速解码**：支持 VFR 防音画漂移、长片 `NONKEY` I 帧扫描（22 分钟长片复用字幕仅 ~6 秒，含 GPU 批处理 `large-v3-turbo` 约 ~36 秒）。
- **声画协同与双轨声韵检索**：非底部画面花字去噪（过滤手机顶栏时钟/抖音号/静态水印）+ 低置信度微回查声画纠偏 + 区间合并双轨声韵 BM25。
- **调试与基准参数**：如需在报告里查看 5 口径 Token 估算或 0~100 评分拆解，可传 `--debug-stats`、`--comparison-chart` 或 `--json-full`（默认全部移出 AI 上下文以防噪音）。

### 开发者本地修改流程
```bash
# 修改 src/vd_core/*.py 后重新生成单文件并同步本地 Skill
python build_single_file.py --sync-skill

# 运行完整自动化测试
python -m unittest test_video_digest.py
```

</details>
