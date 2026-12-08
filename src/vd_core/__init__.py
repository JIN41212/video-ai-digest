"""
Video-AI-Digest 核心源码包 (`src/vd_core`)。

模块职责划分：
- `config.py`         : 全局常量、预设配置、打分权重表、核心数据类
- `env_utils.py`      : 环境/GPU 探测、时间码与动态参数、直方图、拼音声韵骨架工具
- `audio_asr.py`      : 音轨提取与能量分析、Silero/FFT VAD 门控、GPU 批处理 ASR
- `video_scan.py`     : PyAV 真实 PTS 高速流式解码器、防盲区 CV 指标、帧质量评估
- `subtitles_ocr.py`  : 零落盘内存 OCR、非底部花字轨、声画交叉纠偏、双轨声韵 BM25 检索
- `planner_render.py` : 可解释重点打分器、MMR 去重选帧、Tile-Aware 渲染、章节与 Zoom 导出
- `report_cli.py`     : 纯净 AI 剧本 / 人类 notes.md / 紧凑 JSON / `process_video` 与 CLI 入口
- `sdk.py`            : 面向 AI 群聊助手 / AI 养成 / MCP 的极简 Python SDK

修改本目录任意文件后，请运行根目录下的：
    python build_single_file.py --sync-skill
以重新生成单文件 `video_digest.py` 并同步至全局 Skill 目录。
"""

MODULE_ORDER = (
    "config.py",
    "env_utils.py",
    "audio_asr.py",
    "video_scan.py",
    "subtitles_ocr.py",
    "planner_render.py",
    "report_cli.py",
    "sdk.py",
)
