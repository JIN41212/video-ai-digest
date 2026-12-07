#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成两段用于验证 Video-AI-Digest v2 的模拟视频：
1. demo_vlog.mp4 (16:9 横屏, 9s, 30 FPS)
   - 验证：亚像素防抖去细边误报、三帧差分无拖尾红框、模糊帧剔除、带底框硬字幕 OCR
2. demo_short_vertical.mp4 (9:16 竖屏抖音/小红书风格, 11s, 30 FPS)
   - 顶部常驻大标题 (0.06~0.16)
   - 右侧悬浮点赞/评论按钮 & 底部固定水印 UI (0.89~0.96)
   - 中下部 (0.68~0.76) 无底框“白字黑边”硬字幕（背后叠加动态纹理）
   - A -> B(高能动作) -> A(回切口播, 验证全局去重) -> C(真假对比特写)
"""

from pathlib import Path
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def get_font(size: int):
    for p in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def draw_boxed_subtitle(draw: ImageDraw.ImageDraw, width: int, height: int, text: str, font) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (width - tw) // 2
    y = int(height * 0.83)
    px, py = 22, 10
    draw.rounded_rectangle((x - px, y - py, x + tw + px, y + th + py), radius=10, fill=(15, 15, 15, 215))
    draw.text((x, y - bbox[1]), text, font=font, fill=(255, 255, 255))


def draw_stroked_subtitle(draw: ImageDraw.ImageDraw, center_x: int, y: int, text: str, font, fill=(255, 255, 255)) -> None:
    """无底框白字黑描边字幕（抖音/小红书/剪映最常见样式）"""
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=3)
    tw = bbox[2] - bbox[0]
    x = center_x - tw // 2
    draw.text((x, y - bbox[1]), text, font=font, fill=fill, stroke_width=3, stroke_fill=(12, 12, 12))


def generate_horizontal_demo(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h, fps, duration = 960, 540, 30, 9.0
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    font_title = get_font(30)
    font_small = get_font(20)
    font_sub = get_font(28)

    for idx in range(int(fps * duration)):
        t = idx / fps
        jx = int(round(3.5 * math.sin(t * 5.2)))
        jy = int(round(2.5 * math.cos(t * 4.1)))

        if t < 3.2:
            img = Image.new("RGB", (w, h), (228, 214, 195))
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rounded_rectangle((120 + jx, 80 + jy, 520 + jx, 360 + jy), radius=12, fill=(252, 250, 245), outline=(160, 145, 125), width=3)
            draw.text((150 + jx, 105 + jy), "街角手冲咖啡 · 订单小票", font=font_title, fill=(50, 40, 30))
            draw.text((150 + jx, 165 + jy), "单号：#A-8092（冰镇耶加雪菲）", font=font_small, fill=(80, 70, 60))
            draw.text((150 + jx, 205 + jy), "烘焙度：浅度烘焙 | 萃取水温：92℃", font=font_small, fill=(80, 70, 60))
            draw.text((150 + jx, 245 + jy), "隐藏口令：报暗号【早八人】送可露丽", font=font_small, fill=(190, 60, 40))
            draw.ellipse((610 + jx, 110 + jy, 820 + jx, 320 + jy), fill=(245, 245, 245), outline=(180, 180, 180), width=6)
            draw.ellipse((635 + jx, 135 + jy, 795 + jx, 295 + jy), fill=(115, 72, 42))
            if 0.3 <= t <= 3.0:
                draw_boxed_subtitle(draw, w, h, "今天在街角发现一家超棒的手冲咖啡店", font_sub)
        elif t < 5.2:
            img = Image.new("RGB", (w, h), (224, 210, 190))
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rounded_rectangle((120 + jx, 80 + jy, 520 + jx, 360 + jy), radius=12, fill=(252, 250, 245), outline=(160, 145, 125), width=3)
            draw.text((150 + jx, 105 + jy), "街角手冲咖啡 · 订单小票", font=font_title, fill=(50, 40, 30))
            u = (t - 3.2) / 2.0
            bx = int(70 + u * 820)
            by = int(330 - 230 * abs(math.sin(u * math.pi * 2.0)))
            r = 48
            draw.ellipse((bx - r, by - r, bx + r, by + r), fill=(245, 130, 32), outline=(255, 255, 255), width=4)
            draw.text((bx - 28, by - 14), "橘猫!", font=font_small, fill=(255, 255, 255))
            if 3.3 <= t <= 5.0:
                draw_boxed_subtitle(draw, w, h, "结果店里的橘猫突然跳上桌子抢镜", font_sub)
        else:
            img = Image.new("RGB", (w, h), (38, 46, 42))
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rounded_rectangle((90 + jx, 55 + jy, 870 + jx, 375 + jy), radius=14, outline=(210, 180, 120), width=4)
            draw.text((130 + jx, 85 + jy), "本周主理人隐藏菜单（限量 20 杯）", font=font_title, fill=(255, 225, 130))
            draw.text((130 + jx, 155 + jy), "1. 桂花酒酿冷萃 .............. 28 元", font=font_small, fill=(230, 235, 230))
            draw.text((130 + jx, 198 + jy), "2. 开心果咸奶盖美式 .......... 32 元", font=font_small, fill=(230, 235, 230))
            draw.text((130 + jx, 241 + jy), "3. 营业时间：周二至周日 09:30 - 18:30", font=font_small, fill=(180, 220, 190))
            if 5.5 <= t <= 8.7:
                draw_boxed_subtitle(draw, w, h, "最后给大家看一眼它的隐藏菜单强烈推荐", font_sub)

        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        if idx % 12 in (4, 5):
            k = np.zeros((19, 19), dtype=np.float32)
            k[9, :] = 1.0 / 19.0
            bgr = cv2.filter2D(bgr, -1, k)
        writer.write(bgr)

    writer.release()
    print(f"已生成横屏测试视频: {out_path}")


def draw_platform_chrome(draw: ImageDraw.ImageDraw, w: int, h: int, font_hdr, font_ui) -> None:
    """绘制短视频常见顶部常驻大标题 + 右侧悬浮按钮 + 底部固定水印文案"""
    # 顶部常驻标题 (y ≈ 7%~15%)
    draw.rounded_rectangle((36, 68, w - 36, 138), radius=14, fill=(255, 204, 0, 240), outline=(25, 25, 25, 255), width=3)
    hdr_txt = "实测三秒辨别真假防晒喷雾"
    hb = draw.textbbox((0, 0), hdr_txt, font=font_hdr)
    draw.text(((w - (hb[2] - hb[0])) // 2, 86 - hb[1]), hdr_txt, font=font_hdr, fill=(20, 20, 20))

    # 右侧悬浮点赞/评论/收藏圆按钮 (x > 84%)
    for cy, lbl in ((510, "12w"), (600, "842"), (690, "3.1w")):
        draw.ellipse((w - 72, cy - 22, w - 24, cy + 26), fill=(30, 30, 30, 170), outline=(255, 255, 255, 200), width=2)
        draw.text((w - 66, cy + 30), lbl, font=font_ui, fill=(235, 235, 235))

    # 底部固定账号与水印 (y ≈ 89%~96%)
    draw.rectangle((0, int(h * 0.885), w, h), fill=(12, 12, 12, 180))
    draw.text((26, int(h * 0.905)), "@日常测评小助手  ·  #防晒避坑 #真假测评", font=font_ui, fill=(220, 220, 220))
    draw.text((26, int(h * 0.94)), "原声创作 - 日常测评小助手", font=font_ui, fill=(170, 170, 170))


def generate_vertical_short_demo(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h, fps, duration = 540, 960, 30, 11.0
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    font_hdr = get_font(31)
    font_mid = get_font(26)
    font_sm = get_font(20)
    font_sub = get_font(27)
    font_ui = get_font(17)

    for idx in range(int(fps * duration)):
        t = idx / fps
        jx = int(round(2.5 * math.sin(t * 4.8)))
        jy = int(round(2.0 * math.cos(t * 3.7)))

        if t < 2.6 or (4.8 <= t < 7.3):
            # 镜头 A（开头 + 中段回切口播！用于验证全局去重省略重复的 A 镜头）
            img = Image.new("RGB", (w, h), (42, 68, 96))
            draw = ImageDraw.Draw(img, "RGBA")
            # 浅蓝/灰室内书架背景 + 轻微动态光带经过字幕区后面（测试时间中值去背景）
            draw.rectangle((40 + jx, 210 + jy, 440 + jx, 590 + jy), fill=(58, 90, 122), outline=(120, 160, 195), width=3)
            # 模拟博主头像与持物剪影
            draw.ellipse((185 + jx, 255 + jy, 315 + jx, 385 + jy), fill=(242, 206, 178))
            draw.rounded_rectangle((140 + jx, 395 + jy, 360 + jx, 585 + jy), radius=28, fill=(230, 236, 242))
            draw.text((192 + jx, 455 + jy), "博主口播", font=font_mid, fill=(40, 60, 85))
            # 字幕区背后加缓慢移动的半透明亮条，模拟无底框字幕遇到动态背景
            stripe_x = int((t * 140) % (w + 120)) - 60
            draw.polygon([(stripe_x, 650), (stripe_x + 55, 650), (stripe_x + 15, 760), (stripe_x - 40, 760)], fill=(95, 130, 162, 130))

            if 0.25 <= t <= 2.4:
                draw_stroked_subtitle(draw, int(w * 0.46), int(h * 0.70), "很多人买到假货都不知道怎么看", font_sub)
            elif 5.0 <= t <= 7.1:
                draw_stroked_subtitle(draw, int(w * 0.46), int(h * 0.70), "真的喷完马上就能阻隔紫外线", font_sub)

        elif t < 4.8:
            # 镜头 B：实验台高能喷雾动作（暖白实验桌面 + 喷雾瓶左右快速喷洒 + 试纸卡片从白变深紫）
            img = Image.new("RGB", (w, h), (235, 228, 215))
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rounded_rectangle((45 + jx, 220 + jy, 445 + jx, 600 + jy), radius=16, fill=(248, 246, 240), outline=(185, 175, 160), width=3)
            draw.text((70 + jx, 235 + jy), "紫外线试纸实测", font=font_mid, fill=(60, 50, 40))

            u = (t - 2.6) / 2.2
            # 左侧试纸随时间迅速变深紫
            purple_r = int(240 - 140 * u)
            purple_g = int(240 - 195 * u)
            purple_b = int(240 - 55 * u)
            draw.rectangle((75, 420, 215, 560), fill=(purple_r, purple_g, purple_b), outline=(90, 60, 120), width=3)
            draw.text((108, 475), "假货" if u > 0.35 else "待测", font=font_sm, fill=(255, 255, 255) if u > 0.5 else (60, 60, 60))

            # 右侧喷头/指示块沿弧线高速扫过（清晰的三帧差分追踪目标！）
            mx = int(95 + u * 300)
            my = int(340 + 95 * math.sin(u * math.pi * 2.5))
            draw.ellipse((mx - 42, my - 42, mx + 42, my + 42), fill=(255, 88, 51), outline=(255, 255, 255), width=4)
            draw.text((mx - 22, my - 12), "喷雾", font=font_sm, fill=(255, 255, 255))

            if 2.75 <= t <= 4.65:
                draw_stroked_subtitle(draw, int(w * 0.46), int(h * 0.70), "注意看结果突然变色了", font_sub)

        else:
            # 镜头 C：深绿结论对比卡（特写小字细节）
            img = Image.new("RGB", (w, h), (26, 52, 44))
            draw = ImageDraw.Draw(img, "RGBA")
            draw.rounded_rectangle((36 + jx, 210 + jy, 448 + jx, 600 + jy), radius=16, fill=(34, 66, 56), outline=(225, 195, 110), width=4)
            draw.text((66 + jx, 240 + jy), "真假防伪对照清单", font=font_hdr, fill=(255, 225, 120))
            draw.text((66 + jx, 315 + jy), "1. 正品瓶底钢印：凹凸清晰", font=font_sm, fill=(235, 245, 238))
            draw.text((66 + jx, 365 + jy), "2. 正品喷头水雾：细腻均匀", font=font_sm, fill=(235, 245, 238))
            draw.text((66 + jx, 415 + jy), "3. 假货紫外试纸：3秒变深紫", font=font_sm, fill=(255, 175, 150))
            draw.text((66 + jx, 485 + jy), "备案号：国妆特字 G20250918", font=font_sm, fill=(165, 225, 195))

            if 7.5 <= t <= 10.7:
                draw_stroked_subtitle(draw, int(w * 0.46), int(h * 0.70), "最后记住这个防伪细节避坑", font_sub)

        draw_platform_chrome(draw, w, h, font_hdr, font_ui)
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        # 定期插入轻微运动模糊帧（验证剔除模糊帧且不诱发假波峰）
        if idx % 15 in (5, 6):
            k = np.zeros((17, 17), dtype=np.float32)
            k[8, :] = 1.0 / 17.0
            bgr = cv2.filter2D(bgr, -1, k)

        writer.write(bgr)

    writer.release()
    print(f"已生成 9:16 竖屏短视频测试样例: {out_path}")


if __name__ == "__main__":
    base = Path(__file__).parent
    generate_horizontal_demo(base / "demo_vlog.mp4")
    generate_vertical_short_demo(base / "demo_short_vertical.mp4")
