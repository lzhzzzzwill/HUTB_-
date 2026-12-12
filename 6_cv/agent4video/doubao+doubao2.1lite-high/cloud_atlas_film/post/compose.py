#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《云图》后期合成：读取 C++ 渲染的原始帧 raw.rgb，叠加六幕呼应字幕与片名，
通过 ffmpeg 管道编码 H.264 + AAC MP4。
- 纯代码字幕（PIL 绘制），无外部素材
- 逐帧流式处理，避免一次性载入 3GB 帧缓存
"""
import os
import subprocess
import struct
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, FPS, N = 1280, 544, 24, 1440
FRAME_BYTES = W * H * 3
RAW = os.path.join(ROOT, 'frames', 'raw.rgb')
AUDIO = os.path.join(ROOT, 'audio', 'score.wav')
OUT = os.path.join(ROOT, 'cloud_atlas.mp4')

SONGTI = '/System/Library/Fonts/Supplemental/Songti.ttc'
TIMES = '/System/Library/Fonts/Supplemental/Times New Roman.ttf'

# ---------------------------------------------------------------------------
# 字幕表：(起始秒, 结束秒, 中文, 英文)
# 六幕去程 -> 返程呼应；首尾独白前后相扣
# ---------------------------------------------------------------------------
SUBS = [
    (0.9,  4.9,  '我们跨越重洋，把命运交予风与潮汐。',
     'We cross the ocean, leaving fate to wind and tide.'),
    (6.0, 10.0,  '音符落下时，无人知晓它将抵达谁的耳畔。',
     'A note falls, unknown whose ear it will reach.'),
    (11.0, 14.3, '沟槽里旋转的，是被时间珍藏的回声。',
     'In the grooves, an echo kept by time.'),
    (15.6, 19.0, '高墙之内，人仍向着光的方向走去。',
     'Within high walls, one walks toward the light.'),
    (20.0, 23.4, '在钢铁与霓虹之间，我们从未真正独行。',
     'Among steel and neon, we are never truly alone.'),
    (24.6, 29.4, '星辰之下，文明会倒下，也会重新发芽。',
     'Beneath the stars, civilizations fall and sprout anew.'),
    (30.5, 33.6, '我们留下的光，仍在高楼间穿行。',
     'The light we leave still threads the towers.'),
    (34.6, 37.6, '那条通向光的走廊，有人正走来。',
     'Down the corridor to the light, someone comes.'),
    (38.6, 41.6, '旧唱片的余温，隔着岁月相认。',
     "The record's warmth meets across the years."),
    (42.6, 45.6, '这首旋律，终会落在另一双手上。',
     'This melody will rest on another pair of hands.'),
    (47.0, 54.5, '可大海，不正是无数水滴汇成的吗？',
     'Yet is not the ocean made of countless drops?'),
]

# 片尾片名
TITLE_T0, TITLE_T1 = 55.6, 59.6
FADE = 0.6

def alpha_at(t, t0, t1):
    """淡入淡出透明度。"""
    if t < t0 or t > t1:
        return 0.0
    a = min(1.0, (t - t0) / FADE)
    b = min(1.0, (t1 - t) / FADE)
    return max(0.0, min(a, b))

f_zh = ImageFont.truetype(SONGTI, 30)
f_en = ImageFont.truetype(TIMES, 16)
f_title_zh = ImageFont.truetype(SONGTI, 60)
f_title_en = ImageFont.truetype(TIMES, 26)

def draw_shadow(draw, xy, text, font, fill, anchor='mm', shadow=(0, 0, 0, 180)):
    x, y = xy
    draw.text((x + 1.5, y + 1.5), text, font=font, fill=shadow, anchor=anchor)
    draw.text((x, y), text, font=font, fill=fill, anchor=anchor)

def overlay_subtitle(img, zh, en, alpha):
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    col = (245, 245, 240, int(235 * alpha))
    col_en = (210, 210, 205, int(180 * alpha))
    draw_shadow(d, (W // 2, H - 74), zh, f_zh, col)
    draw_shadow(d, (W // 2, H - 42), en, f_en, col_en)
    img.alpha_composite(layer)

def overlay_title(img, alpha):
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    col = (245, 245, 240, int(245 * alpha))
    col_en = (215, 215, 210, int(200 * alpha))
    draw_shadow(d, (W // 2, H // 2 - 28), '云  图', f_title_zh, col)
    draw_shadow(d, (W // 2, H // 2 + 26), 'CLOUD ATLAS', f_title_en, col_en)
    img.alpha_composite(layer)

def main():
    fin = open(RAW, 'rb')
    cmd = [
        FFMPEG, '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s:v', f'{W}x{H}', '-r', str(FPS), '-i', '-',
        '-i', AUDIO,
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
        '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '192k',
        '-shortest', '-movflags', '+faststart',
        OUT,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    for f in range(N):
        t = f / FPS
        raw = fin.read(FRAME_BYTES)
        if len(raw) < FRAME_BYTES:
            raise SystemExit(f'frame {f} truncated: {len(raw)} bytes')
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3)
        img = Image.fromarray(arr, 'RGB').convert('RGBA')

        # 活动字幕
        for t0, t1, zh, en in SUBS:
            a = alpha_at(t, t0, t1)
            if a > 0.0:
                overlay_subtitle(img, zh, en, a)
        # 片尾片名
        a = alpha_at(t, TITLE_T0, TITLE_T1)
        if a > 0.0:
            overlay_title(img, a)

        out = img.convert('RGB').tobytes()
        proc.stdin.write(out)

        if f % 120 == 0:
            print(f'compose {f}/{N}', flush=True)

    fin.close()
    proc.stdin.close()
    err = proc.stderr.read().decode('utf-8', 'ignore')
    rc = proc.wait()
    if rc != 0:
        print(err[-2000:])
        raise SystemExit(f'ffmpeg exit {rc}')
    print('MP4 written:', OUT)

if __name__ == '__main__':
    main()
