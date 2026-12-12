"""Post: raw HDR frames -> 2560x1088 graded frames with subtitles -> per-shot mp4.

Uses OpenCV for the resample/grade path and Pillow for typography, then pipes
raw frames straight into ffmpeg (no intermediate image files).
"""
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
OUT = os.path.join(ROOT, "out")
sys.path.insert(0, os.path.join(ROOT, ".pylib"))

W, H = 2560, 1088
FPS = 24
FFMPEG = None


def ffmpeg():
    global FFMPEG
    if FFMPEG is None:
        import imageio_ffmpeg
        FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    return FFMPEG


SONG = "/System/Library/Fonts/Songti.ttc"
DIDOT = "/System/Library/Fonts/Supplemental/Didot.ttc"
FONTS = {}


def font(path, size, index=0):
    key = (path, size, index)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(path, size, index=index)
    return FONTS[key]


def tracked(draw, xy, text, fnt, fill, tracking=0.0, align="center"):
    widths = [fnt.getlength(ch) for ch in text]
    total = sum(widths) + tracking * (len(text) - 1)
    x = xy[0]
    if align == "center":
        x -= total / 2
    elif align == "right":
        x -= total
    for ch, w in zip(text, widths):
        draw.text((x, xy[1]), ch, font=fnt, fill=fill)
        x += w + tracking


def text_layer(lines, t):
    """Composite subtitle block for time t (list of dicts with t0,t1,cn,en)."""
    active = [l for l in lines if l["t0"] <= t < l["t1"]]
    if not active:
        return None
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for l in active:
        fade = min(1.0, (t - l["t0"]) / 0.7, (l["t1"] - t) / 0.7)
        fade = max(0.0, fade)
        alpha = int(255 * 0.92 * (fade * fade * (3 - 2 * fade)))
        if "title" in l:
            f1 = font(SONG, 150, 3)
            f2 = font(DIDOT, 54, 0)
            f3 = font(DIDOT, 26, 0)
            tracked(d, (W / 2, H * 0.30), l["title"], f1, (243, 238, 226, alpha), tracking=26)
            d.line([(W / 2 - 190, H * 0.545), (W / 2 + 190, H * 0.545)],
                   fill=(226, 198, 152, int(alpha * 0.5)), width=2)
            tracked(d, (W / 2, H * 0.585), "CLOUD ATLAS", f2, (226, 198, 152, int(alpha * 0.85)), tracking=22)
            tracked(d, (W / 2, H * 0.695), "A  SIX-VOICE  FILM", f3, (220, 214, 200, int(alpha * 0.35)), tracking=8)
            continue
        f = font(SONG, 44, 3)
        tracked(d, (W / 2, H - 168), l["cn"], f, (246, 242, 232, alpha), tracking=7)
        if l.get("en"):
            fe = font(DIDOT, 26, 0)
            tracked(d, (W / 2, H - 100), l["en"], fe, (226, 198, 152, int(alpha * 0.55)), tracking=5)
    return layer


SUBS = [
    {"t0": 1.1, "t1": 5.3, "cn": "我们都以为，自己是孤岛。"},
    {"t0": 6.9, "t1": 10.6, "cn": "可音符，不能独自存在。"},
    {"t0": 12.0, "t1": 14.8, "cn": "它需要另一只手，另一次聆听。"},
    {"t0": 16.1, "t1": 18.9, "cn": "走廊尽头有光，有人正往外走。"},
    {"t0": 20.3, "t1": 23.6, "cn": "文明点亮了天空，却照不见自己。"},
    {"t0": 25.3, "t1": 31.6, "cn": "直到所有的光熄灭，我们才看见彼此。"},
    {"t0": 33.0, "t1": 36.2, "cn": "回望时，每一步都通向同一个地方。", "en": "every step led here"},
    {"t0": 37.4, "t1": 39.8, "cn": "记忆是借来的时间。"},
    {"t0": 41.0, "t1": 43.9, "cn": "善意不会消失，它只是换了一双手。"},
    {"t0": 45.0, "t1": 48.2, "cn": "我们做过的事，会替我们活下去。"},
    {"t0": 49.6, "t1": 55.2, "cn": "可大海，不正是无数水滴汇成的吗？",
     "en": "but what is an ocean, but a multitude of drops?"},
    {"t0": 55.8, "t1": 60.0, "title": "云图"},
]


def grade(bgr):
    """Small final grade: lift shadows toward teal, warm highlights, soft contrast."""
    img = bgr.astype(np.float32) / 255.0
    lum = img.mean(axis=2, keepdims=True)
    # split tone
    shadow = np.clip(1.0 - lum * 2.0, 0, 1)
    high = np.clip(lum * 2.0 - 0.55, 0, 1)
    img += shadow * np.array([0.045, 0.012, -0.010], dtype=np.float32)   # teal shadows (BGR)
    img += high * np.array([-0.012, 0.008, 0.035], dtype=np.float32)     # warm highlights
    img = np.clip((img - 0.5) * 1.045 + 0.5, 0, 1)
    return (img * 255.0).astype(np.uint8)


def compose_shot(name, frames, raw_w, raw_h, start_time, workers=1):
    raw_path = os.path.join(BUILD, "raw", f"{name}.raw")
    out_path = os.path.join(OUT, "seg", f"{name}.mp4")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fsz = raw_w * raw_h * 3
    cmd = [ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "medium", "-crf", "17",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with open(raw_path, "rb") as f:
        for i in range(frames):
            buf = f.read(fsz)
            if len(buf) < fsz:
                print("short read", name, i)
                break
            fr = np.frombuffer(buf, dtype=np.uint8).reshape(raw_h, raw_w, 3)
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            fr = grade(fr)
            t = start_time + i / FPS
            # global fades: open from black, close to black
            fade = min(1.0, t / 1.1, (60.0 - t) / 2.0)
            if fade < 1.0:
                fr = (fr.astype(np.float32) * (fade * fade * (3 - 2 * fade))).astype(np.uint8)
            layer = text_layer(SUBS, t)
            if layer is not None:
                rgb = fr[:, :, ::-1]
                base = Image.fromarray(rgb)
                comp = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")
                fr = np.asarray(comp)[:, :, ::-1]
            proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"segment {name}: {frames} frames -> {out_path}")


SHOTS = [
    ("A_out", 144, 3840, 1632, 0.0),
    ("B_out", 120, 3200, 1360, 6.0),
    ("C_out", 96, 3200, 1360, 11.0),
    ("D_out", 96, 3200, 1360, 15.0),
    ("E_out", 120, 3200, 1360, 19.0),
    ("F", 192, 3200, 1360, 24.0),
    ("E_back", 108, 3200, 1360, 32.0),
    ("D_back", 84, 3200, 1360, 36.5),
    ("C_back", 96, 3200, 1360, 40.0),
    ("B_back", 108, 3200, 1360, 44.0),
    ("A_back", 276, 3840, 1632, 48.5),
]


def concat():
    os.makedirs(os.path.join(OUT, "seg"), exist_ok=True)
    lst = os.path.join(OUT, "seg", "list.txt")
    with open(lst, "w") as f:
        for s in SHOTS:
            f.write(f"file '{os.path.join(OUT, 'seg', s[0] + '.mp4')}'\n")
    silent = os.path.join(OUT, "silent.mp4")
    subprocess.run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", silent], check=True)
    final = os.path.join(OUT, "cloud_atlas_3d.mp4")
    subprocess.run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
                    "-i", silent, "-i", os.path.join(BUILD, "score.wav"),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-shortest", "-movflags", "+faststart", final], check=True)
    print("final:", final)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "concat":
        concat()
    else:
        names = sys.argv[1:] if len(sys.argv) > 1 else None
        for s in SHOTS:
            if names and s[0] not in names:
                continue
            compose_shot(*s)
