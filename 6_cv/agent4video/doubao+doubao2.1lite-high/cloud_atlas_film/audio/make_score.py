#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《云图》原创电影配乐合成器（纯代码 / NumPy）
- 48 kHz 立体声，60 秒
- 六音动机贯穿六段人生
- 乐器：钢琴、弦乐 pad、空灵钟、低频氛围、海浪、风、雨
- 情绪弧线：安静孤独 -> 银河/彗星高潮 -> 回归简单钢琴与海浪
输出: audio/score.wav (48k stereo 16-bit PCM)
"""
import numpy as np
import wave
import os

SR = 48000
DUR = 60.0
N = int(SR * DUR)
rng = np.random.default_rng(20261212)

# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def t_arr(n):
    return np.arange(n) / SR

def note(name):
    """简单音名 -> 频率（十二平均律，A4=440）。"""
    names = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
             'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}
    if name[-1] == 'b':
        pc = names[name[:-1]] - 1
        octv = int(name[-2])
    else:
        pc = names[name[:-1]]
        octv = int(name[-1])
    midi = 12 * (octv + 1) + pc
    return 440.0 * 2 ** ((midi - 69) / 12)

# 六音动机（A 小调色彩，象征六段相互关联的人生）
MOTIF = [note(x) for x in ['A3', 'C4', 'D4', 'E4', 'G4', 'A4']]
# 和弦进行（根音音名），用于弦乐 pad
CHORDS = [['A2', 'E3', 'A3', 'C4'], ['F2', 'C3', 'F3', 'A3'],
          ['C3', 'G3', 'C4', 'E4'], ['G2', 'D3', 'G3', 'B3']]

def adsr(n, a, d, s, r, sus_level=0.7):
    env = np.ones(n)
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    if na > 0:
        env[:na] = np.linspace(0, 1, na)
    if nd > 0:
        env[na:na + nd] = np.linspace(1, sus_level, nd)
    if nr > 0:
        env[-nr:] = np.linspace(env[-nr - 1] if nr < n else sus_level, 0, nr)
    return env

# ---------------------------------------------------------------------------
# 乐器合成
# ---------------------------------------------------------------------------
def piano(freq, start, dur, vel=0.6, pan=0.0):
    """钢琴：基音 + 谐波，快起音、指数衰减。"""
    n = int(dur * SR)
    t = t_arr(n)
    harmonics = [(1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10), (5, 0.05)]
    sig = np.zeros(n)
    for h, amp in harmonics:
        sig += amp * np.sin(2 * np.pi * freq * h * t)
    # 击弦噪声
    sig += 0.08 * rng.standard_normal(n) * np.exp(-t * 40)
    env = np.exp(-t * 2.6) * (1 - np.exp(-t * 200))
    sig *= env * vel
    return _place(sig, start, pan)

def bell(freq, start, dur, vel=0.5, pan=0.0):
    """空灵钟：非谐泛音列，长衰减。"""
    n = int(dur * SR)
    t = t_arr(n)
    partials = [(1, 1.0), (2.76, 0.55), (5.40, 0.28), (8.93, 0.12)]
    sig = np.zeros(n)
    for ratio, amp in partials:
        sig += amp * np.sin(2 * np.pi * freq * ratio * t)
    env = np.exp(-t * 1.4)
    sig *= env * vel
    return _place(sig, start, pan)

def string_pad(freqs, start, dur, vel=0.35, pan=0.0):
    """弦乐长音 pad：多正弦叠加 + 慢颤音，慢起音。"""
    n = int(dur * SR)
    t = t_arr(n)
    sig = np.zeros(n)
    for f in freqs:
        vib = 1 + 0.006 * np.sin(2 * np.pi * 5.0 * t)
        sig += np.sin(2 * np.pi * f * vib * t)
        sig += 0.5 * np.sin(2 * np.pi * 2 * f * vib * t)
    sig /= len(freqs) * 1.5
    env = adsr(n, 1.6, 0.4, 0.8, 1.2, 0.8)
    sig *= env * vel
    return _place(sig, start, pan)

# 立体声缓冲
L = np.zeros(N)
R = np.zeros(N)

def _place(sig, start, pan):
    i0 = int(start * SR)
    if i0 >= N:
        return
    n = min(len(sig), N - i0)
    gl = np.sqrt((1 - pan) / 2) * 2
    gr = np.sqrt((1 + pan) / 2) * 2
    L[i0:i0 + n] += sig[:n] * gl
    R[i0:i0 + n] += sig[:n] * gr

# ---------------------------------------------------------------------------
# 环境层：海浪 / 风 / 雨 / 低频氛围
# ---------------------------------------------------------------------------
def lowpass(x, alpha):
    """一阶低通。"""
    y = np.zeros_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += alpha * (x[i] - acc)
        y[i] = acc
    return y

# 海浪：滤波噪声，7 秒慢起伏
wave_noise = rng.standard_normal(N)
ocean = lowpass(wave_noise, 0.06)
ocean /= np.max(np.abs(ocean)) + 1e-9
t = t_arr(N)
swell = 0.5 + 0.5 * np.sin(2 * np.pi * t / 7.0 + 1.0)
wave_env = (0.25 + 0.75 * swell)
# 海浪全程，结尾更突出
wave_gain = 0.35 * (0.6 + 0.4 * (t / DUR))
L += ocean * wave_env * wave_gain
R += ocean * wave_env * wave_gain

# 风：轻宽带噪声全程
wind_noise = lowpass(rng.standard_normal(N), 0.02)
wind = wind_noise / (np.max(np.abs(wind_noise)) + 1e-9)
wind_env = 0.08 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 11.0))
L += wind * wind_env
R += wind * wind_env

# 低频氛围：55Hz 正弦缓慢漂移
low = 0.18 * np.sin(2 * np.pi * 55 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * t / 23.0))
L += low; R += low

# 雨：城市幕 19.5-24.0，高通噪声
rain_noise = rng.standard_normal(N)
rain = rain_noise - lowpass(rain_noise, 0.05)
rain /= np.max(np.abs(rain)) + 1e-9
rain_mask = ((t >= 19.5) & (t <= 24.0)).astype(float)
rain_env = rain_mask * 0.12
L += rain * rain_env
R += rain * rain_env

# ---------------------------------------------------------------------------
# 音乐编排：情绪弧线
# ---------------------------------------------------------------------------
# 弦乐 pad 铺底，随和弦进行切换（24s 一轮，共 4 段覆盖全片）
chord_dur = DUR / len(CHORDS)
for i, chord in enumerate(CHORDS):
    freqs = [note(x) for x in chord]
    string_pad(freqs, i * chord_dur, chord_dur + 0.5, vel=0.22, pan=0.0)

# 钢琴旋律：动机在各幕变奏，时间轴对齐画面
# (起始秒, 动机索引, 时值, 力度, 声像)
piano_lines = [
    # A 太平洋 0-5.5：稀疏单音
    (0.6, 0, 2.2, 0.5, -0.2), (2.6, 2, 2.0, 0.45, 0.1), (4.2, 3, 1.6, 0.4, 0.0),
    # B 钢琴 5.5-10.5：旋律展开
    (5.8, 2, 1.4, 0.55, -0.15), (6.9, 3, 1.2, 0.55, 0.1), (8.0, 4, 1.4, 0.5, 0.15),
    (9.1, 5, 1.4, 0.5, -0.1),
    # C 黑胶 10.5-15：钟 + 钢琴点缀
    (10.8, 3, 1.6, 0.45, 0.0), (12.6, 4, 1.6, 0.4, 0.1),
    # D 走廊 15-19.5：低音区压抑
    (15.4, 0, 2.4, 0.4, -0.2), (17.6, 1, 2.0, 0.38, 0.0),
    # E 城市 19.5-24：节奏音型
    (19.8, 2, 0.7, 0.4, 0.1), (20.6, 3, 0.7, 0.4, -0.1), (21.4, 4, 0.7, 0.4, 0.1),
    (22.2, 3, 0.7, 0.38, 0.0),
    # F 后末日 24-30：推向高潮，动机上行
    (24.4, 2, 1.2, 0.55, -0.1), (25.4, 3, 1.2, 0.6, 0.1), (26.4, 4, 1.2, 0.62, 0.0),
    (27.4, 5, 1.8, 0.66, 0.0),
    # 返程 E'D'C'B' 30-46：主题再现
    (30.5, 3, 1.6, 0.5, 0.1), (32.5, 2, 1.6, 0.45, -0.1),
    (34.5, 4, 1.4, 0.45, 0.0), (37.0, 3, 1.6, 0.45, 0.1),
    (39.5, 5, 1.6, 0.45, -0.1), (42.0, 2, 1.8, 0.45, 0.0),
    # A' 46-60：高潮后回归简单钢琴 + 海浪
    (46.5, 0, 2.4, 0.5, 0.0), (49.0, 2, 2.4, 0.42, 0.1),
    (52.0, 3, 3.0, 0.38, 0.0), (55.5, 1, 3.5, 0.32, -0.1),
]
for start, mi, dur, vel, pan in piano_lines:
    piano(MOTIF[mi], start, dur, vel, pan)

# 钟：后末日/高潮点缀，动机高音
bell_marks = [(25.0, 5), (26.6, 4), (28.0, 5), (30.5, 3), (46.8, 4)]
for start, mi in bell_marks:
    bell(MOTIF[mi] * 2, start, 3.0, vel=0.35, pan=0.0)

# ---------------------------------------------------------------------------
# 总音量包络：情绪弧线（安静 -> 高潮 -> 回归）
# ---------------------------------------------------------------------------
def master_env(tt):
    if tt < 24:
        return 0.55
    elif tt < 30:            # 后末日 / 彗星高潮
        return 0.55 + 0.45 * (tt - 24) / 6.0
    elif tt < 46:
        return 0.62
    elif tt < 52:
        return 0.55
    else:                    # 回归钢琴与海浪
        return 0.30

env = np.array([master_env(x) for x in t])
L *= env; R *= env

# 归一化防削波
peak = max(np.max(np.abs(L)), np.max(np.abs(R)), 1e-9)
L = L / peak * 0.9
R = R / peak * 0.9

# 写 16-bit 立体声 WAV
os.makedirs('audio', exist_ok=True)
with wave.open('audio/score.wav', 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    frames = np.empty(N * 2, dtype=np.int16)
    frames[0::2] = (L * 32767).astype(np.int16)
    frames[1::2] = (R * 32767).astype(np.int16)
    w.writeframes(frames.tobytes())

print('score.wav written, %.1fs, %d Hz stereo' % (DUR, SR))
