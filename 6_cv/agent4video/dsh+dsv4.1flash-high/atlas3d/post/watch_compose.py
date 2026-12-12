"""Compose each shot as soon as its raw render is complete, then free the disk."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose

ROOT = compose.ROOT
RAW = os.path.join(compose.BUILD, "raw")
SEG = os.path.join(compose.OUT, "seg")
os.makedirs(SEG, exist_ok=True)

pending = [s for s in compose.SHOTS]
while pending:
    progress = False
    for s in list(pending):
        name, frames, rw, rh, st = s
        raw = os.path.join(RAW, f"{name}.raw")
        seg = os.path.join(SEG, f"{name}.mp4")
        need = frames * rw * rh * 3
        if os.path.exists(seg) and os.path.getsize(seg) > 100000:
            pending.remove(s)
            continue
        if not os.path.exists(raw):
            continue
        if os.path.getsize(raw) < need:
            continue
        print(f"[watch] composing {name} ({frames} frames)", flush=True)
        compose.compose_shot(*s)
        if os.path.exists(raw):
            os.remove(raw)
        pending.remove(s)
        progress = True
    if not pending:
        break
    if not progress:
        time.sleep(10)
print("[watch] all segments done", flush=True)
