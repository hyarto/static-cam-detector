#!/usr/bin/env python3
"""用一段真实固定机位监控视频 (OpenCV 样例 vtest.avi) 合成带"已知机位运动"的测试集。

每个变体都经过 H.264 编码 (带真实压缩噪声)。输出到 data/synth/, 同时写 data/synth/labels.json。
另外用真实的 highway_4k 缩放出 1080p / 720p 版本用于吞吐测试。
用法: python scripts/make_testset.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np

SRC = "data/src/vtest.avi"
OUT = "data/synth"
FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 640, 480

rng = np.random.default_rng(7)


def load_frames():
    cap = cv2.VideoCapture(SRC)
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return fr, cap.get(cv2.CAP_PROP_FPS)


def smooth_noise(n, fps, hz, amp):
    """低通随机游走: 模拟手持抖动 (每 1/hz 秒一个随机目标, 余弦插值)。"""
    k = int(fps / hz)
    knots = rng.normal(0, amp, n // k + 3)
    t = np.arange(n) / k
    i = t.astype(int)
    f = t - i
    f = (1 - np.cos(np.pi * f)) / 2
    return knots[i] * (1 - f) + knots[i + 1] * f


def affine(sx, tx, ty, rot_deg=0.0):
    """以画面中心为原点的 scale/rotate + 平移; 输出裁成 WxH (中心裁剪)。"""
    h0, w0 = 576, 768
    c = (w0 / 2, h0 / 2)
    M = cv2.getRotationMatrix2D(c, rot_deg, sx)
    M[0, 2] += tx - (w0 - W) / 2
    M[1, 2] += ty - (h0 - H) / 2
    return M


def load_other():
    """另一段无关视频, 用作\"切到别的镜头\"和\"遮挡物纹理\"。"""
    cap = cv2.VideoCapture("data/src/Megamind.avi")
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, (W, H)))
    return fr


OTHER = OCC = None


def variants(n, fps):
    global OTHER, OCC
    OTHER = load_other()
    OCC = np.hstack([OTHER[40], OTHER[41]])
    t = np.arange(n) / fps
    z = np.zeros(n)
    v = {}
    v["static"] = dict(M=lambda i: affine(1, 0, 0), label="STATIC_WITH_MOTION")
    v["static_noise_flicker"] = dict(
        M=lambda i: affine(1, 0, 0), label="STATIC_WITH_MOTION",
        post=lambda f, i: np.clip(f.astype(np.float32) * (1 + 0.08 * np.sin(i / 25.0))
                                  + rng.normal(0, 4, f.shape), 0, 255).astype(np.uint8))
    v["frozen"] = dict(M=lambda i: affine(1, 0, 0), label="STATIC_FROZEN", frame=lambda i: 100,
                       post=lambda f, i: np.clip(f.astype(np.float32) + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8))
    px = -60 + 120 * t / t[-1]  # 单向缓慢平移: 全程 120px
    v["pan_slow"] = dict(M=lambda i: affine(1, px[i], 0), label="CAMERA_MOVING")
    px2 = -60 + 120 * np.clip(t / 15, 0, 1)  # 前 15s 平移扫过, 之后固定 (仅部分时段运动)
    v["pan_then_hold"] = dict(M=lambda i: affine(1, px2[i], 0.3 * px2[i]), label="CAMERA_MOVING")
    px3 = 60 * np.sin(2 * np.pi * t / 12)
    v["pan_oscillate"] = dict(M=lambda i: affine(1, px3[i], 0), label="CAMERA_MOVING")
    s1 = 1 + 0.25 * t / t[-1]
    v["zoom_slow"] = dict(M=lambda i: affine(s1[i], 0, 0), label="CAMERA_MOVING")
    s2 = 1 + 0.5 * np.clip(t / 20, 0, 1)
    v["zoom_fast"] = dict(M=lambda i: affine(s2[i], 0, 0), label="CAMERA_MOVING")
    hx, hy, hr = (smooth_noise(n, fps, 3, 8) for _ in range(3))
    v["handheld_strong"] = dict(M=lambda i: affine(1, hx[i], hy[i], hr[i] * 0.09), label="CAMERA_MOVING")
    mx, my, mr = (smooth_noise(n, fps, 3, 2.0) for _ in range(3))
    v["handheld_mild"] = dict(M=lambda i: affine(1, mx[i], my[i], mr[i] * 0.05), label="CAMERA_MOVING")
    lx, ly = (smooth_noise(n, fps, 3, 0.8) for _ in range(2))
    v["handheld_subtle"] = dict(M=lambda i: affine(1, lx[i], ly[i]), label="CAMERA_MOVING")
    dr = 0.6 * t
    v["slow_drift"] = dict(M=lambda i: affine(1, min(dr[i], 60) - 0, 0), label="CAMERA_MOVING")
    v["scene_cuts"] = dict(M=lambda i: affine(1, 0, 0), label="SCENE_CUTS",
                           post=lambda f, i: f[:, ::-1].copy() if (i // 80) % 2 else f)
    # ---------- 压力用例 (遮挡 / 曝光 / 噪声 / 叠加层 / 快速切镜) ----------
    def occluder(i0, i1, mode):
        """纹理块遮挡画面: sweep=从左扫到右穿过; stay=滑入后停留再滑出。覆盖约 75% 宽度。"""
        def post(f, i):
            if not (i0 <= i < i1):
                return f
            u = (i - i0) / (i1 - i0)
            ow = int(W * 0.75)
            if mode == "sweep":
                x = int(-ow + (W + ow) * u)
            else:
                x = int(-ow + ow * np.clip(u / 0.15, 0, 1) + (W * 0.9) * np.clip((u - 0.85) / 0.15, 0, 1))
            x0, x1 = max(0, x), min(W, x + ow)
            if x1 > x0:
                f = f.copy()
                f[:, x0:x1] = OCC[:, (x0 - x) % (W - 1):(x0 - x) % (W - 1) + (x1 - x0)] if (x0 - x) % (W - 1) + (x1 - x0) <= OCC.shape[1] else OCC[:, :x1 - x0]
            return f
        return post
    def chain(*fs):
        def post(f, i):
            for g in fs:
                f = g(f, i)
            return f
        return post
    v["static_occluder_sweep"] = dict(M=lambda i: affine(1, 0, 0), label="STATIC_WITH_MOTION",
                                      post=chain(occluder(100, 130, "sweep"), occluder(400, 430, "sweep")))
    v["static_occluder_stay"] = dict(M=lambda i: affine(1, 0, 0), label="STATIC_WITH_MOTION",
                                     post=occluder(200, 290, "stay"))
    v["static_night_noise"] = dict(
        M=lambda i: affine(1, 0, 0), label="STATIC_WITH_MOTION",
        post=lambda f, i: np.clip(f.astype(np.float32) * 0.35 + rng.normal(0, 9, f.shape), 0, 255).astype(np.uint8))
    def overlay(f, i):
        f = f.copy()
        cv2.putText(f, f"2024-05-01 12:{i // 600:02d}:{(i // 10) % 60:02d}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.rectangle(f, (W - 90, H - 40), (W - 10, H - 10), (0, 0, 255), -1)
        return f
    v["static_overlay_clock"] = dict(M=lambda i: affine(1, 0, 0), label="STATIC_WITH_MOTION", post=overlay)
    v["static_exposure_jump"] = dict(
        M=lambda i: affine(1, 0, 0), label="STATIC_WITH_MOTION",
        post=lambda f, i: np.clip(f.astype(np.float32) * (1.6 if 300 <= i < 500 else 1.0) + (40 if 300 <= i < 500 else 0), 0, 255).astype(np.uint8))
    v["scene_cuts_fast"] = dict(
        M=lambda i: affine(1, 0, 0), label="SCENE_CUTS",
        post=lambda f, i: (f, f[:, ::-1].copy(), OTHER[(i * 3) % len(OTHER)])[(i // 25) % 3])
    v["static_1px_wind_sway"] = dict(  # 微弱高频晃动 (<=0.5px@640): 应仍算固定机位
        M=lambda i: affine(1, 0.4 * np.sin(i / 3.0), 0.4 * np.cos(i / 4.0)), label="STATIC_WITH_MOTION")
    return v


def encode(path, frames_iter, fps, w, h, crf=26):
    cmd = [FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-pix_fmt", "yuv420p", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames_iter:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def main():
    os.makedirs(OUT, exist_ok=True)
    frames, fps = load_frames()
    n = len(frames)
    labels = {}
    for name, spec in variants(n, fps).items():
        def gen():
            for i in range(n):
                src = frames[spec.get("frame", lambda k: k)(i)]
                f = cv2.warpAffine(src, spec["M"](i), (W, H), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT)
                if "post" in spec:
                    f = spec["post"](f, i)
                yield f
        encode(f"{OUT}/{name}.mp4", gen(), fps, W, H)
        labels[f"{name}.mp4"] = spec["label"]
        print("wrote", name, file=sys.stderr)
    json.dump(labels, open(f"{OUT}/labels.json", "w"), indent=1)

    hw = "data/real/static/highway_4k.mp4"
    if os.path.exists(hw):
        for res, w, h, crf in (("1080p", 1920, 1080, 27), ("720p", 1280, 720, 27)):
            subprocess.run([FF, "-y", "-loglevel", "error", "-i", hw, "-vf", f"scale={w}:{h}", "-r", "25",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-an",
                            f"data/real/static/highway_{res}.mp4"], check=True)
            print("wrote highway", res, file=sys.stderr)


if __name__ == "__main__":
    main()
