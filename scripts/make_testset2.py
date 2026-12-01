#!/usr/bin/env python3
"""第二套合成集: 以另外两段真实固定机位素材 (高速公路 / 街道) 为底, 施加不同幅度的机位运动,
用来检验在 vtest 上调好的阈值是否泛化 (标签 A = 恰在 S/M 边界上的幅度, 不计分, 只观察), 尤其是决策边界附近的幅度。输出 data/synth2/, 含 labels.json。
"""
from __future__ import annotations
import json, os, subprocess, sys
import cv2, imageio_ffmpeg, numpy as np

FF = imageio_ffmpeg.get_ffmpeg_exe()
OUT = "data/synth2"
W, H = 640, 360
BASES = {"hwy": ("data/raw/4261446-uhd_3840_2160_25fps.mp4", 25), "street": ("data/raw/6109383-hd_1280_720_30fps.mp4", 25)}
rng = np.random.default_rng(11)


def load(path, fps, seconds=30):
    """重采样到 fps, 放大到 704x396 留出平移/缩放余量, 不足 30s 就正放+倒放拼接。"""
    cmd = [FF, "-loglevel", "error", "-i", path, "-t", str(seconds), "-r", str(fps), "-vf", "scale=704:396",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 396, 704, 3)
    while len(fr) < fps * seconds:
        fr = np.concatenate([fr, fr[::-1]])
    return fr[: fps * seconds]


def noise(n, fps, hz, amp):
    k = max(1, int(fps / hz))
    knots = rng.normal(0, amp, n // k + 3)
    t = np.arange(n) / k
    i = t.astype(int); f = (1 - np.cos(np.pi * (t - i))) / 2
    return knots[i] * (1 - f) + knots[i + 1] * f


def affine(s, tx, ty, rot=0.0):
    M = cv2.getRotationMatrix2D((352, 198), rot, s)
    M[0, 2] += tx - (704 - W) / 2
    M[1, 2] += ty - (396 - H) / 2
    return M


def variants(n, fps):
    t = np.arange(n) / fps
    v = {}
    v["static"] = (lambda i: affine(1, 0, 0), "S")
    sx, sy = noise(n, fps, 5, 0.25), noise(n, fps, 5, 0.25)
    v["static_tiny_sway"] = (lambda i: affine(1, sx[i], sy[i]), "S")          # <=~0.5px 抖动: 风吹/杆子微颤, 视为固定
    for name, total in (("drift_0p5pct", 0.5), ("drift_1pct", 1.0), ("drift_2pct", 2.0), ("drift_5pct", 5.0)):
        d = total / 100 * W * t / t[-1]                                        # 30s 内单向累计漂移
        v[name] = (lambda i, d=d: affine(1, d[i], 0), "S" if total <= 0.5 else "A" if total <= 1.0 else "M")
    for name, total in (("zoom_1pct", 0.01), ("zoom_3pct", 0.03), ("zoom_8pct", 0.08)):
        z = 1 + total * t / t[-1]
        v[name] = (lambda i, z=z: affine(z[i], 0, 0), "A" if total <= 0.01 else "M")
    for name, amp in (("shake_0p7px", 0.7), ("shake_1p5px", 1.5), ("shake_4px", 4.0)):
        a, b, c = noise(n, fps, 4, amp), noise(n, fps, 4, amp), noise(n, fps, 4, amp)
        v[name] = (lambda i, a=a, b=b, c=c, amp=amp: affine(1, a[i], b[i], c[i] * 0.03), "A" if amp < 1 else "M")
    # 云台巡航: 平移 -> 停住 -> 平移回来
    p = np.interp(t, [0, 6, 12, 18, 24, 30], [0, 0, 70, 70, 0, 0])
    v["ptz_patrol"] = (lambda i: affine(1, p[i], 0), "M")
    # 短暂一次碰撞: 5s 处相机被碰歪 12px 后保持
    b = np.where(t > 15, 12.0, 0.0)
    v["bump_once_12px"] = (lambda i: affine(1, b[i], 0.4 * b[i]), "M")
    # 画面中有大面积树叶/水面式的高频纹理运动, 机位固定
    v["static_busy_texture"] = (lambda i: affine(1, 0, 0), "S")
    return v


def encode(path, frames, fps, crf=27):
    p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps),
                          "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", path],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()


def main():
    os.makedirs(OUT, exist_ok=True)
    labels = {}
    for bname, (path, fps) in BASES.items():
        if not os.path.exists(path):
            print("missing", path, file=sys.stderr); continue
        fr = load(path, fps)
        n = len(fr)
        for name, (M, lab) in variants(n, fps).items():
            def gen():
                for i in range(n):
                    f = cv2.warpAffine(fr[i], M(i), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                    if name == "static_busy_texture":
                        f = np.clip(f.astype(np.float32) + 10 * np.sin(np.arange(W)[None, :, None] * 0.7 + i * 1.3) * rng.random((H, W, 1)), 0, 255).astype(np.uint8)
                    yield f
            fn = f"{bname}_{name}.mp4"
            encode(f"{OUT}/{fn}", gen(), fps)
            labels[fn] = {"S": "STATIC_WITH_MOTION", "M": "NOT_STATIC", "A": "AMBIGUOUS"}[lab]
            print("wrote", fn, file=sys.stderr)
    json.dump(labels, open(f"{OUT}/labels.json", "w"), indent=1)


if __name__ == "__main__":
    main()
