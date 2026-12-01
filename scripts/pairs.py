#!/usr/bin/env python3
"""打印单个视频逐对帧明细 (调试用): pairs.py video [--fps 2]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from static_cam import Config, analyze_video
r = analyze_video(sys.argv[1], Config(workers=1), keep_pairs=True)
print(r.label, r.metrics)
for p in r.pairs:
    print(f"{p['t']:6.1f} {p['status']:8s} mv={int(p['moved'])} tx={p['tx']:6.2f} ty={p['ty']:6.2f} ls={p['ls']:7.4f} sf={p['static_frac']:.2f} nv={p['n_valid']:4d} inl={p['inlier_ratio']:.2f} act={p['act']:.4f} mad={p['mad']:5.1f}")
