#!/usr/bin/env python3
"""在带标签的测试集上评估: 合成集 (data/synth/labels.json) + 真实集 (data/real/{static,moving})。

指标: 二分类 "是否固定机位" 准确率; 精确标签匹配; 吞吐/内存。
用法: python scripts/evaluate.py [--workers N] [--fps 2] [--json results/eval.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from static_cam import Config, analyze_video  # noqa: E402

STATIC_LABELS = {"STATIC_WITH_MOTION", "STATIC_FROZEN"}


def cases():
    out = []
    lp = "data/synth/labels.json"
    if os.path.exists(lp):
        for k, v in json.load(open(lp)).items():
            out.append((f"data/synth/{k}", v, "synth"))
    lp2 = "data/synth2/labels.json"
    if os.path.exists(lp2):
        for k, v in json.load(open(lp2)).items():
            out.append((f"data/synth2/{k}", v, "synth2"))
    lp = "scripts/real_labels.json"
    if os.path.exists(lp):  # 真实素材 (scripts/fetch_real.sh 下载); S/M/A 见 json 说明
        for k, v in json.load(open(lp)).items():
            f = f"data/raw/{k}"
            if k.startswith("_") or not os.path.exists(f):
                continue
            out.append((f, {"S": "STATIC_WITH_MOTION", "M": "NOT_STATIC", "A": "AMBIGUOUS"}[v], "real"))
    if os.path.exists("data/src/vtest.avi"):
        out.append(("data/src/vtest.avi", "STATIC_WITH_MOTION", "real"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    cfg = Config(sample_fps=a.fps, workers=a.workers)
    rows, ok_bin, ok_exact, n = [], 0, 0, 0
    print(f"{'video':32s} {'expect':20s} {'got':20s} {'type':15s} {'moved%':>6s} {'drift%':>7s} {'zoom':>6s} bin  wall")
    for path, exp, kind in cases():
        r = analyze_video(path, cfg)
        exp_static = exp in STATIC_LABELS
        m = r.metrics
        if exp == "AMBIGUOUS":  # 不计分, 只展示
            print(f"{os.path.basename(path)[:32]:32s} {exp:20s} {r.label:20s} {r.camera_motion_type:15s} "
                  f"{100*m['moved_frac']:6.1f} {m['drift_pct']:7.2f} {m['zoom_range']:6.3f} --- {r.timing['wall_s']:5.1f}")
            continue
        b = r.is_static_camera == exp_static
        e = (r.label == exp) or (exp == "NOT_STATIC" and not r.is_static_camera)
        n += 1; ok_bin += b; ok_exact += e
        print(f"{os.path.basename(path)[:32]:32s} {exp:20s} {r.label:20s} {r.camera_motion_type:15s} "
              f"{100*m['moved_frac']:6.1f} {m['drift_pct']:7.2f} {m['zoom_range']:6.3f} {'OK ' if b else 'BAD'} {r.timing['wall_s']:5.1f}")
        rows.append(dict(path=path, expect=exp, kind=kind, report=r.to_dict()))
    print(f"\nbinary (is static camera) accuracy: {ok_bin}/{n} = {100*ok_bin/n:.1f}%")
    print(f"exact label match:                  {ok_exact}/{n} = {100*ok_exact/n:.1f}%")
    if a.json:
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        json.dump(rows, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
