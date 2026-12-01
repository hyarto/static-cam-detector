from __future__ import annotations

import argparse
import json
import os
import sys

from .analyze import analyze_video
from .config import Config

VEXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".ts", ".m4v", ".wmv"}


def collect(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for r, _, fs in os.walk(p):
                out += [os.path.join(r, f) for f in sorted(fs) if os.path.splitext(f)[1].lower() in VEXT]
        else:
            out.append(p)
    return sorted(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="static_cam", description="判断视频是否为固定机位(监控类)视频")
    ap.add_argument("inputs", nargs="+", help="视频文件或目录")
    ap.add_argument("--fps", type=float, default=2.0, help="采样帧率 (默认 2)")
    ap.add_argument("--width", type=int, default=320, help="工作分辨率宽度 (默认 320)")
    ap.add_argument("--workers", type=int, default=0, help="并行进程数, 0=自动 (默认), 1=单进程")
    ap.add_argument("--max-seconds", type=float, default=None, help="只分析前 N 秒")
    ap.add_argument("--json", metavar="FILE", help="把完整结果写入 JSON 文件")
    ap.add_argument("--details", action="store_true", help="JSON 中包含逐对帧明细")
    ap.add_argument("-v", "--verbose", action="store_true", help="打印窗口级结果与耗时")
    a = ap.parse_args(argv)

    cfg = Config(sample_fps=a.fps, work_width=a.width, workers=a.workers, max_seconds=a.max_seconds)
    files = collect(a.inputs)
    reports = []
    print(f"{'file':40s} {'label':20s} {'motion':15s} moved%  drift%  act%  cuts  wall  srcFPS")
    for f in files:
        try:
            r = analyze_video(f, cfg, keep_pairs=a.details)
        except Exception as e:  # noqa: BLE001
            print(f"{os.path.basename(f):40s} ERROR {e}", file=sys.stderr)
            continue
        reports.append(r.to_dict())
        m, t = r.metrics, r.timing
        print(f"{os.path.basename(f)[:40]:40s} {r.label:20s} {r.camera_motion_type:15s} "
              f"{100*m['moved_frac']:5.1f}  {m['drift_pct']:6.2f}  {100*m['active_frac']:4.1f}  "
              f"{m['scene_cuts']:4d}  {t['wall_s']:5.1f}  {t['src_fps_throughput']:6.1f}")
        if a.verbose:
            print("   timing:", t)
            print("   windows:", " ".join(f"{w['t0']:.0f}s:{w['label'][:6]}" for w in r.windows))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(reports, fh, ensure_ascii=False, indent=1)
    return 0
