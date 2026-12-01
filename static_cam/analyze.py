"""视频级流程: 解码采样 -> 逐对帧估计 -> 汇总判定。支持按时间分段多进程并行。"""
from __future__ import annotations

import multiprocessing as mp
import os
import resource
import time
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .config import Config
from .motion import CHAOTIC, CUT, FEW, OK, PairEstimator, PairResult

# ----------------------------------------------------------------------
# 标签
STATIC_WITH_MOTION = "STATIC_WITH_MOTION"  # 理想: 机位固定 + 画面内有运动 (典型监控)
STATIC_FROZEN = "STATIC_FROZEN"            # 机位固定 + 画面几乎不动 (疑似静态图/空场景)
CAMERA_MOVING = "CAMERA_MOVING"            # 机位疑似移动 (平移/缩放/手持/漂移)
SCENE_CUTS = "SCENE_CUTS"                  # 含镜头切换 (剪辑片)
UNDETERMINED = "UNDETERMINED"              # 纹理不足, 无法判断


@dataclass
class VideoReport:
    path: str
    label: str
    is_static_camera: bool
    has_scene_motion: bool
    camera_motion_type: str          # NONE / PAN_TILT / ZOOM / HANDHELD_SHAKE / SLOW_DRIFT / MIXED / ...
    static_confidence: float
    metrics: dict
    windows: list[dict]
    timing: dict
    pairs: list[dict] | None = None

    def to_dict(self):
        d = asdict(self)
        if d["pairs"] is None:
            del d["pairs"]
        return d


# ----------------------------------------------------------------------
# 解码
def probe(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"无法打开视频: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1 or fps > 1000:
        fps = 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h


def _work_size(w: int, h: int, cfg: Config):
    ww = min(cfg.work_width, w)
    hh = max(16, int(round(h * ww / w / 2)) * 2)
    return ww, hh


def _segment_worker(args):
    """处理采样序号 [s0, s1] (含两端), 返回 s0+1..s1 的 PairResult 及耗时。"""
    path, cfg, s0, s1, step, fps, w, h = args
    if cfg.workers != 1:
        cv2.setNumThreads(1)
    ww, hh = _work_size(w, h, cfg)
    cap = cv2.VideoCapture(path)
    f0 = int(round(s0 * step))
    if f0 > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    est = PairEstimator(cfg, (hh, ww))
    out: list[PairResult] = []
    t_dec = t_alg = 0.0
    k = s0
    fidx = f0
    target = f0
    interp = cv2.INTER_AREA
    while k <= s1:
        t0 = time.perf_counter()
        ok = cap.grab()
        if not ok:
            break
        if fidx == target:
            ok, frame = cap.retrieve()
            if not ok:
                break
            small = cv2.resize(frame, (ww, hh), interpolation=interp)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
            t1 = time.perf_counter()
            t_dec += t1 - t0
            r = est.update(gray, target / fps)
            t_alg += time.perf_counter() - t1
            if r is not None:
                out.append(r)
            k += 1
            target = int(round(k * step))
        else:
            t_dec += time.perf_counter() - t0
        fidx += 1
    cap.release()
    return out, t_dec, t_alg, fidx - f0


# ----------------------------------------------------------------------
def analyze_video(path: str, cfg: Config | None = None, keep_pairs: bool = False) -> VideoReport:
    cfg = cfg or Config()
    t_start = time.perf_counter()
    fps, nframes, w, h = probe(path)
    step = max(1.0, fps / cfg.sample_fps)
    if nframes <= 0:
        nframes = int(fps * 3600)  # 未知长度: 读到尽头为止
    if cfg.max_seconds:
        nframes = min(nframes, int(cfg.max_seconds * fps))
    n_samples = int((nframes - 1) / step) + 1
    if n_samples < 2:
        raise ValueError("视频太短, 采样帧少于 2")

    workers = cfg.workers
    if workers <= 0:
        workers = max(1, min(os.cpu_count() or 1, 8, n_samples // 24))
    workers = max(1, min(workers, n_samples - 1))
    bounds = np.linspace(0, n_samples - 1, workers + 1).round().astype(int)
    jobs = [(path, cfg, int(bounds[i]), int(bounds[i + 1]), step, fps, w, h)
            for i in range(workers) if bounds[i + 1] > bounds[i]]

    if len(jobs) == 1:
        res = [_segment_worker(jobs[0])]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(len(jobs)) as pool:
            res = pool.map(_segment_worker, jobs, chunksize=1)

    pairs: list[PairResult] = [p for r in res for p in r[0]]
    pairs.sort(key=lambda p: p.t)
    wall = time.perf_counter() - t_start
    frames_decoded = sum(r[3] for r in res)
    rss = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1024.0
    timing = dict(
        wall_s=round(wall, 3),
        workers=len(jobs),
        decode_cpu_s=round(sum(r[1] for r in res), 3),
        algo_cpu_s=round(sum(r[2] for r in res), 3),
        src_frames_covered=frames_decoded,
        src_fps_throughput=round(frames_decoded / wall, 1),
        sampled_frames=len(pairs) + 1,
        sampled_fps_throughput=round((len(pairs) + 1) / wall, 1),
        peak_rss_mb_max_proc=round(rss, 1),
        algo_ms_per_pair=round(1000 * sum(r[2] for r in res) / max(1, len(pairs)), 2),
    )
    rep = classify(pairs, cfg, work_w=_work_size(w, h, cfg)[0])
    rep.path = path
    rep.timing = timing
    rep.metrics.update(duration_s=round(nframes / fps, 2), src_fps=round(fps, 2),
                       resolution=f"{w}x{h}", n_pairs=len(pairs))
    if keep_pairs:
        rep.pairs = [asdict(p) for p in pairs]
    return rep


# ----------------------------------------------------------------------
def _traj_ok(p: PairResult) -> bool:
    """哪些对帧的运动估计可信, 可累积进轨迹。机位判为在动但内点率低(多半是前景物体
    主导了 RANSAC, 如手/人突然入画)的对帧不可信 -- 否则单次遮挡就能累积出虚假的缩放/漂移。"""
    return p.status == OK and (not p.moved or p.inlier_ratio >= 0.5)


def _trajectory(pairs: list[PairResult]):
    tx = np.array([p.tx if _traj_ok(p) else 0.0 for p in pairs])
    ty = np.array([p.ty if _traj_ok(p) else 0.0 for p in pairs])
    ls = np.array([p.ls if _traj_ok(p) else 0.0 for p in pairs])
    return np.cumsum(tx), np.cumsum(ty), np.cumsum(ls)


def _range(a: np.ndarray) -> float:
    return float(a.max() - a.min()) if len(a) else 0.0


def _win_range(a: np.ndarray, win: int) -> float:
    """长度 win 的滑动窗口内 (max-min) 的最大值。

    长视频里逐对帧估计的微小偏置会随时间累积成\"虚假漂移\"(随机游走/系统偏差),
    所以漂移/缩放只在一个有限时间窗内度量, 而不是整段视频的总范围。"""
    n = len(a)
    if n <= win:
        return _range(a)
    stride = max(1, win // 4)
    best = 0.0
    for i in list(range(0, n - win + 1, stride)) + [n - win]:
        seg = a[i:i + win]
        best = max(best, float(seg.max() - seg.min()))
    return best


def classify(pairs: list[PairResult], cfg: Config, work_w: int) -> VideoReport:
    n = len(pairs)
    W = float(work_w)
    valid = [p for p in pairs if p.status in (OK, CHAOTIC)]
    cuts = sum(p.status == CUT for p in pairs)
    valid_frac = len(valid) / max(1, n)
    moved_frac = (sum(p.moved for p in valid) / len(valid)) if valid else 0.0

    cx, cy, cl = _trajectory(pairs)
    # 轨迹范围: 用 [0, 轨迹] 一起算, 即包含起点
    cx0, cy0, cl0 = (np.concatenate([[0.0], a]) for a in (cx, cy, cl))
    win = max(8, int(cfg.drift_window_s * cfg.sample_fps))
    drift_pct = 100.0 * max(_win_range(cx0, win), _win_range(cy0, win)) / W
    zoom_range = _win_range(cl0, win)

    shifts = np.array([np.hypot(p.tx, p.ty) for p in valid]) if valid else np.zeros(1)
    jitter_rms_pct = 100.0 * float(np.sqrt(np.mean(shifts ** 2))) / W
    trans_path = float(shifts.sum())
    zoom_path = float(sum(abs(p.ls) for p in valid)) * W / 2
    net = float(np.hypot(cx[-1], cy[-1])) if n else 0.0
    net_ratio = net / trans_path if trans_path > 1e-6 else 0.0

    # 活动: 只统计机位未动的对帧 (机位动时画面差异全是自身运动造成)
    still = [p for p in valid if not p.moved]
    act_frac = (sum(p.act >= cfg.act_pair_thr for p in still) / len(still)) if still else 0.0
    mean_act = float(np.mean([p.act for p in still])) if still else 0.0

    # ---- 机位判定 ----
    n_moved = sum(p.moved for p in valid)
    r_m = moved_frac / cfg.moved_frac_moving if n_moved >= cfg.min_moved_pairs else 0.0
    r_d = drift_pct / cfg.drift_pct
    r_z = zoom_range / cfg.zoom_drift
    ratio = max(r_m, r_d, r_z)
    camera_moving = ratio >= 1.0
    static_conf = 0.0 if camera_moving else float(np.clip(1.0 - ratio, 0.0, 1.0))

    # ---- 运动类型 ----
    mtype = "NONE"
    if camera_moving:
        z_share = zoom_path / (zoom_path + trans_path + 1e-9)
        if r_z >= 1.0 and z_share > 0.55:
            mtype = "ZOOM"
        elif z_share > 0.25 and zoom_path > 0 and r_z >= 0.6:
            mtype = "MIXED"
        elif net_ratio >= 0.45:
            slow = (moved_frac < cfg.moved_frac_moving)
            mtype = "SLOW_DRIFT" if slow else "PAN_TILT"
        else:
            mtype = "HANDHELD_SHAKE"

    has_motion = act_frac >= cfg.frozen_active_frac

    # ---- 标签 ----
    if cuts >= 1 and (cuts >= 2 or cuts / max(1, n) >= 0.01):
        label = SCENE_CUTS
    elif valid_frac < cfg.min_valid_frac:
        label = UNDETERMINED
    elif camera_moving:
        label = CAMERA_MOVING
    elif has_motion:
        label = STATIC_WITH_MOTION
    else:
        label = STATIC_FROZEN
    is_static = label in (STATIC_WITH_MOTION, STATIC_FROZEN)

    # ---- 窗口级 ----
    windows = []
    if n:
        wid = np.array([int(p.t // cfg.window_s) for p in pairs])
        for k in sorted(set(wid.tolist())):
            idx = np.flatnonzero(wid == k)
            wp = [pairs[i] for i in idx]
            wv = [p for p in wp if p.status in (OK, CHAOTIC)]
            if not wv:
                windows.append(dict(t0=k * cfg.window_s, label="UNDETERMINED"))
                continue
            mf = sum(p.moved for p in wv) / len(wv)
            wd = 100 * max(_range(np.concatenate([[0], cx[idx]])), _range(np.concatenate([[0], cy[idx]]))) / W
            ws = [p for p in wv if not p.moved]
            wa = (sum(p.act >= cfg.act_pair_thr for p in ws) / len(ws)) if ws else 0.0
            moving = mf >= cfg.moved_frac_moving or wd >= cfg.drift_pct * 0.6
            wl = ("CAMERA_MOVING" if moving else
                  "STATIC_WITH_MOTION" if wa >= cfg.frozen_active_frac else "STATIC_FROZEN")
            windows.append(dict(t0=k * cfg.window_s, label=wl, moved_frac=round(mf, 3),
                                drift_pct=round(wd, 2), active_frac=round(wa, 3)))

    metrics = dict(
        moved_frac=round(moved_frac, 4),
        drift_pct=round(drift_pct, 3),
        zoom_range=round(zoom_range, 4),
        jitter_rms_pct=round(jitter_rms_pct, 4),
        net_ratio=round(net_ratio, 3),
        active_frac=round(act_frac, 4),
        mean_activity=round(mean_act, 5),
        valid_frac=round(valid_frac, 3),
        scene_cuts=int(cuts),
    )
    return VideoReport("", label, is_static, bool(has_motion), mtype,
                       round(static_conf, 3), metrics, windows, {})
