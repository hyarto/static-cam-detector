"""相邻采样帧之间的机位运动估计 (稀疏 LK 光流 + 网格鲁棒统计 + RANSAC 相似变换)。

思路:
  1. 在上一帧按 4x4 网格各取若干 Shi-Tomasi 角点 (均匀分布, 避免都落在运动目标上)
  2. 金字塔 LK 前向 + 后向跟踪, 用前后向误差剔除不可靠点
  3. 机位不动的判据: "位移≈0 的格子占比"。机位固定时, 即便有人/车在动,
     背景格子仍几乎零位移; 机位在动时则整幅画面所有格子都有位移。
     (对角落水印/台标/黑边也鲁棒: 它们只占极少格子)
  4. 机位在动时, 用 RANSAC 相似变换(平移+旋转+缩放, 以画面中心为原点) 描述运动类型
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config

OK, FEW, CUT, CHAOTIC = "ok", "few", "cut", "chaotic"


@dataclass
class PairResult:
    t: float                # 当前帧时间戳(秒)
    status: str             # ok / few / cut / chaotic
    moved: bool             # 机位是否移动
    tx: float = 0.0         # 以工作分辨率像素计, 画面中心位移
    ty: float = 0.0
    ls: float = 0.0         # log(scale)
    rot: float = 0.0        # 弧度
    static_frac: float = 0.0
    n_valid: int = 0
    inlier_ratio: float = 0.0
    act: float = 0.0        # 变化像素占比
    mad: float = 0.0        # 平均绝对差


class PairEstimator:
    def __init__(self, cfg: Config, shape_hw: tuple[int, int]):
        self.cfg = cfg
        h, w = shape_hw
        self.h, self.w = h, w
        self.center = np.array([w / 2.0, h / 2.0], np.float32)
        gx, gy = cfg.grid
        self.cells = []
        for j in range(gy):
            for i in range(gx):
                x0, x1 = i * w // gx, (i + 1) * w // gx
                y0, y1 = j * h // gy, (j + 1) * h // gy
                self.cells.append((x0, y0, x1, y1))
        # 锚点比对用更细的 8x8 网格: 部分遮挡时比例分辨率更高 (4x4 时一格就是 6%)
        self.acells = [(i * w // 8, j * h // 8, (i + 1) * w // 8, (j + 1) * h // 8)
                       for j in range(8) for i in range(8)]
        self.lk = dict(
            winSize=(cfg.lk_win, cfg.lk_win),
            maxLevel=cfg.lk_levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self.prev: np.ndarray | None = None
        self.prev_blur: np.ndarray | None = None
        self.sc = w / 320.0
        self.anchor: np.ndarray | None = None
        self.pending: list[PairResult] = []
        self.pending_age = 0
        self.settle = 0

    # ------------------------------------------------------------------
    def _detect(self, gray: np.ndarray):
        pts, cid = [], []
        # 边界留 6px 避免角点贴边 LK 失败
        m = 6
        for k, (x0, y0, x1, y1) in enumerate(self.cells):
            x0m, y0m = max(x0, m), max(y0, m)
            x1m, y1m = min(x1, self.w - m), min(y1, self.h - m)
            roi = gray[y0m:y1m, x0m:x1m]
            c = cv2.goodFeaturesToTrack(
                roi, self.cfg.pts_per_cell, 0.02, max(4, int(6 * self.sc)), blockSize=5
            )
            if c is None:
                continue
            c = c.reshape(-1, 2) + np.array([x0m, y0m], np.float32)
            pts.append(c)
            cid.append(np.full(len(c), k, np.int32))
        if not pts:
            return None, None
        return np.concatenate(pts).astype(np.float32), np.concatenate(cid)

    # ------------------------------------------------------------------
    def _match_anchor(self, blur: np.ndarray) -> float:
        """当前帧与"最近稳定帧"零位移 NCC 一致的格子占比(只统计有纹理的格子)。"""
        if self.anchor is None:
            return 0.0
        n = good = 0
        for x0, y0, x1, y1 in self.acells:
            pc, cc = self.anchor[y0:y1, x0:x1], blur[y0:y1, x0:x1]
            if pc.std() < self.cfg.ncc_min_std or cc.std() < self.cfg.ncc_min_std:
                continue
            n += 1
            good += float(cv2.matchTemplate(cc, pc, cv2.TM_CCOEFF_NORMED)[0, 0]) > 0.9
        return good / n if n else 0.0

    def update(self, gray: np.ndarray, t: float) -> PairResult | None:
        """输入新的采样帧(灰度, 工作分辨率), 返回与上一采样帧之间的结果。第一帧返回 None。

        镜头切换 / 大面积遮挡 / 遮挡物滑入滑出 都会产生"整幅画面剧烈变化"的对帧 (称为可疑对帧):
          * CUT 候选; 或 "判为机位在动 + 差异很大 + 内点率低" (大块前景整体平移, 被当成机位平移)。
        可疑对帧先挂起, 同时锚点帧(可疑事件前最后一个稳定帧)冻结。之后:
          * 某个\"机位未动\"的帧与锚点大部分格子重新吻合 => 只是前景遮挡, 挂起的对帧改判 FEW
            (不计入机位运动, 也不进入轨迹);
          * 新画面稳定 >= anchor_settle_s 且与锚点几乎无重合, 或挂起超过 anchor_hold_s
            => 确认为真实变化(切镜/机位被挪动), 锚点换成新画面。
        """
        cfg = self.cfg
        r = self._pair(gray, t)
        blur = self.prev_blur
        if r is None:
            self.anchor = blur  # 第一帧先当锚点
            return None
        stable = r.status == OK and not r.moved and r.static_frac >= 0.5
        suspect = r.status == CUT or (
            r.status in (OK, CHAOTIC) and r.moved and r.mad > cfg.cut_mad and r.inlier_ratio < 0.8)
        if suspect:
            self.pending.append(r)
            self.settle = 0
            return r
        if self.pending:
            self.pending_age += 1
            self.settle = self.settle + 1 if stable else 0
            m = self._match_anchor(blur) if (not r.moved or self.settle) else 0.0
            if m >= cfg.anchor_match_frac and not r.moved:
                for p in self.pending:
                    p.status, p.moved = FEW, False
                self.pending, self.pending_age, self.settle = [], 0, 0
            elif ((self.settle >= cfg.anchor_settle_s * cfg.sample_fps and m < cfg.anchor_gone_frac)
                  or self.pending_age >= cfg.anchor_hold_s * cfg.sample_fps):
                self.pending, self.pending_age, self.settle = [], 0, 0  # 确认为真实变化
                self.anchor = blur
        elif stable:
            self.anchor = blur
        return r

    def _pair(self, gray: np.ndarray, t: float) -> PairResult | None:
        cfg = self.cfg
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        prev, prev_blur = self.prev, self.prev_blur
        self.prev, self.prev_blur = gray, blur
        if prev is None:
            return None

        # ---- 前景活动 / 整体差异 (与机位运动解耦, 开销很小) ----
        diff = cv2.absdiff(blur, prev_blur)
        act = cv2.countNonZero(diff > cfg.act_pix_thr) / diff.size
        mad = float(cv2.mean(diff)[0])

        pts0, cid = self._detect(prev)
        n_det = 0 if pts0 is None else len(pts0)
        if n_det < cfg.min_tracks:
            return PairResult(t, FEW, False, n_valid=0, act=act, mad=mad)

        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts0, None, **self.lk)
        p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, **self.lk)
        fb = np.linalg.norm(p0b - pts0, axis=1)
        ok = (st1[:, 0] == 1) & (st2[:, 0] == 1) & (fb < cfg.scaled(cfg.fb_err_px))
        n_valid = int(ok.sum())
        valid_frac = n_valid / n_det

        a, b, c = pts0[ok], p1[ok], cid[ok]
        flow = b - a
        mag = np.hypot(flow[:, 0], flow[:, 1])

        # ---- 网格鲁棒统计: 静止格占比 ----
        ncell = len(self.cells)
        cnt = np.bincount(c, minlength=ncell) if n_valid else np.zeros(ncell, int)
        sthr = cfg.scaled(cfg.static_flow_px)
        static_cells, n_eval = [], 0
        lk_static = []
        for k in range(ncell):
            if cnt[k] >= 3:
                n_eval += 1
                if np.median(mag[c == k]) < sthr:
                    static_cells.append(k)
                    lk_static.append(k)
            else:
                # LK 在该格失效(大面积前景遮挡/闪烁/切镜): 用零位移 NCC 作补充证据
                x0, y0, x1, y1 = self.cells[k]
                pc = prev_blur[y0:y1, x0:x1]
                cc = blur[y0:y1, x0:x1]
                if pc.std() < cfg.ncc_min_std or cc.std() < cfg.ncc_min_std:
                    continue
                n_eval += 1
                if float(cv2.matchTemplate(cc, pc, cv2.TM_CCOEFF_NORMED)[0, 0]) > cfg.ncc_static:
                    static_cells.append(k)
        static_frac = len(static_cells) / n_eval if n_eval else 0.0

        if valid_frac < cfg.cut_valid_frac and mad > cfg.cut_mad and static_frac < cfg.cut_static_frac:
            return PairResult(t, CUT, True, n_valid=n_valid, act=act, mad=mad)
        if n_eval < cfg.min_cells:
            return PairResult(t, FEW, False, n_valid=n_valid, act=act, mad=mad)

        if static_frac >= cfg.static_cell_frac:
            # 机位不动: 只用 LK 静止格内的点估计残余微小位移 (用于累积轨迹/抖动统计)
            sel = np.isin(c, lk_static) if lk_static else np.zeros(len(c), bool)
            tx = ty = ls = rot = 0.0
            if sel.sum() >= 8:
                # 在静止格的点上拟合相似变换: 能捕捉每对帧都低于阈值的缓慢缩放/旋转/平移,
                # 这些微小量会累积到轨迹中 (慢速变焦/漂移检测)
                M, _ = cv2.estimateAffinePartial2D(
                    a[sel] - self.center, b[sel] - self.center, method=cv2.RANSAC,
                    ransacReprojThreshold=cfg.scaled(0.5), maxIters=100, confidence=0.99)
                if M is not None:
                    ls = float(np.log(max(float(np.hypot(M[0, 0], M[1, 0])), 1e-6)))
                    rot = float(np.arctan2(M[1, 0], M[0, 0]))
                    tx, ty = float(M[0, 2]), float(M[1, 2])
            elif sel.any():
                tx, ty = (float(v) for v in np.median(flow[sel], axis=0))
            return PairResult(t, OK, False, tx, ty, ls, rot, static_frac, n_valid, 1.0, act, mad)
        if n_valid < cfg.min_tracks:
            return PairResult(t, FEW, False, n_valid=n_valid, act=act, mad=mad)

        # ---- 机位在动: 相似变换 ----
        ac, bc = a - self.center, b - self.center
        M, inl = cv2.estimateAffinePartial2D(
            ac, bc, method=cv2.RANSAC,
            ransacReprojThreshold=cfg.scaled(cfg.ransac_px), maxIters=300, confidence=0.99,
        )
        if M is None:
            return PairResult(t, CHAOTIC, True, static_frac=static_frac, n_valid=n_valid, act=act, mad=mad)
        inl_ratio = float(inl.mean())
        s = float(np.hypot(M[0, 0], M[1, 0]))
        ls = float(np.log(max(s, 1e-6)))
        rot = float(np.arctan2(M[1, 0], M[0, 0]))
        tx, ty = float(M[0, 2]), float(M[1, 2])
        shift = float(np.hypot(tx, ty))
        # RANSAC 结果几乎为零(例如全局弱抖动被噪声主导): 不算机位运动
        moved = (
            shift >= cfg.scaled(cfg.moved_px)
            or abs(ls) >= cfg.moved_log_scale
            or abs(rot) * (self.w / 2) >= cfg.scaled(cfg.moved_px)
        )
        if moved and n_valid < cfg.moved_min_tracks and shift < cfg.scaled(cfg.moved_weak_px):
            # 证据不足(跟踪点太少 + 位移很小, 常见于大面积前景遮挡): 视为无法判定
            return PairResult(t, FEW, False, n_valid=n_valid, act=act, mad=mad)
        status = OK if inl_ratio >= 0.35 else CHAOTIC
        return PairResult(t, status, moved, tx, ty, ls, rot, static_frac, n_valid, inl_ratio, act, mad)
