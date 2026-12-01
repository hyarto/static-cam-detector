"""所有可调参数。

凡是以 `_px` 结尾的像素阈值,都是以 "工作分辨率宽度 = 320" 为基准给出的,
实际使用时会按 (work_width / 320) 自动缩放,所以改 work_width 不需要重调。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    # ---- 采样 / 解码 ----
    sample_fps: float = 2.0          # 目标采样帧率
    work_width: int = 320            # 送入算法的灰度图宽度(高度等比)
    max_seconds: float | None = None  # 只分析前 N 秒(None = 全部)
    workers: int = 0                 # 0 = 自动; 1 = 单进程

    # ---- 特征 / 跟踪 ----
    grid: tuple[int, int] = (4, 4)   # 空间网格(列, 行),保证特征分布均匀
    pts_per_cell: int = 14           # 每格最多角点数
    min_tracks: int = 24             # 有效跟踪点少于此值 => 该对帧"无法判定"
    min_cells: int = 3               # 至少有 3 个格子有 >=3 个有效点
    fb_err_px: float = 0.8           # 前后向光流一致性阈值
    lk_win: int = 17
    lk_levels: int = 3

    # ---- 单对帧 判定 ----
    static_flow_px: float = 0.30     # 格内中位位移小于该值 => 该格"静止"
    static_cell_frac: float = 0.40   # 静止格占比 >= 该值 => 本对帧机位不动
    ransac_px: float = 0.8           # 相似变换 RANSAC 内点阈值
    moved_px: float = 0.40           # (非静止格判定下)全局平移 >= 该值才算机位动
    moved_min_tracks: int = 40       # 小位移的"机位动"结论至少需要这么多有效跟踪点
    moved_weak_px: float = 1.0       # 位移小于此值视为"小位移"
    moved_log_scale: float = 0.004   # |log s| >= 该值算缩放
    cut_valid_frac: float = 0.25     # 有效跟踪占比低于此值且画面差异大 => 镜头切换
    cut_mad: float = 18.0            # 平均绝对差(0-255)
    cut_static_frac: float = 0.10    # 且 (LK静止 ∪ NCC静止) 格占比低于此值才算镜头切换
    ncc_static: float = 0.95         # LK 失效的格子: 零位移 NCC 高于此值视为静止
    anchor_match_frac: float = 0.30  # 切镜候选之后, 与切镜前稳定帧吻合的格子占比 >= 此值 => 实为遮挡
    anchor_hold_s: float = 10.0      # 切镜候选挂起上限(秒): 之后仍不回到锚点画面 => 确认切镜
    anchor_settle_s: float = 2.0     # 新画面稳定这么久且与锚点无重合 => 确认切镜
    anchor_gone_frac: float = 0.07   # 与锚点吻合格子占比低于此值 = "旧画面已完全消失"
    ncc_min_std: float = 5.0         # 格内灰度标准差低于此值(无纹理)不参与 NCC 判断

    # ---- 前景活动 ----
    act_pix_thr: int = 12            # 像素差阈值(模糊后)
    act_pair_thr: float = 0.0015     # 变化像素占比 >= 0.15% 视为该对帧"有运动"
    frozen_active_frac: float = 0.04  # 有运动的对帧占比 < 4% => 画面几乎静止

    # ---- 视频级判定 ----
    moved_frac_moving: float = 0.12  # 机位运动对帧占比 >= 12% => 机位在动
    min_moved_pairs: int = 3         # 至少 3 对帧确认机位动, 才按占比判定
    drift_pct: float = 1.2           # 累积轨迹范围 >= 画面宽度 1.2% => 缓慢漂移/平移
    drift_window_s: float = 120.0    # 漂移/缩放只在该时间窗内度量 (抑制长视频里微小偏置的累积)
    zoom_drift: float = 0.015        # 累积 |log scale| 范围
    window_s: float = 10.0           # 窗口级结果的窗口长度
    min_valid_frac: float = 0.35     # 可判定对帧占比低于此值 => UNDETERMINED

    def scaled(self, px: float) -> float:
        return px * self.work_width / 320.0
