# static-cam-detector

判断一段视频是否为"固定机位监控类视频":按低帧率(默认 2fps)采样,用轻量 CV 算法(稀疏 LK 光流 + 网格鲁棒统计 + RANSAC 相似变换)估计机位运动,**不需要任何深度模型**。

输出标签:

| label | 含义 |
|---|---|
| `STATIC_WITH_MOTION` | 机位固定且画面内有运动 (理想监控视频) |
| `STATIC_FROZEN` | 机位固定且画面几乎不动 (静态图/空场景) |
| `CAMERA_MOVING` | 机位疑似移动: `PAN_TILT / ZOOM / HANDHELD_SHAKE / SLOW_DRIFT / MIXED` |
| `SCENE_CUTS` | 含镜头切换 (剪辑片, 也包括快速摇镜头时光流失效的情况) |
| `UNDETERMINED` | 纹理不足, 无法判断 |

`is_static_camera = label ∈ {STATIC_WITH_MOTION, STATIC_FROZEN}`。

## 用法

```bash
pip install -r requirements.txt
python -m static_cam video.mp4 [dir ...] -v [--fps 2] [--workers 8] [--json out.json --details]
```

## 算法要点

1. 解码按时间分段多进程并行 (`grab()` 跳帧, 只对采样帧 `retrieve`+缩放到 320 宽灰度)。
2. 每对相邻采样帧: 4x4 网格各取角点 → 前后向 LK 跟踪并剔除不一致点 → 统计**每个格子位移中位数**。
   机位不动时背景格子位移≈0 (即便有人车在动); 机位动时所有格子都有位移。
   LK 失效的格子用零位移 NCC 作补充证据。
3. 机位在动时用 RANSAC 相似变换描述 (平移/缩放/旋转); 机位不动时也在静止格点上拟合,
   把每对帧低于阈值的微小量累积成轨迹, 用于发现慢速漂移 / 慢速变焦。
4. 视频级判定: 机位运动对帧占比、**滑动窗口内**(120s) 累积漂移范围、累积缩放范围, 三者任一超限即判为机位在动。
5. 切镜 vs 遮挡: 画面整体剧变的对帧先"挂起", 锚点帧(事件前最后稳定帧)冻结;
   之后只要有"机位未动"的帧与锚点在 8x8 网格上大部分吻合, 就认定是前景遮挡(人/车挡镜头、遮挡物滑入滑出),
   挂起的对帧不计入机位运动; 若新画面稳定且与锚点完全无重合(或超过 10s 不回来), 才确认为切镜/机位被挪动。

阈值全在 `static_cam/config.py`, 像素阈值按 320 宽为基准自动缩放。

## 测试与实测结果

```bash
python scripts/make_testset.py      # 合成集 1: vtest + 各种已知机位运动/压力用例 (data/synth)
bash scripts/fetch_real.sh          # 真实素材 (Pexels) -> data/raw
python scripts/make_testset2.py     # 合成集 2: 另外两段真实固定机位 (高速公路/街道) + 不同幅度运动 (data/synth2)
python scripts/evaluate.py          # 评估: 二分类 "是否固定机位" 准确率
python scripts/pairs.py video.mp4   # 单视频逐对帧明细 (调试)
python scripts/contact_sheet.py out.jpg v1 v2 ...  # 抽帧拼图, 人工核对标签
```

* 合成集 1 (24 个, 含遮挡扫过/遮挡停留/夜间噪声/时钟叠加层/曝光突变/快速切镜) 与
  合成集 2 (两个新底片 × 15 种幅度) 以及 24 个真实视频(人工核对标签 `scripts/real_labels.json`),
  **不含边界/存疑样本共 67 个: 二分类准确率 100%**。
* 存疑样本 (标签为 A, 不计分, 单独展示): 恰在边界上的幅度 (1% 漂移 / 1% 变焦 / 0.7px 抖动),
  以及两段真实素材 —— 一段人群极度密集、近景行人整幅遮挡镜头(判为 SCENE_CUTS), 一段桥上架设、持续 ~1px 抖动的交通摄像头(判为运动)。
  这些都是"主观边界", 灵敏度由 `drift_pct / moved_px / moved_frac_moving` 控制。
* 吞吐 (4 核沙箱): 1080p 5 分钟 H.264 视频 5.9s 完成 (**采样帧 ~104 fps, 源帧 1300 fps**), 峰值 RSS ~100MB/进程;
  640x360 30 分钟视频 9.7s (采样帧 ~375 fps)。4K 瓶颈完全在解码 (~80 源帧/s/4核, 约 7 采样帧/s), 算法本身 ~5-9 ms/对帧/核。

## 已知局限

* 固定机位 + 持续整屏遮挡 (极密集人群) 会被判为切镜, 属于单靠两帧光流无法区分的情形。
* 摇镜头/快速运动时 2fps 下光流失效会被归为 `SCENE_CUTS` 而非 `PAN_TILT` (二分类结论不受影响)。
* 机位运动的"幅度边界"(风吹微抖 vs 手持) 本质主观, 见上。
