#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单目物理弹道拟合（原型）：从 TrackNetV3 逐帧坐标拟合羽毛球 3D 轨迹与速度。

输入：一个 run 目录（含 metadata.json + tracknet_*_ball.csv）
输出：<run>/trajectory_fit/ 下的 trajectory_fit.json / trajectory_fit.csv / trajectory_fit_segNN.png

原理：
  1. 用 metadata.json 的球场四角求「标准球场平面 -> 图像」单应，按针孔模型
     （焦距 --focal，默认 0.72*图像宽）分解出相机 R,t 与球场坐标系下的相机位置 C；
  2. 观测为 TrackNet 的原视频像素坐标 (u, v)，逐段切分（缺帧过多或帧间跳变过大即断开，
     跳变通常对应击球瞬间或误检）；
  3. 对每段用「重力 + 二次空气阻力」弹道模型积分（RK4，240Hz）：
         dp/dt = v,  dv/dt = -g*ez - k*|v|*v
     模型投影到像素（针孔投影），与观测像素做最小二乘，拟合段起点 3D 位置与速度（6 参数）；
  4. 输出每段的起点速度、峰值速度、残差、3D 轨迹点，以及 2x3 诊断图。

局限（重要）：单目 + 焦距为估计值 + 球检出稀疏；段越短、高度/深度歧义越大。
拟合结果看 rms_px 与 confidence，数值仅供相对参考，不是鹰眼级测量。

依赖：numpy（必需）、scipy（拟合必需）、matplotlib（画图，可 --no-plot 跳过）。--jobs N 可多进程并行（Windows/macOS/Linux 均可）。
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

G = 9.81
DEFAULT_DRAG_K = 0.24  # 1/m，羽毛球（5g、迎风面积 ~0.0034m^2、Cd~0.6）的量级
COURT_W = 6.1
COURT_L = 13.4
STD_COURT = np.array(
    [[0.0, 0.0], [COURT_W, 0.0], [COURT_W, COURT_L], [0.0, COURT_L]], dtype=np.float64
)
NET_Y = COURT_L / 2.0

SIM_HZ = 120.0
# 段起点 3D 位置与初速度的搜索边界（米、米/秒）
LB = np.array([-4.0, -5.0, 0.0, -90.0, -90.0, -60.0])
UB = np.array([10.0, 19.0, 4.0, 90.0, 90.0, 70.0])
DRAG_BOUNDS = (0.05, 0.45)


# ---------------------------------------------------------------------------
# 几何：单应、相机分解、投影
# ---------------------------------------------------------------------------
def homography_from_points(src, dst):
    """4 点直接线性变换（src -> dst），返回 3x3。"""
    rows = []
    for (x, y), (u, v) in zip(np.asarray(src, float), np.asarray(dst, float)):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u])
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    h = vt[-1].reshape(3, 3)
    if abs(h[2, 2]) < 1e-12:
        raise ValueError("单应退化（四角点共线？）")
    return h / h[2, 2]


def apply_homography(h, pts):
    """(N,2) 点经 3x3 单应变换。"""
    p = np.asarray(pts, dtype=np.float64)
    q = np.column_stack([p, np.ones(len(p))]) @ h.T
    return q[:, :2] / q[:, 2:3]


def build_camera(meta, focal_px=None):
    """由球场四角单应分解出相机 K, R, t 与球场坐标系位置 C。"""
    w = float(meta["video"]["width"])
    hh = float(meta["video"]["height"])
    corners = np.asarray(meta["court"]["corners"], dtype=np.float64)
    if corners.shape != (4, 2):
        raise ValueError("metadata.json 的 court.corners 不是 4x2")
    h_c2i = homography_from_points(STD_COURT, corners)  # 球场地面 -> 像素
    h_i2c = homography_from_points(corners, STD_COURT)  # 像素 -> 球场地面
    if focal_px is None:
        focal_px = 0.72 * w
    k = np.array([[focal_px, 0.0, w / 2.0], [0.0, focal_px, hh / 2.0], [0.0, 0.0, 1.0]])
    a = np.linalg.inv(k) @ h_c2i
    lam = 2.0 / (np.linalg.norm(a[:, 0]) + np.linalg.norm(a[:, 1]))
    r1, r2, t = a[:, 0] * lam, a[:, 1] * lam, a[:, 2] * lam
    r3 = np.cross(r1, r2)
    r = np.column_stack([r1, r2, r3])
    c = -r.T @ t
    if c[2] < 0:
        # 单应尺度取负号：r1,r2,t 反号、r3 不变，等价于相机位于平面上方
        r1, r2, t = -r1, -r2, -t
        r = np.column_stack([r1, r2, np.cross(r1, r2)])
        c = -r.T @ t
    return {
        "K": k,
        "R": r,
        "t": t,
        "C": c,
        "focal_px": float(focal_px),
        "img_w": w,
        "img_h": hh,
        "H_c2i": h_c2i,
        "H_i2c": h_i2c,
        "ortho_err": float(np.abs(r.T @ r - np.eye(3)).max()),
    }


def project_points(pts3d, k, r, t):
    p = np.asarray(pts3d, dtype=np.float64) @ r.T + t
    q = p @ k.T
    return q[:, :2] / q[:, 2:3]


def camera_warning(cam):
    c = cam["C"]
    msgs = []
    if not (0.3 <= c[2] <= 8.0):
        msgs.append("相机高度估计 %.2fm 异常（正常 1–4m）；用 --focal 调焦距可改善" % c[2])
    if not (-25.0 <= c[0] <= 31.0 and -25.0 <= c[1] <= 40.0):
        msgs.append("相机水平位置 (%.1f, %.1f) 离球场很远；四角点或焦距可能有误" % (c[0], c[1]))
    if cam["ortho_err"] > 0.35:
        msgs.append("旋转矩阵正交误差 %.2f 偏大（透视/焦距估计不稳定）" % cam["ortho_err"])
    return msgs


# ---------------------------------------------------------------------------
# 物理弹道
# ---------------------------------------------------------------------------
def _accel(v, drag_k):
    speed = math.sqrt(float(v @ v))
    return np.array([0.0, 0.0, -G]) - drag_k * speed * v


def simulate(p0, v0, drag_k, times):
    """RK4 积分弹道，返回 times 时刻的 3D 位置（times[0] 应为 0）；同时返回速度采样。"""
    times = np.asarray(times, dtype=np.float64)
    t_end = float(times[-1]) if len(times) else 0.0
    h = 1.0 / SIM_HZ
    n = max(1, int(math.ceil(t_end / h)) + 1)
    grid_t = np.arange(n) * h
    pos = np.empty((n, 3))
    vel = np.empty((n, 3))
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()
    pos[0], vel[0] = p, v
    for i in range(1, n):
        k1p = v
        k1v = _accel(v, drag_k)
        v2 = v + 0.5 * h * k1v
        k2p = v2
        k2v = _accel(v2, drag_k)
        v3 = v + 0.5 * h * k2v
        k3p = v3
        k3v = _accel(v3, drag_k)
        v4 = v + h * k3v
        k4p = v4
        k4v = _accel(v4, drag_k)
        p = p + (h / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
        v = v + (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        pos[i], vel[i] = p, v
    out_pos = np.column_stack([np.interp(times, grid_t, pos[:, j]) for j in range(3)])
    return out_pos, grid_t, pos, vel


# ---------------------------------------------------------------------------
# 输入 / 分段
# ---------------------------------------------------------------------------
def load_tracknet(run_dir, csv_path=None):
    if csv_path is None:
        cands = [
            p
            for p in sorted(glob.glob(os.path.join(run_dir, "tracknet*_ball.csv")))
            if os.path.isfile(p)
        ]
        if not cands:
            raise FileNotFoundError(
                "在 %s 里找不到 tracknet*_ball.csv（TrackNetV3 的检出结果）。\n"
                "请先用 modal_app.py 的 TrackNet 模式跑一遍（--ball-detector tracknet），"
                "或用 --csv 指定。" % run_dir
            )
        csv_path = max(cands, key=os.path.getmtime)
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    obs = []
    for row in rows:
        try:
            vis = float(row.get("Visibility", "0"))
            frame = int(float(row.get("Frame", "-1")))
            u, v = float(row["X"]), float(row["Y"])
        except (TypeError, ValueError, KeyError):
            continue
        if vis > 0 and frame >= 0:
            obs.append((frame, u, v))
    obs.sort(key=lambda o: o[0])
    return obs, csv_path


def segment_observations(obs, max_gap=4, split_jump_px=110.0, min_obs=6):
    """按缺帧长度与帧间跳变把观测切成连续段，跳变处一般就是击球或误检。"""
    if not obs:
        return []
    segments = []
    cur = [obs[0]]
    for prev, nxt in zip(obs, obs[1:]):
        gap = nxt[0] - prev[0]
        dist = math.hypot(nxt[1] - prev[1], nxt[2] - prev[2])
        jump = dist / gap if gap > 0 else float("inf")
        if gap > max_gap or jump > split_jump_px:
            segments.append(cur)
            cur = [nxt]
        else:
            cur.append(nxt)
    segments.append(cur)
    return [s for s in segments if len(s) >= min_obs]


# ---------------------------------------------------------------------------
# 拟合
# ---------------------------------------------------------------------------
def fit_segment(seg, cam, fps, drag_k=DEFAULT_DRAG_K, fit_drag=False):
    from scipy.optimize import least_squares

    k = cam["K"]
    r = cam["R"]
    t = cam["t"]

    frames = np.array([o[0] for o in seg], dtype=np.float64)
    u_obs = np.array([o[1] for o in seg], dtype=np.float64)
    v_obs = np.array([o[2] for o in seg], dtype=np.float64)
    frame0 = frames[0]
    times = (frames - frame0) / fps

    # 初值：沿首帧像素射线取若干候选深度 L（米）：P = C + L*d；
    # 速度由首帧与第 j 个观测的射线 3D 差给出（v 与 L 成正比）。
    # 不用"像素→地面单应"做初值：球在高空时地面投影会飞到几十米外，初值直接贴边界。
    c = cam["C"]
    k_inv = np.linalg.inv(k)

    def ray_dir(u, v):
        # 该分解下 p_cam_z 为负（相机光轴朝 -z），所以像素射线在世界的方向是 -R^T K^-1 [u,v,1]
        d = k_inv @ np.array([u, v, 1.0])
        d = -(r.T @ d)
        return d / np.linalg.norm(d)

    d_first = ray_dir(u_obs[0], v_obs[0])
    j = min(2, len(seg) - 1)
    dt_j = max(float(times[j] - times[0]), 1e-6)
    d_second = ray_dir(u_obs[j], v_obs[j])

    def residual(p):
        kk = p[6] if fit_drag else drag_k
        pos, _, grid_t, grid_pos = simulate(p[:3], p[3:6], kk, times)
        uv = project_points(pos, k, r, t)
        # 弱先验（像素量纲的伪残差）：别把初速顶到边界、别把段起点放在离谱高度、别飞太高
        sp = float(np.linalg.norm(p[3:6]))
        z_max_now = float(grid_pos[:, 2].max())
        reg = np.array(
            [
                0.05 * max(0.0, sp - 70.0),
                0.2 * (p[2] - 1.2),
                0.5 * max(0.0, z_max_now - 7.0),
            ]
        )
        return np.concatenate([uv[:, 0] - u_obs, uv[:, 1] - v_obs, reg])

    lb = LB.copy()
    ub = UB.copy()
    if fit_drag:
        lb = np.append(lb, DRAG_BOUNDS[0])
        ub = np.append(ub, DRAG_BOUNDS[1])

    x_scale = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0] + ([0.1] if fit_drag else []))
    best = None
    for depth0 in (7.0, 11.0, 16.0, 23.0, 32.0):
        p_init = c + depth0 * d_first
        v_init = depth0 * (d_second - d_first) / dt_j
        x0 = np.array(
            [
                np.clip(p_init[0], lb[0] + 0.05, ub[0] - 0.05),
                np.clip(p_init[1], lb[1] + 0.05, ub[1] - 0.05),
                np.clip(p_init[2], lb[2] + 0.1, ub[2] - 0.1),
                np.clip(v_init[0], lb[3] + 1.0, ub[3] - 1.0),
                np.clip(v_init[1], lb[4] + 1.0, ub[4] - 1.0),
                np.clip(v_init[2], lb[5] + 1.0, ub[5] - 1.0),
            ]
        )
        if fit_drag:
            x0 = np.append(x0, np.clip(drag_k, lb[6] + 0.01, ub[6] - 0.01))
        try:
            res = least_squares(
                residual,
                x0,
                bounds=(lb, ub),
                loss="soft_l1",
                f_scale=6.0,
                x_scale=x_scale,
                max_nfev=300,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
            )
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        raise RuntimeError("least_squares 全部初值失败")

    p = best.x
    p0 = p[:3]
    v0 = p[3:6]
    kk = float(p[6]) if fit_drag else float(drag_k)

    # 参数标准差（近似；来自 Jacobian 协方差，含正则项，仅作数量级参考）
    try:
        jac = np.asarray(best.jac, float)
        dof = max(1, len(best.fun) - len(p))
        cov = np.linalg.pinv(jac.T @ jac) * (2.0 * float(best.cost) / dof)
        param_std = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except Exception:
        param_std = np.full(len(p), float("nan"))
    v0_std = [round(float(x), 2) for x in param_std[3:6]]
    speed0_std = float(np.linalg.norm(param_std[3:6]))

    # 细节输出
    pos_obs, grid_t, grid_pos, grid_vel = simulate(p0, v0, kk, times)
    uv_fit = project_points(pos_obs, k, r, t)
    resid = np.hypot(uv_fit[:, 0] - u_obs, uv_fit[:, 1] - v_obs)
    rms = float(np.sqrt(np.mean(resid ** 2)))
    grid_speed = np.linalg.norm(grid_vel, axis=1)
    peak_idx = int(np.argmax(grid_speed))
    speed0 = float(np.linalg.norm(v0))
    end_speed = float(grid_speed[np.argmin(np.abs(grid_t - times[-1]))])
    peak_speed = float(grid_speed[peak_idx])

    frame_start = int(round(frame0))
    frame_end = int(round(frames[-1]))
    z_min = float(grid_pos[:, 2].min())
    z_max = float(grid_pos[:, 2].max())

    speed_ok = 0.0 < peak_speed < 110.0
    touches_bound = bool(
        any(abs(p[i] - LB[i]) < 2e-2 or abs(p[i] - UB[i]) < 2e-2 for i in range(6))
    )
    duration = float(times[-1])
    if (rms < 6.0 and len(seg) >= 10 and duration >= 0.4 and speed_ok
            and z_min > -0.05 and z_max < 4.5 and not touches_bound):
        conf = "high"
    elif (rms < 10.0 and len(seg) >= 6 and duration >= 0.2 and speed_ok
          and z_min > -0.6 and z_max < 6.0 and not touches_bound):
        conf = "medium"
    else:
        conf = "low"
    # 速度标准差过大（近似不可辨识）也降为 low
    if conf != "low" and (not math.isfinite(speed0_std) or speed0_std > max(15.0, 0.5 * speed0)):
        conf = "low"

    frames_rows = []
    for i in range(len(seg)):
        times_i = times[i]
        idx = int(np.clip(round(times_i * SIM_HZ), 0, len(grid_t) - 1))
        frames_rows.append(
            {
                "frame": int(round(frames[i])),
                "t_sec": round(float(frames[i] / fps), 4),
                "u_obs": round(float(u_obs[i]), 2),
                "v_obs": round(float(v_obs[i]), 2),
                "u_fit": round(float(uv_fit[i, 0]), 2),
                "v_fit": round(float(uv_fit[i, 1]), 2),
                "resid_px": round(float(resid[i]), 2),
                "X": round(float(pos_obs[i, 0]), 3),
                "Y": round(float(pos_obs[i, 1]), 3),
                "Z": round(float(pos_obs[i, 2]), 3),
                "vx": round(float(grid_vel[idx, 0]), 2),
                "vy": round(float(grid_vel[idx, 1]), 2),
                "vz": round(float(grid_vel[idx, 2]), 2),
                "speed_ms": round(float(grid_speed[idx]), 2),
                "speed_kmh": round(float(grid_speed[idx] * 3.6), 1),
            }
        )

    return {
        "frame_start": frame_start,
        "frame_end": frame_end,
        "n_obs": len(seg),
        "t_start_sec": round(frame_start / fps, 3),
        "t_end_sec": round(frame_end / fps, 3),
        "duration_sec": round(float(times[-1]), 3),
        "start_xyz": [round(float(x), 3) for x in p0],
        "v0": [round(float(x), 2) for x in v0],
        "speed0_ms": round(speed0, 2),
        "speed0_kmh": round(speed0 * 3.6, 1),
        "v0_std": v0_std,
        "speed0_std_kmh": round(speed0_std * 3.6, 1) if math.isfinite(speed0_std) else None,
        "peak_speed_ms": round(peak_speed, 2),
        "peak_speed_kmh": round(peak_speed * 3.6, 1),
        "peak_frame": int(round(frame0 + peak_idx / SIM_HZ * fps)),
        "end_speed_ms": round(end_speed, 2),
        "end_speed_kmh": round(end_speed * 3.6, 1),
        "z_min": round(z_min, 2),
        "z_max": round(z_max, 2),
        "rms_px": round(rms, 2),
        "median_abs_px": round(float(np.median(resid)), 2),
        "max_abs_px": round(float(resid.max()), 2),
        "drag_k": round(kk, 4),
        "confidence": conf,
        "rows": frames_rows,
        "traj_grid": {
            "t": grid_t,
            "pos": grid_pos,
            "speed": grid_speed,
        },
    }


def _fit_task(task):
    """多进程入口（必须顶层函数，Windows spawn 才能 pickle）。"""
    seg, cam, fps, drag_k, fit_drag = task
    return fit_segment(seg, cam, fps, drag_k=drag_k, fit_drag=fit_drag)


# ---------------------------------------------------------------------------
# 画图
# ---------------------------------------------------------------------------
def _setup_matplotlib(font_path=None):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager

    cands = []
    if font_path:
        cands.append(font_path)
    cands += [
        r"C:/Windows/Fonts/simhei.ttf",
        r"C:/Windows/Fonts/msyh.ttc",
        "/opt/Good-Badminton/simhei.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    zh = False
    for c in cands:
        if c and os.path.exists(c):
            try:
                font_manager.fontManager.addfont(c)
                name = font_manager.FontProperties(fname=c).get_name()
                matplotlib.rcParams["font.family"] = name
                matplotlib.rcParams["axes.unicode_minus"] = False
                zh = True
                break
            except Exception:
                continue
    return matplotlib, zh


def plot_segment(seg, fit, out_png, font_path=None):
    try:
        mpl, zh = _setup_matplotlib(font_path)
        import matplotlib.pyplot as plt
    except Exception as exc:  # matplotlib 不可用
        print("  (跳过画图：%s)" % exc)
        return False

    def L(zh_txt, en_txt):
        return zh_txt if zh else en_txt

    rows = fit["rows"]
    t = np.array([r["t_sec"] - rows[0]["t_sec"] for r in rows])
    u_obs = np.array([r["u_obs"] for r in rows])
    v_obs = np.array([r["v_obs"] for r in rows])
    u_fit = np.array([r["u_fit"] for r in rows])
    v_fit = np.array([r["v_fit"] for r in rows])
    resid = np.array([r["resid_px"] for r in rows])
    zz = np.array([r["Z"] for r in rows])
    g_t = fit["traj_grid"]["t"]
    g_pos = fit["traj_grid"]["pos"]
    g_spd = fit["traj_grid"]["speed"]

    fig = plt.figure(figsize=(16, 8.5), dpi=130)
    title = L(
        "段 %d：帧 %d–%d，%d 个观测，起点 %.1f km/h，峰值 %.1f km/h，残差 RMS %.1f px" % (
            fit["segment"], fit["frame_start"], fit["frame_end"], fit["n_obs"],
            fit["speed0_kmh"], fit["peak_speed_kmh"], fit["rms_px"]),
        "seg %d: frames %d–%d, %d obs, v0 %.1f km/h, peak %.1f km/h, rms %.1f px" % (
            fit["segment"], fit["frame_start"], fit["frame_end"], fit["n_obs"],
            fit["speed0_kmh"], fit["peak_speed_kmh"], fit["rms_px"]),
    )
    fig.suptitle(title, fontsize=13)

    # 1 图像平面
    ax = fig.add_subplot(2, 3, 1)
    ax.plot(u_fit, v_fit, "-", color="#1f77b4", lw=1.6, label=L("拟合投影", "fit"))
    ax.plot(u_obs, v_obs, "o", color="#d62728", ms=5, label=L("TrackNet 观测", "observed"))
    ax.plot([u_obs[0]], [v_obs[0]], "s", color="#2ca02c", ms=9, label=L("段起点", "start"))
    ax.plot([u_obs[-1]], [v_obs[-1]], "^", color="#9467bd", ms=9, label=L("段终点", "end"))
    ax.invert_yaxis()
    ax.set_xlabel("u (px)")
    ax.set_ylabel("v (px)")
    ax.set_title(L("图像平面：观测 vs 拟合", "image plane"))
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)

    # 2 球场俯视
    ax = fig.add_subplot(2, 3, 2)
    ax.plot([0, COURT_W, COURT_W, 0, 0], [0, 0, COURT_L, COURT_L, 0], color="#444", lw=1.2)
    ax.plot([0, COURT_W], [NET_Y, NET_Y], "--", color="#888", lw=1.0)
    ax.plot([0.46, 0.46], [0, COURT_L], color="#bbb", lw=0.7)
    ax.plot([COURT_W - 0.46, COURT_W - 0.46], [0, COURT_L], color="#bbb", lw=0.7)
    ax.plot(g_pos[:, 0], g_pos[:, 1], "-", color="#1f77b4", lw=1.5)
    ax.plot(g_pos[0, 0], g_pos[0, 1], "s", color="#2ca02c", ms=8)
    ax.plot(g_pos[-1, 0], g_pos[-1, 1], "^", color="#9467bd", ms=8)
    ax.set_xlim(-3, COURT_W + 3)
    ax.set_ylim(-3, COURT_L + 3)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(L("球场俯视（拟合 3D 轨迹的 XY）", "court top view (fitted XY)"))
    ax.grid(alpha=0.3)

    # 3 3D 弹道
    ax = fig.add_subplot(2, 3, 3, projection="3d")
    ax.plot([0, COURT_W, COURT_W, 0, 0], [0, 0, COURT_L, COURT_L, 0], [0, 0, 0, 0, 0],
            color="#444", lw=1.0)
    ax.plot(g_pos[:, 0], g_pos[:, 1], g_pos[:, 2], "-", color="#1f77b4", lw=1.6)
    ax.plot([g_pos[0, 0]], [g_pos[0, 1]], [g_pos[0, 2]], "s", color="#2ca02c", ms=6)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(L("3D 弹道", "3D trajectory"))
    try:
        ax.set_box_aspect((COURT_W, COURT_L, max(3.0, float(g_pos[:, 2].max()) + 0.5)))
    except Exception:
        pass

    # 4 速度-时间
    ax = fig.add_subplot(2, 3, 4)
    ax.plot(g_t, g_spd * 3.6, "-", color="#d62728", lw=1.6)
    ax.axhline(fit["speed0_kmh"], color="#2ca02c", ls=":", lw=1.0)
    ax.set_xlabel(L("时间 (s，从段起点计)", "time (s)"))
    ax.set_ylabel(L("速度 (km/h)", "speed (km/h)"))
    ax.set_title(L("拟合速度曲线", "fitted speed"))
    ax.grid(alpha=0.3)

    # 5 高度-时间
    ax = fig.add_subplot(2, 3, 5)
    ax.plot(g_t, g_pos[:, 2], "-", color="#1f77b4", lw=1.6)
    ax.scatter(t, zz, c="#d62728", s=22, zorder=3)
    ax.set_xlabel(L("时间 (s)", "time (s)"))
    ax.set_ylabel("Z (m)")
    ax.set_title(L("拟合高度（红点为观测帧位置）", "height"))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)

    # 6 残差
    ax = fig.add_subplot(2, 3, 6)
    ax.bar(np.arange(len(rows)), resid, color="#ff7f0e")
    ax.set_xlabel(L("观测序号", "obs index"))
    ax.set_ylabel(L("残差 (px)", "residual (px)"))
    ax.set_title(
        L("像素残差（RMS %.1f，最大 %.1f）", "residual (rms %.1f, max %.1f)")
        % (fit["rms_px"], fit["max_abs_px"])
    )
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="单目物理弹道拟合原型：读 run 目录的 TrackNet CSV + metadata.json，"
        "输出每段 3D 轨迹/速度拟合、残差与诊断图。"
    )
    ap.add_argument("run_dir", help="run 目录（含 metadata.json、tracknet_*_ball.csv）")
    ap.add_argument("--csv", default=None, help="TrackNet CSV 路径（默认自动找 tracknet*_ball.csv）")
    ap.add_argument("--out", default=None, help="输出目录（默认 <run_dir>/trajectory_fit）")
    ap.add_argument("--fps", type=float, default=None, help="覆盖 metadata 里的 fps")
    ap.add_argument("--focal", type=float, default=None, help="焦距像素（默认 0.72*图像宽）")
    ap.add_argument("--drag-k", type=float, default=DEFAULT_DRAG_K, help="阻力系数 k (1/m)")
    ap.add_argument("--fit-drag", action="store_true", help="把 k 也作为拟合参数（默认固定）")
    ap.add_argument("--max-gap", type=int, default=4, help="段内允许的最大缺帧数（默认 4）")
    ap.add_argument("--split-jump-px", type=float, default=110.0,
                    help="相邻帧（按每帧）像素位移超过该值就切段（默认 110 px/帧）")
    ap.add_argument("--min-obs", type=int, default=6, help="段的最少观测帧数（默认 6）")
    ap.add_argument("--jobs", type=int, default=1,
                    help="并行进程数（默认 1；全片 153 段用 8 可快约 6 倍，Modal 上自动传 8）")
    ap.add_argument("--no-plot", action="store_true", help="不画诊断图")
    ap.add_argument("--font", default=None, help="图表中文字体文件路径")
    args = ap.parse_args(argv)

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        print("错误：run 目录不存在：%s" % run_dir, file=sys.stderr)
        return 2
    meta_path = os.path.join(run_dir, "metadata.json")
    if not os.path.isfile(meta_path):
        print("错误：缺少 %s" % meta_path, file=sys.stderr)
        return 2
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    fps = float(args.fps if args.fps else meta["video"]["fps"])
    if not fps > 0:
        print("错误：fps 无效", file=sys.stderr)
        return 2

    try:
        obs, csv_path = load_tracknet(run_dir, args.csv)
    except FileNotFoundError as exc:
        print("错误：%s" % exc, file=sys.stderr)
        return 2

    cam = build_camera(meta, focal_px=args.focal)
    c = cam["C"]
    print("输入：%s" % csv_path)
    print("视频：%dx%d @ %.2f fps；有效球观测 %d 帧" % (
        int(meta["video"]["width"]), int(meta["video"]["height"]), fps, len(obs)))
    print("相机（估计）：focal=%.0fpx，位置 C=(%.2f, %.2f, %.2f) m（球场坐标系，z 为高度），正交误差 %.3f" % (
        cam["focal_px"], c[0], c[1], c[2], cam["ortho_err"]))
    for msg in camera_warning(cam):
        print("  ⚠ " + msg)

    segments = segment_observations(obs, max_gap=args.max_gap,
                                    split_jump_px=args.split_jump_px, min_obs=args.min_obs)
    if not segments:
        print("没有满足条件的轨迹段（有效观测 %d 帧，min_obs=%d，max_gap=%d，split_jump_px=%.0f）。" % (
            len(obs), args.min_obs, args.max_gap, args.split_jump_px))
        print("可尝试：--min-obs 4 或 --max-gap 8 或 --split-jump-px 200。")
        return 1

    out_dir = os.path.abspath(args.out or os.path.join(run_dir, "trajectory_fit"))
    os.makedirs(out_dir, exist_ok=True)

    jobs = max(1, min(int(args.jobs), len(segments)))
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        tasks = [(seg, cam, fps, args.drag_k, args.fit_drag) for seg in segments]
        print("并行拟合：%d 段，%d 个进程" % (len(segments), jobs))
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            results = list(ex.map(_fit_task, tasks))
    else:
        results = [fit_segment(seg, cam, fps, drag_k=args.drag_k, fit_drag=args.fit_drag)
                   for seg in segments]

    fits = []
    for idx, (seg, fit) in enumerate(zip(segments, results), 1):
        fit["segment"] = idx
        fits.append(fit)
        print("  段 %d：帧 %d–%d，观测 %d，起点 %.1f km/h，峰值 %.1f km/h，残差 RMS %.1f px → %s" % (
            idx, fit["frame_start"], fit["frame_end"], fit["n_obs"],
            fit["speed0_kmh"], fit["peak_speed_kmh"], fit["rms_px"], fit["confidence"]))
        if not args.no_plot:
            plot_segment(seg, fit, os.path.join(out_dir, "trajectory_fit_seg%02d.png" % idx),
                         font_path=args.font)

    # 汇总 JSON
    summary = {
        "schema_version": 1,
        "tool": "fit_ball_trajectory.py（物理弹道拟合原型）",
        "run_dir": run_dir,
        "tracknet_csv": csv_path,
        "video": {
            "width": int(meta["video"]["width"]),
            "height": int(meta["video"]["height"]),
            "fps": fps,
        },
        "camera": {
            "method": "court homography decomposition",
            "focal_px": cam["focal_px"],
            "C": [round(float(x), 3) for x in c],
            "ortho_err": round(cam["ortho_err"], 4),
            "note": "焦距为估计值（默认 0.72*图像宽），相机位置随之有系统误差；仅供近似",
        },
        "physics": {"g": G, "drag_k": args.drag_k, "fit_drag": bool(args.fit_drag), "sim_hz": SIM_HZ},
        "settings": {
            "max_gap": args.max_gap,
            "split_jump_px": args.split_jump_px,
            "min_obs": args.min_obs,
        },
        "observations_total": len(obs),
        "segments_total": len(fits),
        "segments": [{k: v for k, v in f.items() if k not in ("rows", "traj_grid")} for f in fits],
        "limitations": [
            "单目、焦距/相机位置为估计值：数值只作相对参考，不是鹰眼级测量",
            "TrackNet 检出稀疏时轨迹段短，高度与深度歧义大（看 rms_px 与 confidence）",
            "模型为重力+二次阻力、k 固定默认 0.24；真实球受旋转/风/温度影响",
            "段起点不一定是击球瞬间；若段起点刚好是跳变切分处（击球后第一帧），speed0 近似击球初速",
        ],
    }
    json_path = os.path.join(out_dir, "trajectory_fit.json")
    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 明细 CSV
    csv_out = os.path.join(out_dir, "trajectory_fit.csv")
    fields = ["segment", "frame", "t_sec", "u_obs", "v_obs", "u_fit", "v_fit", "resid_px",
              "X", "Y", "Z", "vx", "vy", "vz", "speed_ms", "speed_kmh"]
    with open(csv_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for fit in fits:
            for row in fit["rows"]:
                out = dict(row)
                out["segment"] = fit["segment"]
                writer.writerow(out)

    print()
    print("完成：%d 段写入了 %s" % (len(fits), out_dir))
    print("  %s" % json_path)
    print("  %s" % csv_out)
    if not args.no_plot:
        print("  trajectory_fit_segNN.png（2x3 诊断图）")
    print("提醒：单目拟合数值仅供相对参考，先看每段残差 RMS 与 confidence。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
