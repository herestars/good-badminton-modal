#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把「物理弹道拟合」得到的 3D 球速烧录进视频：web_detect_<名>_3dspeed.mp4（本地，不占 GPU）。

用法（在项目根目录执行）:
    python scripts/add_3d_speed.py badminton_out/run_<id>

输入：run 目录下的 metadata.json、detections.jsonl、web_detect_<名>.mp4，
      以及 trajectory_fit/（先跑 scripts/fit_ball_trajectory.py <run目录> 生成）。
输出：web_detect_<名>_3dspeed.mp4（H.264 + 原音频，浏览器可直接播）。

每帧顶部中间显示：
  3D球速 235 km/h [中]    —— high/medium 置信度段（黄字）
  3D球速 235 km/h [低]    —— low 置信度段（灰字，数值不可信，仅提示）
  3D球速 --                —— 该帧不在任何拟合轨迹段内

帧对应：detections.jsonl 第 k 条记录 <-> 输出视频第 k 帧；其原视频帧号 = 该记录 frame - 1，
与 tracknet_*_ball.csv / trajectory_fit.csv 的 Frame 列一致。段内逐帧速度用拟合参数重积分得到
（段内缺检帧也能连续显示）。

依赖：numpy、opencv-python-headless、pillow、imageio-ffmpeg（见 requirements-tools.txt）。
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np


def _load_speed_table(fit_dir, fps):
    fit_json = os.path.join(fit_dir, "trajectory_fit.json")
    if not os.path.isfile(fit_json):
        sys.exit(
            "找不到 %s\n先跑：python scripts/fit_ball_trajectory.py <run目录>" % fit_json
        )
    with open(fit_json, "r", encoding="utf-8") as f:
        summary = json.load(f)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scripts_dir = os.path.join(root, "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        import fit_ball_trajectory as F
    except Exception as exc:
        sys.exit("无法导入 fit_ball_trajectory.py：%s" % exc)

    table = {}  # csv_frame(0-based) -> (speed_kmh, confidence, segment)
    for seg in summary.get("segments", []):
        f0 = int(seg["frame_start"])
        f1 = int(seg["frame_end"])
        conf = str(seg.get("confidence", "low"))
        frames = np.arange(f0, f1 + 1)
        times = (frames - f0).astype(float) / fps
        p0 = np.array(seg["start_xyz"], dtype=float)
        v0 = np.array(seg["v0"], dtype=float)
        drag_k = float(seg.get("drag_k", 0.24))
        _, grid_t, _, grid_vel = F.simulate(p0, v0, drag_k, times)
        grid_speed = np.linalg.norm(grid_vel, axis=1) * 3.6  # km/h
        speeds = np.interp(times, grid_t, grid_speed)
        for fr, sp in zip(frames, speeds):
            table[int(fr)] = (float(sp), conf, int(seg["segment"]))
    return summary, table


def _find_font(font_arg):
    cands = []
    if font_arg:
        cands.append(font_arg)
    cands += [
        r"C:/Windows/Fonts/simhei.ttf",
        r"C:/Windows/Fonts/msyh.ttc",
        "/opt/Good-Badminton/simhei.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="把物理弹道拟合的 3D 球速烧录进视频（本地 CPU）")
    ap.add_argument("run_dir", help="run 目录（含 metadata.json / detections.jsonl / web_detect_*.mp4 / trajectory_fit/）")
    ap.add_argument("--fit-dir", default=None, help="trajectory_fit 目录（默认 <run_dir>/trajectory_fit）")
    ap.add_argument("--video", default=None, help="输入视频（默认 <run_dir>/web_detect_<名>.mp4，排除 _speed/_3dspeed）")
    ap.add_argument("--out", default=None, help="输出路径（默认 <run_dir>/web_detect_<名>_3dspeed.mp4）")
    ap.add_argument("--font", default=None, help="中文字体文件（默认自动找 simhei/微软雅黑）")
    args = ap.parse_args(argv)

    import cv2
    from PIL import Image, ImageDraw, ImageFont

    run_dir = os.path.abspath(args.run_dir)
    meta_path = os.path.join(run_dir, "metadata.json")
    det_path = os.path.join(run_dir, "detections.jsonl")
    if not os.path.isfile(meta_path) or not os.path.isfile(det_path):
        sys.exit("%s 里缺 metadata.json / detections.jsonl" % run_dir)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    fps = float(meta["video"]["fps"])
    name = (meta.get("video") or {}).get("name") or "video"

    fit_dir = os.path.abspath(args.fit_dir or os.path.join(run_dir, "trajectory_fit"))
    summary, table = _load_speed_table(fit_dir, fps)
    print("拟合段：%d；有速度的帧：%d（%s）" % (
        len(summary.get("segments", [])), len(table), fit_dir))

    video_path = args.video
    if not video_path:
        for p in sorted(glob.glob(os.path.join(run_dir, "web_detect_*.mp4"))):
            base = os.path.basename(p)
            if base.endswith("_speed.mp4") or base.endswith("_3dspeed.mp4"):
                continue
            video_path = p
            break
    if not video_path or not os.path.isfile(video_path):
        sys.exit("找不到 web_detect_*.mp4（先跑 modal run，或用 --video 指定）")

    # 视频第 k 帧 <-> detections.jsonl 第 k 条记录；其 csv_frame = 记录 frame - 1
    frames_map = []
    with open(det_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                frames_map.append(int(rec.get("frame", 0)) - 1)
            except Exception:
                frames_map.append(None)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit("视频打不开：%s" % video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vfps = cap.get(cv2.CAP_PROP_FPS) or fps

    font_path = _find_font(args.font)
    fsize = max(22, int(h * 0.030))
    font = ImageFont.truetype(font_path, fsize) if font_path else None
    x0 = int(w * 0.345)
    y0 = int(h * 0.030)
    bw = int(w * 0.33)
    bh = int(fsize * 2.1)
    zh_ok = font is not None

    out_path = args.out or os.path.join(run_dir, "web_detect_%s_3dspeed.mp4" % name)
    temp_path = os.path.join(run_dir, "_3dspeed_tmp_%d.mp4" % int(time.time()))
    vw = cv2.VideoWriter(temp_path, cv2.VideoWriter_fourcc(*"mp4v"), vfps, (w, h))

    idx = 0
    shown = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        csv_frame = frames_map[idx] if idx < len(frames_map) else None
        entry = table.get(csv_frame) if csv_frame is not None else None
        if entry is not None:
            val, conf, _seg = entry
            tag = {"high": "高", "medium": "中"}.get(conf, "低")
            color = (255, 220, 60) if conf in ("high", "medium") else (185, 185, 185)
            if zh_ok:
                text = "3D球速 %d km/h [%s]" % (round(val), tag)
            else:
                text = "3D speed %d km/h [%s]" % (round(val), {"high": "H", "medium": "M"}.get(conf, "L"))
            shown += 1
        else:
            color = (160, 160, 160)
            text = "3D球速 --" if zh_ok else "3D speed --"

        roi = frame[y0:y0 + bh, x0:x0 + bw]
        if roi.shape[0] == bh and roi.shape[1] == bw:
            bg = roi.copy()
            cv2.rectangle(bg, (0, 0), (bw - 1, bh - 1), (0, 0, 0), -1)
            blended = cv2.addWeighted(bg, 0.55, roi, 0.45, 0)
            if font is not None:
                pil = Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
                ImageDraw.Draw(pil).text(
                    (int(bw * 0.045), int(bh * 0.5)), text, font=font, fill=color, anchor="lm"
                )
                frame[y0:y0 + bh, x0:x0 + bw] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            else:
                ascii_text = "3D speed %d km/h" % round(val) if entry is not None else "3D speed --"
                cv2.putText(
                    blended, ascii_text, (int(bw * 0.04), int(bh * 0.64)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 220, 255), 2, cv2.LINE_AA,
                )
                frame[y0:y0 + bh, x0:x0 + bw] = blended
        vw.write(frame)
        idx += 1
    cap.release()
    vw.release()

    # 重新编码为 H.264 并带上原音频（与 _make_ball_speed_video 同流程）
    ff = None
    try:
        import imageio_ffmpeg as _iff

        ff = _iff.get_ffmpeg_exe()
    except Exception:
        ff = shutil.which("ffmpeg")

    ok2 = False
    if ff:
        r = subprocess.run(
            [
                ff, "-y", "-i", temp_path, "-i", video_path,
                "-map", "0:v:0", "-map", "1:a?",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-c:a", "copy", "-movflags", "+faststart", "-shortest", out_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ok2 = r.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0
    if ok2:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    else:
        os.replace(temp_path, out_path)
        print("提示：ffmpeg 不可用，已退回 mp4v（部分浏览器可能播不了）")

    print("完成：%s（%d 帧，其中 %d 帧有 3D 球速）" % (out_path, idx, shown))
    return 0


if __name__ == "__main__":
    sys.exit(main())
