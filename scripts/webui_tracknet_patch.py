#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""让仓库原 WebUI 直接产出「TrackNetV3 + 3D 球速」结果（Modal webui 容器内用）。

启动方式（由 modal_app.py 的 webui() 调起，无需手动执行）：
    python -c "import sys; sys.path.insert(0,'/opt/gb/scripts'); import webui_tracknet_patch as W; W.main()"

做法全是 monkeypatch（不改仓库文件、Gradio 界面不变）：
  1. 中文 HUD 字体：仓库 StatsVisualizer._find_chinese_font 只查 C:/Windows/Fonts/*，
     容器里找不到 → 回退 cv2.putText（只支持 ASCII、中文变问号）；改成回退仓库自带 simhei.ttf。
  2. 球场视角判定 is_court_view 放宽（缩到 480 宽再比 + 阈值 0.60），否则长视频只剩几十秒输出。
  3. 包装 webui.pipeline.run_analysis：
       a) 先跑 TrackNetV3 predict.py 得到逐帧 CSV（fast/nonoverlap）
       b) 把 ShuttlecockTracker.detect_ball 改为按帧号查 CSV（同 analyze() 的做法）
       c) 调仓库原 run_analysis（姿态估计/绘制/热力图）
       d) 复制 CSV 到输出目录 tracknet_<名>_ball.csv
       e) 跑 fit_ball_trajectory.py（3D 物理弹道拟合，--jobs 多进程）
       f) 跑 add_3d_speed.py（把 3D 球速烧进 web_detect_<名>_3dspeed.mp4）
       g) result["video"] 指向 3D 球速版视频 → WebUI 的「标注视频」直接播放带球速的视频
     其中 e/f 失败不影响主流程（回退为 TrackNet 版原视频）。

环境变量（可选）：
  GB_TN_SKIP_FIT=1        跳过 3D 拟合+叠加（只换 TrackNet 球检测）
  GB_TN_JOBS=N            拟合并行进程数（默认 min(8, CPU 数)）
  GB_TRACKNET_MODE=f|a    fast（默认）/ accurate
  GB_TRACKNET_BATCH=N     TrackNet 批大小（默认 8）
  GB_COURT_THRESHOLD=0.6  / GB_MATCH_WIDTH=480   同 analyze 的球场视角参数
  GB_REPO_DIR=/opt/Good-Badminton、GB_TRACKNET_DIR=/opt/TrackNetV3
"""

import os
import runpy
import shutil
import subprocess
import sys
import time

REPO = os.environ.get("GB_REPO_DIR", "/opt/Good-Badminton")
TRACKNET_DIR = os.environ.get("GB_TRACKNET_DIR", "/opt/TrackNetV3")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
FIT_SCRIPT = os.path.join(SCRIPTS_DIR, "fit_ball_trajectory.py")
SPEED_SCRIPT = os.path.join(SCRIPTS_DIR, "add_3d_speed.py")

COURT_THRESHOLD = float(os.environ.get("GB_COURT_THRESHOLD", "0.60"))
COURT_WIDTH = int(os.environ.get("GB_MATCH_WIDTH", "480"))
TRACKNET_MODE = os.environ.get("GB_TRACKNET_MODE", "fast")
TRACKNET_BATCH = int(os.environ.get("GB_TRACKNET_BATCH", "8"))
SKIP_FIT = os.environ.get("GB_TN_SKIP_FIT", "0") == "1"
FIT_JOBS = int(os.environ.get("GB_TN_JOBS") or max(1, min(8, os.cpu_count() or 2)))

_TN = {"frame": 0, "points": {}}


# ---------------------------------------------------------------------------
# 仓库兼容补丁
# ---------------------------------------------------------------------------
def _patch_chinese_hud():
    from badminton_analysis.visualization.stats import StatsVisualizer

    if getattr(StatsVisualizer, "_cjk_font_patched", False):
        return
    orig_find = StatsVisualizer._find_chinese_font

    def _find_chinese_font(self):
        found = orig_find(self)
        if found:
            return found
        p = os.path.join(REPO, "simhei.ttf")
        return p if os.path.exists(p) else None

    StatsVisualizer._find_chinese_font = _find_chinese_font
    StatsVisualizer._cjk_font_patched = True


def _patch_court_view():
    import cv2
    from badminton_analysis.system import BadmintonAnalysisSystem

    if getattr(BadmintonAnalysisSystem, "_court_view_patched", False):
        return

    def is_court_view(self, frame, template_gray, threshold=COURT_THRESHOLD):
        w = min(COURT_WIDTH, frame.shape[1])
        h = max(1, int(round(frame.shape[0] * w / frame.shape[1])))
        f = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        t = cv2.resize(template_gray, (w, h), interpolation=cv2.INTER_AREA)
        return float(cv2.matchTemplate(f, t, cv2.TM_CCOEFF_NORMED).max()) >= threshold

    BadmintonAnalysisSystem.is_court_view = is_court_view
    BadmintonAnalysisSystem._court_view_patched = True


# ---------------------------------------------------------------------------
# TrackNetV3：先预测整段视频 → detect_ball 按帧号查表
# ---------------------------------------------------------------------------
def _run_tracknet(video_path, out_dir):
    ckpt = os.path.join(TRACKNET_DIR, "ckpts", "TrackNet_best.pt")
    if not os.path.exists(ckpt):
        raise RuntimeError("找不到 TrackNetV3 权重: %s" % ckpt)
    eval_mode = "nonoverlap" if str(TRACKNET_MODE).lower().startswith("fast") else "weight"
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable, "predict.py",
        "--video_file", video_path,
        "--tracknet_file", ckpt,
        "--save_dir", out_dir,
        "--large_video",
        "--eval_mode", eval_mode,
        "--batch_size", str(TRACKNET_BATCH),
        "--max_sample_num", "60",
    ]
    print("[webui-tn] " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=TRACKNET_DIR)
    csv_path = os.path.join(
        out_dir, "%s_ball.csv" % os.path.splitext(os.path.basename(video_path))[0]
    )
    if r.returncode != 0 or not os.path.isfile(csv_path):
        raise RuntimeError("TrackNetV3 预测失败（exit %s），期望输出: %s" % (r.returncode, csv_path))
    return csv_path


def _patch_detector(csv_path):
    import csv as _csv

    from badminton_analysis.detection.shuttlecock import ShuttlecockTracker
    from badminton_analysis.system import BadmintonAnalysisSystem

    points = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            try:
                frame_no = int(float(row.get("Frame", -1)))
                vis = int(float(row.get("Visibility", 0) or 0))
                x = float(row.get("X", 0) or 0)
                y = float(row.get("Y", 0) or 0)
            except Exception:
                continue
            if vis > 0 and (x != 0 or y != 0):
                points[frame_no] = (x, y)
    if not points:
        raise RuntimeError("TrackNetV3 没有预测到任何羽毛球位置（检查视频/权重/对比度）")
    print("[webui-tn] TrackNet 有效检出 %d 帧羽毛球" % len(points), flush=True)
    _TN["points"] = points
    _TN["frame"] = 0

    if not getattr(BadmintonAnalysisSystem, "_tn_frame_patched", False):
        _orig_process_frame = BadmintonAnalysisSystem._process_frame

        def _process_frame(self, frame, template_gray, corners, roi_corners, frame_count, out, detect_frame_count):
            _TN["frame"] = frame_count
            return _orig_process_frame(self, frame, template_gray, corners, roi_corners, frame_count, out, detect_frame_count)

        BadmintonAnalysisSystem._process_frame = _process_frame
        BadmintonAnalysisSystem._tn_frame_patched = True

    if not getattr(ShuttlecockTracker, "_tn_detect_patched", False):
        _orig_init = ShuttlecockTracker.__init__

        def __init__(self, *a, **k):
            _orig_init(self, *a, **k)
            self.max_jump_pixels = max(getattr(self, "max_jump_pixels", 0), 420)
            self.prediction_gate_pixels = max(getattr(self, "prediction_gate_pixels", 0), 420)
            self.max_missing_frames = max(getattr(self, "max_missing_frames", 0), 6)

        def detect_ball(self, frame, conf=0.18, roi_corners=None):
            idx = int(_TN["frame"]) - 1  # system 的 frame_count 从 1 计，CSV 的 Frame 从 0 计
            p = _TN["points"].get(idx)
            if not p:
                return [0, 0]
            x, y = int(round(p[0])), int(round(p[1]))
            h, w = frame.shape[:2]
            if x < 0 or y < 0 or x >= w or y >= h:
                return [0, 0]
            return [x, y]

        ShuttlecockTracker.__init__ = __init__
        ShuttlecockTracker.detect_ball = detect_ball
        ShuttlecockTracker._tn_detect_patched = True


# ---------------------------------------------------------------------------
# 包装 webui.pipeline.run_analysis：TrackNet → 原分析 → 3D 拟合 → 叠加
# ---------------------------------------------------------------------------
def _install_run_analysis_patch():
    import webui.pipeline as pipeline

    if getattr(pipeline, "_gb_tn_patched", False):
        return
    orig_run_analysis = pipeline.run_analysis

    def run_analysis(video_path, template_path, corners, options, progress_cb=None):
        t0 = time.time()
        name = os.path.splitext(os.path.basename(video_path))[0]
        tn_dir = os.path.abspath(os.path.join("outputs", "_tracknet"))
        shutil.rmtree(tn_dir, ignore_errors=True)

        print("[webui-tn] === 1/3 TrackNetV3 检测（mode=%s, batch=%d）===" % (TRACKNET_MODE, TRACKNET_BATCH), flush=True)
        csv_path = _run_tracknet(video_path, tn_dir)
        print("[webui-tn] TrackNet 完成，用时 %.0f 秒" % (time.time() - t0), flush=True)

        _patch_detector(csv_path)
        result = orig_run_analysis(
            video_path=video_path, template_path=template_path,
            corners=corners, options=options, progress_cb=progress_cb,
        )
        out_dir = os.path.abspath(result["output_dir"])

        # 把 TrackNet CSV 留进输出目录（给 3D 拟合和下载用）
        try:
            dst_csv = os.path.join(out_dir, "tracknet_%s" % os.path.basename(csv_path))
            shutil.copy2(csv_path, dst_csv)
        except Exception as exc:
            print("[webui-tn] 复制 CSV 失败（忽略）: %s" % exc, flush=True)

        if SKIP_FIT:
            print("[webui-tn] GB_TN_SKIP_FIT=1，跳过 3D 拟合与叠加", flush=True)
            return result

        try:
            t1 = time.time()
            print("[webui-tn] === 2/3 3D 弹道拟合（%d 进程，可稍等几分钟）===" % FIT_JOBS, flush=True)
            subprocess.run([sys.executable, FIT_SCRIPT, out_dir, "--jobs", str(FIT_JOBS)], check=True)
            print("[webui-tn] === 3/3 3D 球速叠加视频 ===", flush=True)
            subprocess.run([sys.executable, SPEED_SCRIPT, out_dir], check=True)
            speed_video = os.path.join(out_dir, "web_detect_%s_3dspeed.mp4" % name)
            if os.path.isfile(speed_video):
                result["video"] = speed_video
                result["speed_video"] = speed_video
                print("[webui-tn] 3D 球速视频: %s（拟合+叠加热 %.0f 秒）" % (speed_video, time.time() - t1), flush=True)
            else:
                print("[webui-tn] 未生成 3D 球速视频，返回原标注视频", flush=True)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print("[webui-tn] 3D 拟合/叠加失败（继续返回 TrackNet 版原视频）: %s" % exc, flush=True)

        print("[webui-tn] 全部完成，总用时 %.0f 秒" % (time.time() - t0), flush=True)
        return result

    pipeline.run_analysis = run_analysis
    pipeline._gb_tn_patched = True
    print("[webui-tn] 已接入 TrackNetV3 + 3D 球速（jobs=%d, skip_fit=%s）" % (FIT_JOBS, SKIP_FIT), flush=True)


def _patch_gradio_launch():
    """仓库 webui/app.py 末行是 launch(theme=gr.themes.Soft())；gradio 4.x 的
    Blocks.launch() 不接受 theme（theme 是 Blocks 构造参数）→ TypeError。
    给 launch 加一层兼容：吞掉 theme 参数。"""
    import gradio as gr

    cls = gr.Blocks
    if getattr(cls, "_gb_theme_launch_patched", False):
        return
    _orig_launch = cls.launch

    def launch(self, *a, **k):
        k.pop("theme", None)
        return _orig_launch(self, *a, **k)

    cls.launch = launch
    cls._gb_theme_launch_patched = True

    # gradio launch 里会 networking.url_ok(self.local_url) 探测 localhost；容器里
    # server_name=0.0.0.0 + 代理环境变量会让这个探测失败 → 报 "When localhost is not
    # accessible..."。Modal 的 web_server 直接把 7860 端口转出来，这里直接放过检查。
    import gradio.networking as gnet

    if not getattr(gnet, "_gb_url_ok_patched", False):
        gnet.url_ok = lambda *a, **k: True
        gnet._gb_url_ok_patched = True

    # gradio 4.44.1 的 /info 有个 bug：某些 JSON schema 的 additionalProperties 是布尔值
    # （如 gr.State 推断出的类型），json_schema_to_python_type 递归进去后 "const" in False
    # → TypeError → GET /info 500，Gradio 前端起不来。包一层：非 dict 的 schema 直接给 Any。
    import gradio_client.utils as gcu

    if not getattr(gcu, "_gb_safe_schema_patched", False):
        _orig_jst = gcu._json_schema_to_python_type

        def _safe_jst(schema, defs):
            if not isinstance(schema, dict):
                return "Any"
            return _orig_jst(schema, defs)

        gcu._json_schema_to_python_type = _safe_jst
        gcu._gb_safe_schema_patched = True
    print("[webui-tn] gradio patched: launch/url_ok/api_info-schema (gcu=%s)" % gcu.__file__, flush=True)


def _patch_starlette_templates():
    """gradio 4.44.1 的 routes.py 用旧式 Jinja2Templates.TemplateResponse(name, context)；
    新版 starlette（0.4x）改成 (request, name, context)。不兼容时 GET / 直接 500
    （TypeError: unhashable type: 'dict'，jinja2 拿 context dict 当模板名）。
    给 TemplateResponse 加一层兼容：旧式调用映射到新式。"""
    try:
        from starlette.templating import Jinja2Templates
    except Exception:
        return
    if getattr(Jinja2Templates, "_gb_old_sig_patched", False):
        return
    _orig = Jinja2Templates.TemplateResponse

    def TemplateResponse(self, *args, **kwargs):
        if args and isinstance(args[0], str):
            name = args[0]
            ctx = args[1] if len(args) > 1 else kwargs.pop("context", None)
            if isinstance(ctx, dict) and ctx.get("request") is not None:
                return _orig(self, ctx["request"], name, ctx, *args[2:], **kwargs)
        return _orig(self, *args, **kwargs)

    Jinja2Templates.TemplateResponse = TemplateResponse
    Jinja2Templates._gb_old_sig_patched = True
    print("[webui-tn] starlette TemplateResponse old-signature shim installed", flush=True)


def main():
    os.chdir(REPO)
    _patch_gradio_launch()
    _patch_starlette_templates()
    _patch_chinese_hud()
    _patch_court_view()
    _install_run_analysis_patch()
    runpy.run_module("webui.app", run_name="__main__")


if __name__ == "__main__":
    main()
