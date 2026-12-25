"""Good-Badminton × Modal —— 可复用的羽毛球视频分析部署（单文件应用）。

把开源项目 Good-Badminton（https://github.com/yo-WASSUP/Good-Badminton）
部署到 Modal：GPU 按秒计费，支持命令行批处理与浏览器 WebUI 两种用法。

用法（在项目根目录执行）：

    # 批处理（推荐）：模板图可自动检测四角，失败时用 --corners 传入
    modal run modal_app.py --video "match.mp4" --template "court.png"
    modal run modal_app.py --video "match.mp4" --template "court.png" \\
        --corners "x1,y1;x2,y2;x3,y3;x4,y4"

    # 在线 WebUI（Gradio）
    modal serve modal_app.py      # 临时预览地址
    modal deploy modal_app.py     # 永久地址

    # 只重做球速叠加（不重跑 GPU）：见 scripts/add_ball_speed.py

    # 3D 球速（物理弹道拟合 + 叠加视频，纯 CPU，对 Volume 上已有的 run）
    modal run modal_app.py::fit_speed --run-id run_<id>

环境变量（可选）：GB_GPU（默认 T4）、GB_VOLUME（默认 good-badminton）、
GB_REPO_URL / GB_WEIGHTS_BASE（换 fork / 镜像）、GB_MATCH_WIDTH（480）、
GB_COURT_THRESHOLD（0.60）、GB_TRACKNET_URL / GB_TRACKNET_CKPT_URL（换 TrackNetV3 源）。

羽毛球检测默认走 TrackNetV3（qaz812345/TrackNetV3，MIT），可用
`--ball-detector yolo` 回退到仓库自带的 yolo11s-ball.pt。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import modal

# ---------------------------------------------------------------------------
# 配置（可用环境变量覆盖）
# ---------------------------------------------------------------------------
GPU = os.environ.get("GB_GPU", "T4")
VOLUME_NAME = os.environ.get("GB_VOLUME", "good-badminton")
REPO_URL = os.environ.get("GB_REPO_URL", "https://github.com/yo-WASSUP/Good-Badminton.git")
WEIGHTS_BASE = os.environ.get(
    "GB_WEIGHTS_BASE",
    "https://github.com/yo-WASSUP/Good-Badminton/releases/download/v0.1.0",
)
# “是不是球场视角”的匹配参数：先缩到 COURT_MATCH_WIDTH 宽再比，阈值见下
COURT_MATCH_WIDTH = int(os.environ.get("GB_MATCH_WIDTH", "480"))
COURT_MATCH_THRESHOLD = float(os.environ.get("GB_COURT_THRESHOLD", "0.60"))

# TrackNetV3（MIT）：仓库 + TrackNet_best.pt 权重
TRACKNET_DIR = "/opt/TrackNetV3"
TRACKNET_URL = os.environ.get("GB_TRACKNET_URL", "https://github.com/qaz812345/TrackNetV3.git")
TRACKNET_CKPT_URL = os.environ.get(
    "GB_TRACKNET_CKPT_URL",
    "https://huggingface.co/rahulanantharama/TrackNetV3-badminton/resolve/main/TrackNet_best.pt",
)
TRACKNET_CKPT_MIRROR = os.environ.get(
    "GB_TRACKNET_CKPT_MIRROR",
    "https://hf-mirror.com/rahulanantharama/TrackNetV3-badminton/resolve/main/TrackNet_best.pt",
)

REPO = "/opt/Good-Badminton"
WEIGHTS = f"{REPO}/weights"
VOL = "/vol"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GB_SCRIPTS = "/opt/gb/scripts"  # 容器内挂载本地 scripts/ 的位置（fit_speed 用）

app = modal.App("good-badminton")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# 用完整的 python:3.11-bookworm（不是 slim）：
# 仓库 badminton_analysis/system.py 顶层 `import tkinter`，slim 镜像没有 tkinter。
image = (
    modal.Image.from_registry("python:3.11-bookworm", add_python=None)
    .apt_install("git", "curl", "ffmpeg", "libgl1", "libglib2.0-0")
    .run_commands(
        f"git clone --depth 1 {REPO_URL} {REPO}",
        f"mkdir -p {WEIGHTS} && cd {WEIGHTS} && "
        f"curl -fL -O {WEIGHTS_BASE}/yolo11s-ball.pt -O {WEIGHTS_BASE}/yolo11n-pose.pt",
        # TrackNetV3 源码 + TrackNet 权重（InpaintNet 权重未上传镜像站，暂不装）
        f"git clone --depth 1 {TRACKNET_URL} {TRACKNET_DIR} && mkdir -p {TRACKNET_DIR}/ckpts && "
        f"(curl -fL --retry 3 -o {TRACKNET_DIR}/ckpts/TrackNet_best.pt '{TRACKNET_CKPT_URL}' "
        f"|| curl -fL --retry 3 -o {TRACKNET_DIR}/ckpts/TrackNet_best.pt '{TRACKNET_CKPT_MIRROR}')",
    )
    # GPU 版 torch / onnxruntime（不要用仓库 requirements.txt 里的 CPU 版）
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "onnxruntime-gpu==1.20.2",  # 1.20.1 已从 PyPI 撤版，用 1.20.2
        "numpy>=1.21.6,<2.0",
        "pillow>=9.2.0,<12.0",
        "opencv-python==4.10.0.84",
        "ultralytics>=8.0.0",
        "rtmlib>=0.0.1",
        "pandas>=1.3.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "moviepy>=1.0.3,<2.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "openpyxl>=3.0.0",
        "gradio>=4.40,<5",
        # TrackNetV3 predict.py 依赖
        "parse",
        "tqdm",
        "pycocotools",
    )
    # gradio 4.44 与 huggingface_hub>=1.0 不兼容（HfFolder 被移除 → ImportError）→ 固定 <1.0
    .pip_install("huggingface_hub<1.0")
    # 构建期校验 TrackNetV3 权重确实能加载（放在 torch 装好之后）
    .run_commands(
        f"python -c \"import torch; d=torch.load('{TRACKNET_DIR}/ckpts/TrackNet_best.pt', map_location='cpu'); "
        f"assert 'param_dict' in d and 'model' in d; "
        f"print('TrackNetV3 ckpt OK', d['param_dict']['seq_len'], d['param_dict']['bg_mode'])\""
    )
    .env(
        {
            "GRADIO_SERVER_NAME": "0.0.0.0",
            "GRADIO_ANALYTICS_ENABLED": "False",
            "PYTHONUNBUFFERED": "1",
            "YOLO_CONFIG_DIR": "/tmp/good-badminton-ultralytics",
        }
    )
    # 本地脚本挂进容器（copy=False：容器启动时挂载，不占镜像层、改脚本不触发重建）
    # 注意：add_local_* 必须是 image 链的最后一步，后面不能再有 .env()/.run_commands()
    .add_local_file(
        os.path.join(BASE_DIR, "scripts", "fit_ball_trajectory.py"),
        f"{GB_SCRIPTS}/fit_ball_trajectory.py",
    )
    .add_local_file(
        os.path.join(BASE_DIR, "scripts", "add_3d_speed.py"),
        f"{GB_SCRIPTS}/add_3d_speed.py",
    )
    .add_local_file(
        os.path.join(BASE_DIR, "scripts", "webui_tracknet_patch.py"),
        f"{GB_SCRIPTS}/webui_tracknet_patch.py",
    )
    .add_local_file(
        os.path.join(BASE_DIR, "scripts", "modal_web_app.py"),
        f"{GB_SCRIPTS}/modal_web_app.py",
    )
    .add_local_dir(os.path.join(BASE_DIR, "web"), "/opt/gb/web")
)


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _enter_repo():
    os.chdir(REPO)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)


def _volume_path(path: str) -> str:
    """Volume 内路径（/in/...、/out/...）-> 容器内挂载路径（/vol/in/...）。

    modal volume put/get 用的 /in/... 是相对 Volume 根目录的；
    容器里 Volume 挂在 /vol 下，所以实际文件在 /vol/in/...。
    """
    if path.startswith(VOL + "/") or os.path.exists(path):
        return path
    return os.path.join(VOL, path.lstrip("/"))


# ---------------------------------------------------------------------------
# 兼容补丁（对仓库代码的 monkeypatch，均幂等）
# ---------------------------------------------------------------------------
def _patch_chinese_hud():
    """修中文 HUD 变 ?????? 的问题。

    仓库 StatsVisualizer._find_chinese_font() 只认 C:/Windows/Fonts/ 下的字体，
    Linux 容器里一个都找不到 → font_path=None → 回退到 cv2.putText（只支持 ASCII）
    → 中文全渲染成问号。让它找不到系统字体时用仓库根目录自带的 simhei.ttf（PIL 渲染）。
    """
    from badminton_analysis.visualization.stats import StatsVisualizer

    if getattr(StatsVisualizer, "_cjk_font_patched", False):
        return
    orig_find = StatsVisualizer._find_chinese_font

    def _find_chinese_font(self):
        return orig_find(self) or next(
            (p for p in (os.path.join(REPO, "simhei.ttf"),) if os.path.exists(p)), None
        )

    StatsVisualizer._find_chinese_font = _find_chinese_font
    StatsVisualizer._cjk_font_patched = True


def _patch_court_view(threshold: float | None = None, width: int | None = None):
    """放宽“是不是球场视角”的判定，让输出视频覆盖更多帧。

    仓库原实现：整帧 1920x1080 灰度和模板做 TM_CCOEFF_NORMED，阈值 0.75。
    手持/会轻微漂移的视频里帧间像素差异大，大部分帧过不了 0.75；且
    process_video 只把 is_court=True 的帧写进输出视频（其余帧直接跳过），
    实测 5.5 分钟手机视频 8325 帧只有 852 帧通过 → 输出视频只剩 ~34 秒。
    改成先缩到 width 宽再比 + 更低的阈值：对轻微抖动不敏感（实测约 96% 帧通过）。
    """
    import cv2
    from badminton_analysis.system import BadmintonAnalysisSystem

    if getattr(BadmintonAnalysisSystem, "_court_view_patched", False):
        return
    th = COURT_MATCH_THRESHOLD if threshold is None else float(threshold)
    wd = COURT_MATCH_WIDTH if width is None else int(width)

    def is_court_view(self, frame, template_gray, threshold=th):
        w = min(wd, frame.shape[1])
        h = max(1, int(round(frame.shape[0] * w / frame.shape[1])))
        f = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        t = cv2.resize(template_gray, (w, h), interpolation=cv2.INTER_AREA)
        return float(cv2.matchTemplate(f, t, cv2.TM_CCOEFF_NORMED).max()) >= threshold

    BadmintonAnalysisSystem.is_court_view = is_court_view
    BadmintonAnalysisSystem._court_view_patched = True


# ---------------------------------------------------------------------------
# 羽毛球检测：TrackNetV3（替代仓库默认的 YOLO 单帧检测）
# ---------------------------------------------------------------------------
_TRACKNET_STATE: dict = {"frame": 0, "points": {}}


def _run_tracknet_video(video_path, out_dir, mode="fast", batch_size=8, max_sample_num=60):
    """跑 TrackNetV3 的 predict.py，返回 (csv 路径)。

    输出 CSV 列：Frame（0-based 帧号）, Visibility（0/1）, X, Y（原视频像素坐标）。
    mode="fast"  -> eval_mode=nonoverlap（每帧算一次，快，约 3-5 分钟 / 5.5 分钟 1080p）
    mode="accurate" -> eval_mode=weight（滑窗+时序集成，约 8 倍算力，召回略高）
    InpaintNet 权重暂未随镜像提供，这里只用 TrackNet 主模型。
    """
    ckpt = os.path.join(TRACKNET_DIR, "ckpts", "TrackNet_best.pt")
    if not os.path.exists(ckpt):
        raise RuntimeError(f"找不到 TrackNetV3 权重: {ckpt}")
    eval_mode = "nonoverlap" if str(mode).lower().startswith("fast") else "weight"
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable, "predict.py",
        "--video_file", video_path,
        "--tracknet_file", ckpt,
        "--save_dir", out_dir,
        "--large_video",
        "--eval_mode", eval_mode,
        "--batch_size", str(int(batch_size)),
        "--max_sample_num", str(int(max_sample_num)),
    ]
    print("[tracknet] " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=TRACKNET_DIR)
    csv_path = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(video_path))[0]}_ball.csv")
    if r.returncode != 0 or not os.path.isfile(csv_path):
        raise RuntimeError(f"TrackNetV3 预测失败（exit {r.returncode}），期望输出: {csv_path}")
    return csv_path


def _patch_ball_detector_tracknet(csv_path):
    """把仓库的 ShuttlecockTracker.detect_ball 换成读 TrackNetV3 的预测 CSV。

    做法：
    - 统计每个 frame 的 (X, Y)（Visibility>0 才算）；
    - 包装 BadmintonAnalysisSystem._process_frame 记录当前全局帧号 frame_count（1-based）；
    - detect_ball 按帧号查表返回 [x, y]；update_trajectory / 画轨迹 / 写 jsonl 全部沿用仓库原逻辑；
    - 把运动门限放宽（杀球每帧位移常 >220px，原默认会把快球判成离群点）。
    """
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
    print(f"[tracknet] 有效检出 {len(points)} 帧羽毛球")
    _TRACKNET_STATE["points"] = points
    _TRACKNET_STATE["frame"] = 0

    if not getattr(BadmintonAnalysisSystem, "_tn_frame_patched", False):
        _orig_process_frame = BadmintonAnalysisSystem._process_frame

        def _process_frame(self, frame, template_gray, corners, roi_corners, frame_count, out, detect_frame_count):
            _TRACKNET_STATE["frame"] = frame_count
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
            idx = int(_TRACKNET_STATE["frame"]) - 1  # system 的 frame_count 从 1 计；TrackNet CSV 的 Frame 从 0 计
            p = _TRACKNET_STATE["points"].get(idx)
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
# 球速叠加（地面投影近似）
# ---------------------------------------------------------------------------
def _make_ball_speed_video(output_dir, metadata_path, detections_path, video_path, name=None):
    """把「球速（地面投影近似）」烧进成片，生成 web_detect_<name>_speed.mp4。

    仓库本身没有球速。这里用球场四角的单应把 shuttlecock.image 映射到地面平面
    (6.1m × 13.4m)，相邻成功检出帧的位移 / 时间差 = 速度；取最近 0.4s 的中位数平滑；
    间隔 >0.30s 或速度 >80 m/s 的样本直接丢弃（多为丢检/投影失真）。
    注意：只对贴地/低平球近似可信；高球被投到地面会放大位移，手持镜头漂移也会引入误差。
    """
    import statistics

    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    meta = json.load(open(metadata_path, encoding="utf-8"))
    fps = float(meta["video"]["fps"])
    corners = (meta.get("court") or {}).get("corners")
    if not corners or len(corners) != 4:
        print("[ball-speed] 没有球场四角，跳过")
        return None
    court = np.float32([[0, 0], [6.1, 0], [6.1, 13.4], [0, 13.4]])
    Hm = cv2.getPerspectiveTransform(np.float32(corners), court)

    records = []
    with open(detections_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    def _to_court(pt):
        q = cv2.perspectiveTransform(np.array([[pt]], dtype=np.float32), Hm)[0][0]
        return float(q[0]), float(q[1])

    MAX_GAP = 0.30
    MAX_SPEED = 80.0
    WINDOW = 0.40
    speeds = []          # 与 records / 输出视频帧一一对应
    prev = None
    recent = []
    seen_any = False
    for rec in records:
        t = rec.get("time_sec")
        if t is None:
            t = float(rec.get("frame", 0)) / fps
        ball = (rec.get("shuttlecock") or {}).get("image")
        val = None
        if ball and len(ball) == 2:
            seen_any = True
            cx, cy = _to_court(ball)
            if prev is not None:
                dt = t - prev[0]
                if 0 < dt <= MAX_GAP:
                    raw = ((cx - prev[1]) ** 2 + (cy - prev[2]) ** 2) ** 0.5 / dt
                    if raw <= MAX_SPEED:
                        recent.append((t, raw))
            prev = (t, cx, cy)
            recent = [(tt, s) for tt, s in recent if t - tt <= WINDOW]
            if recent:
                val = statistics.median(s for _, s in recent)
        else:
            prev = None
            recent = []
        speeds.append(val)

    if not seen_any:
        print("[ball-speed] 全程没检出羽毛球，跳过")
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[ball-speed] 视频打不开:", video_path)
        return None
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vfps = cap.get(cv2.CAP_PROP_FPS) or fps

    font_path = None
    for fp in (
        os.path.join(REPO, "simhei.ttf"),
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/simhei.ttf",
    ):
        if os.path.exists(fp):
            font_path = fp
            break
    fsize = max(22, int(Hh * 0.030))
    font = ImageFont.truetype(font_path, fsize) if font_path else None

    x0 = int(W * 0.345)
    y0 = int(Hh * 0.030)
    bw = int(W * 0.33)
    bh = int(fsize * 2.1)

    name = name or (meta.get("video") or {}).get("name") or "video"
    temp_path = os.path.join(output_dir, f"_speed_tmp_{int(time.time())}.mp4")
    out_path = os.path.join(output_dir, f"web_detect_{name}_speed.mp4")
    vw = cv2.VideoWriter(temp_path, cv2.VideoWriter_fourcc(*"mp4v"), vfps, (W, Hh))

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        val = speeds[idx] if idx < len(speeds) else None
        text = (
            f"球速(地面投影) {val:4.1f} m/s ≈ {val * 3.6:.0f} km/h"
            if val is not None
            else "球速(地面投影) --"
        )
        roi = frame[y0:y0 + bh, x0:x0 + bw]
        if roi.shape[0] == bh and roi.shape[1] == bw:
            bg = roi.copy()
            cv2.rectangle(bg, (0, 0), (bw - 1, bh - 1), (0, 0, 0), -1)
            blended = cv2.addWeighted(bg, 0.55, roi, 0.45, 0)
            if font is not None:
                pil = Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
                ImageDraw.Draw(pil).text(
                    (int(bw * 0.045), int(bh * 0.5)), text, font=font, fill=(255, 220, 60), anchor="lm"
                )
                frame[y0:y0 + bh, x0:x0 + bw] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            elif val is not None:
                cv2.putText(
                    blended,
                    f"ball {val:.1f} m/s",
                    (int(bw * 0.04), int(bh * 0.64)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (60, 220, 255),
                    2,
                    cv2.LINE_AA,
                )
                frame[y0:y0 + bh, x0:x0 + bw] = blended
            else:
                frame[y0:y0 + bh, x0:x0 + bw] = blended
        vw.write(frame)
        idx += 1
    cap.release()
    vw.release()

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
        os.replace(temp_path, out_path)  # 退回 mp4v，浏览器可能不能直接播

    print(f"[ball-speed] 已生成 {out_path}（{idx} 帧）")
    return out_path


# ---------------------------------------------------------------------------
# 方式 A：轻量 Web 服务（FastAPI，Modal asgi_app）：上传 → TrackNet → 分析 → 3D 球速
# ---------------------------------------------------------------------------
@app.function(image=image, gpu=GPU, timeout=7200, scaledown_window=600, max_containers=1)
@modal.asgi_app()
def webui():
    """浏览器入口（https://<workspace>--good-badminton-webui.modal.run）：
    上传视频 + 模板图 →（自动/手动点击）四角点 → 后台线程跑
    TrackNetV3 球检测 → 仓库原分析 → 3D 物理弹道拟合 → 3D 球速叠加视频；
    前端每 2 秒查 /status 轮询（无长连接/SSE），完成后在页面内播放并下载。
    实现见 scripts/modal_web_app.py（HTTP 接口）和 web/（前端）。
    """
    if GB_SCRIPTS not in sys.path:
        sys.path.insert(0, GB_SCRIPTS)
    import modal_web_app

    return modal_web_app.create_app()


# ---------------------------------------------------------------------------
# 方式 B：批处理函数（输入输出都在 Volume）
# ---------------------------------------------------------------------------
@app.function(image=image, gpu=GPU, timeout=3600, volumes={VOL: volume})
def analyze(
    input_path: str,
    template_path: str,
    corners: str = "",
    pose_family: str = "yolo-pose",
    pose_mode: str = "balanced",
    language: str = "zh",
    keep_audio: bool = True,
    run_id: str = "",
    court_threshold: float = COURT_MATCH_THRESHOLD,
    match_width: int = COURT_MATCH_WIDTH,
    skip_ball_speed: bool = False,
    ball_detector: str = "tracknet",
    tracknet_mode: str = "fast",
    tracknet_batch: int = 8,
):
    _enter_repo()
    from webui.pipeline import prepare_court, run_analysis

    _patch_chinese_hud()
    _patch_court_view(threshold=court_threshold, width=match_width)

    input_path = _volume_path(input_path)
    template_path = _volume_path(template_path)

    parsed = None
    if corners.strip():
        parsed = [
            (int(float(x)), int(float(y)))
            for x, y in (p.split(",") for p in corners.split(";") if p.strip())
        ]
        if len(parsed) != 4:
            raise ValueError("corners 必须是 4 个点：'x1,y1;x2,y2;x3,y3;x4,y4'（模板图分辨率坐标）")

    if not parsed:
        info = prepare_court(template_path)
        if not info.get("corners"):
            raise RuntimeError(
                "球场自动检测失败：请用 WebUI（modal serve）在模板图上点出四个角点，"
                "或用 web/pick_corners.html 取点后通过 --corners 'x1,y1;x2,y2;x3,y3;x4,y4' 传入"
            )
        parsed = [(int(x), int(y)) for x, y in info["corners"]]

    options = {
        "pose_family": pose_family,
        "pose_mode": pose_mode,
        "language": language,
        "audio": keep_audio,
        "show_skeletons": True,
        "show_player_trajectories": True,
        "show_court_trajectory": True,
        "show_shuttlecock_trajectory": True,
        "show_player_stats": True,
        "show_pose_roi": True,
        "visualize_positions": True,
        # 相对路径依赖 cwd，这里显式给绝对路径
        "ball_model": f"{WEIGHTS}/yolo11s-ball.pt",
        "yolo_pose_model": f"{WEIGHTS}/yolo11n-pose.pt",
    }

    tracknet_csv_local = None
    if str(ball_detector).lower() == "tracknet":
        tn_dir = os.path.abspath(os.path.join("outputs", "_tracknet"))
        shutil.rmtree(tn_dir, ignore_errors=True)
        t0 = time.time()
        print(f"[tracknet] 开始预测羽毛球轨迹（mode={tracknet_mode}, batch={tracknet_batch}）...")
        csv_path = _run_tracknet_video(input_path, tn_dir, mode=tracknet_mode, batch_size=tracknet_batch)
        print(f"[tracknet] 预测完成，用时 {time.time() - t0:.0f} 秒")
        _patch_ball_detector_tracknet(csv_path)
        tracknet_csv_local = csv_path

    result = run_analysis(
        video_path=input_path,
        template_path=template_path,
        corners=parsed,
        options=options,
    )

    tracknet_csv_out = None
    if tracknet_csv_local:
        try:
            dst_tn = os.path.join(
                os.path.abspath(result["output_dir"]),
                "tracknet_" + os.path.basename(tracknet_csv_local),
            )
            shutil.copy2(tracknet_csv_local, dst_tn)
            tracknet_csv_out = dst_tn
        except Exception as exc:
            print("[tracknet] 复制轨迹 CSV 失败（忽略）:", exc)

    speed_video = None
    if not skip_ball_speed:
        try:
            speed_video = _make_ball_speed_video(
                output_dir=os.path.abspath(result["output_dir"]),
                metadata_path=os.path.abspath(result["metadata"]),
                detections_path=os.path.abspath(result["detections"]),
                video_path=os.path.abspath(result["video"]),
                name=os.path.splitext(os.path.basename(input_path))[0],
            )
        except Exception as exc:  # 叠加失败不影响主结果
            import traceback

            print("[ball-speed] 生成失败，继续:", exc)
            traceback.print_exc()

    run_id = run_id or f"run_{int(time.time())}"
    src = os.path.abspath(result["output_dir"])
    dst = os.path.join(VOL, "out", run_id)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    volume.commit()

    def rebase(path):
        if not path:
            return path
        return os.path.join(dst, os.path.relpath(os.path.abspath(path), src))

    return {
        "run_id": run_id,
        "output_dir": dst,
        "video": rebase(result["video"]),
        "metadata": rebase(result["metadata"]),
        "detections": rebase(result["detections"]),
        "speed_video": rebase(speed_video) if speed_video else None,
        "tracknet_csv": rebase(tracknet_csv_out) if tracknet_csv_out else None,
        "ball_detector": ball_detector,
        "visualizations": [rebase(p) for p in result.get("visualizations", [])],
        "corners": parsed,
    }


# ---------------------------------------------------------------------------
# 3D 球速：物理弹道拟合 + 叠加视频（纯 CPU 函数，不用 GPU）
# ---------------------------------------------------------------------------
@app.function(image=image, cpu=8, timeout=7200, volumes={VOL: volume})
def fit_speed(
    run_id: str,
    jobs: int = 8,
    min_obs: int = 6,
    max_gap: int = 4,
    split_jump_px: float = 110.0,
    fit_drag: bool = False,
    skip_fit: bool = False,
):
    """对 Volume 上已有的 run 做 3D 弹道拟合 + 3D 球速叠加视频（纯 CPU）。

    用法：modal run modal_app.py::fit_speed --run-id run_1798088472
    可选：--jobs 8 --min-obs 6 --max-gap 4 --split-jump-px 110 --fit-drag --skip-fit（只重渲染视频）

    容器内执行 /opt/gb/scripts/fit_ball_trajectory.py（多进程拟合）和 add_3d_speed.py，
    结果写回 Volume：out/<run_id>/trajectory_fit/ 与 web_detect_<名>_3dspeed.mp4。
    """
    from collections import Counter

    run_dir = os.path.join(VOL, "out", run_id)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError("Volume 上没有 %s（先跑一次 modal run 生成 run）" % run_dir)
    fit_script = f"{GB_SCRIPTS}/fit_ball_trajectory.py"
    speed_script = f"{GB_SCRIPTS}/add_3d_speed.py"

    if not skip_fit:
        cmd = [
            sys.executable, fit_script, run_dir,
            "--jobs", str(jobs),
            "--min-obs", str(min_obs),
            "--max-gap", str(max_gap),
            "--split-jump-px", str(split_jump_px),
        ]
        if fit_drag:
            cmd.append("--fit-drag")
        subprocess.run(cmd, check=True)

    subprocess.run([sys.executable, speed_script, run_dir], check=True)
    volume.commit()

    with open(os.path.join(run_dir, "metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    name = (meta.get("video") or {}).get("name") or "video"
    fit_json = os.path.join(run_dir, "trajectory_fit", "trajectory_fit.json")
    segs = []
    if os.path.isfile(fit_json):
        with open(fit_json, "r", encoding="utf-8") as f:
            segs = json.load(f).get("segments", [])
    out_video = os.path.join(run_dir, "web_detect_%s_3dspeed.mp4" % name)
    summary = {
        "run_id": run_id,
        "run_dir": run_dir,
        "fit_dir": os.path.join(run_dir, "trajectory_fit"),
        "speed_video": out_video if os.path.isfile(out_video) else None,
        "segments": len(segs),
        "confidence": dict(Counter(s.get("confidence", "low") for s in segs)),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return summary


@app.local_entrypoint()
def main(
    video: str,
    template: str,
    corners: str = "",
    pose_family: str = "yolo-pose",
    pose_mode: str = "balanced",
    language: str = "zh",
    out_dir: str = "./badminton_out",
    court_threshold: float = COURT_MATCH_THRESHOLD,
    match_width: int = COURT_MATCH_WIDTH,
    skip_ball_speed: bool = False,
    ball_detector: str = "tracknet",
    tracknet_mode: str = "fast",
    tracknet_batch: int = 8,
):
    run_id = f"run_{int(time.time())}"
    remote_in = f"/in/{run_id}"

    for local_file in (video, template):
        # 远端路径写全文件名，避免 modal volume put 把目录当文件处理
        remote_file = f"{remote_in}/{os.path.basename(local_file)}"
        subprocess.run(
            [sys.executable, "-m", "modal", "volume", "put", VOLUME_NAME, local_file, remote_file],
            check=True,
        )

    res = analyze.remote(
        input_path=f"{remote_in}/{os.path.basename(video)}",
        template_path=f"{remote_in}/{os.path.basename(template)}",
        corners=corners,
        pose_family=pose_family,
        pose_mode=pose_mode,
        language=language,
        run_id=run_id,
        court_threshold=court_threshold,
        match_width=match_width,
        skip_ball_speed=skip_ball_speed,
        ball_detector=ball_detector,
        tracknet_mode=tracknet_mode,
        tracknet_batch=tracknet_batch,
    )

    out_dir_abs = os.path.abspath(out_dir)
    os.makedirs(out_dir_abs, exist_ok=True)
    target = os.path.join(out_dir_abs, run_id)

    def _remove(path):
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)

    # Modal 1.6.4 的 `volume get` 下载目录有个坑：本地目标目录必须事先存在。
    # 不存在时所有条目都被映射到同一个路径，先写出 0 字节文件，随后建目录就报
    # WinError 183（当文件已存在时，无法创建该文件）。
    # 所以先建好空 staging 目录再下载；文件会落在 stage/<run_id>/ 下，再移到 target。
    stage = os.path.join(out_dir_abs, f".dl_{run_id}")
    _remove(stage)
    os.makedirs(stage)
    subprocess.run(
        [sys.executable, "-m", "modal", "volume", "get", VOLUME_NAME, f"/out/{run_id}", stage, "--force"],
        check=True,
    )
    nested = os.path.join(stage, run_id)
    src_root = nested if os.path.isdir(nested) else stage
    _remove(target)
    shutil.move(src_root, target)
    _remove(stage)

    rel_prefix = f"/out/{run_id}"
    summary = {
        "video": os.path.join(target, os.path.relpath(res["video"], f"/vol{rel_prefix}")),
        "metadata": os.path.join(target, os.path.relpath(res["metadata"], f"/vol{rel_prefix}")),
        "detections": os.path.join(target, os.path.relpath(res["detections"], f"/vol{rel_prefix}")),
        "speed_video": os.path.join(target, os.path.relpath(res["speed_video"], f"/vol{rel_prefix}"))
        if res.get("speed_video")
        else None,
        "tracknet_csv": os.path.join(target, os.path.relpath(res["tracknet_csv"], f"/vol{rel_prefix}"))
        if res.get("tracknet_csv")
        else None,
        "ball_detector": res.get("ball_detector"),
        "visualizations": len(res["visualizations"]),
        "corners": res["corners"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
