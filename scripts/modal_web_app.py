#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Good-Badminton 的轻量 Web 服务（FastAPI，Modal asgi_app 用）：
上传视频 + 模板图 → 自动/手动四角点 → 跑 TrackNetV3 检测 → 球场分析 → 3D 球速拟合 → 叠加视频 → 下载。

为什么不用仓库自带 Gradio WebUI：
  - 仓库 app.py 的 launch(theme=...) 在 gradio 4.x 不合法；
  - gradio 4.44 的 /info 在新版 gradio_client 下会崩；旧版 starlette 签名不兼容导致 GET / 500；
  - Gradio 的队列/心跳 SSE 在 Modal web_server 代理下容易断（ClientDisconnect / 会话丢失）。
这里换成纯 HTTP + 轮询（无长连接、无 SSE）：POST /run 立即返回 job_id，前端每 2 秒查 /status。

由 modal_app.py 的 webui()（@modal.asgi_app）调用：
    import modal_web_app; return modal_web_app.create_app()
"""

import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid

REPO = os.environ.get("GB_REPO_DIR", "/opt/Good-Badminton")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
FIT_SCRIPT = os.path.join(SCRIPTS_DIR, "fit_ball_trajectory.py")
SPEED_SCRIPT = os.path.join(SCRIPTS_DIR, "add_3d_speed.py")
JOBS_DIR = "/tmp/gb_jobs"
UPLOAD_DIR = "/tmp/gb_uploads"
WEB_DIR = os.path.join(os.path.dirname(SCRIPTS_DIR), "web")
PICK_CORNERS_HTML = os.environ.get("GB_PICK_TOOL", os.path.join(WEB_DIR, "pick_corners.html"))
FIT_JOBS = int(os.environ.get("GB_TN_JOBS") or max(1, min(8, os.cpu_count() or 2)))

_JOBS = {}
_PIPELINE_LOCK = threading.Lock()
_JOBS_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# 后台任务
# ---------------------------------------------------------------------------
def _enter_repo():
    """chdir 到仓库根目录并把仓库加进 sys.path（uvicorn 进程的 sys.path 不含 cwd）。"""
    os.chdir(REPO)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)


def _sanitize_name(name):
    base = os.path.basename(str(name or "file")).strip() or "file"
    return base.replace("\\", "_").replace("/", "_")


def _cleanup_old_jobs(keep=2):
    """删除旧的 job 目录（每次新任务只保留最近 keep 个）。"""
    if not os.path.isdir(JOBS_DIR):
        return
    dirs = []
    for n in os.listdir(JOBS_DIR):
        p = os.path.join(JOBS_DIR, n)
        if os.path.isdir(p):
            dirs.append((os.path.getmtime(p), n))
    dirs.sort(reverse=True)
    for _, n in dirs[keep:]:
        shutil.rmtree(os.path.join(JOBS_DIR, n), ignore_errors=True)


def _run_job(job_id):
    job = _JOBS[job_id]
    job_dir = os.path.join(JOBS_DIR, job_id)
    name = job["name"]

    def set_stage(stage, message):
        job["stage"] = stage
        job["message"] = message
        job["updated"] = time.time()
        print("[webui-job %s] %s: %s" % (job_id, stage, message), flush=True)

    try:
        set_stage("queued", "排队中（当前有其他任务在跑，一次只跑一个）…")
        with _PIPELINE_LOCK:
            t0 = time.time()
            _enter_repo()
            if SCRIPTS_DIR not in sys.path:
                sys.path.insert(0, SCRIPTS_DIR)
            import webui_tracknet_patch as W

            W._patch_chinese_hud()
            W._patch_court_view()

            # 1) TrackNetV3
            set_stage("tracknet", "TrackNetV3 预测羽毛球轨迹（视频越长越久，全片约 5–10 分钟）…")
            tn_dir = os.path.join(job_dir, "_tracknet")
            csv_path = W._run_tracknet(job["video_path"], tn_dir)
            print("[webui-job %s] tracknet done in %.0fs" % (job_id, time.time() - t0), flush=True)

            # 2) 仓库原分析流水线（球检测已换 TrackNet）
            set_stage("analyze", "姿态估计 / 轨迹绘制 / 球员统计 / 热力图…")
            W._patch_detector(csv_path)
            from webui.pipeline import run_analysis

            options = {
                "pose_family": "yolo-pose",
                "pose_mode": "balanced",
                "language": "zh",
                "audio": True,
                "show_skeletons": True,
                "show_player_trajectories": True,
                "show_court_trajectory": True,
                "show_shuttlecock_trajectory": True,
                "show_player_stats": True,
                "show_pose_roi": True,
                "visualize_positions": True,
                "ball_model": os.path.join(REPO, "weights", "yolo11s-ball.pt"),
                "yolo_pose_model": os.path.join(REPO, "weights", "yolo11n-pose.pt"),
            }
            result = run_analysis(
                video_path=job["video_path"], template_path=job["template_path"],
                corners=job["corners"], options=options,
            )
            out_dir = os.path.abspath(result["output_dir"])
            print("[webui-job %s] analysis done in %.0fs -> %s" % (job_id, time.time() - t0, out_dir), flush=True)

            # 把后续步骤需要的文件收敛到 job_dir
            for src_key, dst_name in (("metadata", "metadata.json"), ("detections", "detections.jsonl")):
                src = result.get(src_key)
                if src and os.path.isfile(src):
                    shutil.copy2(src, os.path.join(job_dir, dst_name))
            video_src = result.get("video")
            if video_src and os.path.isfile(video_src):
                base = os.path.basename(video_src)
                shutil.copy2(video_src, os.path.join(job_dir, base))
                job["video_file"] = base
            shutil.copy2(csv_path, os.path.join(job_dir, "tracknet_%s_ball.csv" % name))
            for p in result.get("visualizations", []):
                if os.path.isfile(p):
                    try:
                        shutil.copy2(p, os.path.join(job_dir, os.path.basename(p)))
                    except Exception:
                        pass
            shutil.rmtree(out_dir, ignore_errors=True)

            # 3) 3D 物理弹道拟合
            set_stage("fit", "3D 物理弹道拟合（%d 进程并行，段多时需几分钟）…" % FIT_JOBS)
            r = subprocess.run(
                [sys.executable, FIT_SCRIPT, job_dir, "--jobs", str(FIT_JOBS)],
                capture_output=True, text=True, errors="ignore",
            )
            if r.returncode != 0:
                raise RuntimeError("3D 拟合失败：%s" % ((r.stderr or r.stdout or "")[-500:]))
            print("[webui-job %s] fit done at %.0fs" % (job_id, time.time() - t0), flush=True)

            # 4) 3D 球速叠加视频
            set_stage("overlay", "把 3D 球速烧录到视频（H.264 转码）…")
            r = subprocess.run(
                [sys.executable, SPEED_SCRIPT, job_dir],
                capture_output=True, text=True, errors="ignore",
            )
            if r.returncode != 0:
                raise RuntimeError("球速叠加失败：%s" % ((r.stderr or r.stdout or "")[-500:]))

            speed_name = "web_detect_%s_3dspeed.mp4" % name
            job["speed_video"] = speed_name if os.path.isfile(os.path.join(job_dir, speed_name)) else None
            if not job["speed_video"]:
                raise RuntimeError("3D 球速视频未生成（检查 fit 输出与叠加日志）")

            # 拟合摘要（置信度分布）
            try:
                import json as _json

                with open(os.path.join(job_dir, "trajectory_fit", "trajectory_fit.json"), encoding="utf-8") as f:
                    fj = _json.load(f)
                segs = fj.get("segments", [])
                conf = {"high": 0, "medium": 0, "low": 0}
                for s in segs:
                    conf[s.get("confidence", "low")] = conf.get(s.get("confidence", "low"), 0) + 1
                job["conf"] = conf
                job["segments"] = len(segs)
            except Exception as exc:
                print("[webui-job %s] 读 fit json 失败（忽略）: %s" % (job_id, exc), flush=True)

            print("[webui-job %s] ALL DONE in %.0fs" % (job_id, time.time() - t0), flush=True)

        set_stage("done", "完成")
        job["done"] = True
        job["elapsed"] = round(time.time() - job["t0"], 1)
    except Exception as exc:
        traceback.print_exc()
        job["error"] = str(exc)
        job["stage"] = "error"
        job["message"] = str(exc)
        job["done"] = True
        job["elapsed"] = round(time.time() - job["t0"], 1)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
def create_app():
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    os.makedirs(JOBS_DIR, exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    app = FastAPI(title="Good-Badminton Web")

    app.mount("/assets", StaticFiles(directory=os.path.join(WEB_DIR, "assets")), name="assets")

    def _upload_path(upload_id):
        if not upload_id or "/" in upload_id or ".." in upload_id:
            return None
        d = os.path.join(UPLOAD_DIR, upload_id)
        if not os.path.isdir(d):
            return None
        fs = [f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))]
        return os.path.join(d, fs[0]) if fs else None

    @app.get("/", response_class=FileResponse)
    def index():
        return FileResponse(os.path.join(WEB_DIR, "index.html"), media_type="text/html")

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/pick_corners.html")
    def pick_corners_tool():
        if not os.path.isfile(PICK_CORNERS_HTML):
            raise HTTPException(404, "pick_corners.html 未挂载到容器（检查 web/ 目录挂载）")
        return FileResponse(PICK_CORNERS_HTML, media_type="text/html; charset=utf-8")

    @app.get("/template/{upload_id}")
    def template_raw(upload_id: str):
        p = _upload_path(upload_id)
        if not p:
            raise HTTPException(404, "模板图不存在")
        return FileResponse(p)

    @app.post("/upload")
    async def upload(file: UploadFile = File(...)):
        uid = uuid.uuid4().hex[:12]
        safe = _sanitize_name(file.filename)
        d = os.path.join(UPLOAD_DIR, uid)
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, safe)
        size = 0
        with open(dst, "wb") as f:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                size += len(chunk)
        if size == 0:
            raise HTTPException(400, "空文件")
        return {"id": uid, "name": safe, "size": size}

    @app.post("/detect")
    async def detect(payload: dict):
        tpl = _upload_path(payload.get("template_id"))
        if not tpl:
            raise HTTPException(404, "模板图不存在（请重新上传）")
        try:
            _enter_repo()
            if SCRIPTS_DIR not in sys.path:
                sys.path.insert(0, SCRIPTS_DIR)
            import webui_tracknet_patch as W

            W._patch_chinese_hud()
            from webui.pipeline import prepare_court

            info = prepare_court(tpl)
            corners = info.get("corners")
            if corners:
                return {"corners": [[int(x), int(y)] for x, y in corners]}
            return {"corners": None}
        except Exception as exc:
            traceback.print_exc()
            return JSONResponse({"corners": None, "error": str(exc)}, status_code=200)

    @app.post("/run")
    async def run(payload: dict):
        video_path = _upload_path(payload.get("video_id"))
        template_path = _upload_path(payload.get("template_id"))
        corners = payload.get("corners") or []
        if not video_path:
            raise HTTPException(400, "请先上传视频")
        if not template_path:
            raise HTTPException(400, "请先上传模板图")
        if len(corners) != 4:
            raise HTTPException(400, "需要 4 个角点（左上、右上、右下、左下）")
        try:
            corners = [(int(round(float(p[0]))), int(round(float(p[1])))) for p in corners]
        except Exception:
            raise HTTPException(400, "角点格式不对")

        job_id = uuid.uuid4().hex[:10]
        # 用上传时的原文件名（含中文也行）；输出视频名 / metadata.video.name 都由它派生，保证一致
        name = os.path.splitext(os.path.basename(video_path))[0]
        job_dir = os.path.join(JOBS_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)
        _cleanup_old_jobs(keep=3)
        _JOBS[job_id] = {
            "job_id": job_id,
            "name": name,
            "video_path": video_path,
            "template_path": template_path,
            "corners": corners,
            "stage": "queued", "message": "已提交…", "done": False, "error": None,
            "t0": time.time(), "elapsed": None, "conf": None, "segments": None,
            "speed_video": None, "video_file": None,
        }
        with _JOBS_LOCK:
            if len(_JOBS) > 40:
                for k in list(_JOBS.keys())[:20]:
                    if _JOBS[k].get("done"):
                        _JOBS.pop(k, None)
        threading.Thread(target=_run_job, args=(job_id,), daemon=True).start()
        return {"job_id": job_id}

    @app.get("/status/{job_id}")
    def status(job_id: str):
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在（容器可能已回收，请重新运行）")
        return {
            "job_id": job_id, "stage": job.get("stage"), "message": job.get("message"),
            "done": bool(job.get("done")), "error": job.get("error"),
            "elapsed": job.get("elapsed") if job.get("done") else round(time.time() - job["t0"], 1),
            "conf": job.get("conf"), "segments": job.get("segments"),
            "has_video": bool(job.get("video_file")),
        }

    @app.get("/result/{job_id}/{key}")
    def result_file(job_id: str, key: str, download: int = 0):
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if job.get("error"):
            raise HTTPException(404, "任务失败，没有结果")
        job_dir = os.path.join(JOBS_DIR, job_id)
        name = job.get("name") or "video"
        mapping = {
            "speed_video": job.get("speed_video"),
            "video": job.get("video_file"),
            "detections": "detections.jsonl",
            "tracknet": "tracknet_%s_ball.csv" % name,
            "fit_json": os.path.join("trajectory_fit", "trajectory_fit.json"),
            "metadata": "metadata.json",
        }
        rel = mapping.get(key)
        if not rel:
            raise HTTPException(404, "未知文件")
        p = os.path.join(job_dir, rel)
        if not os.path.isfile(p):
            raise HTTPException(404, "文件不存在")
        media = "video/mp4" if rel.lower().endswith(".mp4") else None
        headers = None if download else {"Content-Disposition": "inline"}
        return FileResponse(p, media_type=media,
                            filename=(os.path.basename(rel) if download else None),
                            headers=headers)

    return app
