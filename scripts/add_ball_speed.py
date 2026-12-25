"""本地给已有运行结果补/重做「球速（地面投影）」叠加视频（不占用 GPU，也不重跑分析）。

用法（在项目根目录执行）:
    python scripts/add_ball_speed.py badminton_out/run_1798078590

读取该目录下的 metadata.json、detections.jsonl、web_detect_<名>.mp4，
生成 web_detect_<名>_speed.mp4（已存在会被覆盖）。

依赖: modal（复用 modal_app._make_ball_speed_video）、numpy、opencv-python-headless、
pillow、imageio-ffmpeg —— 见 requirements-tools.txt。
"""

import argparse
import glob
import os
import sys


def main():
    ap = argparse.ArgumentParser(description="给已有的 Good-Badminton 结果生成球速叠加视频")
    ap.add_argument("run_dir", help="包含 metadata.json / detections.jsonl / web_detect_*.mp4 的目录")
    ap.add_argument("--name", default=None, help="输出文件名里的 <名>，默认取 metadata.video.name")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    meta_path = os.path.join(run_dir, "metadata.json")
    det_path = os.path.join(run_dir, "detections.jsonl")
    if not os.path.isfile(meta_path) or not os.path.isfile(det_path):
        sys.exit(f"{run_dir} 里没有 metadata.json / detections.jsonl（先跑一次 modal run）")

    video_path = None
    for p in sorted(glob.glob(os.path.join(run_dir, "web_detect_*.mp4"))):
        if not p.endswith("_speed.mp4"):
            video_path = p
            break
    if not video_path:
        sys.exit(f"{run_dir} 里没有 web_detect_*.mp4（先跑一次 modal run，或用 WebUI 下载）")

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import modal_app
    except ImportError as exc:
        sys.exit(
            f"缺少依赖（{exc}）。请先安装: pip install -r requirements-tools.txt"
        )

    out = modal_app._make_ball_speed_video(
        output_dir=run_dir,
        metadata_path=meta_path,
        detections_path=det_path,
        video_path=video_path,
        name=args.name,
    )
    if out:
        print("完成:", out)


if __name__ == "__main__":
    main()
