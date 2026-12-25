"""从视频里截一帧，作为 Good-Badminton 的球场模板图。

用法:
    python scripts/extract_frame.py match.mp4 court.png
    python scripts/extract_frame.py match.mp4 court.png --time 45

选帧要求：整块场地都在画面里、边界线清晰、机位稳定（比赛/多拍进行中都可以）。
模板分辨率最好和视频一致（直接截原始帧，不要缩放/裁剪）；换模板后角点要重新取。

依赖: ffmpeg —— 优先用 imageio-ffmpeg 自带的二进制（pip install imageio-ffmpeg），
否则用系统 PATH 里的 ffmpeg。
"""

import argparse
import os
import shutil
import subprocess
import sys


def find_ffmpeg():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def main():
    ap = argparse.ArgumentParser(description="从视频截一帧当球场模板图")
    ap.add_argument("video", help="输入视频路径")
    ap.add_argument("output", help="输出图片路径（png/jpg）")
    ap.add_argument("-t", "--time", type=float, default=15.0, help="截取第几秒（默认 15）")
    args = ap.parse_args()

    if not os.path.isfile(args.video):
        sys.exit(f"视频不存在: {args.video}")

    ff = find_ffmpeg()
    if not ff:
        sys.exit("找不到 ffmpeg：pip install imageio-ffmpeg，或安装系统 ffmpeg 并加入 PATH")

    cmd = [
        ff, "-y", "-v", "error",
        "-ss", str(args.time),
        "-i", args.video,
        "-frames:v", "1",
        args.output,
    ]
    subprocess.run(cmd, check=True)
    print(f"已保存模板帧: {args.output}（{os.path.getsize(args.output) / 1048576:.1f} MB）")
    print("提示：换模板图后，四角点坐标要相对新模板重新取（web/pick_corners.html）。")


if __name__ == "__main__":
    main()
