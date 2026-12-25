# Good-Badminton on Modal

把开源项目 [Good-Badminton](https://github.com/yo-WASSUP/Good-Badminton)（AI 羽毛球视频分析：球员姿态/骨架、羽毛球轨迹、球场坐标映射、移动距离/速度、回合统计、热力图/散点图）部署到 [Modal](https://modal.com)：GPU 按秒计费，不用自己养机器；提供**命令行批处理**和**浏览器 WebUI**两种用法。

已内置对上游仓库在 Modal/Linux/手持视频上的坑的兼容修复（见下文），并对“中文变问号”“输出只剩 30 秒”做了实测修复。**羽毛球检测默认已从仓库的 `yolo11s-ball.pt` 换成 TrackNetV3**（MIT），同时保留 `--ball-detector yolo` 回退。

## 目录结构

```
good-badminton-modal/
├── modal_app.py              # Modal 应用：webui（网页服务）+ analyze（批处理）+ fit_speed（3D 球速 CPU）+ 本地入口
├── web/                      # Modal 挂载的前端目录，只放公开资源
│   ├── index.html            # 分析工作台，由 FastAPI 的 / 提供
│   ├── pick_corners.html     # 球场取点工具，可双击离线使用
│   └── assets/
│       ├── style.css         # 工作台、独立工具与内嵌模式共用样式
│       ├── app.js            # 上传、校准、运行和下载
│       ├── trajectory.js     # 首页像素球场示意图
│       └── corners.js        # 画布取点、外推和坐标回传
├── pick_corners.html         # 兼容旧入口，跳转至 web/
├── tools/pick_corners.html   # 兼容旧入口，跳转至 web/
├── scripts/
│   ├── extract_frame.py      # 从视频截一帧当球场模板图（ffmpeg）
│   ├── add_ball_speed.py     # 本地给已有结果补/重做「球速（地面投影）」叠加，不占 GPU
│   ├── fit_ball_trajectory.py # 物理弹道拟合原型：读 TrackNet CSV 拟合 3D 轨迹/初速度（实验性）
│   ├── add_3d_speed.py       # 本地把拟合出的 3D 球速烧进视频（web_detect_<名>_3dspeed.mp4）
│   ├── modal_web_app.py      # 网页服务：FastAPI 接口、静态资源和分析任务
│   └── webui_tracknet_patch.py # 仓库补丁集合（中文HUD/球场视角/TrackNet 查表），网页 worker 复用
├── requirements-tools.txt    # 本地脚本依赖（Modal 镜像依赖已写在 modal_app.py 里）
├── .gitignore
└── README.md
```

## 前置（全新 Modal 账号做 4 件事）

1. 注册并验证邮箱。
2. **绑定付款方式**：官方要求“使用 GPU 必须有有效付款方式”（控制台 Billing），不绑卡 GPU 函数起不来；新账号有赠送额度，以控制台为准。
3. 安装并认证本机 CLI：

   ```bash
   pip install modal
   modal setup        # 浏览器授权；失败就用 python -m modal setup
   ```

   凭证保存在 `C:\Users\<你>\.modal.toml`（Linux/macOS 为 `~/.modal.toml`），只需一次。
4. 不用手动建 Volume / App：`good-badminton` Volume 由脚本自动创建，App 首次运行时自动创建。

> 国内网络提示：`modal` CLI 走 gRPC。若系统代理是 SOCKS/需要认证，安装 `pip install -U "modal[api-proxy-support]"`；若报 `Could not connect to the Modal server` 先看 [status.modal.com](https://status.modal.com) 有没有在维护。

## 快速开始（批处理）

在项目根目录执行：

```bash
# 1) 准备模板帧：从视频截一帧清晰、整块场地都在画面里的（脚本需要 pip install imageio-ffmpeg 或系统 ffmpeg）
python scripts/extract_frame.py match.mp4 court.png --time 15

# 2) 运行（第一次会构建镜像：clone 仓库 + 装 torch + 下权重，约 3–6 分钟；之后命中缓存）
modal run modal_app.py --video match.mp4 --template court.png
```

跑完自动把结果拉到 `./badminton_out/run_<时间戳>/`，并打印一份 JSON 摘要（各文件路径、角点等）。

### 四角点从哪来？

| 情况 | 做法 |
|---|---|
| 自动检测成功 | 不用传 `--corners`，`prepare_court` 会在模板图上自动找球场四角 |
| 自动检测失败 / 画面缺角 | 用 `web/pick_corners.html`（双击用浏览器打开，本地计算不上传）：选图 → 选缺角模式 → 按提示点 → 复制 `x1,y1;x2,y2;x3,y3;x4,y4`（顺序：左上、右上、右下、左下，**模板图像素坐标**）→ `--corners "..."` |
| 缺 1 个角 | 下拉选「只缺 XX 角（三条边外推）」：点 3 个可见角 + 组成缺角的两条边界线各 2 个点，交点在画面外也可以（坐标可为负/超出宽高） |
| 缺 2 个及以上角、但四条边界线都在画面内 | 下拉选「缺两个或更多角，但四条边界都在画面内（四线外推）」：四条线各点 2 个点，自动求 4 个交点 |
| 想在页面上直接点 | 打开网页链接（`modal deploy modal_app.py` 输出，或本账号已部署的 `https://<workspace>--good-badminton-webui.us-east.modal.run/`）→ 上传视频/模板图 → 上传模板图后页面下方自动载入内嵌 `pick_corners.html`（已带入模板图）→ 选画面情况点击 → 点「应用到网页」→「开始分析」 |

⚠️ 点线时一定取**最外侧的边界线**（双打边线 + 底线），别点内侧单打线/发球线/中线；每条线上两点尽量拉开。**换模板图后角点必须重新取**。

## 网页链接：上传视频 → TrackNet + 3D 球速结果

**地址**：`https://<workspace>--good-badminton-webui.us-east.modal.run/`（`modal deploy modal_app.py` 的输出；`<workspace>` 换成你的 Modal workspace 名）。
**给任何人用**：浏览器打开 → 选视频和模板图 → 自动检测球场四角；**上传模板图后，页面下方内嵌的 `pick_corners.html` 会自动载入这张模板图**，选「画面情况」（四角在画面内 / 缺 1 角 / 四线外推）→ 按提示点击 → 点「应用到网页」（结果自动填进坐标框，也可直接粘贴/修改坐标；外推越界坐标如 `188,615;747,593;2012,880;312,1453` 走坐标框或 pick 工具均可）→ 点「开始分析」→ 等状态走完 `tracknet → analyze → fit → overlay` → 页面内直接播放带 3D 球速的视频，并给出下载（3D 球速视频 / 原标注视频 / detections.jsonl / TrackNet CSV / trajectory_fit.json）和各置信度段数。取角点工具也可单独访问 `https://…modal.run/pick_corners.html`（`GET /template/<upload_id>` 给内嵌工具取已上传模板图）。

- **实现**：`modal_app.py::webui` 是 `@modal.asgi_app`（FastAPI，`max_containers=1`、GPU、`timeout=7200`、`scaledown_window=600`），后端位于 `scripts/modal_web_app.py`，前端位于 `web/`（HTML、CSS 和原生 JS），离线使用取点工具时请保留整个 `web/` 目录。接口：`POST /upload`（存 `/tmp/gb_uploads`）、`POST /detect`（`prepare_court` 自动找四角）、`POST /run`（**立即返回 job_id**，后台线程顺序执行：TrackNetV3 predict.py → 仓库 `run_analysis`（球检测已 patch 成查 TrackNet CSV）→ `fit_ball_trajectory.py --jobs 8` → `add_3d_speed.py`）、`GET /status/<job_id>`（前端每 2 秒轮询，无长连接/SSE）、`GET /result/<job_id>/<key>`（视频 inline 播放 / `?download=1` 下载）。
- **实测**（24 秒片段 `clip24.mp4`，T4）：HTTP 直测全程 **147 秒**（TrackNet 60 s → 分析 57 s → 3D 拟合 16 s → 叠加 14 s）；浏览器全流程（上传→内嵌 pick_corners.html 点四角→应用→开始分析→轮询→出结果）**207 秒**，结果 `web_detect_clip24_3dspeed.mp4` 10.4 MB / 24.0 s / 1920×1080（H.264），4 段轨迹（中 1 / 低 3）。全片 5.5 分钟预计 15–20 分钟。
- **为什么不用仓库自带的 Gradio WebUI**：仓库 `webui/app.py` 的 `launch(theme=...)` 在 gradio 4.x 不合法；gradio 4.44 + 新版 starlette / huggingface_hub 有多个不兼容（`GET /` 500、`/info` 500）；Gradio 的 SSE 心跳/队列在 Modal `web_server` 代理下会断（`ClientDisconnect` / 会话丢失）。所以换成纯 HTTP + 轮询，单页前端。`scripts/webui_tracknet_patch.py` 里的补丁函数（中文 HUD、球场视角、TrackNet 查表）仍被网页 worker 复用；旧 `webui` 函数已被替换，同名同 URL。
- **限制**：一次只跑一个任务（`_PIPELINE_LOCK`，并发提交会排队）；上传文件 / 结果存在容器 `/tmp`，容器空闲 10 分钟缩容后清空（状态和结果都会丢，请从页面下载）；页面固定 yolo-pose / balanced / 中文 / 全部可视化开启，要改这些选项走 CLI `modal run`；自动检测失败时用内嵌的 `pick_corners.html` 取角（可重选画面情况/清空重来），或直接改坐标框。

## 常用命令

```bash
# 批处理（完整参数见下表）
modal run modal_app.py --video "羽毛球.mp4" --template "court.png" --corners "x1,y1;x2,y2;x3,y3;x4,y4"

# 不加球速叠加（省 ~6 分钟 CPU）
modal run modal_app.py --video "羽毛球.mp4" --template "court.png" --skip-ball-speed

# 在线网页（上传视频 → TrackNet + 3D 球速结果；实现见「网页链接」章节）
modal deploy modal_app.py       # 永久 URL（https://<workspace>--good-badminton-webui.modal.run）
modal serve modal_app.py        # 临时预览地址（关终端即失效）

# 本地给已有结果补/重做球速视频（不占 GPU；需要 pip install -r requirements-tools.txt）
python scripts/add_ball_speed.py badminton_out/run_1798078590

# 本地跑物理弹道拟合（读 run 目录的 tracknet_*_ball.csv + metadata.json，输出 trajectory_fit/）
python scripts/fit_ball_trajectory.py badminton_out/run_1798082178
python scripts/add_3d_speed.py badminton_out/run_1798082178   # 把拟合的 3D 球速烧进视频

# 同上，但整个在 Modal 上跑（纯 CPU，不用本地装 scipy/matplotlib；对 Volume 上已有的 run）
modal run modal_app.py::fit_speed --run-id run_1798088472

# 查看 / 清理云端 Volume
modal volume ls good-badminton /out
modal volume rm -r good-badminton /out/run_1798078590
```

### 参数表

| 参数 | 默认 | 说明 |
|---|---|---|
| `--video` | 必填 | 本地视频路径（上传到 Volume `/in/<run_id>/`） |
| `--template` | 必填 | 本地模板图（视频截帧）；与视频同机位、同画面的整帧最好 |
| `--corners` | 空 | `"x1,y1;x2,y2;x3,y3;x4,y4"`，模板图坐标；空则自动检测 |
| `--pose-family` | `yolo-pose` | `yolo-pose` / `rtmpose` / `rtmo` |
| `--pose-mode` | `balanced` | `lightweight` / `balanced` / `performance`（RTMPose/RTMO 档位） |
| `--language` | `zh` | `zh` / `en`（中文 HUD 已修复，见下） |
| `--out-dir` | `./badminton_out` | 本地下载目录 |
| `--court-threshold` | `0.60` | “球场视角”匹配阈值，越小保留帧越多（见调优） |
| `--match-width` | `480` | 匹配前把帧/模板缩到此宽度再算相关性 |
| `--skip-ball-speed` | 关 | 跳过球速叠加合成 |
| `--ball-detector` | `tracknet` | `tracknet`（TrackNetV3，默认）/ `yolo`（仓库自带 `yolo11s-ball.pt`） |
| `--tracknet-mode` | `fast` | `fast` = nonoverlap（每帧一次，推荐）；`accurate` = weight 滑窗时序集成（约 8 倍算力） |
| `--tracknet-batch` | `8` | TrackNetV3 批大小（实测 8 在 T4 正常；显存够可试 16 提速） |

环境变量：`GB_GPU`（默认 `T4`）、`GB_VOLUME`（默认 `good-badminton`）、`GB_REPO_URL` / `GB_WEIGHTS_BASE`（换 fork / 镜像）、`GB_MATCH_WIDTH`、`GB_COURT_THRESHOLD`。

## 羽毛球检测：TrackNetV3（已接入）

- 镜像里克隆 [qaz812345/TrackNetV3](https://github.com/qaz812345/TrackNetV3)（MIT）到 `/opt/TrackNetV3`，权重 `TrackNet_best.pt`（约 130MB）从 HuggingFace 镜像 `rahulanantharama/TrackNetV3-badminton` 下载（官方 Google Drive 链接国内不可达；可用 `GB_TRACKNET_CKPT_URL` 换源），构建期用 `torch.load` 校验 `param_dict/model` 存在。
- 运行时先跑 `predict.py --large_video --eval_mode nonoverlap`（`fast`）产出逐帧羽毛球坐标 CSV，再用 monkeypatch 把仓库 `ShuttlecockTracker.detect_ball` 改成查表（按全局帧号），`update_trajectory` / 画轨迹 / `detections.jsonl` 仍走仓库原逻辑；同时把离群门限从 220px 放宽到 420px（杀球每帧位移大）、`max_missing_frames` 6。
- 未接入 InpaintNet（轨迹修补，权重未找到公开镜像）：只影响遮挡段补点，不影响整体流程。
- 实测（`clip24.mp4` 为 `羽毛球.mp4` 第 4–28 秒，1920×1080@25fps，T4）：
  - TrackNet 阶段 169 秒（其中 41 秒是模型推理；其余主要是旧默认 `max_sample_num=300` 逐帧 seek 求背景中位数，现已把默认降到 60，会明显缩短）；整段分析 38 秒。
  - TrackNet 有效检出 59/598 帧（10%），坐标序列平滑、明显是真实球路；旧 YOLO 那条线在同样视频上是 56% 帧“检出”但大量是黄墙/海报/手部误检。
  - 因为真检出变稀疏，`detections.jsonl` 里带球坐标的帧只有 51/598（8.5%），球速叠加有数值的帧 27/598（5%），中位 21.7 m/s、最大 65.9 m/s —— 数字仍受“地面投影”假设限制。
- 耗时参考：5.5 分钟 1080p@25fps（8325 帧）TrackNet fast 阶段约 9–10 分钟（T4,batch 8；示例 max_sample_num 从 300 降到 60 能省约 2 分钟背景采样）+ 原有分析 ~7 分钟；成本仍不到 $1。
- 建议：想进一步提召回可以 `--ball-detector` 保持 tracknet 并尝试 `--tracknet-mode accurate`（很慢），或后续用本场馆素材微调 TrackNet。

## 物理弹道拟合原型（3D 球速，实验性）

`scripts/fit_ball_trajectory.py` 直接读 run 目录里的 `tracknet_*_ball.csv` 与 `metadata.json`，对每段连续轨迹拟合「重力 + 二次空气阻力」3D 弹道，输出段起点的 3D 位置/速度（初速度近似）与残差：

```bash
python scripts/fit_ball_trajectory.py badminton_out/run_<id>
# 可选：--focal 1382（默认 0.72×图像宽） --drag-k 0.24 --fit-drag --split-jump-px 110 --max-gap 4 --min-obs 6 --no-plot --out <目录>
```

做法：四角单应按针孔模型分解出相机位置 `C`（球场坐标系，选相机在平面上方的那组解）；观测 = TrackNet 像素坐标；按缺帧间隔 > `--max-gap` 或帧间位移 > `--split-jump-px`（默认 110 px/帧，跳变通常就是击球点或误检）切段；每段 6 参数（起点 XYZ + 速度）用 `least_squares` 拟合像素投影残差，初值取首帧射线的 5 个候选深度；k 默认固定 0.24 1/m（`--fit-drag` 可放开但更易过拟合）。

输出到 `<run目录>/trajectory_fit/`：

| 文件 | 内容 |
|---|---|
| `trajectory_fit.json` | 相机估计、物理参数、每段：`start_xyz`、`v0`、`speed0_kmh`（段起点速度）、`speed0_std_kmh`（近似标准差）、`peak_speed_kmh`、`peak_frame`、`z_min/z_max`、`rms_px`、`confidence`（high/medium/low） |
| `trajectory_fit.csv` | 逐观测帧：观测/拟合像素、残差、拟合 3D 位置与速度（m/s、km/h） |
| `trajectory_fit_segNN.png` | 2×3 诊断图：像素观测 vs 拟合、球场俯视、3D 弹道、速度曲线、高度、像素残差 |

**算法验证（合成测试）**：用本相机参数生成已知弹道再投影加 1 px 噪声，12 帧能把起点 3D 位置与速度恢复到 0.01 m / <1 km/h（18 帧误差 <0.5 km/h，且 `confidence=high`）。

**24 秒实测（`run_1798082178`，`clip24.mp4`）**：切出 4 段（6–7 帧、0.20–0.28 s），只有段 2 为 `medium`（293 ± 122 km/h），其余 `low`（参数触界，`speed0_std` 上百 km/h）。原因是段太短：单目短段里「高度–深度–速度」强耦合（把球推远 + 速度放大，像素投影几乎不变），重力约束 0.2 s 内也太弱 —— 是数据长度问题，不是算法问题。**要用它拿到可信球速，必须先有全片 TrackNet CSV**（`--ball-detector tracknet` 跑全片），出现 ≥0.4 s（10 帧以上）连续段才能给出 high/medium 的结果。

置信度规则：high/medium 还会在「速度标准差 > max(15, 0.5×speed0)」时降为 low（参数不可辨识）。

**免责**：单目、焦距是估计值（默认按 0.72×宽）、未做击球点检测（段起点一般就是切分处，速度0 近似击球后初速）；数值只作相对参考，不是鹰眼级测量。


### 把 3D 球速叠加到视频（本地，不占 GPU）

```bash
python scripts/fit_ball_trajectory.py badminton_out/run_<id>
python scripts/add_3d_speed.py badminton_out/run_<id>
# 可选：--fit-dir <目录> --video <mp4> --out <mp4> --font <ttf>
```

输出 `web_detect_<名>_3dspeed.mp4`（H.264 + 原音频，浏览器可播）。每帧顶部中间显示：

- `3D球速 293 km/h [中]` —— 位于 high/medium 置信度拟合段内（黄字）
- `3D球速 62 km/h [低]` —— 位于 low 置信度段内（灰字，数值不可信，仅提示）
- `3D球速 --` —— 该帧不在任何拟合轨迹段内

段内缺检帧按拟合参数重新积分补出连续速度；帧对齐：`detections.jsonl` 第 k 条记录 ↔ 输出视频第 k 帧，其 `frame − 1` 即 TrackNet CSV / `trajectory_fit.csv` 的 Frame 列。

### 在 Modal 上跑 3D 球速（纯 CPU，不用本地依赖）

```bash
modal run modal_app.py::fit_speed --run-id run_<id>
# 可选：--jobs 8 --min-obs 6 --max-gap 4 --split-jump-px 110 --fit-drag --skip-fit（只重渲染视频）
```

- `fit_speed` 是纯 CPU 函数（`cpu=8`，不占 GPU），读写同一个 Volume：读 `/vol/out/<run_id>`，容器里依次跑 `fit_ball_trajectory.py --jobs 8` 和 `add_3d_speed.py`，结果写回 `out/<run_id>/trajectory_fit/` 与 `web_detect_<名>_3dspeed.mp4`，`volume.commit()` 后返回 JSON 摘要（段数、置信度分布、文件路径）。
- 两个脚本通过 `Image.add_local_file` 挂到容器 `/opt/gb/scripts/`（容器启动时挂载，不占镜像层、改脚本不重建镜像；注意必须在 image 链最后一步，后面不能再接 `.env()` / `.run_commands()`，否则 Modal 报 `An image tried to run a build step after using image.add_local_*`）。
- 已实测：24 秒片段 4 段 `--jobs 2` 通过；全片 153 段 `--jobs 8` 从头（拟合+叠加视频+提交）**6 分 36 秒**，本地单进程是 32 分钟拟合 + 5 分钟叠加。
- 数值与本地一致（个别贴近置信度阈值的段因 scipy/数值差异标注略有不同：这次全片 Modal 给出 high 7 / medium 23 / low 123）。
- 结果在 Volume 上，拿回本地：

  ```bash
  mkdir badminton_out
un_<id>
  modal volume get good-badminton /out/run_<id> badminton_out
un_<id> --force
  ```

## 输出文件（每个 run 一个目录）

| 文件 | 内容 |
|---|---|
| `web_detect_<名>.mp4` | 浏览器可播的 H.264 标注视频（骨架、轨迹、中文 HUD、球员统计） |
| `web_detect_<名>_speed.mp4` | 同上 + 顶部「球速(地面投影) xx.x m/s ≈ xxx km/h」（近似，见限制） |
| `detect_<名>.mp4` | OpenCV 直出的标注视频（mp4v，体积大） |
| `detections.jsonl` | 逐帧检测记录：frame、time_sec、players.upper/lower（image/court/speed/hands）、shuttlecock.image |
| `metadata.json` | 视频信息、使用模型、球场四角/ROI/mid_height、输出路径 |
| `court_annotations.txt` | 实际生效的四角点缓存 |
| `tracknet_<名>_ball.csv` | TrackNetV3 原始预测：`Frame(0-based), Visibility, X, Y`（原视频像素），后续做 3D/物理拟合的速度直接用这份 |
| `position_visualizations/` | `heatmaps/`、`scatter_plots/`（整场 + 回合） |

## 工作原理（简要）

- 仓库 `webui/pipeline.py::run_analysis` 本来就是给 WebUI 用的**无头**路径（不弹窗、不等键盘），Modal 上直接调它：`prepare_court` 写 `court_annotations.txt` → `BadmintonAnalysisSystem(show_display=False)` 跑完 → ffmpeg 重编码 H.264。
- `system.py` 逐帧：模板匹配判断是否“球场视角”（连续 5 帧进入回合）→ 球场 ROI 内姿态估计（YOLO-Pose/RTMPose/RTMO）+ 羽毛球检测（`yolo11s-ball.pt`）→ 四角单应映射到 6.1×13.4 m 标准场 → 上下半场球员追踪/速度/距离/回合统计 → 叠加绘制。
- 球速叠加（额外产出）：`metadata.json` 四角单应把 `shuttlecock.image` 投到地面平面，相邻成功检出帧位移 ÷ 时间差，最近 0.4 s 中位数平滑，间隔 >0.30 s 或 >80 m/s 丢弃；无有效值显示 `--`。
- **只把“球场视角”的帧写进输出视频**，其余帧跳过 —— 所以“模板匹配”通过率直接决定输出视频长度。

## 已内置的兼容修复（都在 `modal_app.py`，镜像层 + 函数级 monkeypatch）

| 坑 | 处理 |
|---|---|
| 仓库 `system.py` 顶层 `import tkinter`，slim 镜像没有 | 基础镜像用完整版 `python:3.11-bookworm` |
| 仓库 `requirements.txt` 锁的是 CPU 版 torch / onnxruntime | 单独装 `torch==2.5.1+cu121`、`onnxruntime-gpu==1.20.2`（1.20.1 已撤版），`numpy<2` |
| `run_analysis` 内模型/输出用相对 cwd 的路径 | chdir 到 `/opt/Good-Badminton`，模型传绝对路径；结果 copytree 到 Volume 再 `commit()` |
| 浏览器播不了 OpenCV 的 mp4v | 仓库自带 `_reencode_for_browser`；镜像装 `ffmpeg` |
| 中文 HUD 全变 `??????` | 仓库 `StatsVisualizer._find_chinese_font()` 只查 `C:/Windows/Fonts/*`，Linux 找不到 → 回退 `cv2.putText`（仅 ASCII）。脚本让它改用仓库自带 `simhei.ttf`（PIL 渲染）；热力图本来就用它，正常 |
| 输出视频只剩几十秒（原视频 5 分钟） | 原 `is_court_view` 用 1920×1080 整帧匹配、阈值 0.75，手持视频 8325 帧仅 852 帧通过（≈34 s）。改为缩到 480 宽再比 + 阈值 0.60（实测约 96% 通过） |
| `modal volume get` 下载目录报 `WinError 183` / 留下 0 字节文件 | Modal 1.6.4 的坑：目录下载要求本地目标目录先存在，否则所有条目映射到同一路径。脚本先建临时 staging 目录再下载，最后移动到 `badminton_out/run_<id>` |
| `--corners` 在容器里找不到文件 | `modal volume put/get` 的 `/in/...` 相对 Volume 根目录；容器里 Volume 挂载在 `/vol`。脚本统一映射为 `/vol/in/...` |

## 在另一台机器上跑（只带视频）

新机器上**不需要**装 torch / onnxruntime / TrackNetV3，也不用带模型权重（这些都在 Modal 镜像里）；旧 run 结果也在云端 Volume `good-badminton` 上（同一账号/workspace）。

| 要带什么 | 说明 |
|---|---|
| 项目目录 | 解压 `good-badminton-modal.zip` 即可（或只要 `modal_app.py`、`scripts/`、`tools/`） |
| 视频 | 必须。上传由 `modal run` 自动完成 |
| 模板图 | 必须。可带同一张 `court_f15.png`；或在**有 ffmpeg / imageio-ffmpeg 的机器**上 `python scripts/extract_frame.py 羽毛球.mp4 court.png -t 15` |
| 四角点 | 模板图不变就沿用 `--corners "188,615;747,593;2012,880;312,1453"`；**换模板图必须重新取点**（`web/pick_corners.html` 本地双击可用，无需安装） |
| Python 3.9+ 与 `pip install modal` | 只跑 Modal 流程就够；本地脚本（`fit_ball_trajectory.py` / `add_3d_speed.py`）的依赖是可选的 `requirements-tools.txt` |

Modal 认证二选一：

```bash
modal setup                                            # 浏览器授权，最省事
# 或者无浏览器：到 modal.com/settings/tokens 生成 API token
modal token set --token-id <TOKEN_ID> --token-secret <TOKEN_SECRET>
```

然后（新机器上第一次跑会复用已有镜像缓存，通常 1 分钟内起容器）：

```bash
modal run modal_app.py --video "羽毛球.mp4" --template "court_f15.png" \
  --corners "188,615;747,593;2012,880;312,1453" --skip-ball-speed
# 拿到输出的 run_<新id> 后，3D 球速拟合 + 叠加也在 Modal 上跑（纯 CPU）
modal run modal_app.py::fit_speed --run-id run_<新id>
# 下载结果（目标目录要先建好）
mkdir badminton_out\run_<新id>
modal volume get good-badminton /out/run_<新id> badminton_out\run_<新id> --force
```

注意：`--corners` 坐标是相对**模板图**像素的；不同机位/裁剪/换帧后必须用 `pick_corners.html` 重新点。

## 调优：球场视角阈值

手持、会缓慢漂移的视频，全分辨率整帧匹配非常脆。实测（5.5 分钟 1920×1080 手机录像，每秒 1 帧，480×270 灰度）：

| 模板 | ≥0.75 | ≥0.70 | ≥0.65 | ≥0.60 |
|---|---|---|---|---|
| 前段帧 | 34% | 65% | 88% | 96% |
| 后段稳定帧 | 83% | 93% | 97% | 98% |

- 默认 `0.60` 已接近“全保留”；想更严就 `--court-threshold 0.65`，想不管什么都保留可给 `0.5`。
- 模板尽量选**视频中后段机位较稳**的一帧，通过率更高。
- 输出太短/丢帧多 → 调低阈值或换模板；误把非球场画面纳入 → 调高阈值。

## 成本与耗时（参考）

- 首次构建镜像 3–6 分钟（之后命中缓存；改 `GB_GPU` 等函数参数不重建镜像）。
- 5.5 分钟 1080p 视频在 T4 上分析约 5–10 分钟；球速叠加额外约 6 分钟 CPU。
- GPU 只在函数执行时计费，跑完容器回收；网页服务空闲 10 分钟缩容，下一次访问冷启动约 15–30 秒（首次拉镜像/依赖更久）。

## 复用与二次开发

- **换视频**：重跑 `extract_frame.py` + `modal run`；模板不同就重新取角点。
- **换上游代码/版本**：`GB_REPO_URL=https://github.com/<你>/<fork>.git modal run ...`（权重默认取官方 v0.1.0 release，可用 `GB_WEIGHTS_BASE` 换地址）；测试基线 `yo-WASSUP/Good-Badminton@24f22089`（2026-07-03）。
- **换 GPU**：`GB_GPU=L4 modal run ...`（可选 `T4`/`L4`/`A10G`/`H100` 等）；改 `GPU` 后镜像不重建。
- **不开球速叠加**：`--skip-ball-speed`，或删掉 `analyze()` 里 `_make_ball_speed_video` 那段。
- **球速参数**：`_make_ball_speed_video` 顶部 `MAX_GAP`（0.30 s）、`MAX_SPEED`（80 m/s）、`WINDOW`（0.40 s）可调。
- **只想本地处理已有结果**：`python scripts/add_ball_speed.py <run目录>`。
- **网页给团队用**：`modal deploy modal_app.py`（见「网页链接」章节）；`max_containers=1`，一次只跑一个任务，其他人再提交会排队；结果只存在容器 `/tmp`，缩容回收后需重跑（记得先下载）。

## 已知限制（诚实交代）

- **球速是近似值**：仓库没有球速。`_speed.mp4` 用“球场四角单应 → 球投到地面平面”的位移 ÷ 时间；单目相机不知道球高度，高球会被放大位移，手持镜头漂移也有误差，只对低平球相对可信。命令行另产出 `_3dspeed.mp4`（3D 物理弹道拟合）；网页默认直接给 3D 球速版视频。
- **球检测已换 TrackNetV3，但仍受拍摄条件限制**：24 秒手持片段实测有效检出 10%（59/598 帧），轨迹平滑但密度低；想提高召回先改善拍摄（固定机位 + 1080p120 / 4K60 + 光线），再考虑微调 TrackNet。旧的 `yolo11s-ball.pt`（广播比赛素材训的）在这类视频里会大量误检，已仅作 fallback。
- **球速仍是地面投影近似**：基于 TrackNet 的坐标后，数值噪声比 YOLO 时小，但单目高度未知的问题没变。已另做物理弹道拟合原型 `scripts/fit_ball_trajectory.py`（读 `tracknet_<名>_ball.csv`）；但 24 s 片段的连续段只有 6–7 帧，拟合多为 low confidence，需全片 TrackNet 的长轨迹段才有参考价值（见「物理弹道拟合原型」）。
- 单目球场映射只对地面成立，球员脚底位置较准；球员速度按 8 m/s 上限截断（仓库逻辑）。
- 回合判定是“连续 5 帧球场视角开始、连续 5 帧非球场视角结束”，手持镜头持续小幅晃动时会长时间算同一回合。
