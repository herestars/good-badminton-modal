(() => {
  const NAMES = ["左上", "右上", "右下", "左下"];

  // 只缺一个角时，组成该角的两条边界线（用另外两端的角名描述）
  const LINES_FOR_MISSING = {
    0: ["上端线（左上—右上）", "左边线（左上—左下）"],
    1: ["上端线（左上—右上）", "右边线（右上—右下）"],
    2: ["下端线（右下—左下）", "右边线（右上—右下）"],
    3: ["下端线（右下—左下）", "左边线（左上—左下）"],
  };

  // 四线外推：四条最外侧边界线
  const FOUR_LINES = [
    "上端线（远端底线）",
    "右边线（右侧双打边线）",
    "下端线（近端底线）",
    "左边线（左侧双打边线）",
  ];

  const $ = (id) => document.getElementById(id);
  const fileEl = $("file"), modeEl = $("mode"), canvas = $("canvas"), ctx = canvas.getContext("2d");
  const stage = $("stage"), empty = $("empty"), outEl = $("out"), copyBtn = $("copy");
  const undoBtn = $("undo"), resetBtn = $("reset"), pointsEl = $("points"), metaEl = $("meta"), hintEl = $("hint");
  const applyBtn = $("applyParent");
  const QS = new URLSearchParams(location.search);
  const EMBED = QS.get("embed") === "1";
  if (EMBED) { document.body.classList.add("embed"); applyBtn.style.display = "inline-block"; }

  let img = null;
  let steps = [];
  let clicks = []; // [{x, y}]

  function buildSteps(mode) {
    const m = Number(mode);
    const list = [];
    if (m === -2) {
      FOUR_LINES.forEach((desc) => {
        list.push({ label: `${desc} 第 1 个点` });
        list.push({ label: `${desc} 第 2 个点` });
      });
      return list;
    }
    if (m < 0) {
      NAMES.forEach((n, i) => list.push({ label: `${n}角` }));
      return list;
    }
    NAMES.forEach((n, i) => { if (i !== m) list.push({ label: `${n}角` }); });
    LINES_FOR_MISSING[m].forEach((desc) => {
      list.push({ label: `${desc} 第 1 个点` });
      list.push({ label: `${desc} 第 2 个点` });
    });
    return list;
  }

  // 两直线交点；平行/重合返回 null
  function intersect(a, b, c, d) {
    const x1 = a.x, y1 = a.y, x2 = b.x, y2 = b.y, x3 = c.x, y3 = c.y, x4 = d.x, y4 = d.y;
    const det = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if (Math.abs(det) < 1e-6) return null;
    const px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / det;
    const py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / det;
    if (!isFinite(px) || !isFinite(py)) return null;
    return [px, py];
  }

  // 还原 4 个角点（可能全部/部分是外推点）
  function computeCorners() {
    const mode = Number(modeEl.value);
    const corners = new Array(4).fill(null);
    const derived = [false, false, false, false];

    if (mode === -2) {
      // 上端线[0,1] 右边线[2,3] 下端线[4,5] 左边线[6,7]
      const top = [clicks[0], clicks[1]];
      const right = [clicks[2], clicks[3]];
      const bottom = [clicks[4], clicks[5]];
      const left = [clicks[6], clicks[7]];
      [
        [0, top, left],    // 左上 = 上端线 ∩ 左边线
        [1, top, right],   // 右上 = 上端线 ∩ 右边线
        [2, bottom, right],// 右下 = 下端线 ∩ 右边线
        [3, bottom, left], // 左下 = 下端线 ∩ 左边线
      ].forEach(([slot, a, b]) => {
        if (a[0] && a[1] && b[0] && b[1]) {
          const p = intersect(a[0], a[1], b[0], b[1]);
          if (p) {
            corners[slot] = [Math.round(p[0]), Math.round(p[1])];
            derived[slot] = true;
          }
        }
      });
      return { corners, complete: corners.every(Boolean), derived, mode };
    }

    if (mode < 0) {
      for (let i = 0; i < 4; i++) {
        if (clicks[i]) corners[i] = [Math.round(clicks[i].x), Math.round(clicks[i].y)];
      }
      return { corners, complete: corners.every(Boolean), derived, mode };
    }

    // 只缺一个角
    const order = [0, 1, 2, 3].filter((i) => i !== mode);
    order.forEach((slot, k) => {
      if (clicks[k]) corners[slot] = [Math.round(clicks[k].x), Math.round(clicks[k].y)];
    });
    const p1 = clicks[3], p2 = clicks[4], p3 = clicks[5], p4 = clicks[6];
    if (p1 && p2 && p3 && p4) {
      const p = intersect(p1, p2, p3, p4);
      if (p) {
        corners[mode] = [Math.round(p[0]), Math.round(p[1])];
        derived[mode] = true;
      }
    }
    return { corners, complete: corners.every(Boolean), derived, mode };
  }

  function linePairs(mode) {
    if (mode === -2) {
      return [
        [clicks[0], clicks[1]],
        [clicks[2], clicks[3]],
        [clicks[4], clicks[5]],
        [clicks[6], clicks[7]],
      ];
    }
    if (mode >= 0) {
      return [
        [clicks[3], clicks[4]],
        [clicks[5], clicks[6]],
      ];
    }
    return [];
  }

  function isOutside(p) {
    return p[0] < 0 || p[1] < 0 || p[0] > canvas.width || p[1] > canvas.height;
  }

  function render() {
    if (!img) return;
    const scale = Math.min(1, 1100 / img.naturalWidth);
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    canvas.style.width = Math.round(img.naturalWidth * scale) + "px";
    ctx.drawImage(img, 0, 0);

    const r = Math.max(4, Math.round(Math.min(canvas.width, canvas.height) * 0.012));
    ctx.font = `bold ${Math.round(r * 2.2)}px sans-serif`;
    ctx.textBaseline = "middle";

    const { corners, complete, derived } = computeCorners();
    const mode = Number(modeEl.value);
    const pairs = linePairs(mode);

    // 边界线采样连线（黄色）
    pairs.forEach(([a, b]) => {
      if (a && b) {
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.strokeStyle = "rgba(255, 176, 32, .95)";
        ctx.lineWidth = Math.max(2, r / 3);
        ctx.stroke();
      }
    });

    // 球场框：直接点角点时逐步连线；有外推时完成后画整圈
    if (mode < 0) {
      if (clicks.length > 1) {
        ctx.beginPath();
        ctx.moveTo(clicks[0].x, clicks[0].y);
        for (let i = 1; i < clicks.length; i++) ctx.lineTo(clicks[i].x, clicks[i].y);
        ctx.strokeStyle = "rgba(0, 170, 80, .95)";
        ctx.lineWidth = Math.max(2, r / 3);
        ctx.stroke();
      }
    } else if (complete) {
      ctx.beginPath();
      ctx.moveTo(corners[0][0], corners[0][1]);
      ctx.lineTo(corners[1][0], corners[1][1]);
      ctx.lineTo(corners[2][0], corners[2][1]);
      ctx.lineTo(corners[3][0], corners[3][1]);
      ctx.closePath();
      ctx.strokeStyle = "rgba(0, 170, 80, .95)";
      ctx.lineWidth = Math.max(2, r / 3);
      ctx.stroke();
    }

    // 角点圆点（已算出的都画）
    corners.forEach((c, i) => {
      if (!c) return;
      ctx.beginPath();
      ctx.arc(c[0], c[1], r, 0, Math.PI * 2);
      ctx.fillStyle = derived[i] ? "#ff8f1f" : "#ff3b30";
      ctx.fill();
      ctx.lineWidth = Math.max(1.5, r / 4);
      ctx.strokeStyle = "#fff";
      ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.fillText(String(i + 1), c[0] + r * 1.5, c[1] - r * 1.5);
    });

    // 线采样点（黄色小点）
    const lineDotStart = mode === -2 ? 0 : (mode >= 0 ? 3 : clicks.length);
    clicks.slice(lineDotStart).forEach((p) => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * 0.7, 0, Math.PI * 2);
      ctx.fillStyle = "#ffb020";
      ctx.fill();
    });

    // 提示
    const total = steps.length;
    let hint;
    if (clicks.length < total) {
      hint = `第 ${clicks.length + 1}/${total} 步：点击 ${steps[clicks.length].label}`;
      hintEl.className = "hint";
    } else if (complete) {
      hint = EMBED ? "已生成 4 个角点，点击「应用到网页」确认。" : "已生成 4 个角点，可复制结果。";
      hintEl.className = "hint";
    } else {
      hint = "外推失败：有两条线平行/重合（或点得太近）。请「撤销上一步」重选边界线上的点。";
      hintEl.className = "hint bad";
    }
    hintEl.textContent = hint;

    // 坐标列表
    pointsEl.innerHTML = corners
      .map((c, i) => {
        if (!c) return `<li>${i + 1}. ${NAMES[i]}：—</li>`;
        const tags = [];
        if (derived[i]) tags.push(`<span class="extrap">（外推${isOutside(c) ? "，画面外" : ""}）</span>`);
        return `<li><b>${i + 1}. ${NAMES[i]}</b>：(${c[0]}, ${c[1]}) ${tags.join("")}</li>`;
      })
      .join("");

    const ready = complete;
    outEl.value = ready ? corners.map((p) => p.join(",")).join(";") : "";
    copyBtn.disabled = !ready;
    applyBtn.disabled = !ready;
    undoBtn.disabled = clicks.length === 0;
    resetBtn.disabled = clicks.length === 0;

    let extra = "";
    const derivedOutside = corners.filter((c, i) => c && derived[i] && isOutside(c)).length;
    if (derivedOutside > 0) extra = ` ｜ ${derivedOutside} 个外推点在画面外（正常，坐标可为负或超出宽高）`;
    metaEl.textContent = `模板图尺寸：${img.naturalWidth} × ${img.naturalHeight} ｜ 已点击 ${clicks.length}/${total}${extra}`;
  }

  modeEl.addEventListener("change", () => {
    steps = buildSteps(modeEl.value);
    clicks = [];
    if (img) render();
  });

  function loadImageUrl(url, revoke) {
    const im = new Image();
    im.onload = () => {
      if (revoke) URL.revokeObjectURL(url);
      img = im;
      steps = buildSteps(modeEl.value);
      clicks = [];
      empty.style.display = "none";
      canvas.style.display = "block";
      render();
    };
    im.onerror = () => {
      fileEl.hidden = false;
      if (revoke) URL.revokeObjectURL(url);
      hintEl.textContent = "图片加载失败，换一张 PNG/JPG 试试";
      hintEl.className = "hint bad";
    };
    im.src = url;
  }

  fileEl.addEventListener("change", () => {
    const f = fileEl.files && fileEl.files[0];
    if (!f) return;
    loadImageUrl(URL.createObjectURL(f), true);
  });

  // 嵌入网页时：?src=/template/<id> 直接加载已上传的模板图（不用再选一次）
  const SRC = QS.get("src");
  if (SRC) {
    fileEl.hidden = EMBED;
    hintEl.textContent = "正在加载模板图…";
    fetch(SRC).then((r) => {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.blob();
    }).then((blob) => loadImageUrl(URL.createObjectURL(blob), true))
      .catch((e) => {
        fileEl.hidden = false;
        hintEl.textContent = "模板图加载失败：" + e.message + "（可手动选择图片）";
        hintEl.className = "hint bad";
      });
  }

  canvas.addEventListener("click", (ev) => {
    if (!img || clicks.length >= steps.length) return;
    const rect = canvas.getBoundingClientRect();
    const sx = canvas.width / rect.width;
    const sy = canvas.height / rect.height;
    const x = Math.max(0, Math.min(canvas.width, Math.round((ev.clientX - rect.left) * sx)));
    const y = Math.max(0, Math.min(canvas.height, Math.round((ev.clientY - rect.top) * sy)));
    clicks.push({ x, y });
    render();
  });

  undoBtn.addEventListener("click", () => { clicks.pop(); render(); });
  resetBtn.addEventListener("click", () => { clicks = []; render(); });

  copyBtn.addEventListener("click", async () => {
    if (!outEl.value) return;
    try {
      await navigator.clipboard.writeText(outEl.value);
      copyBtn.textContent = "已复制";
    } catch (_) {
      outEl.select();
      document.execCommand("copy");
      copyBtn.textContent = "已复制";
    }
    setTimeout(() => (copyBtn.textContent = "复制"), 1500);
  });

  applyBtn.addEventListener("click", () => {
    if (!outEl.value) return;
    const { corners } = computeCorners();
    if (!corners || corners.some((c) => !c)) return;
    window.parent.postMessage({
      type: "gb-corners",
      corners: corners.map((p) => [Math.round(p[0]), Math.round(p[1])]),
      text: outEl.value,
    }, location.origin === "null" ? "*" : location.origin);
    applyBtn.textContent = "已应用";
    setTimeout(() => (applyBtn.textContent = "应用到网页"), 1500);
  });

  steps = buildSteps(modeEl.value);
})();
