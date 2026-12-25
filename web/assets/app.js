const $ = (id) => document.getElementById(id);
const state = { videoId:null, videoName:"", templateId:null, templateName:"", corners:[], auto:false, jobId:null, running:false };

function note(text, cls){ const box = $('errorBox'); box.style.display='block'; box.textContent = text; }
function clearNote(){ $('errorBox').style.display='none'; $('errorBox').textContent=''; }
function fmtSize(n){ if(n>1048576) return (n/1048576).toFixed(1)+' MB'; if(n>1024) return (n/1024).toFixed(0)+' KB'; return n+' B'; }

async function upload(kind, file){
  const info = $(kind+'Info');
  const input = $(kind+'File');
  clearNote();
  state[kind+'Id'] = null;
  input.disabled = true;
  input.parentElement.classList.remove('ready');
  updateRunState();
  info.textContent = '上传中：' + file.name + ' …';
  const fd = new FormData(); fd.append('file', file);
  try {
    const r = await fetch('/upload', {method:'POST', body: fd});
    if(!r.ok) throw new Error('HTTP ' + r.status + ' ' + (await r.text()).slice(0,200));
    const j = await r.json();
    state[kind+'Id'] = j.id;
    state[kind+'Name'] = j.name;
    info.textContent = '已上传 · ' + j.name + ' (' + fmtSize(j.size) + ')';
    input.parentElement.classList.add('ready');
    updateRunState();
  } catch(e) {
    info.textContent = '上传失败：' + e.message;
    if(kind === 'template') $('cornerInfo').textContent = '请重新上传模板图。';
    note('上传失败：' + e.message);
  } finally {
    input.value = '';
    input.disabled = false;
  }
}

$('videoFile').addEventListener('change', (e) => {
  const f = e.target.files[0]; if(f) upload('video', f);
});

$('templateFile').addEventListener('change', (e) => {
  const f = e.target.files[0]; if(!f) return;
  state.corners = []; state.auto = false; state.templateId = null;
  $('cornersText').value = ''; updateRunState();
  $('toolWrap').style.display = 'none';
  $('pickFrame').removeAttribute('src');
  $('cornerInfo').textContent = '模板图上传中…';
  upload('template', f).then(() => {
    if(!state.templateId) return;
    $('pickFrame').src = '/pick_corners.html?embed=1&src=' + encodeURIComponent('/template/' + state.templateId) + '&t=' + Date.now();
    $('toolWrap').style.display = 'block';
    autoDetect();
  });
});

async function autoDetect(){
  const templateId = state.templateId;
  if(!templateId) return;
  $('cornerInfo').textContent = '正在识别球场角点…';
  try {
    const r = await fetch('/detect', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({template_id: state.templateId})});
    const j = await r.json();
    if(templateId !== state.templateId || $('cornersText').value) return;
    if(j.corners && j.corners.length === 4){
      setCorners(j.corners, 'auto');
      $('cornerInfo').textContent = '已识别四个角点。可直接修改坐标，或用下方工具重新选点后点击「应用到网页」。';
    } else {
      state.corners = []; updateRunState();
      $('cornerInfo').textContent = '未识别出全部角点。请在下方工具中选择画面情况并点击（缺角选外推模式），完成后点「应用到网页」。';
    }
  } catch(e) {
    if(templateId !== state.templateId || $('cornersText').value) return;
    state.corners = []; updateRunState();
    $('cornerInfo').textContent = '自动检测请求失败：' + e.message + '（可直接用下方工具或粘贴坐标）';
  }
}

function setCorners(pts, source){
  const out = [];
  for(const p of (pts || [])){
    const x = Math.round(p[0]), y = Math.round(p[1]);
    if(!isFinite(x) || !isFinite(y)) return false;
    out.push([x, y]);
  }
  if(out.length !== 4) return false;
  state.corners = out; state.auto = (source === 'auto');
  $('cornersText').value = out.map(p => p[0] + ',' + p[1]).join(';');
  updateRunState();
  return true;
}

$('cornersText').addEventListener('input', () => {
  const raw = $('cornersText').value.trim();
  if(state.templateId) $('cornerInfo').textContent = '请用下方工具选点或直接填写四组坐标。';
  if(!raw){ state.corners = []; state.auto = false; updateRunState(); return; }
  const parts = raw.split(';').map(s => s.trim()).filter(Boolean);
  const pts = [];
  for(const part of parts){
    const xy = part.split(',').map(s => parseFloat(s.trim()));
    if(xy.length !== 2 || !isFinite(xy[0]) || !isFinite(xy[1])){ state.corners = []; updateRunState(); return; }
    pts.push([Math.round(xy[0]), Math.round(xy[1])]);
  }
  state.corners = pts.length === 4 ? pts : [];
  if(state.corners.length) $('cornerInfo').textContent = '已应用手动填写的四个角点。';
  state.auto = false;
  updateRunState();
});

window.addEventListener('message', (ev) => {
  if(ev.origin !== location.origin || ev.source !== $('pickFrame').contentWindow) return;
  const d = ev.data || {};
  if(d.type !== 'gb-corners' || !Array.isArray(d.corners)) return;
  if(setCorners(d.corners, 'tool')){
    clearNote();
    $('cornerInfo').textContent = '已应用手动选择的四个角点。';
  }
});

function updateRunState(){
  const ok = !!(state.videoId && state.templateId && state.corners.length === 4 && !state.running);
  $('runBtn').disabled = !ok;
  $('runHint').textContent = state.running ? '运行中，请稍候…' :
      (!state.videoId ? '请先上传视频' : !state.templateId ? '请先上传模板图' : state.corners.length !== 4 ? '请先确定 4 个角点' : '');
}

$('runBtn').addEventListener('click', async () => {
  if(state.running) return;
  clearNote();
  $('resultBox').style.display = 'none';
  state.running = true; updateRunState();
  $('statusBox').classList.add('on');
  $('statusBox').classList.remove('done');
  $('statusText').textContent = '提交任务…';
  try {
    const r = await fetch('/run', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({video_id: state.videoId, template_id: state.templateId, corners: state.corners})});
    const j = await r.json();
    if(!r.ok || !j.job_id) throw new Error(j.detail || ('HTTP ' + r.status));
    state.jobId = j.job_id;
    poll(j.job_id);
  } catch(e) {
    state.running = false; updateRunState(); $('statusBox').classList.remove('on');
    note('提交失败：' + e.message);
  }
});

async function poll(jobId){
  try {
    const r = await fetch('/status/' + jobId);
    if(!r.ok) throw new Error('HTTP ' + r.status);
    const j = await r.json();
    $('statusBox').classList.add('on');
    $('statusText').textContent = (j.elapsed != null ? j.elapsed + ' 秒 · ' : '') + (j.message || j.stage || '处理中…');
    if(j.done){
      state.running = false; updateRunState();
      if(j.error){
        $('statusBox').classList.remove('on');
        note('分析失败：' + j.error);
        return;
      }
      $('statusText').textContent = '完成（' + j.elapsed + ' 秒）';
      $('statusBox').classList.add('done');
      showResult(jobId, j);
      return;
    }
  } catch(e) {
    $('statusText').textContent = '查询状态失败，2 秒后重试…';
  }
  setTimeout(() => poll(jobId), 2000);
}

function showResult(jobId, j){
  $('resultBox').style.display = 'grid';
  let meta = '';
  if(j.conf){ meta += '<span class="pill">高置信 ' + (j.conf.high||0) + ' 段</span><span class="pill">中置信 ' + (j.conf.medium||0) + ' 段</span><span class="pill">低置信 ' + (j.conf.low||0) + ' 段</span>'; }
  if(j.segments != null) meta += '<span class="pill">共 ' + j.segments + ' 段轨迹</span>';
  $('resultMeta').innerHTML = meta;
  const v = $('resultVideo');
  v.src = '/result/' + jobId + '/speed_video?t=' + Date.now();
  let links = '<a href="/result/' + jobId + '/speed_video?download=1">下载 3D 球速视频</a>';
  if(j.has_video) links += '<a class="alt" href="/result/' + jobId + '/video?download=1">原标注视频</a>';
  links += '<a class="alt" href="/result/' + jobId + '/detections?download=1">detections.jsonl</a>';
  links += '<a class="alt" href="/result/' + jobId + '/tracknet?download=1">TrackNet CSV</a>';
  links += '<a class="alt" href="/result/' + jobId + '/fit_json?download=1">trajectory_fit.json</a>';
  $('links').innerHTML = links;
  $('resultBox').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth', block:'start'});
  $('resultVideo').load();
}

// 工具高度随图片比例、提示和坐标列表变化。
const frame = $('pickFrame');
const resizeTool = new ResizeObserver(([entry]) => {
  frame.style.height = Math.ceil(entry.contentRect.height) + 'px';
});
frame.addEventListener('load', () => {
  resizeTool.disconnect();
  const content = frame.contentDocument?.querySelector('main');
  if(content) resizeTool.observe(content);
});
updateRunState();
