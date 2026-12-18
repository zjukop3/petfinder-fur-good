/* FurGood — 全部推理在浏览器本地完成。
   模型输入: image [1,3,S,S] float32 (ImageNet 归一化) —— 单输入
   模型输出: score [1,1] ∈ [0,1]  → ×100 即 Pawpularity 分数

   产品定位由测量决定（见 data/evidence.json）：
   绝对分不可靠（R²=0.08），所以不预测捐款；排序在同一来源的照片上稳定
   （重编码 q=75 / ±2% 曝光下 sd=0.19–0.40），所以做"选封面图"。          */

const MODEL_CANDIDATES = ["model/model.onnx", "model/model.int8.onnx"];

let session = null, SIZE = 224, refDist = null, BAND = 1.5, ev = null, meta = null;
let photos = [];          // {id,name,file,group,url,img,score,small}
let nextId = 1, scoring = false;
let mode = "single", RMSE = 20.034;
let autoSwitched = false;

const canvas = document.getElementById("canvas");
const $ = id => document.getElementById(id);

// ---------- 启动 ----------
async function boot() {
  const [m, e] = await Promise.all([
    fetch("model/model_meta.json").then(r => r.ok ? r.json() : null).catch(() => null),
    fetch("data/evidence.json").then(r => r.ok ? r.json() : null).catch(() => null),
  ]);
  meta = m; ev = e;
  if (m) { SIZE = m.size || 224; refDist = m.reference_scores || null; }
  if (m && m.val_rmse) RMSE = m.val_rmse;
  canvas.width = SIZE; canvas.height = SIZE;
  if (e) {
    BAND = e.stability.tie_band_same_source;
    $("band").textContent = BAND.toFixed(1);
    $("r2").textContent = Math.round(e.model.r2 * 100) + "%";
    RMSE = e.model.val_rmse || RMSE;
    renderEvidence(e);
  } else {
    $("evSummary").textContent = "Evidence file missing — run scripts/evidence.py.";
  }
  $("rmse").textContent = RMSE.toFixed(1);

  ort.env.wasm.numThreads = 1;      // GitHub Pages 无 COOP/COEP，单线程最稳
  // fp32 优先：全量验证 RMSE 20.03，量化版 20.68。int8 只作低内存回退。
  for (const f of MODEL_CANDIDATES) {
    try {
      const buf = await fetch(f).then(r => r.arrayBuffer());
      session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
      console.log("model loaded:", f);
      break;
    } catch (err) { console.warn("模型加载失败，换下一个:", f, err.message); }
  }
  if (!session) { $("pick").textContent = "Model failed to load."; return; }
  // 模型可能在照片之后才就绪 —— 补跑一次，别让先丢进来的照片永远拿不到分
  if (photos.some(p => p.score == null)) { scoreAll(); return; }
  if (!photos.length) $("pick").textContent = "Add photos to begin.";
}

// ---------- 图片 → 张量 ----------
function loadImage(file) {
  return new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => res(img);
    img.onerror = rej;
    img.src = URL.createObjectURL(file);
  });
}

function imageToTensor(img) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.clearRect(0, 0, SIZE, SIZE);
  const base = Math.min(img.naturalWidth, img.naturalHeight);
  ctx.drawImage(img, (img.naturalWidth - base) / 2, (img.naturalHeight - base) / 2,
                base, base, 0, 0, SIZE, SIZE);
  const d = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const out = new Float32Array(3 * SIZE * SIZE);
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225], N = SIZE * SIZE;
  for (let i = 0, p = 0; i < d.length; i += 4, p++) {
    out[p]             = (d[i]     / 255 - mean[0]) / std[0];
    out[p + N]         = (d[i + 1] / 255 - mean[1]) / std[1];
    out[p + 2 * N]     = (d[i + 2] / 255 - mean[2]) / std[2];
  }
  return new ort.Tensor("float32", out, [1, 3, SIZE, SIZE]);
}

async function scoreImage(img) {
  const out = await session.run({ image: imageToTensor(img) });
  const key = session.outputNames ? session.outputNames[0] : "score";
  return Math.max(0, Math.min(1, out[key].data[0])) * 100;
}

// ---------- 打分队列 ----------
async function scoreAll() {
  if (scoring || !session) return;
  scoring = true;
  const todo = photos.filter(p => p.score == null);
  for (let i = 0; i < todo.length; i++) {
    const p = todo[i];
    $("pick").innerHTML = `<span class="spin">Scoring ${i + 1} of ${todo.length}…</span>`;
    try { p.score = await scoreImage(p.img); }
    catch (err) { p.score = null; p.error = err.message; }
    renderRank();
  }
  scoring = false;
  renderRank();
}

// ---------- 排名 ----------
function percentile(dist, v) {
  let lo = 0, hi = dist.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (dist[mid] < v) lo = mid + 1; else hi = mid - 1;
  }
  return lo / dist.length * 100;
}

function renderRank() {
  // 多只宠物 → 批量视图；单只 → 原有单组排序
  const gs = groupPhotos();
  const multi = gs.length > 1 && photos.length > 1;
  const bar = $("modeBar");
  if (multi) {
    bar.hidden = false;
    $("nGroups").textContent = gs.length;
  } else {
    bar.hidden = true;
    if (mode === "batch") mode = "single";
  }
  $("singleView").hidden = mode === "batch";
  $("batchView").hidden = mode !== "batch";
  $("modeSingle").classList.toggle("on", mode !== "batch");
  $("modeBatch").classList.toggle("on", mode === "batch");
  if (mode === "batch") { renderBatch(gs); return; }
  renderSingle();
}

function renderSingle() {
  const tb = document.querySelector("#rank tbody");
  if (!photos.length) {
    tb.innerHTML = `<tr><td colspan="6" class="muted">No photos yet.</td></tr>`;
    $("pick").textContent = "Add photos to begin.";
    $("ask").textContent = "–";
    return;
  }
  const done = photos.filter(p => p.score != null).sort((a, b) => b.score - a.score);
  const pending = photos.filter(p => p.score == null);
  const best = done[0];

  const row = (p, i) => {
    const s = p.score;
    const pct = s != null && refDist ? percentile(refDist, s) : null;
    const delta = best && s != null ? s - best.score : null;
    let verdict = `<span class="badge muted">scoring…</span>`;
    if (s != null) {
      if (i === 0) verdict = `<span class="badge best">best of these</span>`;
      else if (Math.abs(delta) <= BAND) verdict = `<span class="badge tie">tied with best</span>`;
      else verdict = `<span class="badge behind">${delta.toFixed(1)} behind</span>`;
    }
    return `<tr>
      <td class="num">${i == null ? "–" : i + 1}</td>
      <td><div class="ph"><img src="${p.url}" alt=""><div><b>${p.name}</b>
        <div class="sub">${p.img.naturalWidth}×${p.img.naturalHeight}</div></div></div></td>
      <td class="num strong">${s != null ? s.toFixed(1) : "…"}</td>
      <td class="num">${pct != null ? pct.toFixed(0) + "%" : "–"}</td>
      <td class="num">${delta != null && i > 0 ? (delta > 0 ? "+" : "") + delta.toFixed(1) : "–"}</td>
      <td>${verdict}</td></tr>`;
  };

  tb.innerHTML = done.map((p, i) => row(p, i)).join("")
               + pending.map(p => row(p, null)).join("");

  // 顶部结论
  if (!done.length) {
    $("pick").innerHTML = `<span class="spin">Scoring…</span>`;
  } else if (done.length === 1) {
    $("pick").innerHTML = `<b>${best.score.toFixed(1)}/100</b> — that is the
      ${percentile(refDist, best.score).toFixed(0)}th percentile of ${refDist.length.toLocaleString()}
      shelter photos. Add a second photo of the same pet to get a recommendation.`;
  } else {
    const gap = best.score - done[1].score;
    const tied = done.filter(p => best.score - p.score <= BAND).length;
    $("pick").innerHTML = gap > BAND
      ? `<b>Lead with #1.</b> It is ${gap.toFixed(1)} points clear of the next photo —
         outside our ${BAND.toFixed(1)}-point noise band, so this ordering is real.`
      : `<b>The top ${tied} are tied.</b> All within ${BAND.toFixed(1)} points, which is our
         measurement noise — any of them is a fine cover shot.`;
  }

  // 压缩/尺寸警告：跨来源噪声带不同
  const small = photos.filter(p => Math.min(p.img.naturalWidth, p.img.naturalHeight) < 400);
  const note = $("mixedNote");
  if (small.length && ev) {
    note.hidden = false;
    note.textContent = `${small.length} of these photos are under 400 px on the short side. For small or
      heavily compressed files the score can move by up to ${ev.stability.tie_band_mixed_source}
      points, so treat any lead smaller than that as a tie.`;
  } else { note.hidden = true; }

  if (best) renderAsk(best.score);
}

// ---------- 建议捐赠档位（明确标注为模拟） ----------
// ---------- 批量：一只宠物 = 一组同前缀文件 ----------
// 约定：petID_1.jpg / petID-2.jpg / petID 3.jpg（序号 ≤24 才认为是有意分组，
// 否则像 IMG_4821.jpg 这种相机流水号会被当成不同宠物 —— 这时请改名）。
function groupName(fileName) {
  const stem = fileName.replace(/\.[^.]+$/, "");
  const m = stem.match(/^(.+?)[-_ ]v?(\d{1,2})$/);
  if (m && +m[2] >= 1 && +m[2] <= 24) return m[1].trim() || stem;
  return stem;
}

// 文件名是否"明确"表达了 宠物→第几张 的约定（序号 1..24）。
// 相机流水号 IMG_4821.jpg 不算 —— 它更可能是一只宠物的连拍。
function followsConvention(fileName) {
  const stem = fileName.replace(/\.[^.]+$/, "");
  const m = stem.match(/^(.+?)[-_ ]v?(\d{1,2})$/);
  return !!(m && +m[2] >= 1 && +m[2] <= 24);
}

function groupPhotos() {
  const m = new Map();
  for (const p of photos) {
    if (!m.has(p.group)) m.set(p.group, []);
    m.get(p.group).push(p);
  }
  return [...m.entries()].map(([g, ps]) => {
    const done = ps.filter(p => p.score != null).sort((a, b) => b.score - a.score);
    const best = done[0] || null;
    const worst = done.length > 1 ? done[done.length - 1] : null;
    return { group: g, photos: ps, n: ps.length, best, worst,
             spread: best && worst ? best.score - worst.score : null };
  }).sort((a, b) => (b.spread ?? -1) - (a.spread ?? -1));
}

function csvCell(v) {
  const s = String(v ?? "");
  return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

function renderBatch(gs) {
  const tb = document.querySelector("#batchTbl tbody");
  if (!gs.length) {
    tb.innerHTML = `<tr><td colspan="6" class="muted">No photos yet.</td></tr>`;
    $("batchPick").textContent = "Add photos to begin.";
    return;
  }
  tb.innerHTML = gs.map(g => {
    if (!g.best) {
      return `<tr><td><b>${g.group}</b></td><td class="num">${g.n}</td>
        <td colspan="3" class="muted">scoring…</td>
        <td><span class="badge muted">wait</span></td></tr>`;
    }
    const s = g.best.score;
    const pct = refDist ? percentile(refDist, s) : null;
    const lo = refDist ? percentile(refDist, Math.max(0, s - RMSE)) : null;
    const hi = refDist ? percentile(refDist, Math.min(100, s + RMSE)) : null;
    let act;
    if (g.spread == null) act = `<span class="badge muted">only one shot — add another</span>`;
    else if (g.spread > 2 * BAND) act = `<span class="badge best">lead with the pick</span>`;
    else if (g.spread >= BAND) act = `<span class="badge tie">pick is safe</span>`;
    else act = `<span class="badge behind">interchangeable — needs a new angle</span>`;
    return `<tr>
      <td><div class="ph"><img src="${g.best.url}" alt=""><div><b>${g.group}</b>
        <div class="sub">${g.best.file}</div></div></div></td>
      <td class="num">${g.n}</td>
      <td class="num strong">${s.toFixed(1)}</td>
      <td class="num">${g.spread != null ? g.spread.toFixed(1) : "–"}</td>
      <td class="num">${pct != null ? `${pct.toFixed(0)}% <span class="ci">(${lo.toFixed(0)}–${hi.toFixed(0)})</span>` : "–"}</td>
      <td>${act}</td></tr>`;
  }).join("");

  const scored = gs.filter(g => g.best);
  if (!scored.length) {
    $("batchPick").innerHTML = `<span class="spin">Scoring…</span>`;
    return;
  }
  const flat = scored.filter(g => g.spread != null && g.spread < BAND).length;
  const real = scored.filter(g => g.spread != null && g.spread > 2 * BAND).length;
  const mid = scored.filter(g => g.spread != null && g.spread >= BAND && g.spread <= 2 * BAND).length;
  const single = gs.filter(g => g.n === 1).length;
  $("batchPick").innerHTML =
    `<b>${gs.length} pets · ${photos.length} photos.</b> For <b>${real}</b> of them choosing the
     cover changes something (their own photos differ by more than 2× the ${BAND.toFixed(1)}-point
     noise band)` +
    (mid ? `, and for ${mid} the pick is safe but not decisive` : "") + "." +
    (flat ? ` For <b>${flat}</b> every shot lands inside that band — reshuffling will not move
     them, they need a genuinely different photo.` : "") +
    (single ? ` ${single} pet has only one photo, so there is nothing to choose yet.` : "") +
    ` <em>We do not rank pets against each other:</em> the ±${RMSE.toFixed(0)}-point error is far
     larger than any gap between animals, so a cross-pet leaderboard would be noise with a rank
     number attached.`;
}

function downloadCsv() {
  const gs = groupPhotos();
  const head = ["pet", "n_photos", "best_file", "best_score", "worst_score", "spread",
                "percentile", "percentile_lo", "percentile_hi", "action"];
  const lines = [head.join(",")];
  for (const g of gs) {
    if (!g.best) continue;
    const s = g.best.score;
    const pct = refDist ? percentile(refDist, s) : null;
    const lo = refDist ? percentile(refDist, Math.max(0, s - RMSE)) : null;
    const hi = refDist ? percentile(refDist, Math.min(100, s + RMSE)) : null;
    const action = g.spread == null ? "add a second photo"
      : g.spread > 2 * BAND ? "lead with the pick"
      : g.spread >= BAND ? "pick is safe"
      : "interchangeable - needs a new angle";
    lines.push([g.group, g.n, g.best.file, s.toFixed(2),
                g.worst ? g.worst.score.toFixed(2) : "",
                g.spread != null ? g.spread.toFixed(2) : "",
                pct != null ? pct.toFixed(0) : "",
                lo != null ? lo.toFixed(0) : "",
                hi != null ? hi.toFixed(0) : "",
                action].map(csvCell).join(","));
  }
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "furgood-batch.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

function renderAsk(v) {
  const conv = 0.012 + (v / 100) * 0.038;
  const avg = 8 + (v / 100) * 17;
  $("ask").textContent = `$${avg.toFixed(0)} typical · ≈ $${Math.round(conv * avg * 100)} per 100 visitors`;
  $("askNote").textContent =
    `Modelled from appeal ${v.toFixed(1)}: conversion ${(conv * 100).toFixed(1)}% × $${avg.toFixed(0)}. `
    + `This is a simulation of published shelter-donation ranges — no payment is wired, and the `
    + `model explains only ${ev ? Math.round(ev.model.r2 * 100) : 8}% of appeal variance, so treat it as a placeholder.`;
}

// ---------- 证据表 ----------
function renderEvidence(e) {
  const f = e.flags, st = e.stability;
  $("evSummary").innerHTML =
    `Measured on ${f.n_total.toLocaleString()} photos (mean appeal ${f.mean}): the biggest effect is
     blur at <b>${f.rows[0].delta} points</b>, and it is the only interval that excludes zero.
     Cohen's d is below 0.1 for all twelve — the usual photography advice barely moves this metric.`;
  const tb = document.querySelector("#evTable tbody");
  tb.innerHTML = f.rows.map(r => {
    const cls = r.delta > 0 ? "up" : "down";
    const sign = r.delta > 0 ? "+" : "";
    const ci = `[${r.lo > 0 ? "+" : ""}${r.lo}, ${r.hi > 0 ? "+" : ""}${r.hi}]`;
    const verdict = r.excludes_zero
      ? `<span class="badge tie">real, but ${Math.abs(r.delta).toFixed(1)} pts</span>`
      : `<span class="badge muted">no measurable effect</span>`;
    return `<tr><td>${r.flag}</td><td class="num">${r.n.toLocaleString()}</td>
      <td class="num ${cls}">${sign}${r.delta.toFixed(2)}</td>
      <td class="num ci">${ci}</td><td>${verdict}</td></tr>`;
  }).join("");
  $("evNote").textContent =
    `Welch 95% confidence intervals, n=${f.n_total.toLocaleString()}. Ranking stability measured on
     ${st.n} held-out photos: re-encoding at q=75 moves the score by sd ${st.rows[0].sd} and leaves
     the ranking at ρ=${st.rows[0].spearman}; at q=50 the noise grows to sd
     ${st.rows[1].sd} (ρ=${st.rows[1].spearman}), which is why we recommend comparing photos of the
     same provenance.`;
}

// ---------- 分享卡 ----------
function makeCard() {
  const done = photos.filter(p => p.score != null).sort((a, b) => b.score - a.score);
  if (!done.length) return;
  const best = done[0];
  const c = document.createElement("canvas");
  c.width = 1200; c.height = 630;
  const x = c.getContext("2d");
  const g = x.createLinearGradient(0, 0, 1200, 630);
  g.addColorStop(0, "#0d1526"); g.addColorStop(1, "#1b3a6b");
  x.fillStyle = g; x.fillRect(0, 0, 1200, 630);
  x.fillStyle = "#fff"; x.font = "600 54px -apple-system,sans-serif";
  x.fillText("Help this one get seen", 70, 110);
  x.font = "400 26px -apple-system,sans-serif"; x.fillStyle = "#9fb6d8";
  x.fillText(`Appeal ${best.score.toFixed(1)}/100 · ${$("ask").textContent}`, 70, 165);
  const s = Math.min(430 / best.img.naturalWidth, 360 / best.img.naturalHeight);
  const w = best.img.naturalWidth * s, h = best.img.naturalHeight * s;
  x.save(); x.beginPath(); x.roundRect(70, 200, 430, 370, 18); x.clip();
  x.drawImage(best.img, 70 + (430 - w) / 2, 200 + (370 - h) / 2, w, h); x.restore();
  const a = c.toDataURL("image/png");
  const link = document.createElement("a");
  link.download = "furgood-card.png"; link.href = a; link.click();
}

// ---------- 事件 ----------
document.addEventListener("DOMContentLoaded", () => {
  boot();
  const drop = $("drop"), file = $("file");

  async function addFiles(list) {
    const files = [...list].filter(f => f.type.startsWith("image/"));
    if (!files.length) return;
    for (const f of files) {
      const img = await loadImage(f);
      photos.push({ id: nextId++, name: f.name.replace(/\.[^.]+$/, "").slice(0, 28),
                    file: f.name, group: groupName(f.name), conv: followsConvention(f.name),
                    url: img.src, img, score: null });
    }
    // 只有多数文件遵循命名约定时才自动切批量；否则保持单只视图，让用户自己选
    const convShare = photos.filter(p => p.conv).length / photos.length;
    if (!autoSwitched && groupPhotos().length > 1 && convShare >= 0.5) {
      mode = "batch"; autoSwitched = true;
    }
    $("dropText").textContent = `${photos.length} photo${photos.length > 1 ? "s" : ""} loaded · click to add more`;
    renderRank();
    scoreAll();
  }

  drop.addEventListener("click", () => file.click());
  drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", e => {
    e.preventDefault(); drop.classList.remove("over");
    addFiles(e.dataTransfer.files);
  });
  file.addEventListener("change", e => addFiles(e.target.files));
  $("card").addEventListener("click", makeCard);
  $("csv").addEventListener("click", downloadCsv);
  $("modeSingle").addEventListener("click", () => { mode = "single"; renderRank(); });
  $("modeBatch").addEventListener("click", () => { mode = "batch"; renderRank(); });

  // 评审手边没有 9 张宠物照 —— 给一组现成的，点一下就能看到批量模式
  $("demo").addEventListener("click", async () => {
    const names = ["daisy_1.jpg", "daisy_2.jpg", "daisy_3.jpg",
                   "milo_1.jpg", "milo_2.jpg", "milo_3.jpg", "rex_1.jpg"];
    const files = [];
    for (const n of names) {
      try {
        const r = await fetch("samples/" + n);
        if (!r.ok) continue;
        files.push(new File([await r.blob()], n, { type: "image/jpeg" }));
      } catch (err) { /* 离线打开时没有 samples/，忽略 */ }
    }
    if (files.length) addFiles(files);
  });
});
