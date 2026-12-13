/* FloodLens (index2.html). Reads window.FLOOD_DATA (data/bundle.js); helpers from lib.js. */
(() => {
  'use strict';
  const { $, $$, h, clamp, pct } = FL;
  const D = window.FLOOD_DATA;
  if (!D) {
    document.body.insertAdjacentHTML('afterbegin', '<div class="banner" style="margin:90px auto">Could not load ' +
      '<code>data/bundle.js</code>. Build it with <code>run_local.ps1</code> or <code>pipeline/preview_bundle.py</code>.</div>');
    return;
  }
  const M = D.meta, IM = D.images || {}, INFO = D.image_info || {}, MET = D.metrics || {}, DF = D.diffusion;
  const C = M.colors, CM = M.colormaps;
  const col = FL.colorizer(M);
  const S = DF.size;
  const unpack = FL.unpacker(DF.mu, DF.sd);
  const title = k => (INFO[k] && INFO[k].title) || k;
  const pixKm2 = MET.patch_km2 ? MET.patch_km2 / (S * S) : null;   // area of one diffusion-grid pixel

  // ---------------------------------------------------------------- generic helpers
  const syncRange = el => el.style.setProperty('--p', ((el.value - el.min) / (el.max - el.min) * 100) + '%');
  document.addEventListener('input', e => { if (e.target.type === 'range') syncRange(e.target); });
  const setRange = (el, v) => { el.value = v; syncRange(el); };
  $$('input[type=range]').forEach(syncRange);
  const loadImg = uri => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = uri; });
  const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const segGroup = (sel, fn) => $$(sel + ' button').forEach(b => { b.onclick = () => {
    $$(sel + ' button').forEach(x => x.classList.toggle('on', x === b)); fn(b.dataset); }; });
  const rafOnce = fn => { let q = false; return () => { if (q) return; q = true; requestAnimationFrame(() => { q = false; fn(); }); }; };
  const grayNoise = (canvas, E, w, hh) => {
    const g = FL.ctx(canvas, w, hh), img = g.createImageData(w, hh);
    for (let i = 0; i < w * hh; i++) { const v = 128 + E[i] * 45; img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255; }
    g.putImageData(img, 0, 0);
  };

  const io = 'IntersectionObserver' in window;
  if (io) {
    const rev = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) { e.target.classList.add('in'); rev.unobserve(e.target); }
    }), { threshold: 0.06 });
    $$('.reveal').forEach(el => rev.observe(el));
    const nav = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) $$('.nav-links a').forEach(a => a.classList.toggle('on', a.dataset.sec === e.target.id));
    }), { rootMargin: '-45% 0px -50% 0px' });
    $$('.sec').forEach(s => nav.observe(s));
  } else $$('.reveal').forEach(el => el.classList.add('in'));

  // ---------------------------------------------------------------- hero + footer
  (function hero() {
    const bg = IM.before_rgb || IM.during_rgb || IM.vh;
    if (bg) $('#heroBg').style.backgroundImage = `url(${bg})`;
    // (hero eyebrow removed)
    if (M.mode === 'preview') {
      const b = $('#banner'); b.hidden = false;
      b.innerHTML = '<b>Preview data.</b> Run <code>run_local.ps1</code> to add the model outputs.';
    }
  })();

  // shared decoded grid (S x S): channels, probability, ground truth
  const gridP = (async () => {
    const px = unpack(await FL.loadPixels(DF.x0));
    const gt = new Uint8Array(S * S);
    if (IM.gt) {
      const g = await FL.loadPixels(IM.gt), step = g.w / S;
      for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) gt[y * S + x] = g.data[((y * step) * g.w + x * step) * 4] > 200 ? 1 : 0;
    }
    return { w: px.w, ch: px.ch, prob: px.prob, gt };
  })();

  // ================================================================ 01 A · sensors + clouds
  (async function sensors() {
    if (!IM.vh || !IM.ndwi) return;
    const [vh, nd] = await Promise.all([loadImg(IM.vh), loadImg(IM.ndwi)]);
    const grid = await gridP;
    const N = 128, R = rng(42);
    // value-noise cloud field
    const field = new Float32Array(N * N);
    [[5, .55], [10, .3], [21, .15]].forEach(([g, wt]) => {
      const L = Array.from({ length: (g + 1) * (g + 1) }, R), sm = v => v * v * (3 - 2 * v);
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const fx = x / N * g, fy = y / N * g, ix = fx | 0, iy = fy | 0, u = sm(fx - ix), v = sm(fy - iy);
        const a = L[iy * (g + 1) + ix], b = L[iy * (g + 1) + ix + 1], c = L[(iy + 1) * (g + 1) + ix], d = L[(iy + 1) * (g + 1) + ix + 1];
        field[y * N + x] += wt * (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v);
      }
    });
    const sorted = Float32Array.from(field).sort();
    const gtN = new Uint8Array(N * N), st = S / N;
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) gtN[y * N + x] = grid.gt[(y * st) * S + x * st];
    const nWater = gtN.reduce((a, b) => a + b, 0) || 1;
    const off = document.createElement('canvas'); off.width = off.height = N;
    const og = off.getContext('2d'), oimg = og.createImageData(N, N);
    const sar = FL.ctx($('#sSar'), 512, 512), opt = FL.ctx($('#sOpt'), 512, 512);
    sar.drawImage(vh, 0, 0, 512, 512);
    $('#visSar').textContent = 'water visible: 100%';
    let night = false;
    const slider = $('#cloud');
    function draw() {
      const cover = +slider.value / 100;
      $('#cloudOut').textContent = Math.round(cover * 100) + '%';
      const thr = cover > 0 ? sorted[Math.floor((1 - cover) * (N * N - 1))] : Infinity;
      let seen = 0;
      for (let i = 0; i < N * N; i++) {
        const a = clamp((field[i] - thr) / 0.035 + 0.5, 0, 1);
        oimg.data[i * 4] = oimg.data[i * 4 + 1] = oimg.data[i * 4 + 2] = 244; oimg.data[i * 4 + 3] = a * 255;
        if (gtN[i] && a < 0.5) seen++;
      }
      og.putImageData(oimg, 0, 0);
      if (night) {
        opt.fillStyle = '#04060b'; opt.fillRect(0, 0, 512, 512);
        opt.fillStyle = '#5d6b82'; opt.font = '600 26px Inter, sans-serif'; opt.textAlign = 'center';
        opt.fillText('no sunlight, no image', 256, 262);
      } else {
        opt.drawImage(nd, 0, 0, 512, 512);
        opt.imageSmoothingEnabled = true; opt.drawImage(off, 0, 0, 512, 512);
      }
      $('#visOpt').textContent = `water visible: ${night ? 0 : Math.round(seen / nWater * 100)}%`;
      $('#visOpt').classList.toggle('low', night || seen / nWater < 0.6);
    }
    slider.addEventListener('input', draw);
    $('#nightBtn').onclick = () => { night = !night; $('#nightBtn').setAttribute('aria-pressed', night); draw(); };
    draw();
  })();

  // ================================================================ 01 B · NDWI calculator
  (function ndwiLab() {
    const P = [['💧', 'Clear water', .07, .02], ['🟤', 'Muddy flood', .14, .10], ['🌿', 'Vegetation', .08, .42],
      ['🏜', 'Bare soil', .15, .24], ['☁', 'Cloud', .55, .53]];
    const g = $('#bG'), n = $('#bN');
    P.forEach(([ic, lb, G, Nn]) => $('#presets').appendChild(h('button', { class: 'preset', onclick: e => {
      $$('.preset').forEach(b => b.classList.toggle('on', b === e.currentTarget)); setRange(g, G); setRange(n, Nn); draw(); } },
    `<span>${ic}</span>${lb}`)));
    function draw() {
      const G = +g.value, Nn = +n.value, s = G + Nn, v = s > 0 ? (G - Nn) / s : 0;
      $('#bGo').textContent = G.toFixed(2); $('#bNo').textContent = Nn.toFixed(2);
      $('#ndwiF').innerHTML = `NDWI = (<span class="g">${G.toFixed(2)}</span> − <span class="n">${Nn.toFixed(2)}</span>) / ` +
        `(<span class="g">${G.toFixed(2)}</span> + <span class="n">${Nn.toFixed(2)}</span>) = <b>${s > 0 ? v.toFixed(2) : '–'}</b>`;
      $('#gMk').style.left = (v + 1) / 2 * 100 + '%'; $('#gVal').textContent = s > 0 ? v.toFixed(2) : '–';
      $('#ndwiV').innerHTML = s === 0 ? '' : v > 0.2 ? '<span class="tag wet">water</span>'
        : v > -0.05 ? '<span class="tag mid">unclear</span>' : '<span class="tag dry">not water</span>';
    }
    [g, n].forEach(el => el.addEventListener('input', () => { $$('.preset').forEach(b => b.classList.remove('on')); draw(); }));
    $('.preset').classList.add('on'); setRange(g, P[0][2]); setRange(n, P[0][3]); draw();
  })();

  // ================================================================ 01 C · patches
  (async function patches() {
    if (!IM.vh || !IM.ndwi || !IM.gt) return;
    const [vh, nd, gt] = await Promise.all([loadImg(IM.vh), loadImg(IM.ndwi), loadImg(IM.gt)]);
    const L = { vh, ndwi: nd, gt }, K = 50, W = 512;
    const gtPx = await FL.loadPixels(IM.gt);
    const wet = (x, y) => { let c = 0; for (let j = 0; j < K; j++) for (let i = 0; i < K; i++) c += gtPx.data[((y + j) * gtPx.w + x + i) * 4] > 200; return c / (K * K); };
    let layer = 'vh', s = 25, px = 0, py = 0;
    const cv = $('#pMain'), g = FL.ctx(cv, W, W);
    const maxStart = () => Math.floor((W - K) / s) * s;
    const nPer = () => Math.floor((W - K) / s) + 1;
    // start on a patch that is about half water
    let best = 1e9;
    for (let y = 0; y <= maxStart(); y += s) for (let x = 0; x <= maxStart(); x += s) {
      const d = Math.abs(wet(x, y) - 0.45); if (d < best) { best = d; px = x; py = y; }
    }
    const crops = [['#pVh', vh], ['#pNd', nd], ['#pY', gt]].map(([id, im]) => [FL.ctx($(id), K, K), im]);
    function draw() {
      g.drawImage(L[layer], 0, 0, W, W);
      g.lineWidth = 1; g.strokeStyle = 'rgba(255,255,255,.16)';
      for (let y = 0; y <= maxStart(); y += s) for (let x = 0; x <= maxStart(); x += s) g.strokeRect(x + .5, y + .5, K - 1, K - 1);
      g.fillStyle = 'rgba(2,5,11,.5)'; g.beginPath(); g.rect(0, 0, W, W); g.rect(px, py + K, K, -K); g.fill('evenodd');
      if (s < K) {
        g.setLineDash([4, 4]); g.strokeStyle = 'rgba(157,216,255,.8)'; g.lineWidth = 1.5;
        [[-s, 0], [s, 0], [0, -s], [0, s]].forEach(([dx, dy]) => {
          const x = px + dx, y = py + dy; if (x >= 0 && y >= 0 && x <= maxStart() && y <= maxStart()) g.strokeRect(x + .5, y + .5, K - 1, K - 1);
        });
        g.setLineDash([]);
      }
      g.lineWidth = 3; g.strokeStyle = '#4cc9f0'; g.strokeRect(px + 1.5, py + 1.5, K - 3, K - 3);
      crops.forEach(([c, im]) => { c.imageSmoothingEnabled = false; c.drawImage(im, px, py, K, K, 0, 0, K, K); });
      const n = nPer();
      $('#pStats').innerHTML = `<div><b>${n * n}</b><span>images</span></div>` +
        `<div><b>${Math.round((1 - s / K) * 100)}%</b><span>overlap</span></div>` +
        `<div><b>${Math.round(wet(px, py) * 100)}%</b><span>water here</span></div>`;
    }
    const pick = e => {
      const r = cv.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * W, y = (e.clientY - r.top) / r.height * W;
      const nx = clamp(Math.round((x - K / 2) / s) * s, 0, maxStart()), ny = clamp(Math.round((y - K / 2) / s) * s, 0, maxStart());
      if (nx !== px || ny !== py) { px = nx; py = ny; draw(); }
    };
    cv.addEventListener('pointermove', pick); cv.addEventListener('pointerdown', pick);
    segGroup('#pLayer', d => { layer = d.l; draw(); });
    segGroup('#pStride', d => { s = +d.s; px = Math.min(Math.round(px / s) * s, maxStart()); py = Math.min(Math.round(py / s) * s, maxStart()); draw(); });
    draw();
  })();

  // ================================================================ 02 · diffusion (forward, f_diff, Eq. 9)
  (async function diffusion() {
    const { T, acp } = FL.schedule(DF);
    const x0 = unpack(await FL.loadPixels(DF.x0)), n = x0.w * x0.h, w = x0.w, hh = x0.h;
    const eps = [FL.seededNormals(n, 1234567), FL.seededNormals(n, 7654321)];
    const eps2 = [FL.seededNormals(n, 2468), FL.seededNormals(n, 13579)];
    let ch = 0, t = 0, anim = null;
    const fT = $('#fT'), eT = $('#eT'); fT.max = eT.max = T - 1;

    // display H_t with a contrast stretch that keeps the image visible while noise grows
    function renderXt(canvas, tt) {
      const a = Math.sqrt(acp[tt]), b = Math.sqrt(1 - acp[tt]), mu = DF.mu[ch], sd = DF.sd[ch];
      const s = Math.sqrt(a * a * sd * sd + b * b), X = x0.ch[ch], E = eps[ch];
      const g = FL.ctx(canvas, w, hh), img = g.createImageData(w, hh);
      for (let i = 0; i < n; i++) col.putChannel(ch, mu + sd * clamp((a * X[i] + b * E[i] - a * mu) / s, -4, 4), img.data, i * 4);
      g.putImageData(img, 0, 0);
    }
    // ---- A: forward
    const stripTs = Array.from(new Set(Array.from({ length: 9 }, (_, i) => Math.round(i * (T - 1) / 8))));
    const strip = $('#fStrip'), stripCv = [], stripBtn = [];
    stripTs.forEach(tt => {
      const b = h('button', { 'aria-label': `t = ${tt}`, onclick: () => { stopAnim(); setT(tt); } });
      const c = h('canvas'); b.appendChild(c); b.appendChild(h('span', {}, `t = ${tt}`));
      strip.appendChild(b); stripCv.push(c); stripBtn.push(b);
    });
    function drawStatic() {
      FL.paintChannel($('#fX0'), x0.ch[ch], ch, w, hh, col.putChannel);
      grayNoise($('#fEps'), eps[ch], w, hh);
      stripTs.forEach((tt, i) => renderXt(stripCv[i], tt));
    }
    function drawForward() {
      renderXt($('#fXt'), t);
      const a = Math.sqrt(acp[t]), b = Math.sqrt(1 - acp[t]);
      $('#fBadge').textContent = `t = ${t}`;
      $('#fFormula').innerHTML = `H⁽ᵗ⁾ = <span class="s">${a.toFixed(3)}</span> · <span class="w">input image</span> + <span class="n">${b.toFixed(3)}</span> · <span class="w">noise</span>`;
      $('#wSig').style.width = a * 100 + '%'; $('#wSigV').textContent = a.toFixed(2);
      $('#wNoi').style.width = b * 100 + '%'; $('#wNoiV').textContent = b.toFixed(2);
      let best = 0; stripTs.forEach((tt, i) => { if (Math.abs(tt - t) < Math.abs(stripTs[best] - t)) best = i; });
      stripBtn.forEach((b2, i) => b2.classList.toggle('on', i === best));
    }

    // ---- B: DiffusionUNet diagram with a live time embedding (illustrative weights)
    const R = rng(7), gauss = () => Math.sqrt(-2 * Math.log(R() + 1e-9)) * Math.cos(2 * Math.PI * R());
    const EW = Array.from({ length: 64 }, gauss), EB = Array.from({ length: 64 }, () => gauss() * 0.6);
    const silu = v => v / (1 + Math.exp(-v));
    const embLut = FL.makeLut([[0, '#0b1730'], [0.5, '#338ced'], [1, '#e9f7ff']]);
    const DSTEPS = [
      { keys: ['in'], s: 'Input', k: 'Step 1 · input', h: 'A noisy image comes in',
        p: 'H⁽ᵗ⁾ is the radar + NDWI image after t steps of noise. Move t below to make it cleaner or noisier.', vis: 'xt' },
      { keys: ['t', 'lin', 'emb'], s: 'Noise level', k: 'Step 2 · noise level', h: 'It is told how noisy the image is',
        p: 'The number t goes through a Linear layer + SiLU and becomes 64 numbers, a “noise-level code”. Move t and the code changes.', vis: 'emb' },
      { keys: ['c1', 'c2'], s: 'Encode', k: 'Step 3 · encode', h: 'Convolutions look for patterns',
        p: 'Small 3×3 filters slide over the image. 2 channels become 32, then 64 feature maps (edges, textures, river shapes).', vis: 'stack', counts: [2, 32, 64] },
      { keys: ['plus', 'emb', 'c2'], s: 'Mix in t', k: 'Step 4 · mix in t', h: 'The noise-level code is added',
        p: 'Each of the 64 numbers is added to one of the 64 feature maps, so the network removes a little noise at t = 10 and a lot at t = 190.', vis: 'emb' },
      { keys: ['c3', 'c4'], s: 'Decode', k: 'Step 5 · decode', h: 'Back to the input’s shape',
        p: 'More 3×3 convolutions go 64 → 32 → 2 channels: one for radar, one for NDWI.', vis: 'stack', counts: [64, 32, 2] },
      { keys: ['out'], s: 'Output ε̂', k: 'Step 6 · output', h: 'Out comes a noise map ε̂',
        p: 'Not the clean image, but a guess of the noise that was added. Part C subtracts it to recover Ĥ⁽⁰⁾.', vis: 'eps' },
      { keys: ['out', 'loss'], s: 'Training', k: 'Step 7 · training', h: 'Learning from its mistakes',
        p: 'In training the true noise ε is known, so the gap ‖ε − ε̂‖² (Eq. 8) is made small over many images and random t.', vis: 'pair' },
    ];
    (function buildDunet() {
      const B = [['in', 30, 60, 'Input image', '2', '#7c8aa5'], ['c1', 210, 150, '3×3 conv', '32', 'url(#dg1)'], ['c2', 370, 200, '3×3 conv', '64', 'url(#dg2)'],
        ['c3', 530, 150, '3×3 conv', '32', 'url(#dg1)'], ['c4', 690, 60, '3×3 conv', '2', 'url(#dg1)'], ['out', 850, 60, 'Noise', '2', '#e76624']];
      const cy = 118, bw = 40;
      let s = `<svg viewBox="0 -26 960 388" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="DiffusionUNet diagram">
        <defs><linearGradient id="dg1" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#4cc9f0"/><stop offset="1" stop-color="#1757ac"/></linearGradient>
        <linearGradient id="dg2" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#9887ef"/><stop offset="1" stop-color="#6a4ce2"/></linearGradient>
        <marker id="dah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5f6f86"/></marker></defs>
        <style>.dl{fill:#5f6f86;font:14px Inter,sans-serif}.dl2{fill:#0e1c2f;font:600 16px Inter,sans-serif}
        .hot{cursor:pointer;transition:opacity .35s}.hot:hover{opacity:.85}
        .focus .hot:not(.lit){opacity:.2}.hot.lit>rect:first-child,.hot.lit>circle{stroke:#0e1c2f;stroke-width:2.5}
        .hot.lit{filter:drop-shadow(0 0 10px rgba(76,201,240,.7))}
        .da{stroke:#5f6f86;stroke-width:1.6;fill:none;marker-end:url(#dah);transition:opacity .35s}.focus .da{opacity:.45}
        .dp{stroke:#1d6fd8;stroke-width:4;fill:none;stroke-linecap:round;stroke-dasharray:40 1000;animation:dpl 2.6s linear infinite;opacity:.85}
        @keyframes dpl{from{stroke-dashoffset:40}to{stroke-dashoffset:-1000}}</style>`;
      B.forEach(([id, x, H, a, b, fill], i) => {
        s += `<g class="hot" data-k="${id}"><rect x="${x}" y="${cy - H / 2}" width="${bw}" height="${H}" rx="7" fill="${fill}"/>` +
          `<text class="dl2" x="${x + bw / 2}" y="${cy + H / 2 + 22}" text-anchor="middle">${b}</text>` +
          `<text class="dl" x="${x + bw / 2}" y="${cy - H / 2 - 10}" text-anchor="middle">${a}</text></g>`;
        if (i < B.length - 1) s += `<path class="da" d="M${x + bw + 6} ${cy} L${B[i + 1][1] - 8} ${cy}"/>`;
      });
      s += `<path class="dp" pathLength="1000" d="M50 ${cy} L870 ${cy}"/>`;
      // time path
      s += `<g class="hot" data-k="t"><circle cx="48" cy="312" r="20" fill="#ffffff" stroke="#1499c9" stroke-width="1.5"/><text class="dl2" x="48" y="318" text-anchor="middle">t</text></g>`;
      s += `<path class="da" d="M70 312 L96 312"/>`;
      s += `<g class="hot" data-k="lin"><rect x="100" y="292" width="112" height="40" rx="9" fill="#eaf3fd" stroke="#1d6fd8"/><text class="dl" x="156" y="317" text-anchor="middle" style="fill:#0e1c2f">Linear+SiLU</text></g>`;
      s += `<path class="da" d="M214 312 L232 312"/>`;
      s += `<g class="hot" data-k="emb">`;
      for (let i = 0; i < 64; i++) s += `<rect class="ec" x="${236 + i * 5}" y="300" width="4.2" height="24" rx="1"/>`;
      s += `<rect x="234" y="297" width="324" height="30" rx="4" fill="none" stroke="rgba(14,28,47,.2)"/></g>`;
      s += `<text class="dl" x="396" y="350" text-anchor="middle">64-d time embedding</text>`;
      s += `<path class="da" d="M390 295 L390 ${cy + 100 + 30}"/>` +
        `<g class="hot" data-k="plus"><circle cx="390" cy="270" r="11" fill="#ffffff" stroke="#6a4ce2"/>` +
        `<text class="dl2" x="390" y="275" text-anchor="middle" style="font-size:15px">+</text></g>`;
      $('#dunetSvg').innerHTML = s + '</svg>';
      $$('#dunetSvg .hot').forEach(gr => {
        gr.addEventListener('click', () => { stopWalk(); goStep(DSTEPS.findIndex(st => st.keys.includes(gr.dataset.k))); });
      });
    })();
    const cells = $$('#dunetSvg .ec');
    let embV = [];
    function drawEmb() {
      embV = EW.map((wt, i) => silu(wt * (t / (T - 1)) * 3 + EB[i]));
      const lo = Math.min(...embV), hi = Math.max(...embV), rgb = new Uint8ClampedArray(4);
      cells.forEach((c, i) => { FL.lutPut(embLut, (embV[i] - lo) / (hi - lo || 1), rgb, 0); c.setAttribute('fill', `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`); });
      $('#eTOut').textContent = t;
      drawVis();
    }

    // guided walkthrough
    let dStep = 0, walk = null;
    const dSteps = $('#dSteps');
    DSTEPS.forEach((st, i) => dSteps.appendChild(h('button', { onclick: () => { stopWalk(); goStep(i); } }, `<b>${i + 1}</b>${st.s}`)));
    const vis = $('#dVis'), vg = vis.getContext('2d'), off = document.createElement('canvas');
    const label = (txt, x, y, size = 13, color = '#5f6f86', align = 'center') => {
      vg.fillStyle = color; vg.font = `${size >= 16 ? 600 : 400} ${size}px Inter, sans-serif`; vg.textAlign = align; vg.fillText(txt, x, y);
    };
    function drawVis() {
      const st = DSTEPS[dStep];
      vg.clearRect(0, 0, 320, 160);
      if (st.vis === 'xt') {
        renderXt(off, t); vg.drawImage(off, 0, 0, 150, 150);
        const a = Math.sqrt(acp[t]);
        label(`t = ${t}`, 238, 52, 22, '#0e1c2f');
        label(`image ${Math.round(a * 100)}%`, 238, 84, 13, '#1d6fd8');
        label(`noise ${Math.round(Math.sqrt(1 - acp[t]) * 100)}%`, 238, 104, 13, '#d9561a');
        label('2 × 256 × 256', 238, 132, 12);
      } else if (st.vis === 'emb') {
        const lo = Math.min(...embV), hi = Math.max(...embV), rgb = new Uint8ClampedArray(4), bw = 300 / 64, z = 112 - (0 - lo) / (hi - lo || 1) * 90;
        embV.forEach((v, i) => {
          FL.lutPut(embLut, (v - lo) / (hi - lo || 1), rgb, 0); vg.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
          const y = 112 - (v - lo) / (hi - lo || 1) * 90; vg.fillRect(10 + i * bw, Math.min(y, z), bw - 1, Math.max(Math.abs(z - y), 1.5));
        });
        vg.fillStyle = 'rgba(14,28,47,.2)'; vg.fillRect(10, z, 300, 1);
        label(`t = ${t}  →  64 numbers`, 160, 142, 14, '#0e1c2f');
      } else if (st.vis === 'stack') {
        st.counts.forEach((c, j) => {
          const cx = 50 + j * 110, m = Math.min(Math.ceil(c / 4), 16), sz = 54;
          for (let i = m - 1; i >= 0; i--) {
            vg.fillStyle = c === 64 ? `rgba(152,135,239,${0.35 + 0.65 * (1 - i / m)})` : `rgba(76,201,240,${0.35 + 0.65 * (1 - i / m)})`;
            vg.strokeStyle = 'rgba(255,255,255,.9)'; vg.fillRect(cx - sz / 2 + i * 3, 30 - i * 1.2 + 10, sz, sz); vg.strokeRect(cx - sz / 2 + i * 3, 30 - i * 1.2 + 10, sz, sz);
          }
          label(String(c), cx + 10, 128, 18, '#0e1c2f'); label(c === 2 ? 'channels' : 'maps', cx + 10, 146, 11);
          if (j < 2) label('→', cx + 62, 72, 20, '#4cc9f0');
        });
      } else if (st.vis === 'eps') {
        grayNoise(off, eps[ch], w, hh); vg.drawImage(off, 0, 0, 150, 150);
        label('ε̂', 238, 60, 26, '#d9561a'); label('predicted noise', 238, 86, 13); label('2 × 256 × 256', 238, 106, 12);
      } else {
        grayNoise(off, eps[ch], w, hh); vg.drawImage(off, 0, 6, 120, 120);
        const E = eps[ch], E2 = eps2[ch], mix = new Float32Array(n);
        for (let i = 0; i < n; i++) mix[i] = 0.9 * E[i] + 0.44 * E2[i];
        grayNoise(off, mix, w, hh); vg.drawImage(off, 200, 6, 120, 120);
        label('vs', 160, 72, 18, '#0e1c2f');
        label('ε  true noise', 60, 146, 12); label('ε̂  guess', 260, 146, 12);
      }
    }
    function goStep(i) {
      dStep = clamp(i, 0, DSTEPS.length - 1); const st = DSTEPS[dStep];
      $$('button', dSteps).forEach((b, j) => { b.classList.toggle('on', j === dStep); b.classList.toggle('done', j < dStep); });
      $('#dunetSvg svg').classList.add('focus');
      $$('#dunetSvg .hot').forEach(gr => gr.classList.toggle('lit', st.keys.includes(gr.dataset.k)));
      $('#lossPill').classList.toggle('lit', st.keys.includes('loss'));
      $('#dK').textContent = st.k; $('#dH').textContent = st.h; $('#dP').textContent = st.p;
      drawVis();
    }
    function stopWalk() { if (walk) { clearInterval(walk); walk = null; $('#dPlay').textContent = '▶ Walk through'; } }
    $('#dPrev').onclick = () => { stopWalk(); goStep(dStep - 1); };
    $('#dNext').onclick = () => { stopWalk(); goStep(dStep + 1); };
    $('#dPlay').onclick = () => {
      if (walk) return stopWalk();
      if (dStep >= DSTEPS.length - 1) goStep(0); else goStep(dStep + 1);
      $('#dPlay').textContent = '❚❚ Pause';
      walk = setInterval(() => { if (dStep >= DSTEPS.length - 1) return stopWalk(); goStep(dStep + 1); }, 4200);
    };
    goStep(0);

    // ---- C: clean estimate (Eq. 9) with an adjustable noise-prediction error
    const eErr = $('#eErr');
    function drawEst() {
      const a = Math.sqrt(acp[t]), b = Math.sqrt(1 - acp[t]), e = +eErr.value / 100, k = b / a;
      const X = x0.ch[ch], E = eps[ch], E2 = eps2[ch], ce = Math.sqrt(1 - e * e);
      const gH = FL.ctx($('#eH0'), w, hh), im0 = gH.createImageData(w, hh);
      const gE = FL.ctx($('#eEps'), w, hh), imE = gE.createImageData(w, hh);
      let se = 0;
      for (let i = 0; i < n; i++) {
        const eh = ce * E[i] + e * E2[i], d = k * (E[i] - eh);
        se += d * d;
        col.putChannel(ch, X[i] + d, im0.data, i * 4);
        const gv = 128 + eh * 45; imE.data[i * 4] = imE.data[i * 4 + 1] = imE.data[i * 4 + 2] = gv; imE.data[i * 4 + 3] = 255;
      }
      gH.putImageData(im0, 0, 0); gE.putImageData(imE, 0, 0);
      renderXt($('#eHt'), t);
      $('#eErrOut').textContent = Math.round(e * 100) + '%';
      $('#estF').innerHTML = `<span class="w">new image</span> = ( <span class="w">old image</span> − <span class="n">${b.toFixed(3)}</span> · <span class="w">noise</span> ) / <span class="s">${a.toFixed(3)}</span>` +
        `<small>t = ${t} · deterministic step (variance 0)</small>`;
      const rmse = Math.sqrt(se / n) / DF.sd[ch];
      $('#eStats').innerHTML = `<div><b>t = ${t}</b><span>noise level</span></div>` +
        `<div><b>× ${k < 10 ? k.toFixed(2) : k.toFixed(0)}</b><span>error amplified</span></div>` +
        `<div class="${rmse > 1 ? 'bad' : ''}"><b>${rmse.toFixed(2)}</b><span>error in clean estimate</span></div>`;
    }
    eErr.addEventListener('input', rafOnce(drawEst));

    // ---- shared t
    const redraw = rafOnce(() => { drawForward(); drawEmb(); drawEst(); });
    function setT(v) { t = clamp(v | 0, 0, T - 1); setRange(fT, t); setRange(eT, t); redraw(); }
    function stopAnim() { if (anim) { cancelAnimationFrame(anim); anim = null; $('#fPlay').textContent = '▶ Play'; } }
    fT.oninput = () => { stopAnim(); setT(+fT.value); };
    eT.oninput = () => { stopAnim(); setT(+eT.value); };
    $('#fPlay').onclick = () => {
      if (anim) return stopAnim();
      if (t >= T - 1) setT(0);
      $('#fPlay').textContent = '❚❚ Pause';
      let last = performance.now();
      const step = now => {
        if (now - last > 30) { setT(t + Math.max(1, Math.round((now - last) / 30))); last = now; }
        if (t >= T - 1) return stopAnim();
        anim = requestAnimationFrame(step);
      };
      anim = requestAnimationFrame(step);
    };
    segGroup('#fChan', d => { ch = +d.ch; drawStatic(); redraw(); });
    drawStatic(); setT(60);
  })();

  // ================================================================ 02 D · reverse run
  (function reverse() {
    const runs = DF.runs || [];
    if (!runs.length) {
      $('#rBody').hidden = true; const e = $('#rEmpty'); e.hidden = false;
      e.innerHTML = '<b>Not generated yet.</b> Run <code>run_local.ps1</code> to train the denoiser.';
      return;
    }
    const sel = $('#rRun'), slider = $('#rI');
    runs.forEach((r, i) => sel.add(new Option(r.label, i)));
    const cache = new Map();
    const frameData = (ri, fi) => {
      const k = ri + ':' + fi;
      if (!cache.has(k)) {
        const f = runs[ri].frames[fi];
        cache.set(k, Promise.all([FL.loadPixels(f.xt), FL.loadPixels(f.x0)]).then(([a, b]) => [unpack(a), unpack(b)]));
      }
      return cache.get(k);
    };
    const tLabel = f => (f.t < 0 ? 'output' : `t = ${f.t}`);
    let run = 0, idx = 0, ch = 0, timer = null, stripIdx = [], stripBtn = [], stripCv = [];

    async function draw() {
      const myRun = run, myIdx = idx, r = runs[run], f = r.frames[idx];
      setRange(slider, idx);
      $('#rT').textContent = `${tLabel(f)} · ${idx + 1}/${r.frames.length}`;
      stripBtn.forEach((b, i) => b.classList.toggle('on', stripIdx[i] === idx));
      const [xt, x0] = await frameData(myRun, myIdx);
      if (myRun !== run || myIdx !== idx) return;
      FL.paintChannel($('#rXt'), xt.ch[ch], ch, xt.w, xt.h, col.putChannel);
      FL.paintChannel($('#rX0'), x0.ch[ch], ch, x0.w, x0.h, col.putChannel);
      FL.paintProb($('#rPx0'), x0.prob, x0.w, x0.h, col.LUT.prob);
      if (idx + 1 < r.frames.length) frameData(run, idx + 1);
    }
    async function paintStrip() {
      const myRun = run;
      for (let i = 0; i < stripIdx.length; i++) {
        const [xt] = await frameData(myRun, stripIdx[i]);
        if (myRun !== run) return;
        FL.paintChannel(stripCv[i], xt.ch[ch], ch, xt.w, xt.h, col.putChannel);
      }
    }
    function setupRun() {
      const r = runs[run];
      idx = 0; slider.max = r.frames.length - 1;
      const strip = $('#rStrip'); strip.innerHTML = '';
      stripIdx = r.frames.map((_, i) => i).filter(i => i % 3 === 0 || i === r.frames.length - 1);
      stripBtn = []; stripCv = [];
      stripIdx.forEach(i => {
        const b = h('button', { onclick: () => { stop(); idx = i; draw(); } });
        const c = h('canvas'); b.appendChild(c); b.appendChild(h('span', {}, tLabel(r.frames[i])));
        strip.appendChild(b); stripBtn.push(b); stripCv.push(c);
      });
      draw(); paintStrip();
    }
    function stop() { if (timer) { clearInterval(timer); timer = null; $('#rPlay').textContent = '▶ Play'; } }
    $('#rPlay').onclick = () => {
      if (timer) return stop();
      if (idx >= runs[run].frames.length - 1) idx = 0;
      $('#rPlay').textContent = '❚❚ Pause';
      timer = setInterval(() => { if (idx >= runs[run].frames.length - 1) return stop(); idx++; draw(); }, 380);
    };
    slider.oninput = () => { stop(); idx = +slider.value; draw(); };
    sel.onchange = () => { stop(); run = +sel.value; setupRun(); };
    segGroup('#rChan', d => { ch = +d.ch; draw(); paintStrip(); });
    setupRun();
  })();

  // ================================================================ 03 A · segmentation pipeline
  (async function segment() {
    const base = IM.before_rgb || IM.vh;
    const NODES = [
      { id: 'in', l: 'Clean image', ico: IM.vh, img: IM.vh, kicker: 'Input', title: 'Denoised image',
        chips: ['Radar + Water index', '2 channels'] },
      { id: 'unet', l: 'Water-finder U-Net', glyph: 'U', kicker: 'ClassificationUNet', title: 'Encoder–decoder U-Net',
        chips: ['3×3 conv', 'batch norm', 'ReLU', 'max-pool ↓', 'bottleneck', 'nearest-neighbour ↑', 'skip connections'] },
      { id: 'prob', l: 'Water probability', ico: IM.prob, img: IM.prob, kicker: 'Sigmoid output', title: 'Probability map P',
        chips: ['0 = dry', '1 = water'] },
      { id: 'map', l: 'Final water mask', ico: IM.overlay || IM.pred, img: base, kicker: 'Decision', title: 'Water where P > τ',
        chips: ['default τ = 0.5'] },
    ];
    const pipe = $('#pipe');
    NODES.forEach((nd, i) => {
      if (i) pipe.appendChild(h('div', { class: 'plink' }));
      pipe.appendChild(h('button', { class: 'pnode', onclick: () => { stopRun(); show(i); } },
        `<span class="ico" style="${nd.ico ? `background-image:url(${nd.ico})` : 'background:linear-gradient(135deg,#338ced,#4cc9f0)'}">` +
        `${nd.glyph || ''}</span><span><span class="n">Step ${i + 1}</span><span class="l">${nd.l}</span></span>`));
    });
    const dImg = $('#dImg'), mask = $('#dMask'), unet = $('#unet'), thr = $('#thr');
    let node = 0, runTimer = null, grid = null;

    function unetSvg() {
      const ch = [32, 64, 128, 256, 512];
      const W = [14, 18, 22, 27, 34], Hh = [250, 190, 140, 100, 68];
      const ex = l => 170 + l * 62, dx = l => 170 + (8 - l) * 62, cy = l => 160 + l * 50;
      let s = `<svg viewBox="0 0 900 470" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="U-Net diagram">
      <defs><linearGradient id="ge" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#4cc9f0"/><stop offset="1" stop-color="#1757ac"/></linearGradient>
      <linearGradient id="gd" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#9dd8ff"/><stop offset="1" stop-color="#338ced"/></linearGradient>
      <linearGradient id="gb" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#9887ef"/><stop offset="1" stop-color="#6a4ce2"/></linearGradient></defs>
      <style>.lbl{fill:#5f6f86;font:15px Inter,sans-serif}.lbl2{fill:#0e1c2f;font:600 16px Inter,sans-serif}
      .skip{stroke:#1499c9;stroke-width:1.5;fill:none;stroke-dasharray:5 6;opacity:.7;animation:dsh 1s linear infinite}
      @keyframes dsh{to{stroke-dashoffset:-11}}
      .blk{animation:pop .5s cubic-bezier(.2,.8,.3,1.3) both;transform-box:fill-box;transform-origin:center}
      @keyframes pop{from{opacity:0;transform:scaleY(.2)}}
      .pulse{stroke:#1d6fd8;stroke-width:4;fill:none;stroke-linecap:round;stroke-dasharray:50 1000;animation:pl 3s linear infinite}
      @keyframes pl{from{stroke-dashoffset:50}to{stroke-dashoffset:-1000}}
      .arr{stroke:#5f6f86;stroke-width:1.5;fill:none;marker-end:url(#ah)}</style>
      <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5f6f86"/></marker>`;
      if (IM.vh) s += `<image href="${IM.vh}" x="12" y="60" width="104" height="104" preserveAspectRatio="none"/><text class="lbl" x="64" y="180" text-anchor="middle">VH</text>`;
      if (IM.ndwi) s += `<image href="${IM.ndwi}" x="12" y="200" width="104" height="104" preserveAspectRatio="none"/><text class="lbl" x="64" y="320" text-anchor="middle">NDWI</text>`;
      s += `<path class="arr" d="M120 112 C 140 112 145 150 ${ex(0) - 4} 160"/><path class="arr" d="M120 252 C 140 252 145 170 ${ex(0) - 4} 162"/>`;
      for (let l = 0; l < 4; l++) {
        const y = cy(l) - Hh[l] / 2 - 6, x1 = ex(l) + W[l] / 2, x2 = dx(l) + W[l] / 2;
        s += `<path class="skip" d="M${x1} ${y} Q ${(x1 + x2) / 2} ${y - 34} ${x2} ${y}"/>`;
      }
      let k = 0;
      const block = (x, l, fill, d) => `<rect class="blk" style="animation-delay:${d}s" x="${x}" y="${cy(l) - Hh[l] / 2}" width="${W[l]}" height="${Hh[l]}" rx="5" fill="url(#${fill})"/>`;
      for (let l = 0; l < 4; l++) {
        s += block(ex(l), l, 'ge', 0.08 * k++) + `<text class="lbl2" x="${ex(l) + W[l] / 2}" y="${cy(l) + Hh[l] / 2 + 18}" text-anchor="middle">${ch[l]}</text>`;
      }
      s += block(ex(4), 4, 'gb', 0.08 * k++) + `<text class="lbl2" x="${ex(4) + W[4] / 2}" y="${cy(4) + Hh[4] / 2 + 18}" text-anchor="middle">${ch[4]}</text>` +
        `<text class="lbl" x="${ex(4) + W[4] / 2}" y="${cy(4) + Hh[4] / 2 + 36}" text-anchor="middle">bottleneck</text>`;
      for (let l = 3; l >= 0; l--) s += block(dx(l), l, 'gd', 0.08 * k++);
      const pts = [];
      for (let l = 0; l <= 4; l++) pts.push([ex(l) + W[l] / 2, cy(l)]);
      for (let l = 3; l >= 0; l--) pts.push([dx(l) + W[l] / 2, cy(l)]);
      pts.push([780, 160]);
      const d = 'M' + pts.map(p => p.join(' ')).join(' L');
      s += `<path d="${d}" stroke="rgba(14,28,47,.14)" stroke-width="2" fill="none"/><path class="pulse" pathLength="1000" d="${d}"/>`;
      if (IM.prob) s += `<image href="${IM.prob}" x="782" y="108" width="104" height="104" preserveAspectRatio="none"/>`;
      s += `<text class="lbl" x="834" y="228" text-anchor="middle">P (sigmoid)</text>`;
      s += `<text class="lbl" x="${ex(1)}" y="452">conv · BN · ReLU, max-pool ↓</text>` +
        `<text class="lbl" x="${dx(2)}" y="452">nearest ↑, skip, conv</text>` +
        `<text class="lbl" x="${(ex(0) + dx(0)) / 2}" y="40" text-anchor="middle">skip connections</text>`;
      return s + '</svg>';
    }
    function show(i) {
      node = i; const nd = NODES[i];
      $$('.pnode', pipe).forEach((b, j) => b.classList.toggle('on', j === i));
      $$('.plink', pipe).forEach((b, j) => b.classList.toggle('done', j < i));
      $('#dKicker').textContent = nd.kicker; $('#dTitle').textContent = nd.title;
      $('#dChips').innerHTML = nd.chips.map(c => `<span class="chip">${c}</span>`).join('');
      unet.hidden = nd.id !== 'unet';
      if (nd.id === 'unet') unet.innerHTML = unetSvg();
      if (nd.img) { dImg.src = nd.img; dImg.style.opacity = 1; } else dImg.style.opacity = 0;
      $('#thrBox').hidden = nd.id !== 'map';
      $('#probe').hidden = nd.id === 'unet';
      drawMask();
    }
    function stopRun() { if (runTimer) { clearInterval(runTimer); runTimer = null; $('#runPipe').textContent = '▶ Run'; } }
    $('#runPipe').onclick = () => {
      if (runTimer) return stopRun();
      show(0); $('#runPipe').textContent = '❚❚ Stop';
      runTimer = setInterval(() => { if (node >= NODES.length - 1) return stopRun(); show(node + 1); }, 2600);
    };
    function drawMask() {
      const g = FL.ctx(mask, S, S);
      g.clearRect(0, 0, S, S);
      if (NODES[node].id !== 'map' || !grid) return;
      const t = +thr.value, img = g.createImageData(S, S), [r, gg, b] = FL.hexRgb(C.flood);
      let n = 0, tp = 0, fp = 0, fn = 0;
      for (let i = 0; i < S * S; i++) {
        const p = grid.prob[i] > t, y = grid.gt[i];
        if (p) { n++; img.data[i * 4] = r; img.data[i * 4 + 1] = gg; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 170; }
        if (p && y) tp++; else if (p) fp++; else if (y) fn++;
      }
      g.putImageData(img, 0, 0);
      $('#thrOut').textContent = t.toFixed(2);
      $('#thrStats').innerHTML =
        `<div><b>${pixKm2 ? (n * pixKm2).toFixed(2) : n}</b><span>${pixKm2 ? 'km² water' : 'pixels'}</span></div>` +
        `<div><b>${(n / (S * S) * 100).toFixed(1)}%</b><span>of the image</span></div>` +
        `<div><b>${(tp / Math.max(tp + fp + fn, 1) * 100).toFixed(1)}%</b><span>IoU vs label</span></div>`;
    }
    thr.addEventListener('input', drawMask);

    const stageEl = $('#dStage'), dot = $('#probeDot');
    const setBar = (id, f) => { $(id).style.width = clamp(f, 0, 1) * 100 + '%'; };
    stageEl.addEventListener('pointermove', e => {
      if (!grid || NODES[node].id === 'unet') return;
      const r = stageEl.getBoundingClientRect();
      const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
      if (fx < 0 || fy < 0 || fx >= 1 || fy >= 1) return;
      const i = Math.floor(fy * S) * S + Math.floor(fx * S);
      const vh = col.raw(0, grid.ch[0][i]), nd = col.raw(1, grid.ch[1][i]), p = grid.prob[i];
      dot.hidden = false; dot.style.left = fx * 100 + '%'; dot.style.top = fy * 100 + '%';
      $('#probeXY').textContent = `x ${Math.floor(fx * 512)}, y ${Math.floor(fy * 512)}`;
      $('#vVh').textContent = vh.toFixed(1) + ' dB'; setBar('#mVh', (vh + 30) / 30);
      $('#vNd').textContent = nd.toFixed(2); setBar('#mNd', (nd + 0.6) / 0.9);
      $('#vP').textContent = p.toFixed(2); setBar('#mP', p);
      $('#verdict').innerHTML = p > +thr.value ? '<span class="tag wet">water · Y = 1</span>' : '<span class="tag dry">not water · Y = 0</span>';
    });
    stageEl.addEventListener('pointerleave', () => { dot.hidden = true; });
    show(0);
    grid = await gridP; drawMask();
  })();

  // ================================================================ 03 B · result swipe
  (function compare() {
    const cmp = $('#compare');
    const LEFT = IM.before_rgb ? 'before_rgb' : 'vh';
    const RIGHT = IM.overlay ? 'overlay' : null;   // right side: detected flood only
    const legendFor = k => {
      const sw = (c, t) => `<span><i style="background:${c}"></i>${t}</span>`;
      const gr = (st, a, b) => `<span>${a}</span><span style="width:160px;height:10px;border-radius:4px;background:${FL.gradCss(st)}"></span><span>${b}</span>`;
      return ({
        overlay: sw(C.flood, 'Detected water'), new_flood: sw(C.flood, 'Newly flooded') + sw(C.perm_water, 'Water already there'),
        errors: sw(C.tp, 'Correct') + sw(C.fp, 'False alarm') + sw(C.fn, 'Missed'), prob: gr(CM.prob, '0 · dry', '1 · water'),
      })[k] || '';
    };
    function setCmp() {
      $('#cmpA').src = IM[LEFT]; $('#cmpB').src = IM[RIGHT];
      $('#cmpTagA').textContent = title(LEFT); $('#cmpTagB').textContent = title(RIGHT);
      $('#cmpLegend').innerHTML = legendFor(RIGHT);
    }
    if (RIGHT) setCmp(); else $('.compare-wrap').hidden = true;
    let drag = false;
    const split = e => { const r = cmp.getBoundingClientRect(); cmp.style.setProperty('--split', clamp((e.clientX - r.left) / r.width * 100, 0, 100) + '%'); };
    cmp.addEventListener('pointerdown', e => { drag = true; cmp.setPointerCapture(e.pointerId); split(e); });
    cmp.addEventListener('pointermove', e => { if (drag) split(e); });
    cmp.addEventListener('pointerup', () => { drag = false; });
  })();
})();
