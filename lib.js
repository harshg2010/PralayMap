/* Shared helpers for index2.html (FloodLens). Exposes window.FL. */
window.FL = (() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const h = (tag, attrs = {}, html = '') => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    if (html) e.innerHTML = html;
    return e;
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const pct = (v, d = 1) => (v == null ? '–' : (v * 100).toFixed(d));
  const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? '–' : Number(v).toFixed(d));

  // ---------------------------------------------------------------- colour
  const hexRgb = x => [1, 3, 5].map(i => parseInt(x.slice(i, i + 2), 16));
  function makeLut(stops, n = 512) {
    const xs = stops.map(s => s[0]), cs = stops.map(s => hexRgb(s[1]));
    const lo = xs[0], hi = xs[xs.length - 1], t = new Uint8ClampedArray(n * 3);
    for (let i = 0; i < n; i++) {
      const v = lo + (hi - lo) * i / (n - 1);
      let j = 1; while (j < xs.length - 1 && v > xs[j]) j++;
      const f = clamp((v - xs[j - 1]) / (xs[j] - xs[j - 1]), 0, 1);
      for (let k = 0; k < 3; k++) t[i * 3 + k] = cs[j - 1][k] + f * (cs[j][k] - cs[j - 1][k]);
    }
    return { lo, hi, n, t };
  }
  function lutPut(L, v, out, o) {
    let i = Math.round((v - L.lo) / (L.hi - L.lo) * (L.n - 1));
    i = v !== v ? 0 : clamp(i, 0, L.n - 1);
    out[o] = L.t[i * 3]; out[o + 1] = L.t[i * 3 + 1]; out[o + 2] = L.t[i * 3 + 2]; out[o + 3] = 255;
  }
  const gradCss = stops => {
    const lo = stops[0][0], hi = stops[stops.length - 1][0];
    return 'linear-gradient(90deg,' + stops.map(s => `${s[1]} ${((s[0] - lo) / (hi - lo) * 100).toFixed(1)}%`).join(',') + ')';
  };

  /** Colouring that matches the exported images (uses the bundle's own stops). */
  function colorizer(M) {
    const LUT = { ndwi: makeLut(M.colormaps.ndwi), prob: makeLut(M.colormaps.prob) };
    const [lo, hi] = M.vh_stretch, N = M.norm;
    const raw = (c, v) => (c === 0 ? v * N.vh.scale + N.vh.offset : v * N.ndwi.scale + N.ndwi.offset);
    function putChannel(c, v, out, o) {
      if (c === 0) {
        const g = clamp((raw(0, v) - lo) / (hi - lo), 0, 1) * 255;
        out[o] = out[o + 1] = out[o + 2] = g; out[o + 3] = 255;
      } else lutPut(LUT.ndwi, raw(1, v), out, o);
    }
    return { LUT, putChannel, raw };
  }

  // ---------------------------------------------------------------- pixels
  function loadPixels(uri) {
    return new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => {
        const c = document.createElement('canvas'); c.width = im.width; c.height = im.height;
        const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(im, 0, 0);
        res({ w: im.width, h: im.height, data: g.getImageData(0, 0, im.width, im.height).data });
      };
      im.onerror = rej; im.src = uri;
    });
  }
  /** Decode a packed frame: R,G = z-scored channels (128 + 32 z), B = probability. */
  function unpacker(MU, SD) {
    return px => {
      const n = px.w * px.h, ch = [new Float32Array(n), new Float32Array(n)], prob = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        ch[0][i] = MU[0] + SD[0] * (px.data[i * 4] - 128) / 32;
        ch[1][i] = MU[1] + SD[1] * (px.data[i * 4 + 1] - 128) / 32;
        prob[i] = px.data[i * 4 + 2] / 255;
      }
      return { w: px.w, h: px.h, ch, prob };
    };
  }
  function ctx(cv, w, hh) { if (cv.width !== w || cv.height !== hh) { cv.width = w; cv.height = hh; } return cv.getContext('2d'); }
  function paintChannel(cv, arr, c, w, hh, put) {
    const g = ctx(cv, w, hh), img = g.createImageData(w, hh);
    for (let i = 0; i < arr.length; i++) put(c, arr[i], img.data, i * 4);
    g.putImageData(img, 0, 0);
  }
  function paintProb(cv, prob, w, hh, L) {
    const g = ctx(cv, w, hh), img = g.createImageData(w, hh);
    for (let i = 0; i < prob.length; i++) lutPut(L, prob[i], img.data, i * 4);
    g.putImageData(img, 0, 0);
  }
  function seededNormals(n, seed) {
    let s = seed | 0;
    const rnd = () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const e = new Float32Array(n);
    for (let i = 0; i < n; i += 2) {
      const u = Math.max(rnd(), 1e-12), v = rnd(), r = Math.sqrt(-2 * Math.log(u));
      e[i] = r * Math.cos(2 * Math.PI * v); if (i + 1 < n) e[i + 1] = r * Math.sin(2 * Math.PI * v);
    }
    return e;
  }
  /** Linear beta schedule, identical to utils/diffusion.py. */
  function schedule(DF) {
    const T = DF.T;
    const betas = Array.from({ length: T }, (_, i) => DF.beta_start + (DF.beta_end - DF.beta_start) * i / (T - 1));
    const acp = []; betas.reduce((p, b, i) => (acp[i] = p * (1 - b)), 1);
    return { T, betas, acp };
  }

  // ---------------------------------------------------------------- line chart
  function LineChart(host, opts) {
    const cv = h('canvas'), tip = h('div', { class: 'tip' });
    host.appendChild(cv); host.appendChild(tip);
    const g = cv.getContext('2d');
    const P = { l: 48, r: 14, t: 10, b: 44 };
    let marker = null, hoverX = null, W = 0, H = 0;
    const xs = opts.series[0].points.map(p => p[0]);
    const xMin = opts.xMin ?? Math.min(...xs), xMax = opts.xMax ?? Math.max(...xs);
    const sx = x => { const f = (x - xMin) / (xMax - xMin || 1); return P.l + (opts.xReverse ? 1 - f : f) * (W - P.l - P.r); };
    const sy = y => P.t + (1 - (y - opts.yMin) / (opts.yMax - opts.yMin || 1)) * (H - P.t - P.b);
    const invX = px => { let f = (px - P.l) / (W - P.l - P.r); if (opts.xReverse) f = 1 - f; return xMin + f * (xMax - xMin); };
    const nearest = x => xs.reduce((best, v, i) => (Math.abs(v - x) < Math.abs(xs[best] - x) ? i : best), 0);
    function ticks(lo, hi, n) {
      const step0 = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(step0));
      const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
      const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
      return out;
    }
    function draw() {
      const r = host.getBoundingClientRect(), dpr = devicePixelRatio || 1;
      W = r.width; H = r.height; if (!W || !H) return;
      cv.width = W * dpr; cv.height = H * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, W, H);
      const css = getComputedStyle(document.documentElement), tv = (n, d) => css.getPropertyValue(n).trim() || d;
      const cGrid = tv('--chart-grid', 'rgba(255,255,255,.07)'), cAxis = tv('--chart-axis', 'rgba(255,255,255,.2)'),
        cLabel = tv('--chart-label', '#8b9bb4'), cCur = tv('--chart-cursor', 'rgba(255,255,255,.7)'),
        cCurH = tv('--chart-cursor-hover', 'rgba(255,255,255,.35)'), cDot = tv('--chart-dot', '#0b1220');
      g.font = '12px Inter, system-ui, sans-serif'; g.lineWidth = 1;
      g.textAlign = 'right'; g.textBaseline = 'middle';
      for (const v of ticks(opts.yMin, opts.yMax, 4)) {
        const y = Math.round(sy(v)) + .5;
        g.strokeStyle = cGrid; g.beginPath(); g.moveTo(P.l, y); g.lineTo(W - P.r, y); g.stroke();
        g.fillStyle = cLabel; g.fillText((opts.yFmt || String)(v), P.l - 8, y);
      }
      g.textAlign = 'center'; g.textBaseline = 'top';
      for (const v of ticks(xMin, xMax, Math.max(3, Math.floor(W / 90)))) {
        g.fillStyle = cLabel; g.fillText((opts.xFmt || String)(v), sx(v), H - P.b + 8);
      }
      g.strokeStyle = cAxis; g.beginPath(); g.moveTo(P.l, H - P.b + .5); g.lineTo(W - P.r, H - P.b + .5); g.stroke();
      if (opts.xLabel) { g.fillStyle = cLabel; g.textAlign = 'right'; g.fillText(opts.xLabel, W - P.r, H - 16); }
      g.lineWidth = 2; g.lineJoin = g.lineCap = 'round';
      for (const s of opts.series) {
        g.strokeStyle = s.color; g.beginPath();
        s.points.forEach(([x, y], i) => (i ? g.lineTo(sx(x), sy(y)) : g.moveTo(sx(x), sy(y))));
        g.stroke();
      }
      const at = hoverX != null ? hoverX : marker;
      if (at != null) {
        const i = nearest(at), x = Math.round(sx(xs[i])) + .5;
        g.strokeStyle = hoverX != null ? cCurH : cCur; g.lineWidth = 1;
        g.beginPath(); g.moveTo(x, P.t); g.lineTo(x, H - P.b); g.stroke();
        for (const s of opts.series) {
          const y = sy(s.points[i][1]);
          g.fillStyle = cDot; g.beginPath(); g.arc(x, y, 6, 0, 7); g.fill();
          g.fillStyle = s.color; g.beginPath(); g.arc(x, y, 4, 0, 7); g.fill();
        }
        if (hoverX != null) {
          tip.style.display = 'block';
          tip.innerHTML = `<div class="tx">${(opts.tipX || (v => v))(xs[i])}</div>` + opts.series.map(s =>
            `<div><span class="k" style="background:${s.color}"></span>${s.name}: <b>${(opts.yFmt || String)(s.points[i][1], true)}</b></div>`).join('');
          const tw = tip.offsetWidth;
          tip.style.left = clamp(x + 12 + tw > W ? x - tw - 12 : x + 12, 0, Math.max(0, W - tw)) + 'px';
          tip.style.top = P.t + 'px';
        }
      }
      if (hoverX == null) tip.style.display = 'none';
    }
    cv.addEventListener('pointermove', e => {
      const r = cv.getBoundingClientRect(); const px = e.clientX - r.left;
      hoverX = px < P.l || px > W - P.r ? null : invX(px); draw();
    });
    cv.addEventListener('pointerleave', () => { hoverX = null; draw(); });
    cv.addEventListener('click', e => {
      if (!opts.onPick) return;
      const r = cv.getBoundingClientRect(); opts.onPick(nearest(invX(e.clientX - r.left)));
    });
    new ResizeObserver(draw).observe(host);
    return { setMarker(x) { marker = x; draw(); }, draw };
  }
  function legend(host, series) {
    host.innerHTML = series.length > 1 ? series.map(s => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join('') : '';
  }
  function table(host, header, rows) {
    host.innerHTML = '<table><tr>' + header.map(x => `<th>${x}</th>`).join('') + '</tr>' +
      rows.map(r => '<tr>' + r.map(x => `<td>${x}</td>`).join('') + '</tr>').join('') + '</table>';
  }

  return { $, $$, h, clamp, pct, fmt, hexRgb, makeLut, lutPut, gradCss, colorizer, loadPixels, unpacker, ctx,
    paintChannel, paintProb, seededNormals, schedule, LineChart, legend, table };
})();
