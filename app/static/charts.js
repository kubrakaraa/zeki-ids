/* Harici kütüphane gerektirmeyen küçük grafik çizici (çizgi + yatay çubuk).
   İnternet olmadan da pano grafiklerinin çalışmasını sağlar. */
(function () {
  function setup(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '11px system-ui, sans-serif';
    return { ctx, w, h };
  }
  function niceMax(v) {
    if (v <= 0) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }
  function empty(ctx, w, h, text) {
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center';
    ctx.fillText(text || 'Henüz veri yok', w / 2, h / 2);
  }

  /** series: [{label, color, data:[...]}], labels: [...] */
  window.lineChart = function (canvas, labels, series) {
    const { ctx, w, h } = setup(canvas);
    if (!labels.length) return empty(ctx, w, h);
    const L = 40, R = 10, T = 10, B = 24, pw = w - L - R, ph = h - T - B;
    const max = niceMax(Math.max(2, ...series.flatMap(s => s.data)));
    ctx.strokeStyle = 'rgba(148,163,184,.15)'; ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'right'; ctx.lineWidth = 1;
    const ticks = (max % 4 === 0) ? 4 : 5;   // ekseni yuvarlak sayılara böl (50 → 0,10,20…)
    for (let i = 0; i <= ticks; i++) {
      const y = T + ph - (ph * i) / ticks;
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
      ctx.fillText(((max * i) / ticks).toLocaleString('tr-TR', {maximumFractionDigits: max < 10 ? 1 : 0}), L - 6, y + 4);
    }
    const n = labels.length, x = i => L + (n === 1 ? pw / 2 : (pw * i) / (n - 1));
    ctx.textAlign = 'center';
    const step = Math.max(1, Math.ceil(n / 8));
    labels.forEach((t, i) => {
      if (!(i % step === 0 || i === n - 1)) return;
      ctx.textAlign = (n > 1 && i === n - 1) ? 'right' : (n > 1 && i === 0) ? 'left' : 'center';   // uçtaki etiketler kesilmesin
      ctx.fillText(t, x(i), h - 6);
    });
    for (const s of series) {
      const y = v => T + ph - (ph * v) / max;
      ctx.beginPath();
      s.data.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
      ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.stroke();
      ctx.lineTo(x(n - 1), T + ph); ctx.lineTo(x(0), T + ph); ctx.closePath();
      ctx.globalAlpha = 0.18; ctx.fillStyle = s.color; ctx.fill(); ctx.globalAlpha = 1;
      if (n === 1) { ctx.beginPath(); ctx.arc(x(0), y(s.data[0]), 3, 0, 7); ctx.fillStyle = s.color; ctx.fill(); }
    }
  };

  /** items: [[label, value], ...] */
  window.barChart = function (canvas, items, color) {
    const { ctx, w, h } = setup(canvas);
    if (!items.length) return empty(ctx, w, h, 'Henüz saldırı yok');
    const L = 110, R = 46, rowH = Math.min(26, (h - 6) / items.length);
    const max = Math.max(...items.map(i => i[1]));
    items.forEach(([label, v], i) => {
      const y = 4 + i * rowH, bw = ((w - L - R) * v) / max;
      ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'right';
      ctx.fillText(label.length > 16 ? label.slice(0, 15) + '…' : label, L - 8, y + rowH / 2 + 4);
      ctx.fillStyle = color || '#f87171';
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(L, y + 4, Math.max(bw, 2), rowH - 8, 3) : ctx.rect(L, y + 4, Math.max(bw, 2), rowH - 8); ctx.fill();
      ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'left';
      ctx.fillText(v.toLocaleString('tr-TR'), L + bw + 6, y + rowH / 2 + 4);
    });
  };
})();
