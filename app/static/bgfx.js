/* Canlı ağ arka planı — süzülen düğümler, bağlantılar ve üzerlerinde akan veri paketleri.
   Harici kütüphane gerektirmez. Performans için:
     * düğüm sayısı ekran boyutuna göre sınırlı, sekme gizliyken animasyon durur,
     * "hareketi azalt" (prefers-reduced-motion) açıksa veya kullanıcı kapattıysa çizilmez.
   window.bgfxAlert() çağrılınca ekranın ortasından kırmızı bir uyarı dalgası yayılır. */
(function () {
  const cv = document.getElementById('bgfx');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const KEY = 'zekiids.bgfx';
  let enabled = !reduce;
  try { if (localStorage.getItem(KEY) === '0') enabled = false; } catch (e) {}
  const intense = cv.dataset.intense === '1';          // giriş ekranında biraz daha belirgin
  let W = 0, H = 0, dpr = 1, nodes = [], packets = [], waves = [], raf = null, last = 0;

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = window.innerWidth; H = window.innerHeight;
    cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = Math.round(Math.min(90, Math.max(28, (W * H) / (intense ? 16000 : 24000))));
    nodes = Array.from({ length: n }, () => ({
      x: Math.random() * W, y: Math.random() * H,
      vx: (Math.random() - .5) * .22, vy: (Math.random() - .5) * .22,
      r: Math.random() * 1.6 + .8, hot: Math.random() < .08,   // birkaç "sunucu" düğümü daha parlak
    }));
    packets = [];
  }

  const LINK = () => (intense ? 150 : 130);
  function spawnPacket() {
    const a = nodes[(Math.random() * nodes.length) | 0];
    let best = null, bd = 1e9;
    for (const b of nodes) {
      if (b === a) continue;
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (d < LINK() && d < bd && Math.random() < .6) { bd = d; best = b; }
    }
    if (best) packets.push({ a, b: best, t: 0, sp: .006 + Math.random() * .01, red: Math.random() < .06 });
  }

  function frame(ts) {
    raf = requestAnimationFrame(frame);
    if (ts - last < 33) return;   // ~30 fps yeter, işlemciyi yormaz
    last = ts;
    ctx.clearRect(0, 0, W, H);
    const L = LINK(), alpha = intense ? 1 : .75;
    for (const p of nodes) {
      p.x += p.vx; p.y += p.vy;
      if (p.x < -20) p.x = W + 20; if (p.x > W + 20) p.x = -20;
      if (p.y < -20) p.y = H + 20; if (p.y > H + 20) p.y = -20;
    }
    // bağlantılar
    ctx.lineWidth = 1;
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j], d = Math.hypot(a.x - b.x, a.y - b.y);
        if (d < L) {
          ctx.strokeStyle = `rgba(56,189,248,${(1 - d / L) * .16 * alpha})`;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
      }
    }
    // düğümler
    for (const p of nodes) {
      ctx.beginPath(); ctx.arc(p.x, p.y, p.hot ? p.r + 1 : p.r, 0, 6.3);
      ctx.fillStyle = p.hot ? `rgba(165,180,252,${.85 * alpha})` : `rgba(125,211,252,${.55 * alpha})`;
      if (p.hot) { ctx.shadowColor = '#818cf8'; ctx.shadowBlur = 10; }
      ctx.fill(); ctx.shadowBlur = 0;
    }
    // bağlantılar üzerinde akan veri paketleri
    if (Math.random() < (intense ? .35 : .22) && packets.length < 40) spawnPacket();
    packets = packets.filter(k => (k.t += k.sp) < 1);
    for (const k of packets) {
      const x = k.a.x + (k.b.x - k.a.x) * k.t, y = k.a.y + (k.b.y - k.a.y) * k.t;
      ctx.beginPath(); ctx.arc(x, y, 1.8, 0, 6.3);
      ctx.fillStyle = k.red ? 'rgba(248,113,113,.95)' : 'rgba(34,211,238,.95)';
      ctx.shadowColor = k.red ? '#f87171' : '#22d3ee'; ctx.shadowBlur = 12; ctx.fill(); ctx.shadowBlur = 0;
    }
    // saldırı dalgaları
    waves = waves.filter(w => (w.r += 9) < w.max);
    for (const w of waves) {
      const f = 1 - w.r / w.max;
      ctx.beginPath(); ctx.arc(w.x, w.y, w.r, 0, 6.3);
      ctx.strokeStyle = `rgba(248,113,113,${f * .55})`; ctx.lineWidth = 2 + f * 3; ctx.stroke();
    }
  }

  function start() { if (!raf && enabled) { cv.style.display = ''; resize(); raf = requestAnimationFrame(frame); } }
  function stop() { if (raf) cancelAnimationFrame(raf); raf = null; ctx.clearRect(0, 0, W, H); }

  window.addEventListener('resize', () => { if (raf) resize(); });
  document.addEventListener('visibilitychange', () => (document.hidden ? stop() : start()));
  window.bgfxAlert = function () {   // yeni uyarıda kırmızı dalga + kırmızı paketler
    if (!raf) return;
    waves.push({ x: W * (.35 + Math.random() * .3), y: H * (.3 + Math.random() * .3), r: 0, max: Math.max(W, H) * .8 });
    for (let i = 0; i < 12; i++) { spawnPacket(); if (packets.length) packets[packets.length - 1].red = true; }
  };
  window.bgfxToggle = function () {
    enabled = !enabled;
    try { localStorage.setItem(KEY, enabled ? '1' : '0'); } catch (e) {}
    if (enabled) start(); else { stop(); cv.style.display = 'none'; }
    return enabled;
  };
  window.bgfxEnabled = () => enabled;
  if (enabled) start(); else cv.style.display = 'none';
})();
