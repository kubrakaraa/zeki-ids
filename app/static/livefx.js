/* Zeki IDS — canlı arayüz efektleri (harici kütüphane yok)
 *  countTo(el, value, fmt)   : sayıyı eski değerden yenisine akıtır
 *  new NetRadar(canvas)      : dönen tarama ışınlı ağ radarı (görülen IP'ler)
 *  new FlowMap(svg)          : tespit hattı şemasında akan veri paketleri
 */
(function () {
  const reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------ sayı animasyonu
  window.countTo = function (el, value, fmt) {
    if (!el) return;
    fmt = fmt || (n => Math.round(n).toLocaleString('tr-TR'));
    const to = Number(value) || 0;
    const from = el._v == null ? 0 : el._v;
    el._v = to;
    if (reduce || from === to) { el.textContent = fmt(to); return; }
    cancelAnimationFrame(el._raf);
    const t0 = performance.now(), dur = 900;
    const step = now => {
      const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      el.textContent = fmt(from + (to - from) * e);
      if (k < 1) el._raf = requestAnimationFrame(step);
    };
    el._raf = requestAnimationFrame(step);
  };

  // ------------------------------------------------------------------ ağ radarı
  const isPrivate = ip => /^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|169\.254\.)/.test(ip);
  const hash = s => { let h = 2166136261; for (const c of s) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return (h >>> 0); };

  class NetRadar {
    constructor(canvas) {
      this.c = canvas; this.ctx = canvas.getContext('2d');
      this.hosts = []; this.mine = []; this.a = 0; this.last = 0; this.hover = null;
      const ro = window.ResizeObserver ? new ResizeObserver(() => this.size()) : null;
      ro ? ro.observe(canvas) : addEventListener('resize', () => this.size());
      canvas.addEventListener('mousemove', e => this.pick(e));
      canvas.addEventListener('mouseleave', () => { this.hover = null; });
      this.size();
      const loop = t => { if (!document.hidden) this.draw(t); requestAnimationFrame(loop); };
      requestAnimationFrame(loop);
    }
    size() {
      const r = this.c.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
      this.w = r.width; this.h = r.height;
      this.c.width = Math.max(1, r.width * d); this.c.height = Math.max(1, r.height * d);
      this.ctx.setTransform(d, 0, 0, d, 0, 0);
    }
    setHosts(hosts, mine) {
      this.mine = mine || [];
      const old = new Map(this.hosts.map(h => [h.ip, h]));
      this.hosts = (hosts || []).filter(h => !this.mine.includes(h.ip)).map(h => {
        const o = old.get(h.ip), hv = hash(h.ip);
        const ring = isPrivate(h.ip) ? 0.48 : 0.82;
        return Object.assign({}, h, {
          ang: (hv % 3600) / 3600 * Math.PI * 2,
          rad: ring + ((hv >> 12) % 100) / 100 * 0.12 - 0.06,
          glow: o ? o.glow : 1, born: o ? o.born : performance.now()
        });
      });
    }
    pick(e) {
      const r = this.c.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      let best = null, bd = 12;
      for (const h of this.hosts) { const d = Math.hypot(h.x - x, h.y - y); if (d < bd) { bd = d; best = h; } }
      this.hover = best;
    }
    draw(t) {
      const dt = Math.min(0.1, (t - (this.last || t)) / 1000); this.last = t;
      const g = this.ctx, w = this.w, h = this.h, cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - 14;
      if (R <= 0) return;
      if (!reduce) this.a = (this.a + dt * 1.15) % (Math.PI * 2);
      g.clearRect(0, 0, w, h);
      // halkalar + eksenler
      g.lineWidth = 1;
      [0.3, 0.6, 0.95].forEach((k, i) => {
        g.strokeStyle = i === 2 ? 'rgba(56,189,248,.28)' : 'rgba(148,163,184,.16)';
        g.beginPath(); g.arc(cx, cy, R * k, 0, Math.PI * 2); g.stroke();
      });
      g.strokeStyle = 'rgba(148,163,184,.10)';
      for (let i = 0; i < 12; i++) {
        const a = i / 12 * Math.PI * 2;
        g.beginPath(); g.moveTo(cx + Math.cos(a) * R * 0.12, cy + Math.sin(a) * R * 0.12);
        g.lineTo(cx + Math.cos(a) * R * 0.95, cy + Math.sin(a) * R * 0.95); g.stroke();
      }
      g.fillStyle = 'rgba(148,163,184,.55)'; g.font = '10px system-ui, sans-serif'; g.textAlign = 'center';
      g.fillText('YEREL AĞ', cx, cy - R * 0.6 + 12); g.fillText('İNTERNET', cx, cy - R * 0.95 + 12);
      // tarama ışını (konik gradyan yerine dilimler)
      const SW = 0.9, N = 18;
      for (let i = 0; i < N; i++) {
        const a1 = this.a - SW * (i / N), a0 = this.a - SW * ((i + 1) / N);
        g.fillStyle = `rgba(34,211,238,${0.16 * (1 - i / N)})`;
        g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, R * 0.95, a0, a1); g.closePath(); g.fill();
      }
      g.strokeStyle = 'rgba(34,211,238,.75)'; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + Math.cos(this.a) * R * 0.95, cy + Math.sin(this.a) * R * 0.95); g.stroke();
      // IP noktaları: ışın geçince parlar, sonra söner
      for (const p of this.hosts) {
        p.x = cx + Math.cos(p.ang) * R * p.rad; p.y = cy + Math.sin(p.ang) * R * p.rad;
        let d = (this.a - p.ang) % (Math.PI * 2); if (d < 0) d += Math.PI * 2;
        if (d < 0.08) p.glow = 1; else p.glow = Math.max(reduce ? 1 : 0.25, p.glow - dt * 0.45);
        const atk = !!p.attacker, col = atk ? '248,113,113' : '125,211,252';
        const r0 = 2.5 + Math.min(4, Math.log2(1 + (p.n || 1)));
        if (atk) {   // saldırgan: dalgalanan halka
          const k = ((t / 1400) + (p.ang)) % 1;
          g.strokeStyle = `rgba(248,113,113,${0.6 * (1 - k)})`; g.lineWidth = 1.5;
          g.beginPath(); g.arc(p.x, p.y, r0 + 3 + k * 14, 0, Math.PI * 2); g.stroke();
        }
        const grd = g.createRadialGradient(p.x, p.y, 0, p.x, p.y, r0 * 4);
        grd.addColorStop(0, `rgba(${col},${0.55 * p.glow})`); grd.addColorStop(1, `rgba(${col},0)`);
        g.fillStyle = grd; g.beginPath(); g.arc(p.x, p.y, r0 * 4, 0, Math.PI * 2); g.fill();
        g.fillStyle = `rgba(${col},${0.35 + 0.65 * p.glow})`;
        g.beginPath(); g.arc(p.x, p.y, r0, 0, Math.PI * 2); g.fill();
        if (atk || p === this.hover) {
          g.fillStyle = atk ? 'rgba(254,202,202,.95)' : 'rgba(226,232,240,.95)';
          g.font = '11px ui-monospace, Consolas, monospace'; g.textAlign = p.x > cx ? 'left' : 'right';
          g.fillText(p.ip + (p === this.hover ? `  (${p.n} akış)` : ''), p.x + (p.x > cx ? 10 : -10), p.y + 4);
        }
      }
      // merkez: bu bilgisayar
      g.fillStyle = '#0b1224'; g.strokeStyle = 'rgba(99,102,241,.9)'; g.lineWidth = 2;
      g.beginPath(); g.arc(cx, cy, 22, 0, Math.PI * 2); g.fill(); g.stroke();
      g.fillStyle = '#e2e8f0'; g.font = '600 11px system-ui, sans-serif'; g.textAlign = 'center';
      g.fillText('Siz', cx, cy + 4);
    }
  }
  window.NetRadar = NetRadar;

  // ------------------------------------------------------- akan veri şeması
  class FlowMap {
    constructor(svg) {
      this.svg = svg; this.dots = []; this.rate = 0; this.acc = 0; this.last = 0; this.red = 0;
      this.paths = [...svg.querySelectorAll('path[data-lane]')].map(p => ({
        el: p, lane: p.dataset.lane, len: p.getTotalLength()
      }));
      this.layer = svg.querySelector('.fm-dots');
      const loop = t => { if (!document.hidden) this.tick(t); requestAnimationFrame(loop); };
      requestAnimationFrame(loop);
    }
    setRate(r) { this.rate = Math.max(0, r); }        // saniyedeki paket sayısı (görsel)
    attack(n) { this.red += n || 6; }
    lane(name) { return this.paths.filter(p => p.lane === name); }
    spawn(red) {
      // 1) giriş → 2) üç dedektörden biri → karar motoru → 3) çıkış
      const pick = a => a[Math.floor(Math.random() * a.length)];
      const route = [pick(this.lane('in')), pick(this.lane('det')), pick(this.lane(red ? 'atk' : 'ok'))];
      if (route.some(r => !r)) return;
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      c.setAttribute('r', red ? 3.6 : 2.6);
      c.setAttribute('class', red ? 'fm-dot red' : 'fm-dot');
      this.layer.appendChild(c);
      this.dots.push({c, route, seg: 0, d: 0, v: red ? 170 : 130 + Math.random() * 60});
      if (red) { const n = this.svg.querySelector(`[data-node="${route[2].el.dataset.to}"]`);
        if (n) { n.classList.add('hot'); clearTimeout(n._t); n._t = setTimeout(() => n.classList.remove('hot'), 2500); } }
    }
    tick(t) {
      const dt = Math.min(0.1, (t - (this.last || t)) / 1000); this.last = t;
      if (!reduce) {
        this.acc += dt * Math.min(9, 0.6 + Math.log2(1 + this.rate) * 1.4) * (this.rate > 0 ? 1 : 0.35);
        while (this.acc >= 1) { this.acc -= 1; this.spawn(false); }
        if (this.red > 0) { this.red -= 1; this.spawn(true); }
      }
      this.dots = this.dots.filter(o => {
        o.d += o.v * dt;
        let p = o.route[o.seg];
        while (o.d > p.len) { o.d -= p.len; o.seg++; if (o.seg >= o.route.length) { o.c.remove(); return false; } p = o.route[o.seg]; }
        const pt = p.el.getPointAtLength(o.d);
        o.c.setAttribute('cx', pt.x); o.c.setAttribute('cy', pt.y);
        return true;
      });
    }
  }
  window.FlowMap = FlowMap;
})();
