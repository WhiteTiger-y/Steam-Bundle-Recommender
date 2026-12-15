// The pixel world behind the page: a commute on the R line, from Washington Square at dusk,
// down at 8 St-NYU and up at Jay St-MetroTech to NYU Tandon at dawn, with a student and a torch. Drawn small and scaled up, so every
// pixel is the same size. show.js calls World.frame() with where we are in the story.
const World = (() => {
  const canvas = document.getElementById('world'), g = canvas.getContext('2d');
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let W = 0, H = 0, PX = 4, GROUND = 0, wall, veil, vg;
  let dir = 1, stride = 0, lastCam = 0, cheered = false;
  const embers = [];

  const rng = seed => () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const rect = (c, x, y, w, h) => { g.fillStyle = c; g.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h)); };
  const parts = c => c[0] === '#' ? [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)) : c.match(/[\d.]+/g).map(Number);
  const mix = (a, b, t) => { const A = parts(a), B = parts(b); return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join()})`; };
  const disc = (c, x, y, r, color) => {
    c.fillStyle = color;
    for (let dy = -r; dy <= r; dy += 2) {
      const hw = Math.floor(Math.sqrt(Math.max(0, r * r - dy * dy)) / 2) * 2;
      c.fillRect(Math.round(x) - hw, Math.round(y) + dy, hw * 2, 2);
    }
  };

  // ---------- skyline ----------
  const makeCity = (seed, span, low, high) => {
    const r = rng(seed), out = [];
    for (let x = 0; x < span;) {
      const w = 12 + Math.floor(r() * 20), h = low + Math.floor(r() * (high - low)), lights = [];
      for (let wy = 5; wy < h - 4; wy += 5) for (let wx = 3; wx < w - 3; wx += 4) if (r() < .32) lights.push([wx, wy, r() < .7]);
      out.push({ x, w, h, lights, top: Math.floor(r() * 4) });
      x += w + (r() < .3 ? 3 : 0);
    }
    return { out, span };
  };
  const far = makeCity(7, 720, 30, 66), near = makeCity(21, 860, 14, 38);

  function city(layer, cam, color, lamp, alt) {
    const shift = ((cam % layer.span) + layer.span) % layer.span;
    for (let copy = 0; copy * layer.span - shift < W; copy++) for (const b of layer.out) {
      const x = b.x + copy * layer.span - shift;
      if (x > W || x + b.w < 0) continue;
      const y = GROUND - b.h;
      rect(color, x, y, b.w, b.h + 2);
      if (b.top === 1) rect(color, x + b.w / 2 - 1, y - 12, 2, 12);
      if (b.top === 2) { rect(color, x + 3, y - 4, b.w - 6, 4); rect(color, x + 6, y - 8, b.w - 12, 4); rect(color, x + b.w / 2, y - 20, 1, 12); }
      if (b.top === 3) { rect(color, x + 4, y - 6, 7, 5); rect(color, x + 5, y - 8, 5, 2); }   // water tower
      for (const [wx, wy, warm] of b.lights) rect(warm ? lamp : alt, x + wx, y + wy, 2, 2);
    }
  }

  // ---------- Washington Square Arch ----------
  function arch(x) {
    const base = GROUND, stone = '#e9d8f3', shade = '#b892d3', dark = '#8558ab';
    const w = 104, h = 118, pier = 29, top = base - h;
    if (x > W + 10 || x + w + 10 < 0) return;
    for (const px of [x, x + w - pier]) {
      rect(stone, px, top + 34, pier, h - 34);
      rect(shade, px + pier - 5, top + 34, 5, h - 34);
      rect(dark, px + 6, base - 52, 13, 34); rect(stone, px + 9, base - 45, 7, 26); rect(stone, px + 10, base - 50, 5, 4);   // statue
      rect(shade, px - 2, base - 58, pier + 4, 3); rect(shade, px - 2, base - 16, pier + 4, 2); rect(shade, px - 4, base - 5, pier + 8, 5);
      rect('#ffd9a0', px + 2, base - 14, 4, 9);
    }
    rect(stone, x, top + 10, w, 34);
    const open = w - 2 * pier, cx = x + w / 2, cy = top + 44 + open / 2;                    // the curve
    for (let i = 0; i < open; i++) {
      const dx = i - open / 2 + .5, yy = Math.sqrt(Math.max(0, (open / 2) ** 2 - dx * dx));
      rect(stone, x + pier + i, top + 40, 1, cy - yy - top - 40);
      rect(dark, x + pier + i, cy - yy - 1, 1, 2);
    }
    rect(shade, cx - 4, top + 36, 8, 13); rect(stone, cx - 3, top + 37, 6, 9);               // keystone
    rect(shade, x - 3, top + 31, w + 6, 4); rect(dark, x - 3, top + 35, w + 6, 1);
    rect(shade, x - 5, top + 6, w + 10, 5); rect(stone, x + 1, top, w - 2, 6); rect(dark, x - 5, top + 11, w + 10, 1);
    for (let i = 0; i < 12; i++) { rect(dark, x + 5 + i * 8, top + 17, 5, 9); rect(stone, x + 6 + i * 8, top + 18, 3, 5); }   // frieze
  }

  function bridge(x, day) {                                  // Brooklyn Bridge, far away
    const stone = mix('#4a1274', '#a884cb', day), cable = mix('#8f4fc2', '#8a62b4', day), span = 150, deck = GROUND - 24, top = GROUND - 62;
    if (x > W + 120 || x + span + 120 < 0) return;
    rect(cable, x - 110, deck, span + 220, 3);
    for (let i = -104; i < span + 104; i += 2) {
      const k = i < 0 ? -i / 104 : i > span ? (i - span) / 104 : 0;
      const y = i < 0 || i > span ? top + 4 + (deck - top - 4) * (1 - (1 - k) ** 1.6) : top + 4 + (deck - top - 10) * (1 - ((i - span / 2) / (span / 2)) ** 2);
      rect(cable, x + i, y, 2, 2);
      if (i % 10 === 0) rect(cable, x + i, y, 1, deck - y);
    }
    for (const tx of [x, x + span]) {
      rect(stone, tx - 11, top, 22, GROUND - top); rect(stone, tx - 13, top - 3, 26, 4);
      for (const ax of [tx - 7, tx + 2]) { g.fillStyle = mix('#8a2fb0', '#f3d9cf', day); g.fillRect(Math.round(ax), top + 14, 5, 22); g.fillRect(Math.round(ax) + 1, top + 11, 3, 3); g.fillRect(Math.round(ax) + 2, top + 9, 1, 2); }
    }
  }

  // ---------- NYU Tandon, 6 MetroTech (our own simplified drawing) ----------
  const TANDON = 128;
  function tandon(x, t) {
    const base = GROUND, h = 112, top = base - h, brick = '#b4566f', dark = '#8f3f5e', light = '#c86f82', glass = '#8fd3de', frame = '#f6effb';
    if (x > W + 10 || x + TANDON + 10 < 0) return;
    rect(brick, x, top, TANDON, h); rect(light, x, top, TANDON, 2);
    for (let r = 0; r < h / 4; r++) for (let c = 0; c < TANDON / 8; c++) if ((r * 5 + c * 3) % 4 === 0) rect(dark, x + c * 8 + (r % 2) * 4, top + 2 + r * 4, 4, 1);
    rect(frame, x - 3, top - 4, TANDON + 6, 4); rect('#b892d3', x - 3, top, TANDON + 6, 1);
    for (let r = 0; r < 4; r++) for (const c of [0, 1, 4, 5]) {                                 // windows
      const wx = x + 8 + c * 20 - (c > 1 ? 1 : 0), wy = top + 31 + r * 18;
      rect(frame, wx, wy, 14, 12); rect((r + c) % 3 ? '#ffe3ad' : glass, wx + 1, wy + 1, 12, 10); rect(frame, wx + 6, wy, 1, 12);
    }
    const ax = x + 45, aw = 38;                                                                 // glass front
    rect(frame, ax - 2, top + 27, aw + 4, h - 27);
    for (let r = 0; r < 7; r++) for (let c = 0; c < 4; c++) rect((r * 3 + c) % 5 ? glass : '#c9eef2', ax + c * 9.5 + .5, top + 29 + r * 9, 9, 8);
    rect('#57068c', ax - 4, base - 20, aw + 8, 3); rect('#2a0548', ax + 8, base - 17, aw - 16, 17); rect('#ffd873', ax + 10, base - 15, 8, 15); rect('#ffd873', ax + 20, base - 15, 8, 15);
    rect('#57068c', x + 6, top + 5, TANDON - 12, 18); rect('#8900e1', x + 6, top + 22, TANDON - 12, 1);   // the sign
    write('NYU TANDON', x + (TANDON - textWidth('NYU TANDON')) / 2, top + 9, '#fff');
    for (const [fx, phase] of [[x + 37, 0], [x + 85, 2]]) {                                     // violet banners with a torch
      const sway = calm ? 0 : Math.round(Math.sin(t / 420 + phase));
      rect('#2a0548', fx, top + 34, 7, 1); rect('#57068c', fx, top + 35, 7, 12); rect('#57068c', fx + sway, top + 47, 7, 12);
      rect('#fff', fx + 3, top + 44, 1, 8); rect('#ffb238', fx + 2, top + 39, 3, 5);
    }
  }

  function tree(x, seed, day) {
    if (x < -30 || x > W + 30) return;
    rect('#35104f', x - 2, GROUND - 26, 4, 26);
    const c = day ? ['#a66bd0', '#c18ee3', '#d9b5f0'] : ['#5d1c86', '#7a2fa8', '#9a4cc6'], r = rng(seed);
    for (let i = 0; i < 18; i++) { const a = r() * 6.3, d = r() * 14, q = 7 + r() * 7; rect(c[i % 3], x + Math.cos(a) * d - q / 2, GROUND - 38 + Math.sin(a) * d * .7 - q / 2, q, q); }
  }
  function lamp(x) {
    if (x < -10 || x > W + 10) return;
    rect('#22053a', x, GROUND - 36, 2, 36); rect('#22053a', x - 2, GROUND - 2, 6, 2); rect('#22053a', x - 3, GROUND - 38, 8, 2);
    rect('#ffdf9e', x - 2, GROUND - 45, 6, 7); disc(g, x + 1, GROUND - 42, 12, 'rgba(255,200,110,.14)');
  }

  // ---------- the station ----------
  // Five rows per letter, one string each.
  const GLYPH = Object.fromEntries(Object.entries({
    A: '111 101 111 101 101', B: '110 101 110 101 110', C: '111 100 100 100 111', D: '110 101 101 101 110', E: '111 100 110 100 111',
    H: '101 101 111 101 101', I: '1 1 1 1 1', J: '001 001 001 101 111', L: '100 100 100 100 111', M: '10001 11011 10101 10001 10001',
    N: '1001 1101 1011 1001 1001', O: '111 101 101 101 111', P: '111 101 111 100 100', R: '111 101 110 101 101', S: '111 100 111 001 111',
    T: '111 010 010 010 010', U: '101 101 101 101 111', V: '101 101 101 101 010', W: '10001 10001 10101 11011 10001', Y: '101 101 010 010 010',
    8: '111 101 111 101 111', 6: '111 100 111 101 111', '-': '00 00 11 00 00', ' ': '0 0 0 0 0' }).map(([k, v]) => [k, v.split(' ')]));
  const textWidth = (text, q = 2) => [...text].reduce((n, c) => n + (GLYPH[c][0].length + 1) * q, -q);
  function write(text, x, y, color, q = 2) {
    for (const c of text) {
      GLYPH[c].forEach((bits, row) => [...bits].forEach((b, i) => { if (+b) rect(color, x + i * q, y + row * q, q, q); }));
      x += (GLYPH[c][0].length + 1) * q;
    }
  }
  // open: 1 shows the sign, 0 is edge-on. Signs flip to the next station between scenes.
  function tablet(text, x, y, open) {
    const tw = textWidth(text), wide = tw + 16, h = Math.round(20 * open), top = y + Math.round((20 - h) / 2);
    x = Math.round(x - wide / 2);
    if (x > W || x + wide < 0 || h < 2) return;
    rect('#f6effb', x, top, wide, h);
    if (h > 5) rect('#8900e1', x + 2, top + 2, wide - 4, h - 4);
    if (h > 9) rect('#57068c', x + 4, top + 4, wide - 8, h - 8);
    if (h > 17) write(text, x + 8, y + 5, '#fff');
  }
  function makeWall() {
    wall = document.createElement('canvas'); wall.width = 24; wall.height = 16;
    const w = wall.getContext('2d');
    w.fillStyle = '#3a0961'; w.fillRect(0, 0, 24, 16); w.fillStyle = '#430c6f';
    for (let r = 0; r < 2; r++) for (let c = -1; c < 2; c++) w.fillRect(c * 24 + r * 12 + 1, r * 8 + 1, 22, 6);
  }
  function station(cam, y0, sign) {
    g.save(); g.translate(0, Math.round(y0));
    const s = ((Math.round(cam * .8) % 24) + 24) % 24;
    g.translate(-s, 0); g.fillStyle = g.createPattern(wall, 'repeat'); g.fillRect(0, 0, W + 24, GROUND); g.translate(s, 0);
    const band = GROUND - 27;
    rect('#6d1aa3', 0, band - 2, W, 24); rect('#ffb238', 0, band - 4, W, 2); rect('#ffb238', 0, band + 22, W, 2);
    const gap = 226, off = ((cam * .8) % gap + gap) % gap;
    for (let x = 100 - off; x < W + gap; x += gap) tablet(sign.name, x, band, sign.open);
    rect('#1f0336', 0, GROUND, W, H); rect('#ffb238', 0, GROUND, W, 3);                      // platform edge
    for (let x = -((cam % 6 + 6) % 6); x < W; x += 6) rect('#c97f1c', x, GROUND + 1, 2, 1);
    rect('#33085a', 0, GROUND + 3, W, 5);
    g.restore();
  }
  function train(x) {
    const cars = 4, cw = Math.round(W * .62), h = 74, y = GROUND - h;
    for (let c = 0; c < cars; c++) {
      const cx = x + c * (cw + 4);
      if (cx > W || cx + cw < 0) continue;
      rect('#cdbfda', cx, y, cw, h - 6); rect('#f2eaf8', cx, y, cw, 5); rect('#57068c', cx, y + 44, cw, 7);
      rect('#8d7aa0', cx, y + 58, cw, 10); rect('#1b0430', cx + 8, y + h - 8, cw - 16, 8);
      for (let d = 0; d < 4; d++) {
        const dx = cx + 12 + d * cw / 4;
        rect('#a494b6', dx, y + 12, 22, 46); rect('#ffe3ad', dx + 2, y + 15, 8, 22); rect('#ffe3ad', dx + 12, y + 15, 8, 22);
        rect('#ffe3ad', dx + 30, y + 15, cw / 4 - 42, 22);
      }
      const bx = cx + 42 + cw / 4 + (cw / 4 - 42) / 2;              // the R line's yellow bullet, in a window
      rect('#1b0430', bx - 12, y + 15, 24, 22); disc(g, bx, y + 25, 9, '#ffcf33'); write('R', bx - 3, y + 21, '#1b0430');
    }
  }

  // ---------- the runner ----------
  const INK = { h: '#2b1038', s: '#f0bd92', k: '#1b0430', v: '#8900e1', w: '#ffffff', p: '#7a63e0', b: '#f6effb', d: '#6500a8' };
  const BODY = ['....hhhhh...', '...hhhhhhh..', '...hhsssss..', '...hsskssk..', '...hssssss..', '....ssss....',
    '...vvvvvv...', '..dvvwwvvv..', '..dvvwwvvv..', '..dvvvvvv...', '...vvvvvv...', '...pppppp...'];
  const LEGS = [
    ['...pp..pp...', '..pp....pp..', '.bpp....pp..', '.bb.....bbb.'], ['....pppp....', '...pp.pp....', '..bpp.bbb...', '..bb........'],
    ['....ppp.....', '....ppp.....', '....ppp.....', '....bbbb....'], ['....pppp....', '...pppp.....', '..ppbbb.....', '..bb........']];
  const IDLE = ['...pp.pp....', '...pp.pp....', '...pp.pp....', '...bbbbbb...'];
  const S = 2;                                               // the runner is drawn double size
  function runner(x, y, running, t) {
    const rows = [...BODY, ...(running ? LEGS[Math.floor(stride / 9) % 4] : IDLE)];
    const bob = running ? Math.floor(stride / 9) % 2 : calm || Math.floor(t / 520) % 2 ? 0 : 1;
    g.save(); g.translate(Math.round(x), Math.round(y - rows.length * S));
    if (dir < 0) { g.translate(13 * S, 0); g.scale(-1, 1); }
    rows.forEach((row, r) => [...row].forEach((c, i) => {
      if (c !== '.') { g.fillStyle = INK[c]; g.fillRect(i * S, r * S + (r < 12 ? bob : 0), S, S); }
    }));
    const tx = 12 * S, ty = 2 * S + bob;                     // arm and torch
    g.fillStyle = INK.v; g.fillRect(9 * S, 7 * S + bob, 3 * S, S);
    g.fillStyle = '#e9d8f3'; g.fillRect(tx, ty + 2, S, 7 * S); g.fillRect(tx - S, ty, 3 * S, S);
    g.fillStyle = INK.s; g.fillRect(tx - 1, 6 * S + bob + 1, S + 2, 2 * S);
    const f = calm ? 0 : Math.floor(t / 90) % 3;
    g.fillStyle = '#ff7a2f';
    g.fillRect(tx - 3, ty - 8, 8, 8); g.fillRect(tx - 1, ty - 12, 4, 4); g.fillRect(tx + (f === 1 ? -1 : 1), ty - 15 - (f === 2 ? 2 : 0), 2, 4);
    g.fillStyle = '#ffd873'; g.fillRect(tx - 1, ty - 7, 4, 6);
    g.restore();
    return { x: x + (dir < 0 ? 0 : 12 * S + 1), y: y - rows.length * S + ty - 6 };
  }

  function resize() {
    PX = Math.max(2, Math.round(innerHeight / 224));
    W = canvas.width = Math.ceil(innerWidth / PX); H = canvas.height = Math.ceil(innerHeight / PX);
    canvas.style.width = W * PX + 'px'; canvas.style.height = H * PX + 'px';
    GROUND = H - 14; makeWall();
    veil = document.createElement('canvas'); veil.width = W; veil.height = H; vg = veil.getContext('2d');
  }

  // s: { cam, depth 0-1 (street to station), day 0-1, dark 0-1, train null or 0-1, jump 0-1,
  // sign: { name, open 0-1 }, bridge: cam when the bridge is in view, tandon: world x, arrive 0-1, moving }
  function frame(s, t) {
    const cam = s.cam, day = s.day;
    if (Math.abs(cam - lastCam) > .02) { dir = cam > lastCam ? 1 : -1; stride += Math.min(6, Math.abs(cam - lastCam)) * 1.5; }
    lastCam = cam;
    const lift = -Math.round(s.depth * H);
    if (s.depth < 1) {
      g.save(); g.translate(0, lift);
      const bands = 11, high = mix('#33045a', '#c9aee4', day), middle = mix('#57068c', '#e6d5f3', day), low = mix('#a647c9', '#ffd7a6', day);
      for (let i = 0; i < bands; i++) {
        const k = i / (bands - 1), c = k < .55 ? mix(high, middle, k / .55) : mix(middle, low, (k - .55) / .45);
        const y = Math.round(i * GROUND / bands);
        rect(c, 0, y, W, Math.ceil(GROUND / bands) + 1);
        if (i) for (let x = (i % 2) * 2; x < W; x += 4) rect(c, x, y - 2, 2, 2);
      }
      if (day < .6) {
        const r = rng(3);
        for (let i = 0; i < 70; i++) { const x = r() * W, y = r() * GROUND * .5; if (calm || Math.sin(t / 700 + i * 9) > -.5) rect(`rgba(255,255,255,${.65 * (1 - day / .6)})`, x, y, 1, 1); }
      }
      if (day > .25) disc(g, W * .63, GROUND - 14 - day * 34, 24, mix('#ffbe6e', '#fff6dc', day));
      const lit = day > .5;
      city(far, cam * .18, mix('#60168f', '#c4a4e0', day), lit ? '#e9d8f3' : '#ffd38a', lit ? '#e9d8f3' : '#b98adf');
      bridge(W * .3 + (s.bridge - cam) * .18, day);
      city(near, cam * .42, mix('#3a0961', '#966ac0', day), lit ? '#e3cdf2' : '#ffb238', lit ? '#e3cdf2' : '#8f4fc2');
      for (let i = Math.floor((cam - 60) / 118); i * 118 - cam < W + 40; i++) if (i > 0 && (i * 118 + 45 < s.tandon || i * 118 - 25 > s.tandon + TANDON)) i % 2 ? tree(i * 118 - cam, i * 31 + 500, lit) : lamp(i * 118 - cam + 20);
      arch(W * .62 - cam); tandon(s.tandon - cam, t);
      rect(mix('#2a0548', '#57068c', day), 0, GROUND, W, H); rect('#8900e1', 0, GROUND, W, 2);
      for (let x = -((cam % 24 + 24) % 24); x < W; x += 24) { rect('rgba(255,255,255,.09)', x, GROUND + 4, 22, 5); rect('rgba(255,255,255,.05)', x + 12, GROUND + 11, 22, 5); }
      g.restore();
    }
    if (s.depth > 0) station(cam, lift + H, s.sign);
    if (s.train !== null) train(W + 20 - s.train * (W * 3.6));

    const x = Math.round(W * .055 + s.arrive * (s.tandon + 14 - cam - W * .055)), y = GROUND + 1 - (calm ? 0 : Math.sin(Math.PI * s.jump) * 34);
    if (s.dark > 0) {
      vg.globalCompositeOperation = 'source-over'; vg.clearRect(0, 0, W, H);
      vg.fillStyle = `rgba(18,2,33,${.82 * s.dark})`; vg.fillRect(0, 0, W, H);
      vg.globalCompositeOperation = 'destination-out';
      const wob = calm ? 0 : Math.round(Math.sin(t / 130));
      for (const [r, a] of [[92, .22], [66, .35], [40, .6]]) disc(vg, x + 24, y - 34, r + wob * 2, `rgba(0,0,0,${a})`);
      g.drawImage(veil, 0, 0);
    }
    const tip = runner(x, y, s.moving, t);
    if (calm) return;
    g.globalCompositeOperation = 'lighter';
    const wob = Math.round(Math.sin(t / 110)) * 2;
    disc(g, tip.x, tip.y, 26 + wob, 'rgba(255,140,40,.07)'); disc(g, tip.x, tip.y, 14 + wob, 'rgba(255,170,70,.12)');
    g.globalCompositeOperation = 'source-over';
    if (Math.random() < (s.moving ? .7 : .25)) embers.push({ x: tip.x, y: tip.y, vx: (s.moving ? -dir * 1.1 : 0) + (Math.random() - .5) * .5, vy: -.5 - Math.random() * .6, a: 1 });
    if (s.arrive < .9) cheered = false;
    else if (s.arrive > .99 && !cheered) {                   // he made it: one burst of sparks over the roof
      cheered = true;
      for (let i = 0; i < 130; i++) { const a = Math.random() * Math.PI * 2, v = .6 + Math.random() * 2.4; embers.push({ x: s.tandon - cam + (i % 3 + 1) * TANDON / 4, y: GROUND - 128 - (i % 3 % 2) * 14, vx: Math.cos(a) * v, vy: Math.sin(a) * v - .6, a: 1.5, fall: .035, c: ['#8900e1', '#57068c', '#ffb238', '#ff7a2f', '#fff'][i % 5] }); }
    }
    for (let i = embers.length - 1; i >= 0; i--) {
      const e = embers[i]; e.x += e.vx; e.y += e.vy; e.vy += e.fall || 0; e.a -= e.fall ? .014 : .025;
      if (e.a <= 0) { embers.splice(i, 1); continue; }
      g.globalAlpha = Math.min(1, e.a); rect(e.c || `rgb(255,${Math.round(150 + e.a * 80)},80)`, e.x, e.y, 2, 2); g.globalAlpha = 1;
    }
  }

  resize();
  return { frame, resize, calm, width: () => W };
})();
