// Scenes, scrolling and "Wanna try?". Every number comes from data.js (build_data.py).
const D = window.SHOW, $ = id => document.getElementById(id);
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const ramp = (p, a, b) => clamp((p - a) / (b - a));
const ease = t => 1 - (1 - t) ** 3;
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const pct = (v, d = 1) => (100 * v).toFixed(d) + '%';
const money = v => '$' + v.toFixed(2);
const count = n => n.toLocaleString('en-US');

// ---------- sprites: 64 model numbers, '0' most negative, '4' about zero, '8' highest ----------
const TASTE = ['#46e3d2', '#2fb3b4', '#2f8296', '#41517f', '#4b2373', '#8f405f', '#cd623f', '#f78c2f', '#ffc44c'];
function drawSprite(canvas, digits) {
  canvas.width = canvas.height = 8; canvas.classList.add('pix');
  const g = canvas.getContext('2d');
  for (let i = 0; i < 64; i++) { g.fillStyle = TASTE[digits ? +digits[i] : 4]; g.fillRect(i % 8, i >> 3, 1, 1); }
  return canvas;
}

// ---------- sound: a few square waves, off until asked ----------
const Sound = {
  on: false, ctx: null,
  play(notes, step = .07) {
    if (!this.on) return;
    const c = this.ctx ||= new AudioContext();
    notes.forEach((f, i) => {
      const o = c.createOscillator(), v = c.createGain(), t = c.currentTime + i * step;
      o.type = 'square'; o.frequency.value = f;
      v.gain.setValueAtTime(.05, t); v.gain.exponentialRampToValueAtTime(.0008, t + step * 1.8);
      o.connect(v).connect(c.destination); o.start(t); o.stop(t + step * 2);
    });
  },
};
$('sound').onclick = e => {
  Sound.on = !Sound.on; e.target.setAttribute('aria-pressed', Sound.on);
  e.target.textContent = Sound.on ? 'Sound on' : 'Sound off'; Sound.play([523, 784]);
};

// ---------- scene: the backlog ----------
const shuffled = [...Array(100).keys()].map(i => [Math.abs(Math.sin(i * 78.233) * 43758.5453) % 1, i]).sort((a, b) => a[0] - b[0]).map(v => v[1]);
const place = []; shuffled.forEach((i, k) => place[i] = k);
const shelf = $('shelf'), sg = shelf.getContext('2d'); shelf.width = shelf.height = 138;
const offShare = Math.round(100 * D.unplayed / D.owned);
function drawShelf(n) {
  sg.clearRect(0, 0, 138, 138);
  const r = (c, x, y, w, h) => { sg.fillStyle = c; sg.fillRect(x, y, w, h); };
  const labels = ['#ffb238', '#46e3d2', '#ff7a8a', '#c98bf0', '#57068c'];
  for (let i = 0; i < 100; i++) {
    const off = place[i] < n, x = (i % 10) * 14, y = Math.floor(i / 10) * 14 + (off ? 1 : 0), edge = off ? '#380d57' : '#b892d3';
    r(off ? '#47146b' : '#f6effb', x, y, 11, 11); r(edge, x, y + 9, 11, 2); r(edge, x, y, 1, 2); r(edge, x + 10, y, 1, 2);
    r(off ? '#380d57' : labels[(i * 7 + (i / 10 | 0)) % 5], x + 2, y + 2, 7, 5);
  }
}
const XP = [['Left a positive review', 1], ['Played a lot, by both our measures', .7], ['Played a lot, by one measure', .4],
  ['Played a little', .15], ['Never opened it', 0], ['Left a negative review', 0]];
const xpRows = XP.map(([label, value]) => {
  const row = el('div', 'xp-row'), n = el('b'), bar = el('div', 'xp-bar'), cells = [...Array(20)].map(() => bar.appendChild(el('i')));
  row.append(el('span', '', label), n, bar); $('xp').append(row);
  return { value, n, cells };
});

// ---------- scene: the line ----------
const STOPS = { '01_load_sources': 'Load', '02_game_cleaning': 'Clean games', '03_user_cleaning': 'Clean players',
  '01_popularity_baselines': 'Baselines', '01_als': 'ALS', '02_als_cold_start': 'New-player test', '03_gem_boost': 'Discovery boost',
  '04_blend': 'Blend', '05_recommendations': 'Top 20 lists', '07_bundles': 'Bundles', '08_bundle_rules': 'Reasons' };
const total = D.stages.reduce((s, x) => s + x.seconds, 0);
const strip = $('strip'), rail = el('div', 'rail'), clock = el('div', 'clock');
rail.append(el('i')); strip.append(rail);
let passed = 0;
const stops = D.stages.map(s => {
  passed += s.seconds;
  const dot = el('div', 'stop'); dot.style.left = 100 * passed / total + '%';
  dot.append(el('span', '', STOPS[s.name.split('/')[1]])); strip.append(dot);
  return { at: passed / total, dot };
});
stops[0].dot.firstChild.style.translate = '-20px 0';
stops.at(-2).dot.style.marginLeft = '-44px';   // the last stage takes 7 seconds: keep the two stops apart
strip.append(clock);

// ---------- scene: taste sprites ----------
const hero = D.sprites[0], minus = s => s.replace('-', '−');
const cells = D.numbers.map(v => $('hero-sprite').appendChild(el('i', '', minus(v.toFixed(2)))));
const minis = [];
[0, 2, 4, 1, 3, 5].forEach(i => {
  const s = D.sprites[i], b = el('button', 'mini'), note = el('em'); b.type = 'button';
  b.append(drawSprite(el('canvas'), s.sprite), el('span', '', s.name), note); $('pairs').append(b);
  minis[i] = { b, note };
  b.onpointerenter = b.onfocus = () => compare(i);
});
$('pairs').onpointerleave = () => compare(null);
function compare(i) {
  minis.forEach((m, j) => {
    m.b.classList.toggle('picked', i === j);
    m.note.textContent = i === null ? (j % 2 ? `${D.sprites[j].match[j - 1].toFixed(2)} match` : '')
      : i === j ? 'This one' : minus(`${D.sprites[i].match[j].toFixed(2)} match`);
  });
}
compare(null);

// ---------- scene: co-op ----------
let touched = false;
const slider = $('played');
slider.oninput = () => { touched = true; trust(+slider.value); };
function trust(n) {
  const w = n / (n + 10);
  $('played-n').textContent = n;
  $('trust-you').style.width = pct(w); $('trust-all').style.width = pct(1 - w);
  $('trust-you-t').textContent = w ? `${pct(w, 0)} your taste` : '';
  $('trust-all-t').textContent = `${100 - Math.round(100 * w)}% what everyone plays`;
}
const svg = (w, h, title, body) => `<svg viewBox="0 0 ${w} ${h}" role="img"><title>${title}</title>${body}</svg>`;
function drawCold(p) {
  const X = i => 62 + i * 168, Y = v => 330 - v * 1080, rows = D.cold, last = rows.length - 1;
  const path = key => rows.map((d, i) => `${i ? 'L' : 'M'}${X(i)} ${Y(d[key])}`).join(' ');
  const dots = (key, color, dy) => rows.map((d, i) => `<g opacity="${ramp(p, .08 + i * .22, .16 + i * .22)}"><rect x="${X(i) - 9}" y="${Y(d[key]) - 9}" width="18" height="18" fill="${color}"/><text x="${X(i)}" y="${Y(d[key]) + dy}" text-anchor="middle">${pct(d[key])}</text></g>`).join('');
  const title = rows.map(d => `${d.known} known: taste alone ${pct(d.als)}, Blend ${pct(d.blend)}`).join('. ');
  $('cold').innerHTML = svg(740, 396, title, `<clipPath id="grow"><rect width="${62 + ramp(p, .08, .8) * 520}" height="400"/></clipPath>
    <g clip-path="url(#grow)" fill="none" stroke-width="5"><path d="${path('als')}" stroke="#d3b3ee"/><path d="${path('blend')}" stroke="#ffb238"/></g>
    ${dots('als', '#d3b3ee', 38)}${dots('blend', '#ffb238', -20)}
    <g opacity="${ramp(p, .74, .84)}"><text x="${X(last) + 46}" y="${Y(rows[last].blend) - 14}">Blend</text><text x="${X(last) + 46}" y="${Y(rows[last].als) + 22}">Taste alone</text></g>
    ${rows.map((d, i) => `<text class="dim" x="${X(i)}" y="388" text-anchor="middle">${d.known} game${d.known > 1 ? 's' : ''}</text>`).join('')}`);
}

// ---------- scene: high scores ----------
const crowd = $('crowd'), cg = crowd.getContext('2d'); crowd.width = 180; crowd.height = 64;
let crowdNow = -1, crowdGoal = 0, crowdTime = 0, picked = null, staged = 'Popular', shownScore = null;
function drawCrowd(n) {
  cg.clearRect(0, 0, 180, 64);
  for (let i = 0; i < 100; i++) {
    const hit = place[(i * 37) % 100] < n, x = (i % 20) * 9, y = Math.floor(i / 20) * 13 + (hit ? 0 : 2), c = hit ? '#ffb238' : '#7a42a3';
    const r = (f, a, b, w, h) => { cg.fillStyle = f; cg.fillRect(x + a, y + b, w, h); };
    r(hit ? '#ffe0bd' : '#9a6abf', 2, 0, 3, 3); r(c, 1, 3, 5, 4); r(c, 1, 7, 2, 3); r(c, 4, 7, 2, 3);
    if (hit) { r(c, 6, 1, 1, 3); r(c, 0, 1, 1, 3); }
  }
}
const SAY = {
  'Popular': 'Always suggesting the most popular games finds it for 27 players in every 100. That is the score to beat.',
  'Popular in your genre': 'Popular games from your favorite genre find it for 24 players in every 100. That is worse than plain popularity.',
  'ALS': 'Learning your taste finds it for 38 players in every 100. That is 40% more than popularity.',
  'ALS + discovery': 'Pushing lesser-known games up costs 2 points: it finds the game for 36 players in every 100.',
  'Blend': 'Blend finds it for 37 players in every 100. We gave up one point to light up more of the catalog.' };
const scoreRows = D.test.scores.map(s => {
  const li = el('li'), b = el('button'); b.type = 'button';
  b.append(el('span', '', s.model), el('small', '', `${(100 * s.low).toFixed(1)} to ${(100 * s.high).toFixed(1)}`), el('span', '', pct(s.hit)));
  b.onclick = () => { picked = picked === s.model ? null : s.model; showScore(picked || staged); Sound.play([440, 660]); };
  li.append(b); $('board').append(li);
  return { b, s };
});
function showScore(model) {
  if (model === shownScore) return;
  shownScore = model; $('crowd-say').textContent = SAY[model];
  scoreRows.forEach(({ b, s }) => { b.setAttribute('aria-pressed', s.model === model); if (s.model === model) crowdGoal = Math.round(100 * s.hit); });
}

// ---------- scene: lights on ----------
const cat = $('catalog'), kg = cat.getContext('2d');
let grid = null, litBefore = -1, darkStep = -1;
function sizeCatalog() {
  const box = cat.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1), n = D.catalog.games;
  if (!box.width) return;
  const w = cat.width = Math.round(box.width * dpr), h = cat.height = Math.round(box.height * dpr);
  let size = Math.floor(Math.sqrt(w * h / n));
  while (size > 2 && Math.floor(w / size) * Math.floor(h / size) < n) size--;
  const cols = Math.floor(w / size), noise = i => Math.abs(Math.sin(i * 12.9898) * 43758.5453) % 1;
  const at = i => [(i % cols) * size, Math.floor(i / cols) * size];
  // Which squares light up is random; the light spreads from the torch, bottom left.
  const ids = [...Array(n).keys()].sort((a, b) => noise(a + 1) - noise(b + 1));
  const reach = i => { const [x, y] = at(i); return Math.hypot(x, h - y) / w + noise(i + 7) * .25; };
  const { popular, als, blend } = D.catalog;
  const order = [[0, popular], [popular, als], [als, blend]].flatMap(([a, b]) => ids.slice(a, b).sort((i, j) => reach(i) - reach(j)));
  grid = { size, at, n, order, w, h }; litBefore = -1;
}
function drawCatalog(lit) {
  if (!grid || lit === litBefore) return;
  const { size, at, n, order, w, h } = grid, gap = Math.max(1, Math.round(size * .28)), s = size - gap;
  kg.clearRect(0, 0, w, h); kg.fillStyle = '#4a2269';
  for (let i = 0; i < n; i++) { const [x, y] = at(i); kg.fillRect(x, y, s, s); }
  kg.fillStyle = 'rgba(255,150,50,.26)';
  for (let k = 0; k < lit; k++) { const [x, y] = at(order[k]); kg.fillRect(x - gap * 2, y - gap * 2, s + gap * 4, s + gap * 4); }
  for (let k = 0; k < lit; k++) { const [x, y] = at(order[k]); kg.fillStyle = k < D.catalog.popular ? '#fff' : '#ffb238'; kg.fillRect(x - 1, y - 1, s + 2, s + 2); }
  litBefore = lit;
}
const DARK = [
  [n => `Popular picks light up ${n} games`, 'Recommend what everyone plays, and 98% of the store stays dark.'],
  [n => `Learning your taste lights up ${n}`, 'ALS reaches nine times as many games, because different players get different lists.'],
  [n => `Our torch lights up ${n}`, 'We lift less-played games with a discovery boost, then blend. That reaches 14 times as many games as popularity.']];

// ---------- loot ----------
function card(game, i) {
  const c = el('article', 'card ' + (game.famous ? 'famous' : 'gem')), art = el('div', 'art'), body = el('div', 'body');
  const img = new Image(); img.alt = ''; img.onerror = () => img.remove();
  img.src = `https://cdn.cloudflare.steamstatic.com/steam/apps/${game.id}/header.jpg`;
  art.append(drawSprite(el('canvas'), game.sprite), img);
  body.append(el('span', 'role', game.famous ? 'One you know' : 'Hidden gem'), el('b', '', game.name));
  // Lesser-known games picked by the popularity half of Blend carry a "most-played" reason; here that line would be wrong.
  if (game.why && (game.famous || !game.why.startsWith('One of the most-played'))) body.append(el('span', 'why', game.why));
  if (game.price != null) body.append(el('span', 'why', (game.year ? `${game.year}, ` : '') + money(game.price)));
  if (game.sprite) body.prepend(drawSprite(el('canvas', 'spr'), game.sprite));
  c.append(art, body); c.style.setProperty('--i', i);
  return c;
}
function drawChest(canvas, open) {
  canvas.width = 64; canvas.height = 58;
  const g = canvas.getContext('2d'), r = (c, x, y, w, h) => { g.fillStyle = c; g.fillRect(x, y, w, h); };
  const lid = Math.round(open * 15), thin = Math.round(open * 6), y = 30, ly = y - 12 - lid;
  if (open > .05) {
    g.globalAlpha = .15 * open; for (let k = 0; k < 5; k++) r('#ffb238', 14 - k * 3, y - 6 - k * 6, 36 + k * 6, 10 + k * 6);
    g.globalAlpha = 1; r('#1b0430', 7, y - lid + 4, 50, lid + 6); r('#ffd873', 10, y + 4 - Math.min(7, lid), 44, Math.min(7, lid));
  }
  r('#3d0466', 6, y + 4, 52, 24); r('#8900e1', 8, y + 6, 48, 20); r('#6500a8', 8, y + 15, 48, 2);
  r('#3d0466', 6, ly + 2, 52, 15 - thin); r('#a53ced', 8, ly, 48, 14 - thin); r('#c47df5', 10, ly, 44, 2);
  for (const x of [13, 47]) { r('#ffb238', x, ly, 4, 16 - thin); r('#ffb238', x, y + 4, 4, 24); }
  const ky = open > .5 ? y + 5 : y + 1; r('#ffd873', 28, ky, 8, 9); r('#2a0548', 31, ky + 3, 2, 4);
}
const priced = (list, price) => { const a = el('span'); a.append(el('s', '', money(list)), el('strong', '', money(price)), 'with a simulated 25% discount'); return a; };
const exCards = D.example.games.map((x, i) => $('example').appendChild(card(x, i)));
[[D.bundles.in_budget, 'of bundles fit the player’s own budget'], [D.bundles.together, 'contain games often played together, found with FP-Growth']]
  .forEach(([v, t]) => { const e = el('span'); e.append(el('strong', '', pct(v, 0)), t); $('example-price').append(e); });
$('example-price').prepend(priced(D.example.list, D.example.price));

// ---------- season ----------
function drawSeason(p) {
  const s = D.season.scores, title = s.map(m => `${m.model}: ${m.all.toFixed(1)}% of all hidden games, ${m.recent.toFixed(1)}% of newer ones`).join('. ');
  $('season-chart').innerHTML = svg(760, 350, title, s.map((m, i) => {
    const x = 18 + i * 188, k = ease(ramp(p, .05 + i * .12, .4 + i * .12));
    const bar = (v, dx, c) => { const h = v * k * 10.5; return `<rect x="${x + dx}" y="${300 - h}" width="72" height="${h}" fill="${c}"/><text x="${x + dx + 36}" y="${290 - h}" text-anchor="middle" opacity="${ramp(k, .9, 1)}">${v.toFixed(1)}%</text>`; };
    return bar(m.all, 0, '#d3b3ee') + bar(m.recent, 76, '#ffb238') + `<text x="${x + 74}" y="334" text-anchor="middle">${m.model}</text>`;
  }).join('') + '<path d="M0 300H760" stroke="#e2cff2" stroke-width="2"/>');
}

// ---------- what each scene draws, from its own progress p (0 to 1) ----------
const DRAW = {
  backlog(p) {
    const n = Math.round(ramp(p, .06, .36) * offShare); $('unplayed').textContent = n; drawShelf(n);
    xpRows.forEach((r, i) => {
      const v = r.value * ramp(p, .6 + i * .03, .78 + i * .03); r.n.textContent = v.toFixed(2);
      r.cells.forEach((c, j) => c.classList.toggle('on', j < Math.round(v * 20)));
    });
  },
  line(p) {
    const go = ramp(p, .42, .9), t = Math.round(go * total);
    strip.style.setProperty('--go', go);
    clock.replaceChildren(el('small', '', 'minutes on a 10-core Mac'), `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`);
    stops.forEach(s => s.dot.classList.toggle('on', go >= s.at - .0005));
  },
  sprites(p) {
    const k = ramp(p, .24, .48) * 1.07;
    cells.forEach((c, i) => { const on = (i % 8 + (i >> 3)) / 15 < k; c.style.background = on ? TASTE[+hero.sprite[i]] : ''; c.style.color = on ? 'transparent' : ''; });
    minis.forEach((m, j) => { const a = ease(ramp(p, .66 + j * .03, .78 + j * .03)); m.b.style.opacity = a; m.b.style.scale = .6 + .4 * a; });
  },
  coop(p) { if (!touched) { const n = Math.round(ramp(p, .22, .9) ** 1.6 * 45); slider.value = n; trust(n); } drawCold(ramp(p, .05, .85)); },
  scores(p) {
    const next = p < .38 ? 'Popular' : p < .75 ? 'ALS' : 'Blend';
    if (next !== staged) { staged = next; picked = null; Sound.play([330, 494]); }
    showScore(picked || staged);
  },
  dark(p) {
    const { popular, als, blend } = D.catalog, step = p < .34 ? 0 : p < .7 ? 1 : 2;
    const lit = Math.round(ramp(p, .02, .16) * popular + ramp(p, .34, .5) * (als - popular) + ramp(p, .7, .9) * (blend - als));
    drawCatalog(lit); $('dark-h').textContent = DARK[step][0](count(lit));
    if (step !== darkStep) { darkStep = step; $('dark-p').textContent = DARK[step][1]; }
  },
  loot(p) {
    drawChest($('chest'), ease(ramp(p, .18, .3)));
    exCards.forEach((c, i) => {
      const t = ramp(p, .24 + i * .07, .4 + i * .07);
      c.style.setProperty('--t', ease(t) + Math.sin(t * Math.PI) * .06); c.style.setProperty('--a', clamp(t * 4)); c.style.setProperty('--from', `${-14 - i * 17}vw`);
    });
  },
  season: drawSeason,
};
const scenes = [...document.querySelectorAll('.scene')].map(node => ({ node, id: node.id, name: node.dataset.name, len: +node.dataset.len,
  beats: node.dataset.beats.split(',').map(Number), parts: [...node.querySelectorAll('[data-in]')], top: 0, height: 0 }));
const scene = Object.fromEntries(scenes.map(s => [s.id, s]));

// ---------- scrolling ----------
const pace = () => World.width() * .42;   // world pixels the runner covers per screen of scrolling
const beatsAt = [];
let lastY = -1, lastMove = 0, current = null, gliding = null;
function layout() {
  World.resize();
  scenes.forEach(s => { s.node.style.height = s.node.classList.contains('flat') ? '' : s.len * innerHeight + 'px'; });
  scenes.forEach(s => { s.top = s.node.offsetTop; s.height = s.node.offsetHeight; });
  beatsAt.length = 0;
  scenes.forEach(s => { s.first = beatsAt.length; s.beats.forEach(b => beatsAt.push(Math.round(s.top + b * Math.max(0, s.height - innerHeight)))); });
  sizeCatalog(); lastY = -1;
}
scenes.forEach(s => {
  const b = el('button'); b.type = 'button'; b.setAttribute('aria-label', s.name); b.append(el('span', '', s.name));
  b.onclick = () => glide(beatsAt[s.first]); $('levels').append(b); s.pip = b;
});
function glide(to) {
  if (World.calm) return scrollTo(0, to);
  const from = scrollY, ms = clamp(Math.abs(to - from) / innerHeight * 750, 500, 2600), start = performance.now(), me = gliding = { to };
  const step = now => {
    if (gliding !== me) return;
    const k = clamp((now - start) / ms), e = k < .5 ? 2 * k * k : 1 - (2 - 2 * k) ** 2 / 2;
    scrollTo(0, from + (to - from) * e);
    if (k < 1) requestAnimationFrame(step); else gliding = null;
  };
  step(start);
}
for (const type of ['wheel', 'touchstart', 'pointerdown']) addEventListener(type, () => { gliding = null; }, { passive: true });
// Arrow keys, space and a clicker (Page Up/Down) step from one resting point to the next.
addEventListener('keydown', e => {
  if (e.target.matches('input[type=text]') || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.matches('input[type=range]') && e.key.startsWith('Arrow')) return;
  if (e.key === ' ' && e.target.matches('button, a')) return;
  const back = ['ArrowUp', 'ArrowLeft', 'PageUp'].includes(e.key) || (e.key === ' ' && e.shiftKey);
  const fwd = !back && ['ArrowDown', 'ArrowRight', 'PageDown', ' '].includes(e.key);
  if (!fwd && !back) return;
  e.preventDefault();
  const here = gliding?.to ?? scrollY, to = fwd ? beatsAt.find(y => y > here + 8) : beatsAt.findLast(y => y < here - 8);
  if (to != null) { glide(to); Sound.play([fwd ? 392 : 294]); }
});

function update(y, vh) {
  for (const s of scenes) {
    if (y + vh <= s.top || y >= s.top + s.height) continue;
    const p = clamp((y - s.top) / Math.max(1, s.height - vh));
    const arrive = s.id === 'start' ? 1 : ramp((s.top - y) / vh, .45, .06), leave = s.id === 'end' ? 1 : ramp((s.top + s.height - y - vh) / vh, -.4, -.06);
    s.node.firstElementChild.style.opacity = Math.min(arrive, leave);
    for (const e of s.parts) {
      const a = +e.dataset.in, z = e.dataset.out ? +e.dataset.out : 9;
      const show = Math.min(a ? ramp(p, a, a + .05) : 1, 1 - ramp(p, z, z + .05));
      e.style.setProperty('--show', show); e.style.setProperty('--vis', show > .01 ? 'visible' : 'hidden');
    }
    DRAW[s.id]?.(p);
  }
  const here = scenes.findLast(s => y + vh * .5 >= s.top) || scenes[0];
  if (here !== current) {
    current = here;
    scenes.forEach(s => { s === current ? s.pip.setAttribute('aria-current', 'step') : s.pip.removeAttribute('aria-current'); s.pip.classList.toggle('done', s.top < current.top); });
  }
  document.body.classList.toggle('day', y > scene.end.top - vh * .45);
}
// The stations of the R line he passes; the sign flips halfway between two scenes.
const RIDE = { line: '8 ST-NYU', sprites: 'PRINCE ST', coop: 'CANAL ST', scores: 'CITY HALL', dark: 'UNDER THE EAST RIVER', loot: 'COURT ST', try: 'JAY ST-METROTECH' };
function sign(y, vh) {
  const stops = Object.keys(RIDE), at = stops.findLast(id => y >= scene[id].top - vh * .5) || stops[0], next = stops[stops.indexOf(at) + 1];
  const since = at === stops[0] ? 1 : (y - scene[at].top + vh * .5) / (vh * .2), left = next ? (scene[next].top - vh * .5 - y) / (vh * .2) : 1;
  return { name: RIDE[at], open: clamp(Math.min(since, left)) };
}
const ease2 = k => k * k * (3 - 2 * k);
function tick(now) {
  const y = scrollY, vh = innerHeight, { line, dark, loot, season, end } = scene, mine = scene.try;
  if (y !== lastY) { if (lastY >= 0) lastMove = now; lastY = y; update(y, vh); }
  if (crowdNow !== crowdGoal && (World.calm || crowdNow < 0 || now - crowdTime > 45)) {
    crowdNow = World.calm || crowdNow < 0 ? crowdGoal : crowdNow + Math.sign(crowdGoal - crowdNow); crowdTime = now; drawCrowd(crowdNow);
  }
  World.frame({
    cam: y / vh * pace(), moving: now - lastMove < 130,
    jump: scenes.slice(1).map(s => (y - s.top + vh * .5) / (vh * .34)).find(k => k > 0 && k < 1) || 0,
    depth: ramp(y, line.top - vh * .9, line.top - vh * .05) * (1 - ramp(y, season.top - vh * .9, season.top - vh * .05)),
    day: ramp(y, season.top + season.height - vh * 1.12, end.top - vh * .1),
    dark: ramp(y, dark.top - vh * .7, dark.top) * (1 - ramp(y, loot.top - vh * .6, loot.top + vh * .1)),
    train: y > line.top - vh * .1 && y < line.top + line.height ? ramp(y, line.top - vh * .1, line.top + (line.height - vh) * .36)
      : y > mine.top - vh && y < mine.top - vh * .04 ? ramp(y, mine.top - vh, mine.top - vh * .04) : null,
    sign: sign(y, vh), bridge: (season.top + (season.height - vh) * .9) / vh * pace(), arrive: ease2(ramp(y, end.top - vh * .05, end.top + end.height - vh)),
    tandon: (end.top + end.height - vh) / vh * pace() + (World.width() - 134),
  }, now);
  requestAnimationFrame(tick);
}

// ---------- wanna try? ----------
const you = $('you'), note = $('try-note'), go = $('form').querySelector('.go');
const face = '4444444444488444444884444488884444888844444884444484484444844844';   // an empty player slot
const online = location.protocol.startsWith('http');
let busy = false, idle = 0;
const say = (text, bad) => { note.textContent = text; note.classList.toggle('bad', !!bad); };
const pause = ms => new Promise(r => setTimeout(r, World.calm ? 0 : ms));
const anyLevel = () => String(Math.floor(Math.random() * 9));
drawSprite(you, face);
setInterval(() => {   // the slot flickers now and then, and runs wild while it reads a library
  if (World.calm || document.hidden || (!busy && (current?.id !== 'try' || (idle = (idle + 1) % 9)))) return;
  drawSprite(you, [...face].map(c => Math.random() < (busy ? 1 : .12) ? anyLevel() : c).join(''));
}, 110);
if (online) fetch('/api/status').then(r => r.json()).then(s => { if (!s.ready) say(s.problem, true); }).catch(() => {});

$('form').onsubmit = async e => {
  e.preventDefault(); if (busy) return;
  const account = $('account').value.trim();
  if (!account) return say('Paste a Steam profile link first.', true);
  if (!online) return say('Start the page with serve.py to look up accounts. The test player works without it.', true);
  busy = go.disabled = true; say('Reading the library and drawing the sprite');
  try {
    const ask = fetch('/api/play', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ account }) });
    const [reply] = await Promise.all([ask, pause(1800)]), body = await reply.json();
    if (!reply.ok) throw new Error(body.error);
    $('account').value = ''; say(''); reveal(body, false);
  } catch (error) {
    const lost = error instanceof TypeError || error instanceof SyntaxError;
    say(lost ? 'The page lost its server. Start serve.py again, or use the test player.' : error.message, true);
    drawSprite(you, face); Sound.play([196, 147], .14);
  }
  busy = go.disabled = false;
};
$('test-player').onclick = async () => {
  if (busy) return;
  busy = true; say('Loading our made-up test player'); await pause(1400); busy = false; say(''); reveal(D.test_player, true);
};

const STYLE = { 'Best Match': ['Best match', 'Closest to what you already play.'], Explore: ['Explore', 'Lesser-known games, outside your usual genre when possible.'], Budget: ['Budget', 'More games for less money.'] };
async function reveal(me, test) {
  const box = $('result'); box.replaceChildren(); box.hidden = false; $('ask').hidden = true;
  const top = el('div', 'result-top'), text = el('div'), again = el('button', 'quiet', 'Try another player'), own = drawSprite(el('canvas', 'you'), null);
  again.type = 'button';
  text.append(el('h2', '', me.sprite ? (test ? 'Our test player’s taste' : 'This is your taste') : 'No sprite yet'), el('p', '', me.sprite
    ? `${test ? 'A made-up library of' : 'We read'} ${count(me.owned)} games, ${count(me.played)} of them played. These picks are ${pct(me.trust, 0)} ${test ? 'their' : 'your'} taste and ${100 - Math.round(100 * me.trust)}% what everyone plays.`
    : 'The model needs at least one played game it knows, so these bundles start with popular games.'));
  top.append(own, text, again);
  const picks = el('div', 'picks'), styles = el('div', 'pick-set'), prices = el('div', 'pick-set'), cards = el('div', 'cards'), receipt = el('div', 'receipt');
  cards.id = 'your-cards'; picks.append(styles, prices, receipt); box.append(top, picks, cards);
  again.onclick = () => { box.hidden = true; $('ask').hidden = false; drawSprite(you, face); relayout(); $('account').focus({ preventScroll: true }); };
  relayout();

  const chests = Object.keys(STYLE).map(k => {
    const b = el('button', 'pick'), c = el('canvas', 'pix'); b.type = 'button'; b.append(c, el('span', '', STYLE[k][0]));
    b.disabled = !me.bundles.some(x => x.style === k); drawChest(c, 0); b.onclick = () => open(k); styles.append(b);
    return { k, b, c };
  });
  function open(style) {
    chests.forEach(x => { x.b.setAttribute('aria-pressed', x.k === style); drawChest(x.c, x.k === style ? 1 : 0); });
    const list = me.bundles.filter(b => b.style === style).sort((a, b) => a.price - b.price);
    const buttons = list.map(b => { const p = el('button', 'pick'); p.type = 'button'; p.append(el('span', '', money(b.price)), el('small', '', `${b.games.length} games`)); p.onclick = () => show(b); return p; });
    prices.replaceChildren(...buttons);
    const show = b => {
      buttons.forEach((p, i) => p.setAttribute('aria-pressed', list[i] === b));
      cards.replaceChildren(...[...b.games].sort((x, y) => y.famous - x.famous).map(card));
      receipt.replaceChildren(priced(b.list, b.price), el('span', '', b.together || STYLE[style][1])); Sound.play([523, 659, 784, 1047]);
    };
    show(list[Math.min(1, list.length - 1)]); relayout();
  }
  const first = chests.find(c => !c.b.disabled);
  if (!first) { picks.remove(); receipt.remove(); cards.replaceWith(el('p', '', 'We could not build a full bundle for this library. Try another player.')); }
  if (me.sprite) for (let i = 0; i < 64; i += 2) { drawSprite(own, me.sprite.slice(0, i + 2).padEnd(64, '4')); if (i % 8 === 0) Sound.play([300 + i * 6]); await pause(16); }
  if (first) open(first.k);
}
function relayout() { layout(); if (current?.id === 'try') scrollTo(0, scene.try.top); }

// The app needs a few seconds after serve.py starts it: say so instead of opening an error page.
const appUp = () => fetch('/api/status').then(r => r.json()).then(s => s.app).catch(() => false);
$('full-app').onclick = async e => {
  if (!online) return;
  e.preventDefault(); const tab = open('', '_blank');   // opened now, or the browser blocks it as a pop-up
  if (tab) tab.document.body.textContent = 'Starting the app';
  for (let i = 0; i < 40; i++) {
    if (await appUp()) { $('app-note').textContent = ''; if (tab) tab.location = e.target.href; else location.href = e.target.href; return; }
    $('app-note').textContent = 'The app is starting. It opens by itself in a few seconds.'; await new Promise(r => setTimeout(r, 1000));
  }
  tab?.close(); $('app-note').textContent = 'The app did not start. Run it in a terminal: python -m streamlit run app/Home.py';
};

$('again').onclick = () => { touched = false; glide(0); };
let wait; addEventListener('resize', () => { clearTimeout(wait); wait = setTimeout(layout, 120); });
document.fonts.ready.then(() => { layout(); requestAnimationFrame(tick); });
