// Orthographic GPU city. One board per host, one tower per physical device.
// All geometry lives in the same world space (x, z, height). Draw order, labels
// and picking use the current camera, including during an inertial drag.
function createGpuCity(canvas, onSelect) {
  const c = canvas.getContext("2d");
  if (!c) return { update() {}, reset() {}, setMotion() {}, dispose() {} };
  const { min, max, abs, round, floor, sin, cos, sqrt, PI } = Math;
  const tau = 2 * PI;
  const clamp = (x, lo, hi) => max(lo, min(hi, x));
  const mono = 'ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';
  const cyan = "#5fdcff",
    mint = "#55ffc1",
    blue = "#579eff",
    purple = "#b88aff",
    orange = "#ff935c";
  const tape = canvas.parentElement?.querySelector("#tape");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let width, height, dpr, scale, cx, cy, sx, sz, sy, s, k, elev;
  let yaw, pitch, zoom, velocity, clock, drag, selected, hover;
  let boards = [],
    towers = [],
    hits = [],
    labels = [],
    field = 1;
  let frame,
    last,
    enabled = !reduced.matches,
    visible = true,
    disposed = false;

  const project = (x, z, h = 0) => [cx + scale * (x * k - z * s), cy + x * sx + z * sz - h * sy];
  const depth = (p) => p.x * s + p.z * k;
  const point = (p, h = 0) => project(p.x, p.z, h);

  function path(points) {
    c.beginPath();
    for (const [x, y] of points) c.lineTo(x, y);
  }
  function line(points, color, size = 1) {
    path(points);
    c.strokeStyle = color;
    c.lineWidth = size;
    c.stroke();
  }
  function poly(points, color, edge) {
    path(points);
    c.closePath();
    c.fillStyle = color;
    c.fill();
    if (edge) {
      c.strokeStyle = edge;
      c.lineWidth = 0.9;
      c.stroke();
    }
  }
  function gradient(x, y, u, v, ...colors) {
    const g = c.createLinearGradient(x, y, u, v);
    colors.forEach((color, i) => g.addColorStop(i / (colors.length - 1), color));
    return g;
  }
  function glow([x, y], color, r, opacity, aspect = 1) {
    if (r < 0.2) return;
    c.save();
    c.translate(x, y);
    c.scale(1, aspect);
    const g = c.createRadialGradient(0, 0, 0, 0, 0, r);
    g.addColorStop(0, color);
    g.addColorStop(0.36, color + "66");
    g.addColorStop(1, color + "00");
    c.globalAlpha = opacity;
    c.globalCompositeOperation = "lighter";
    c.fillStyle = g;
    c.fillRect(-r, -r, r * 2, r * 2);
    c.restore();
  }
  function dot([x, y], r, color) {
    c.fillStyle = color;
    c.beginPath();
    c.arc(x, y, r, 0, tau);
    c.fill();
  }
  function ring([x, y], r, color, weight = 1, from = 0, to = tau) {
    c.beginPath();
    c.ellipse(x, y, r, r * elev, 0, from, to);
    c.lineWidth = weight;
    c.strokeStyle = color;
    c.stroke();
  }
  function surface(p, w, d, h) {
    const l = p.x - w / 2,
      b = p.z - d / 2;
    return [project(l, b, h), project(l + w, b, h), project(l + w, b + d, h), project(l, b + d, h)];
  }
  function box(p, w, d, y, h, top, front, side, edge) {
    const roof = surface(p, w, d, y + h),
      base = surface(p, w, d, y);
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4;
      if (roof[i][0] > roof[j][0]) poly([roof[i], roof[j], base[j], base[i]], i % 2 ? side : front);
    }
    poly(roof, top, edge);
  }
  function layout(cards, metric) {
    const old = new Map(towers.map((t) => [t.data.key, t.h]));
    const grouped = new Map();
    for (const card of cards) {
      if (!grouped.has(card.host)) grouped.set(card.host, []);
      grouped.get(card.host).push(card);
    }
    towers = [];
    boards = [];
    let wide = 0,
      deep = 0;
    for (const [host, list] of grouped) {
      const cols = Math.ceil(sqrt(list.length)),
        rows = Math.ceil(list.length / cols);
      const w = cols * 2.02,
        d = rows * 2.02;
      boards.push({ host, list, cols, rows, w, d });
      wide = max(wide, w);
      deep = max(deep, d);
    }
    const n = boards.length,
      bands = max(1, Math.ceil(sqrt(n))),
      levels = Math.ceil(n / bands);
    const triangle = n === 3 && boards.every((b) => b.cols <= 2) && boards[2].rows === 1;
    const places = [
      [-2.53, 0.37],
      [2.26, -2.84],
      [2.14, 2.29],
    ];
    for (const [i, b] of boards.entries()) {
      const row = floor(i / bands);
      b.x = ((i % bands) - (min(n - row * bands, bands) - 1) / 2) * (wide + 0.83);
      b.z = (row - (levels - 1) / 2) * (deep + 0.88);
      if (triangle) [b.x, b.z] = places[i];
      b.color = [cyan, "#9988ff", "#52aaff"][i % 3];
      for (const [j, data] of b.list.entries()) {
        const row = floor(j / b.cols),
          col = j % b.cols;
        const x = b.x + 2.02 * (col + (row === 1 && b.list.length === 3 ? 1 : 0) - (b.cols - 1) / 2);
        const z = b.z + 2.02 * (row - (b.rows - 1) / 2);
        const value =
          metric === "memory"
            ? data.total > 0 && data.used != null
              ? (data.used / data.total) * 100
              : null
            : data[metric];
        const known = Number.isFinite(value);
        const target = 0.59 + (known ? clamp(value / 100, 0, 1) * 2.27 : 0);
        const color = data.idle
          ? mint
          : !known
            ? "#91a2bb"
            : data.temp >= 80
              ? orange
              : data.low
                ? cyan
                : data.util >= 68
                  ? purple
                  : blue;
        const reading = known ? round(value) + (metric === "temp" ? "°" : "%") : "—";
        towers.push({ data, x, z, reading, color, target, h: old.get(data.key) ?? target });
      }
    }
    field = Math.max(5, ...boards.map((b) => max(abs(b.x) + b.w / 2, abs(b.z) + b.d / 2)));
  }

  function camera() {
    const angle = yaw + sin(clock * 0.26) * 0.047;
    k = cos(angle);
    s = sin(angle);
    elev = sin(pitch);
    cx = cy = 0;
    scale = 1;
    sy = cos(pitch);
    sx = s * elev;
    sz = k * elev;
    let left = Infinity,
      right = -Infinity,
      top = Infinity,
      bottom = -Infinity;
    for (const b of boards)
      for (const [x, y] of surface(b, b.w, b.d, 0)) {
        left = min(left, x);
        right = max(right, x);
        bottom = max(bottom, y);
      }
    for (const t of towers) top = min(top, point(t, 3.9)[1]);
    cx = 0.5 * width;
    cy = 0.56 * height;
    scale = min(width, height) / 10;
    if (boards.length) {
      const margin = tape && !tape.hidden ? 66 : width < 520 ? 54 : 47;
      scale = min((width * 0.94) / (right - left), max(10, height - margin * 2) / (bottom - top)) * zoom;
      cx -= (left + right) * 0.5 * scale;
      cy = height * 0.5 + 8 - (top + bottom) * 0.5 * scale;
    }
    sx *= scale;
    sz *= scale;
    sy *= scale;
  }
  function ground() {
    c.fillStyle = gradient(0, 0, 0, height, "#050a15", "#0e233d", "#050b15");
    c.fillRect(0, 0, width, height);
    glow([cx, cy], "#1a67a5", 0.54 * width, 0.21, 0.55);
    const span = (width + height / elev) / scale,
      spacing = max(0.5, Math.pow(2, round(Math.log2(36 / scale))));
    const limit = min(70, Math.ceil(span / spacing));
    for (let i = -limit; i <= limit; i++) {
      const x = i * spacing;
      const color = i % 4 ? "#6aa8dc13" : "#6cc0ff21";
      line([project(-span, x), project(span, x)], color, 0.76);
      line([project(x, -span), project(x, span)], color, 0.76);
    }
    // Etched traces, filled vias and tiny surface-mount components.
    let seed = 42102;
    const rand = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
    const range = field + 5;
    for (let i = 0; i < 250; i++) {
      const x = round((rand() - 0.5) * range * 4) / 2,
        z = round((rand() - 0.5) * range * 4) / 2;
      const a = rand() * 2,
        b = rand() - 0.5;
      const pt = project(x, z);
      if (pt[0] < -50 || pt[0] > width + 50 || pt[1] < -30 || pt[1] > height + 30) continue;
      if (i % 3 === 0) {
        box({ x, z }, a * 0.26 + 0.1, 0.17, 0.002, 0.054, "#19344b", "#081422", "#060d18", "#31516b55");
      } else {
        const color = i % 2 ? cyan : blue;
        const u = project(x + a, z),
          v = project(x + a + abs(b), z + b);
        line([pt, u, v], color + (i % 9 ? "35" : "8a"), 0.75);
        dot(v, 1, color + "73");
        if (i % 5 === 0) {
          const t = (clock * 0.32 + i * 0.717) % 1;
          const tip = project(x + a * t, z);
          glow(tip, color, 8, 0.66);
          dot(tip, 1.15, "#c3f8ff");
        }
      }
    }
    backplane();
    const shade = c.createRadialGradient(cx, cy, 0, cx, cy, max(width, height) * 0.65);
    shade.addColorStop(0.33, "#02071300");
    shade.addColorStop(1, "#010510ee");
    c.fillStyle = shade;
    c.fillRect(0, 0, width, height);
  }
  // The backplane uses the same axes and elevation as the host sockets.
  function backplane() {
    const lanes = [cyan, blue, purple];
    for (let i = -3; i <= 3; i++) {
      const color = lanes[(i + 4) % 3];
      for (let j = -1; j <= 1; j++) {
        const x = i * 3.75 + 0.12 * j,
          z = i * 3.08 + 0.07 * j;
        const run = [project(x, -11), project(x, z - 1), project(x + 1, z), project(x + 12, z)];
        line(run, color + "17", 3.2);
        line(run, color + "52", 0.78);
        if (j !== 0) continue;
        const phase = (clock * 1.1 + i * 7 + 30) % 12;
        const start = project(x, -11 + phase),
          end = project(x, -10.17 + phase);
        line([start, end], gradient(...start, ...end, color + "00", color), 1.5);
        glow(end, color, 12, 0.75);
        dot(end, 1.2, "#ffffff");
      }
    }
    // Peripheral components are low enough to keep GPU towers unambiguous.
    c.save();
    c.globalAlpha = 0.55;
    for (let i = -7; i <= 7; i++)
      for (let j = -7; j <= 7; j++) {
        const x = i * 1.3,
          z = j * 1.3;
        const [u, v] = project(x, z);
        if (max(abs(x), abs(z)) < field - 0.33 || u < -40 || u > width + 40 || v < 0 || v > height + 55) continue;
        const id = abs(i * 43 + j * 71 + i * j * 53);
        if (id % 5 < 2) continue;
        const h = 0.07 + 0.03 * (id % 10);
        const bars = (id % 4) + 1;
        box({ x, z }, 0.91, 0.71, 0, 0.11, "#182842", "#070f1c", "#08121f", "#263c58");
        for (let n = 0; n < bars; n++) {
          const slot = { x: x + ((n + 0.5) / bars - 0.5) * 0.79, z };
          box(slot, 0.66 / bars, 0.57, 0.11, h * (1 - n * 0.14), "#24394e", "#102238", "#091a30", "#3046669c");
        }
        if (id % 3 === 1)
          line([project(x - 0.38, z + 0.37, 0.06), project(x + 0.34, z + 0.37, 0.06)], lanes[id % 3] + "ae", 1.3);
      }
    c.restore();
  }

  function terrain(b) {
    const { x, z, w, d, color } = b;
    const center = point(b);
    glow(center, color, w * scale * 0.86, 0.31, elev);
    poly(surface(b, w + 0.44, d + 0.44, -0.16), "#040810cb", "#406c965c");
    poly(surface(b, w + 0.3, d + 0.3, -0.12), "#01050a", "#02040d");
    box(b, w + 0.15, d + 0.15, -0.1, 0.17, "#111d34", "#070a14", "#070b12", color + "40");
    box(b, w - 0.04, d - 0.04, 0.07, 0.07, "#0b1729", color + "84", color + "53", color);
    box(b, w, d, 0.14, 0.095, "#0d2136", "#152a41", "#0e1c2c", color + "9a");
    const upper = surface(b, w - 0.22, d - 0.22, 0.24);
    poly(upper, "#0e1c2d", color + "67");
    const plates = surface(b, w, d, 0.22);
    for (let i = 0; i < 4; i++) {
      const a = plates[i],
        u = plates[(i + 1) % 4];
      if (a[0] <= u[0]) continue;
      const n = round((i % 2 ? d : w) * 7);
      for (let j = 0; j < n; j++) {
        const t = (j + 0.5) / n,
          x = a[0] + (u[0] - a[0]) * t,
          y = a[1] + (u[1] - a[1]) * t;
        line(
          [
            [x, y],
            [x, y + 0.078 * sy],
          ],
          j % 6 === 0 ? color : "#507297",
          1.2,
        );
      }
    }
    for (let i = 1; i < b.cols; i++) {
      const q = x + i * 2.02 - w / 2;
      for (let j = -1; j <= 1; j++)
        line(
          [project(q + j * 0.04, z - d * 0.43, 0.24), project(q + j * 0.04, z + d * 0.43, 0.24)],
          color + "46",
          0.85,
        );
    }
    for (let i = 1; i < b.rows; i++) {
      const q = z + i * 2.02 - d / 2;
      for (let j = -1; j <= 1; j++)
        line(
          [project(x - w * 0.43, q + j * 0.04, 0.24), project(x + w * 0.43, q + j * 0.04, 0.24)],
          color + "46",
          0.85,
        );
    }
    for (let i = 0; i < 4; i++) {
      const a = upper[i],
        b = upper[(i + 1) % 4];
      for (let j = 0; j < 7; j++) {
        const t = 0.011 + j * 0.016;
        line(
          [
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t],
            [a[0] + (b[0] - a[0]) * (t + 0.008), a[1] + (b[1] - a[1]) * (t + 0.008)],
          ],
          color,
          0.98,
        );
      }
      dot(a, 1.75, color);
      const t = (clock * 0.27 + i * 0.19) % 1;
      const tip = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      glow(tip, color, 10, 0.7);
      dot(tip, 1.5, "#ffffff");
    }
    if (b.list.length === 3) {
      const radio = { x: x - 1.01, z: z + 1.01 };
      box(radio, 1.36, 1.36, 0.24, 0.1, "#162944", "#081625", "#0b1f31", color + "50");
      for (let i = 0; i < 3; i++) ring(point(radio, 0.36), scale * (0.32 + i * 0.125), color + "55");
      for (let i = 0; i < 4; i++) {
        const a = clock * 0.52 + (i * PI) / 2;
        ring(point(radio, 0.36), scale * 0.44, color, 1.5, a, a + 0.72);
      }
      glow(point(radio, 0.38), color, scale * 0.58, 0.52);
    }
  }
  function base(t, active) {
    const { color } = t;
    const p = point(t, 0.245);
    const radius = scale * 0.93;
    poly(surface({ x: t.x + 0.21, z: t.z - 0.23 }, 1.38, 1.32, 0.24), "#020713ab");
    glow(p, color, radius * 1.55, active ? 0.73 : 0.39, elev);
    ring(p, radius * 0.92, color + "48");
    for (let i = 0; i < 4; i++) {
      const a = (i * PI) / 2 + clock * (active ? 0.86 : 0.14);
      ring(p, radius, color + (active ? "ff" : "99"), active ? 2 : 1, a, a + (active ? 1.18 : 0.49));
    }
    box(t, 1.26, 1.26, 0.245, 0.095, "#182f48", "#122337", "#080d19", color + "95");
    box(t, 1.06, 1.06, 0.34, 0.07, "#060c16", color, color + "92");
    box(t, 1.13, 1.13, 0.41, 0.15, "#26394d", "#08121e", "#0e1724", "#8296b360");
    glow(point(t, 0.39), color, scale * 0.97, 0.32, elev);
    for (const sign of [-1, 1]) {
      for (let i = 0; i < 4; i++) {
        const led = project(t.x + sign * 0.657, t.z + (i - 1.5) * 0.084, 0.26);
        dot(led, max(0.7, scale * 0.013), color);
      }
    }
  }

  // Project the rack detail onto each visible facade in local coordinates.
  function facade(t, x, y, dx, dy, side, active) {
    const { h, color, data } = t;
    c.save();
    c.transform(dx, dy, 0, sy, x, y);
    c.fillStyle = gradient(0, 0, 1, 0, "#172f47", "#0d1c30", "#20324d", "#0a1627");
    c.fillRect(0, 0, 1, h);
    c.fillStyle = gradient(0, 0, 0, h, color + "7a", color + "11", "#0106119a", color + "2d");
    c.fillRect(0, 0, 1, h);
    c.fillStyle = "#030914c7";
    c.fillRect(0.085, 0.04, 0.825, h - 0.08);
    if (scale > 20) {
      const rows = max(2, floor(h / 0.127)),
        height = h / rows;
      for (let i = 0; i < rows; i++) {
        const y = i * height + 0.028;
        c.fillStyle = "#22374a";
        c.fillRect(0.122, y, 0.691, 0.064);
        c.fillStyle = "#90c7ef5b";
        c.fillRect(0.122, y, 0.691, 0.01);
        const v = sin(i * 44.1 + data.index * 22.7 + (side ? 19 : 11));
        c.fillStyle = color + (v < -0.66 ? "44" : v < 0.1 ? "99" : "ed");
        if (side) {
          for (let k = 0; k < 5; k++) {
            if (sin(i * 7.73 + k * 83 + data.index) > 0.1) c.fillRect(0.14 + 0.11 * k, y + 0.008, 0.072, 0.046);
          }
        } else {
          c.fillRect(0.14, y + 0.018, 0.32 + 0.25 * v, 0.028);
          c.fillStyle = "#5592ba5e";
          c.fillRect(0.12, y + 0.078, 0.69, 0.007);
        }
        c.fillRect(0.73, y + 0.021, 0.045, 0.026);
        if (v > 0.21) {
          c.fillStyle = "#fff8e6";
          c.fillRect(0.647, y + 0.021, 0.035, 0.022);
        }
      }
    }
    c.fillStyle = color + "88";
    c.fillRect(0.027, 0, 0.018, h);
    c.fillStyle = color;
    c.fillRect(0.93, 0, 0.029, h);
    c.fillStyle = gradient(0, 0, 0.9, 0.2, color + "03", "#ffffff29", color + "09", "#ffffff03");
    c.fillRect(0, 0, 1, h);
    c.fillStyle = color + "b1";
    c.fillRect(0.86, ((clock * 0.38 + t.x + 12) % 1) * h * 0.75, 0.016, h * 0.23);
    if (side) {
      c.fillStyle = "#00061e3f";
      c.fillRect(0, 0, 1, h);
    }
    const pulse = (clock * 0.49 + 0.26 * data.index) % 1;
    c.fillStyle = gradient(0, 0, 0, h, color + "a0", color + "06", color + "84");
    c.fillRect(0.87, 0, 0.037, h);
    c.fillStyle = gradient(0, pulse * h, 0, pulse * h + 0.42, color + "00", color + "80", color + "00");
    c.fillRect(0.08, 0, 0.8, h);
    c.fillStyle = color;
    c.fillRect(0.024, 0.018, 0.94, 0.022);
    c.fillStyle = active ? "#efffff" : color;
    c.fillRect(0.96, 0, 0.014, h);
    c.restore();
  }
  function tower(t, active) {
    const { h, color, x, z, data } = t;
    const top = h + 0.56,
      corner = surface(t, 0.87, 0.87, top);
    const roof = point(t, top + 0.18);
    for (let i = 0; i < 4; i++) {
      const a = corner[i],
        b = corner[(i + 1) % 4];
      if (a[0] - b[0] > 0.05) facade(t, b[0], b[1], a[0] - b[0], a[1] - b[1], i % 2, active);
    }
    box(t, 0.93, 0.93, top, 0.085, "#192c43", "#203249", "#101e30", color + "70");
    box(t, 0.87, 0.87, top + 0.085, 0.045, "#0b1c32", color, color + "aa", color);
    box(t, 0.75, 0.75, top + 0.13, 0.05, "#19374a", "#10213a", "#142a39", "#8ed8ff77");
    glow(roof, color, scale * (active ? 1.23 : 0.92), active ? 0.61 : 0.37);
    glow(roof, color, scale * 0.79, 0.35, 0.33);
    ring(roof, scale * 0.285, color, 1.3);
    ring(roof, scale * 0.22, color + "80");
    for (let i = 0; i < 5; i++) {
      const a = clock * 0.98 + (i * tau) / 5;
      ring(roof, scale * 0.173, color, scale * 0.054, a, a + 0.69);
    }
    dot(roof, scale * 0.049, "#eafeff");
    for (let i = 0; i < 4; i++) {
      const p = corner[i],
        q = corner[(i + 1) % 4];
      if (p[0] <= q[0]) continue;
      const a = [p[0] - 0.034 * (p[0] - q[0]), p[1] - 0.034 * (p[1] - q[1])];
      const b = [a[0], a[1] + h * sy];
      const stroke = gradient(...a, ...b, color + "c7", color + "33", color + "a0");
      line([a, b], stroke, 1.65);
      line([a, b], color + "25", 6.4);
      const foot = [a[0], a[1] + h * sy * ((0.46 * clock + data.index * 0.19) % 1)];
      glow(foot, color, scale * 0.25, 0.45, 1.3);
    }
    const mast = project(x - 0.27, z - 0.27, top + 0.16);
    const tip = project(x - 0.27, z - 0.27, top + 0.42);
    line([mast, tip], "#a9cced", 1);
    glow(tip, color, 11, 0.87);
    dot(tip, 1.56, "#ffffff");
    if (active || data.idle) {
      const dt = (clock * 0.64) % 1;
      ring(
        point(t, top + 0.21 + dt * 0.54),
        scale * (0.47 + 0.34 * dt),
        color +
          Math.round(195 * (1 - dt))
            .toString(16)
            .padStart(2, "0"),
        1.45,
      );
    }
    if (active) {
      const beam = gradient(0, roof[1], 0, roof[1] - 2 * scale, color + "55", color + "09", color + "00");
      const w = 0.34 * scale;
      poly(
        [
          [roof[0] - w, roof[1]],
          [roof[0] + w, roof[1]],
          [roof[0] + w * 2, roof[1] - 2 * scale],
          [roof[0] - w * 2, roof[1] - 2 * scale],
        ],
        beam,
      );
      for (let i = 0; i < 17; i++) {
        const x = roof[0] + sin(i * 311) * w;
        const y = roof[1] - scale * 1.44 * ((clock * 0.52 + i * 0.13) % 1);
        dot([x, y], 1, color + "aa");
      }
      for (let i = 0; i < 3; i++) {
        const a = clock * 1.4 + (i * tau) / 3;
        ring(roof, scale * 0.69, "#dbfaff", 1.9, a, a + 1.46);
      }
    }
    hits.push({
      x: roof[0],
      y: roof[1],
      w: scale * 0.55 * (abs(s) + abs(k)),
      bottom: point(t, 0.24)[1],
      key: data.key,
    });
  }
  function badges() {
    labels = [];
    const compact = width < 570 || towers.length > 14;
    const font = compact ? 10 : 12;
    function place(anchor, text, color, key, active, host = false) {
      c.font = (active ? "700 " : "600 ") + (font + (active ? 1 : 0)) + "px " + mono;
      const tw = c.measureText(text).width;
      const w = min(tw + 16, width * 0.36),
        h = font + (active ? 11 : 8);
      const y0 = anchor[1] + (host ? h * 0.62 : -h * 0.56);
      const x0 = anchor[0];
      if (x0 < -10 || x0 > width + 10 || y0 < -25 || y0 > height + 25) return;
      for (const [dx, dy] of [
        [0, 0],
        [0, -1],
        [-0.8, 0],
        [0.8, 0],
        [0, 1],
        [-1, -1],
        [1, -1],
      ]) {
        const x = clamp(x0 + w * dx, w / 2 + 3, width - w / 2 - 3);
        const hud = x - w / 2 < 284 || x + w / 2 > width - 219;
        const foot = tape && !tape.hidden ? 57 : hud ? 46 : 3;
        const y = clamp(y0 + h * dy * 1.22, h / 2 + (hud ? 60 : 3), height - h / 2 - foot);
        if (labels.some((p) => abs(p.x - x) < (p.w + w) * 0.5 + 4 && abs(p.y - y) < (p.h + h) * 0.5 + 2)) continue;
        labels.push({ x, y, w, h, key });
        if (abs(x - x0) > 5 || abs(y - y0) > 5) line([anchor, [x, y]], color + "bd", 1.05);
        if (active) glow([x, y], color, w * 0.94, 0.26, 0.55);
        c.fillStyle = active ? "#e8f6ff" : host ? "#0b1a29f7" : "#050e1ef5";
        c.beginPath();
        c.roundRect(x - w * 0.5, y - h * 0.5, w, h, 5);
        c.fill();
        c.lineWidth = 1;
        c.strokeStyle = active ? "#ffffff" : color + (host ? "89" : "8b");
        c.stroke();
        c.textAlign = "center";
        c.textBaseline = "middle";
        c.fillStyle = active ? "#082336" : host ? "#e5f4ff" : color;
        if (!host && text.includes("  ")) {
          const [id, value] = text.split("  "),
            left = x - w * 0.5;
          const a = c.measureText(id).width;
          c.fillText(id, left + 8 + a * 0.5, y + 0.6);
          line(
            [
              [left + 15 + a, y - h * 0.29],
              [left + 15 + a, y + h * 0.29],
            ],
            active ? "#08233655" : color + "80",
          );
          c.fillStyle = active ? "#082336" : "#f0faff";
          c.fillText(value, x + w * 0.5 - 8 - c.measureText(value).width * 0.5, y + 0.6);
        } else c.fillText(text, x, y + 0.7, w - 9);
        break;
      }
    }
    const score = (t) => (t.data.key === selected ? 8 : t.data.key === hover ? 6 : t.data.idle ? 4 : 0);
    for (const t of [...towers].sort((a, b) => score(b) - score(a))) {
      const { data, color, reading } = t,
        active = data.key === selected || data.key === hover;
      if (towers.length > 32 && !active && !data.idle) continue;
      const name = String(data.index ?? "—").padStart(2, "0");
      const title = data.idle ? name + " 空闲" : name;
      const text = compact && (!active || data.idle) ? title : title + "  " + reading;
      place(point(t, t.h + 1.13), text, color, data.key, active);
    }
    for (const b of boards) {
      const lead = surface(b, b.w, b.d, 0).sort((a, b) => b[1] - a[1])[0];
      const label = String(b.host ?? "—");
      const host = label.length > 20 ? label.slice(0, 9) + "…" + label.slice(-8) : label;
      place(lead, host, b.color, null, false, true);
    }
  }
  function paint() {
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    camera();
    ground();
    hits = [];
    labels = [];
    if (!towers.length) return;
    const active = (t) => t.data.key === selected || t.data.key === hover;
    for (const b of [...boards].sort((a, b) => depth(a) - depth(b))) terrain(b);
    const sorted = [...towers].sort((a, b) => depth(a) - depth(b));
    // At group scale the fan blades are subpixel. Keep a simple silhouette
    // and the same selection target while avoiding thousands of draw calls.
    const distant = scale < 18 || towers.length > 72;
    if (!distant) for (const t of sorted) base(t, active(t));
    for (const t of sorted) {
      if (!distant || active(t)) {
        if (distant) base(t, true);
        tower(t, active(t));
      } else {
        const roof = point(t, t.h + 0.74);
        box(t, 0.94, 0.94, 0.24, t.h + 0.5, t.color, t.color + "8c", t.color + "52");
        hits.push({
          x: roof[0],
          y: roof[1],
          w: scale * 0.5 * (abs(s) + abs(k)),
          bottom: point(t, 0.24)[1],
          key: t.data.key,
        });
      }
    }
    badges();
  }
  function request() {
    if (!disposed && !document.hidden && visible && !frame && width > 0 && height > 0)
      frame = requestAnimationFrame(draw);
  }
  function draw(time) {
    frame = 0;
    if (disposed || !visible || document.hidden || !width || !height) return;
    if (enabled && !drag && last && time - last < 29) {
      request();
      return;
    }
    const dt = min(0.065, (time - (last || time)) / 1000);
    last = time;
    if (enabled) {
      clock += dt;
      if (!drag) {
        yaw += velocity * dt;
        velocity *= Math.exp(-4.8 * dt);
      }
      for (const t of towers) t.h += (t.target - t.h) * (1 - Math.exp(-dt * 6));
    } else for (const t of towers) t.h = t.target;
    paint();
    if (enabled && towers.length) request();
  }
  function resize() {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    dpr = min(2, devicePixelRatio || 1);
    canvas.width = round(width * dpr);
    canvas.height = round(height * dpr);
    request();
  }
  function identify(event) {
    const r = canvas.getBoundingClientRect(),
      x = event.clientX - r.left,
      y = event.clientY - r.top;
    for (const p of labels) if (p.key && abs(x - p.x) < p.w * 0.5 && abs(y - p.y) < p.h * 0.5) return p.key;
    for (let i = hits.length - 1; i >= 0; --i) {
      const p = hits[i];
      if (abs(x - p.x) < p.w && y > p.y - p.w * elev && y < p.bottom + p.w * elev) return p.key;
    }
    return null;
  }
  function reset() {
    yaw = 0.43;
    pitch = 0.545;
    zoom = 1;
    clock = 0;
    velocity = 0;
    hover = null;
    request();
  }
  const abort = new AbortController();
  const listen = (target, name, fn) => target.addEventListener(name, fn, { signal: abort.signal });
  const ro = new ResizeObserver(resize);
  const io = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    request();
  });
  const savedCursor = canvas.style.cursor;
  canvas.style.cursor = "grab";
  listen(canvas, "pointerdown", (e) => {
    if (drag || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    velocity = 0;
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, t: e.timeStamp, moved: false, key: identify(e) };
    canvas.style.cursor = "grabbing";
  });
  listen(canvas, "pointermove", (e) => {
    if (!drag) {
      const key = identify(e);
      if (hover !== key) {
        hover = key;
        canvas.style.cursor = key ? "pointer" : "grab";
        request();
      }
      return;
    }
    if (e.pointerId !== drag.id || !width || !height) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = true;
    const turn = (dx * 4.8) / width;
    yaw += turn;
    pitch = clamp(pitch + (dy * 1.4) / height, 0.26, 1.21);
    velocity = clamp((turn * 1000) / max(12, e.timeStamp - drag.t), -2.9, 2.9);
    drag.x = e.clientX;
    drag.y = e.clientY;
    drag.t = e.timeStamp;
    hover = null;
    request();
  });
  function release(e) {
    if (drag?.id !== e.pointerId) return;
    const chosen = !drag.moved && e.type === "pointerup" ? drag.key : null;
    if (!enabled || e.timeStamp - drag.t > 90) velocity = 0;
    drag = null;
    canvas.style.cursor = "grab";
    if (chosen != null && towers.some((t) => t.data.key === chosen)) onSelect(chosen);
    request();
  }
  for (const name of ["pointerup", "lostpointercapture", "pointercancel"]) listen(canvas, name, release);
  listen(canvas, "pointerleave", () => {
    hover = null;
    request();
  });
  listen(canvas, "wheel", (e) => {
    if (e.ctrlKey || e.metaKey || !towers.length) return;
    e.preventDefault();
    zoom = clamp(zoom * Math.exp(-e.deltaY * 0.0014), 0.63, 2.2);
    request();
  });
  listen(canvas, "dblclick", reset);
  listen(reduced, "change", () => {
    if (reduced.matches) enabled = false;
    request();
  });
  listen(document, "visibilitychange", () => {
    last = 0;
    request();
  });
  ro.observe(canvas);
  io.observe(canvas);
  reset();
  resize();
  return {
    update(cards, key, metric = "util") {
      selected = key;
      layout(cards, metric);
      request();
    },
    reset,
    setMotion(on) {
      enabled = !!on;
      velocity = 0;
      request();
    },
    dispose() {
      disposed = true;
      abort.abort();
      cancelAnimationFrame(frame);
      ro.disconnect();
      io.disconnect();
      canvas.style.cursor = savedCursor;
    },
  };
}
