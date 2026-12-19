// The public and file: copies are self-contained simulations. Only the
// per-run URL produced by studio.py is allowed to poll its own loopback origin.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const local =
    location.protocol === "http:" &&
    location.hostname === "127.0.0.1" &&
    /^\/[A-Za-z0-9_-]{43}\/(?:index\.html)?$/.test(location.pathname);
  const prefers = matchMedia("(prefers-reduced-motion: reduce)");
  const pressed = (button, value) => button.setAttribute("aria-pressed", String(!!value));
  const valid = Number.isFinite;
  const fmt = (x, unit = "", places = 0) => (valid(x) ? x.toFixed(places) + unit : "—");
  const pct = (x) => fmt(x, "%");
  const gib = (x) => (valid(x) ? fmt(x / 1024, "", 1) : "—");
  const number = (i) => String(i).padStart(2, "0");
  const color = (g) =>
    g.idle
      ? "var(--mint)"
      : g.temp >= 80
        ? "var(--orange)"
        : g.low
          ? "var(--cyan)"
          : g.util >= 68
            ? "var(--purple)"
            : "#579eff";
  const label = (g) =>
    g.idle
      ? "空闲"
      : g.temp >= 80
        ? "高温"
        : g.low
          ? "低载"
          : !valid(g.used) || !valid(g.util)
            ? "缺读数"
            : g.util >= 68
              ? "高负载"
              : "在用";
  const free = (g) =>
    !g.total
      ? null
      : valid(g.free) && g.free <= g.total
        ? g.free
        : valid(g.used)
          ? Math.max(0, g.total - g.used)
          : null;
  const byMem = (a, b) => (b.memory ?? -1) - (a.memory ?? -1);
  const stateText = { online: "在线", stale: "已过期", pending: "等待中", offline: "离线" };
  let data = null,
    selected = null,
    host = null,
    onlyIdle = false,
    metric = "util",
    tab = "gpu",
    owner = null;
  let stopped = false,
    frozen = false,
    timer = 0,
    busy = false,
    cycle = 0,
    disconnected = false;
  const city = createGpuCity($("city"), selectCard);
  $("project").hidden = local;
  $("full").hidden = !document.fullscreenEnabled;
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }
  function line(cls, ...children) {
    const node = element("div", cls);
    node.append(...children);
    return node;
  }
  function button(cls, action, ...children) {
    const node = element("button", cls);
    node.onclick = action;
    node.append(...children);
    return node;
  }
  const muted = (s) => element("span", "muted", s);
  const strong = (s) => element("strong", "", s);
  const span = (s) => element("span", "", s);
  function track(value, tone) {
    const fill = element("i");
    fill.style.width = (valid(value) ? Math.max(0, Math.min(value, 100)) : 0) + "%";
    const el = line("track", fill);
    el.style.setProperty("--tone", tone);
    return el;
  }
  function synthetic(step) {
    const wave = (t, p) => (1 + Math.sin(t * 0.46 + p)) / 2;
    const nodes = [
      ["RTX 4090", 24564, 4],
      ["RTX 5090", 32607, 3],
      ["A100 80GB", 81920, 2],
    ].map(([name, total, n], j) => {
      const gpus = Array.from({ length: n }, (_, i) => {
        const p = i * 1.3 + j;
        const idle = (i + j) % 4 === 1;
        const utilAt = (t) =>
          Math.round(idle ? wave(t, p) * 5 : j === 0 && i === 3 ? 3 + 9 * wave(t, p) : 22 + 76 * wave(t, p));
        const history = Array.from({ length: 36 }, (_, k) => utilAt(step - 35 + k));
        const util = history[35];
        const used = Math.floor(
          idle ? 512 * wave(step, p) : total * (0.22 + 0.14 * (i + 1) + 0.03 * wave(step, p)),
        );
        const workers = 1 + (i % 2 === 0 ? 1 : 0);
        const processes = idle
          ? []
          : Array.from({ length: 1 + workers }, (_, w) => ({
              pid: 89130 + j * 100 + i * 4 + w,
              user: "user-" + number(((i + j) % 4) + 1),
              memory: w ? 384 : used - 164 - 384 * workers,
            }));
        return {
          index: i,
          name,
          used,
          total,
          free: total - used,
          util,
          history,
          processes,
          temp: 39 + Math.round(util * 0.48),
          power: 31 + Math.round(util * 2.7),
          limit: 450,
          idle,
          low: !idle && used / total <= 0.5,
        };
      });
      const ramTotal = j === 2 ? 524288 : 262144;
      return {
        host: "node-" + number(j + 1),
        state: "online",
        cpu: 20 + wave(step, j) * 57,
        ramTotal,
        ramUsed: ramTotal * (0.3 + 0.23 * wave(step, j)),
        gpus,
      };
    });
    nodes.push(
      { host: "node-04", state: "stale", gpus: [] },
      { host: "node-05", state: "offline", gpus: [] },
    );
    return { nodes, demo: true, motion: true, interval: 3 };
  }
  function graph(g) {
    const canvas = element("canvas", "chart");
    const scale = Math.min(2, devicePixelRatio || 1);
    const width = (canvas.width = Math.round(Math.max(225, $("panel").clientWidth - 42) * scale)),
      height = (canvas.height = Math.round(68 * scale));
    const ctx = canvas.getContext("2d");
    canvas.setAttribute("aria-label", "近 36 次 GPU 负载采样");
    if (!ctx) return canvas;
    const tone = color(g).startsWith("#")
      ? color(g)
      : getComputedStyle(document.documentElement).getPropertyValue(color(g).slice(4, -1)).trim();
    const fill = ctx.createLinearGradient(0, 0, 0, height);
    fill.addColorStop(0, tone + "65");
    fill.addColorStop(1, tone + "00");
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#293245";
    ctx.setLineDash([3, 6]);
    for (let i = 0; i < 3; i++) {
      const y = ((height - 2) * i) / 2 + 1;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.strokeStyle = tone;
    ctx.lineWidth = 2 * scale;
    ctx.lineCap = ctx.lineJoin = "round";
    let segment = [];
    function flush() {
      if (!segment.length) return;
      const [first] = segment[0],
        [end, y] = segment[segment.length - 1];
      ctx.beginPath();
      segment.forEach(([x, y]) => ctx.lineTo(x, y));
      ctx.stroke();
      ctx.lineTo(end, height);
      ctx.lineTo(first, height);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.beginPath();
      ctx.arc(end, y, 2.75 * scale, 0, Math.PI * 2);
      ctx.fillStyle = tone;
      ctx.fill();
      segment = [];
    }
    g.history.forEach((value, i) => {
      if (valid(value))
        segment.push([
          scale * 3 + ((width - 6 * scale) * i) / 35,
          scale * 4 + (height - 8 * scale) * (1 - value / 100),
        ]);
      else flush();
    });
    flush();
    return canvas;
  }
  function cards() {
    return data.nodes.flatMap((node, j) =>
      node.state !== "online"
        ? []
        : node.gpus.map((g) => ({ ...g, key: j + "." + g.index, host: node.host, node })),
    );
  }
  function selectCard(key) {
    selected = key;
    owner = null;
    tab = "gpu";
    render(true);
  }
  function totals(all) {
    const online = data.nodes.filter((n) => n.state === "online");
    const busy = all.map((g) => g.util).filter(valid);
    const power = all.map((g) => g.power).filter(valid);
    const memory = all.map(free).filter(valid);
    const sum = (values) => values.reduce((a, b) => a + b, 0);
    const metric = (id, count, unit = "") => $(id).replaceChildren(String(count), element("small", "", unit));
    metric("available", online.length, "/ " + data.nodes.length);
    metric("idle-count", all.filter((g) => g.idle).length, "/ " + all.length);
    metric("mean", busy.length ? fmt(sum(busy) / busy.length) : "—", "%");
    metric("free", memory.length ? gib(sum(memory)) : "—", "GiB" + (memory.length < all.length ? " +" : ""));
    metric("power", power.length ? fmt(sum(power)) : "—", "W" + (power.length < all.length ? " +" : ""));
    metric(
      "people",
      new Set(
        all
          .flatMap((g) => g.processes.map((p) => p.user))
          .filter((name) => name && !["?", "未知"].includes(name)),
      ).size,
    );
    const note =
      online.some((n) => n.partial) ||
      memory.length < all.length ||
      power.length < all.length ||
      busy.length < all.length
        ? " · 部分读数缺失"
        : "";
    $("info").textContent =
      "在线卡汇总 · " + fmt(data.interval, " s", data.interval % 1 ? 1 : 0) + " 采样" + note;
  }
  function drawHosts() {
    const nodes = data.nodes.map((n) => {
      const alive = n.state === "online";
      const title = element("strong", "", n.host);
      title.title = n.host;
      const item = button(
        "host" + (alive ? "" : " off"),
        () => {
          host = n.host === host ? null : n.host;
          selected = null;
          owner = null;
          tab = "gpu";
          render(true);
        },
        line(
          "row",
          title,
          element("em", "", alive ? n.gpus.length + " 卡" + (n.partial ? " · 缺测" : "") : ""),
        ),
      );
      pressed(item, n.host === host);
      item.disabled = !alive || frame !== null;
      if (alive) {
        item.append(
          line(
            "leds",
            ...n.gpus.map((g) => {
              const dot = span("");
              dot.style.setProperty("--tone", color(g));
              dot.title = "GPU " + g.index + " · " + label(g);
              return dot;
            }),
          ),
          line(
            "scale",
            span("CPU " + pct(n.cpu)),
            span("RAM " + pct(n.ramTotal && valid(n.ramUsed) ? (100 * n.ramUsed) / n.ramTotal : null)),
          ),
        );
      } else item.append(element("div", "scale", stateText[n.state]));
      return item;
    });
    const x = $("hosts").scrollLeft;
    $("hosts").replaceChildren(...nodes);
    $("hosts").scrollLeft = x;
  }
  function processRow(proc, g) {
    const item = button(
      "entry",
      () => selectCard(g.key),
      line("row", element("b", "", proc.user), strong(gib(proc.memory) + " GiB")),
      line("row", muted("PID " + proc.pid), muted(g.host + " · GPU " + g.index)),
    );
    item.title = "选择 " + g.host + " GPU " + g.index;
    return item;
  }
  function showCard(el, g) {
    if (!g) return;
    const tone = color(g);
    el.style.setProperty("--tone", tone);
    el.append(
      line(
        "row",
        element("span", "label", g.host + "   /   GPU " + number(g.index)),
        element("span", "pill", label(g)),
      ),
      element("h2", "card-heading", g.name),
    );
    const chart = line(
      "section",
      line("stat-head", element("h3", "", "GPU 负载"), element("span", "value", pct(g.util))),
      graph(g),
      line("scale", span("36 次采样"), span("当前")),
    );
    const memory = line(
      "section",
      line("bar-total", element("h3", "", "已用显存"), strong(gib(g.used) + " / " + gib(g.total) + " GiB")),
      track(valid(g.used) && g.total ? (g.used / g.total) * 100 : 0, "var(--purple)"),
    );
    const pair = (title, value) => line("", muted(title), element("b", "", value));
    memory.append(
      line(
        "pairs",
        pair("温度", fmt(g.temp, " °C")),
        pair("功耗", fmt(g.power, " W") + (g.limit ? " / " + g.limit : "")),
        pair("主机 CPU", pct(g.node.cpu)),
        pair("可用显存", gib(free(g)) + " GiB"),
      ),
    );
    el.append(chart, memory, element("div", "list-label", "计算进程　" + g.processes.length));
    if (!g.processes.length) el.append(element("div", "placeholder", "未读到计算进程"));
    for (const p of g.processes) el.append(processRow(p, g));
  }
  function showUsers(el, all) {
    const users = new Map();
    for (const g of all)
      for (const p of g.processes) {
        let u = users.get(p.user);
        if (!u) {
          u = { name: p.user, memory: null, partial: false, processes: [] };
          users.set(p.user, u);
        }
        u.processes.push({ p, g });
        if (valid(p.memory)) u.memory = (u.memory || 0) + p.memory;
        else u.partial = true;
      }
    if (!users.has(owner)) owner = null;
    if (owner !== null) {
      const user = users.get(owner);
      el.append(
        button(
          "back",
          () => {
            owner = null;
            render(true);
          },
          "← 全部用户",
        ),
        element("h2", "card-heading", owner),
        element(
          "p",
          "muted",
          gib(user.memory) +
            " GiB" +
            (user.partial ? " +" : "") +
            "　·　" +
            user.processes.length +
            " 条显卡进程记录",
        ),
      );
      for (const { p, g } of user.processes) el.append(processRow(p, g));
      return;
    }
    const sorted = Array.from(users.values()).sort(byMem);
    if (!sorted.length) el.append(element("div", "placeholder", "未读到计算进程"));
    else el.append(element("div", "muted", "按已知进程显存排名 · 选择用户查看 PID"));
    sorted.forEach((u, i) => {
      const row = button(
        "entry user",
        () => {
          owner = u.name;
          render(true);
        },
        line(
          "row",
          element("span", "rank", valid(u.memory) ? number(i + 1) : "—"),
          element("b", "", u.name),
          strong(gib(u.memory) + " GiB" + (u.partial ? " +" : "")),
        ),
        track(
          (u.memory / sorted[0].memory) * 100,
          ["var(--mint)", "var(--cyan)", "var(--purple)"][i] || "#849fc6",
        ),
      );
      el.append(row);
    });
  }
  function heat(el, all) {
    el.append(element("div", "muted", "GPU 负载 · 从左到右为最近 36 次采样"));
    for (const g of all) {
      const marks = g.history.map((n) => {
        const tile = element("i");
        tile.title = pct(n);
        if (valid(n)) tile.style.background = "hsl(" + (168 + n * 1.13) + " 88% " + (23 + n * 0.49) + "%)";
        return tile;
      });
      const item = button(
        "entry",
        () => selectCard(g.key),
        line("row", element("b", "", g.host + " · GPU " + number(g.index)), strong(pct(g.util))),
        line("history", ...marks),
      );
      item.style.setProperty("--tone", color(g));
      el.append(item);
    }
  }
  // Only GPU utilization has a history. The snapshot remains fixed during
  // playback. Do not infer earlier VRAM, user, temperature or idle states.
  let frame = null,
    roll = 0;
  function runTape(on) {
    clearInterval(roll);
    roll = 0;
    if (on) {
      if (frame === 35) frame = Number($("frame").min);
      roll = setInterval(() => {
        frame = Math.min(35, frame + 1);
        if (frame === 35) runTape(false);
        render();
      }, 380);
    }
    $("run-tape").textContent = on ? "暂停" : "播放";
    $("run-tape").setAttribute("aria-label", on ? "暂停负载历史" : "播放负载历史");
  }
  function tape(open) {
    if (open) {
      clearTimeout(timer);
      const indices = cards()
        .filter((g) => (!host || host === g.host) && (!onlyIdle || g.idle))
        .map((g) => g.history.findIndex(valid))
        .filter((i) => i >= 0);
      frame = Math.min(35, ...indices);
      $("frame").min = frame;
      runTape(!stopped);
    } else {
      runTape(false);
      frame = null;
    }
    for (const control of document.querySelectorAll("[data-metric],#pause,#only-idle,#reset,[data-tab]"))
      control.disabled = open;
    $("tape").hidden = !open;
    document.body.classList.toggle("review", open);
    render(true);
    if (!open && !frozen) sample();
  }
  $("replay").onclick = () => tape(true);
  $("end-tape").onclick = () => tape(false);
  $("run-tape").onclick = () => {
    runTape(!roll);
    render();
  };
  $("frame").oninput = () => {
    runTape(false);
    frame = Number($("frame").value);
    render();
  };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && frame !== null) tape(false);
  });
  function render(reset = false) {
    if (!data) return;
    const origin = document.activeElement;
    const focusGroup = $("hosts").contains(origin)
      ? $("hosts")
      : $("panel").contains(origin)
        ? $("panel")
        : null;
    const focusIndex = focusGroup ? Array.from(focusGroup.querySelectorAll("button")).indexOf(origin) : -1;
    if (host && !data.nodes.some((n) => n.host === host && n.state === "online")) host = null;
    const all = cards(),
      filtered = all.filter((g) => (!host || host === g.host) && (!onlyIdle || g.idle));
    const g = filtered.find((g) => g.key === selected) || filtered[0];
    selected = g?.key ?? null;
    totals(all);
    drawHosts();
    $("replay").disabled = !filtered.some((g) => g.history.slice(0, 35).some(valid));
    const historic = frame !== null;
    if (historic) {
      $("frame").value = frame;
      $("offset").textContent = frame === 35 ? "最新" : "前 " + (35 - frame) + " 次";
      $("info").textContent = "仅回放负载 · 顶栏和主机为回放开始时的快照";
      city.update(
        filtered.map((g) => ({ ...g, util: g.history[frame], temp: null, idle: false, low: false })),
        selected,
        "util",
      );
    } else city.update(filtered, selected, metric);
    const message = disconnected
      ? "连接已断开，等待重连"
      : !filtered.length
        ? onlyIdle
          ? "没有符合条件的空闲卡"
          : "暂无可用读数"
        : "";
    $("empty").hidden = !message;
    $("empty").textContent = message;
    pressed($("only-idle"), onlyIdle);
    document
      .querySelectorAll("[data-tab]")
      .forEach((b) => pressed(b, b.dataset.tab === (historic ? "list" : tab)));
    document
      .querySelectorAll("[data-metric]")
      .forEach((b) => pressed(b, b.dataset.metric === (historic ? "util" : metric)));
    const panel = $("panel");
    const scroll = reset ? 0 : panel.scrollTop;
    panel.replaceChildren();
    panel.style.removeProperty("--tone");
    if (!g) panel.append(element("div", "placeholder", message));
    else if (historic) {
      heat(
        panel,
        filtered.map((card) => ({ ...card, util: card.history[frame], low: false, idle: false, temp: null })),
      );
      panel.querySelectorAll(".history").forEach((row) => row.children[frame].classList.add("cursor"));
    } else if (tab === "users") showUsers(panel, filtered);
    else if (tab === "list") heat(panel, filtered);
    else showCard(panel, g);
    panel.scrollTop = scroll;
    if (focusIndex >= 0 && !reset)
      focusGroup.querySelectorAll("button")[focusIndex]?.focus({ preventScroll: true });
    $("connection").textContent = disconnected
      ? "连接中断"
      : historic
        ? "负载回放"
        : frozen
          ? "已冻结"
          : data.demo
            ? "匿名演示"
            : "实时采集";
    $("connection").style.setProperty("--tone", disconnected || frozen ? "var(--orange)" : "var(--mint)");
  }
  function animation() {
    city.setMotion(!stopped);
    pressed($("motion"), !stopped);
  }
  async function sample() {
    if (busy || frozen || frame !== null || document.hidden) return;
    clearTimeout(timer);
    busy = true;
    const controller = new AbortController(),
      timeout = setTimeout(() => controller.abort(), 5000);
    let next;
    try {
      if (local) {
        const response = await fetch("data.json", {
          cache: "no-store",
          signal: controller.signal,
          redirect: "error",
        });
        if (!response.ok) throw Error("disconnected");
        next = await response.json();
      } else next = synthetic(cycle++);
      disconnected = false;
    } catch {
      disconnected = true;
      next = { nodes: [], demo: false, motion: data?.motion ?? true, interval: 2 };
    } finally {
      clearTimeout(timeout);
      busy = false;
    }
    if (frozen || frame !== null) return;
    if (!data || (!next.motion && data.motion)) {
      stopped = !next.motion || prefers.matches;
      animation();
    }
    data = next;
    $("clock").textContent = new Date().toTimeString().slice(0, 8);
    render();
    timer = setTimeout(sample, local ? Math.max(500, Math.min(3500, data.interval * 500)) : 3000);
  }
  for (const b of document.querySelectorAll("[data-tab]"))
    b.onclick = () => {
      tab = b.dataset.tab;
      owner = null;
      render(true);
    };
  for (const b of document.querySelectorAll("[data-metric]"))
    b.onclick = () => {
      metric = b.dataset.metric;
      render();
    };
  $("only-idle").onclick = () => {
    onlyIdle = !onlyIdle;
    render(true);
  };
  $("reset").onclick = () => {
    host = null;
    onlyIdle = false;
    selected = null;
    owner = null;
    city.reset();
    render(true);
  };
  $("motion").onclick = () => {
    stopped = !stopped;
    animation();
  };
  $("pause").onclick = () => {
    frozen = !frozen;
    pressed($("pause"), frozen);
    $("pause")
      .querySelector("path")
      .setAttribute("d", frozen ? "M6 4 18 12 6 20Z" : "M8 5v14M16 5v14");
    $("pause").title = frozen ? "恢复实时读数" : "冻结当前读数";
    $("pause").setAttribute("aria-label", $("pause").title);
    clearTimeout(timer);
    if (!frozen) sample();
    render();
  };
  $("full").onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      $("full").hidden = true;
    }
  };
  document.addEventListener("visibilitychange", () => {
    clearTimeout(timer);
    if (document.hidden) runTape(false);
    else sample();
  });
  prefers.addEventListener("change", () => {
    if (prefers.matches) {
      stopped = true;
      animation();
    }
  });
  window.addEventListener("pagehide", (e) => {
    if (!e.persisted) {
      clearTimeout(timer);
      city.dispose();
    }
  });
  sample();
})();
