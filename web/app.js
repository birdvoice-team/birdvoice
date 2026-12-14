(function () {
  "use strict";

  const el = (id) => document.getElementById(id);
  const state = {
    data: null,
    clip: null,
    timeline: null,
    timelines: new Map(),
    colors: [],
    colorsFor: "",
    lastIdx: -1,
    token: 0,
    dragging: false,
    raf: false,
  };

  const fmtTime = (sec) => {
    sec = Math.max(0, Number(sec) || 0);
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ":" + String(s).padStart(2, "0");
  };

  const speciesColors = (n) => {
    const out = [];
    for (let i = 0; i < n; i++) {
      const h = (i * 360 / Math.max(1, n) + 200) % 360;
      out.push("hsl(" + h + " 70% 60%)");
    }
    return out;
  };

  async function loadData() {
    const res = await fetch("data/clips.json");
    if (!res.ok) throw new Error("HTTP " + res.status);
    state.data = await res.json();
    const d = state.data;
    el("clipCount").textContent = d.n_clips + " записей";
    if (d.n_new) {
      const p = Math.round(d.new_correct / d.n_new * 100);
      el("statNew").textContent = p + " %";
      el("statNewDetail").textContent = d.new_correct + " из " + d.n_new + " · модель их не видела";
    }
    if (d.n_seen) {
      const p = Math.round(d.seen_correct / d.n_seen * 100);
      el("statSeen").textContent = p + " %";
      el("statSeenDetail").textContent = d.seen_correct + " из " + d.n_seen + " · были в обучении";
    }
    renderList();
    renderErrors();
    const first = d.clips[0];
    if (first) await selectClip(first, {});
    if (!state.raf) {
      state.raf = true;
      requestAnimationFrame(tick);
    }
  }

  function renderList() {
    const box = el("clipList");
    box.innerHTML = "";
    for (const c of state.data.clips) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "clip-btn";
      btn.dataset.id = c.id;
      const badge = c.seen_in_training
        ? '<span class="clip-badge" title="эта запись была в обучении">уч.</span>'
        : "";
      btn.innerHTML =
        '<span class="clip-name">' + escapeHtml(c.species) + "</span>" +
        '<span class="clip-meta">' + Number(c.seconds).toFixed(0) + " с" + badge + "</span>";
      btn.addEventListener("click", () => selectClip(c, { autoplay: true }));
      box.appendChild(btn);
    }
  }

  function markActive(id) {
    document.querySelectorAll(".clip-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.id === id);
    });
  }

  async function selectClip(c, opts) {
    if (!c) return;
    const token = ++state.token;
    state.clip = c;
    state.timeline = null;
    state.lastIdx = -1;
    markActive(c.id);

    el("clipTitle").textContent = c.species;
    const pill = el("seenPill");
    if (c.seen_in_training) {
      pill.textContent = "была в обучении";
      pill.className = "pill seen";
    } else {
      pill.textContent = "новая запись";
      pill.className = "pill new";
    }
    const truthMark = c.correct
      ? '<span class="ok">ответ модели по записи: ' + escapeHtml(c.prediction) + " — верно</span>"
      : '<span class="bad">ответ модели по записи: ' + escapeHtml(c.prediction) +
        " (" + Math.round(c.prob * 100) + "%) — ошибка</span>";
    el("clipTruth").innerHTML =
      "на записи: <b>" + escapeHtml(c.species) + "</b> · файл " + escapeHtml(c.id) +
      ".wav · " + truthMark;

    el("specImg").src = c.spectrogram;
    el("specImg").alt = "Мел-спектрограмма записи " + c.species;

    const audio = el("audio");
    audio.pause();
    audio.src = c.file;
    audio.load();
    el("playBtn").textContent = "▶";
    el("playBtn").setAttribute("aria-label", "Слушать");
    el("playhead").style.left = "0%";
    el("seek").value = "0";
    el("timeCur").textContent = "0:00";
    el("timeDur").textContent = fmtTime(c.seconds);
    el("durLabel").textContent = Number(c.seconds).toFixed(1) + " с";
    el("verdict").textContent = "—";
    el("verdict").className = "verdict";
    el("verdictSub").textContent = "загрузка…";
    el("rows").innerHTML = "";
    el("strip").innerHTML = "";
    el("windowLabel").textContent = "окно —";

    try {
      let tl = state.timelines.get(c.id);
      if (!tl) {
        const res = await fetch(c.timeline);
        if (!res.ok) throw new Error("HTTP " + res.status);
        tl = await res.json();
        state.timelines.set(c.id, tl);
      }
      if (token !== state.token) return;
      state.timeline = tl;
      el("durLabel").textContent = Number(tl.duration).toFixed(1) + " с";
      el("timeDur").textContent = fmtTime(tl.duration);
      el("strip").innerHTML = "";
      tl.windows.forEach((w, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.title = "Окно " + (i + 1) + " · " + w.t.toFixed(1) + " с · " + w.top[0].species;
        b.setAttribute("aria-label", "Перейти к окну " + (i + 1));
        b.addEventListener("click", () => seekToWindow(i));
        el("strip").appendChild(b);
      });
      paint(0);
      if (opts && opts.autoplay) playAudio();
    } catch (err) {
      if (token !== state.token) return;
      el("verdictSub").textContent = "не удалось загрузить предсказания: " + err.message;
    }
  }

  function playAudio() {
    const audio = el("audio");
    audio.play().then(() => {
      el("playBtn").textContent = "❚❚";
      el("playBtn").setAttribute("aria-label", "Пауза");
    }).catch(() => {
      el("playBtn").textContent = "▶";
      el("playBtn").setAttribute("aria-label", "Слушать");
    });
  }

  function togglePlay() {
    const audio = el("audio");
    if (!audio.src) return;
    if (audio.paused) playAudio();
    else audio.pause();
  }

  function seekToWindow(i) {
    if (!state.timeline) return;
    const w = state.timeline.windows[i];
    if (!w) return;
    const audio = el("audio");
    try { audio.currentTime = w.t; } catch (e) {}
    state.lastIdx = -1;
    paint(i);
    updatePlayhead(w.t);
  }

  function updatePlayhead(t) {
    const tl = state.timeline;
    const dur = (tl && tl.duration) || Number(state.clip && state.clip.seconds) || 1;
    const p = Math.max(0, Math.min(1, t / dur));
    el("playhead").style.left = (p * 100) + "%";
    if (!state.dragging) el("seek").value = String(p * 100);
    el("timeCur").textContent = fmtTime(t);
  }

  function tick() {
    const audio = el("audio");
    if (state.timeline && state.clip) {
      const dur = state.timeline.duration || audio.duration || 1;
      const t = Math.min(audio.currentTime || 0, dur);
      updatePlayhead(t);
      const step = state.timeline.step || 1;
      let idx = Math.floor(t / step);
      idx = Math.max(0, Math.min(state.timeline.windows.length - 1, idx));
      if (idx !== state.lastIdx) {
        state.lastIdx = idx;
        paint(idx);
      }
    }
    requestAnimationFrame(tick);
  }

  function paint(idx) {
    if (!state.timeline) return;
    const w = state.timeline.windows[idx];
    if (!w) return;
    const names = state.timeline.species;
    const key = names.join("|");
    if (!state.colors.length || state.colorsFor !== key) {
      state.colors = speciesColors(names.length);
      state.colorsFor = key;
    }
    const best = w.top[0];
    const cur = state.clip;
    const known = cur && cur.species && cur.species !== "—";
    const correct = known && best.species === cur.species;
    const verdict = el("verdict");
    verdict.textContent = best.species;
    verdict.className = "verdict" + (known && !correct ? " bad" : "");
    let tail = "";
    if (known) {
      tail = correct
        ? ' · <span style="color:var(--accent)">совпало с записью</span>'
        : ' · <span style="color:var(--bad)">на записи ' + escapeHtml(cur.species) + "</span>";
    }
    el("verdictSub").innerHTML =
      "уверенность " + Math.round(best.prob * 100) + "%" + tail;
    el("windowLabel").textContent =
      "окно " + (idx + 1) + " из " + state.timeline.windows.length +
      " · " + Number(w.t).toFixed(1) + " с";

    const order = w.probs.map((p, i) => ({ p: p, i: i }))
      .sort((a, b) => b.p - a.p).slice(0, 5);
    el("rows").innerHTML = order.map((o, k) => {
      const nm = names[o.i];
      const cls = ["row", k === 0 ? "top" : "", (known && nm === cur.species) ? "truth" : ""]
        .join(" ").trim();
      return '<div class="' + cls + '">' +
        '<span class="sp" title="' + escapeHtml(nm) + '">' + escapeHtml(nm) + "</span>" +
        '<span class="bar"><span class="fill" style="width:' + (o.p * 100).toFixed(1) + '%"></span></span>' +
        '<span class="p">' + Math.round(o.p * 100) + "%</span></div>";
    }).join("");

    const cells = el("strip").children;
    for (let i = 0; i < cells.length; i++) {
      const cell = cells[i];
      if (i <= idx) {
        const topName = state.timeline.windows[i].top[0].species;
        const si = names.indexOf(topName);
        cell.style.background = state.colors[si] || "#232842";
        cell.style.opacity = i === idx ? "1" : "0.55";
      } else {
        cell.style.background = "#232842";
        cell.style.opacity = "1";
      }
    }
  }

  function renderErrors() {
    const grid = el("errorsGrid");
    if (!grid) return;
    const bad = state.data.clips.filter((c) => !c.correct);
    grid.innerHTML = "";
    if (!bad.length) {
      grid.innerHTML = '<p style="color:var(--muted);font-size:13px">Ошибок нет.</p>';
      return;
    }
    for (const c of bad) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "error-card";
      b.innerHTML =
        '<div class="error-file">' + escapeHtml(c.id) + ".wav</div>" +
        '<div class="error-line">На записи <b>' + escapeHtml(c.species) +
        '</b> → модель услышала <span class="wrong">' + escapeHtml(c.prediction) + "</span></div>" +
        '<div class="error-prob">уверенность ' + Math.round(c.prob * 100) + "%</div>";
      b.addEventListener("click", () => {
        selectClip(c, { autoplay: true });
        el("demo").scrollIntoView({ behavior: "smooth", block: "start" });
      });
      grid.appendChild(b);
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }

  function initEvents() {
    el("playBtn").addEventListener("click", togglePlay);
    el("randomBtn").addEventListener("click", () => {
      if (!state.data || !state.data.clips.length) return;
      const list = state.data.clips.filter((c) => !state.clip || c.id !== state.clip.id);
      const c = list[Math.floor(Math.random() * list.length)] || state.data.clips[0];
      selectClip(c, { autoplay: true });
    });
    const audio = el("audio");
    audio.addEventListener("play", () => {
      el("playBtn").textContent = "❚❚";
      el("playBtn").setAttribute("aria-label", "Пауза");
    });
    audio.addEventListener("pause", () => {
      el("playBtn").textContent = "▶";
      el("playBtn").setAttribute("aria-label", "Слушать");
    });
    audio.addEventListener("ended", () => {
      el("playBtn").textContent = "▶";
      el("playBtn").setAttribute("aria-label", "Слушать");
    });
    const seek = el("seek");
    const startDrag = () => { state.dragging = true; };
    const endDrag = () => { state.dragging = false; };
    seek.addEventListener("pointerdown", startDrag);
    seek.addEventListener("touchstart", startDrag, { passive: true });
    seek.addEventListener("mousedown", startDrag);
    window.addEventListener("pointerup", endDrag);
    window.addEventListener("mouseup", endDrag);
    window.addEventListener("touchend", endDrag);
    seek.addEventListener("input", () => {
      if (!state.timeline) return;
      const dur = state.timeline.duration || audio.duration || 0;
      if (!dur) return;
      const t = (Number(seek.value) / 100) * dur;
      try { audio.currentTime = t; } catch (e) {}
      state.lastIdx = -1;
      updatePlayhead(t);
    });
    document.addEventListener("keydown", (e) => {
      if (e.code !== "Space") return;
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "BUTTON") return;
      e.preventDefault();
      togglePlay();
    });
  }

  initEvents();
  loadData().catch((err) => {
    const t = el("clipTitle");
    if (t) t.textContent = "Не удалось загрузить демо";
    const sub = el("verdictSub");
    if (sub) sub.textContent = String(err && err.message ? err.message : err);
  });
})();
