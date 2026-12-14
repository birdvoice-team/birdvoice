(function () {
  "use strict";

  const el = (id) => document.getElementById(id);
  const state = {
    data: null,
    clip: null,
    timeline: null,
    colors: [],
    colorsFor: "",
    lastIdx: -1,
    token: 0,
    dragging: false,
    raf: false,
    pendingFile: null,
    uploaded: null,
  };

  const fmtTime = (sec) => {
    sec = Math.max(0, Number(sec) || 0);
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ":" + String(s).padStart(2, "0");
  };

  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));

  const humanSize = (bytes) => bytes >= 1024 * 1024
    ? (bytes / (1024 * 1024)).toFixed(1) + " МБ"
    : Math.max(1, Math.round(bytes / 1024)) + " КБ";

  const speciesColors = (n) => {
    const out = [];
    for (let i = 0; i < n; i++) {
      const h = (i * 360 / Math.max(1, n) + 200) % 360;
      out.push("hsl(" + h + " 62% 48%)");
    }
    return out;
  };

  function setModelStatus(text, kind) {
    const node = el("modelStatus");
    if (!node) return;
    node.textContent = text;
    node.className = "model-status" + (kind ? " is-" + kind : "");
  }

  function setEngineBadge(text, kind) {
    const node = el("engineBadge");
    if (!node) return;
    node.textContent = text;
    node.className = "engine-badge" + (kind ? " is-" + kind : "");
  }

  function showUploadError(text) {
    const node = el("uploadError");
    if (!node) return;
    node.textContent = text || "";
    node.hidden = !text;
  }

  async function loadData() {
    const res = await fetch("data/clips.json", { cache: "no-store" });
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
    const base = state.data.clips;
    const items = state.uploaded ? [state.uploaded].concat(base) : base;
    el("clipCount").textContent = state.uploaded
      ? base.length + " + своя"
      : base.length + " записей";
    for (const c of items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "clip-btn";
      btn.dataset.id = c.id;
      let name, meta;
      if (c.user_added) {
        name = "Своя запись";
        const dur = c.seconds ? Number(c.seconds).toFixed(0) + " с " : "";
        meta = dur + '<span class="clip-badge upload">файл</span>';
      } else {
        name = c.species;
        const badge = c.seen_in_training
          ? '<span class="clip-badge" title="эта запись была в обучении">уч.</span>'
          : "";
        meta = Number(c.seconds).toFixed(0) + " с" + badge;
      }
      btn.innerHTML =
        '<span class="clip-name">' + escapeHtml(name) + "</span>" +
        '<span class="clip-meta">' + meta + "</span>";
      btn.addEventListener("click", () => selectClip(c, { autoplay: true }));
      box.appendChild(btn);
    }
    if (state.clip) markActive(state.clip.id);
  }

  function markActive(id) {
    document.querySelectorAll(".clip-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.id === id);
    });
  }

  function setTruthText(c, overall, pending) {
    const node = el("clipTruth");
    if (!node) return;
    if (c.user_added) {
      let tail;
      if (pending) tail = '<span class="muted">правильный род неизвестен · модель считает…</span>';
      else if (overall) tail = 'правильный род неизвестен · <span class="ok">ответ модели: ' +
        escapeHtml(overall.species) + " (" + Math.round(overall.prob * 100) + "%)</span>";
      else tail = 'правильный род неизвестен · <span class="bad">не удалось обработать</span>';
      node.innerHTML = "файл " + escapeHtml(c.fileName || "запись") + " · " + tail;
    } else {
      let tail;
      if (pending) tail = '<span class="muted">модель считает…</span>';
      else if (overall) {
        const pct = Math.round(overall.prob * 100);
        if (overall.species === c.species) {
          tail = '<span class="ok">модель: ' + escapeHtml(overall.species) + " (" + pct + "%) — верно</span>";
        } else {
          tail = '<span class="bad">модель: ' + escapeHtml(overall.species) + " (" + pct +
            "%) — ошибка, на записи " + escapeHtml(c.species) + "</span>";
        }
      } else tail = '<span class="bad">не удалось обработать запись</span>';
      node.innerHTML = "на записи: <b>" + escapeHtml(c.species) + "</b> · файл " +
        escapeHtml(c.id) + ".wav · " + tail;
    }
  }

  function clearCanvas() {
    const canvas = el("specCanvas");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#0a1222";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  async function selectClip(c, opts) {
    if (!c) return;
    const token = ++state.token;
    state.clip = c;
    state.timeline = null;
    state.lastIdx = -1;
    state.overall = null;
    markActive(c.id);

    el("clipTitle").textContent = c.user_added ? "Своя запись" : c.species;
    const pill = el("seenPill");
    if (c.user_added) {
      pill.textContent = "своя запись";
      pill.className = "pill upload";
    } else if (c.seen_in_training) {
      pill.textContent = "была в обучении";
      pill.className = "pill seen";
    } else {
      pill.textContent = "новая запись";
      pill.className = "pill new";
    }
    setTruthText(c, null, true);

    const audio = el("audio");
    audio.pause();
    audio.src = c.file;
    audio.load();
    el("playBtn").textContent = "▶";
    el("playBtn").setAttribute("aria-label", "Слушать");
    el("playhead").style.left = "0%";
    el("seek").value = "0";
    el("timeCur").textContent = "0:00";
    el("timeDur").textContent = c.seconds ? fmtTime(c.seconds) : "0:00";
    el("durLabel").textContent = c.seconds ? Number(c.seconds).toFixed(1) + " с" : "—";
    el("verdict").textContent = "—";
    el("verdict").className = "verdict";
    el("verdictSub").textContent = "модель слушает запись…";
    el("rows").innerHTML = "";
    el("strip").innerHTML = "";
    el("windowLabel").textContent = "окно —";

    el("specImg").hidden = true;
    el("specCanvas").hidden = false;
    clearCanvas();
    el("screenLoader").hidden = false;
    el("loaderText").textContent = "Модель слушает запись…";
    setEngineBadge("● модель считает…", "busy");

    // Запускаем звук сразу по клику, пока модель считает (показ ещё не готов)
    if (opts && opts.autoplay) playAudio();

    try {
      let buffer;
      if (c.user_added) {
        buffer = await c.rawFile.arrayBuffer();
      } else {
        const res = await fetch(c.file);
        if (!res.ok) throw new Error("не удалось загрузить аудио: HTTP " + res.status);
        buffer = await res.arrayBuffer();
      }
      if (token !== state.token) return;

      const tmp = document.createElement("canvas");
      tmp.width = 1100;
      tmp.height = 320;
      const result = await window.BirdVoiceAI.analyzeBuffer(buffer, state.data.classes, { canvas: tmp });
      if (token !== state.token) return;

      const tl = result.timeline;
      state.timeline = tl;
      state.ms = result.ms;
      const means = meanProbs(tl.windows, tl.species.length);
      let best = 0;
      for (let i = 1; i < means.length; i++) if (means[i] > means[best]) best = i;
      const overall = { species: tl.species[best], prob: means[best] };
      state.overall = overall;

      const canvas = el("specCanvas");
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(tmp, 0, 0);
      el("specImg").hidden = true;
      el("specCanvas").hidden = false;
      el("screenLoader").hidden = true;

      el("durLabel").textContent = Number(tl.duration).toFixed(1) + " с";
      el("timeDur").textContent = fmtTime(tl.duration);
      if (c.user_added) {
        c.seconds = tl.duration;
        const meta = document.querySelector('.clip-btn[data-id="upload"] .clip-meta');
        if (meta) meta.innerHTML = Number(tl.duration).toFixed(0) + ' с <span class="clip-badge upload">файл</span>';
        setModelStatus("Готово: " + overall.species + " — " + Math.round(overall.prob * 100) +
          "%. Модель посчитала в браузере за " + (result.ms.total / 1000).toFixed(1) + " с.", "ready");
      }
      setTruthText(c, overall, false);
      setEngineBadge("● модель в браузере", "");

      el("strip").innerHTML = "";
      tl.windows.forEach((w, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.title = "Окно " + (i + 1) + " · " + w.t.toFixed(1) + " с · " + w.top[0].species;
        b.setAttribute("aria-label", "Перейти к окну " + (i + 1));
        b.addEventListener("click", () => seekToWindow(i));
        el("strip").appendChild(b);
      });
      state.lastIdx = -1;
      paint(0);
      // Если запись уже играет, сразу показываем окно, соответствующее текущему времени
      const t = audio.currentTime || 0;
      if (t > 0) {
        const step = tl.step || 1;
        let idx = Math.floor(t / step);
        idx = Math.max(0, Math.min(tl.windows.length - 1, idx));
        if (idx !== 0) { state.lastIdx = idx; paint(idx); }
      }
    } catch (err) {
      if (token !== state.token) return;
      // Запасной вариант для демо-записей: сохранённый расчёт из web/data (если модель не запустилась)
      let fallbackOk = false;
      if (!c.user_added && c.timeline) {
        try {
          const res = await fetch(c.timeline);
          if (res.ok) {
            const tl = await res.json();
            if (token !== state.token) return;
            state.timeline = tl;
            const means = meanProbs(tl.windows, tl.species.length);
            let best = 0;
            for (let i = 1; i < means.length; i++) if (means[i] > means[best]) best = i;
            const overall = { species: tl.species[best], prob: means[best] };
            state.overall = overall;
            if (c.spectrogram) {
              el("specImg").src = c.spectrogram;
              el("specImg").hidden = false;
              el("specCanvas").hidden = true;
            }
            el("screenLoader").hidden = true;
            el("durLabel").textContent = Number(tl.duration).toFixed(1) + " с";
            el("timeDur").textContent = fmtTime(tl.duration);
            setTruthText(c, overall, false);
            setEngineBadge("● сохранённый расчёт", "error");
            el("strip").innerHTML = "";
            tl.windows.forEach((w, i) => {
              const b = document.createElement("button");
              b.type = "button";
              b.title = "Окно " + (i + 1) + " · " + w.t.toFixed(1) + " с · " + w.top[0].species;
              b.addEventListener("click", () => seekToWindow(i));
              el("strip").appendChild(b);
            });
            state.lastIdx = -1;
            paint(0);
            fallbackOk = true;
          }
        } catch (e2) { /* ignore fallback error */ }
      }
      if (fallbackOk) return;
      el("screenLoader").hidden = true;
      el("verdict").textContent = "—";
      el("verdictSub").textContent = "Ошибка: " + (err && err.message ? err.message : String(err));
      setTruthText(c, null, false);
      setEngineBadge("● ошибка модели", "error");
      if (c.user_added) {
        setModelStatus("Не удалось обработать файл: " + (err && err.message ? err.message : String(err)), "error");
        showUploadError("Не удалось обработать файл: " + (err && err.message ? err.message : String(err)));
      }
    }
  }

  function meanProbs(windows, n) {
    const means = new Array(n).fill(0);
    if (!windows.length) return means;
    for (const w of windows) {
      for (let i = 0; i < n; i++) means[i] += w.probs[i];
    }
    for (let i = 0; i < n; i++) means[i] /= windows.length;
    return means;
  }

  function playAudio() {
    const audio = el("audio");
    if (!audio.src) return;
    const p = audio.play();
    if (p && p.then) {
      p.then(() => {
        el("playBtn").textContent = "❚❚";
        el("playBtn").setAttribute("aria-label", "Пауза");
      }).catch(() => {
        el("playBtn").textContent = "▶";
        el("playBtn").setAttribute("aria-label", "Слушать");
      });
    }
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
    state.lastIdx = i;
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
        ? ' · <span class="ok" style="color:var(--accent-strong)">совпало с записью</span>'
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
        cell.style.background = state.colors[si] || "#e3e9f2";
        cell.style.opacity = i === idx ? "1" : "0.55";
      } else {
        cell.style.background = "#e3e9f2";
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
        const clip = state.data.clips.find((x) => x.id === c.id) || c;
        selectClip(clip, { autoplay: true });
        el("demo").scrollIntoView({ behavior: "smooth", block: "start" });
      });
      grid.appendChild(b);
    }
  }

  /* ---------- загрузка своей записи ---------- */
  function validateUpload(file) {
    if (!file) return "Сначала выберите аудиофайл.";
    if (!file.size) return "Файл пустой. Выберите другой.";
    if (file.size > 50 * 1024 * 1024) {
      return "Файл весит " + humanSize(file.size) + " — это больше 50 МБ. Выберите запись покороче.";
    }
    const nameOk = /\.(wav|mp3|ogg|oga|m4a|aac|flac|webm|opus)$/i.test(file.name || "");
    const typeOk = (file.type || "").indexOf("audio/") === 0;
    if (!nameOk && !typeOk) {
      return "Нужен аудиофайл: WAV, MP3, OGG, M4A, FLAC или WebM.";
    }
    return "";
  }

  function setPendingFile(file) {
    state.pendingFile = null;
    showUploadError("");
    const err = validateUpload(file);
    const chosen = el("fileChosen");
    const prompt = el("pickerPrompt");
    const btn = el("analyzeBtn");
    if (err) {
      chosen.hidden = true;
      chosen.innerHTML = "";
      prompt.hidden = false;
      btn.disabled = true;
      showUploadError(err);
      return;
    }
    state.pendingFile = file;
    chosen.innerHTML = escapeHtml(file.name) +
      "<small>" + humanSize(file.size) + " · нажмите «Распознать запись»</small>";
    chosen.hidden = false;
    prompt.hidden = true;
    btn.disabled = false;
    setModelStatus("Файл готов к анализу. Модель запустится прямо в браузере.", "");
  }

  function initUpload() {
    const input = el("audioFile");
    const picker = el("filePicker");
    const form = el("uploadForm");
    input.addEventListener("change", () => {
      const f = input.files && input.files[0];
      if (f) setPendingFile(f);
    });
    ["dragenter", "dragover"].forEach((ev) => picker.addEventListener(ev, (e) => {
      e.preventDefault();
      picker.classList.add("is-over");
    }));
    ["dragleave", "dragend", "drop"].forEach((ev) => picker.addEventListener(ev, (e) => {
      e.preventDefault();
      picker.classList.remove("is-over");
    }));
    picker.addEventListener("drop", (e) => {
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) setPendingFile(f);
    });
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      if (!state.pendingFile) {
        showUploadError("Сначала выберите аудиофайл.");
        return;
      }
      const file = state.pendingFile;
      showUploadError("");
      setModelStatus("Слушаю запись…", "busy");
      setEngineBadge("● модель считает…", "busy");
      if (state.uploaded && state.uploaded.file) {
        try { URL.revokeObjectURL(state.uploaded.file); } catch (err) {}
      }
      const clip = {
        id: "upload",
        user_added: true,
        file: URL.createObjectURL(file),
        rawFile: file,
        fileName: file.name,
        species: "—",
        seconds: 0,
        seen_in_training: false,
      };
      state.uploaded = clip;
      renderList();
      selectClip(clip, { autoplay: true });
      el("demo").scrollIntoView({ behavior: "smooth", block: "start" });
    });
    const example = document.querySelector("[data-example]");
    if (example) {
      example.addEventListener("click", () => {
        const id = example.getAttribute("data-example");
        const clip = state.data && state.data.clips.find((c) => c.id === id);
        if (!clip) return;
        selectClip(clip, { autoplay: true });
        el("demo").scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
  }

  function preloadModel() {
    if (!window.BirdVoiceAI) {
      setModelStatus("Не удалось загрузить модуль инференса.", "error");
      setEngineBadge("● модуль не загрузился", "error");
      return;
    }
    BirdVoiceAI.loadModel().then(() => {
      if (!state.pendingFile) setModelStatus("Модель готова: инференс идёт прямо в браузере.", "ready");
    }).catch((err) => {
      setModelStatus("Не удалось загрузить модель: " + (err && err.message ? err.message : err), "error");
      setEngineBadge("● ошибка модели", "error");
    });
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
    initUpload();
  }

  initEvents();
  preloadModel();
  loadData().catch((err) => {
    const t = el("clipTitle");
    if (t) t.textContent = "Не удалось загрузить демо";
    const sub = el("verdictSub");
    if (sub) sub.textContent = String(err && err.message ? err.message : err);
    el("screenLoader").hidden = true;
    setEngineBadge("● ошибка загрузки", "error");
  });
})();
