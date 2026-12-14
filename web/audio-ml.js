/* Полный инференс модели «Птицы по голосу» прямо в браузере.
 *
 * Ничего не отправляется на сервер:
 *   1) WAV/аудио декодируется в Float32 PCM и приводится к 32 кГц;
 *   2) считается мел-спектрограмма (64 мела, n_fft=1024, hop=512);
 *   3) ONNX-модель BirdCNN (ONNX Runtime Web / WASM) считает вероятности
 *      для скользящих 5-секундных окон;
 *   4) для картинки строится спектрограмма 96 мелов / hop=256.
 *
 * Параметры и формулы повторяют app/mel.py и app/infer.py.
 */
(function () {
  "use strict";

  const SR = 32000;
  const N_FFT = 1024;
  const HOP = 512;
  const N_MELS = 64;
  const FMIN = 60;
  const FMAX = 16000;
  const SECONDS = 5;
  const N_FRAMES = 312;
  const STEP_SECONDS = 1;

  const DISPLAY_N_FFT = 1024;
  const DISPLAY_HOP = 256;
  const DISPLAY_N_MELS = 96;

  /* ------------------------------------------------------------ WAV / PCM */
  function fourcc(u8, pos) {
    return String.fromCharCode(u8[pos], u8[pos + 1], u8[pos + 2], u8[pos + 3]);
  }

  function parseWav(buffer) {
    const view = new DataView(buffer);
    const u8 = new Uint8Array(buffer);
    if (u8.length < 44 || fourcc(u8, 0) !== "RIFF" || fourcc(u8, 8) !== "WAVE") {
      throw new Error("not a RIFF/WAVE file");
    }
    let pos = 12;
    let fmt = null;
    let dataOffset = -1;
    let dataSize = 0;
    while (pos + 8 <= u8.length) {
      const id = fourcc(u8, pos);
      const size = view.getUint32(pos + 4, true);
      const body = pos + 8;
      if (id === "fmt ") {
        let format = view.getUint16(body, true);
        let bits = view.getUint16(body + 14, true);
        if (format === 0xfffe && size >= 40) {
          // WAVE_FORMAT_EXTENSIBLE: настоящий формат лежит в SubFormat GUID
          format = view.getUint16(body + 24, true);
          bits = view.getUint16(body + 18, true) || bits;
        }
        fmt = {
          format: format,
          channels: view.getUint16(body + 2, true),
          sampleRate: view.getUint32(body + 4, true),
          bits: bits,
        };
      } else if (id === "data") {
        dataOffset = body;
        dataSize = Math.min(size, u8.length - body);
        break;
      }
      pos = body + size + (size & 1);
    }
    if (!fmt || dataOffset < 0 || !fmt.channels || !fmt.sampleRate) {
      throw new Error("WAV: no fmt/data chunk");
    }
    const { format, channels, sampleRate, bits } = fmt;
    const bytes = bits >> 3;
    if (!bytes || (format !== 1 && format !== 3)) {
      throw new Error("WAV: unsupported format " + format);
    }
    const block = channels * bytes;
    const frames = Math.floor(dataSize / block);
    const out = new Float32Array(frames);
    for (let i = 0; i < frames; i++) {
      let sum = 0;
      for (let c = 0; c < channels; c++) {
        const o = dataOffset + i * block + c * bytes;
        let v = 0;
        if (format === 3) {
          if (bits !== 32) throw new Error("WAV: float only 32-bit");
          v = view.getFloat32(o, true);
        } else if (bits === 8) {
          v = (u8[o] - 128) / 128;
        } else if (bits === 16) {
          v = view.getInt16(o, true) / 32768;
        } else if (bits === 24) {
          let x = u8[o] | (u8[o + 1] << 8) | (u8[o + 2] << 16);
          if (x & 0x800000) x -= 0x1000000;
          v = x / 8388608;
        } else if (bits === 32) {
          v = view.getInt32(o, true) / 2147483648;
        } else {
          throw new Error("WAV: unsupported bits " + bits);
        }
        sum += v;
      }
      out[i] = channels > 1 ? sum / channels : sum;
    }
    return { samples: out, sampleRate: sampleRate };
  }

  function resampleLinear(data, srcSr, dstSr) {
    if (srcSr === dstSr || !data.length) return data;
    const nNew = Math.round(data.length * dstSr / srcSr);
    if (nNew <= 0) return new Float32Array(0);
    if (data.length === 1) return new Float32Array(nNew).fill(data[0]);
    const out = new Float32Array(nNew);
    const last = data.length - 1;
    const denom = nNew > 1 ? nNew - 1 : 1;
    for (let i = 0; i < nNew; i++) {
      const pos = i * last / denom;
      const i0 = Math.floor(pos);
      const frac = pos - i0;
      const a = data[i0];
      const b = data[i0 + 1 <= last ? i0 + 1 : last];
      out[i] = a + (b - a) * frac;
    }
    return out;
  }

  async function decodeBufferWithWebAudio(buffer) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) throw new Error("AudioContext недоступен");
    const ctx = new AC();
    try {
      const audio = await new Promise((resolve, reject) => {
        const p = ctx.decodeAudioData(buffer.slice(0), resolve, reject);
        if (p && p.catch) p.catch(reject);
      });
      const ch = audio.numberOfChannels;
      const len = audio.length;
      const mono = new Float32Array(len);
      for (let c = 0; c < ch; c++) {
        const d = audio.getChannelData(c);
        for (let i = 0; i < len; i++) mono[i] += d[i];
      }
      if (ch > 1) for (let i = 0; i < len; i++) mono[i] /= ch;
      return { samples: resampleLinear(mono, audio.sampleRate, SR), sampleRate: SR };
    } finally {
      try { ctx.close(); } catch (e) {}
    }
  }

  async function decodeAudioBuffer(buffer) {
    try {
      const wav = parseWav(buffer);
      return {
        samples: resampleLinear(wav.samples, wav.sampleRate, SR),
        sampleRate: SR,
        source: "wav",
      };
    } catch (wavErr) {
      try {
        const dec = await decodeBufferWithWebAudio(buffer);
        return { ...dec, source: "decoded" };
      } catch (decErr) {
        throw new Error("Не удалось прочитать аудио. Поддерживается WAV (PCM), а также форматы, которые умеет декодировать браузер.");
      }
    }
  }

  /* ------------------------------------------------------------ FFT / mel */
  const fftRev = new Uint16Array(N_FFT);
  const fftBits = Math.log2(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    let r = 0;
    for (let b = 0; b < fftBits; b++) r = (r << 1) | ((i >> b) & 1);
    fftRev[i] = r;
  }
  const fftCos = new Float64Array(N_FFT / 2);
  const fftSin = new Float64Array(N_FFT / 2);
  for (let k = 0; k < N_FFT / 2; k++) {
    const ang = -2 * Math.PI * k / N_FFT;
    fftCos[k] = Math.cos(ang);
    fftSin[k] = Math.sin(ang);
  }
  const hannWindow = new Float64Array(N_FFT);
  for (let n = 0; n < N_FFT; n++) {
    hannWindow[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / (N_FFT - 1));
  }

  function fftInPlace(re, im) {
    const N = N_FFT;
    for (let i = 0; i < N; i++) {
      const j = fftRev[i];
      if (j > i) {
        const tr = re[i]; re[i] = re[j]; re[j] = tr;
        const ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    for (let size = 2; size <= N; size <<= 1) {
      const half = size >> 1;
      const step = N / size;
      for (let i = 0; i < N; i += size) {
        for (let j = 0; j < half; j++) {
          const k = j * step;
          const wr = fftCos[k];
          const wi = fftSin[k];
          const a = i + j;
          const b = a + half;
          const tr = re[b] * wr - im[b] * wi;
          const ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
  }

  function hz2mel(f) { return 2595 * Math.log10(1 + f / 700); }
  function mel2hz(m) { return 700 * (Math.pow(10, m / 2595) - 1); }

  function buildFilterbank(sr, nFft, nMels, fmin, fmax) {
    const nBins = nFft / 2 + 1;
    const melLo = hz2mel(fmin);
    const melHi = hz2mel(fmax);
    const bins = [];
    for (let i = 0; i < nMels + 2; i++) {
      const mel = melLo + (melHi - melLo) * i / (nMels + 1);
      const hz = mel2hz(mel);
      bins.push(Math.min(nFft / 2, Math.max(0, Math.floor((nFft + 1) * hz / sr))));
    }
    const filters = [];
    for (let m = 1; m <= nMels; m++) {
      let lo = bins[m - 1], ce = bins[m], hi = bins[m + 1];
      if (ce === lo) ce = lo + 1;
      if (hi <= ce) hi = ce + 1;
      const sparse = [];
      const n1 = ce - lo;
      for (let k = 0; k < n1; k++) {
        const bin = lo + k;
        if (bin < nBins) sparse.push(bin, k / n1);
      }
      const n2 = hi - ce;
      for (let k = 0; k < n2; k++) {
        const bin = ce + k;
        if (bin < nBins) sparse.push(bin, 1 - k / n2);
      }
      filters.push(sparse);
    }
    return filters;
  }

  const FILTERS_64 = buildFilterbank(SR, N_FFT, N_MELS, FMIN, FMAX);
  const FILTERS_96 = buildFilterbank(SR, N_FFT, DISPLAY_N_MELS, FMIN, FMAX);

  function reflectIndex(idx, len) {
    if (len <= 1) return 0;
    const period = 2 * (len - 1);
    let x = idx % period;
    if (x < 0) x += period;
    return x < len ? x : period - x;
  }

  /**
   * Мел-спектрограмма (мощность). Возвращает {data: Float32Array(nMels*nFrames), nMels, nFrames}.
   * data[m * nFrames + t].
   */
  function melPower(signal, filters, nMels, hop) {
    const len = signal.length;
    const pad = N_FFT / 2;
    const padded = new Float32Array(len + 2 * pad);
    for (let i = 0; i < pad; i++) {
      padded[i] = signal[reflectIndex(pad - i, len)];
      padded[pad + len + i] = signal[reflectIndex(len - 2 - i, len)];
    }
    padded.set(signal, pad);
    let nFrames = 1 + Math.floor((padded.length - N_FFT) / hop);
    if (nFrames <= 0) {
      nFrames = 1;
    }
    const out = new Float32Array(nMels * nFrames);
    const re = new Float64Array(N_FFT);
    const im = new Float64Array(N_FFT);
    const power = new Float64Array(N_FFT / 2 + 1);
    for (let f = 0; f < nFrames; f++) {
      const start = f * hop;
      for (let i = 0; i < N_FFT; i++) {
        const idx = start + i;
        re[i] = (idx < padded.length ? padded[idx] : 0) * hannWindow[i];
        im[i] = 0;
      }
      fftInPlace(re, im);
      for (let k = 0; k <= N_FFT / 2; k++) {
        power[k] = re[k] * re[k] + im[k] * im[k];
      }
      for (let m = 0; m < nMels; m++) {
        const sp = filters[m];
        let sum = 0;
        for (let j = 0; j < sp.length; j += 2) {
          sum += sp[j + 1] * power[sp[j]];
        }
        out[m * nFrames + f] = sum;
      }
    }
    return { data: out, nMels, nFrames };
  }

  function toDbShift(spec) {
    const a = spec.data;
    const n = a.length;
    const amin = 1e-10;
    const db = new Float32Array(n);
    let maxDb = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = 10 * Math.log10(Math.max(a[i], amin));
      db[i] = v;
      if (v > maxDb) maxDb = v;
    }
    const low = maxDb - 80;
    for (let i = 0; i < n; i++) {
      const v = db[i] < low ? low : db[i];
      db[i] = v - maxDb; // [-80, 0]
    }
    return db;
  }

  /* ------------------------------------------------------------ ONNX model */
  let sessionPromise = null;
  let session = null;
  let ortReady = false;

  async function loadModel() {
    if (session) return session;
    if (sessionPromise) return sessionPromise;
    sessionPromise = (async () => {
      if (!window.ort) throw new Error("ONNX Runtime Web не загрузился");
      const ort = window.ort;
      ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
      ort.env.wasm.numThreads = 1;
      ort.env.logLevel = "error";
      const res = await fetch("models/bird_cnn.onnx", { cache: "no-store" });
      if (!res.ok) throw new Error("Не удалось загрузить модель: HTTP " + res.status);
      const buf = await res.arrayBuffer();
      session = await ort.InferenceSession.create(new Uint8Array(buf), {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      ortReady = true;
      return session;
    })().catch((err) => {
      sessionPromise = null;
      throw err;
    });
    return sessionPromise;
  }

  function softmax(logits) {
    let mx = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
    const ex = new Float64Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const v = Math.exp(logits[i] - mx);
      ex[i] = v;
      sum += v;
    }
    for (let i = 0; i < ex.length; i++) ex[i] /= sum;
    return ex;
  }

  function topN(probs, species, n) {
    const order = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]).slice(0, n);
    return order.map((i) => ({ species: species[i], prob: +probs[i].toFixed(3) }));
  }

  function makeInput(S, nFrames, start) {
    const nf = N_FRAMES;
    const input = new Float32Array(N_MELS * nf);
    for (let m = 0; m < N_MELS; m++) {
      const src = m * nFrames;
      const dst = m * nf;
      for (let t = 0; t < nf; t++) {
        const idx = start + t;
        let v;
        if (idx < nFrames) {
          v = S[src + idx];
          if (v > 0) v = 0;
          else if (v < -80) v = -80;
        } else {
          v = 0; // как np.pad(..., 0) в infer.py
        }
        input[dst + t] = (v + 80) / 80;
      }
    }
    return input;
  }

  async function predictTimeline(modelSpectrogram, species, duration) {
    const sess = await loadModel();
    const ort = window.ort;
    const S = toDbShift(modelSpectrogram);
    const nFrames = modelSpectrogram.nFrames;
    const stepFrames = Math.max(1, Math.floor(STEP_SECONDS * SR / HOP));
    const lastStart = Math.max(nFrames - N_FRAMES, 0);
    const starts = [];
    for (let st = 0; st < lastStart + stepFrames; st += stepFrames) starts.push(st);
    if (!starts.length) starts.push(0);
    const windows = [];
    for (let wi = 0; wi < starts.length; wi++) {
      const input = makeInput(S, nFrames, starts[wi]);
      const tensor = new ort.Tensor("float32", input, [1, 1, N_MELS, N_FRAMES]);
      const out = await sess.run({ input: tensor });
      const logits = out.logits.data;
      const probs = softmax(logits);
      const rounded = Array.from(probs, (v) => +v.toFixed(4));
      windows.push({
        t: +(starts[wi] * HOP / SR).toFixed(2),
        probs: rounded,
        top: topN(probs, species, 3),
      });
    }
    return {
      species: species,
      duration: +duration.toFixed(2),
      window: SECONDS,
      step: STEP_SECONDS,
      windows: windows,
    };
  }

  /* ------------------------------------------------------------ spectrogram image */
  const CMAP = [
    [0.00, 10, 8, 40],
    [0.25, 60, 20, 110],
    [0.50, 150, 40, 110],
    [0.75, 230, 90, 60],
    [1.00, 255, 240, 170],
  ];

  function colorAt(v) {
    v = Math.max(0, Math.min(1, v));
    for (let i = 0; i < CMAP.length - 1; i++) {
      const a = CMAP[i], b = CMAP[i + 1];
      if (v >= a[0] && v <= b[0]) {
        const k = (v - a[0]) / (b[0] - a[0]);
        return [
          a[1] + (b[1] - a[1]) * k,
          a[2] + (b[2] - a[2]) * k,
          a[3] + (b[3] - a[3]) * k,
        ];
      }
    }
    return [255, 240, 170];
  }

  function percentile(arr, p) {
    if (!arr.length) return 0;
    const pos = (arr.length - 1) * p / 100;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    const frac = pos - lo;
    if (lo === hi) return arr[lo];
    return arr[lo] * (1 - frac) + arr[hi] * frac;
  }

  function renderSpectrogram(canvas, mel) {
    const S = toDbShift(mel);
    const n = S.length;
    const sorted = Float32Array.from(S).sort();
    const lo = percentile(sorted, 2);
    const hi = percentile(sorted, 99.5);
    const span = hi - lo || 1e-9;
    const mels = mel.nMels;
    const frames = mel.nFrames;
    const off = document.createElement("canvas");
    off.width = frames;
    off.height = mels;
    const octx = off.getContext("2d");
    const img = octx.createImageData(frames, mels);
    const d = img.data;
    for (let m = 0; m < mels; m++) {
      const row = mels - 1 - m; // высокие частоты сверху
      const src = m * frames;
      for (let t = 0; t < frames; t++) {
        let v = (S[src + t] - lo) / span;
        v = Math.max(0, Math.min(1, v));
        v = Math.pow(v, 1.3);
        const c = colorAt(v);
        const p = (row * frames + t) * 4;
        d[p] = c[0]; d[p + 1] = c[1]; d[p + 2] = c[2]; d[p + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    const W = canvas.width, H = canvas.height;
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(off, 0, 0, frames, mels, 0, 0, W, H);
  }

  /* ------------------------------------------------------------ public API */
  /**
   * Полный анализ PCM-сигнала (Float32, 32 кГц, моно).
   * @returns {{timeline: object, duration: number, ms: object}}
   */
  async function analyzeSamples(samples, species, opts) {
    opts = opts || {};
    const t0 = performance.now();
    const duration = samples.length / SR;
    const modelMel = melPower(samples, FILTERS_64, N_MELS, HOP);
    const t1 = performance.now();
    const timeline = await predictTimeline(modelMel, species, duration);
    const t2 = performance.now();
    if (opts.canvas) {
      const dispMel = melPower(samples, FILTERS_96, DISPLAY_N_MELS, DISPLAY_HOP);
      renderSpectrogram(opts.canvas, dispMel);
    }
    const t3 = performance.now();
    return {
      timeline: timeline,
      duration: duration,
      ms: {
        mel: Math.round(t1 - t0),
        model: Math.round(t2 - t1),
        image: Math.round(t3 - t2),
        total: Math.round(t3 - t0),
      },
    };
  }

  async function analyzeBuffer(buffer, species, opts) {
    const decoded = await decodeAudioBuffer(buffer);
    const res = await analyzeSamples(decoded.samples, species, opts);
    return { ...res, source: decoded.source, samples: decoded.samples };
  }

  window.BirdVoiceAI = {
    SR, N_FFT, HOP, N_MELS, N_FRAMES, SECONDS,
    parseWav,
    resampleLinear,
    decodeAudioBuffer,
    melPower,
    toDbShift,
    loadModel,
    predictTimeline,
    renderSpectrogram,
    analyzeSamples,
    analyzeBuffer,
    get isModelReady() { return Boolean(session); },
  };
})();
