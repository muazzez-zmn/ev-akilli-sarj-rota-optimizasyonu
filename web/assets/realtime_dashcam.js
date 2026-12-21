/* ============================================================================
 * YolEnerji v5 — Gerçek Zamanlı Aktif Kamera, Çoklu Kare Takip, Dashcam HUD,
 * Türkçe TTS/Audio Uyarı, Canlı GPS & Kitle Haritası, Kapalı-Döngü SoC ve
 * Jüri Savunma Sürüş Simülatörü (Issues #46, #47, #48, #49, #50, #51)
 * ============================================================================ */
(function () {
  'use strict';

  const el = id => document.getElementById(id);

  // ---------------- STATE ----------------
  const state = {
    running: false,
    source: 'real_rdd_video', // real_rdd_video | camera | sim_toros | sim_bolu | sim_night | video_file
    targetFps: 8,
    alertMode: 'all', // all | critical | mute
    roiTopY: 0.48,
    sessionId: 'sess_' + Math.random().toString(36).slice(2, 10),
    stream: null,
    wakeLock: null,
    loopTimer: null,
    simAnimId: null,
    simTime: 0,
    simObjects: [],
    frameCount: 0,
    fpsWindowStart: performance.now(),
    measuredFps: 0,
    lastLatencyMs: 0,
    inFlight: false,
    autoReportsSent: 0,
    offlineQueueKey: 'yolenerji_offline_hazards_v5',
    lastAlertTimes: {},
    lastLookaheadAlertIds: new Set(),
    lastLookaheadPoll: 0,
    lastClosedLoopEval: 0,
    lastReroutePromptTs: 0,
    rerouteCountdownTimer: null,
    rollingRdiBuf: [],
    liveSegments: [],
    gpsWatchId: null,
    gps: { lat: null, lon: null, speedKmh: 84, heading: 95, accuracy: 12, currentKm: 0 },
    vehicleMarker: null,
    audioCtx: null,
    ortSession: null,
    ortChecked: false,
    isFullscreenHud: false,
  };

  const DAMAGE_COLORS = {
    D00: '#f59e0b',
    D10: '#f97316',
    D20: '#ea580c',
    D40: '#ef4444',
  };

  // ---------------- AUDIO & TURKISH TTS ENGINE (Issue #48) ----------------
  function ensureAudioCtx() {
    if (!state.audioCtx && (window.AudioContext || window.webkitAudioContext)) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new Ctx();
    }
    if (state.audioCtx && state.audioCtx.state === 'suspended') {
      state.audioCtx.resume().catch(() => {});
    }
    return state.audioCtx;
  }

  function playAlertTone(severity) {
    if (state.alertMode === 'mute') return;
    if (state.alertMode === 'critical' && severity !== 'critical') return;
    try {
      const ctx = ensureAudioCtx();
      if (!ctx) return;
      const now = ctx.currentTime;
      const playBeep = (freq, startOffset, dur, gainVal) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = severity === 'critical' ? 'sawtooth' : 'sine';
        osc.frequency.setValueAtTime(freq, now + startOffset);
        gain.gain.setValueAtTime(0.001, now + startOffset);
        gain.gain.exponentialRampToValueAtTime(gainVal, now + startOffset + 0.012);
        gain.gain.exponentialRampToValueAtTime(0.001, now + startOffset + dur);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + startOffset);
        osc.stop(now + startOffset + dur + 0.02);
      };
      if (severity === 'critical') {
        playBeep(980, 0.0, 0.13, 0.18);
        playBeep(1180, 0.16, 0.16, 0.22);
      } else if (severity === 'warn') {
        playBeep(720, 0.0, 0.14, 0.12);
      } else {
        playBeep(520, 0.0, 0.10, 0.08);
      }
    } catch (_e) {}
  }

  let currentSpeechPriority = -1;
  function speakTurkish(text, priority, severity) {
    if (state.alertMode === 'mute') return;
    if (state.alertMode === 'critical' && severity !== 'critical') return;
    playAlertTone(severity);
    if (!('speechSynthesis' in window)) return;
    try {
      if (window.speechSynthesis.speaking) {
        if (priority > currentSpeechPriority) {
          window.speechSynthesis.cancel();
        } else {
          return;
        }
      }
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = 'tr-TR';
      utter.rate = severity === 'critical' ? 1.12 : 1.03;
      utter.pitch = severity === 'critical' ? 1.06 : 1.0;
      currentSpeechPriority = priority;
      utter.onend = () => { currentSpeechPriority = -1; };
      utter.onerror = () => { currentSpeechPriority = -1; };
      window.speechSynthesis.speak(utter);
    } catch (_e) {}
  }

  function showHudAlert(message, severity, code) {
    const banners = [el('live-alert-banner'), el('hud-alert-banner')].filter(Boolean);
    banners.forEach(b => {
      b.className = 'live-alert-banner ' + severity;
      b.innerHTML = '<strong>' + (severity === 'critical' ? '🚨 KRİTİK UYARI' : (severity === 'warn' ? '⚠ YOL UYARISI' : 'ⓘ BİLGİ')) +
        (code ? ' [' + code + ']' : '') + ':</strong> ' + message;
      b.style.display = 'flex';
    });
    clearTimeout(showHudAlert._t);
    showHudAlert._t = setTimeout(() => {
      banners.forEach(b => { b.style.display = 'none'; });
    }, 4500);
  }

  function triggerDriverAlert(alertObj) {
    const code = alertObj.code || 'INFO';
    const now = performance.now();
    const cooldownMs = code === 'D40' ? 3500 : 5500;
    if (state.lastAlertTimes[code] && (now - state.lastAlertTimes[code]) < cooldownMs) return;
    state.lastAlertTimes[code] = now;

    const sev = (code === 'D40' || code === 'SPEED_OVER') ? 'critical' : ((code === 'D20' || code === 'LOOKAHEAD') ? 'warn' : 'info');
    const prio = alertObj.priority_rank || (sev === 'critical' ? 100 : 60);
    showHudAlert(alertObj.message_tr, sev, code);
    speakTurkish(alertObj.message_tr, prio, sev);
  }

  // ---------------- OPTIONAL CLIENT-SIDE ONNX RUNTIME WEB (Issue #46) ----------------
  async function tryInitBrowserOnnx() {
    if (state.ortChecked) return state.ortSession;
    state.ortChecked = true;
    if (typeof window.ort === 'undefined') return null;
    try {
      const head = await fetch('/assets/models/yolov8s_rdd.onnx', { method: 'HEAD' });
      if (!head.ok) return null;
      const providers = ('gpu' in navigator) ? ['webgpu', 'wasm'] : ['wasm'];
      state.ortSession = await window.ort.InferenceSession.create('/assets/models/yolov8s_rdd.onnx', {
        executionProviders: providers,
      });
      return state.ortSession;
    } catch (_e) {
      return null;
    }
  }

  // ---------------- OFFLINE HAZARD QUEUE & AUTO-REPORTING (Issue #49) ----------------
  function loadOfflineQueue() {
    try { return JSON.parse(localStorage.getItem(state.offlineQueueKey) || '[]'); }
    catch (_e) { return []; }
  }
  function saveOfflineQueue(items) {
    try { localStorage.setItem(state.offlineQueueKey, JSON.stringify(items.slice(-50))); }
    catch (_e) {}
  }

  async function flushOfflineQueue() {
    if (!navigator.onLine) return;
    const q = loadOfflineQueue();
    if (!q.length) return;
    const remaining = [];
    for (const item of q) {
      try {
        const r = await fetch('/api/hazards', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(item),
        });
        if (!r.ok) remaining.push(item);
      } catch (_e) {
        remaining.push(item);
      }
    }
    saveOfflineQueue(remaining);
  }

  async function submitConfirmedHazardAuto(alertObj, rdi, speedLimit) {
    const app = window.YorungeApp;
    if (!app) return;
    const scenario = app.activeHazardScenario();
    const km = Math.max(0, Number(state.gps.currentKm || 12));
    const payload = {
      scenario,
      start_km: Number(km.toFixed(1)),
      end_km: Number((km + 1.5).toFixed(1)),
      rdi: Math.max(0.25, Math.min(1.0, Number(rdi || 0.55))),
      speed_limit_kmh: speedLimit || null,
      lat: state.gps.lat,
      lon: state.gps.lon,
      heading: state.gps.heading,
      damage_classes: alertObj.code || 'D40',
      label: 'Canlı Kamera: ' + (alertObj.label_tr || 'Yol Hasarı'),
      source: 'realtime-dashcam-v5',
      confidence: Math.min(0.95, 0.72 + (alertObj.priority_score || 0.2) * 0.2),
    };

    if (!navigator.onLine) {
      const q = loadOfflineQueue();
      q.push(payload);
      saveOfflineQueue(q);
      return;
    }
    try {
      const r = await fetch('/api/hazards', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (r.ok) {
        state.autoReportsSent += 1;
        updateTelemetryUI();
        app.loadHazards();
        app.loadHealth();
      }
    } catch (_e) {
      const q = loadOfflineQueue();
      q.push(payload);
      saveOfflineQueue(q);
    }
  }

  // ---------------- LIVE GPS & PROACTIVE LOOK-AHEAD (Issue #49) ----------------
  function updateMapVehicleMarker(lat, lon) {
    const app = window.YorungeApp;
    if (!app || !app.getMap() || lat == null || lon == null) return;
    const map = app.getMap();
    if (!state.vehicleMarker) {
      state.vehicleMarker = L.marker([lat, lon], {
        zIndexOffset: 900,
        icon: L.divIcon({
          className: '',
          html: '<div style="width:18px;height:18px;border-radius:50%;background:#2563eb;border:3px solid #fff;box-shadow:0 0 0 6px rgba(37,99,235,.28)"></div>',
          iconSize: [18, 18], iconAnchor: [9, 9],
        }),
      }).addTo(map);
    } else {
      state.vehicleMarker.setLatLng([lat, lon]);
    }
  }

  async function pollLookaheadHazards() {
    const now = performance.now();
    if (now - state.lastLookaheadPoll < 3500) return;
    state.lastLookaheadPoll = now;
    const app = window.YorungeApp;
    if (!app) return;
    const data = app.getLastData();
    try {
      const r = await fetch('/api/hazards/lookahead', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          scenario: app.activeHazardScenario(),
          lat: state.gps.lat,
          lon: state.gps.lon,
          heading: state.gps.heading,
          current_km: state.gps.currentKm,
          route_geometry: data?.geometry || [],
          total_route_km: data?.meta?.route_km || data?.chosen?.km || null,
          lookahead_min_m: 100,
          lookahead_max_m: 550,
        }),
      });
      if (!r.ok) return;
      const d = await r.json();
      if (d.matched && d.matched.matched_km != null) {
        state.gps.currentKm = d.matched.matched_km;
      }
      (d.upcoming_hazards || []).forEach(uh => {
        const key = String(uh.id || uh.start_km);
        if (!state.lastLookaheadAlertIds.has(key)) {
          state.lastLookaheadAlertIds.add(key);
          triggerDriverAlert({
            code: 'LOOKAHEAD',
            priority_rank: 85,
            message_tr: uh.message_tr,
          });
        }
      });
    } catch (_e) {}
  }

  // ---------------- CLOSED-LOOP DYNAMIC SoC & RE-ROUTING (Issue #50) ----------------
  function showRerouteCard(evalRes) {
    const cards = [el('live-reroute-card'), el('hud-reroute-card')].filter(Boolean);
    let secs = 10;
    const renderCards = () => {
      cards.forEach(c => {
        c.style.display = 'flex';
        const txt = c.querySelector('.reroute-msg');
        const cd = c.querySelector('.reroute-cd');
        if (txt) txt.textContent = evalRes.reason_tr;
        if (cd) cd.textContent = secs + ' sn';
      });
    };
    renderCards();
    speakTurkish('Bozuk yol nedeniyle batarya menzili azaldı. Alternatif rota önerisi hazır.', 75, 'warn');
    clearInterval(state.rerouteCountdownTimer);
    state.rerouteCountdownTimer = setInterval(() => {
      secs -= 1;
      if (secs <= 0) {
        clearInterval(state.rerouteCountdownTimer);
        cards.forEach(c => { c.style.display = 'none'; });
      } else {
        renderCards();
      }
    }, 1000);
  }

  async function evaluateClosedLoop(confirmedRdi, speedLimit) {
    state.rollingRdiBuf.push(confirmedRdi);
    if (state.rollingRdiBuf.length > 20) state.rollingRdiBuf.shift();
    const now = performance.now();
    if (now - state.lastClosedLoopEval < 5500 || state.rollingRdiBuf.length < 4) return;
    state.lastClosedLoopEval = now;

    const sorted = [...state.rollingRdiBuf].sort((a, b) => a - b);
    const mean = sorted.reduce((s, v) => s + v, 0) / sorted.length;
    const p75 = sorted[Math.floor(sorted.length * 0.75)] || mean;
    const rollingRdi = Math.min(1, 0.5 * mean + 0.5 * p75);
    if (rollingRdi < 0.22) return;

    const km = Math.max(0, Number(state.gps.currentKm || 20));
    state.liveSegments = [{
      start_km: km,
      end_km: km + 28,
      rdi: rollingRdi,
      speed_limit_kmh: speedLimit || null,
      lat: state.gps.lat,
      lon: state.gps.lon,
      label: 'Canlı Kamera Penceresi',
    }];

    const app = window.YorungeApp;
    if (!app) return;
    const lp = app.getLastPayload() || {};
    const ld = app.getLastData() || {};
    try {
      const r = await fetch('/api/closed-loop/evaluate', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          scenario: lp.scenario === '__custom__' ? '' : (lp.scenario || 'istanbul-ankara'),
          origin_city: lp.origin_city || '',
          dest_city: lp.dest_city || '',
          vehicle: lp.vehicle || 'togg_t10x_v2',
          soc: lp.soc || 75,
          arrival_floor: lp.arrival_floor || 15,
          base_arrival_soc: ld.chosen ? ld.chosen.arrival_soc : null,
          live_segments: state.liveSegments,
          last_reroute_ts: state.lastReroutePromptTs ? state.lastReroutePromptTs / 1000 : null,
          cooldown_sec: 45,
        }),
      });
      if (!r.ok) return;
      const res = await r.json();
      const socSign = res.delta_soc_pct > 0 ? '-' : '+';
      const socTxt = (res.delta_kwh >= 0 ? '+' : '') + res.delta_kwh.toFixed(2) + ' kWh (' + socSign + '%' + Math.abs(res.delta_soc_pct).toFixed(1) + ' SoC)';
      if (el('live-soc-impact')) el('live-soc-impact').textContent = socTxt;
      if (el('hud-soc-impact')) el('hud-soc-impact').textContent = 'Varış ~%' + res.estimated_arrival_soc + ' (' + socTxt + ')';
      if (res.reroute_recommended) {
        state.lastReroutePromptTs = performance.now();
        showRerouteCard(res);
      }
    } catch (_e) {}
  }

  // ---------------- DASHCAM VIDEO + GPS DRIVING SIMULATOR (Issue #51) ----------------
  function initSimScene(mode) {
    state.simTime = 0;
    state.simObjects = [];
    const app = window.YorungeApp;
    const geom = app?.getLastData()?.geometry || [[40.73, 31.60], [40.74, 31.68], [40.72, 31.76]];
    state.gps.lat = geom[0][0];
    state.gps.lon = geom[0][1];
    state.gps.currentKm = 0;
    state.gps.speedKmh = mode === 'sim_toros' ? 76 : (mode === 'sim_night' ? 68 : 88);
  }

  function renderSimulatorFrame(simCanvas, mode) {
    const ctx = simCanvas.getContext('2d');
    const w = simCanvas.width, h = simCanvas.height;
    const t = state.simTime;
    const isNight = mode === 'sim_night';
    const isToros = mode === 'sim_toros';

    // Gökyüzü ve ufuk
    const horizon = Math.round(h * 0.44);
    ctx.fillStyle = isNight ? '#090d16' : (isToros ? '#9db6cb' : '#8aa5b8');
    ctx.fillRect(0, 0, w, horizon);

    // Yan arazi
    ctx.fillStyle = isNight ? '#0f1612' : '#5e7355';
    ctx.fillRect(0, horizon, w, h - horizon);

    // Perspektif asfalt yol
    ctx.fillStyle = isNight ? '#1b1f26' : '#7a8088';
    ctx.beginPath();
    ctx.moveTo(w * 0.40, horizon);
    ctx.lineTo(w * 0.60, horizon);
    ctx.lineTo(w * 0.96, h);
    ctx.lineTo(w * 0.04, h);
    ctx.closePath();
    ctx.fill();

    // Gece far konisi
    if (isNight) {
      const grad = ctx.createRadialGradient(w * 0.5, h * 0.95, 20, w * 0.5, h * 0.68, w * 0.45);
      grad.addColorStop(0, 'rgba(255, 248, 210, 0.20)');
      grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, horizon, w, h - horizon);
    }

    // Şerit çizgileri
    ctx.strokeStyle = isNight ? '#7c8594' : '#e5e7eb';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(w * 0.41, horizon); ctx.lineTo(w * 0.08, h);
    ctx.moveTo(w * 0.59, horizon); ctx.lineTo(w * 0.92, h);
    ctx.stroke();

    // Hareketli orta kesik çizgi
    ctx.strokeStyle = isNight ? '#b59d3a' : '#facc15';
    ctx.lineWidth = 4;
    const dashPhase = (t * 2.4) % 1;
    for (let i = 0; i < 6; i++) {
      const p0 = ((i + dashPhase) / 6);
      const p1 = Math.min(1, p0 + 0.09);
      const y0 = horizon + p0 * p0 * (h - horizon);
      const y1 = horizon + p1 * p1 * (h - horizon);
      ctx.beginPath();
      ctx.moveTo(w * 0.5, y0);
      ctx.lineTo(w * 0.5, y1);
      ctx.stroke();
    }

    // Yaklaşan gerçekçi yüksek kontrastlı çukur (D40) / çatlak (D20) nesneleri
    const maxObjs = isToros ? 4 : 3;
    if (state.simObjects.length < maxObjs && (state.simObjects.length < 2 || Math.random() < 0.09)) {
      state.simObjects.push({
        z: 0.22 + Math.random() * 0.12,
        laneOffset: (Math.random() - 0.5) * 0.44,
        kind: isToros ? (Math.random() < 0.78 ? 'D40' : 'D20') : (Math.random() < 0.45 ? 'D40' : 'D20'),
      });
    }

    for (let i = state.simObjects.length - 1; i >= 0; i--) {
      const obj = state.simObjects[i];
      obj.z += 0.011;
      if (obj.z > 1.05) {
        state.simObjects.splice(i, 1);
        continue;
      }
      const p = obj.z * obj.z;
      const y = horizon + 18 + p * (h - horizon - 22);
      const roadHalfW = (w * 0.12) + p * (w * 0.36);
      const cx = w * 0.5 + obj.laneOffset * roadHalfW;
      const rw = 36 + p * 125;
      const rh = 16 + p * 56;

      if (obj.kind === 'D40') {
        // Yüksek kontrastlı derin çukur krateri + kırık asfalt kenarı
        ctx.fillStyle = isNight ? '#040507' : '#0b0d11';
        ctx.strokeStyle = isNight ? '#64748b' : '#f8fafc';
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.ellipse(cx, y, rw * 0.58, rh * 0.58, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        // Çukur içi agregat / kenar kırıkları
        ctx.strokeStyle = isNight ? '#475569' : '#e2e8f0';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx - rw * 0.45, y - rh * 0.15);
        ctx.lineTo(cx + rw * 0.40, y + rh * 0.20);
        ctx.moveTo(cx - rw * 0.20, y + rh * 0.35);
        ctx.lineTo(cx + rw * 0.30, y - rh * 0.30);
        ctx.stroke();
      } else {
        // Timsah çatlağı ağı (D20)
        ctx.strokeStyle = isNight ? '#07090d' : '#090b0f';
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(cx - rw * 0.65, y);
        ctx.lineTo(cx - rw * 0.10, y + rh * 0.32);
        ctx.lineTo(cx + rw * 0.60, y - rh * 0.22);
        ctx.moveTo(cx - rw * 0.35, y - rh * 0.35);
        ctx.lineTo(cx + rw * 0.35, y + rh * 0.35);
        ctx.stroke();
        ctx.strokeStyle = '#f1f5f9';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx - rw * 0.55, y - 5);
        ctx.lineTo(cx + rw * 0.45, y + 7);
        ctx.stroke();
      }
    }

    // Senkronize GPS ilerlemesi (aktif rota geometrisi boyunca)
    const app = window.YorungeApp;
    const geom = app?.getLastData()?.geometry || [];
    const totalKm = app?.getLastData()?.meta?.route_km || 450;
    if (geom.length >= 2) {
      const frac = ((t * 0.012) % 0.85);
      const idx = Math.min(geom.length - 2, Math.floor(frac * (geom.length - 1)));
      state.gps.lat = geom[idx][0];
      state.gps.lon = geom[idx][1];
      state.gps.currentKm = frac * totalKm;
      updateMapVehicleMarker(state.gps.lat, state.gps.lon);
    }

    state.simTime += 1 / 30;
  }

  // ---------------- OVERLAY RENDERING (Issue #46, #47, #48) ----------------
  function drawOverlay(canvas, resp) {
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // 1) Kalibre edilebilir yamuk (trapezoid) aktif şerit ROI poligonu
    const roi = resp?.tracker?.roi?.polygon || [
      [0.34, state.roiTopY], [0.66, state.roiTopY], [0.94, 0.99], [0.06, 0.99]
    ];
    ctx.save();
    ctx.beginPath();
    roi.forEach((pt, idx) => {
      const px = pt[0] * w, py = pt[1] * h;
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fillStyle = 'rgba(16, 185, 129, 0.09)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.78)';
    ctx.lineWidth = 2;
    ctx.setLineDash([7, 5]);
    ctx.stroke();
    ctx.restore();

    // 2) Takip edilen tespit kutuları + track_id + mesafe bölgesi etiketi
    const tracks = resp?.tracker?.tracks || [];
    tracks.forEach(tr => {
      const [x1, y1, x2, y2] = tr.bbox;
      const px = x1 * w, py = y1 * h, pw = (x2 - x1) * w, ph = (y2 - y1) * h;
      const col = !tr.in_roi ? '#94a3b8' : (DAMAGE_COLORS[tr.code] || '#ef4444');
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = tr.confirmed ? 3 : 1.5;
      if (!tr.confirmed) ctx.setLineDash([4, 3]);
      ctx.strokeRect(px, py, pw, ph);

      const zLbl = tr.distance_zone === 'kritik' ? 'YAKIN' : (tr.distance_zone === 'orta' ? 'ORTA' : 'UZAK');
      const tag = '#' + tr.track_id + ' ' + tr.code + ' · ' + zLbl +
        (tr.confirmed ? ' ✓' : ' (' + tr.hits + '/3)') + (!tr.in_roi ? ' [YAN]' : '');
      ctx.font = 'bold 12px Manrope, sans-serif';
      const tw = ctx.measureText(tag).width + 10;
      const ty = Math.max(4, py - 20);
      ctx.fillStyle = col;
      ctx.fillRect(px, ty, tw, 18);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(tag, px + 5, ty + 13);
      ctx.restore();
    });
  }

  function updateTelemetryUI(resp) {
    const rdiPct = resp ? Math.round((resp.tracker?.confirmed_rdi ?? resp.rdi ?? 0) * 100) : 0;
    const risk = resp?.tracker?.confirmed_risk_level || resp?.risk_level || 'düşük';
    const spdLim = resp?.tracker?.stable_speed_limit_kmh || resp?.detected_speed_limit_kmh;
    const q = resp?.quality;

    const set = (id, val) => { const n = el(id); if (n) n.textContent = val; };
    set('live-fps', state.measuredFps.toFixed(1) + ' FPS');
    set('live-latency', state.lastLatencyMs.toFixed(0) + ' ms');
    set('live-rdi', '%' + rdiPct + ' (' + risk + ')');
    set('live-reports', String(state.autoReportsSent));
    set('live-gps-km', 'km ' + (state.gps.currentKm || 0).toFixed(1));
    set('live-backend', resp?.backend || 'Hazır');

    // Fullscreen HUD senkronizasyonu
    set('hud-rdi', '%' + rdiPct);
    set('hud-speed', Math.round(state.gps.speedKmh || 0) + ' km/s');
    set('hud-limit', spdLim ? String(Math.round(spdLim)) : '—');
    set('hud-fps', state.measuredFps.toFixed(1) + ' FPS · ' + state.lastLatencyMs.toFixed(0) + ' ms');

    const rdiBar = el('hud-rdi-bar');
    if (rdiBar) {
      rdiBar.style.width = Math.min(100, rdiPct) + '%';
      rdiBar.style.background = rdiPct >= 52 ? '#ef4444' : (rdiPct >= 22 ? '#f59e0b' : '#10b981');
    }

    if (q) {
      const visText = q.degraded_visibility ? ('⚠ ' + q.notice_tr) : ('✓ ' + q.notice_tr);
      set('live-visibility', visText);
      set('hud-visibility', visText);
    }
  }

  // ---------------- MAIN FRAME CAPTURE & STREAM LOOP (Issue #46) ----------------
  const captureCanvas = document.createElement('canvas');
  captureCanvas.width = 320;
  captureCanvas.height = 200;
  const captureCtx = captureCanvas.getContext('2d');

  async function processSingleFrame() {
    if (!state.running || state.inFlight) return;
    const video = el('live-video');
    const simCanvas = el('sim-canvas');
    const isSim = state.source.startsWith('sim_');
    const srcEl = isSim ? simCanvas : video;
    if (!srcEl) return;
    if (!isSim && (!video.videoWidth || video.readyState < 2)) return;

    state.inFlight = true;
    const t0 = performance.now();
    try {
      captureCtx.drawImage(srcEl, 0, 0, captureCanvas.width, captureCanvas.height);
      const blob = await new Promise(resolve => captureCanvas.toBlob(resolve, 'image/jpeg', 0.68));
      if (!blob) return;

      const qs = new URLSearchParams({
        backend: isSim ? 'heuristic' : 'auto',
        session_id: state.sessionId,
        roi_top_y: String(state.roiTopY),
      });
      // Gerçek RDD2022 video akışında GPS'i aktif rota geometrisi boyunca ilerlet
      if (state.source === 'real_rdd_video') {
        const app = window.YorungeApp;
        const geom = app?.getLastData()?.geometry || [];
        const totalKm = app?.getLastData()?.meta?.route_km || 450;
        if (geom.length >= 2) {
          state.simTime += 0.25;
          const frac = ((state.simTime * 0.015) % 0.85);
          const idx = Math.min(geom.length - 2, Math.floor(frac * (geom.length - 1)));
          state.gps.lat = geom[idx][0];
          state.gps.lon = geom[idx][1];
          state.gps.currentKm = frac * totalKm;
          state.gps.speedKmh = 78;
          updateMapVehicleMarker(state.gps.lat, state.gps.lon);
        }
      }
      const res = await fetch('/api/detect-road-stream?' + qs.toString(), {
        method: 'POST',
        headers: { 'Content-Type': 'image/jpeg' },
        body: blob,
      });
      if (!res.ok) return;
      const data = await res.json();
      state.lastLatencyMs = performance.now() - t0;

      // FPS hesabı
      state.frameCount += 1;
      const dt = (performance.now() - state.fpsWindowStart) / 1000;
      if (dt >= 1.0) {
        state.measuredFps = state.frameCount / dt;
        state.frameCount = 0;
        state.fpsWindowStart = performance.now();
      }

      drawOverlay(el('live-overlay'), data);
      if (state.isFullscreenHud) {
        const hudFeed = el('hud-feed-canvas');
        if (hudFeed) {
          hudFeed.getContext('2d').drawImage(srcEl, 0, 0, hudFeed.width, hudFeed.height);
        }
        drawOverlay(el('hud-overlay'), data);
      }

      updateTelemetryUI(data);

      // Yeni onaylı uyarılar (N-of-M + ROI) -> Sesli/Görsel Uyarı + Otomatik Kitle Haritası
      const alerts = data.tracker?.new_alerts || [];
      alerts.forEach(a => {
        triggerDriverAlert(a);
        if (a.code === 'D40' || a.code === 'D20') {
          submitConfirmedHazardAuto(a, data.tracker?.confirmed_rdi || data.rdi, data.tracker?.stable_speed_limit_kmh);
        }
      });

      // Hız sınırı aşımı kontrolü
      const lim = data.tracker?.stable_speed_limit_kmh;
      if (lim && state.gps.speedKmh > lim + 5) {
        triggerDriverAlert({
          code: 'SPEED_OVER',
          priority_rank: 90,
          message_tr: 'Hız sınırı ' + Math.round(lim) + ' kilometre. Lütfen hızınızı düşürün.',
        });
      }

      // Periyodik Look-Ahead & Kapalı-Döngü SoC değerlendirmesi
      pollLookaheadHazards();
      evaluateClosedLoop(data.tracker?.confirmed_rdi ?? data.rdi ?? 0, lim);
    } catch (_e) {
      // Ağ koparsa sessizce devam et
    } finally {
      state.inFlight = false;
    }
  }

  // ---------------- START / STOP LIFECYCLE ----------------
  async function startLiveMonitoring() {
    if (state.running) stopLiveMonitoring();
    ensureAudioCtx();
    await tryInitBrowserOnnx();
    flushOfflineQueue();

    state.source = el('live-source-select')?.value || 'sim_toros';
    state.targetFps = Number(el('live-fps-select')?.value || 8);
    state.sessionId = 'sess_' + Math.random().toString(36).slice(2, 10);
    state.rollingRdiBuf = [];
    state.lastLookaheadAlertIds.clear();
    state.frameCount = 0;
    state.fpsWindowStart = performance.now();

    const video = el('live-video');
    const simCanvas = el('sim-canvas');
    const isSim = state.source.startsWith('sim_');

    if (state.source === 'camera') {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        window.YorungeApp?.notify('Tarayıcı kamera erişimini desteklemiyor. Simülatör modunu kullanabilirsiniz.');
        return;
      }
      try {
        state.stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' }, width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
        video.srcObject = state.stream;
        await video.play();
        video.style.display = 'block';
        simCanvas.style.display = 'none';
      } catch (err) {
        window.YorungeApp?.notify('Kamera açılamadı (' + err.message + '). Jüri Demo Simülatörü başlatılıyor…');
        el('live-source-select').value = 'sim_toros';
        state.source = 'sim_toros';
      }
    } else if (state.source === 'real_rdd_video') {
      video.srcObject = null;
      video.src = '/assets/demo/rdd2022_real_dashcam.webm';
      video.loop = true;
      await video.play();
      video.style.display = 'block';
      simCanvas.style.display = 'none';
      initSimScene('sim_toros');
    } else if (state.source === 'video_file') {
      const f = el('live-video-file')?.files?.[0];
      if (!f) {
        window.YorungeApp?.notify('Önce bir dashcam video dosyası (.mp4/.webm) seçin.');
        return;
      }
      video.srcObject = null;
      video.src = URL.createObjectURL(f);
      video.loop = true;
      await video.play();
      video.style.display = 'block';
      simCanvas.style.display = 'none';
    }

    if (state.source.startsWith('sim_')) {
      video.style.display = 'none';
      simCanvas.style.display = 'block';
      initSimScene(state.source);
      const stepSim = () => {
        if (!state.running) return;
        renderSimulatorFrame(simCanvas, state.source);
        state.simAnimId = requestAnimationFrame(stepSim);
      };
      state.running = true;
      state.simAnimId = requestAnimationFrame(stepSim);
    } else {
      state.running = true;
      // Gerçek GPS takibi
      if ('geolocation' in navigator) {
        state.gpsWatchId = navigator.geolocation.watchPosition(
          pos => {
            state.gps.lat = pos.coords.latitude;
            state.gps.lon = pos.coords.longitude;
            state.gps.accuracy = pos.coords.accuracy || 15;
            if (pos.coords.speed != null) state.gps.speedKmh = pos.coords.speed * 3.6;
            if (pos.coords.heading != null) state.gps.heading = pos.coords.heading;
            updateMapVehicleMarker(state.gps.lat, state.gps.lon);
          },
          () => {},
          { enableHighAccuracy: true, maximumAge: 1500 }
        );
      }
    }

    // WakeLock API (ekranın sönmesini engelle)
    if ('wakeLock' in navigator) {
      navigator.wakeLock.request('screen').then(wl => { state.wakeLock = wl; }).catch(() => {});
    }

    const intervalMs = Math.max(65, Math.round(1000 / Math.max(2, state.targetFps)));
    state.loopTimer = setInterval(processSingleFrame, intervalMs);
    if (el('live-stage-placeholder')) el('live-stage-placeholder').style.display = 'none';
    if (el('live-start-btn')) el('live-start-btn').disabled = true;
    if (el('live-stop-btn')) el('live-stop-btn').disabled = false;
    if (el('live-status-pill')) {
      el('live-status-pill').textContent = '● CANLI İZLENİYOR';
      el('live-status-pill').className = 'badge';
    }
    window.YorungeApp?.notify('Aktif yol izleme başlatıldı (' + state.targetFps + ' FPS).');
  }

  function stopLiveMonitoring() {
    state.running = false;
    clearInterval(state.loopTimer);
    cancelAnimationFrame(state.simAnimId);
    if (state.stream) {
      state.stream.getTracks().forEach(t => t.stop());
      state.stream = null;
    }
    if (state.gpsWatchId != null && 'geolocation' in navigator) {
      navigator.geolocation.clearWatch(state.gpsWatchId);
      state.gpsWatchId = null;
    }
    if (state.wakeLock) {
      state.wakeLock.release().catch(() => {});
      state.wakeLock = null;
    }
    const video = el('live-video');
    if (video) { video.pause(); video.srcObject = null; }
    if (el('live-stage-placeholder')) el('live-stage-placeholder').style.display = 'flex';
    if (el('live-start-btn')) el('live-start-btn').disabled = false;
    if (el('live-stop-btn')) el('live-stop-btn').disabled = true;
    if (el('live-status-pill')) {
      el('live-status-pill').textContent = '○ BEKLEMEDE';
      el('live-status-pill').className = 'badge warn';
    }
  }

  function openFullscreenHud() {
    state.isFullscreenHud = true;
    document.documentElement.style.overflow = 'hidden';
    document.body.style.overflow = 'hidden';
    const hud = el('dashcam-hud');
    if (hud) hud.style.display = 'flex';
    if (!state.running) startLiveMonitoring();
  }

  function closeFullscreenHud() {
    state.isFullscreenHud = false;
    document.documentElement.style.overflow = '';
    document.body.style.overflow = '';
    const hud = el('dashcam-hud');
    if (hud) hud.style.display = 'none';
  }

  // ---------------- EVENT BINDINGS ----------------
  function bindRealtimeEvents() {
    el('live-start-btn')?.addEventListener('click', startLiveMonitoring);
    el('placeholder-start-btn')?.addEventListener('click', startLiveMonitoring);
    el('live-stop-btn')?.addEventListener('click', stopLiveMonitoring);
    el('live-hud-btn')?.addEventListener('click', openFullscreenHud);
    el('hud-close-btn')?.addEventListener('click', closeFullscreenHud);

    el('live-test-tts-btn')?.addEventListener('click', () => {
      triggerDriverAlert({
        code: 'D40',
        priority_rank: 100,
        message_tr: 'Dikkat! 15 metre ileride derin çukur tespit edildi, hızınızı düşürün.',
      });
    });

    el('live-source-select')?.addEventListener('change', e => {
      const isFile = e.target.value === 'video_file';
      if (el('live-video-file-wrap')) el('live-video-file-wrap').style.display = isFile ? 'block' : 'none';
    });

    el('live-alert-mode')?.addEventListener('change', e => {
      state.alertMode = e.target.value;
      if (el('hud-alert-mode')) el('hud-alert-mode').value = state.alertMode;
    });
    el('hud-alert-mode')?.addEventListener('change', e => {
      state.alertMode = e.target.value;
      if (el('live-alert-mode')) el('live-alert-mode').value = state.alertMode;
    });

    el('live-roi-slider')?.addEventListener('input', e => {
      state.roiTopY = Number(e.target.value) / 100;
      if (el('live-roi-label')) el('live-roi-label').textContent = '%' + e.target.value;
    });

    // Proaktif Yeniden Rotalama Onay / Red Butonları (Issue #50)
    document.querySelectorAll('.reroute-accept-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        clearInterval(state.rerouteCountdownTimer);
        [el('live-reroute-card'), el('hud-reroute-card')].forEach(c => { if (c) c.style.display = 'none'; });
        const seg = state.liveSegments[0];
        if (seg && window.YorungeApp) {
          window.YorungeApp.setRdiAndSpeed(seg.rdi, seg.speed_limit_kmh);
          window.YorungeApp.calculate();
          window.YorungeApp.notify('Rota canlı yol hasarı verisiyle yeniden hesaplandı!');
        }
      });
    });
    document.querySelectorAll('.reroute-dismiss-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        clearInterval(state.rerouteCountdownTimer);
        [el('live-reroute-card'), el('hud-reroute-card')].forEach(c => { if (c) c.style.display = 'none'; });
      });
    });

    window.addEventListener('online', flushOfflineQueue);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bindRealtimeEvents);
  } else {
    bindRealtimeEvents();
  }
})();
