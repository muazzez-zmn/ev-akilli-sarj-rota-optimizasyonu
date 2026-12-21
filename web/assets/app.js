const $ = id => document.getElementById(id);

let map, tileLayer, routeLayer, routeHalo, markers = [];
let currentMode = 'balanced', lastPayload = null, lastData = null;
let detectedSpeedLimit = null, lastVision = null, waitWeekend = false;
let lastWaitData = null;

const MONTHS = ['Ocak','Şubat','Mart','Nisan','Mayıs','Haziran','Temmuz','Ağustos','Eylül','Ekim','Kasım','Aralık'];
const LABELS = {
  'istanbul-ankara': 'İstanbul → Ankara',
  'istanbul-izmir': 'İstanbul → İzmir',
  'ankara-antalya': 'Ankara → Antalya',
  'bursa-ankara': 'Bursa → Ankara',
};
const BENCHMARK_PAIRS = {
  'İstanbul|Ankara': 'istanbul-ankara',
  'İstanbul|İzmir': 'istanbul-izmir',
  'Ankara|Antalya': 'ankara-antalya',
  'Bursa|Ankara': 'bursa-ankara',
};
const SCENARIO_TO_CITIES = {
  'istanbul-ankara': ['İstanbul', 'Ankara'],
  'istanbul-izmir': ['İstanbul', 'İzmir'],
  'ankara-antalya': ['Ankara', 'Antalya'],
  'bursa-ankara': ['Bursa', 'Ankara'],
};
const MODE_LABELS_TR = {
  balanced: 'Dengeli',
  comfort: 'Mola (ABSA)',
  fastest: 'En Hızlı',
  cheapest: 'En Ucuz',
  greenest: 'En Yeşil',
  robust: 'Dayanıklı',
};
let VEHICLE_LABELS_TR = {};
let allStationsCache = [];

function prettyBackend(b) {
  const s = String(b || '');
  if (s.startsWith('berturk:')) return 'BERTurk ABSA';
  if (s.startsWith('tfidf-')) return 'TF-IDF ML ABSA';
  if (s.startsWith('onnx:')) return 'ONNX YOLOv8s';
  if (s.startsWith('yolov8:')) return 'YOLOv8s';
  if (s.includes('lexicon')) return 'Sözlük ABSA';
  if (s.includes('heuristic')) return 'CV Sezgisel';
  return s || 'Hazır';
}

function prettyScenario(sc) {
  if (!sc) return '—';
  if (LABELS[sc]) return LABELS[sc];
  if (sc.startsWith('custom:')) {
    const parts = sc.slice(7).split('-');
    return parts.map(p => p.charAt(0).toUpperCase() + p.slice(1)).join(' → ');
  }
  return sc;
}

function syncCitySelection() {
  const o = $('origin-city').value, d = $('dest-city').value;
  const bench = BENCHMARK_PAIRS[o + '|' + d];
  $('scenario').value = bench || '__custom__';
  $('corridor-mode-badge').textContent = bench
    ? '✦ OSRM + 3B DEM + 4.876 OSM POI (Yüksek Çözünürlük)'
    : '✦ Canlı OSRM + 81-İl Dinamik Türkiye Ağı (' + o + ' → ' + d + ')';
  document.querySelectorAll('.qroute').forEach(b => {
    b.classList.toggle('active', b.dataset.from === o && b.dataset.to === d);
  });
}

function esc(v) {
  return String(v == null ? '' : v).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}
function notify(msg) {
  const t = $('toast');
  t.textContent = msg;
  t.style.display = 'block';
  clearTimeout(notify._t);
  notify._t = setTimeout(() => { t.style.display = 'none'; }, 3600);
}
function fmt(n, d = 0) {
  return Number(n || 0).toLocaleString('tr-TR', { minimumFractionDigits: d, maximumFractionDigits: d });
}
function timeText(min) {
  const m = Math.max(0, Math.round(Number(min || 0)));
  return Math.floor(m / 60) + ' sa ' + (m % 60) + ' dk';
}
function pct(x) { return x == null ? '—' : '%' + fmt(100 * x); }

/* ---------------- THEME (LIGHT / EV DARK COCKPIT) ---------------- */
function applyTheme(theme) {
  const dark = theme === 'dark';
  document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
  $('theme-toggle').textContent = dark ? '☀️' : '🌙';
  localStorage.setItem('yolenerji_theme', dark ? 'dark' : 'light');
  if (map && !tileLayer) {
    tileLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '© OpenStreetMap contributors',
      maxZoom: 19
    }).addTo(map);
  }
}

/* ---------------- WORKSPACE TAB CONTROLLER ---------------- */
function switchTab(tabId) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.toggle('active', p.id === tabId));
  document.querySelectorAll('[data-tab]').forEach(btn => {
    if (btn.classList.contains('nav-btn') || btn.classList.contains('tab-pill')) {
      btn.classList.toggle('active', btn.dataset.tab === tabId);
    }
  });
  if (tabId === 'tab-route') {
    setTimeout(() => {
      if (map) map.invalidateSize();
      if (lastData) renderChart(lastData.pareto || []);
    }, 60);
  } else if (tabId === 'tab-xai') {
    setTimeout(() => {
      if (lastWaitData) renderWaitChart(lastWaitData);
      loadTrips();
    }, 60);
  } else if (tabId === 'tab-vision') {
    loadHazards();
  } else if (tabId === 'tab-nlp') {
    loadReviews();
  }
}

function trLower(s) {
  return String(s || '').replace(/İ/g, 'i').replace(/I/g, 'ı').toLowerCase();
}
function activeHazardScenario() {
  const scen = $('scenario').value;
  if (scen && scen !== '__custom__') return scen;
  const o = $('origin-city').value, d = $('dest-city').value;
  return 'custom:' + trLower(o) + '-' + trLower(d);
}
function clearNluBanner() {
  $('nlu-out').style.display = 'none';
  $('nlu-intent-tag').textContent = 'NLU HAZIR';
}

/* ---------------- BATTERY GAUGE ---------------- */
function syncSocGauge() {
  const v = Number($('soc').value);
  const el = $('soc-label');
  el.textContent = '🔋 %' + v;
  el.className = 'badge' + (v >= 55 ? '' : (v >= 35 ? ' warn' : ' bad'));
}

function syncRdiLabel() {
  const v = Number($('rdi').value);
  $('rdi-label').textContent = '%' + v + (v === 0 ? ' (Temiz)' : (v < 50 ? ' (Orta Hasar)' : ' (Ağır Hasar)'));
  $('speed-limit-tag').textContent = 'Hız levhası: ' + (detectedSpeedLimit ? fmt(detectedSpeedLimit) + ' km/s' : 'yok');
}

/* ---------------- MAP & BATTERY JOURNEY RIBBON ---------------- */
function initMap() {
  map = L.map('map', { zoomControl: true, scrollWheelZoom: false }).setView([39.1, 34.5], 6);
  applyTheme(localStorage.getItem('yolenerji_theme') || 'light');
}

function clearMap() {
  if (routeLayer) map.removeLayer(routeLayer);
  if (routeHalo) map.removeLayer(routeHalo);
  markers.forEach(m => map.removeLayer(m));
  markers = [];
}

function drawMap(data) {
  clearMap();
  if (data.geometry && data.geometry.length > 1) {
    routeHalo = L.polyline(data.geometry, { color: '#10b981', weight: 10, opacity: 0.22, lineCap: 'round' }).addTo(map);
    routeLayer = L.polyline(data.geometry, { color: '#0f7a53', weight: 4.5, opacity: 0.95, lineCap: 'round' }).addTo(map);
    const startPt = data.geometry[0], endPt = data.geometry[data.geometry.length - 1];
    const mkPin = (pt, txt, bg) => L.marker(pt, {
      icon: L.divIcon({
        className: '',
        html: '<div style="width:26px;height:26px;border-radius:50%;background:' + bg + ';color:#fff;font:800 11px Manrope,sans-serif;display:grid;place-items:center;border:2.5px solid #fff;box-shadow:0 3px 10px rgba(0,0,0,.3)">' + txt + '</div>',
        iconSize: [26, 26], iconAnchor: [13, 13]
      })
    }).addTo(map);
    markers.push(mkPin(startPt, 'A', '#0f7a53'), mkPin(endPt, 'B', '#2563eb'));
    map.fitBounds(routeLayer.getBounds().pad(0.14));
  }

  const stopOrder = new Map();
  (data.stops || []).forEach((st, idx) => {
    if (st['İstasyon'] && !stopOrder.has(st['İstasyon'])) stopOrder.set(st['İstasyon'], idx + 1);
  });

  (data.stations || []).forEach(s => {
    const orderNum = stopOrder.get(s.name);
    const chosen = orderNum != null || s.selected;
    const m = chosen
      ? L.marker([s.lat, s.lon], {
          zIndexOffset: 600,
          icon: L.divIcon({
            className: '',
            html: '<div style="width:24px;height:24px;border-radius:50%;background:#f59e0b;color:#fff;font:800 11px Manrope,sans-serif;display:grid;place-items:center;border:2px solid #fff;box-shadow:0 3px 10px rgba(0,0,0,.35)">' + (orderNum || '★') + '</div>',
            iconSize: [24, 24], iconAnchor: [12, 12]
          })
        }).addTo(map)
      : L.circleMarker([s.lat, s.lon], {
          radius: 5, color: '#fff', weight: 1.8, fillColor: '#10b981', fillOpacity: 0.88
        }).addTo(map);
    m.bindPopup(
      (orderNum ? '<span class="badge warn">DURAK ' + orderNum + '</span><br>' : '') +
      '<b>' + esc(s.name) + '</b><br>' +
      esc(s.operator) + ' · ' + (s.dc ? 'DC' : 'AC') + ' <b>' + fmt(s.power_kw) + ' kW</b><br>' +
      esc((s.connectors || []).join(', ')) + '<br>' +
      'Tarife: ' + fmt(s.price, 2) + ' ₺/kWh · Kaynak: ' + esc(s.source)
    );
    markers.push(m);
  });

  (data.road_markers || []).forEach(rm => {
    const col = rm.severity === 'yüksek' ? '#ef4444' : (rm.severity === 'orta' ? '#f59e0b' : '#0ea5e9');
    const m = L.circleMarker([rm.lat, rm.lon], {
      radius: 9, color: '#fff', weight: 2.5, fillColor: col, fillOpacity: 0.92
    }).addTo(map);
    m.bindPopup('<b>⚠ ' + esc(rm.label) + '</b><br>Yuvarlanma direnci çarpanı: ×' + fmt(rm.crr_multiplier, 2));
    markers.push(m);
  });

  if (!data.geometry || !data.geometry.length) map.setView([39.1, 34.5], 6);
}

function renderJourneyRibbon(data) {
  const el = $('journey-ribbon');
  const c = data.chosen || {};
  const origin = data.meta?.origin || data.origin_name || 'Başlangıç';
  const dest = data.meta?.destination || data.dest_name || 'Varış';
  const startSoc = Number(lastPayload?.soc || 80);
  const arrSoc = Math.round(Number(c.arrival_soc || 15));

  const socColor = v => v >= 50 ? '#10b981' : (v >= 25 ? '#f59e0b' : '#ef4444');
  const nodes = [];
  nodes.push(
    '<div class="j-node"><div class="j-node-top"><span>BAŞLANGIÇ</span><span class="mono">%' + startSoc + '</span></div>' +
    '<div class="j-node-title">' + esc(origin) + '</div>' +
    '<div class="j-soc-bar"><div class="j-soc-fill" style="width:' + startSoc + '%;background:' + socColor(startSoc) + '"></div></div></div>'
  );
  (data.stops || []).forEach((s, i) => {
    const arr = Math.round(Number(s['Varış SoC (%)'] || 20));
    const dep = Math.round(Number(s['Çıkış SoC (%)'] || 80));
    nodes.push('<span class="j-arrow">→</span>');
    nodes.push(
      '<div class="j-node stop-node"><div class="j-node-top"><span>DURAK ' + (i + 1) + ' · ' + fmt(s['Şarj (dk)']) + ' dk</span><span class="mono">%' + arr + '→%' + dep + '</span></div>' +
      '<div class="j-node-title" title="' + esc(s['İstasyon']) + '">' + esc(s['İstasyon']) + '</div>' +
      '<div class="j-soc-bar"><div class="j-soc-fill" style="width:' + dep + '%;background:' + socColor(dep) + '"></div></div></div>'
    );
  });
  nodes.push('<span class="j-arrow">→</span>');
  nodes.push(
    '<div class="j-node"><div class="j-node-top"><span>VARIŞ</span><span class="mono">%' + arrSoc + '</span></div>' +
    '<div class="j-node-title">' + esc(dest) + '</div>' +
    '<div class="j-soc-bar"><div class="j-soc-fill" style="width:' + arrSoc + '%;background:' + socColor(arrSoc) + '"></div></div></div>'
  );
  el.innerHTML = nodes.join('');
}

/* ---------------- STOPS & POI CARDS ---------------- */
function renderStops(data) {
  const list = $('stops');
  const count = (data.stops || []).length;
  $('stop-summary').textContent = count + ' durak';
  $('badge-stops').textContent = String(count);
  if (!count) {
    list.innerHTML = '<div class="empty">Bu rota için ara şarj durağı gerekmiyor — tek şarjla ulaşılabilir!</div>';
    return;
  }
  const recList = data.stop_recommendations || [];
  list.innerHTML = data.stops.map((s, i) => {
    const recBlock = recList[i];
    const pois = (recBlock?.recommendations || []).map(p => {
      const chips = Object.values(p.aspects || {}).map(a =>
        '<span class="asp-chip">' + esc(a.label.split(' & ')[0]) + ' <b>%' + a.pct + '</b></span>'
      ).join('');
      return (
        '<div class="poi-card">' +
          '<div class="poi-head"><span><span class="poi-name">' + esc(p.name) + '</span> <span class="poi-cat">' + esc(p.category_label) + '</span></span>' +
          '<span class="poi-score">★ %' + p.score_pct + '</span></div>' +
          '<div class="poi-reason">' + esc(p.reason) + '</div>' +
          '<div class="asp-mini">' + chips + '</div>' +
        '</div>'
      );
    }).join('');
    return (
      '<div class="stop">' +
        '<div class="stop-top">' +
          '<div class="stop-num">' + (i + 1) + '</div>' +
          '<div>' +
            '<div class="stop-name">' + esc(s['İstasyon']) + '</div>' +
            '<div class="stop-meta">' + esc(s['Operatör']) + ' · ' + esc(s['Tür']) + ' <b>' + fmt(s['Güç (kW)']) + ' kW</b> · Varış ' + esc(s['Varış saati']) + ' · ' + fmt(s['Enerji (kWh)'], 1) + ' kWh</div>' +
            '<div class="stop-meta">Şarj ' + fmt(s['Şarj (dk)']) + ' dk · Bekleme ' + fmt(s['Bekleme (dk)']) + ' dk · SoC %' + fmt(s['Varış SoC (%)']) + ' → %' + fmt(s['Çıkış SoC (%)']) + '</div>' +
          '</div>' +
          '<div class="stop-cost">' + fmt(s['Ücret (TL)']) + ' ₺<small>yıpr. ' + fmt(s['Yıpranma (TL)']) + ' ₺ · ' + fmt(s['CO2 (kg)'], 1) + ' kg CO₂</small></div>' +
        '</div>' +
        (pois ? '<div class="poi-strip">' + pois + '</div>' : '') +
      '</div>'
    );
  }).join('');
}

/* ---------------- INTERACTIVE PARETO CHART ---------------- */
function renderChart(rows) {
  const svg = $('plot'), wrap = $('chart'), tip = $('pareto-tip');
  const w = wrap.clientWidth || 380, h = wrap.clientHeight || 215;
  svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
  svg.innerHTML = '';
  if (!rows.length) return;

  const xs = rows.map(r => r['Süre (dk)']);
  const ys = rows.map(r => r['Maliyet (TL)']);
  const cs = rows.map(r => r['CO2 (kg)']);
  const xmin = Math.min(...xs), xmax = Math.max(...xs) || xmin + 1;
  const ymin = Math.min(...ys), ymax = Math.max(...ys) || ymin + 1;
  const cmin = Math.min(...cs), cmax = Math.max(...cs);
  const pad = 16;

  // Gridlines + numeric Y ticks
  for (let i = 0; i <= 4; i++) {
    const gy = pad + ((h - 2 * pad) * i) / 4;
    const gl = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    gl.setAttribute('x1', '0'); gl.setAttribute('x2', String(w));
    gl.setAttribute('y1', gy.toFixed(1)); gl.setAttribute('y2', gy.toFixed(1));
    gl.setAttribute('stroke', 'var(--chart-grid)'); gl.setAttribute('stroke-dasharray', '3,3');
    svg.appendChild(gl);
    if (i === 0 || i === 2 || i === 4) {
      const yVal = ymax - ((ymax - ymin) * i) / 4;
      const yt = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      yt.setAttribute('x', '2'); yt.setAttribute('y', (gy + 3).toFixed(1));
      yt.setAttribute('fill', 'var(--muted)'); yt.setAttribute('font-size', '9');
      yt.textContent = fmt(yVal) + '₺';
      svg.appendChild(yt);
    }
  }
  // Numeric X ticks (min, mid, max duration)
  [0, 0.5, 1].forEach(frac => {
    const xv = xmin + (xmax - xmin) * frac;
    const xp = pad + frac * (w - 2 * pad);
    const xt = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    xt.setAttribute('x', xp.toFixed(1)); xt.setAttribute('y', String(h - 2));
    xt.setAttribute('text-anchor', frac === 0 ? 'start' : (frac === 1 ? 'end' : 'middle'));
    xt.setAttribute('fill', 'var(--muted)'); xt.setAttribute('font-size', '9');
    xt.textContent = fmt(xv) + ' dk';
    svg.appendChild(xt);
  });

  // Sort by duration and draw subtle frontier line
  const sorted = [...rows].sort((a, b) => a['Süre (dk)'] - b['Süre (dk)']);
  const pts = sorted.map(r => {
    const x = pad + ((r['Süre (dk)'] - xmin) / (xmax - xmin || 1)) * (w - 2 * pad);
    const y = h - pad - ((r['Maliyet (TL)'] - ymin) / (ymax - ymin || 1)) * (h - 2 * pad);
    return x.toFixed(1) + ',' + y.toFixed(1);
  }).join(' ');
  const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
  poly.setAttribute('fill', 'none'); poly.setAttribute('stroke', 'var(--brand)');
  poly.setAttribute('stroke-width', '1.6'); poly.setAttribute('stroke-opacity', '0.35');
  poly.setAttribute('stroke-dasharray', '4,3'); poly.setAttribute('points', pts);
  svg.appendChild(poly);

  rows.forEach(r => {
    const x = pad + ((r['Süre (dk)'] - xmin) / (xmax - xmin || 1)) * (w - 2 * pad);
    const y = h - pad - ((r['Maliyet (TL)'] - ymin) / (ymax - ymin || 1)) * (h - 2 * pad);
    const rad = (r['Seçilen'] ? 2.8 : 0) + 4.5 + 4.0 * (r['CO2 (kg)'] - cmin) / ((cmax - cmin) || 1);

    if (r['Seçilen']) {
      const halo = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      halo.setAttribute('cx', x); halo.setAttribute('cy', y); halo.setAttribute('r', rad + 5);
      halo.setAttribute('fill', '#f59e0b'); halo.setAttribute('fill-opacity', '0.22');
      svg.appendChild(halo);
    }

    const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('r', rad);
    c.setAttribute('fill', r['Seçilen'] ? '#f59e0b' : '#10b981');
    c.setAttribute('stroke', 'var(--surface)'); c.setAttribute('stroke-width', '2');
    c.style.cursor = 'pointer';

    c.addEventListener('mouseenter', () => {
      tip.innerHTML =
        (r['Seçilen'] ? '★ SEÇİLİ · ' : '') +
        fmt(r['Süre (dk)']) + ' dk · Toplam ' + fmt(r['Maliyet (TL)']) + ' ₺ (ücret+yıpr.)<br>' +
        fmt(r['CO2 (kg)'], 1) + ' kg CO₂ · Mola %' + fmt(r['Mola Kalitesi (%)']) + ' · ' + r['Durak'] + ' durak';
      tip.style.display = 'block';
      tip.style.left = Math.min(w - 210, Math.max(4, x - 80)) + 'px';
      tip.style.top = Math.max(4, y - 48) + 'px';
    });
    c.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
    svg.appendChild(c);
  });
}

/* ---------------- STATIONS & COMPARE TABLES ---------------- */
function renderStationsTable(st) {
  $('station-count').textContent = st.length + ' istasyon';
  $('station-rows').innerHTML = st.map(s =>
    '<tr><td><b>' + esc(s.name) + '</b>' + (s.selected ? ' <span class="badge">önerilen</span>' : '') + '</td>' +
    '<td>' + esc(s.operator) + '</td>' +
    '<td><span class="mono">' + (s.dc ? 'DC' : 'AC') + ' · ' + fmt(s.power_kw) + ' kW</span></td>' +
    '<td>' + esc((s.connectors || []).join(', ')) + '</td>' +
    '<td class="mono">' + fmt(s.price, 2) + ' ₺/kWh</td>' +
    '<td>' + (s.data_age_days == null ? '—' : fmt(s.data_age_days) + ' gün') + '</td></tr>'
  ).join('') || '<tr><td colspan="6" class="empty">Eşleşen istasyon bulunamadı.</td></tr>';
}

function renderStations(data) {
  allStationsCache = data.stations || [];
  if ($('station-search')) $('station-search').value = '';
  renderStationsTable(allStationsCache);
}

function renderCompare(data) {
  const w = data.world || {};
  $('world-tag').textContent = (MONTHS[(w.month || 1) - 1] || '') + ' · ' + fmt(w.temp_c, 1) + ' °C · RDI %' + fmt((w.road_rdi || 0) * 100);
  $('compare-rows').innerHTML = (data.baselines || []).map(b =>
    '<tr><td><b>' + esc(b['Strateji']) + '</b></td>' +
    '<td>' + (b['Süre (dk)'] == null ? '—' : timeText(b['Süre (dk)'])) + '</td>' +
    '<td class="mono">' + (b['Ücret (TL)'] == null ? '—' : fmt(b['Ücret (TL)']) + ' ₺') + '</td>' +
    '<td class="mono">' + (b['Yıpranma (TL)'] == null ? '—' : fmt(b['Yıpranma (TL)']) + ' ₺') + '</td>' +
    '<td class="mono">' + (b['CO2 (kg)'] == null ? '—' : fmt(b['CO2 (kg)'], 1) + ' kg') + '</td>' +
    '<td class="mono">' + (b['Varış SoC (%)'] == null ? '—' : '%' + fmt(b['Varış SoC (%)'])) + '</td>' +
    '<td class="mono">' + (b['Varış olasılığı (%)'] == null ? '—' : '%' + fmt(b['Varış olasılığı (%)'])) + '</td>' +
    '<td>' + (b['Uygulanabilir'] ? '<span class="badge">✓ güvenli</span>' : '<span class="no">' + esc(b['Not'] || 'uygulanamaz') + '</span>') + '</td></tr>'
  ).join('') || '<tr><td colspan="8" class="empty">Dinamik koridor modunda baz çizgi özeti uygulanmaz.</td></tr>';
}

/* ---------------- MAIN RENDER ---------------- */
function resetInfeasibleUI(msg) {
  const routeLabel = lastPayload?.scenario === '__custom__'
    ? (lastPayload.origin_city + ' → ' + lastPayload.dest_city)
    : (LABELS[lastPayload?.scenario] || 'Seçili rota');
  $('route-title').textContent = routeLabel + ' — rota bulunamadı';
  $('route-distance').textContent = 'Menzil veya başlangıç şarjı yetersiz';
  ['duration', 'cost', 'wear', 'co2', 'reliab', 'break-q'].forEach(id => { $(id).textContent = '—'; });
  $('reliab').className = '';
  $('badge-stops').textContent = '0';
  $('stop-summary').textContent = '0 durak';
  $('stops').innerHTML = '<div class="empty">' + esc(msg || 'Uygulanabilir rota bulunamadı.') + '</div>';
  $('journey-ribbon').innerHTML = '<div class="empty" style="padding:8px;width:100%">' + esc(msg || 'Başlangıç şarjını artırıp tekrar deneyin.') + '</div>';
  $('plot').innerHTML = '';
  $('compare-rows').innerHTML = '<tr><td colspan="8" class="empty">Bu ayarlarla uygulanabilir rota bulunamadı.</td></tr>';
  $('station-rows').innerHTML = '<tr><td colspan="6" class="empty">İstasyon özeti yok.</td></tr>';
  clearMap();
}

function render(data) {
  if (!data.feasible) {
    notify(data.message || 'Rota bulunamadı.');
    resetInfeasibleUI(data.message);
    return;
  }
  const c = data.chosen, w = data.world || {}, rel = c.reliability || {};
  $('duration').textContent = timeText(c.total_min);
  $('drive-sub').textContent = 'sürüş ' + timeText(c.drive_min) + ' · bekleme ' + fmt(c.wait_min) + ' dk';
  $('cost').textContent = fmt(c.fee_try) + ' ₺';
  $('stop-count').textContent = fmt(c.stops) + ' durak · ' + fmt(c.grid_kwh, 1) + ' kWh';
  $('wear').textContent = fmt(c.wear_try) + ' ₺';
  $('wear-sub').textContent = 'toplam ' + fmt(c.cost_try) + ' ₺ (ücret + yıpr.)';
  $('co2').textContent = fmt(c.co2_kg, 1) + ' kg';
  $('co2-sub').textContent = (w.carbon_hourly ? 'EPİAŞ saatlik' : 'TR 2023 ort.') + ' · CO₂e';
  $('reliab').textContent = pct(rel.success);
  $('reliab').className = rel.success >= 0.95 ? 'good' : (rel.success >= 0.85 ? 'warn' : 'bad');
  $('reliab-sub').textContent = '%' + fmt(100 * (w.p_fail || 0.15)) + ' arızada · P95 ' + (rel.p95_min == null ? '—' : timeText(rel.p95_min));
  $('break-q').textContent = c.break_quality == null ? '—' : '%' + fmt(100 * c.break_quality);
  $('arrival-sub').textContent = 'varış SoC %' + fmt(c.arrival_soc) + ' · crr ×' + fmt(w.crr_multiplier || 1, 2);

  const routeLabel = lastPayload.scenario === '__custom__'
    ? (lastPayload.origin_city + ' → ' + lastPayload.dest_city)
    : (LABELS[lastPayload.scenario] || lastPayload.scenario);
  $('route-title').textContent = routeLabel + ' rotası';
  $('route-distance').textContent = fmt(data.meta?.route_km || c.km) + ' km · ' + (data.meta?.station_count || (data.stations || []).length) + ' istasyon' + (w.road_rdi > 0 ? ' · ⚠ RDI %' + fmt(w.road_rdi * 100) : '');
  $('world-badge').textContent = '◷ ' + (MONTHS[(w.month || 1) - 1] || '') + ' · ' + fmt(w.temp_c, 1) + ' °C · ' + prettyBackend(w.absa_backend || 'ABSA');
  if ($('absa-backend-tag').textContent === 'ABSA') {
    $('absa-backend-tag').textContent = prettyBackend(w.absa_backend || 'ABSA');
  }
  $('alert-text').textContent =
    (data.meta?.station_count || (data.stations || []).length) + ' aday istasyon · Sıcaklık: ' + (w.temp_source || 'ERA5') +
    ' · Karbon: ' + (w.carbon_source || 'TR') + ' · ABSA: ' + (w.absa_backend || '—') +
    ' · Yol: RDI %' + fmt((w.road_rdi || 0) * 100) + (w.speed_limit_kmh ? ' (levha ' + fmt(w.speed_limit_kmh) + ' km/s)' : '') +
    ' (crr ×' + fmt(w.crr_multiplier || 1, 2) + ').';

  lastData = data;
  renderStops(data);
  renderJourneyRibbon(data);
  renderChart(data.pareto || []);
  renderCompare(data);
  renderStations(data);
  drawMap(data);
  $('xai-reasons').innerHTML = (data.explanation || []).map(r => '<li>' + esc(r) + '</li>').join('');
  loadHealth();
}

/* ---------------- API CALLS ---------------- */
async function calculate() {
  syncCitySelection();
  const [h, m] = $('hour').value.split(':').map(Number);
  const originCity = $('origin-city').value, destCity = $('dest-city').value;
  if (originCity && destCity && originCity === destCity) {
    notify('Başlangıç ve varış ili farklı olmalıdır.');
    return;
  }
  lastPayload = {
    scenario: $('scenario').value,
    vehicle: $('vehicle').value,
    soc: Number($('soc').value),
    arrival_floor: Number($('floor').value),
    departure_hour: h + m / 60,
    month: Number($('month').value),
    time_value: Number($('vot').value),
    mode: currentMode,
    break_profile: $('break-profile').value,
    waiting_model: $('waiting-model').value,
    road_rdi: Number($('rdi').value) / 100,
    speed_limit_kmh: detectedSpeedLimit,
  };
  const isCustom = $('scenario').value === '__custom__';
  if (isCustom) {
    lastPayload.origin_city = originCity;
    lastPayload.dest_city = destCity;
    lastPayload.use_osrm = true;
  }
  const b = $('submit');
  b.disabled = true; b.textContent = 'Hesaplanıyor…';
  $('kpi-bar').classList.add('loading-pulse');
  try {
    const endpoint = isCustom ? '/api/plan-custom' : '/api/plan';
    const res = await fetch(endpoint, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(lastPayload) });
    const data = await res.json();
    if (!res.ok) throw Error(data.error || 'Plan hesaplanamadı');
    if (isCustom && !data.meta) {
      data.meta = { origin: data.origin_name, destination: data.dest_name, route_km: data.chosen ? data.chosen.km : 0, station_count: (data.stations || []).length };
    }
    render(data);
  } catch (e) {
    notify(e.message);
    console.error(e);
  } finally {
    b.disabled = false; b.textContent = '⚡ Rotayı & Molaları Hesapla';
    $('kpi-bar').classList.remove('loading-pulse');
  }
}

async function runWhatIf() {
  if (!lastPayload) return;
  const btn = $('whatif-btn');
  btn.disabled = true; btn.textContent = '5 senaryo hesaplanıyor…';
  try {
    const res = await fetch('/api/what-if', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(lastPayload) });
    const d = await res.json();
    if (!res.ok) throw Error(d.error || 'What-If hesaplanamadı');
    if (d.reasons?.length) $('xai-reasons').innerHTML = d.reasons.map(r => '<li>' + esc(r) + '</li>').join('');
    if (d.top_recommendation) {
      $('xai-top-rec').style.display = 'flex';
      $('xai-top-rec').innerHTML = '<span><b>★ En Etkili Karşı-Olgu Önerisi:</b> ' + esc(d.top_recommendation) + '</span>';
    }
    $('xai-grid').innerHTML = (d.counterfactuals || []).map(c => {
      const dmin = c.delta_min == null ? '—' : (c.delta_min > 0 ? '+' : '') + fmt(c.delta_min) + ' dk';
      const dcost = c.delta_cost_try == null ? '—' : (c.delta_cost_try > 0 ? '+' : '') + fmt(c.delta_cost_try) + ' ₺';
      const cls = c.delta_min != null && c.delta_min <= -3 ? 'badge' : (c.delta_min != null && c.delta_min >= 10 ? 'badge bad' : 'badge warn');
      return (
        '<div class="poi-card">' +
          '<div class="poi-head"><span class="poi-name">' + esc(c.label) + '</span><span class="' + cls + '">' + dmin + '</span></div>' +
          '<div class="poi-reason">' + esc(c.insight) + '</div>' +
          '<div class="asp-mini">' +
            '<span class="asp-chip">Maliyet <b>' + dcost + '</b></span>' +
            '<span class="asp-chip">Durak <b>' + (c.delta_stops == null ? '—' : (c.delta_stops > 0 ? '+' : '') + c.delta_stops) + '</b></span>' +
          '</div>' +
        '</div>'
      );
    }).join('');
  } catch (e) { notify(e.message); }
  finally { btn.disabled = false; btn.textContent = '5 Karşı-Olgusal Senaryoyu Çalıştır ⚡'; }
}

/* ---------------- ABSA & LIVE COMMUNITY REVIEWS ---------------- */
async function runABSA() {
  const text = $('review-input').value.trim();
  if (!text) return;
  try {
    const res = await fetch('/api/analyze-review', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) });
    const d = await res.json();
    if (!res.ok) throw Error(d.error);
    const polMap = { positive: ['Olumlu', 'badge'], neutral: ['Nötr', 'badge warn'], negative: ['Olumsuz', 'badge bad'] };
    const [lbl, cls] = polMap[d.overall_polarity] || ['Nötr', 'badge'];
    $('absa-overall').className = cls;
    $('absa-overall').textContent = 'Genel: ' + lbl + ' (%' + fmt(d.overall_score * 100) + ')';
    $('absa-backend-tag').textContent = prettyBackend(d.backend);
    $('absa-bars').innerHTML = Object.values(d.aspects || {}).map(a => {
      const p = Math.round(a.score * 100);
      const c = !a.mentioned ? 'muted' : (a.polarity === 'positive' ? 'pos' : (a.polarity === 'negative' ? 'neg' : 'neu'));
      const valTxt = a.mentioned ? ('%' + p) : '—';
      const barW = a.mentioned ? p : 0;
      return '<div class="bar-row"><span>' + esc(a.label) + (a.mentioned ? '' : ' <small style="color:var(--muted)">(yok)</small>') + '</span><div class="bar-track"><div class="bar-fill ' + c + '" style="width:' + barW + '%"></div></div><b class="mono">' + valTxt + '</b></div>';
    }).join('');
  } catch (e) { notify(e.message); }
}

async function loadReviews() {
  try {
    const r = await fetch('/api/reviews');
    if (!r.ok) return;
    const d = await r.json();
    const list = d.reviews || [];
    $('badge-reviews').textContent = String(list.length);
    $('reviews-feed').innerHTML = list.map(rv => {
      const cls = rv.overall_polarity === 'positive' ? 'badge' : (rv.overall_polarity === 'negative' ? 'badge bad' : 'badge warn');
      return (
        '<div class="poi-card">' +
          '<div class="poi-head"><span class="poi-name">' + esc(rv.poi_name) + '</span><span class="' + cls + '">%' + fmt(rv.overall_score * 100) + '</span></div>' +
          '<div class="poi-reason">' + esc(rv.text) + '</div>' +
        '</div>'
      );
    }).join('') || '<div class="empty">Henüz kayıtlı kullanıcı yorumu yok. Yukarıdan ilk yorumu ekleyebilirsiniz.</div>';
  } catch (e) { console.error(e); }
}

async function saveReview() {
  const poi_name = $('rev-poi-name').value.trim();
  const poi_id = $('rev-poi-id').value.trim() || 'OSM-CUSTOM';
  const text = $('rev-text').value.trim();
  if (!text) { notify('Lütfen bir Türkçe yorum yazın.'); return; }
  try {
    const res = await fetch('/api/reviews', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ poi_id, poi_name, text, scenario: $('scenario').value })
    });
    const d = await res.json();
    if (!res.ok) throw Error(d.error || 'Yorum kaydedilemedi');
    notify('Yorum ABSA ile puanlandı (%' + fmt(d.overall_score * 100) + ') ve SQLite veritabanına kaydedildi!');
    loadReviews();
    loadHealth();
  } catch (e) { notify(e.message); }
}

/* ---------------- YOLO VISION & CROWDSOURCED HAZARDS ---------------- */
function renderVision(d) {
  lastVision = d;
  $('vision-preview').style.display = 'block';
  if (d.annotated_image) $('vision-img').src = d.annotated_image;
  $('vision-backend-tag').textContent = d.backend;
  $('v-rdi').textContent = '%' + d.rdi_pct + ' (' + d.risk_level + ')';
  $('v-speed').textContent = d.detected_speed_limit_kmh ? fmt(d.detected_speed_limit_kmh) + ' km/s' : 'Tespit yok';
  $('v-counts').textContent = d.damage_total + ' hasar / ' + d.sign_total + ' levha';
  $('v-dets').innerHTML = (d.detections || []).map(x =>
    '<span class="det-tag ' + (x.kind === 'damage' ? 'dmg' : 'sgn') + '">' + esc(x.code) + ' · ' + esc(x.label_tr) + ' (%' + Math.round(x.confidence * 100) + ')</span>'
  ).join('') || '<span class="badge">Temiz yol · Hasar tespit edilmedi</span>';
  const imp = d.physics_impact;
  if (imp) {
    const signE = imp.delta_kwh >= 0 ? '+' : '', signT = imp.delta_drive_min >= 0 ? '+' : '';
    const noteE = imp.delta_kwh < 0 ? ' (hız düşüşü aero direnci azalttı)' : ' (bozuk zemin crr artışı)';
    $('v-impact-text').innerHTML = '<b>' + esc(imp.scenario) + ' fiziksel etki:</b> crr ×' + fmt(imp.crr_multiplier, 2) + ' · enerji <b>' + signE + fmt(imp.delta_kwh, 2) + ' kWh</b><small>' + noteE + '</small> · sürüş <b>' + signT + fmt(imp.delta_drive_min, 1) + ' dk</b>';
  } else {
    $('v-impact-text').textContent = 'Fiziksel enerji etkisi hesaplandı (RDI %' + d.rdi_pct + ').';
  }
  if (d.rdi_pct > 0) $('haz-rdi').value = Math.max(5, Math.min(100, Math.round(d.rdi_pct)));
}

async function detectSample(sampleId) {
  try {
    const res = await fetch('/api/detect-road', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sample_id: sampleId,
        scenario: $('scenario').value,
        origin_city: $('origin-city').value,
        dest_city: $('dest-city').value,
        vehicle: $('vehicle').value
      })
    });
    const d = await res.json();
    if (!res.ok) throw Error(d.error);
    renderVision(d);
  } catch (e) { notify(e.message); }
}

async function detectUpload() {
  const f = $('road-file').files[0];
  if (!f) { notify('Önce bir dashcam fotoğrafı seçin veya sürükleyin.'); return; }
  const fd = new FormData();
  fd.append('file', f); fd.append('scenario', $('scenario').value);
  fd.append('origin_city', $('origin-city').value); fd.append('dest_city', $('dest-city').value);
  fd.append('vehicle', $('vehicle').value);
  try {
    const res = await fetch('/api/detect-road', { method: 'POST', body: fd });
    const d = await res.json();
    if (!res.ok) throw Error(d.error);
    renderVision(d);
    notify('Fotoğraf analiz edildi: RDI %' + d.rdi_pct);
  } catch (e) { notify(e.message); }
}

async function loadHazards() {
  try {
    const scen = activeHazardScenario();
    const r = await fetch('/api/hazards?scenario=' + encodeURIComponent(scen));
    if (!r.ok) return;
    const d = await r.json();
    const list = d.hazards || [];
    $('badge-hazards').textContent = String(list.length);
    $('hazards-feed').innerHTML = list.map(h =>
      '<div class="poi-card">' +
        '<div class="poi-head"><span class="poi-name">⚠ ' + esc(h.label || 'Yol Hasarı') + '</span><span class="badge bad">RDI %' + fmt(h.rdi * 100) + '</span></div>' +
        '<div class="poi-reason">Koridor: <b>' + esc(prettyScenario(h.scenario)) + '</b> · Kesim: <b>km ' + fmt(h.start_km) + '–' + fmt(h.end_km) + '</b>' + (h.report_count > 1 ? ' · ' + h.report_count + ' doğrulama' : '') + (h.speed_limit_kmh ? ' · Levha: ' + fmt(h.speed_limit_kmh) + ' km/s' : '') + '</div>' +
      '</div>'
    ).join('') || '<div class="empty">Bu rotada aktif kitle kaynaklı hasar bildirimi yok.</div>';
  } catch (e) { console.error(e); }
}

async function saveHazard() {
  const scenario = activeHazardScenario();
  const start_km = Number($('haz-start').value);
  const end_km = Number($('haz-end').value);
  const rdi = Math.max(0.05, Math.min(1.0, Number($('haz-rdi').value) / 100));
  const label = $('haz-label').value.trim() || 'Dashcam Hasar Bildirimi';
  if (end_km <= start_km) { notify('Bitiş km, başlangıç km değerinden büyük olmalıdır.'); return; }
  try {
    const res = await fetch('/api/hazards', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scenario, start_km, end_km, rdi, label,
        speed_limit_kmh: lastVision?.detected_speed_limit_kmh || null
      })
    });
    const d = await res.json();
    if (!res.ok) throw Error(d.error || 'Hasar kaydedilemedi');
    notify('Hasar kitle haritasına kaydedildi (km ' + start_km + '–' + end_km + ')! Rota yeniden hesaplanıyor…');
    await Promise.all([loadHazards(), loadHealth(), calculate()]);
  } catch (e) { notify(e.message); }
}

/* ---------------- 24H WAITING CHART WITH SPLIT-CONFORMAL [P10, P90] BAND ---------------- */
function renderWaitChart(d) {
  lastWaitData = d;
  $('wait-chart-sub').textContent = d.station_name + ' (' + fmt(d.station_power_kw) + ' kW · ' + (d.is_weekend ? 'Hafta Sonu' : 'Hafta İçi') + ') — Split-Conformal [P10, P90] belirsizlik bandı';
  const svg = $('wait-plot'), wrap = $('wait-chart'), tip = $('wait-tip');
  const w = wrap.clientWidth || 420, h = wrap.clientHeight || 215;
  svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
  svg.innerHTML = '';

  const s = d.series || {};
  const q10 = s.ml_nn_q10 || [], q90 = s.ml_nn_q90 || [], nn = s.ml_nn || [], gbdt = s.ml_gbdt || [], syn = s.synthetic || [];
  const all = [...syn, ...gbdt, ...nn, ...q90];
  const ymax = Math.max(12, Math.ceil(Math.max(...all) / 5) * 5);
  const padX = 12, padTop = 12, padBot = 14;
  const xAt = i => padX + (i / 23) * (w - 2 * padX);
  const yAt = v => h - padBot - (v / ymax) * (h - padTop - padBot);

  // Horizontal gridlines & Y ticks
  for (let t = 0; t <= 4; t++) {
    const val = (ymax * t) / 4;
    const y = yAt(val);
    const gl = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    gl.setAttribute('x1', '0'); gl.setAttribute('x2', String(w));
    gl.setAttribute('y1', y.toFixed(1)); gl.setAttribute('y2', y.toFixed(1));
    gl.setAttribute('stroke', 'var(--chart-grid)'); gl.setAttribute('stroke-dasharray', '3,3');
    svg.appendChild(gl);
    const lbl = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    lbl.setAttribute('x', '-6'); lbl.setAttribute('y', (y + 3).toFixed(1));
    lbl.setAttribute('text-anchor', 'end'); lbl.setAttribute('fill', 'var(--muted)');
    lbl.setAttribute('font-size', '9'); lbl.textContent = String(Math.round(val));
    svg.appendChild(lbl);
  }

  // Shaded Split-Conformal [P10, P90] polygon ribbon
  if (q10.length === 24 && q90.length === 24) {
    const upper = q90.map((v, i) => xAt(i).toFixed(1) + ',' + yAt(v).toFixed(1));
    const lower = q10.map((v, i) => xAt(i).toFixed(1) + ',' + yAt(v).toFixed(1)).reverse();
    const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
    poly.setAttribute('points', upper.concat(lower).join(' '));
    poly.setAttribute('fill', '#10b981'); poly.setAttribute('fill-opacity', '0.18');
    svg.appendChild(poly);
  }

  const drawLine = (arr, color, width, dash) => {
    if (!arr.length) return;
    const pts = arr.map((v, i) => xAt(i).toFixed(1) + ',' + yAt(v).toFixed(1)).join(' ');
    const pl = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
    pl.setAttribute('fill', 'none'); pl.setAttribute('stroke', color); pl.setAttribute('stroke-width', width);
    if (dash) pl.setAttribute('stroke-dasharray', dash);
    pl.setAttribute('points', pts);
    svg.appendChild(pl);
  };
  drawLine(syn, '#94a3b8', '1.8', '4,3');
  drawLine(gbdt, '#f59e0b', '2.2', '');
  drawLine(nn, '#10b981', '2.8', '');

  // Interactive hover targets per hour
  for (let i = 0; i < 24; i++) {
    const cx = xAt(i), cy = yAt(nn[i] || 0);
    const hit = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    hit.setAttribute('x', (cx - (w / 48)).toFixed(1)); hit.setAttribute('y', '0');
    hit.setAttribute('width', (w / 24).toFixed(1)); hit.setAttribute('height', String(h));
    hit.setAttribute('fill', 'transparent'); hit.style.cursor = 'crosshair';
    hit.addEventListener('mouseenter', () => {
      const band = (q10.length && q90.length) ? '<br>Conformal [P10, P90]: ' + fmt(q10[i], 1) + '–' + fmt(q90[i], 1) + ' dk' : '';
      tip.innerHTML = '<b>Saat ' + String(i).padStart(2, '0') + ':00</b> · Sinir Ağı: ' + fmt(nn[i], 1) + ' dk · GBDT: ' + fmt(gbdt[i], 1) + ' dk' + band;
      tip.style.display = 'block';
      tip.style.left = Math.min(w - 190, Math.max(4, cx - 70)) + 'px';
      tip.style.top = Math.max(4, cy - 48) + 'px';
    });
    hit.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
    svg.appendChild(hit);
  }
}

async function loadWaitProfile() {
  try {
    const scen = $('scenario').value;
    const qs = new URLSearchParams({
      scenario: scen,
      origin_city: $('origin-city').value,
      dest_city: $('dest-city').value,
      is_weekend: waitWeekend ? '1' : '0',
    });
    const r = await fetch('/api/waiting-profile?' + qs.toString());
    if (r.ok) renderWaitChart(await r.json());
  } catch (e) { console.error(e); }
}

/* ---------------- PROVENANCE, HEALTH & TRIP HISTORY ---------------- */
async function loadProvenance() {
  try {
    const r = await fetch('/api/provenance');
    if (!r.ok) return;
    const p = await r.json();
    $('prov-status').textContent = p.integrity_ok ? '✓ 10/10 SHA-256 OK' : '⚠ Uyarı';
    const b = p.ai_backends || {};
    const pills = [
      ['ABSA Sözlük', b.absa_lexicon], ['BERTurk', b.absa_berturk_ready],
      ['CV Baz', b.vision_heuristic], ['YOLOv8s-RDD', b.vision_yolov8_ready],
      ['GBDT', b.waiting_gbdt], ['Lag-MLP', b.waiting_seq_mlp], ['PyTorch LSTM', b.waiting_pytorch_lstm_ready]
    ].map(([k, ok]) => '<span class="badge ' + (ok ? '' : 'warn') + '">' + esc(k) + ': ' + (ok ? 'Hazır' : 'Opsiyonel') + '</span>').join(' ');
    const mrows = (p.manifests || []).slice(0, 6).map(m =>
      '<div class="poi-card" style="padding:7px 10px"><div class="poi-head"><span><b>' + esc(m.manifest) + '</b> · ' + esc(m.source) + '</span><span class="badge ' + (m.integrity_ok ? '' : 'bad') + '">' + (m.integrity_ok ? 'SHA-256 OK' : 'Hata') + '</span></div></div>'
    ).join('');
    $('prov-body').innerHTML =
      '<div style="font-size:11.5px;color:var(--muted)">İstasyon: <b>' + fmt(p.total_corridor_stations) + '</b> · Manifest: <b>' + fmt(p.manifest_count) + '</b> · POI Modu: <b>' + esc(p.poi_mode) + '</b></div>' +
      '<div style="display:flex;flex-wrap:wrap;gap:5px">' + pills + '</div>' + mrows;
  } catch (e) { console.error(e); }
}

async function loadHealth() {
  try {
    const r = await fetch('/health');
    if (!r.ok) return;
    const h = await r.json();
    const db = h.db || {};
    $('health-text').textContent = 'API v' + esc(h.version || '4.2') + ' · Aktif';
    $('db-pill').textContent = '🗄 SQLite: ' + fmt(db.trips) + ' rota · ' + fmt(db.active_hazards) + ' hasar · ' + fmt(db.poi_reviews) + ' yorum';
    $('badge-trips').textContent = String(db.trips || 0);
    $('badge-hazards').textContent = String(db.active_hazards || 0);
    $('badge-reviews').textContent = String(db.poi_reviews || 0);
  } catch (e) { console.error(e); }
}

async function loadTrips() {
  try {
    const r = await fetch('/api/trips?limit=15');
    if (!r.ok) return;
    const d = await r.json();
    const list = d.trips || [];
    $('badge-trips').textContent = String(d.total != null ? d.total : list.length);
    $('trips-rows').innerHTML = list.map(t =>
      '<tr><td class="mono">' + esc((t.created_at || '').slice(0, 16).replace('T', ' ')) + '</td>' +
      '<td><b>' + esc(t.origin_name) + ' → ' + esc(t.dest_name) + '</b></td>' +
      '<td>' + esc(VEHICLE_LABELS_TR[t.vehicle] || t.vehicle) + '</td>' +
      '<td><span class="badge">' + esc(MODE_LABELS_TR[t.mode] || t.mode) + '</span></td>' +
      '<td>' + timeText(t.total_min) + '</td>' +
      '<td class="mono">' + fmt(t.cost_try) + ' ₺</td>' +
      '<td class="mono">' + fmt(t.co2_kg, 1) + ' kg</td>' +
      '<td>' + fmt(t.stops) + '</td></tr>'
    ).join('') || '<tr><td colspan="8" class="empty">Henüz kaydedilmiş yolculuk geçmişi yok.</td></tr>';
  } catch (e) { console.error(e); }
}

/* ---------------- NLU NATURAL LANGUAGE ASSISTANT ---------------- */
async function runNLU() {
  const q = $('nlu-input').value.trim();
  if (!q) return;
  const btn = $('nlu-btn');
  btn.disabled = true; btn.textContent = 'Anlaşılıyor…';
  try {
    const res = await fetch('/api/assistant', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q, defaults: lastPayload || {} })
    });
    const d = await res.json();
    if (!res.ok) throw Error(d.error || 'Sorgu anlaşılamadı');

    const isOod = d.intent === 'out_of_domain';
    $('nlu-intent-tag').textContent = (isOod ? '⚠ ALAN-DIŞI (OOD)' : '✓ Niyet: ' + d.intent) + ' (%' + Math.round(d.confidence * 100) + ')';
    const chips = (d.extracted_keys || []).map(k =>
      '<span class="badge">' + esc((d.slot_labels && d.slot_labels[k]) || k) + ': ' + esc(d.slots[k]) + '</span>'
    ).join(' ');
    const out = $('nlu-out');
    out.className = 'nlu-out' + (isOod ? ' ood' : '');
    out.style.display = 'block';
    out.innerHTML = '<div style="margin-bottom:6px;font-weight:600">' + esc(d.reply) + '</div><div style="display:flex;flex-wrap:wrap;gap:5px">' + chips + '</div>';
    if (isOod) return;

    const s = d.slots || {};
    if (s.scenario && SCENARIO_TO_CITIES[s.scenario]) {
      const [co, cd] = SCENARIO_TO_CITIES[s.scenario];
      $('origin-city').value = co; $('dest-city').value = cd;
      syncCitySelection();
    } else if (s.origin_city && s.dest_city) {
      $('origin-city').value = s.origin_city; $('dest-city').value = s.dest_city;
      syncCitySelection();
    }
    if (s.vehicle) $('vehicle').value = s.vehicle;
    if (s.soc != null) { $('soc').value = Math.round(s.soc / 5) * 5; syncSocGauge(); }
    if (s.departure_hour != null) {
      const hh = Math.floor(s.departure_hour), mm = Math.round((s.departure_hour - hh) * 60) % 60;
      $('hour').value = String(hh).padStart(2, '0') + ':' + String(mm).padStart(2, '0');
    }
    if (s.month) $('month').value = String(s.month);
    if (s.mode) {
      $('mode').value = s.mode; currentMode = s.mode;
      document.querySelectorAll('.mode').forEach(b => b.classList.toggle('active', b.dataset.mode === currentMode));
    }
    if (s.break_profile) $('break-profile').value = s.break_profile;
    if (s.waiting_model) $('waiting-model').value = s.waiting_model;
    if (s.road_rdi != null) {
      $('rdi').value = Math.round(s.road_rdi * 20) * 5;
      detectedSpeedLimit = s.speed_limit_kmh || null;
      syncRdiLabel();
    }

    if (d.intent === 'analyze_review' && d.review_text) {
      $('review-input').value = d.review_text;
      switchTab('tab-nlp');
      await runABSA();
    } else if (d.intent === 'detect_road') {
      switchTab('tab-vision');
      await detectSample(d.sample_scene || 'bolu_cracks');
    } else if (d.intent === 'what_if') {
      await calculate();
      switchTab('tab-xai');
      await runWhatIf();
    } else {
      switchTab('tab-route');
      await calculate();
      loadWaitProfile();
    }
  } catch (e) { notify(e.message); }
  finally { btn.disabled = false; btn.textContent = 'Asistana Sor ⚡'; }
}

/* ---------------- MARKDOWN EXPORT ---------------- */
function exportMarkdownReport() {
  if (!lastData) return;
  const c = lastData.chosen, w = lastData.world || {};
  const lines = [
    '# Yörünge Yolculuk Özeti', '',
    '- **Rota:** ' + (lastPayload.scenario === '__custom__' ? (lastPayload.origin_city + ' → ' + lastPayload.dest_city) : (LABELS[lastPayload.scenario] || lastPayload.scenario)) + ' (' + fmt(lastData.meta?.route_km || c.km) + ' km)',
    '- **Mod / Mola Profili / Bekleme Modeli:** ' + lastPayload.mode + ' / ' + (w.break_profile || 'dengeli') + ' / ' + (w.waiting_model || 'ml_nn'),
    '- **Toplam Süre:** ' + timeText(c.total_min) + ' | **Ücret:** ' + fmt(c.fee_try) + ' TL | **Yıpranma:** ' + fmt(c.wear_try) + ' TL | **CO₂:** ' + fmt(c.co2_kg, 1) + ' kg',
    '- **Mola Kalitesi (ABSA):** ' + (c.break_quality == null ? '—' : '%' + fmt(100 * c.break_quality)) + ' | **YOLO RDI:** %' + fmt((w.road_rdi || 0) * 100),
    '', '## Şarj Durakları ve Mola Önerileri',
  ];
  (lastData.stops || []).forEach((s, i) => {
    lines.push((i + 1) + '. **' + s['İstasyon'] + '** (' + s['Operatör'] + ', ' + s['Tür'] + ' ' + fmt(s['Güç (kW)']) + ' kW) — Varış ' + s['Varış saati'] + ', Şarj ' + fmt(s['Şarj (dk)']) + ' dk');
    const rec = (lastData.stop_recommendations || [])[i];
    if (rec) (rec.recommendations || []).forEach(p => lines.push('   - *' + p.name + '* (' + p.category_label + ', %' + p.score_pct + '): ' + p.reason));
  });
  const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'yorunge_yolculuk.md'; a.click();
  notify('Yolculuk özeti (.md) indirildi.');
}

/* ---------------- BOOT & EVENT BINDINGS ---------------- */
async function boot() {
  initMap();
  syncSocGauge();
  try {
    const r = await fetch('/api/config'), cfg = await r.json();
    $('scenario').innerHTML =
      cfg.scenarios.map(s => '<option value="' + s + '">' + (LABELS[s] || s) + '</option>').join('') +
      '<option value="__custom__">Serbest Şehirlerarası (81 İl · Dinamik)</option>';
    if (cfg.default_scenario) $('scenario').value = cfg.default_scenario;

    const cityOpts = (cfg.cities || []).map(c => '<option value="' + esc(c) + '">' + esc(c) + '</option>').join('');
    $('origin-city').innerHTML = cityOpts;
    $('dest-city').innerHTML = cityOpts;
    if ((cfg.cities || []).includes('İstanbul')) $('origin-city').value = 'İstanbul';
    if ((cfg.cities || []).includes('Ankara')) $('dest-city').value = 'Ankara';
    syncCitySelection();

    VEHICLE_LABELS_TR = Object.fromEntries((cfg.profiles || []).map(p => [p.id, p.name]));
    const genericIds = new Set(['kompakt', 'orta', 'uzun']);
    const realEvs = (cfg.profiles || []).filter(p => !genericIds.has(p.id));
    const genEvs = (cfg.profiles || []).filter(p => genericIds.has(p.id));
    $('vehicle').innerHTML =
      '<optgroup label="Gerçek Türkiye EV Modelleri (' + realEvs.length + ')">' +
        realEvs.map(p => '<option value="' + p.id + '">' + esc(p.name) + '</option>').join('') +
      '</optgroup>' +
      (genEvs.length ? '<optgroup label="Jenerik Baz Profiller (Akademik)">' +
        genEvs.map(p => '<option value="' + p.id + '">' + esc(p.name) + '</option>').join('') +
      '</optgroup>' : '');
    if (cfg.profiles.some(p => p.id === 'togg_t10x_v2')) $('vehicle').value = 'togg_t10x_v2';
    else $('vehicle').value = 'orta';

    $('break-profile').innerHTML = (cfg.break_profiles || []).map(b => '<option value="' + b.id + '">' + esc(b.label) + '</option>').join('');
    $('month').innerHTML = MONTHS.map((n, i) => '<option value="' + (i + 1) + '">' + n + '</option>').join('');
    $('month').value = String(new Date().getMonth() + 1);

    $('sample-scenes').innerHTML = (cfg.sample_road_scenes || []).map(sc =>
      '<button class="pill" data-scene="' + sc.id + '">' + esc(sc.title) + '</button>'
    ).join('');
    document.querySelectorAll('[data-scene]').forEach(btn => btn.addEventListener('click', () => detectSample(btn.dataset.scene)));

    await Promise.all([
      calculate(), runABSA(), detectSample('bolu_cracks'),
      loadWaitProfile(), loadProvenance(), loadHealth(), loadHazards(), loadReviews(), loadTrips()
    ]);
  } catch (e) {
    notify('API bağlantısı kurulamadı. python api.py ile başlatın.');
    console.error(e);
  }
}

/* Events */
$('theme-toggle').addEventListener('click', () => {
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  applyTheme(isDark ? 'light' : 'dark');
});
$('menu-toggle').addEventListener('click', () => {
  const open = $('mobile-drawer').classList.toggle('open');
  $('menu-toggle').setAttribute('aria-expanded', open ? 'true' : 'false');
});
$('hero-ask-btn').addEventListener('click', () => {
  $('nlu-bar').scrollIntoView({ behavior: 'smooth', block: 'center' });
  $('nlu-input').focus();
});
document.querySelectorAll('[data-tab]').forEach(b => b.addEventListener('click', () => {
  switchTab(b.dataset.tab);
  $('mobile-drawer').classList.remove('open');
  $('menu-toggle').setAttribute('aria-expanded', 'false');
  if (b.closest('.site-footer') || b.closest('.features-section')) {
    $('planner').scrollIntoView({ behavior: 'smooth' });
  }
}));
document.querySelectorAll('.footer-route').forEach(b => b.addEventListener('click', () => {
  $('origin-city').value = b.dataset.from;
  $('dest-city').value = b.dataset.to;
  switchTab('tab-route');
  syncCitySelection(); loadWaitProfile(); loadHazards(); calculate();
  $('planner').scrollIntoView({ behavior: 'smooth' });
}));
$('fit-map-btn').addEventListener('click', () => { if (routeLayer && map) map.fitBounds(routeLayer.getBounds().pad(0.14)); });
$('origin-city').addEventListener('change', () => {
  clearNluBanner(); syncCitySelection(); loadWaitProfile(); loadHazards(); calculate();
});
$('dest-city').addEventListener('change', () => {
  clearNluBanner(); syncCitySelection(); loadWaitProfile(); loadHazards(); calculate();
});
$('swap-cities').addEventListener('click', () => {
  const o = $('origin-city').value, d = $('dest-city').value;
  $('origin-city').value = d; $('dest-city').value = o;
  clearNluBanner(); syncCitySelection(); loadWaitProfile(); loadHazards(); calculate();
});
document.querySelectorAll('.qroute').forEach(b => b.addEventListener('click', () => {
  $('origin-city').value = b.dataset.from;
  $('dest-city').value = b.dataset.to;
  clearNluBanner(); syncCitySelection(); loadWaitProfile(); loadHazards(); calculate();
}));
$('soc').addEventListener('input', syncSocGauge);
$('rdi').addEventListener('input', () => { detectedSpeedLimit = null; syncRdiLabel(); });
$('submit').addEventListener('click', calculate);
$('export-md-btn').addEventListener('click', exportMarkdownReport);
$('whatif-btn').addEventListener('click', runWhatIf);
$('nlu-btn').addEventListener('click', runNLU);
$('nlu-input').addEventListener('keydown', e => { if (e.key === 'Enter') runNLU(); });
document.querySelectorAll('[data-nlu]').forEach(b => b.addEventListener('click', () => { $('nlu-input').value = b.dataset.nlu; runNLU(); }));

$('analyze-btn').addEventListener('click', runABSA);
$('save-review-btn').addEventListener('click', saveReview);
document.querySelectorAll('[data-review]').forEach(b => b.addEventListener('click', () => { $('review-input').value = b.dataset.review; runABSA(); }));

$('upload-road-btn').addEventListener('click', detectUpload);
$('save-hazard-btn').addEventListener('click', saveHazard);
$('apply-road-btn').addEventListener('click', () => {
  if (!lastVision) return;
  $('rdi').value = Math.round(lastVision.rdi * 20) * 5;
  detectedSpeedLimit = lastVision.detected_speed_limit_kmh || null;
  syncRdiLabel();
  switchTab('tab-route');
  notify('YOLO yol hasarı (%' + lastVision.rdi_pct + ') ve hız levhası rotaya uygulanıyor…');
  calculate();
});

// Drag & Drop zone
const dz = $('dropzone');
dz.addEventListener('click', () => $('road-file').click());
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('dragover');
  if (e.dataTransfer.files.length) {
    $('road-file').files = e.dataTransfer.files;
    $('dropzone-file').textContent = 'Seçilen dosya: ' + e.dataTransfer.files[0].name;
    detectUpload();
  }
});
$('road-file').addEventListener('change', () => {
  if ($('road-file').files[0]) $('dropzone-file').textContent = 'Seçilen dosya: ' + $('road-file').files[0].name;
});

$('btn-weekday').addEventListener('click', () => {
  waitWeekend = false;
  $('btn-weekday').classList.add('active'); $('btn-weekend').classList.remove('active');
  loadWaitProfile();
});
$('btn-weekend').addEventListener('click', () => {
  waitWeekend = true;
  $('btn-weekend').classList.add('active'); $('btn-weekday').classList.remove('active');
  loadWaitProfile();
});
$('refresh-trips-btn').addEventListener('click', loadTrips);
$('station-search')?.addEventListener('input', e => {
  const q = trLower(e.target.value.trim());
  if (!q) { renderStationsTable(allStationsCache); return; }
  renderStationsTable(allStationsCache.filter(s => trLower(s.name + ' ' + s.operator).includes(q)));
});

$('mode').addEventListener('change', e => {
  currentMode = e.target.value;
  document.querySelectorAll('.mode').forEach(b => b.classList.toggle('active', b.dataset.mode === currentMode));
  calculate();
});
document.querySelectorAll('.mode').forEach(b => b.addEventListener('click', () => {
  $('mode').value = b.dataset.mode; currentMode = b.dataset.mode;
  document.querySelectorAll('.mode').forEach(x => x.classList.toggle('active', x === b));
  calculate();
}));

window.addEventListener('resize', () => {
  if (lastData) renderChart(lastData.pareto || []);
  if (lastWaitData) renderWaitChart(lastWaitData);
});

window.YorungeApp = {
  getMap: () => map,
  getLastData: () => lastData,
  getLastPayload: () => lastPayload,
  activeHazardScenario,
  calculate,
  loadHazards,
  loadHealth,
  notify,
  switchTab,
  setRdiAndSpeed: (rdi, speedLimit) => {
    $('rdi').value = Math.round(Math.max(0, Math.min(1, Number(rdi || 0))) * 20) * 5;
    detectedSpeedLimit = speedLimit || null;
    syncRdiLabel();
  },
};

boot();
