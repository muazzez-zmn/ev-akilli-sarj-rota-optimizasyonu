const $=id=>document.getElementById(id);
let map,routeLayer,markers=[],currentMode='balanced',lastPayload,lastData,detectedSpeedLimit=null,lastVision=null;
const MONTHS=['Ocak','Şubat','Mart','Nisan','Mayıs','Haziran','Temmuz','Ağustos','Eylül','Ekim','Kasım','Aralık'];
const labels={'istanbul-ankara':'İstanbul → Ankara','istanbul-izmir':'İstanbul → İzmir','ankara-antalya':'Ankara → Antalya','bursa-ankara':'Bursa → Ankara'};
function esc(v){return String(v==null?'':v).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]))}
function notify(msg){const t=$('toast');t.textContent=msg;t.style.display='block';setTimeout(()=>t.style.display='none',3500)}
function fmt(n,d=0){return Number(n||0).toLocaleString('tr-TR',{minimumFractionDigits:d,maximumFractionDigits:d})}
function timeText(min){return Math.floor(min/60)+' sa '+Math.round(min%60)+' dk'}
function pct(x){return x==null?'—':'%'+fmt(100*x)}
function initMap(){map=L.map('map',{zoomControl:true,scrollWheelZoom:false}).setView([39,35],6);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'© OpenStreetMap contributors',maxZoom:19}).addTo(map)}
function clearMap(){if(routeLayer)map.removeLayer(routeLayer);markers.forEach(m=>map.removeLayer(m));markers=[]}
function drawMap(data){
  clearMap();
  if(data.geometry?.length>1){routeLayer=L.polyline(data.geometry,{color:'#14744e',weight:5,opacity:.9,lineCap:'round'}).addTo(map);map.fitBounds(routeLayer.getBounds().pad(.13))}
  data.stations.forEach(s=>{
    const chosen=s.selected;
    const m=L.circleMarker([s.lat,s.lon],{radius:chosen?8:5,color:'#fff',weight:2,fillColor:chosen?'#f2a338':'#4b9d70',fillOpacity:.95}).addTo(map);
    m.bindPopup('<b>'+esc(s.name)+'</b><br>'+esc(s.operator)+' · '+(s.dc?'DC':'AC')+' '+fmt(s.power_kw)+' kW<br>'+esc(s.connectors.join(', '))+'<br>Model fiyatı: '+fmt(s.price,2)+' ₺/kWh<br>Kaynak: '+esc(s.source));
    markers.push(m);
  });
  (data.road_markers||[]).forEach(rm=>{
    const col=rm.severity==='yüksek'?'#dc2626':(rm.severity==='orta'?'#d97706':'#0f766e');
    const m=L.circleMarker([rm.lat,rm.lon],{radius:9,color:'#fff',weight:2.5,fillColor:col,fillOpacity:.92}).addTo(map);
    m.bindPopup('<b>⚠ '+esc(rm.label)+'</b><br>Yuvarlanma direnci çarpanı: ×'+fmt(rm.crr_multiplier,2));
    markers.push(m);
  });
  if(!data.geometry?.length)map.setView([39,35],6);
}
function renderStops(data){
  const list=$('stops');$('stop-summary').textContent=data.stops.length+' durak';
  if(!data.stops.length){list.innerHTML='<div class="empty">Bu rota için şarj durağı gerekmiyor.</div>';return}
  const recList=data.stop_recommendations||[];
  list.innerHTML=data.stops.map((s,i)=>{
    const recBlock=recList[i];
    const pois=(recBlock?.recommendations||[]).map(p=>{
      const chips=Object.values(p.aspects||{}).map(a=>'<span class="asp-chip">'+esc(a.label.split(' & ')[0])+' <b>%'+a.pct+'</b></span>').join('');
      return '<div class="poi-card"><div class="poi-head"><span><span class="poi-name">'+esc(p.name)+'</span> <span class="poi-cat">'+esc(p.category_label)+'</span></span><span class="poi-score">★ %'+p.score_pct+'</span></div><div class="poi-reason">'+esc(p.reason)+'</div><div class="asp-mini">'+chips+'</div></div>';
    }).join('');
    return '<div class="stop"><div class="stop-top"><div class="stop-num">'+(i+1)+'</div><div><div class="stop-name">'+esc(s['İstasyon'])+'</div><div class="stop-meta">'+esc(s['Operatör'])+' · '+esc(s['Tür'])+' '+fmt(s['Güç (kW)'])+' kW · Varış '+esc(s['Varış saati'])+' · '+fmt(s['Enerji (kWh)'],1)+' kWh</div><div class="stop-meta">Şarj '+fmt(s['Şarj (dk)'])+' dk · bekleme '+fmt(s['Bekleme (dk)'])+' dk · çıkış %'+fmt(s['Çıkış SoC (%)'])+'</div></div><div class="stop-cost">'+fmt(s['Ücret (TL)'])+' ₺<small>yıpr. '+fmt(s['Yıpranma (TL)'])+' ₺ · '+fmt(s['CO2 (kg)'],1)+' kg CO2</small></div></div>'+(pois?'<div class="poi-strip">'+pois+'</div>':'')+'</div>';
  }).join('');
}
function renderChart(rows){
  const svg=$('plot'),w=$('chart').clientWidth||360,h=$('chart').clientHeight||170;
  svg.setAttribute('viewBox','0 0 '+w+' '+h);svg.setAttribute('preserveAspectRatio','none');svg.innerHTML='';
  if(!rows.length)return;
  const xs=rows.map(x=>x['Süre (dk)']),ys=rows.map(x=>x['Maliyet (TL)']),cs=rows.map(x=>x['CO2 (kg)']),cmin=Math.min(...cs),cmax=Math.max(...cs),xmin=Math.min(...xs),xmax=Math.max(...xs)||xmin+1,ymin=Math.min(...ys),ymax=Math.max(...ys)||ymin+1;
  rows.forEach(r=>{
    const x=7+(r['Süre (dk)']-xmin)/(xmax-xmin||1)*(w-14),y=h-7-(r['Maliyet (TL)']-ymin)/(ymax-ymin||1)*(h-14);
    const c=document.createElementNS('http://www.w3.org/2000/svg','circle');
    c.setAttribute('cx',x);c.setAttribute('cy',y);
    c.setAttribute('r',(r['Seçilen']?2.2:0)+3.5+3.5*(r['CO2 (kg)']-cmin)/((cmax-cmin)||1));
    c.setAttribute('fill',r['Seçilen']?'#f2a338':'#318258');c.setAttribute('stroke','#fff');c.setAttribute('stroke-width','2');
    const title=document.createElementNS('http://www.w3.org/2000/svg','title');
    title.textContent=fmt(r['Süre (dk)'])+' dk · '+fmt(r['Maliyet (TL)'])+' ₺ · '+fmt(r['CO2 (kg)'],1)+' kg CO2 · Mola %'+fmt(r['Mola Kalitesi (%)']);
    c.appendChild(title);svg.appendChild(c);
  });
}
function renderStations(data){
  $('station-count').textContent=data.stations.length+' istasyon';
  $('station-rows').innerHTML=data.stations.map(s=>'<tr><td><b>'+esc(s.name)+'</b>'+(s.selected?' <span class="badge">önerilen</span>':'')+'</td><td>'+esc(s.operator)+'</td><td>'+(s.dc?'DC':'AC')+' · '+fmt(s.power_kw)+' kW</td><td>'+esc(s.connectors.join(', '))+'</td><td>'+fmt(s.price,2)+' ₺/kWh</td><td>'+(s.data_age_days==null?'—':fmt(s.data_age_days)+' gün')+'</td></tr>').join('')||'<tr><td colspan="6" class="empty">Aday istasyon bulunamadı.</td></tr>';
}
function renderCompare(data){
  const w=data.world;
  $('world-tag').textContent=MONTHS[w.month-1]+' · '+fmt(w.temp_c,1)+' °C · RDI %'+fmt((w.road_rdi||0)*100);
  $('compare-rows').innerHTML=(data.baselines||[]).map(b=>'<tr><td><b>'+esc(b['Strateji'])+'</b></td><td>'+(b['Süre (dk)']==null?'—':timeText(b['Süre (dk)']))+'</td><td>'+(b['Ücret (TL)']==null?'—':fmt(b['Ücret (TL)'])+' ₺')+'</td><td>'+(b['Yıpranma (TL)']==null?'—':fmt(b['Yıpranma (TL)'])+' ₺')+'</td><td>'+(b['CO2 (kg)']==null?'—':fmt(b['CO2 (kg)'],1)+' kg')+'</td><td>'+(b['Varış SoC (%)']==null?'—':'%'+fmt(b['Varış SoC (%)']))+'</td><td>'+(b['Varış olasılığı (%)']==null?'—':'%'+fmt(b['Varış olasılığı (%)']))+'</td><td>'+(b['Uygulanabilir']?'<span class="badge">güvenli</span>':'<span class="no">'+esc(b['Not']||'uygulanamaz')+'</span>')+'</td></tr>').join('');
}
function render(data){
  if(!data.feasible){notify(data.message);$('stops').innerHTML='<div class="empty">'+data.message+'</div>';return}
  const c=data.chosen,w=data.world,rel=c.reliability||{};
  $('duration').textContent=timeText(c.total_min);$('drive-sub').textContent='sürüş '+timeText(c.drive_min)+' · bekleme '+fmt(c.wait_min)+' dk';
  $('cost').textContent=fmt(c.fee_try)+' ₺';$('stop-count').textContent=fmt(c.stops)+' durak · '+fmt(c.grid_kwh,1)+' kWh';
  $('wear').textContent=fmt(c.wear_try)+' ₺';$('wear-sub').textContent='toplam '+fmt(c.cost_try)+' ₺ (ücret + yıpranma)';
  $('co2').textContent=fmt(c.co2_kg,1)+' kg';$('co2-sub').textContent=(w.carbon_hourly?'EPİAŞ saatlik':'TR 2023 ort.')+' · CO2e';
  $('reliab').textContent=pct(rel.success);$('reliab').className=rel.success>=.95?'good':(rel.success>=.85?'warn':'bad');
  $('reliab-sub').textContent='%'+fmt(100*w.p_fail)+' arızada · P95 '+(rel.p95_min==null?'—':timeText(rel.p95_min));
  $('break-q').textContent=c.break_quality==null?'—':'%'+fmt(100*c.break_quality);
  $('arrival-sub').textContent='varış SoC %'+fmt(c.arrival_soc)+' · crr ×'+fmt(w.crr_multiplier||1,2);
  $('route-title').textContent=(labels[lastPayload.scenario]||lastPayload.scenario)+' rotası';
  $('route-distance').textContent=fmt(data.meta.route_km)+' km · '+data.meta.station_count+' istasyon'+(w.road_rdi>0?' · ⚠ RDI %'+fmt(w.road_rdi*100):'');
  $('world-badge').textContent='◷ '+MONTHS[w.month-1]+' · '+fmt(w.temp_c,1)+' °C · '+(w.absa_backend||'ABSA');
  $('absa-backend-tag').textContent=w.absa_backend||'ABSA';
  $('alert-text').textContent=data.meta.station_count+' aday istasyon · Sıcaklık: '+w.temp_source+' · Karbon: '+w.carbon_source+' · ABSA motoru: '+(w.absa_backend||'—')+' · Yol durumu: RDI %'+fmt((w.road_rdi||0)*100)+(w.speed_limit_kmh?' (hız levhası '+fmt(w.speed_limit_kmh)+' km/s)':'')+' (yuvarlanma direnci ×'+fmt(w.crr_multiplier||1,2)+').';
  lastData=data;renderStops(data);renderChart(data.pareto||[]);renderCompare(data);renderStations(data);drawMap(data);
  $('xai-reasons').innerHTML=(data.explanation||[]).map(r=>'<li>'+esc(r)+'</li>').join('');
}
async function runWhatIf(){
  if(!lastPayload)return;
  const btn=$('whatif-btn');btn.disabled=true;btn.textContent='5 senaryo hesaplanıyor…';
  try{
    const res=await fetch('/api/what-if',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(lastPayload)});
    const d=await res.json();if(!res.ok)throw Error(d.error||'What-If hesaplanamadı');
    if(d.reasons?.length)$('xai-reasons').innerHTML=d.reasons.map(r=>'<li>'+esc(r)+'</li>').join('');
    if(d.top_recommendation){$('xai-top-rec').style.display='flex';$('xai-top-rec').innerHTML='<span><b>★ Öneri:</b> '+esc(d.top_recommendation)+'</span>'}
    $('xai-grid').innerHTML=(d.counterfactuals||[]).map(c=>{
      const dmin=c.delta_min==null?'—':(c.delta_min>0?'+':'')+fmt(c.delta_min)+' dk';
      const dcost=c.delta_cost_try==null?'—':(c.delta_cost_try>0?'+':'')+fmt(c.delta_cost_try)+' ₺';
      const cls=c.delta_min!=null&&c.delta_min<=-3?'badge':(c.delta_min!=null&&c.delta_min>=10?'badge bad':'badge warn');
      return '<div class="poi-card"><div class="poi-head"><span class="poi-name">'+esc(c.label)+'</span><span class="'+cls+'">'+dmin+'</span></div><div class="poi-reason">'+esc(c.insight)+'</div><div class="asp-mini"><span class="asp-chip">Maliyet <b>'+dcost+'</b></span><span class="asp-chip">Durak <b>'+(c.delta_stops==null?'—':(c.delta_stops>0?'+':'')+c.delta_stops)+'</b></span></div></div>';
    }).join('');
  }catch(e){notify(e.message)}finally{btn.disabled=false;btn.textContent='5 Karşı-Olgusal Senaryoyu Çalıştır ⚡'}
}
async function calculate(){
  const [h,m]=$('hour').value.split(':').map(Number);
  lastPayload={
    scenario:$('scenario').value,vehicle:$('vehicle').value,soc:Number($('soc').value),
    arrival_floor:Number($('floor').value),departure_hour:h+m/60,month:Number($('month').value),
    time_value:Number($('vot').value),mode:currentMode,break_profile:$('break-profile').value,
    waiting_model:$('waiting-model').value,
    road_rdi:Number($('rdi').value)/100,speed_limit_kmh:detectedSpeedLimit
  };
  const isCustom=$('scenario').value==='__custom__';
  if(isCustom){
    lastPayload.origin_city=$('origin-city').value;
    lastPayload.dest_city=$('dest-city').value;
  }
  const b=$('submit');b.disabled=true;b.textContent='Hesaplanıyor…';
  try{
    const endpoint=isCustom?'/api/plan-custom':'/api/plan';
    const res=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(lastPayload)});
    const data=await res.json();if(!res.ok)throw Error(data.error||'Plan hesaplanamadı');
    if(isCustom&&!data.meta)data.meta={origin_name:data.origin_name,dest_name:data.dest_name,route_km:data.chosen?data.chosen.km:0};
    render(data);
  }catch(e){notify(e.message);console.error(e)}finally{b.disabled=false;b.innerHTML='⚡ &nbsp; Rotayı &amp; Molaları Hesapla'}
}
async function runABSA(){
  const text=$('review-input').value.trim();if(!text)return;
  try{
    const res=await fetch('/api/analyze-review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
    const d=await res.json();if(!res.ok)throw Error(d.error);
    const polMap={positive:['Olumlu','badge'],neutral:['Nötr','badge warn'],negative:['Olumsuz','badge bad']};
    const [lbl,cls]=polMap[d.overall_polarity]||['Nötr','badge'];
    $('absa-overall').className=cls;$('absa-overall').textContent='Genel: '+lbl+' (%'+fmt(d.overall_score*100)+')';
    $('absa-backend-tag').textContent=d.backend;
    $('absa-bars').innerHTML=Object.values(d.aspects).map(a=>{
      const p=Math.round(a.score*100);const c=a.polarity==='positive'?'pos':(a.polarity==='negative'?'neg':'neu');
      return '<div class="bar-row"><span>'+a.label+(a.mentioned?'':' <small style="color:#a3afa8">(yok)</small>')+'</span><div class="bar-track"><div class="bar-fill '+c+'" style="width:'+p+'%"></div></div><b>%'+p+'</b></div>';
    }).join('');
  }catch(e){notify(e.message)}
}
function renderVision(d){
  lastVision=d;$('vision-preview').style.display='block';
  if(d.annotated_image)$('vision-img').src=d.annotated_image;
  $('vision-backend-tag').textContent=d.backend;
  $('v-rdi').textContent='%'+d.rdi_pct+' ('+d.risk_level+')';
  $('v-speed').textContent=d.detected_speed_limit_kmh?fmt(d.detected_speed_limit_kmh)+' km/s':'Tespit yok';
  $('v-counts').textContent=d.damage_total+' hasar / '+d.sign_total+' levha';
  $('v-dets').innerHTML=(d.detections||[]).map(x=>'<span class="det-tag '+(x.kind==='damage'?'dmg':'sgn')+'">'+esc(x.code)+' · '+esc(x.label_tr)+' (%'+Math.round(x.confidence*100)+')</span>').join('')||'<span class="badge">Temiz yol · Hasar tespit edilmedi</span>';
  const imp=d.physics_impact;
  if(imp){
    const signE=imp.delta_kwh>=0?'+':'';const signT=imp.delta_drive_min>=0?'+':'';
    $('v-impact-text').innerHTML='<b>'+imp.scenario+' fiziksel etki:</b> crr ×'+fmt(imp.crr_multiplier,2)+' · enerji <b>'+signE+fmt(imp.delta_kwh,2)+' kWh</b> · sürüş <b>'+signT+fmt(imp.delta_drive_min,1)+' dk</b>';
  }
}
async function detectSample(sampleId){
  try{
    const res=await fetch('/api/detect-road',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sample_id:sampleId,scenario:$('scenario').value,vehicle:$('vehicle').value})});
    const d=await res.json();if(!res.ok)throw Error(d.error);
    renderVision(d);
  }catch(e){notify(e.message)}
}
async function detectUpload(){
  const f=$('road-file').files[0];if(!f){notify('Önce bir yol fotoğrafı seçin.');return}
  const fd=new FormData();fd.append('file',f);fd.append('scenario',$('scenario').value);fd.append('vehicle',$('vehicle').value);
  try{
    const res=await fetch('/api/detect-road',{method:'POST',body:fd});
    const d=await res.json();if(!res.ok)throw Error(d.error);
    renderVision(d);
  }catch(e){notify(e.message)}
}
function syncRdiLabel(){
  const v=Number($('rdi').value);
  $('rdi-label').textContent='%'+v+(v===0?' (Temiz)':(v<50?' (Orta Hasar)':' (Ağır Hasar)'));
  $('speed-limit-tag').textContent='Hız levhası: '+(detectedSpeedLimit?fmt(detectedSpeedLimit)+' km/s':'yok');
}
let waitWeekend=false;
function renderWaitChart(d){
  $('wait-chart-sub').textContent=d.station_name+' ('+fmt(d.station_power_kw)+' kW · '+(d.is_weekend?'Hafta Sonu':'Hafta İçi')+') — saatlik bekleme tahmini (dk)';
  const svg=$('wait-plot'),w=$('wait-chart').clientWidth||360,h=$('wait-chart').clientHeight||175;
  svg.setAttribute('viewBox','0 0 '+w+' '+h);svg.setAttribute('preserveAspectRatio','none');svg.innerHTML='';
  const all=[...(d.series.synthetic||[]),...(d.series.ml_gbdt||[]),...(d.series.ml_nn||[])];
  const ymax=Math.max(10,...all);
  const drawLine=(arr,color,width,dash)=>{
    const pts=arr.map((v,i)=>((8+i/23*(w-16)).toFixed(1))+','+((h-8-(v/ymax)*(h-18)).toFixed(1))).join(' ');
    const pl=document.createElementNS('http://www.w3.org/2000/svg','polyline');
    pl.setAttribute('fill','none');pl.setAttribute('stroke',color);pl.setAttribute('stroke-width',width);
    if(dash)pl.setAttribute('stroke-dasharray',dash);pl.setAttribute('points',pts);svg.appendChild(pl);
  };
  drawLine(d.series.synthetic,'#94a3b8','2','4,3');
  drawLine(d.series.ml_gbdt,'#d97706','2.4','');
  drawLine(d.series.ml_nn,'#14744e','2.8','');
}
async function loadWaitProfile(){
  try{
    const r=await fetch('/api/waiting-profile?scenario='+encodeURIComponent($('scenario').value)+'&is_weekend='+(waitWeekend?1:0));
    if(r.ok)renderWaitChart(await r.json());
  }catch(e){console.error(e)}
}
async function loadProvenance(){
  try{
    const r=await fetch('/api/provenance');if(!r.ok)return;const p=await r.json();
    $('prov-status').textContent=p.integrity_ok?'✓ SHA-256 Doğrulandı':'⚠ Uyarı';
    const b=p.ai_backends||{};
    const pills=[
      ['ABSA Sözlük',b.absa_lexicon],['BERTurk ABSA',b.absa_berturk_ready],
      ['CV Heuristik',b.vision_heuristic],['YOLOv8',b.vision_yolov8_ready],
      ['ML GBDT',b.waiting_gbdt],['Sinir Ağı (Lag-MLP)',b.waiting_seq_mlp]
    ].map(([k,ok])=>'<span class="badge '+(ok?'':'warn')+'">'+esc(k)+': '+(ok?'Hazır':'Opsiyonel')+'</span>').join(' ');
    const mrows=(p.manifests||[]).map(m=>'<div class="poi-card" style="padding:7px 10px"><div class="poi-head"><span><b>'+esc(m.manifest)+'</b> · '+esc(m.source)+'</span><span class="badge '+(m.integrity_ok?'':'bad')+'">'+(m.integrity_ok?'SHA-256 OK':'Hata')+'</span></div></div>').join('');
    $('prov-body').innerHTML='<div style="font-size:11px;color:#4f6257">Koridor istasyonu: <b>'+fmt(p.total_corridor_stations)+'</b> · Güç bilinen: <b>%'+fmt(p.power_known_overall_pct,1)+'</b> · Tarife: <b>'+fmt(p.tariff_entries)+'</b> · POI: <b>'+esc(p.poi_mode)+'</b></div><div style="display:flex;flex-wrap:wrap;gap:5px">'+pills+'</div>'+mrows;
  }catch(e){console.error(e)}
}
function exportMarkdownReport(){
  if(!lastData)return;
  const c=lastData.chosen,w=lastData.world;
  const lines=[
    '# YolEnerji v4 Yolculuk Raporu',
    '',
    '- **Koridor:** '+(labels[lastPayload.scenario]||lastPayload.scenario)+' ('+fmt(lastData.meta.route_km)+' km)',
    '- **Mod / Mola Profili / Bekleme Modeli:** '+lastPayload.mode+' / '+w.break_profile+' / '+(w.waiting_model||'synthetic'),
    '- **Toplam Süre:** '+timeText(c.total_min)+' | **Ücret:** '+fmt(c.fee_try)+' TL | **Yıpranma:** '+fmt(c.wear_try)+' TL | **CO2:** '+fmt(c.co2_kg,1)+' kg',
    '- **Mola Kalitesi (ABSA):** '+(c.break_quality==null?'—':'%'+fmt(100*c.break_quality))+' | **YOLO Yol Hasarı (RDI):** %'+fmt((w.road_rdi||0)*100)+' (crr ×'+fmt(w.crr_multiplier||1,2)+')',
    '',
    '## Şarj Durakları ve Kişiselleştirilmiş Mola Önerileri',
  ];
  (lastData.stops||[]).forEach((s,i)=>{
    lines.push((i+1)+'. **'+s['İstasyon']+'** ('+s['Operatör']+', '+s['Tür']+' '+fmt(s['Güç (kW)'])+' kW) — Varış '+s['Varış saati']+', Şarj '+fmt(s['Şarj (dk)'])+' dk, Bekleme '+fmt(s['Bekleme (dk)'])+' dk');
    const rec=(lastData.stop_recommendations||[])[i];
    if(rec)(rec.recommendations||[]).forEach(p=>lines.push('   - *'+p.name+'* ('+p.category_label+', %'+p.score_pct+'): '+p.reason));
  });
  const blob=new Blob([lines.join('\n')],{type:'text/markdown;charset=utf-8'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='yolenerji_v4_rapor.md';a.click();
  notify('Yolculuk raporu (.md) indirildi.');
}
async function boot(){
  initMap();
  try{
    const r=await fetch('/api/config'),cfg=await r.json();
    $('scenario').innerHTML=cfg.scenarios.map(s=>'<option value="'+s+'">'+(labels[s]||s)+'</option>').join('')+'<option value="__custom__">Serbest Şehirlerarası (81 İl · Dinamik)</option>';
    if(cfg.default_scenario)$('scenario').value=cfg.default_scenario;
    const cityOpts=(cfg.cities||[]).map(c=>'<option value="'+esc(c)+'">'+esc(c)+'</option>').join('');
    $('origin-city').innerHTML=cityOpts;$('dest-city').innerHTML=cityOpts;
    if((cfg.cities||[]).includes('İstanbul'))$('origin-city').value='İstanbul';
    if((cfg.cities||[]).includes('Samsun'))$('dest-city').value='Samsun';
    $('scenario').addEventListener('change',()=>{$('custom-cities').style.display=$('scenario').value==='__custom__'?'grid':'none'});
    $('vehicle').innerHTML=cfg.profiles.map(p=>'<option value="'+p.id+'">'+p.name+'</option>').join('');
    $('vehicle').value='orta';
    $('break-profile').innerHTML=(cfg.break_profiles||[]).map(b=>'<option value="'+b.id+'">'+b.label+'</option>').join('');
    $('month').innerHTML=MONTHS.map((n,i)=>'<option value="'+(i+1)+'">'+n+'</option>').join('');
    $('month').value=String(new Date().getMonth()+1);
    $('sample-scenes').innerHTML=(cfg.sample_road_scenes||[]).map(sc=>'<button class="pill" data-scene="'+sc.id+'">'+esc(sc.title)+'</button>').join('');
    document.querySelectorAll('[data-scene]').forEach(btn=>btn.addEventListener('click',()=>detectSample(btn.dataset.scene)));
    await Promise.all([calculate(),runABSA(),detectSample('bolu_cracks'),loadWaitProfile(),loadProvenance()]);
  }catch(e){notify('API bağlantısı kurulamadı. python api.py ile başlatın.');console.error(e)}
}
$('btn-weekday').addEventListener('click',()=>{waitWeekend=false;loadWaitProfile()});
$('btn-weekend').addEventListener('click',()=>{waitWeekend=true;loadWaitProfile()});
$('scenario').addEventListener('change',()=>loadWaitProfile());
async function runNLU(){
  const q=$('nlu-input').value.trim();if(!q)return;
  const btn=$('nlu-btn');btn.disabled=true;btn.textContent='Anlaşılıyor…';
  try{
    const res=await fetch('/api/assistant',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q,defaults:lastPayload||{}})});
    const d=await res.json();if(!res.ok)throw Error(d.error||'Sorgu anlaşılamadı');
    $('nlu-intent-tag').textContent='Niyet: '+d.intent+' (%'+Math.round(d.confidence*100)+')';
    const chips=(d.extracted_keys||[]).map(k=>'<span class="badge">'+esc(d.slot_labels[k]||k)+': '+esc(d.slots[k])+'</span>').join(' ');
    $('nlu-out').style.display='block';
    $('nlu-out').innerHTML='<div style="margin-bottom:5px">'+esc(d.reply)+'</div><div style="display:flex;flex-wrap:wrap;gap:5px">'+chips+'</div>';
    if(d.intent==='out_of_domain'){return}
    const s=d.slots||{};
    if(s.scenario){$('scenario').value=s.scenario;$('custom-cities').style.display='none'}
    else if(s.origin_city&&s.dest_city){$('scenario').value='__custom__';$('custom-cities').style.display='grid';$('origin-city').value=s.origin_city;$('dest-city').value=s.dest_city}
    if(s.vehicle)$('vehicle').value=s.vehicle;
    if(s.soc!=null){$('soc').value=Math.round(s.soc/5)*5;$('soc-label').textContent='%'+$('soc').value}
    if(s.departure_hour!=null){const hh=Math.floor(s.departure_hour),mm=Math.round((s.departure_hour-hh)*60)%60;$('hour').value=String(hh).padStart(2,'0')+':'+String(mm).padStart(2,'0')}
    if(s.month)$('month').value=String(s.month);
    if(s.mode){$('mode').value=s.mode;currentMode=s.mode;document.querySelectorAll('.mode').forEach(b=>b.classList.toggle('active',b.dataset.mode===currentMode))}
    if(s.break_profile)$('break-profile').value=s.break_profile;
    if(s.waiting_model)$('waiting-model').value=s.waiting_model;
    if(s.road_rdi!=null){$('rdi').value=Math.round(s.road_rdi*20)*5;detectedSpeedLimit=s.speed_limit_kmh||null;syncRdiLabel()}
    if(d.intent==='analyze_review'&&d.review_text){$('review-input').value=d.review_text;await runABSA();$('absa-lab').scrollIntoView({behavior:'smooth'})}
    else if(d.intent==='detect_road'){await detectSample(d.sample_scene||'bolu_cracks');$('vision-lab').scrollIntoView({behavior:'smooth'})}
    else if(d.intent==='what_if'){await calculate();await runWhatIf();$('xai-panel').scrollIntoView({behavior:'smooth'})}
    else{await calculate();loadWaitProfile()}
  }catch(e){notify(e.message)}finally{btn.disabled=false;btn.textContent='Asistana Sor ⚡'}
}
$('export-md-btn').addEventListener('click',exportMarkdownReport);
$('whatif-btn').addEventListener('click',runWhatIf);
$('nlu-btn').addEventListener('click',runNLU);
$('nlu-input').addEventListener('keydown',e=>{if(e.key==='Enter')runNLU()});
document.querySelectorAll('[data-nlu]').forEach(b=>b.addEventListener('click',()=>{$('nlu-input').value=b.dataset.nlu;runNLU()}));
$('soc').addEventListener('input',e=>$('soc-label').textContent='%'+e.target.value);
$('rdi').addEventListener('input',()=>{detectedSpeedLimit=null;syncRdiLabel()});
$('submit').addEventListener('click',calculate);
$('analyze-btn').addEventListener('click',runABSA);
$('upload-road-btn').addEventListener('click',detectUpload);
$('apply-road-btn').addEventListener('click',()=>{
  if(!lastVision)return;
  $('rdi').value=Math.round(lastVision.rdi*20)*5;
  detectedSpeedLimit=lastVision.detected_speed_limit_kmh||null;
  syncRdiLabel();
  notify('YOLO yol hasarı (%'+lastVision.rdi_pct+') ve hız levhası rotaya uygulanıyor…');
  calculate();
});
document.querySelectorAll('[data-review]').forEach(b=>b.addEventListener('click',()=>{$('review-input').value=b.dataset.review;runABSA()}));
$('mode').addEventListener('change',e=>{currentMode=e.target.value;document.querySelectorAll('.mode').forEach(b=>b.classList.toggle('active',b.dataset.mode===currentMode));calculate()});
document.querySelectorAll('.mode').forEach(b=>b.addEventListener('click',()=>{$('mode').value=b.dataset.mode;currentMode=b.dataset.mode;document.querySelectorAll('.mode').forEach(x=>x.classList.toggle('active',x===b));calculate()}));
window.addEventListener('resize',()=>{if(lastData)renderChart(lastData.pareto||[])});
boot();
