"""YolEnerji — karar destek arayüzü (issue #12).   Çalıştırma:  streamlit run app.py

Hesaplamaların tamamı yolenerji/ paketindedir; bu dosya yalnızca girdileri alır ve sonucu çizer.
"""
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from yolenerji.network import synthetic_corridor
from yolenerji.planner import corridor_temperature, plan_trip
from yolenerji.recommender import BREAK_PROFILES
from yolenerji.scenarios import load_network
from yolenerji.search import Params
from yolenerji.vehicle import PROFILES
from yolenerji.waiting import SyntheticHourly
from yolenerji.waiting_ml import GBDTWaitingModel, generate_acn_like_sessions

ROOT = Path(__file__).parent
st.set_page_config(page_title="YolEnerji", page_icon="⚡", layout="wide")


@st.cache_resource(show_spinner="Ağ yükleniyor…")
def network(name):
    if name.startswith("SENTETİK"):
        return synthetic_corridor(450, 16, seed=1)
    return load_network(ROOT / "data" / "networks" / f"{name}.json")


scenarios = sorted(p.stem for p in (ROOT / "data" / "networks").glob("*.json"))
options = scenarios or ["SENTETİK gösterim koridoru"]

st.title("⚡ YolEnerji")
st.caption("Elektrikli araçlar için şarj duraklı rota planlama ve karar destek · bitirme çalışması")

with st.sidebar:
    st.header("Yolculuk")
    scen = st.selectbox("Senaryo", options)
    vkey = st.selectbox("Araç profili", list(PROFILES), format_func=lambda k: PROFILES[k].name, index=1)
    soc0 = st.slider("Başlangıç şarjı (%)", 20, 100, 80, 5)
    floor = st.slider("Varışta en az şarj (%)", 5, 40, 15, 5)
    hour = st.slider("Kalkış saati", 0.0, 23.5, 9.0, 0.5, format="%.1f")
    vot = st.number_input("Zamanın değeri (TL/saat)", 0, 2000, 300, 50,
                          help="Dengeli seçim: ücret + süre × zaman değeri en küçük olan Pareto seçeneği")
    month = st.selectbox("Ay (sıcaklık ve şebeke karbonu)", list(range(1, 13)), index=0,
                         format_func=lambda m: ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz",
                                                "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"][m - 1])
    how = st.radio("Seçim", ["balanced", "comfort", "fastest", "cheapest", "greenest", "robust"],
                   format_func={"balanced": "Dengeli", "comfort": "Mola Kalitesi (ABSA)", "fastest": "En hızlı",
                                "cheapest": "En ucuz", "greenest": "En düşük karbon",
                                "robust": "Dayanıklı (yedek istasyonlu)"}.get)
    bprof = st.selectbox("Mola Profili (NLP)", list(BREAK_PROFILES),
                         format_func=lambda k: BREAK_PROFILES[k]["label"])
    wkind = st.selectbox("Bekleme Modeli (#9)", ["synthetic", "ml_gbdt"],
                         format_func={"synthetic": "Sentetik Saatlik", "ml_gbdt": "ML Gradient Boosting (GBDT)"}.get)
    rdi_pct = st.slider("YOLO Yol Hasarı RDI (%)", 0, 100, 0, 5)

net = network(scen)
if scen.startswith("SENTETİK"):
    st.warning("Gerçek ağ verisi henüz yok: gösterim SENTETİK bir koridorla yapılıyor. "
               "Gerçek veri için GitHub Actions → “Veri çekimi” iş akışını çalıştırın.")
else:
    m = net.meta
    st.info(f"{m.get('origin_name')} → {m.get('dest_name')} · OSRM rota {m.get('route_km', 0):.0f} km · "
            f"{len(net.stations)} aday istasyon · ağ: {m.get('built_at', '')[:10]}")
st.caption("Bekleme süreleri şimdilik SENTETİK saatlik profilden gelir (ACN-Data tabanlı model: issue #9). "
           "Bu bir planlama simülasyonudur; canlı navigasyon, istasyonun çalışır/boş olduğu veya kesin ücret güvencesi değildir.")

@st.cache_resource(show_spinner="ML bekleme modeli eğitiliyor…")
def ml_waiting():
    return GBDTWaitingModel(n_estimators=40, learning_rate=0.10, max_depth=3).fit(
        generate_acn_like_sessions(n_samples=1400, seed=42)
    )


params = Params(arrival_floor=float(floor), depart_hour=float(hour), month=int(month))
temp_c, temp_src = corridor_temperature(scen, month)
wait_model = ml_waiting() if wkind == "ml_gbdt" else SyntheticHourly()
res = plan_trip(net, PROFILES[vkey], float(soc0), wait_model, params, vot=float(vot), how=how,
                vehicle_key=vkey, temp_c=temp_c, break_profile=bprof, road_rdi=rdi_pct / 100.0)
if not res["feasible"]:
    st.error(res["message"])
    st.stop()

c = res["chosen"]
rel = c.get("reliability") or {}
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Toplam süre", f"{c['total_min'] // 60:.0f} sa {c['total_min'] % 60:.0f} dk", f"{c['stops']} durak",
          delta_color="off")
k2.metric("Şarj ücreti", f"{c['fee_try']:,.0f} TL".replace(",", "."))
k3.metric("Batarya yıpranması", f"{c['wear_try']:,.0f} TL".replace(",", "."))
k4.metric("Şebeke CO2", f"{c['co2_kg']:.1f} kg")
k5.metric("Varış olasılığı", f"%{100 * rel.get('success', float('nan')):.0f}",
          f"istasyonların %{100 * res['world']['p_fail']:.0f}'i kapalıysa", delta_color="off")
k6.metric("Varışta şarj", f"%{c['arrival_soc']:.0f}", f"{temp_c:.1f} °C", delta_color="off")
st.caption(f"Sıcaklık: {temp_src}. Karbon: {res['world']['carbon_source']}. "
           + ("" if res["world"]["elevation"] else "Bu ağda yükseklik verisi yok; eğim etkisi hesaba girmedi."))

left, right = st.columns([3, 2])
with left:
    layers = []
    geo = net.meta.get("route_geometry")
    if geo:
        layers.append(pdk.Layer("PathLayer", [{"path": [[b, a] for a, b in geo]}], get_path="path",
                                get_color=[150, 150, 150], width_min_pixels=3))
    stations = pd.DataFrame([{"lon": s.lon, "lat": s.lat, "ad": s.name, "güç": s.power_kw} for s in net.stations])
    layers.append(pdk.Layer("ScatterplotLayer", stations, get_position="[lon, lat]", get_radius=1500,
                            get_fill_color=[120, 120, 120, 140], pickable=True))
    layers.append(pdk.Layer("PathLayer", [{"path": res["path"]}], get_path="path", get_color=[31, 111, 235],
                            width_min_pixels=4))
    stops = pd.DataFrame([{"lon": p[0], "lat": p[1]} for p in res["path"][1:-1]])
    if len(stops):
        layers.append(pdk.Layer("ScatterplotLayer", stops, get_position="[lon, lat]", get_radius=4000,
                                get_fill_color=[230, 120, 20], pickable=False))
    lats = [p[1] for p in res["path"]]
    lons = [p[0] for p in res["path"]]
    view = pdk.ViewState(latitude=(min(lats) + max(lats)) / 2, longitude=(min(lons) + max(lons)) / 2, zoom=6)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_provider="carto",
                             map_style=pdk.map_styles.CARTO_LIGHT, tooltip={"text": "{ad} · {güç} kW"}))
    st.caption("Gri çizgi: OSRM rotası · gri noktalar: aday istasyonlar · mavi: önerilen durak sırası (düğümler arası "
               "düz çizgiyle şematik) · turuncu: şarj durakları. Harita © OpenStreetMap katkıcıları, © CARTO.")
with right:
    st.subheader("Süre – maliyet – CO2 seçenekleri")
    st.scatter_chart(res["pareto"], x="Süre (dk)", y="Maliyet (TL)", color="Seçilen", size="CO2 (kg)", height=300)
    st.caption("Her nokta bir Pareto seçeneğidir; maliyet = şarj ücreti + batarya yıpranması, nokta boyutu CO2.")

st.subheader("Şarj durakları ve kişiselleştirilmiş mola önerileri")
st.dataframe(res["stops"], use_container_width=True, hide_index=True)
if res.get("stop_recommendations"):
    for sr in res["stop_recommendations"]:
        with st.expander(f"★ {sr['station_name']} ({sr['arrive_clock']} · {sr['break_min']} dk mola)"):
            for r in sr["recommendations"]:
                st.markdown(f"- **{r['name']}** (`{r['category_label']}`, skor `%{r['score_pct']}`): {r['reason']}")
st.subheader("Strateji karşılaştırması (aynı senaryo, aynı değerlendirme modeli)")
st.dataframe(res["baselines"], use_container_width=True, hide_index=True)
st.caption("Kalan enerjiye göre düzeltilmiş ücret: varışta tabanın üstünde kalan enerji ücretten düşülür; "
           "fazla şarj eden stratejiler yapay olarak pahalı görünmez.")
with st.expander("Tüm Pareto seçenekleri"):
    st.dataframe(res["pareto"], use_container_width=True, hide_index=True)
