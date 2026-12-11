"""Açıklanabilir Karar (XAI) ve Karşı-Olgusal "Ne Olurdu?" (What-If) motoru (issue #10, #12).

Mevcut 4 katmanı (fiziksel enerji, ML bekleme kestirimi, Türkçe ABSA mola kalitesi ve YOLO yol
hasarı) tek bir açıklanabilir karar analizi altında birleştirir:

  1. `explain_pareto_choice(...)`: Seçilen rotanın Pareto cephesindeki en hızlı, en ucuz,
     en yeşil ve en yüksek mola kaliteli alternatiflere göre neden seçildiğini Türkçe doğal dille
     açıklar.
  2. `run_what_if(...)`: Mevcut yolculuk parametrelerini temel alarak 5 karşı-olgusal senaryoyu
     aynı koridorda yeniden çözer ve somut farkları (`Δsüre`, `Δmaliyet`, `ΔCO2`, `Δdurak`,
     `Δmola_kalitesi`) + en yüksek kaldıraçlı eyleme dönük öneriyi üretir:
       * `full_charge`   — Başlangıç şarjı %100 olsaydı
       * `offpeak_dep`   — Akşam pik / sakin sabah kalkış saati değişimi (07:00 vs 18:00)
       * `opposite_season` — Zıt mevsim sıcaklığı (Ocak ↔ Temmuz)
       * `rough_road`    — YOLO ağır yol hasarı (RDI 0,75 + 70 km/s hız levhası)
       * `comfort_mode`  — Mola Kalitesi (ABSA comfort) önceliğine geçiş
"""
from __future__ import annotations

from dataclasses import replace

from .planner import corridor_temperature, plan_trip
from .search import Params


def explain_pareto_choice(plan_result: dict, mode: str) -> list[str]:
    """Seçilen rotanın Pareto cephesindeki konumunu ve nedenlerini anlaşılır Türkçe cümlelerle açıklar."""
    if not plan_result.get("feasible"):
        return [plan_result.get("message", "Bu ayarlarla uygulanabilir rota bulunamadı.")]

    chosen = plan_result["chosen"]
    pareto = plan_result.get("pareto")
    world = plan_result.get("world", {})
    reasons: list[str] = []

    if pareto is not None and len(pareto) > 1:
        min_t = float(pareto["Süre (dk)"].min())
        min_c = float(pareto["Maliyet (TL)"].min())
        min_g = float(pareto["CO2 (kg)"].min())
        dt = chosen["total_min"] - min_t
        dc = chosen["cost_try"] - min_c
        dg = chosen["co2_kg"] - min_g

        if dt <= 1.0:
            reasons.append(f"Pareto cephesindeki {len(pareto)} geçerli seçenek içinde en hızlı rotadır ({chosen['total_min']:.0f} dk).")
        else:
            reasons.append(
                f"En hızlı seçeneğe göre +{dt:.0f} dk farkla toplam maliyetten "
                f"{max(0.0, float(pareto.loc[pareto['Süre (dk)'].idxmin(), 'Maliyet (TL)']) - chosen['cost_try']):.0f} TL tasarruf eder."
            )

        if dc <= 5.0:
            reasons.append(f"Ücret + batarya yıpranması toplamında ({chosen['cost_try']:.0f} TL) en düşük maliyetli seçenektir.")
        elif dg <= 0.5:
            reasons.append(f"Şebeke yaşam döngüsü salımında ({chosen['co2_kg']:.1f} kg CO2) en yeşil seçenektir.")

        bq = chosen.get("break_quality")
        if bq is not None and "Mola Kalitesi (%)" in pareto.columns and pareto["Mola Kalitesi (%)"].notna().any():
            max_bq = float(pareto["Mola Kalitesi (%)"].max())
            bq_pct = 100.0 * bq
            if mode == "comfort":
                reasons.append(
                    f"Mola Kalitesi (ABSA) modu aktiftir; seçilen durakların ortalama mola puanı %{bq_pct:.1f} "
                    f"(cephedaki en yüksek %{max_bq:.1f})."
                )
            elif max_bq - bq_pct >= 2.0:
                reasons.append(
                    f"Cephede mola kalitesi %{max_bq:.1f}'e ulaşan alternatif mevcuttur ('Mola (ABSA)' moduyla seçilebilir)."
                )
    else:
        reasons.append("Bu koridor ve kısıtlar altında Pareto cephesinde tek uygulanabilir optimum rota bulundu.")

    rel = chosen.get("reliability") or {}
    if rel.get("success") is not None:
        reasons.append(
            f"İstasyonların %{int(round(100 * world.get('p_fail', 0.15)))}'i kullanılamaz olsa bile "
            f"varış olasılığı %{100 * rel['success']:.1f} düzeyindedir."
        )

    if (world.get("road_rdi") or 0.0) > 0.0:
        reasons.append(
            f"YOLO yol hasarı (RDI %{int(round(100 * world['road_rdi']))}) nedeniyle yuvarlanma direnci "
            f"×{world.get('crr_multiplier', 1.0):.2f} olarak fiziksel tüketime yansıtılmıştır."
        )

    return reasons


def _delta_summary(base_c: dict, alt_res: dict, alt_label: str) -> dict:
    if not alt_res.get("feasible"):
        return {
            "label": alt_label,
            "feasible": False,
            "delta_min": None,
            "delta_cost_try": None,
            "delta_co2_kg": None,
            "delta_stops": None,
            "delta_break_quality_pct": None,
            "route_changed": True,
            "insight": f"{alt_label}: Bu koşulda mevcut ayarlarla güvenli rota bulunamıyor (ek şarj veya daha yüksek başlangıç SoC gerekir).",
        }
    ac = alt_res["chosen"]
    d_min = round(ac["total_min"] - base_c["total_min"], 1)
    d_cost = round(ac["cost_try"] - base_c["cost_try"], 1)
    d_co2 = round(ac["co2_kg"] - base_c["co2_kg"], 2)
    d_stops = int(ac["stops"] - base_c["stops"])
    b_bq = base_c.get("break_quality")
    a_bq = ac.get("break_quality")
    d_bq = round(100.0 * (a_bq - b_bq), 1) if (b_bq is not None and a_bq is not None) else 0.0
    changed = ac["route"] != base_c["route"]

    parts = []
    if abs(d_min) >= 1.0:
        parts.append(f"süre {d_min:+.0f} dk")
    if abs(d_cost) >= 5.0:
        parts.append(f"maliyet {d_cost:+.0f} TL")
    if d_stops != 0:
        parts.append(f"durak {d_stops:+d}")
    if abs(d_bq) >= 1.0:
        parts.append(f"mola kalitesi {d_bq:+.1f} puan")
    if not parts:
        parts.append("mevcut planla neredeyse özdeş sonuç")
    insight = f"{alt_label}: " + ", ".join(parts) + (" (rota değişir)." if changed else " (aynı duraklar).")

    return {
        "label": alt_label,
        "feasible": True,
        "total_min": round(ac["total_min"], 1),
        "cost_try": round(ac["cost_try"], 1),
        "co2_kg": round(ac["co2_kg"], 2),
        "stops": int(ac["stops"]),
        "delta_min": d_min,
        "delta_cost_try": d_cost,
        "delta_co2_kg": d_co2,
        "delta_stops": d_stops,
        "delta_break_quality_pct": d_bq,
        "route_changed": changed,
        "insight": insight,
    }


def run_what_if(
    net,
    vehicle,
    soc0: float,
    waiting,
    params: Params,
    *,
    scenario_name: str,
    vehicle_key: str,
    vot: float = 300.0,
    mode: str = "balanced",
    break_profile: str = "dengeli",
    road_rdi: float = 0.0,
    speed_limit_kmh: float | None = None,
    base_result: dict | None = None,
) -> dict:
    """5 karşı-olgusal (counterfactual) senaryoyu çözer, XAI gerekçesi ve en güçlü öneriyi döndürür."""
    month = params.month or 7
    def _temp_for(m: int) -> float:
        if net.meta.get("dynamic"):
            from .dynamic_route import estimate_corridor_temp
            return estimate_corridor_temp(
                net.meta.get("origin_region", "ic_anadolu"),
                net.meta.get("dest_region", "ic_anadolu"),
                m,
            )
        t, _ = corridor_temperature(scenario_name, m)
        return t

    base_temp = _temp_for(month)

    if base_result is None:
        base_result = plan_trip(
            net, vehicle, soc0, waiting, params, vot=vot, how=mode, with_baselines=False,
            vehicle_key=vehicle_key, temp_c=base_temp, break_profile=break_profile,
            include_recommendations=False, mc_n=30, road_rdi=road_rdi, speed_limit_kmh=speed_limit_kmh,
        )
    if not base_result.get("feasible"):
        return {
            "feasible": False,
            "reasons": explain_pareto_choice(base_result, mode),
            "counterfactuals": [],
            "top_recommendation": base_result.get("message", "Uygulanabilir taban rota yok."),
        }

    base_c = base_result["chosen"]
    reasons = explain_pareto_choice(base_result, mode)
    cfs: list[dict] = []

    # 1) Başlangıç şarjı karşı-olgusu (%100 vs %50)
    alt_soc = 100.0 if soc0 < 95.0 else 60.0
    soc_lbl = f"Başlangıç şarjı %{int(alt_soc)} olsaydı"
    res_soc = plan_trip(
        net, vehicle, alt_soc, waiting, params, vot=vot, how=mode, with_baselines=False,
        vehicle_key=vehicle_key, temp_c=base_temp, break_profile=break_profile,
        include_recommendations=False, mc_n=10, road_rdi=road_rdi, speed_limit_kmh=speed_limit_kmh,
    )
    cfs.append({"id": "soc_shift", **_delta_summary(base_c, res_soc, soc_lbl)})

    # 2) Kalkış saati karşı-olgusu (pik 18:00 vs sakin 07:00)
    alt_hour = 7.0 if params.depart_hour >= 11.0 else 18.0
    hr_lbl = f"Kalkış {int(alt_hour):02d}:00'a alınsaydı"
    res_hr = plan_trip(
        net, vehicle, soc0, waiting, replace(params, depart_hour=alt_hour), vot=vot, how=mode,
        with_baselines=False, vehicle_key=vehicle_key, temp_c=base_temp, break_profile=break_profile,
        include_recommendations=False, mc_n=10, road_rdi=road_rdi, speed_limit_kmh=speed_limit_kmh,
    )
    cfs.append({"id": "depart_hour", **_delta_summary(base_c, res_hr, hr_lbl)})

    # 3) Zıt mevsim / sıcaklık karşı-olgusu (Ocak ↔ Temmuz)
    alt_month = 1 if month in (5, 6, 7, 8, 9) else 7
    alt_temp = _temp_for(alt_month)
    seas_lbl = f"{'Kış (Ocak, ' if alt_month == 1 else 'Yaz (Temmuz, '}{alt_temp:.1f} °C) koşullarında"
    res_seas = plan_trip(
        net, vehicle, soc0, waiting, replace(params, month=alt_month), vot=vot, how=mode,
        with_baselines=False, vehicle_key=vehicle_key, temp_c=alt_temp, break_profile=break_profile,
        include_recommendations=False, mc_n=10, road_rdi=road_rdi, speed_limit_kmh=speed_limit_kmh,
    )
    cfs.append({"id": "season_shift", **_delta_summary(base_c, res_seas, seas_lbl)})

    # 4) YOLO ağır yol hasarı karşı-olgusu (RDI 0,75 + 70 km/s vs temiz yol)
    if road_rdi < 0.3:
        alt_rdi, alt_lim, rd_lbl = 0.75, 70.0, "Ağır yol hasarı (RDI %75 + 70 km/s)"
    else:
        alt_rdi, alt_lim, rd_lbl = 0.0, None, "Temiz otoyol (RDI %0) olsaydı"
    res_rd = plan_trip(
        net, vehicle, soc0, waiting, params, vot=vot, how=mode, with_baselines=False,
        vehicle_key=vehicle_key, temp_c=base_temp, break_profile=break_profile,
        include_recommendations=False, mc_n=10, road_rdi=alt_rdi, speed_limit_kmh=alt_lim,
    )
    cfs.append({"id": "road_condition", **_delta_summary(base_c, res_rd, rd_lbl)})

    # 5) Mola Kalitesi (ABSA comfort) karşı-olgusu
    alt_mode = "balanced" if mode == "comfort" else "comfort"
    mode_lbl = "Dengeli moda geçilseydi" if alt_mode == "balanced" else "Mola Kalitesi (ABSA) modu seçilseydi"
    res_mode = plan_trip(
        net, vehicle, soc0, waiting, params, vot=vot, how=alt_mode, with_baselines=False,
        vehicle_key=vehicle_key, temp_c=base_temp, break_profile=break_profile,
        include_recommendations=False, mc_n=10, road_rdi=road_rdi, speed_limit_kmh=speed_limit_kmh,
    )
    cfs.append({"id": "mode_shift", **_delta_summary(base_c, res_mode, mode_lbl)})

    # En güçlü eyleme dönük öneri (en büyük süre tasarrufu sağlayan kontrol edilebilir değişiklik)
    actionable = [c for c in cfs if c["id"] in ("soc_shift", "depart_hour", "mode_shift") and c["feasible"]]
    best_save = min(actionable, key=lambda c: c["delta_min"] if c["delta_min"] is not None else 0.0, default=None)
    if best_save and best_save["delta_min"] is not None and best_save["delta_min"] <= -5.0:
        top_rec = (
            f"En yüksek kaldıraçlı iyileştirme → {best_save['label']}: "
            f"{abs(best_save['delta_min']):.0f} dk daha hızlı ve {best_save['delta_cost_try']:+.0f} TL maliyet farkı."
        )
    else:
        top_rec = "Mevcut yolculuk ayarlarınız bu koridor için zaman/maliyet açısından zaten dengeli bir noktadadır."

    return {
        "feasible": True,
        "reasons": reasons,
        "counterfactuals": cfs,
        "top_recommendation": top_rec,
    }
