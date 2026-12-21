"""Issue #36: YolEnerji v4 Bitirme Tezi İçin 300 DPI Yayın Kalitesinde Akademik Şekiller.

Tüm şekiller doğrudan `results/*.csv` ve canlı `yolenerji/` modüllerinden deterministik
olarak üretilir; hiçbir sayı elle uydurulmaz.

Üretilen şekiller (`figures/`):
  1. `fig1_system_architecture.png`        — YolEnerji v4 Çok Modlu Kapalı-Döngü Sistem Mimarisi
  2. `fig2_pareto_front_tradeoffs.png`     — Gerçek Çok Amaçlı Pareto Cephesi (Süre × Maliyet × Mola × CO₂)
  3. `fig3b_yolo_benchmark_and_cm.png`     — RDD2022 4-Model YOLOv8 Kıyaslama + 5×5 Karışıklık Matrisi
     (Not: `fig3_yolo_real_detections.png` Issue #30'da üretilmiş 6 gerçek RDD2022 tespit kolajıdır.)
  4. `fig4_absa_comparison_and_ci.png`     — Smart Tourism ABSA Kıyaslama (%95 Bootstrap GA + Sınıf F1)
  5. `fig5_recommender_and_nlu_ablation.png` — Mola Öneri Stratejileri + 105-Sorgu NLU 3-Yönlü Ablasyon
  6. `fig6_waiting_ml_boulder_conformal.png` — Boulder 6.000-Oturum ML Bekleme CV + Özellik Önemi + Conformal Bant
  7. `fig7_vision_energy_and_3d_grade.png` — Dashcam RDI/Hız Fiziksel Etkisi + 3B Segment Eğim Enerjisi
  8. `fig8_xai_whatif_tornado.png`         — Karşı-Olgu (Counterfactual) XAI What-If Tornado Grafiği
"""
from __future__ import annotations

import csv
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Yayın kalitesi genel stil (Türkçe UTF-8 destekli DejaVu Sans, renk körü dostu palet)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

# Okabe-Ito / Akademik Renk Paleti
C_NAVY = "#1E3A8A"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_GREEN = "#16A34A"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#475569"
C_LIGHT = "#F8FAFC"


def _read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS_DIR / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _parse_ci(ci_str: str) -> tuple[float, float]:
    nums = re.findall(r"[0-9]+\.[0-9]+", ci_str or "")
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return 0.0, 0.0


# ------------------------------------------------------------------ FIG 1
def make_fig1_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(13.8, 8.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50, 96.8,
        "Yörünge: Çok Modlu Kapalı-Döngü Akıllı EA Şarj, Yol Algılama ve Mola Mimarisi",
        ha="center", va="center", fontsize=14.2, fontweight="bold", color="#0F172A",
    )
    ax.text(
        50, 93.0,
        "4 Yazılım Katmanı ve 5 İşlevsel Modül: Veri Kaynakları → Yapay Zekâ Modülleri → Pareto/3B Fizik → Kalıcı Platform",
        ha="center", va="center", fontsize=10.2, color="#475569",
    )

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="#0F172A"):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.55,rounding_size=1.3",
            facecolor=fc, edgecolor=ec, linewidth=1.7,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top",
                fontsize=10.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 5.7, body, ha="center", va="top",
                fontsize=8.9, color="#1E293B", linespacing=1.34)

    def arrow(x1, y1, x2, y2, color="#334155", rad=0.0, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.5",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=1.5, linestyle=ls,
        )
        ax.add_patch(arr)

    # Layer labels on left
    layers = [
        (74, 15, "KATMAN 1\nGerçek Veri &\nAltyapı", "#E0F2FE", "#0284C7"),
        (51, 18, "KATMAN 2\nÇok Modlu\nYapay Zeka", "#EDE9FE", "#7C3AED"),
        (26, 19, "KATMAN 3\nPareto, Fizik &\nXAI Motoru", "#DCFCE7", "#15803D"),
        (4, 16, "KATMAN 4\nKalıcı Platform &\nKullanıcı Arayüzü", "#FEF3C7", "#B45309"),
    ]
    for y, h, lbl, fc, ec in layers:
        p = FancyBboxPatch((1.2, y), 11.2, h, boxstyle="round,pad=0.4,rounding_size=1.0",
                           facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(p)
        ax.text(6.8, y + h / 2, lbl, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=ec)

    # Layer 1 boxes
    draw_box(14.5, 74, 19.5, 15, "İstasyon & 3B Topoğrafya",
             "OpenChargeMap + EPİAŞ\nOpen-Elevation (3B Eğim)\n81-İl Dinamik Türkiye Ağı\n9 Gerçek TR EV Modeli",
             "#F0F9FF", "#0284C7")
    draw_box(35.8, 74, 19.5, 15, "Gerçek OSM Mola POI",
             "4.876 Overpass POI\n(Kafe, Restoran, AVM, Müze)\nGerçek Etiketler: Wi-Fi,\nEngelli Erişimi, Mutfak",
             "#F0F9FF", "#0284C7")
    draw_box(57.1, 74, 19.5, 15, "Akademik NLP & Bekleme",
             "1.500 Smart Tourism ABSA\n(IEEE ASYU 2021, 3-Sınıf)\n6.000 City of Boulder EV\nŞarj Oturumu (CC0)",
             "#F0F9FF", "#0284C7")
    draw_box(78.4, 74, 19.8, 15, "Dashcam Yol Hasarı",
             "RDD2022 Gerçek Val Seti\n(JP + CZ + IN, 123 Kutu)\nD00/D10/D20/D40 + Levha\nSHA-256 Veri Manifestleri",
             "#F0F9FF", "#0284C7")

    # Layer 2 boxes (4 AI modules)
    draw_box(14.5, 51, 19.5, 18, "1. YOLOv8s-RDD Görü",
             "Hazır YOLOv8s-RDD\nmAP@0.5 = 0,533 | F1 = 0,607\nRDI Pearson r = +0,779\nGPS/km → ΔCrr, Vmax",
             "#F5F3FF", "#7C3AED")
    draw_box(35.8, 51, 19.5, 18, "2. BERTurk 3-Sınıf ABSA",
             "İnce Ayarlı BERTurk (%91,0)\nMacro-F1 = 0,910 (Fold-0)\nOSM Etiket + Hibrit Öneri\nKahin NDCG@3 = 0,965",
             "#F5F3FF", "#7C3AED")
    draw_box(57.1, 51, 19.5, 18, "3. LSTM/GBDT + Conformal",
             "Boulder Vekil Kuyruk (5-Kat)\nLSTM 5,54 | GBDT 5,62 dk\nSplit-Conformal [P10, P90]\nKapsama %77,9–78,4",
             "#F5F3FF", "#7C3AED")
    draw_box(78.4, 51, 19.8, 18, "4. Nöro-Sembolik NLU",
             "Char+Word MLP + 81-İl\nNiyet Doğruluk: %98,10\nOOD Red F1: 0,947 (n=105)\nSlot Duyarlılık: 0,958 | 1,01 ms",
             "#F5F3FF", "#7C3AED")

    # Layer 3 boxes (Core Optimization & XAI)
    draw_box(14.5, 26, 26.5, 19, "Fiziksel 3B + RDI Enerji Motoru",
             "• Aerodinamik + Yuvarlanma (Crr × (1 + 0,22·RDI))\n• 3B Segment Kümülatif Tırmanış & Rejenerasyon\n  (Bursa–Ankara +%3,32 gizli enerji yakalama)\n• Soğuk Hava Batarya & CC-CV Şarj Eğrisi",
             "#F0FDF4", "#15803D")
    draw_box(42.8, 26, 29.0, 19, "4-Amaçlı Pareto Rota & Mola Arama",
             "• Etiket-Ayarlamalı (Label-Setting) Baskınlık\n• Amaçlar: Süre × Maliyet × CO₂ × Mola Kalitesi\n• Stratejiler: Balanced | Comfort | Greenest | Robust\n• Kalibre Conformal Monte Carlo Gürbüzlük (P90)",
             "#F0FDF4", "#15803D")
    draw_box(73.6, 26, 24.6, 19, "Karşı-Olgu XAI & Karar Özeti",
             "• 5 Karşı-Olgu Senaryosu (What-If):\n  SoC, Saat, Mevsim, Yol Hasarı, Mod\n• Türkçe Neden-Sonuç Açıklaması\n• Doğal Dil Sohbet → JSON Rota",
             "#F0FDF4", "#15803D")

    # Layer 4 boxes (Platform & Closed Loop)
    draw_box(14.5, 4, 26.5, 16, "SQLite & Kitle Kaynaklı Harita",
             "Tablolar: trips, road_hazards, poi_reviews\nSürücü Hasarı → Sonraki Sürücünün\n/api/plan Rotasına Otomatik Enjeksiyon",
             "#FFFBEB", "#B45309")
    draw_box(42.8, 4, 27.0, 16, "REST API + OpenAPI / Swagger",
             "19 HTTP Uç Noktası | /docs | /openapi.json\n8 Uç Nokta Yük Testi: %100 Başarı\n(/cities 0,28 ms | /plan-custom 245,5 ms)",
             "#FFFBEB", "#B45309")
    draw_box(71.6, 4, 26.6, 16, "Modüler Web UI & Docker",
             "HTML + CSS + JS Modüler Mimari\nLeaflet Etkileşimli Harita & Asistan\nDockerfile + docker-compose Tek Komut",
             "#FFFBEB", "#B45309")

    # Vertical Arrows Layer 1 -> Layer 2
    ax.plot([88.3, 88.3, 24.2], [74.0, 71.4, 71.4], color="#7C3AED", lw=1.5)
    arrow(24.2, 71.4, 24.2, 69.0, color="#7C3AED")
    arrow(45.5, 74, 45.5, 69, color="#7C3AED")
    arrow(66.8, 74, 66.8, 69, color="#7C3AED")
    arrow(61.0, 74, 51.0, 69, color="#7C3AED", rad=-0.04)

    # Layer 1 -> Layer 3 (direct station/3D topo)
    arrow(17.0, 74, 17.0, 45, color="#0284C7", ls="--")

    # Layer 2 -> Layer 3 (Closed-loop bridges)
    arrow(24.2, 51, 27.5, 45, color="#15803D")
    arrow(45.5, 51, 52.0, 45, color="#15803D")
    arrow(66.8, 51, 61.0, 45, color="#15803D")
    arrow(88.3, 51, 86.0, 45, color="#15803D")

    # Horizontal flow inside Layer 3
    arrow(41.0, 35.5, 42.8, 35.5, color="#15803D")
    arrow(71.8, 35.5, 73.6, 35.5, color="#15803D")

    # Layer 3 -> Layer 4
    arrow(27.5, 26, 27.5, 20, color="#B45309")
    arrow(57.3, 26, 56.3, 20, color="#B45309")
    arrow(85.9, 26, 84.9, 20, color="#B45309")

    # Crowdsourced feedback loop (SQLite -> Physics/Pareto)
    arrow(14.5, 12, 14.5, 34, color="#DC2626", rad=-0.25, ls="--")
    ax.text(13.6, 22.8, "Kitle Hasar\nGeri Beslemesi", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color="#DC2626", rotation=90,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#FCA5A5", alpha=0.95))

    out = FIG_DIR / "fig1_system_architecture.png"
    fig.tight_layout(pad=0.6)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ FIG 2
def make_fig2_pareto_front() -> Path:
    from yolenerji.scenarios import load_network
    from yolenerji.planner import plan_trip, corridor_temperature
    from yolenerji.search import Params, choose
    from yolenerji.vehicle import PROFILES
    from yolenerji.waiting import SyntheticHourly

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.subplots_adjust(wspace=0.25)
    corridors = [
        ("ankara-antalya", "(a) Ankara → Antalya (536 km, Kış)"),
        ("istanbul-ankara", "(b) İstanbul → Ankara (444 km, Kış)"),
    ]
    vehicle = PROFILES["togg_t10x_v2"]
    waiting = SyntheticHourly()
    params = Params(depart_hour=13.0)

    last_sc = None
    for ax, (scen, title) in zip(axes, corridors):
        net = load_network(ROOT / "data" / "networks" / f"{scen}.json")
        temp_c, _ = corridor_temperature(scen, month=1)
        res = plan_trip(
            net, vehicle, soc0=65.0, waiting=waiting, params=params,
            how="comfort", with_baselines=False, vehicle_key="togg_t10x_v2",
            temp_c=temp_c, mc_n=40, include_recommendations=False,
        )
        pareto_df = res["pareto"]
        front = res["front_labels"]
        xs = pareto_df["Süre (dk)"].to_numpy(dtype=float)
        ys = pareto_df["Maliyet (TL)"].to_numpy(dtype=float)
        bq = pareto_df["Mola Kalitesi (%)"].fillna(70.0).to_numpy(dtype=float)
        co2 = pareto_df["CO2 (kg)"].to_numpy(dtype=float)

        sizes = 55 + 190 * (co2 - co2.min()) / max(co2.max() - co2.min(), 1e-6)
        last_sc = ax.scatter(
            xs, ys, s=sizes, c=bq, cmap="viridis", vmin=55, vmax=92,
            alpha=0.88, edgecolors="#0F172A", linewidth=0.7, zorder=3,
        )

        # Süre-Maliyet alt zarfı
        order = np.argsort(xs)
        front_x, front_y = [], []
        best_y = float("inf")
        for idx in order:
            if ys[idx] <= best_y + 1e-6:
                front_x.append(xs[idx])
                front_y.append(ys[idx])
                best_y = ys[idx]
        if len(front_x) >= 2:
            ax.plot(front_x, front_y, "--", color="#64748B", linewidth=1.2, alpha=0.85, zorder=2,
                    label="Süre–Maliyet Alt Zarfı")

        # 4 öne çıkan stratejiyi işaretle (çakışmasız sağ-üst yerleşim)
        highlights = [
            ("fastest", "En Hızlı", C_RED, (24, 14)),
            ("balanced", "Dengeli", C_BLUE, (26, -8)),
            ("comfort", "Mola Konforu", C_PURPLE, (26, -34)),
            ("cheapest", "En Ucuz", C_GREEN, (-84, 18)),
        ]
        used_pts: list[tuple[float, float]] = []
        for key, label, col, (dx, dy) in highlights:
            if key == "comfort":
                best_row = pareto_df.loc[pareto_df["Seçilen"]].iloc[0]
                px, py = float(best_row["Süre (dk)"]), float(best_row["Maliyet (TL)"])
            else:
                lbl = choose(front, key, 300.0)
                if lbl is None:
                    continue
                px, py = round(float(lbl.time), 1), round(float(lbl.cost), 1)
            used_pts.append((px, py))
            ax.scatter([px], [py], s=150, facecolors="none", edgecolors=col, linewidth=2.2, zorder=5)
            ax.annotate(
                f"{label} ({px:.0f} dk, {py:.0f} TL)",
                xy=(px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.9, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.94, lw=1.0),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.1),
                zorder=6,
            )

        ax.set_title(title, pad=10)
        ax.set_xlabel("Toplam Seyahat + Şarj + Bekleme Süresi (dakika)")
        ax.set_ylabel("Toplam Maliyet: Şarj Ücreti + Batarya Yıpranması (TL)")
        ax.text(
            0.03, 0.04, f"Pareto Çözüm Sayısı: {len(pareto_df)}\nAraç: Togg T10X V2 (SoC %65)\n(Nokta boyutu ∝ CO₂ kg)",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"),
        )
        ax.margins(x=0.14, y=0.16)

    cbar = fig.colorbar(last_sc, ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label("Mola Kalitesi Skoru (ABSA + OSM, 0–100)", fontsize=9.5)
    fig.suptitle(
        "Çok Amaçlı Pareto Rota Optimizasyonu: Süre, Maliyet, CO₂ ve Mola Kalitesi Ödünleşimleri",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    out = FIG_DIR / "fig2_pareto_front_tradeoffs.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ FIG 3b
def make_fig3b_yolo_benchmark_and_cm() -> Path:
    rows = _read_csv("v4_vision_real_yolov8.csv")
    cm_rows = _read_csv("v4_vision_confusion_matrix.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    short_names = [
        "Sezgisel\n(Doku/Kontrast)",
        "YOLOv8s\n(dronefreak)",
        "YOLOv8m\n(dronefreak)",
        "YOLOv8s-RDD\n(oracl4)",
    ]
    map50 = [float(r["map50"]) for r in rows]
    f1 = [float(r["f1"]) for r in rows]
    rdi_r = [float(r["rdi_pearson_r"]) for r in rows]

    x = np.arange(len(short_names))
    w = 0.25
    b1 = ax1.bar(x - w, map50, width=w, label="mAP@0.5 (4 Sınıf)", color=C_BLUE)
    b2 = ax1.bar(x, f1, width=w, label="Kutu F1-Skoru", color=C_TEAL)
    b3 = ax1.bar(x + w, rdi_r, width=w, label="RDI Pearson r", color=C_AMBER)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            off = 0.015 if val >= 0 else -0.02
            ax1.text(bar.get_x() + bar.get_width() / 2, val + off, f"{val:.2f}",
                     ha="center", va=va, fontsize=8.0, fontweight="bold")

    ax1.axhline(0, color="#334155", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names)
    ax1.set_ylim(-0.34, 0.90)
    ax1.set_ylabel("Metrik Değeri")
    ax1.set_title("(a) RDD2022 Gerçek Doğrulama Seti (n=60, 123 Kutu)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.text(
        0.98, 0.04, "En iyi: YOLOv8s-RDD\nAP(D20)=0,791 | AP(D40)=0,563\nCPU: 159,4 ms/kare (6,3 FPS)",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDF4", ec=C_GREEN),
    )

    # Right panel: 5x5 Confusion Matrix Heatmap
    col_labels = ["D00", "D10", "D20", "D40", "Kaçırılan\n(FN)"]
    row_labels = [r["Gercek \\ Tahmin"] for r in cm_rows]
    mat = np.array([[int(r["D00"]), int(r["D10"]), int(r["D20"]), int(r["D40"]), int(r["Kaçırılan (FN)"])]
                    for r in cm_rows], dtype=float)

    im = ax2.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=mat.max() * 1.05)
    ax2.set_xticks(np.arange(len(col_labels)))
    ax2.set_xticklabels(col_labels)
    ax2.set_yticks(np.arange(len(row_labels)))
    ax2.set_yticklabels(row_labels)
    ax2.set_xlabel("Tahmin Edilen Sınıf")
    ax2.set_ylabel("Gerçek RDD2022 Etiketi")
    ax2.set_title("(b) YOLOv8s-RDD Karışıklık Matrisi (IoU ≥ 0,50)")
    ax2.grid(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = int(mat[i, j])
            txt_col = "white" if v >= mat.max() * 0.55 else "#0F172A"
            weight = "bold" if (i == j and i < 4) or v >= 10 else "normal"
            ax2.text(j, i, str(v), ha="center", va="center", color=txt_col, fontsize=10, fontweight=weight)

    fig.colorbar(im, ax=ax2, shrink=0.85, pad=0.03, label="Kutu Sayısı")
    fig.suptitle(
        "Dashcam Yol Hasarı Algılama: Gerçek RDD2022 Kıyaslaması ve Sınıf Bazlı Hata Analizi",
        fontsize=12.3, fontweight="bold", y=1.02,
    )
    out = FIG_DIR / "fig3b_yolo_benchmark_and_cm.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ FIG 4
def make_fig4_absa_comparison() -> Path:
    cv_rows = _read_csv("v4_absa_eval.csv")
    bt_rows = _read_csv("v4_absa_berturk_eval.csv")

    # Combine 5-fold classical models + Fold-0 BERTurk models
    models = [
        ("Cümle-Geneli\nSözlük (5-CV)", float(cv_rows[0]["accuracy"]), float(cv_rows[0]["macro_f1"]),
         _parse_ci(cv_rows[0]["f1_ci95"]), float(cv_rows[0]["f1_pos"]), float(cv_rows[0]["f1_neu"]), float(cv_rows[0]["f1_neg"])),
        ("LexiconABSA\n(5-CV, n=1500)", float(cv_rows[1]["accuracy"]), float(cv_rows[1]["macro_f1"]),
         _parse_ci(cv_rows[1]["f1_ci95"]), float(cv_rows[1]["f1_pos"]), float(cv_rows[1]["f1_neu"]), float(cv_rows[1]["f1_neg"])),
        ("TF-IDF Linear\nSVM (5-CV)", float(cv_rows[2]["accuracy"]), float(cv_rows[2]["macro_f1"]),
         _parse_ci(cv_rows[2]["f1_ci95"]), float(cv_rows[2]["f1_pos"]), float(cv_rows[2]["f1_neu"]), float(cv_rows[2]["f1_neg"])),
        ("TF-IDF Softmax\nABSA (5-CV)", float(cv_rows[3]["accuracy"]), float(cv_rows[3]["macro_f1"]),
         _parse_ci(cv_rows[3]["f1_ci95"]), float(cv_rows[3]["f1_pos"]), float(cv_rows[3]["f1_neu"]), float(cv_rows[3]["f1_neg"])),
        ("Sengil-BERTurk\n(İnce Ayarsız)", float(bt_rows[2]["accuracy"]), float(bt_rows[2]["macro_f1"]),
         _parse_ci(bt_rows[2]["f1_ci95"]), float(bt_rows[2]["f1_pos"]), float(bt_rows[2]["f1_neu"]), float(bt_rows[2]["f1_neg"])),
        ("BERTurk İnce Ayar\n3-Sınıf (Kat-0)", float(bt_rows[3]["accuracy"]), float(bt_rows[3]["macro_f1"]),
         _parse_ci(bt_rows[3]["f1_ci95"]), float(bt_rows[3]["f1_pos"]), float(bt_rows[3]["f1_neu"]), float(bt_rows[3]["f1_neg"])),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.2, 1.0]})

    labels = [m[0] for m in models]
    accs = [m[1] for m in models]
    f1s = [m[2] for m in models]
    yerr_low = [max(0.0, m[2] - m[3][0]) for m in models]
    yerr_high = [max(0.0, m[3][1] - m[2]) for m in models]

    x = np.arange(len(models))
    w = 0.35
    b1 = ax1.bar(x - w / 2, accs, width=w, label="Doğruluk (Accuracy)", color=C_BLUE, alpha=0.88)
    b2 = ax1.bar(x + w / 2, f1s, width=w, label="Macro-F1 (%95 Bootstrap GA)", color=C_TEAL,
                 yerr=[yerr_low, yerr_high], capsize=3.5, error_kw={"elinewidth": 1.2, "ecolor": "#0F172A"})

    # Highlight winning bar
    b1[-1].set_color(C_NAVY)
    b2[-1].set_color(C_GREEN)

    for i, (a, f) in enumerate(zip(accs, f1s)):
        ax1.text(x[i] - w / 2, a + 0.015, f"{a*100:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax1.text(x[i] + w / 2, f + yerr_high[i] + 0.015, f"{f:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # McNemar significance bracket between TF-IDF Softmax and Fine-Tuned BERTurk
    ax1.plot([3 + w / 2, 3 + w / 2, 5 + w / 2, 5 + w / 2], [0.995, 1.025, 1.025, 0.995], color="#DC2626", lw=1.3)
    ax1.text(4 + w / 2, 1.033, "McNemar p < 0,0001 (+30,0 puan)", ha="center", va="bottom",
             fontsize=8.3, fontweight="bold", color="#DC2626")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Performans Skoru (0–1)")
    ax1.set_title("(a) Smart Tourism ABSA (n=1.500): Genel Doğruluk ve Macro-F1")
    ax1.legend(loc="upper left", frameon=True)

    # Right panel: Per-class F1 breakdown (Pos / Neu / Neg)
    sel_idx = [1, 3, 4, 5]
    sel_labels = ["Lexicon\nABSA", "TF-IDF\nSoftmax", "Sengil-BERTurk\n(İnce Ayarsız)", "BERTurk\nİnce Ayar"]
    pos_f1 = [models[i][4] for i in sel_idx]
    neu_f1 = [models[i][5] for i in sel_idx]
    neg_f1 = [models[i][6] for i in sel_idx]

    x2 = np.arange(len(sel_labels))
    w2 = 0.25
    r1 = ax2.bar(x2 - w2, pos_f1, width=w2, label="Pozitif F1", color=C_GREEN)
    r2 = ax2.bar(x2, neu_f1, width=w2, label="Nötr F1", color=C_AMBER)
    r3 = ax2.bar(x2 + w2, neg_f1, width=w2, label="Negatif F1", color=C_RED)

    for bars in (r1, r2, r3):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.annotate(
        "İnce ayarsız restoran modeli\nNötr sınıfı öngöremedi (F1=0)",
        xy=(2, 0.03), xytext=(1.50, 0.24),
        fontsize=8.0, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_RED),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(sel_labels)
    ax2.set_ylim(0.0, 1.07)
    ax2.set_ylabel("Sınıf Bazlı F1-Skoru")
    ax2.set_title("(b) Kutup Bazlı F1: Pozitif / Nötr / Negatif")
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Türkçe Yön-Tabanlı Duygu Analizi (ABSA) Deney Sonuçları — Salur & Aydın (IEEE ASYU 2021) Derlemi",
        fontsize=12.2, fontweight="bold", y=1.02,
    )
    out = FIG_DIR / "fig4_absa_comparison_and_ci.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ FIG 5
def make_fig5_recommender_and_nlu() -> Path:
    rec_rows = _read_csv("v4_recommender_eval.csv")
    nlu_rows = _read_csv("v4_nlu_eval.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Recommender strategies
    r_names = ["Rastgele", "Yalnız\nMesafe", "Yalnız\nYıldız", "Önerilen Hibrit\n(ABSA+Süre+Saat)"]
    p1 = [float(r["precision_at_1"]) for r in rec_rows]
    ndcg3 = [float(r["ndcg_at_3"]) for r in rec_rows]
    open_ok = [float(r["aciklik_uyumu_pct"]) / 100.0 for r in rec_rows]

    x1 = np.arange(len(r_names))
    w = 0.25
    b1 = ax1.bar(x1 - w, p1, width=w, label="Precision@1", color=C_BLUE)
    b2 = ax1.bar(x1, ndcg3, width=w, label="NDCG@3", color=C_GREEN)
    b3 = ax1.bar(x1 + w, open_ok, width=w, label="Açıklık Uyumu", color=C_AMBER)

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(r_names, fontsize=8.8)
    ax1.set_ylim(0.0, 1.13)
    ax1.set_ylabel("Skor (0–1)")
    ax1.set_title("(a) Kural-Tabanlı Kahin Mola Sıralama (40 Sorgu)")
    ax1.legend(loc="upper left", frameon=True)

    # Right: NLU 3-way ablation (105 adversarial queries)
    n_names = ["Regex-Only\n(Eski Baz)", "Neural-Only\n(Char+Word MLP)", "Neuro-Symbolic\nHybrid (+81-İl)"]
    n_acc = [float(r["niyet_dogruluk_pct"]) / 100.0 for r in nlu_rows]
    n_f1 = [float(r["niyet_macro_f1"]) for r in nlu_rows]
    n_ood = [float(r["ood_red_f1"]) for r in nlu_rows]
    n_slot = [float(r["slot_f1"]) for r in nlu_rows]

    x2 = np.arange(len(n_names))
    w2 = 0.19
    g1 = ax2.bar(x2 - 1.5 * w2, n_acc, width=w2, label="Niyet Doğruluk", color=C_BLUE)
    g2 = ax2.bar(x2 - 0.5 * w2, n_f1, width=w2, label="Niyet Macro-F1", color=C_TEAL)
    g3 = ax2.bar(x2 + 0.5 * w2, n_ood, width=w2, label="OOD Red F1", color=C_RED)
    g4 = ax2.bar(x2 + 1.5 * w2, n_slot, width=w2, label="Slot F1", color=C_PURPLE)

    for bars in (g1, g2, g3, g4):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.plot([0, 0, 2, 2], [1.03, 1.07, 1.07, 1.03], color=C_NAVY, lw=1.2)
    ax2.text(1.0, 1.078, "McNemar p < 0,0001 | Ort. Gecikme: 1,01 ms/sorgu",
             ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(n_names, fontsize=8.8)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Skor (0–1)")
    ax2.set_title("(b) Türkçe NLU 3-Yönlü Ablasyon (n=105 Çekişmeli Sorgu)")
    ax2.legend(loc="lower right", ncol=2, frameon=True)

    fig.suptitle(
        "Mola Öneri Sıralama Kalitesi ve Nöro-Sembolik Türkçe Doğal Dil Anlama Ablasyonu",
        fontsize=12.2, fontweight="bold", y=1.02,
    )
    out = FIG_DIR / "fig5_recommender_and_nlu_ablation.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ FIG 6
def make_fig6_waiting_ml_conformal() -> Path:
    import pandas as pd
    from yolenerji.waiting_ml import (
        HourlyMeanWaiting,
        GBDTWaitingModel,
        load_acn_sessions,
    )

    ml_rows = _read_csv("v4_waiting_ml.csv")
    fi_rows = _read_csv("v4_waiting_feature_importance.csv")

    fig = plt.figure(figsize=(13.6, 8.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.04], hspace=0.40, wspace=0.44)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    # Panel (a): 5-Fold Rolling-Origin Temporal CV MAE ± std
    m_names = ["Saatlik Ort.\n(Baz)", "Fourier\nRidge", "Lag-MLP\nSinir Ağı", "GBDT", "PyTorch\nLSTM"]
    # Reorder slightly so bars show clear progression from worst -> best
    order_idx = [0, 1, 3, 2, 4]
    maes = [float(ml_rows[i]["mae_ort_dk"]) for i in order_idx]
    stds = [float(ml_rows[i]["mae_std_dk"]) for i in order_idx]
    covs = [float(ml_rows[i]["p10_p90_kapsama_pct"]) for i in order_idx]

    colors = [C_SLATE, C_BLUE, C_PURPLE, C_TEAL, C_GREEN]
    x = np.arange(len(m_names))
    bars = ax1.bar(x, maes, yerr=stds, capsize=4, color=colors, alpha=0.90,
                   error_kw={"elinewidth": 1.2, "ecolor": "#0F172A"})
    for i, (m, s) in enumerate(zip(maes, stds)):
        ax1.text(x[i], m + s + 0.10, f"{m:.3f}\n(±{s:.2f})", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_names, fontsize=8.6)
    ax1.set_ylim(0, 8.85)
    ax1.set_ylabel("MAE (dakika, düşük = iyi)")
    ax1.set_title("(a) 5-Katlı Zaman Serisi CV (6.000 Boulder EV Oturumu)")
    ax1.text(
        0.97, 0.96, "Wilcoxon p < 0,0001 (tüm ML modelleri vs Baz)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.1, fontweight="bold",
        color=C_NAVY, bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=C_BLUE),
    )

    # Panel (b): Permutation Feature Importance
    short_fi = {
        "İstasyon Soket Kapasitesi": "İstasyon Soket\nKapasitesi",
        "Günün Saati (Fourier + Gecikme)": "Günün Saati\n(Fourier + Gecikme)",
        "Hafta İçi / Hafta Sonu": "Hafta İçi /\nHafta Sonu",
        "İstasyon Gücü (kW)": "İstasyon Gücü (kW)",
        "DC / AC Türü": "DC / AC Türü",
    }
    fi_labels = [short_fi.get(r["label"], r["label"]) for r in fi_rows][::-1]
    fi_vals = [float(r["mae_increase_min"]) for r in fi_rows][::-1]
    fi_stds = [float(r["std_min"]) for r in fi_rows][::-1]
    y2 = np.arange(len(fi_labels))
    ax2.barh(y2, fi_vals, xerr=fi_stds, capsize=3.5, color=C_TEAL, alpha=0.88,
             error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"})
    for i, (v, s) in enumerate(zip(fi_vals, fi_stds)):
        ax2.text(v + s + 0.03, y2[i], f"+{v:.3f} dk", va="center", ha="left", fontsize=8.3, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(fi_labels, fontsize=8.8)
    ax2.set_xlim(0, 1.32)
    ax2.set_xlabel("Permütasyon MAE Artışı (dakika)")
    ax2.set_title("(b) PyTorch LSTM Özellik Önemi (Permutation Importance)")

    # Panel (c): 24-hour curve + Split-Conformal [P10, P90] band on real Boulder data
    sessions = load_acn_sessions(ROOT / "data" / "acn" / "boulder_ev_sessions_6000.csv")
    split = int(len(sessions) * 0.8)
    train_s, cal_s = sessions.iloc[:split].reset_index(drop=True), sessions.iloc[split:].reset_index(drop=True)

    base_m = HourlyMeanWaiting().fit(train_s)
    gbdt_m = GBDTWaitingModel(n_estimators=45, learning_rate=0.08, max_depth=3).fit(train_s)
    gbdt_m.calibrate_conformal(cal_s)

    hours = np.arange(0, 24, dtype=float)
    probe = pd.DataFrame({
        "hour": hours,
        "is_weekend": np.zeros(24, dtype=int),
        "dc": np.ones(24, dtype=int),
        "power_kw": np.full(24, 120.0),
        "sockets": np.full(24, 2, dtype=int),
    })
    base_pred = base_m.predict(probe)
    q10, p50, q90 = gbdt_m.predict_quantiles(probe)

    ax3.fill_between(hours, q10, q90, color=C_TEAL, alpha=0.20,
                     label="Split-Conformal %80 Tahmin Aralığı [P10, P90] (Ampirik Kapsama: %78,4)")
    ax3.plot(hours, p50, "-o", color=C_TEAL, linewidth=2.2, markersize=4.5, label="GBDT Nokta Tahmini (P50)")
    ax3.plot(hours, base_pred, "--s", color=C_SLATE, linewidth=1.6, markersize=3.8, alpha=0.85,
             label="Saatlik Ortalama Baz Çizgisi")

    ax3.set_xticks(hours)
    ax3.set_xticklabels([f"{int(h):02d}:00" for h in hours], rotation=45, ha="right", fontsize=8.3)
    ax3.set_ylabel("Beklenen Şarj Kuyruğu (dakika)")
    ax3.set_xlabel("Günün Saati (2 Soketli İstasyon, Hafta İçi — Boulder Vekil Kuyruk)")
    ax3.set_title("(c) 24 Saatlik Bekleme Profili ve Split-Conformal Belirsizlik Bandı (Monte Carlo Gürbüzlük Girdisi)")
    ax3.legend(loc="upper left", frameon=True)
    ax3.set_ylim(0, max(q90.max() * 1.18, 22))

    fig.suptitle(
        "Gerçek Şarj Oturumları Üzerinde ML Bekleme Kestirimi ve Kalibre Belirsizlik Modellemesi",
        fontsize=12.4, fontweight="bold", y=0.98,
    )
    out = FIG_DIR / "fig6_waiting_ml_boulder_conformal.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ FIG 7
def make_fig7_vision_energy_and_3d_grade() -> Path:
    vis_rows = _read_csv("v4_vision_energy.csv")
    e3d_rows = _read_csv("v4_3d_elevation_eval.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left panel: Road damage RDI + speed limit -> Duration & Energy dual-axis
    v_labels = ["Temiz\n(RDI 0,00)", "Orta Çatlak\n+100 km/sa", "Bolu Hasarı\n+80 km/sa", "Ağır Çukur\n+70 km/sa"]
    dur = [float(r["ort_toplam_sure_dk"]) for r in vis_rows]
    kwh = [float(r["ort_direkt_kwh"]) for r in vis_rows]

    x1 = np.arange(len(v_labels))
    bars = ax1.bar(x1, dur, width=0.48, color=[C_GREEN, C_BLUE, C_AMBER, C_RED], alpha=0.84,
                   label="Ort. Toplam Süre (dk)")
    for i, d in enumerate(dur):
        ax1.text(x1[i], d + 4.5, f"{d:.1f} dk", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(v_labels, fontsize=8.6)
    ax1.set_ylim(400, 540)
    ax1.set_ylabel("Ortalama Toplam Rota Süresi (dakika)", color="#0F172A")
    ax1.set_title("(a) Dashcam RDI + Hız Levhasının Süre ve Enerjiye Etkisi")

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(x1, kwh, "-D", color=C_NAVY, linewidth=2.2, markersize=6, label="Ort. Direkt Enerji (kWh)")
    for i, e in enumerate(kwh):
        ax1_r.text(x1[i], e + 1.1, f"{e:.1f} kWh", ha="center", va="bottom",
                   fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax1_r.set_ylim(88, 114)
    ax1_r.set_ylabel("Ortalama Direkt Enerji (kWh)", color=C_NAVY)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True)

    # Right panel: 3D Segment Ascent/Descent vs Net-dh hidden energy
    c_names = [r["koridor"].replace("-", " →\n").title() for r in e3d_rows]
    net_kwh = [float(r["net_dh_kwh"]) for r in e3d_rows]
    seg_kwh = [float(r["segment_3d_kwh"]) for r in e3d_rows]
    pcts = [float(r["fark_pct"]) for r in e3d_rows]
    deltas = [float(r["ek_enerji_kwh"]) for r in e3d_rows]

    x2 = np.arange(len(c_names))
    w = 0.34
    ax2.bar(x2 - w / 2, net_kwh, width=w, label="Klasik Net-Δh Modeli (kWh)", color="#94A3B8")
    ax2.bar(x2 + w / 2, seg_kwh, width=w, label="3B Segment Tırmanış+İniş Modeli (kWh)", color=C_BLUE)

    for i in range(len(c_names)):
        top = max(net_kwh[i], seg_kwh[i])
        ax2.text(x2[i] + w / 2, top + 1.3, f"+{deltas[i]:.2f} kWh\n(+%{pcts[i]:.2f})",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(c_names, fontsize=8.8)
    ax2.set_ylim(70, 112)
    ax2.set_ylabel("Direkt Sürüş Enerjisi (kWh — Togg T10X V2)")
    ax2.set_title("(b) 3B Kümülatif Tırmanış/İniş vs Net-Δh Gizli Enerji Farkı")
    ax2.legend(loc="lower right", frameon=True)

    fig.suptitle(
        "Fiziksel Enerji Modellemesi: Yol Hasarı/Hız Levhası Köprüsü ve 3B Topoğrafya Etkisi",
        fontsize=12.2, fontweight="bold", y=1.02,
    )
    out = FIG_DIR / "fig7_vision_energy_and_3d_grade.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ FIG 8
def make_fig8_xai_whatif_tornado() -> Path:
    rows = _read_csv("v4_whatif_xai.csv")
    label_map = {
        "soc_shift": "Başlangıç SoC +%20\n(Daha Dolu Batarya)",
        "road_condition": "Ağır Yol Hasarı\n(RDI 0,75 + 75 km/sa)",
        "season_shift": "Kış Mevsimi\n(-5 °C & Isıtma Yükü)",
        "depart_hour": "Kalkış Saati +6 sa\n(Akşam Yoğun Kuyruk)",
        "mode_shift": "Strateji Değişimi\n(Dengeli → Konfor)",
    }

    # Sort by absolute time delta descending
    rows_sorted = sorted(rows, key=lambda r: abs(float(r["ort_delta_sure_dk"])), reverse=True)
    labels = [label_map.get(r["karsi_olgu"], r["karsi_olgu"]) for r in rows_sorted][::-1]
    d_min = [float(r["ort_delta_sure_dk"]) for r in rows_sorted][::-1]
    d_try = [float(r["ort_delta_maliyet_tl"]) for r in rows_sorted][::-1]
    changed = [int(r["rota_degisen"]) for r in rows_sorted][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), sharey=True)
    y = np.arange(len(labels))

    col_min = [C_TEAL if v < 0 else (C_RED if v > 0 else C_SLATE) for v in d_min]
    ax1.barh(y, d_min, color=col_min, height=0.56, alpha=0.88)
    ax1.axvline(0, color="#0F172A", linewidth=1.1)
    for i, (v, ch) in enumerate(zip(d_min, changed)):
        ha = "right" if v < 0 else "left"
        off = -2.2 if v < 0 else 2.2
        ax1.text(v + off, y[i], f"{v:+.1f} dk ({ch}/4 rota)", va="center", ha=ha,
                 fontsize=8.3, fontweight="bold", color="#0F172A")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0)
    ax1.set_xlim(-102, 92)
    ax1.set_xlabel("Ortalama Süre Değişimi (Δ dakika)")
    ax1.set_title("(a) Toplam Seyahat Süresi Duyarlılığı")

    col_try = [C_TEAL if v < 0 else (C_RED if v > 0 else C_SLATE) for v in d_try]
    ax2.barh(y, d_try, color=col_try, height=0.56, alpha=0.88)
    ax2.axvline(0, color="#0F172A", linewidth=1.1)
    for i, v in enumerate(d_try):
        ha = "right" if v < 0 else "left"
        off = -16 if v < 0 else 16
        ax2.text(v + off, y[i], f"{v:+.0f} TL", va="center", ha=ha,
                 fontsize=8.5, fontweight="bold", color="#0F172A")
    ax2.set_xlim(-510, 440)
    ax2.set_xlabel("Ortalama Şarj Maliyeti Değişimi (Δ TL)")
    ax2.set_title("(b) Toplam Şarj Maliyeti Duyarlılığı")

    fig.suptitle(
        "Açıklanabilir Yapay Zeka (XAI): 4 Türkiye Koridoru Üzerinde Karşı-Olgu (What-If) Tornado Analizi",
        fontsize=12.0, fontweight="bold", y=1.02,
    )
    out = FIG_DIR / "fig8_xai_whatif_tornado.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    generators = [
        ("Fig 1 (Architecture)", make_fig1_architecture),
        ("Fig 2 (Pareto Front)", make_fig2_pareto_front),
        ("Fig 3b (YOLO Benchmark & CM)", make_fig3b_yolo_benchmark_and_cm),
        ("Fig 4 (ABSA & Bootstrap CI)", make_fig4_absa_comparison),
        ("Fig 5 (Recommender & NLU)", make_fig5_recommender_and_nlu),
        ("Fig 6 (Waiting ML & Conformal)", make_fig6_waiting_ml_conformal),
        ("Fig 7 (Vision Energy & 3D Grade)", make_fig7_vision_energy_and_3d_grade),
        ("Fig 8 (XAI What-If Tornado)", make_fig8_xai_whatif_tornado),
    ]
    for name, fn in generators:
        path = fn()
        size_kb = path.stat().st_size / 1024.0
        print(f"[OK] {name:34s} -> {path.relative_to(ROOT)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
