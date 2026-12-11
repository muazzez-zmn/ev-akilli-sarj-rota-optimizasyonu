"""AS4 Deneyleri: Türkçe ABSA doğruluğu, hibrit mola öneri sıralaması ve mola-duyarlı Pareto takası (v4 #28).

Kullanım:
    python scripts/eval_nlp_recommender.py
    python scripts/eval_nlp_recommender.py --corpus data/absa/smart_tourism.csv --berturk

Çıktılar (`results/`):
  * v4_absa_eval.csv / .md            — Türkçe ABSA kıyaslaması (Genel Duygu vs. Tümcecik ABSA [ve BERTurk])
  * v4_recommender_eval.csv / .md     — Öneri sıralama metrikleri (Precision@1, Precision@3, NDCG@3, Süre/Açıklık uyumu)
  * v4_comfort_pareto_eval.csv / .md  — 4 gerçek Türkiye koridorunda `balanced` vs. `comfort` Pareto takası
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.nlp_absa import ASPECTS, LexiconABSA, TfidfLinearABSA, get_absa_analyzer  # noqa: E402
from yolenerji.planner import corridor_temperature, plan_trip  # noqa: E402
from yolenerji.poi import POI, load_smart_tourism_absa  # noqa: E402
from yolenerji.recommender import BREAK_PROFILES, recommend_for_stop  # noqa: E402
from yolenerji.scenarios import load_network  # noqa: E402
from yolenerji.search import Params  # noqa: E402
from yolenerji.stats_eval import bootstrap_ci, format_p_value, mcnemar_test, wilcoxon_signed_rank  # noqa: E402
from yolenerji.vehicle import PROFILES  # noqa: E402
from yolenerji.waiting import SyntheticHourly  # noqa: E402

RESULTS_DIR = ROOT / "results"
NETWORK_DIR = ROOT / "data" / "networks"
DEFAULT_REAL_ABSA = ROOT / "data" / "nlp" / "smart_tourism_absa_1500.csv"

# 30 etiketli Türkçe otoyol mola / turizm ABSA değerlendirme kümesi (5 boyut × 6 örnek; zıtlık ve olumsuzluk içerir)
BUILTIN_ABSA_BENCHMARK: list[tuple[str, str, str]] = [
    # temizlik
    ("Tuvaletler tertemiz ve çok bakımlıydı, hijyen konusunda çok memnun kaldık.", "temizlik", "positive"),
    ("Kahvesi fena değildi ama tuvaletler çok kirli ve bakımsızdı.", "temizlik", "negative"),
    ("Tuvaletler temiz değildi, lavabolarda hiç sabun yoktu.", "temizlik", "negative"),
    ("Otoyol tesisi olmasına rağmen lavabolar gayet hijyenik ve temizdi.", "temizlik", "positive"),
    ("Yemekler harikaydı fakat tuvaletlerde ağır koku vardı, hiç temiz değildi.", "temizlik", "negative"),
    ("Tesis geniş ama tuvalet durumu sıradandı.", "temizlik", "neutral"),
    # yemek_kahve
    ("Kahvesi çok taze ve lezzetliydi, börekler de sıcaktı.", "yemek_kahve", "positive"),
    ("Ortam ferah ve güvenli ama kahve soğuk ve bayattı.", "yemek_kahve", "negative"),
    ("Çorba ve köfte harika, porsiyonlar çok doyurucuydu.", "yemek_kahve", "positive"),
    ("Yemekler lezzetsiz ve soğuk geldi, hiç beğenmedim.", "yemek_kahve", "negative"),
    ("Fiyatlar pahalı olsa da ızgara ve çay gerçekten çok güzeldi.", "yemek_kahve", "positive"),
    ("Menüde tost ve çay bulunuyor.", "yemek_kahve", "neutral"),
    # fiyat
    ("Fiyatlar gayet makul ve ekonomik, ailece uygun hesap ödedik.", "fiyat", "positive"),
    ("Kahvesi harikaydı ama fiyatlar aşırı pahalı, hesap fahiş geldi.", "fiyat", "negative"),
    ("Ortam modern ve temiz fakat tatlı ücretleri çok pahalıydı.", "fiyat", "negative"),
    ("Park ücretsiz ve kafe fiyatları oldukça uygundu.", "fiyat", "positive"),
    ("Hesap hiç uygun değildi, otoyol üstü diye kazık fiyat yazmışlar.", "fiyat", "negative"),
    ("Fiyat listesi girişte asılı duruyor.", "fiyat", "neutral"),
    # servis
    ("Personel çok güler yüzlü ve ilgili, servis oldukça hızlıydı.", "servis", "positive"),
    ("Yemekler lezzetliydi ancak yoğunluktan servis çok yavaş kaldı, beklettiler.", "servis", "negative"),
    ("Çalışanlar kaba ve ilgisizdi, siparişimiz çok gecikti.", "servis", "negative"),
    ("Kısa şarj molası için pratik ve hızlı servis aldık.", "servis", "positive"),
    ("Personel hiç ilgili değildi, servis hızı yetersizdi.", "servis", "negative"),
    ("İçeride self servis düzeni var.", "servis", "neutral"),
    # ortam_guvenlik
    ("Otopark geniş, aydınlık ve gece durmak için çok güvenli, çocuk alanı da ferah.", "ortam_guvenlik", "positive"),
    ("Otopark çok dar ve karanlıktı, gece hiç güvenli hissettirmedi.", "ortam_guvenlik", "negative"),
    ("Manzara muhteşem, yürüyüş yolu sakin ve aile dostu bir ortam.", "ortam_guvenlik", "positive"),
    ("İçerisi aşırı kalabalık, gürültülü ve sıkışıktı, hiç rahat edemedik.", "ortam_guvenlik", "negative"),
    ("Fiyatlar biraz pahalı ama ortam çok ferah ve modern.", "ortam_guvenlik", "positive"),
    ("Otoyol kenarında geniş bir otopark bulunuyor.", "ortam_guvenlik", "neutral"),
]


def _macro_f1(y_true: list[str], y_pred: list[str], labels=("positive", "neutral", "negative")) -> tuple[float, float, dict]:
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / max(1, len(y_true))
    f1s = {}
    for lbl in labels:
        tp = sum(t == lbl and p == lbl for t, p in zip(y_true, y_pred))
        fp = sum(t != lbl and p == lbl for t, p in zip(y_true, y_pred))
        fn = sum(t == lbl and p != lbl for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s[lbl] = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    macro = sum(f1s.values()) / len(labels)
    return acc, macro, f1s


def _stratified_folds(labels: list[str], k: int = 5) -> np.ndarray:
    folds = np.zeros(len(labels), dtype=int)
    for cls in sorted(set(labels)):
        idxs = [i for i, v in enumerate(labels) if v == cls]
        for pos, i in enumerate(idxs):
            folds[i] = pos % k
    return folds


def _make_absa_row(
    model_name: str,
    dataset_name: str,
    y_true: list[str],
    y_pred: list[str],
    ms_per_review: float,
    baseline_pred: list[str] | None = None,
) -> dict:
    acc, mf1, f1s = _macro_f1(y_true, y_pred)
    ci_lo, ci_hi = bootstrap_ci(y_true, y_pred, lambda yt, yp: _macro_f1(list(yt), list(yp))[1], n_boot=300, seed=42)
    p_str = "—"
    if baseline_pred is not None:
        mc = mcnemar_test(y_true, baseline_pred, y_pred)
        p_str = format_p_value(mc["p_value"])
    return {
        "model": model_name,
        "dataset": dataset_name,
        "n": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "f1_ci95": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
        "f1_pos": round(f1s["positive"], 4),
        "f1_neu": round(f1s["neutral"], 4),
        "f1_neg": round(f1s["negative"], 4),
        "mcnemar_p_vs_lex": p_str,
        "ms_per_review": round(ms_per_review, 3),
    }


def evaluate_absa(corpus_path: str | None = None, include_berturk: bool = False, berturk_model: str | None = None) -> pd.DataFrame:
    resolved = Path(corpus_path) if corpus_path else (DEFAULT_REAL_ABSA if DEFAULT_REAL_ABSA.exists() else None)
    if resolved is not None and resolved.exists():
        df_c = load_smart_tourism_absa(resolved)
        samples = list(zip(df_c["text"], df_c["aspect"], df_c["polarity"]))
        dataset_name = resolved.name
    else:
        samples = BUILTIN_ABSA_BENCHMARK
        dataset_name = "builtin_tr_rest_area_30"

    texts = [s[0] for s in samples]
    aspects = [s[1] for s in samples]
    y_true = [s[2] for s in samples]
    lex = LexiconABSA()
    rows = []

    # 1) Baz çizgi: Tümcecik ayrımı olmadan yalnız cümle-geneli duygu (ABSA yok)
    t0 = time.perf_counter()
    pred_whole = [lex.analyze(text).overall_polarity for text in texts]
    ms_whole = (time.perf_counter() - t0) * 1000.0 / len(samples)

    # 2) Kural/sözlük baz çizgisi: Tümcecik & olumsuzluk duyarlı Türkçe ABSA
    t0 = time.perf_counter()
    pred_absa = [lex.predict_aspect_polarity(text, asp)[0] for text, asp in zip(texts, aspects)]
    ms_absa = (time.perf_counter() - t0) * 1000.0 / len(samples)

    rows.append(_make_absa_row("Cümle-geneli Sözlük (ABSA yok)", dataset_name, y_true, pred_whole, ms_whole, baseline_pred=pred_absa))
    rows.append(_make_absa_row("LexiconABSA (Tümcecik + Olumsuzluk)", dataset_name, y_true, pred_absa, ms_absa))

    # 3–4) Gerçek ML Modelleri: 5-katlı katmanlı çapraz doğrulama (veri sızıntısız)
    if len(samples) >= 50:
        folds = _stratified_folds(y_true, k=5)
        for loss, label in (
            ("svm", "TfidfLinearSVM (5-Katlı CV)"),
            ("softmax", "TfidfSoftmaxABSA (Yön-Koşullu, 5-Katlı CV)"),
        ):
            oof = [""] * len(samples)
            pred_time = 0.0
            for f in range(5):
                tr = [i for i in range(len(samples)) if folds[i] != f]
                te = [i for i in range(len(samples)) if folds[i] == f]
                clf = TfidfLinearABSA(loss=loss, max_features=3500, l2=3e-4, epochs=45, lr=0.05, seed=42 + f)
                clf.fit([texts[i] for i in tr], [aspects[i] for i in tr], [y_true[i] for i in tr])
                t1 = time.perf_counter()
                preds = clf.predict_batch([texts[i] for i in te], [aspects[i] for i in te])
                pred_time += time.perf_counter() - t1
                for i, p in zip(te, preds):
                    oof[i] = p
            rows.append(_make_absa_row(label, dataset_name, y_true, oof, pred_time * 1000.0 / len(samples), baseline_pred=pred_absa))

    # 5) Opsiyonel gerçek BERTurk ABSA (transformers + torch kuruluysa)
    if include_berturk:
        try:
            bert = get_absa_analyzer("berturk", model_name=berturk_model)
            t0 = time.perf_counter()
            pred_bert = [bert.predict_aspect_polarity(text, asp)[0] for text, asp in zip(texts, aspects)]
            ms_bert = (time.perf_counter() - t0) * 1000.0 / len(samples)
            rows.append(_make_absa_row(bert.name, dataset_name, y_true, pred_bert, ms_bert, baseline_pred=pred_absa))
        except Exception as exc:  # noqa: BLE001
            print(f"[Uyarı] BERTurk değerlendirmesi atlandı: {exc}")

    return pd.DataFrame(rows)


def _eval_poi_pool() -> list[tuple[POI, float]]:
    """Öneri sıralama kıyaslaması için yüksek/düşük kaliteli, açık/kapalı 8 aday mekân havuzu."""
    return [
        (POI("E1", "Temiz 7/24 Kahve & Mola", "kahve", 40.7, 31.4, 20, True, 0, 24, True, 2, 4.4,
             ("Kahvesi harika ve taze, personel hızlı, tuvaletler tertemiz.",)), 0.18),
        (POI("E2", "Yakın Bakımsız Büfe", "dinlenme", 40.7, 31.4, 15, True, 0, 24, False, 1, 4.5,
             ("Tuvaletler çok kirli ve bakımsızdı, kahve soğuk, personel kaba ve ilgisiz.",)), 0.05),
        (POI("E3", "Yöresel Aile Lokantası", "yemek", 40.7, 31.4, 35, False, 7.5, 22.0, True, 2, 4.6,
             ("Yemekler çok lezzetli, ortam ferah ve aile için güvenli, tuvaletler temiz, fiyatlar makul.",)), 0.25),
        (POI("E4", "Abant Seyir & Doğa Parkı", "turizm", 40.7, 31.4, 45, False, 8.0, 20.0, True, 1, 4.8,
             ("Manzara muhteşem, yürüyüş yolu ferah ve sakin, çocuklar için güvenli açık alan.",)), 0.40),
        (POI("E5", "Highway Outlet AVM", "alisveris", 40.7, 31.4, 40, False, 10.0, 22.0, True, 3, 4.2,
             ("Çok çeşitli mağaza ve kafe var, tuvaletler temiz ve otopark güvenli ama fiyatlar biraz pahalı.",)), 0.30),
        (POI("E6", "Hızlı 7/24 Otoyol İstasyonu", "dinlenme", 40.7, 31.4, 15, True, 0, 24, True, 1, 4.0,
             ("Kısa mola için çok pratik ve hızlı, otopark geniş ve gece aydınlık, fiyatlar uygun.",)), 0.12),
        (POI("E7", "Pahalı Lüks Restoran", "yemek", 40.7, 31.4, 60, False, 11.0, 23.0, False, 3, 4.7,
             ("Fiyatlar fahiş, servis çok yavaş, beklettiler ama ortam modern.",)), 0.65),
        (POI("E8", "Uzak Tarihi Konak", "turizm", 40.7, 31.4, 55, False, 9.0, 18.0, True, 1, 4.3,
             ("Tarihi doku güzel ve sakin, giriş ücretsiz.",)), 1.40),
    ]


def _oracle_relevance(poi: POI, dist_km: float, break_min: float, hour: float, profile: str, absa: LexiconABSA) -> int:
    """Kural tabanlı altın standart uygunluk etiketi (0: uygunsuz, 1: kısmen uygun, 2: ideal)."""
    if not poi.is_open_at(hour):
        return 0
    sent = absa.analyze(" ".join(poi.reviews)).overall_score
    if sent < 0.45:
        return 0
    walk_rt = 2.0 * dist_km / 4.5 * 60.0
    fits_time = poi.typical_min <= (break_min - walk_rt + 5.0)
    top_cats = [k for k, v in BREAK_PROFILES[profile]["categories"].items() if v >= 0.85]
    cat_match = poi.category in top_cats
    if fits_time and cat_match and sent >= 0.60:
        return 2
    if fits_time and (cat_match or sent >= 0.60):
        return 1
    return 0


def _ndcg_at_k(rels: list[int], ideal_rels: list[int], k: int = 3) -> float:
    dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(sorted(ideal_rels, reverse=True)[:k]))
    return dcg / idcg if idcg > 0 else 1.0


def evaluate_recommender() -> pd.DataFrame:
    pool = _eval_poi_pool()
    absa = LexiconABSA()
    rng = np.random.default_rng(42)
    queries = [
        (prof, hr, brk)
        for prof in BREAK_PROFILES
        for hr in (8.5, 12.5, 16.0, 1.5)
        for brk in (15.0, 45.0)
    ]

    strategies = ("Rastgele", "Yalnız Mesafe (En Yakın)", "Yalnız Yıldız Puanı", "Önerilen Hibrit (ABSA+Süre+Saat)")
    agg = {s: {"p1": [], "p3": [], "ndcg3": [], "fit": [], "open": []} for s in strategies}

    for prof, hr, brk in queries:
        rel_map = {p.poi_id: _oracle_relevance(p, d, brk, hr, prof, absa) for p, d in pool}
        ideal = list(rel_map.values())

        order_rand = [pool[i] for i in rng.permutation(len(pool))][:3]
        order_dist = sorted(pool, key=lambda x: x[1])[:3]
        order_star = sorted(pool, key=lambda x: (-x[0].star_rating, x[1]))[:3]
        recs_hyb = recommend_for_stop(pool, break_min=brk, arrive_hour=hr, profile=prof, analyzer=absa, top_k=3)
        order_hyb = [(r.poi, r.distance_km) for r in recs_hyb]

        for name, ranked in zip(strategies, (order_rand, order_dist, order_star, order_hyb)):
            rels = [rel_map[p.poi_id] for p, _ in ranked]
            agg[name]["p1"].append(1.0 if rels[0] >= 1 else 0.0)
            agg[name]["p3"].append(sum(r >= 1 for r in rels) / 3.0)
            agg[name]["ndcg3"].append(_ndcg_at_k(rels, ideal, k=3))
            agg[name]["fit"].append(sum(p.typical_min <= brk for p, _ in ranked) / 3.0)
            agg[name]["open"].append(sum(p.is_open_at(hr) for p, _ in ranked) / 3.0)

    rows = []
    for name in strategies:
        m = agg[name]
        rows.append({
            "strateji": name,
            "sorgu_sayisi": len(queries),
            "precision_at_1": round(float(np.mean(m["p1"])), 3),
            "precision_at_3": round(float(np.mean(m["p3"])), 3),
            "ndcg_at_3": round(float(np.mean(m["ndcg3"])), 3),
            "sure_uyumu_pct": round(100.0 * float(np.mean(m["fit"])), 1),
            "aciklik_uyumu_pct": round(100.0 * float(np.mean(m["open"])), 1),
        })
    return pd.DataFrame(rows)


def evaluate_comfort_pareto() -> pd.DataFrame:
    scenarios = sorted(p.stem for p in NETWORK_DIR.glob("*.json"))
    waiting = SyntheticHourly()
    records = []
    for scen in scenarios:
        net = load_network(NETWORK_DIR / f"{scen}.json")
        temp_c, _ = corridor_temperature(scen, 7)
        for vkey in ("kompakt", "orta"):
            veh = PROFILES[vkey]
            for hour in (9.0, 13.0):
                p = Params(depart_hour=hour, month=7)
                bal = plan_trip(net, veh, 65.0, waiting, p, how="balanced", with_baselines=False,
                                vehicle_key=vkey, temp_c=temp_c, mc_n=10, break_profile="yemek_kahve")
                comf = plan_trip(net, veh, 65.0, waiting, p, how="comfort", with_baselines=False,
                                 vehicle_key=vkey, temp_c=temp_c, mc_n=10, break_profile="yemek_kahve", break_value_try=450.0)
                if not (bal["feasible"] and comf["feasible"]):
                    continue
                bc, cc = bal["chosen"], comf["chosen"]
                records.append({
                    "senaryo": scen,
                    "arac": vkey,
                    "saat": hour,
                    "bal_min": bc["total_min"],
                    "comf_min": cc["total_min"],
                    "d_min": cc["total_min"] - bc["total_min"],
                    "bal_cost": bc["cost_try"],
                    "comf_cost": cc["cost_try"],
                    "d_cost": cc["cost_try"] - bc["cost_try"],
                    "bal_bq": 100.0 * (bc["break_quality"] or 0.5),
                    "comf_bq": 100.0 * (cc["break_quality"] or 0.5),
                    "d_bq": 100.0 * ((cc["break_quality"] or 0.5) - (bc["break_quality"] or 0.5)),
                    "changed": bc["route"] != cc["route"],
                })
    raw = pd.DataFrame(records)
    wx = wilcoxon_signed_rank(raw["comf_bq"].to_list(), raw["bal_bq"].to_list())
    summary = raw.groupby("senaryo", as_index=False).agg(
        n=("d_min", "count"),
        rota_degisen=("changed", "sum"),
        bal_sure_dk=("bal_min", "mean"),
        comf_sure_dk=("comf_min", "mean"),
        delta_sure_dk=("d_min", "mean"),
        delta_maliyet_tl=("d_cost", "mean"),
        bal_mola_kalitesi_pct=("bal_bq", "mean"),
        comf_mola_kalitesi_pct=("comf_bq", "mean"),
        delta_mola_puan=("d_bq", "mean"),
    )
    summary["wilcoxon_p"] = "—"
    overall = pd.DataFrame([{
        "senaryo": "GENEL ORTALAMA",
        "n": int(len(raw)),
        "rota_degisen": int(raw["changed"].sum()),
        "bal_sure_dk": raw["bal_min"].mean(),
        "comf_sure_dk": raw["comf_min"].mean(),
        "delta_sure_dk": raw["d_min"].mean(),
        "delta_maliyet_tl": raw["d_cost"].mean(),
        "bal_mola_kalitesi_pct": raw["bal_bq"].mean(),
        "comf_mola_kalitesi_pct": raw["comf_bq"].mean(),
        "delta_mola_puan": raw["d_bq"].mean(),
        "wilcoxon_p": format_p_value(wx["p_value"]),
    }])
    out = pd.concat([summary, overall], ignore_index=True)
    for c in out.columns:
        if c not in ("senaryo", "n", "rota_degisen", "wilcoxon_p"):
            out[c] = out[c].round(2)
    return out


def _to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, stem: str, title: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / f"{stem}.csv", index=False)
    md = f"# {title}\n\n" + _to_markdown(df)
    (RESULTS_DIR / f"{stem}.md").write_text(md, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="AS4: Türkçe ABSA ve Mola Öneri nicel deneyleri.")
    parser.add_argument("--corpus", default=None, help="Harici Türkçe ABSA CSV/TSV veri seti yolu")
    parser.add_argument("--berturk", action="store_true", help="transformers kuruluysa BERTurk ABSA modelini de kıyasla")
    parser.add_argument("--berturk-model", default=None, help="Opsiyonel Hugging Face BERTurk model adı")
    args = parser.parse_args()

    df_absa = evaluate_absa(args.corpus, include_berturk=args.berturk, berturk_model=args.berturk_model)
    save_table(df_absa, "v4_absa_eval", "AS4.1 — Türkçe Özellik Bazlı Duygu Analizi (ABSA) Değerlendirmesi")
    print("\n=== AS4.1: Türkçe ABSA Değerlendirmesi ===")
    print(df_absa.to_string(index=False))

    df_rec = evaluate_recommender()
    save_table(df_rec, "v4_recommender_eval", "AS4.2 — Şarj Molası Öneri Sıralama Kıyaslaması (40 Sorgu)")
    print("\n=== AS4.2: Mola Öneri Sıralama Kıyaslaması ===")
    print(df_rec.to_string(index=False))

    df_comf = evaluate_comfort_pareto()
    save_table(df_comf, "v4_comfort_pareto_eval", "AS4.3 — Mola-Duyarlı Pareto Seçimi (balanced vs. comfort)")
    print("\n=== AS4.3: Mola-Duyarlı Pareto Seçimi ===")
    print(df_comf.to_string(index=False))


if __name__ == "__main__":
    main()
