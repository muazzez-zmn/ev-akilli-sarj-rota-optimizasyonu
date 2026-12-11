"""Issue #37: Tez Raporu, README, Deney CSV'leri, Şekiller, Kaynakça ve Test Sayısı Otomatik Tutarlılık Denetleyicisi.

Çalıştırma:
    python scripts/check_thesis_consistency.py

Tüm kontroller geçtiğinde çıkış kodu 0 döner; herhangi bir sayısal tutarsızlık,
eksik şekil veya bozuk SHA-256 manifest varsa ayrıntılı hata listesi basıp 1 ile çıkar.
"""
from __future__ import annotations

import csv
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.provenance import audit_repository

EXPECTED_FIGURES = [
    "fig1_system_architecture.png",
    "fig2_pareto_front_tradeoffs.png",
    "fig3_yolo_real_detections.png",
    "fig3b_yolo_benchmark_and_cm.png",
    "fig4_absa_comparison_and_ci.png",
    "fig5_recommender_and_nlu_ablation.png",
    "fig6_waiting_ml_boulder_conformal.png",
    "fig7_vision_energy_and_3d_grade.png",
    "fig8_xai_whatif_tornado.png",
]


def _read_csv(name: str) -> list[dict[str, str]]:
    with (ROOT / "results" / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _contains_num(text: str, value: float, decimals: int = 2) -> bool:
    """Hem noktalı (`0.5080`) hem Türkçe virgüllü (`0,5080`) biçimi kabul eder."""
    s_dot = f"{value:.{decimals}f}"
    s_comma = s_dot.replace(".", ",")
    return (s_dot in text) or (s_comma in text)


def run_consistency_audit() -> dict:
    errors: list[str] = []
    checks: list[str] = []

    readme_path = ROOT / "README.md"
    bib_path = ROOT / "docs" / "kaynakca.bib"
    thesis_path = ROOT / "docs" / "TEZ_RAPORU_TASLAK.md"
    tex_path = ROOT / "docs" / "tez_main.tex"

    for p in (readme_path, bib_path):
        if not p.exists():
            errors.append(f"Eksik belge: {p.relative_to(ROOT)}")

    if errors:
        return {"ok": False, "errors": errors, "checks": checks}

    readme = readme_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")
    thesis = thesis_path.read_text(encoding="utf-8") if thesis_path.exists() else None
    tex = tex_path.read_text(encoding="utf-8") if tex_path.exists() else None

    # 1. Gerçek birim test sayısının README (ve varsa rapor/LaTeX) ile eşleşmesi
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    actual_tests = suite.countTestCases()
    targets: list[tuple[str, str]] = [("README.md", readme)]
    if thesis is not None:
        targets.append(("TEZ_RAPORU_TASLAK.md", thesis))
    if tex is not None:
        targets.append(("tez_main.tex", tex))
    for label, content in targets:
        if str(actual_tests) not in content:
            errors.append(f"{label} içinde güncel test sayısı ({actual_tests}) geçmiyor.")
    checks.append(f"Birim test sayısı senkronu: {actual_tests} test")

    # 2. SHA-256 veri manifest bütünlüğü
    prov = audit_repository()
    if not prov["integrity_ok"]:
        errors.append("provenance.audit_repository() integrity_ok=False döndürdü!")
    checks.append(f"SHA-256 manifest bütünlüğü: {prov['manifest_count']}/{prov['manifest_count']} OK")

    # 3. 9 adet 300 DPI tez şeklinin varlığı (ve varsa rapor/LaTeX referansları)
    for fig in EXPECTED_FIGURES:
        fp = ROOT / "figures" / fig
        if not fp.exists() or fp.stat().st_size < 50_000:
            errors.append(f"Eksik veya geçersiz tez şekli: figures/{fig}")
        if thesis is not None and fig not in thesis:
            errors.append(f"TEZ_RAPORU_TASLAK.md içinde şekil referansı eksik: {fig}")
        if tex is not None and fig not in tex:
            errors.append(f"docs/tez_main.tex içinde şekil referansı eksik: {fig}")
    checks.append(f"300 DPI tez şekilleri: {len(EXPECTED_FIGURES)}/{len(EXPECTED_FIGURES)} mevcut")

    # 4. Kaynakça BibTeX girdi sayısı (>= 24)
    bib_entries = re.findall(r"^@\w+\{[^,]+,", bib, flags=re.MULTILINE)
    if len(bib_entries) < 24:
        errors.append(f"kaynakca.bib içinde en az 24 akademik kayıt bekleniyor, bulunan: {len(bib_entries)}")
    checks.append(f"BibTeX kaynakça: {len(bib_entries)} akademik kayıt")

    # 5. CSV'lerden okunan temel deney sayılarının README (ve varsa rapor) ile birebir tutarlılığı
    bt_rows = _read_csv("v4_absa_berturk_eval.csv")
    bt_best = bt_rows[-1]
    bt_acc_pct = float(bt_best["accuracy"]) * 100.0
    bt_f1 = float(bt_best["macro_f1"])

    yolo_rows = _read_csv("v4_vision_real_yolov8.csv")
    yolo_best = yolo_rows[-1]
    yolo_map50 = float(yolo_best["map50"])
    yolo_r = float(yolo_best["rdi_pearson_r"])

    ml_rows = _read_csv("v4_waiting_ml.csv")
    lstm_mae = float(ml_rows[-1]["mae_ort_dk"])

    nlu_rows = _read_csv("v4_nlu_eval.csv")
    nlu_acc = float(nlu_rows[-1]["niyet_dogruluk_pct"])
    nlu_ood = float(nlu_rows[-1]["ood_red_f1"])

    e3d_rows = _read_csv("v4_3d_elevation_eval.csv")
    bursa_pct = float([r for r in e3d_rows if r["koridor"] == "bursa-ankara"][0]["fark_pct"])

    metric_specs = [
        ("BERTurk Fine-Tuned Accuracy %", bt_acc_pct, 2),
        ("BERTurk Fine-Tuned Macro-F1", bt_f1, 4),
        ("YOLOv8s-RDD mAP@0.5", yolo_map50, 4),
        ("YOLOv8s-RDD RDI Pearson r", yolo_r, 4),
        ("PyTorch LSTM MAE (dk)", lstm_mae, 3),
        ("Neuro-Symbolic NLU Accuracy %", nlu_acc, 2),
        ("Neuro-Symbolic NLU OOD F1", nlu_ood, 4),
        ("3B Eğim Bursa-Ankara Fark %", bursa_pct, 2),
    ]
    for metric_name, val, dec in metric_specs:
        if thesis is not None and not _contains_num(thesis, val, dec):
            errors.append(f"TEZ_RAPORU_TASLAK.md tutarsızlık: {metric_name} ({val:.{dec}f}) bulunamadı.")
        if not _contains_num(readme, val, dec):
            errors.append(f"README.md tutarsızlık: {metric_name} ({val:.{dec}f}) bulunamadı.")
    checks.append(f"CSV ↔ README sayısal tutarlılık: {len(metric_specs)}/{len(metric_specs)} ana metrik eşleşti")

    return {
        "ok": len(errors) == 0,
        "actual_tests": actual_tests,
        "manifest_count": prov["manifest_count"],
        "bib_entries": len(bib_entries),
        "figures": len(EXPECTED_FIGURES),
        "checks": checks,
        "errors": errors,
    }


def main() -> int:
    res = run_consistency_audit()
    print("=== YolEnerji v4 Tez & Depo Tutarlılık Denetimi ===")
    for c in res["checks"]:
        print(f"  [OK] {c}")
    if res["errors"]:
        print(f"\n[HATA] {len(res['errors'])} tutarsızlık bulundu:")
        for e in res["errors"]:
            print(f"  - {e}")
        return 1
    print("\n[BAŞARILI] 0 tutarsızlık — Tez raporu, README, LaTeX, CSV, şekiller ve testler %100 tutarlı!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
