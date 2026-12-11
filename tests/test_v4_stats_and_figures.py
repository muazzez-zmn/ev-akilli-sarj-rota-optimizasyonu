"""Issue #36: İstatistiksel değerlendirme fonksiyonları ve 300 DPI tez şekillerinin doğrulama testleri."""
from __future__ import annotations

from pathlib import Path
import unittest

from yolenerji.stats_eval import (
    bootstrap_ci,
    format_p_value,
    mcnemar_test,
    wilcoxon_signed_rank,
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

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


class StatisticalEvalTests(unittest.TestCase):
    def test_mcnemar_exact_and_asymptotic_branches(self):
        # Küçük uyumsuzluk (exact binom dalı): B 12 örnekte A'yı geçiyor
        y_true = [1] * 20
        pred_a = [1] * 8 + [0] * 12
        pred_b = [1] * 20
        res_small = mcnemar_test(y_true, pred_a, pred_b)
        self.assertEqual(res_small["n01"], 12)
        self.assertEqual(res_small["n10"], 0)
        self.assertTrue(res_small["significant_005"])
        self.assertLess(res_small["p_value"], 0.001)

        # Büyük uyumsuzluk (asymptotic chi2 dalı): n01 + n10 >= 25
        y_big = [1] * 50
        a_big = [1] * 15 + [0] * 35
        b_big = [1] * 48 + [0] * 2
        res_big = mcnemar_test(y_big, a_big, b_big)
        self.assertEqual(res_big["n01"], 33)
        self.assertEqual(res_big["n10"], 0)
        self.assertLess(res_big["p_value"], 1e-4)
        self.assertEqual(format_p_value(res_big["p_value"]), "<0.0001")

        # Aynı tahminlerde fark yok
        same = mcnemar_test(y_true, pred_b, pred_b)
        self.assertEqual(same["p_value"], 1.0)
        self.assertFalse(same["significant_005"])

    def test_wilcoxon_and_bootstrap_ci(self):
        a = [10.0, 9.5, 11.2, 8.8, 12.1, 9.9, 10.4, 11.5, 9.2, 10.8]
        b = [8.1, 7.9, 9.0, 7.1, 9.8, 8.0, 8.2, 9.4, 7.5, 8.7]
        w = wilcoxon_signed_rank(a, b)
        self.assertEqual(w["n_nonzero"], 10)
        self.assertTrue(w["significant_005"])
        self.assertLess(w["p_value"], 0.01)

        # Sıfır fark durumu
        w0 = wilcoxon_signed_rank(a, a)
        self.assertEqual(w0["p_value"], 1.0)
        self.assertFalse(w0["significant_005"])

        # Bootstrap %95 GA doğruluğu
        yt = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0] * 5
        yp = [1, 1, 1, 0, 0, 0, 0, 1, 1, 0] * 5  # %80 doğruluk
        lo, hi = bootstrap_ci(yt, yp, lambda t, p: sum(x == y for x, y in zip(t, p)) / len(t), n_boot=200, seed=7)
        self.assertLessEqual(lo, 0.80)
        self.assertGreaterEqual(hi, 0.80)
        self.assertGreater(hi, lo)


class ThesisFiguresIntegrityTests(unittest.TestCase):
    def test_all_nine_300dpi_thesis_figures_exist_and_are_valid_png(self):
        png_sig = b"\x89PNG\r\n\x1a\n"
        for fname in EXPECTED_FIGURES:
            p = FIG_DIR / fname
            self.assertTrue(p.exists(), f"Eksik tez şekli: {p}")
            data = p.read_bytes()
            self.assertTrue(data.startswith(png_sig), f"Geçersiz PNG başlığı: {fname}")
            self.assertGreater(len(data), 50_000, f"Beklenenden küçük şekil ({len(data)} B): {fname}")

        summary_md = ROOT / "results" / "v4_statistical_summary.md"
        self.assertTrue(summary_md.exists())
        text = summary_md.read_text(encoding="utf-8")
        self.assertIn("McNemar", text)
        self.assertIn("Wilcoxon", text)
        self.assertIn("91,00", text)

    def test_thesis_consistency_audit_reports_zero_contradictions(self):
        from scripts.check_thesis_consistency import run_consistency_audit

        report = run_consistency_audit()
        self.assertTrue(report["ok"], f"Tez tutarsızlıkları: {report['errors']}")
        self.assertEqual(report["errors"], [])
        self.assertGreaterEqual(report["bib_entries"], 24)
        self.assertEqual(report["figures"], 9)


if __name__ == "__main__":
    unittest.main()
