# Issue #35 — YolEnerji v4 API Yük ve Gecikme Testi (P50 / P95 / P99 & RPS)

| uc_nokta | istek | es_zamanli | basari_pct | p50_ms | p95_ms | p99_ms | rps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GET /health | 40 | 4 | 100.0 | 2.64 | 15.81 | 21.68 | 872.0 |
| GET /api/config | 40 | 4 | 100.0 | 1.69 | 3.0 | 6.31 | 1790.4 |
| GET /api/cities (81 il) | 40 | 4 | 100.0 | 0.28 | 0.66 | 6.96 | 2479.2 |
| POST /api/analyze-review (ABSA) | 40 | 4 | 100.0 | 0.35 | 0.8 | 0.9 | 1968.9 |
| POST /api/assistant (Nöro-Sembolik NLU) | 32 | 4 | 100.0 | 0.8 | 1.54 | 1.64 | 987.9 |
| GET /api/waiting-profile (24s Conformal) | 24 | 4 | 100.0 | 4.84 | 5.34 | 6.31 | 782.9 |
| POST /api/plan-custom (Dinamik 81-İl Rota) | 8 | 2 | 100.0 | 245.52 | 334.2 | 339.75 | 8.0 |
| POST /api/plan (Tam Pareto + ABSA + XAI) | 6 | 2 | 100.0 | 9920.78 | 10528.05 | 10632.74 | 0.2 |
