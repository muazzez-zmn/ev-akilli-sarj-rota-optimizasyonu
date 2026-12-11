"""Gerçek BERTurk ABSA (Zero-Shot + 3-Sınıflı Fine-Tuning) değerlendirmesi (Issue #31).

Smart Tourism 1.500 korpusunun 0. katmanı (1.200 eğitim / 300 katmanlı test; sıfır metin sızıntısı)
üzerinde şu 4 modeli aynı test kümesinde kıyaslar:
  1. LexiconABSA (Tümcecik + Olumsuzluk)
  2. TfidfSoftmaxABSA (Yön-Koşullu ML)
  3. BERTurk Zero-Shot (`Sengil/ABSA-Turkish-bert-based-small`)
  4. Fine-Tuned 3-Class BERTurk ABSA (1.200 gerçek Türkçe turizm yorumuyla ince ayarlı)

Kullanım:
    python scripts/eval_berturk_absa.py --finetune --epochs 3
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.nlp_absa import (  # noqa: E402
    ASPECT_QUERIES_TR,
    POLARITY_CLASSES,
    LexiconABSA,
    TfidfLinearABSA,
    _polarity_label,
)
from yolenerji.stats_eval import bootstrap_ci, format_p_value, mcnemar_test  # noqa: E402

CORPUS = ROOT / "data" / "nlp" / "smart_tourism_absa_1500.csv"
RESULTS_DIR = ROOT / "results"


def _macro_f1(y_true, y_pred, labels=("positive", "neutral", "negative")):
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / max(1, len(y_true))
    f1s = {}
    for lbl in labels:
        tp = sum(t == lbl and p == lbl for t, p in zip(y_true, y_pred))
        fp = sum(t != lbl and p == lbl for t, p in zip(y_true, y_pred))
        fn = sum(t == lbl and p != lbl for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s[lbl] = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return acc, sum(f1s.values()) / len(labels), f1s


def _map_label(lbl: str, score: float) -> str:
    low = str(lbl).lower()
    if any(k in low for k in ("pos", "olumlu", "label_2")):
        return "positive"
    if any(k in low for k in ("neg", "olumsuz", "label_0")):
        return "negative"
    if any(k in low for k in ("neu", "notr", "nötr", "label_1")):
        return "neutral"
    return _polarity_label(score)


def _finetune_berturk_3class(
    model_name: str,
    train_texts: list[str],
    train_pairs: list[str],
    train_y: list[int],
    test_texts: list[str],
    test_pairs: list[str],
    epochs: int = 3,
    batch_size: int = 32,
    max_len: int = 96,
    lr: float = 1e-4,
    unfreeze_layers: int = 2,
    local_files_only: bool = False,
) -> tuple[list[str], float, float]:
    import torch  # type: ignore
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    torch.manual_seed(42)
    kw = {"local_files_only": True} if local_files_only else {}
    tok = AutoTokenizer.from_pretrained(model_name, **kw)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, ignore_mismatched_sizes=True, **kw
    )

    # CPU-dostu katman dondurma (alt katmanları dondur, üst `unfreeze_layers` katman + sınıflandırıcıyı eğit)
    if unfreeze_layers >= 0 and hasattr(model, "bert"):
        for param in model.bert.parameters():
            param.requires_grad = False
        layers = list(model.bert.encoder.layer)
        for layer in layers[max(0, len(layers) - unfreeze_layers):]:
            for param in layer.parameters():
                param.requires_grad = True
        if getattr(model.bert, "pooler", None) is not None:
            for param in model.bert.pooler.parameters():
                param.requires_grad = True

    tr_enc = tok(train_texts, train_pairs, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
    te_enc = tok(test_texts, test_pairs, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
    y_tr = torch.tensor(train_y, dtype=torch.long)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    n = len(train_texts)
    t_fit0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            idx = perm[s: s + batch_size]
            opt.zero_grad()
            out = model(
                input_ids=tr_enc["input_ids"][idx],
                attention_mask=tr_enc["attention_mask"][idx],
                labels=y_tr[idx],
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            ep_loss += float(out.loss.item())
            steps += 1
        print(f"  [Fine-Tune BERTurk top-{unfreeze_layers}] epoch {ep + 1}/{epochs} avg_loss={ep_loss / max(1, steps):.4f} ({time.perf_counter() - t_fit0:.1f}s)", flush=True)
    fit_sec = time.perf_counter() - t_fit0

    model.eval()
    preds_idx: list[int] = []
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(test_texts), 32):
            out = model(
                input_ids=te_enc["input_ids"][s: s + 32],
                attention_mask=te_enc["attention_mask"][s: s + 32],
            )
            preds_idx.extend(torch.argmax(out.logits, dim=-1).tolist())
    ms_per_rev = (time.perf_counter() - t_inf0) * 1000.0 / max(1, len(test_texts))
    return [POLARITY_CLASSES[i] for i in preds_idx], ms_per_rev, fit_sec


def main():
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Sengil/ABSA-Turkish-bert-based-small")
    parser.add_argument("--finetune", action="store_true", help="1.200 eğitim yorumuyla 3-sınıflı BERTurk fine-tuning yap")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(CORPUS)
    folds = np.zeros(len(df), dtype=int)
    for cls in ("negative", "neutral", "positive"):
        idxs = df.index[df["polarity"] == cls].tolist()
        for k, idx in enumerate(idxs):
            folds[idx] = k % 5

    test_df = df[folds == 0].reset_index(drop=True)
    train_df = df[folds != 0].reset_index(drop=True)

    tr_texts = train_df["text"].tolist()
    tr_aspects = train_df["aspect"].tolist()
    tr_raw = train_df["aspect_raw"].tolist()
    tr_pairs = [f"{ar} ({ASPECT_QUERIES_TR.get(a, a)})" for a, ar in zip(tr_aspects, tr_raw)]
    pol_to_idx = {c: i for i, c in enumerate(POLARITY_CLASSES)}
    tr_y = [pol_to_idx[p] for p in train_df["polarity"].tolist()]

    te_texts = test_df["text"].tolist()
    te_aspects = test_df["aspect"].tolist()
    te_raw = test_df["aspect_raw"].tolist()
    te_pairs = [f"{ar} ({ASPECT_QUERIES_TR.get(a, a)})" for a, ar in zip(te_aspects, te_raw)]
    y_true = test_df["polarity"].tolist()

    # 1) LexiconABSA
    lex = LexiconABSA()
    t0 = time.perf_counter()
    p_lex = [lex.predict_aspect_polarity(t, a)[0] for t, a in zip(te_texts, te_aspects)]
    ms_lex = (time.perf_counter() - t0) * 1000.0 / len(te_texts)

    # 2) TfidfSoftmaxABSA
    clf = TfidfLinearABSA(loss="softmax", max_features=3500, l2=3e-4, epochs=45, lr=0.05, seed=42)
    clf.fit(tr_texts, tr_aspects, train_df["polarity"].tolist())
    t0 = time.perf_counter()
    p_tfidf = clf.predict_batch(te_texts, te_aspects)
    ms_tfidf = (time.perf_counter() - t0) * 1000.0 / len(te_texts)

    # 3) Zero-Shot BERTurk
    from transformers import pipeline  # type: ignore

    kw = {"local_files_only": True} if args.local_only else {}
    pipe = pipeline("text-classification", model=args.model, device=-1, truncation=True, max_length=128, **kw)
    t0 = time.perf_counter()
    preds_raw = pipe([{"text": t, "text_pair": pr} for t, pr in zip(te_texts, te_pairs)], batch_size=16)
    ms_zs = (time.perf_counter() - t0) * 1000.0 / len(te_texts)
    p_zs = [_map_label(r["label"], float(r["score"])) for r in preds_raw]

    model_results = [
        ("LexiconABSA (Tümcecik + Olumsuzluk)", p_lex, ms_lex),
        ("TfidfSoftmaxABSA (1.200 eğitim / 300 test)", p_tfidf, ms_tfidf),
        (f"BERTurk Zero-Shot ({args.model})", p_zs, ms_zs),
    ]

    # 4) Fine-Tuned 3-Class BERTurk ABSA
    if args.finetune:
        print(f"3-sınıflı BERTurk ince ayarı başlıyor ({args.model}, epochs={args.epochs})...", flush=True)
        p_ft, ms_ft, fit_sec = _finetune_berturk_3class(
            args.model, tr_texts, tr_pairs, tr_y, te_texts, te_pairs,
            epochs=args.epochs, local_files_only=args.local_only,
        )
        print(f"Fine-tuning tamamlandı ({fit_sec:.1f} sn).", flush=True)
        model_results.append((f"BERTurk Fine-Tuned 3-Sınıf ({args.model}, {args.epochs} ep)", p_ft, ms_ft))

    rows = []
    for name, preds, ms in model_results:
        acc, mf1, f1s = _macro_f1(y_true, preds)
        lo, hi = bootstrap_ci(y_true, preds, lambda yt, yp: _macro_f1(list(yt), list(yp))[1], n_boot=300, seed=42)
        mc_lex = "—" if preds is p_lex else format_p_value(mcnemar_test(y_true, p_lex, preds)["p_value"])
        mc_tfidf = "—" if preds is p_tfidf else format_p_value(mcnemar_test(y_true, p_tfidf, preds)["p_value"])
        rows.append({
            "model": name,
            "dataset": f"smart_tourism_absa_1500 (fold0, n={len(te_texts)})",
            "accuracy": round(acc, 4),
            "macro_f1": round(mf1, 4),
            "f1_ci95": f"[{lo:.3f}, {hi:.3f}]",
            "f1_pos": round(f1s["positive"], 4),
            "f1_neu": round(f1s["neutral"], 4),
            "f1_neg": round(f1s["negative"], 4),
            "mcnemar_p_vs_lex": mc_lex,
            "mcnemar_p_vs_tfidf": mc_tfidf,
            "ms_per_review": round(ms, 2),
        })

    out = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS_DIR / "v4_absa_berturk_eval.csv", index=False)
    cols = list(out.columns)
    md_lines = [
        "# AS4.1b — Gerçek BERTurk (Zero-Shot & Fine-Tuned 3-Sınıf) vs. TF-IDF ML vs. LexiconABSA (Smart Tourism Fold-0, n=300)",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, r in out.iterrows():
        md_lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    (RESULTS_DIR / "v4_absa_berturk_eval.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    print("\n=== AS4.1b: Gerçek BERTurk Fine-Tuning Kıyaslaması ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
