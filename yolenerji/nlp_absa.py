"""Türkçe Özellik Bazlı Duygu Analizi (ABSA) motoru (v4 #23).

Şarj molası mekânlarına (kafe, restoran, dinlenme tesisi, park, AVM) ait Türkçe yorumları
5 mola boyutunda değerlendirir:
  1. `temizlik`       — tuvalet, hijyen, lavabo, bakım
  2. `yemek_kahve`    — kahve, çay, yemek, lezzet, tazelik
  3. `fiyat`          — fiyat, hesap, uygunluk, pahalılık
  4. `servis`         — personel, hız, ilgi, güler yüz
  5. `ortam_guvenlik` — otopark, güvenlik, aydınlatma, ferahlık, çocuk/aile uygunluğu

İki arka uç desteklenir:
  * `BERTurkABSA`: Hugging Face `transformers` ile önceden eğitilmiş Türkçe BERTurk modelleri
    (`Sengil/ABSA-Turkish-bert-based-small` veya `incidelen/bert-base-turkish-sentiment-analysis-cased`).
  * `LexiconABSA`: Ağır kütüphane gerektirmeyen, tümcecik (clause) ayırmalı, zıtlık bağlacı
    (`ama`, `fakat`, `ancak`), olumsuzluk (`değil`, `yok`, `hiç`) ve pekiştirici destekli Türkçe
    kural/sözlük tabanlı baz çizgi. CI testlerinde ve tezdeki BERTurk ablasyon kıyaslamasında kullanılır.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Iterable

import numpy as np

ASPECTS = ("temizlik", "yemek_kahve", "fiyat", "servis", "ortam_guvenlik")

ASPECT_LABELS_TR = {
    "temizlik": "Temizlik & Hijyen",
    "yemek_kahve": "Yemek & Kahve",
    "fiyat": "Fiyat & Değer",
    "servis": "Servis & Hız",
    "ortam_guvenlik": "Ortam & Güvenlik",
}

ASPECT_QUERIES_TR = {
    "temizlik": "temizlik tuvalet hijyen",
    "yemek_kahve": "yemek kahve lezzet",
    "fiyat": "fiyat hesap ücret",
    "servis": "servis personel hız",
    "ortam_guvenlik": "ortam otopark güvenlik",
}

# Türkçe eklemeli yapıya uygun kök/gövde anahtar kelimeleri
ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "temizlik": ("temiz", "hijyen", "tuvalet", "lavabo", "wc", "kirli", "pis", "bakım", "bakimsiz", "koku", "leke"),
    "yemek_kahve": (
        "kahve", "çay", "cay", "yemek", "lezzet", "tatlı", "tatli", "tost", "börek", "borek",
        "çorba", "corba", "köfte", "kofte", "ızgara", "izgara", "porsiyon", "taze", "bayat",
        "soğuk", "soguk", "sıcak", "sicak", "kahvaltı", "kahvalti", "menü", "menu", "lokanta", "restoran",
    ),
    "fiyat": ("fiyat", "pahalı", "pahali", "ucuz", "uygun", "makul", "hesap", "ücret", "ucret", "fahiş", "fahis", "ekonomik", "ücretsiz", "ucretsiz"),
    "servis": ("servis", "personel", "çalışan", "calisan", "garson", "ilgili", "ilgisiz", "kaba", "güler", "guler", "hızlı", "hizli", "yavaş", "yavas", "beklet", "pratik"),
    "ortam_guvenlik": (
        "ortam", "güven", "guven", "otopark", "ferah", "aydın", "aydin", "karanlık", "karanlik",
        "çocuk", "cocuk", "aile", "manzara", "park", "kalabalık", "kalabalik", "sakin", "rahat",
        "modern", "geniş", "genis", "dar", "keyifli", "yürüyüş", "yuruyus", "açık alan", "acik alan",
    ),
}

POS_STEMS: dict[str, float] = {
    "temiz": 1.0, "tertemiz": 1.3, "hijyenik": 1.0, "bakımlı": 0.9, "bakimli": 0.9,
    "güzel": 1.0, "guzel": 1.0, "harika": 1.3, "mükemmel": 1.3, "mukemmel": 1.3, "muhteşem": 1.3, "muhtesem": 1.3,
    "lezzetli": 1.2, "taze": 0.9, "doyurucu": 1.0, "sıcak": 0.6, "sicak": 0.6, "iyi": 0.9,
    "uygun": 0.9, "makul": 0.9, "ucuz": 1.0, "ekonomik": 0.9, "ücretsiz": 1.0, "ucretsiz": 1.0,
    "hızlı": 1.0, "hizli": 1.0, "pratik": 0.8, "ilgili": 1.0, "güler": 1.1, "guler": 1.1, "kibar": 1.0,
    "ferah": 1.0, "güvenli": 1.1, "guvenli": 1.1, "aydınlık": 0.8, "aydinlik": 0.8, "geniş": 0.8, "genis": 0.8,
    "rahat": 0.9, "sakin": 0.8, "modern": 0.8, "keyifli": 1.0, "ideal": 1.0, "memnun": 1.1,
    "dostu": 0.9, "başarılı": 1.1, "basarili": 1.1, "beğen": 1.0, "begen": 1.0, "öneri": 0.9, "tavsiye": 1.0,
    "nefes": 0.7, "çeşitli": 0.7, "cesitli": 0.7, "uğranmalı": 1.0, "ugranmali": 1.0,
}

NEG_STEMS: dict[str, float] = {
    "kirli": 1.2, "pis": 1.3, "bakımsız": 1.1, "bakimsiz": 1.1, "berbat": 1.4, "rezalet": 1.4,
    "kötü": 1.1, "kotu": 1.1, "bayat": 1.1, "soğuk": 0.8, "soguk": 0.8, "lezzetsiz": 1.2, "tatsız": 1.0,
    "pahalı": 1.1, "pahali": 1.1, "fahiş": 1.4, "fahis": 1.4, "kazık": 1.4, "kazik": 1.4,
    "yavaş": 1.0, "yavas": 1.0, "ilgisiz": 1.1, "kaba": 1.2, "beklet": 0.9, "gecik": 0.8,
    "karanlık": 1.0, "karanlik": 1.0, "güvensiz": 1.3, "guvensiz": 1.3, "dar": 0.7,
    "kalabalık": 0.6, "kalabalik": 0.6, "gürültü": 0.8, "gurultu": 0.8, "sıkışık": 0.9,
    "vasat": 0.7, "yetersiz": 1.0, "eksik": 0.7, "sorun": 0.8, "pişman": 1.2, "pisman": 1.2,
    "koku": 0.9, "leke": 0.9,
}

INTENSIFIERS = {"çok", "cok", "aşırı", "asiri", "gayet", "oldukça", "oldukca", "fazlasıyla", "kesinlikle", "son derece", "gerçekten"}
DAMPENERS = {"biraz", "az", "kısmen", "kismen", "hafif"}
NEGATIONS = {"değil", "degil", "yok", "hiç", "hic", "olmamış", "olmamis", "kalmadık", "kalmadik", "hissettirmedi", "etmem", "beğenmedim", "begenmedim", "yetmez"}

_CLAUSE_SPLIT = re.compile(r"[.!?;,]+|\b(?:ama|fakat|ancak|lakin|yalnız|yalniz|fakat|oysa|rağmen|ragmen)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zçğıöşü]+", re.IGNORECASE)


def tr_lower(text: str) -> str:
    """Türkçe İ/I uyumlu küçük harf dönüşümü."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _polarity_label(score: float) -> str:
    if score >= 0.58:
        return "positive"
    if score <= 0.42:
        return "negative"
    return "neutral"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, x))))


@dataclass(frozen=True)
class AspectSentiment:
    aspect: str
    score: float       # [0.0, 1.0], 0.5 = nötr
    polarity: str      # positive | neutral | negative
    mentioned: bool
    confidence: float


@dataclass(frozen=True)
class ReviewAnalysis:
    text: str
    overall_score: float
    overall_polarity: str
    aspects: dict[str, AspectSentiment]
    backend: str

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "overall_score": round(self.overall_score, 3),
            "overall_polarity": self.overall_polarity,
            "backend": self.backend,
            "aspects": {
                k: {
                    "label": ASPECT_LABELS_TR[k],
                    "score": round(v.score, 3),
                    "polarity": v.polarity,
                    "mentioned": v.mentioned,
                    "confidence": round(v.confidence, 3),
                }
                for k, v in self.aspects.items()
            },
        }


class LexiconABSA:
    """Tümcecik (clause) ve olumsuzluk duyarlı Türkçe ABSA baz çizgisi (sıfır ağır bağımlılık)."""

    name = "lexicon-tr-absa"

    def _clause_sentiment(self, tokens: list[str]) -> tuple[float, float]:
        """Dönüş: (işaretli ham puan, kanıt gücü)."""
        if not tokens:
            return 0.0, 0.0
        raw = 0.0
        evidence = 0.0
        for i, tok in enumerate(tokens):
            weight = 0.0
            sign = 0.0
            for stem, val in POS_STEMS.items():
                if tok.startswith(stem):
                    weight = max(weight, val)
                    sign = 1.0
                    break
            if sign == 0.0:
                for stem, val in NEG_STEMS.items():
                    if tok.startswith(stem):
                        weight = max(weight, val)
                        sign = -1.0
                        break
            if sign == 0.0:
                continue

            # Öncesindeki pekiştirici / yumuşatıcı
            prev = tokens[i - 1] if i > 0 else ""
            if prev in INTENSIFIERS:
                weight *= 1.35
            elif prev in DAMPENERS:
                weight *= 0.65

            # Türkçe olumsuzluk sonradan gelir ("temiz değildi", "memnun kalmadık") veya "hiç ..."
            window = tokens[max(0, i - 2): min(len(tokens), i + 3)]
            negated = any(any(w.startswith(n) for n in NEGATIONS) for w in window)
            if negated:
                sign = -sign
                weight *= 1.1

            raw += sign * weight
            evidence += abs(weight)
        return raw, evidence

    def _clause_aspects(self, clause_low: str, tokens: list[str]) -> list[str]:
        found = []
        for aspect, kws in ASPECT_KEYWORDS.items():
            if any((" " in kw and kw in clause_low) or any(tok.startswith(kw) for tok in tokens) for kw in kws):
                found.append(aspect)
        return found

    def analyze(self, text: str) -> ReviewAnalysis:
        low = tr_lower(str(text or ""))
        clauses = [c.strip() for c in _CLAUSE_SPLIT.split(low) if c.strip()]
        acc = {a: [0.0, 0.0, False] for a in ASPECTS}  # [ham_puan, kanıt, bahsedildi_mi]
        total_raw, total_ev = 0.0, 0.0

        for clause in clauses:
            tokens = _TOKEN_RE.findall(clause)
            raw, ev = self._clause_sentiment(tokens)
            total_raw += raw
            total_ev += ev
            mentioned_aspects = self._clause_aspects(clause, tokens)
            for asp in mentioned_aspects:
                acc[asp][0] += raw
                acc[asp][1] += ev
                acc[asp][2] = True

        overall_score = _sigmoid(total_raw * 0.9) if total_ev > 0 else 0.5
        aspects: dict[str, AspectSentiment] = {}
        for asp in ASPECTS:
            raw, ev, mentioned = acc[asp]
            if mentioned and ev > 0:
                sc = _sigmoid(raw * 1.05)
                conf = min(0.95, 0.55 + 0.15 * ev)
            elif mentioned:
                sc = 0.5
                conf = 0.4
            else:
                sc = 0.5
                conf = 0.0
            aspects[asp] = AspectSentiment(asp, sc, _polarity_label(sc), mentioned, conf)

        return ReviewAnalysis(
            text=str(text),
            overall_score=overall_score,
            overall_polarity=_polarity_label(overall_score),
            aspects=aspects,
            backend=self.name,
        )

    def predict_aspect_polarity(self, text: str, aspect: str) -> tuple[str, float]:
        """Tek bir `(metin, boyut)` çifti için `(polarity, score)` tahmini (deney kıyaslaması için)."""
        res = self.analyze(text)
        if aspect in res.aspects and res.aspects[aspect].mentioned:
            a = res.aspects[aspect]
            return a.polarity, a.score
        return res.overall_polarity, res.overall_score


POLARITY_CLASSES = ("negative", "neutral", "positive")
_POL_TO_IDX = {c: i for i, c in enumerate(POLARITY_CLASSES)}


class TfidfLinearABSA:
    """Saf NumPy yön-koşullu TF-IDF (kelime 1–2 + Türkçe karakter 3–4 n-gram) + Doğrusal ML ABSA (Issue #31).

    İki kayıp fonksiyonu destekler:
      * `loss="softmax"`: L2 düzenlileştirmeli Çok Sınıflı Lojistik Regresyon (Adam + sınıf dengeleme).
      * `loss="svm"`:     L2 düzenlileştirmeli Bire-Karşı-Hepsi Doğrusal SVM (Kare Menteşe Kaybı / L2-Hinge).
    """

    def __init__(
        self,
        loss: str = "softmax",
        max_features: int = 3500,
        l2: float = 2e-4,
        epochs: int = 60,
        lr: float = 0.08,
        seed: int = 42,
    ):
        if loss not in ("softmax", "svm"):
            raise ValueError("loss 'softmax' veya 'svm' olmalıdır")
        self.loss = loss
        self.max_features = int(max_features)
        self.l2 = float(l2)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.name = f"tfidf-{'logreg' if loss == 'softmax' else 'linsvm'}-tr-absa"
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None
        self._lex_helper = LexiconABSA()

    @staticmethod
    def _extract_tokens(text: str, aspect: str = "") -> list[str]:
        low = tr_lower(str(text or ""))
        words = _TOKEN_RE.findall(low)
        feats: list[str] = []
        # Kelime unigram + bigram
        for w in words:
            if len(w) >= 2:
                feats.append("w:" + w)
        for i in range(len(words) - 1):
            feats.append(f"b:{words[i]}_{words[i + 1]}")
        # Türkçe eklemeli morfoloji için karakter 3–4 n-gramları (kök + olumsuzluk ekleri)
        for w in words:
            if len(w) >= 4:
                padded = f"<{w}>"
                for n in (3, 4):
                    for j in range(len(padded) - n + 1):
                        feats.append("c:" + padded[j: j + n])
        # Yön (aspect) koşullu öznitelikler ve yön çevresi penceresi
        asp_low = tr_lower(str(aspect or "")).strip()
        if asp_low:
            feats.append("asp:" + asp_low)
            kws = ASPECT_KEYWORDS.get(asp_low, (asp_low,))
            for i, w in enumerate(words):
                if any(w.startswith(k) for k in kws if len(k) >= 2):
                    for j in range(max(0, i - 3), min(len(words), i + 4)):
                        feats.append(f"ctx:{asp_low}:{words[j]}")
        return feats

    def _vectorize(self, texts: list[str], aspects: list[str], fit_vocab: bool = False) -> np.ndarray:
        docs = [self._extract_tokens(t, a) for t, a in zip(texts, aspects)]
        n_docs = len(docs)
        if fit_vocab:
            df_counts: Counter[str] = Counter()
            for toks in docs:
                for tok in set(toks):
                    df_counts[tok] += 1
            # En az 2 belgede geçen ve en bilgilendirici terimleri tut
            kept = [tok for tok, c in df_counts.most_common() if 2 <= c <= max(2, int(0.85 * n_docs))]
            kept = kept[: self.max_features]
            self.vocab_ = {tok: idx for idx, tok in enumerate(kept)}
            idf = np.zeros(len(self.vocab_), dtype=np.float32)
            for tok, idx in self.vocab_.items():
                idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counts[tok])) + 1.0
            self.idf_ = idf

        d = len(self.vocab_)
        X = np.zeros((n_docs, d), dtype=np.float32)
        if d == 0:
            return X
        for i, toks in enumerate(docs):
            tf: Counter[int] = Counter()
            for tok in toks:
                j = self.vocab_.get(tok)
                if j is not None:
                    tf[j] += 1
            if tf:
                for j, cnt in tf.items():
                    X[i, j] = (1.0 + math.log(cnt)) * self.idf_[j]
                norm = float(np.linalg.norm(X[i]))
                if norm > 1e-9:
                    X[i] /= norm
        return X

    def fit(self, texts: list[str], aspects: list[str], polarities: list[str]) -> "TfidfLinearABSA":
        X = self._vectorize(texts, aspects, fit_vocab=True)
        y = np.array([_POL_TO_IDX.get(str(p).lower(), 1) for p in polarities], dtype=np.int64)
        n, d = X.shape
        k = len(POLARITY_CLASSES)

        # Sınıf dengeleme ağırlıkları
        counts = np.bincount(y, minlength=k).astype(np.float32)
        cls_w = n / np.maximum(1.0, k * counts)
        sample_w = cls_w[y] / float(np.mean(cls_w[y]))

        rng = np.random.default_rng(self.seed)
        W = rng.normal(0.0, 0.01, size=(d, k)).astype(np.float32)
        b = np.zeros(k, dtype=np.float32)
        mW = np.zeros_like(W)
        vW = np.zeros_like(W)
        mb = np.zeros_like(b)
        vb = np.zeros_like(b)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        Y_oh = np.eye(k, dtype=np.float32)[y]
        Y_pm = np.where(Y_oh > 0.5, 1.0, -1.0).astype(np.float32)

        batch_size = min(128, max(32, n))
        step = 0
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start: start + batch_size]
                Xb = X[idx]
                wb = sample_w[idx][:, None]
                scores = Xb @ W + b
                if self.loss == "softmax":
                    shifted = scores - np.max(scores, axis=1, keepdims=True)
                    ex = np.exp(shifted)
                    probs = ex / np.sum(ex, axis=1, keepdims=True)
                    grad_s = wb * (probs - Y_oh[idx]) / len(idx)
                else:
                    # L2-Hinge (squared hinge) OvR SVM kaybı
                    margins = 1.0 - Y_pm[idx] * scores
                    active = np.maximum(0.0, margins)
                    grad_s = wb * (-2.0 * Y_pm[idx] * active) / len(idx)

                gW = Xb.T @ grad_s + self.l2 * W
                gb = np.sum(grad_s, axis=0)
                step += 1
                mW = beta1 * mW + (1.0 - beta1) * gW
                vW = beta2 * vW + (1.0 - beta2) * (gW * gW)
                mb = beta1 * mb + (1.0 - beta1) * gb
                vb = beta2 * vb + (1.0 - beta2) * (gb * gb)
                mW_h = mW / (1.0 - beta1 ** step)
                vW_h = vW / (1.0 - beta2 ** step)
                mb_h = mb / (1.0 - beta1 ** step)
                vb_h = vb / (1.0 - beta2 ** step)
                W -= self.lr * mW_h / (np.sqrt(vW_h) + eps)
                b -= self.lr * mb_h / (np.sqrt(vb_h) + eps)

        self.W_ = W
        self.b_ = b
        return self

    def predict_proba_batch(self, texts: list[str], aspects: list[str]) -> np.ndarray:
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("Model önce fit() ile eğitilmelidir.")
        X = self._vectorize(texts, aspects, fit_vocab=False)
        scores = X @ self.W_ + self.b_
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        ex = np.exp(shifted)
        return ex / np.sum(ex, axis=1, keepdims=True)

    def predict_batch(self, texts: list[str], aspects: list[str]) -> list[str]:
        probs = self.predict_proba_batch(texts, aspects)
        return [POLARITY_CLASSES[int(i)] for i in np.argmax(probs, axis=1)]

    def predict_aspect_polarity(self, text: str, aspect: str) -> tuple[str, float]:
        probs = self.predict_proba_batch([text], [aspect])[0]
        idx = int(np.argmax(probs))
        # [0, 1] sürekli skor: 0.0*p_neg + 0.5*p_neu + 1.0*p_pos
        score = float(0.5 * probs[1] + 1.0 * probs[2])
        return POLARITY_CLASSES[idx], score

    def analyze(self, text: str) -> ReviewAnalysis:
        lex = self._lex_helper.analyze(text)
        aspects: dict[str, AspectSentiment] = {}
        scores = []
        for asp in ASPECTS:
            if lex.aspects[asp].mentioned:
                pol, sc = self.predict_aspect_polarity(text, asp)
                aspects[asp] = AspectSentiment(asp, sc, pol, True, abs(sc - 0.5) * 2.0)
                scores.append(sc)
            else:
                aspects[asp] = AspectSentiment(asp, 0.5, "neutral", False, 0.0)
        if scores:
            overall = sum(scores) / len(scores)
            overall_pol = _polarity_label(overall)
        else:
            overall_pol, overall = self.predict_aspect_polarity(text, "ortam_guvenlik")
        return ReviewAnalysis(
            text=str(text),
            overall_score=overall,
            overall_polarity=overall_pol,
            aspects=aspects,
            backend=self.name,
        )


class BERTurkABSA:
    """Hugging Face `transformers` tabanlı Türkçe BERTurk ABSA arka ucu.

    Varsayılan model: `Sengil/ABSA-Turkish-bert-based-small` (ABSA için ince ayarlı BERTurk).
    Alternatif genel duygu modeli: `incidelen/bert-base-turkish-sentiment-analysis-cased`.
    """

    DEFAULT_MODEL = "Sengil/ABSA-Turkish-bert-based-small"

    def __init__(self, model_name: str | None = None, device: int = -1, local_files_only: bool = False):
        try:
            from transformers import pipeline  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "BERTurkABSA için 'transformers' ve 'torch' kurulu olmalıdır: pip install -r requirements-ai.txt"
            ) from exc
        self.model_name = model_name or self.DEFAULT_MODEL
        self.name = f"berturk:{self.model_name}"
        kw = {"local_files_only": True} if local_files_only else {}
        self._pipe = pipeline("text-classification", model=self.model_name, device=device, truncation=True, **kw)
        self._fallback = LexiconABSA()

    @staticmethod
    def _label_to_score(label: str, score: float) -> float:
        low = str(label).lower()
        if any(k in low for k in ("pos", "olumlu", "label_2")):
            return 0.5 + 0.5 * float(score)
        if any(k in low for k in ("neg", "olumsuz", "label_0")):
            return 0.5 - 0.5 * float(score)
        return 0.5

    def predict_aspect_polarity(self, text: str, aspect: str) -> tuple[str, float]:
        query = ASPECT_QUERIES_TR.get(aspect, aspect)
        pred = self._pipe({"text": str(text), "text_pair": query})
        if isinstance(pred, list):
            pred = pred[0]
        sc = self._label_to_score(pred["label"], pred["score"])
        return _polarity_label(sc), sc

    def analyze(self, text: str) -> ReviewAnalysis:
        lex = self._fallback.analyze(text)
        aspects: dict[str, AspectSentiment] = {}
        scores = []
        for asp in ASPECTS:
            if lex.aspects[asp].mentioned:
                pol, sc = self.predict_aspect_polarity(text, asp)
                aspects[asp] = AspectSentiment(asp, sc, pol, True, abs(sc - 0.5) * 2.0)
                scores.append(sc)
            else:
                aspects[asp] = AspectSentiment(asp, 0.5, "neutral", False, 0.0)
        if scores:
            overall = sum(scores) / len(scores)
        else:
            pred = self._pipe(str(text))
            if isinstance(pred, list):
                pred = pred[0]
            overall = self._label_to_score(pred["label"], pred["score"])
        return ReviewAnalysis(
            text=str(text),
            overall_score=overall,
            overall_polarity=_polarity_label(overall),
            aspects=aspects,
            backend=self.name,
        )


_CACHED_TFIDF_ABSA: TfidfLinearABSA | None = None
_CACHED_BERTURK_ABSA: BERTurkABSA | None = None


def get_trained_tfidf_absa() -> TfidfLinearABSA:
    """1.500 gerçek Türkçe Smart Tourism ABSA yorumuyla eğitilmiş TF-IDF + Softmax ML modelini döndürür (önbellekli)."""
    global _CACHED_TFIDF_ABSA
    if _CACHED_TFIDF_ABSA is not None:
        return _CACHED_TFIDF_ABSA
    import csv
    from pathlib import Path

    csv_path = Path(__file__).resolve().parents[1] / "data" / "nlp" / "smart_tourism_absa_1500.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"ABSA eğitim veri seti bulunamadı: {csv_path}")
    texts, aspects, polarities = [], [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"])
            aspects.append(row["aspect"])
            polarities.append(row["polarity"])
    model = TfidfLinearABSA(loss="softmax", max_features=3500, epochs=45, lr=0.08, seed=42)
    model.fit(texts, aspects, polarities)
    _CACHED_TFIDF_ABSA = model
    return model


def get_absa_analyzer(backend: str = "auto", model_name: str | None = None):
    """ABSA analizcisi döndürür: `'auto'` | `'berturk'` | `'tfidf'` | `'lexicon'`.

    `'auto'` öncelik sırası:
      1. Yerel önbellekteki gerçek Fine-Tuned BERTurk (`Sengil/ABSA-Turkish-bert-based-small`)
      2. 1.500 gerçek Türkçe yorumla eğitilmiş `TfidfLinearABSA` (Softmax ML)
      3. Yalnızca veri seti yoksa `LexiconABSA` yedeği
    """
    global _CACHED_BERTURK_ABSA
    if backend == "lexicon":
        return LexiconABSA()
    if backend == "tfidf":
        return get_trained_tfidf_absa()
    if backend == "berturk":
        if model_name is None and _CACHED_BERTURK_ABSA is not None:
            return _CACHED_BERTURK_ABSA
        inst = BERTurkABSA(model_name=model_name)
        if model_name is None:
            _CACHED_BERTURK_ABSA = inst
        return inst
    if backend == "auto":
        try:
            if model_name is None and _CACHED_BERTURK_ABSA is not None:
                return _CACHED_BERTURK_ABSA
            inst = BERTurkABSA(model_name=model_name, local_files_only=True)
            if model_name is None:
                _CACHED_BERTURK_ABSA = inst
            return inst
        except Exception:  # noqa: BLE001
            pass
        try:
            return get_trained_tfidf_absa()
        except Exception:  # noqa: BLE001
            return LexiconABSA()
    raise ValueError(f"Geçersiz ABSA arka ucu: {backend!r}")


def aggregate_poi_sentiment(reviews: Iterable[str], analyzer=None, prior_weight: float = 0.5) -> dict:
    """Bir mekânın tüm yorumlarını Bayesçi yumuşatmayla 5 boyutta ve genelde özetler.

    `prior_weight`: az yorumlu mekânların aşırı uç skor almasını önlemek için 0.5 nötr önsel ağırlığı.
    """
    analyzer = analyzer or LexiconABSA()
    revs = [r for r in reviews if str(r).strip()]
    if not revs:
        return {
            "overall_score": 0.5,
            "review_count": 0,
            "backend": analyzer.name,
            "aspects": {a: 0.5 for a in ASPECTS},
            "aspect_counts": {a: 0 for a in ASPECTS},
        }
    analyses = [analyzer.analyze(r) for r in revs]
    overall = (sum(a.overall_score for a in analyses) + 0.5 * prior_weight) / (len(analyses) + prior_weight)
    aspect_scores = {}
    aspect_counts = {}
    for asp in ASPECTS:
        vals = [a.aspects[asp].score for a in analyses if a.aspects[asp].mentioned]
        aspect_counts[asp] = len(vals)
        if vals:
            aspect_scores[asp] = (sum(vals) + 0.5 * prior_weight) / (len(vals) + prior_weight)
        else:
            aspect_scores[asp] = 0.5
    return {
        "overall_score": round(overall, 4),
        "review_count": len(analyses),
        "backend": analyzer.name,
        "aspects": {k: round(v, 4) for k, v in aspect_scores.items()},
        "aspect_counts": aspect_counts,
    }
