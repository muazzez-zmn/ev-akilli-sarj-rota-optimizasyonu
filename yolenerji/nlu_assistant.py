"""Türkçe Doğal Dil Anlama (NLU) — Niyet Sınıflandırma ve Kısıt/Varlık Çıkarımı Asistanı (v4 #30).

Kullanıcının serbest Türkçe ifadelerini (ör. *"Ocak ayında sabah 7'de İstanbul'dan Ankara'ya
kompakt araçla %60 şarjla çıkacağım, ailece yemek molası verelim, mola kalitesi yüksek olsun"*)
yapısal ve doğrulanmış optimizasyon parametrelerine çevirir (Neuro-Symbolic / Guardrail mimarisi).

Desteklenen 4 niyet (`intent`):
  * `plan_trip`      — Rota ve şarj molası planlama (varsayılan)
  * `what_if`        — Karşı-olgusal "Ne Olurdu?" (XAI) analizi
  * `analyze_review` — Türkçe dinlenme tesisi / kafe yorumu ABSA analizi
  * `detect_road`    — Dashcam yol hasarı / trafik işareti analizi

Çıkarılan 9 yapısal slot (`slots`):
  `scenario`, `vehicle`, `soc`, `departure_hour`, `month`, `mode`, `break_profile`,
  `waiting_model`, `road_rdi` (+ `speed_limit_kmh`).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from .nlp_absa import tr_lower

CITY_PATTERNS: dict[str, tuple[str, ...]] = {
    "istanbul": ("istanbul", "ist"),
    "ankara": ("ankara", "ank"),
    "izmir": ("izmir", "izm"),
    "antalya": ("antalya", "ant"),
    "bursa": ("bursa",),
}

CORRIDOR_PAIRS: dict[frozenset[str], str] = {
    frozenset({"istanbul", "ankara"}): "istanbul-ankara",
    frozenset({"istanbul", "izmir"}): "istanbul-izmir",
    frozenset({"ankara", "antalya"}): "ankara-antalya",
    frozenset({"bursa", "ankara"}): "bursa-ankara",
}

MONTH_MAP: dict[str, int] = {
    "ocak": 1, "şubat": 2, "subat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "mayis": 5,
    "haziran": 6, "temmuz": 7, "ağustos": 8, "agustos": 8, "eylül": 9, "eylul": 9,
    "ekim": 10, "kasım": 11, "kasim": 11, "aralık": 12, "aralik": 12,
    "kış": 1, "kis": 1, "yaz": 7, "ilkbahar": 4, "sonbahar": 10, "bahar": 4,
}

SLOT_LABELS_TR = {
    "scenario": "Koridor",
    "vehicle": "Araç",
    "soc": "Başlangıç SoC",
    "departure_hour": "Kalkış Saati",
    "month": "Ay",
    "mode": "Öncelik",
    "break_profile": "Mola Profili",
    "waiting_model": "Bekleme Modeli",
    "road_rdi": "Yol Hasarı (RDI)",
    "speed_limit_kmh": "Hız Levhası",
}

_SOC_PATTERNS = (
    re.compile(r"%\s*(\d{1,3})"),
    re.compile(r"y[üu]zde\s*(\d{1,3})"),
    re.compile(r"(?:şarj\w*|sarj\w*|batarya\w*|soc)\s*(?:%|y[üu]zde)?\s*(\d{1,3})"),
)
_TIME_COLON = re.compile(r"\b([01]?\d|2[0-3])\s*[:.]\s*([0-5]\d)\b")
_TIME_WORD = re.compile(r"\b(sabah|öğlen|oglen|akşam|aksam|gece|saat)\s*(\d{1,2})(?:'?(?:te|ta|de|da|e|a))?\b")
_SPEED_RE = re.compile(r"\b(\d{2,3})\s*(?:km/?s|kmh|h[ıi]z)\b")


@dataclass(frozen=True)
class NLUResult:
    query: str
    intent: str
    slots: dict[str, Any]
    extracted_keys: tuple[str, ...]
    confidence: float
    reply: str
    review_text: str | None = None
    sample_scene: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "intent": self.intent,
            "slots": dict(self.slots),
            "extracted_keys": list(self.extracted_keys),
            "slot_labels": {k: SLOT_LABELS_TR.get(k, k) for k in self.extracted_keys},
            "confidence": round(self.confidence, 3),
            "reply": self.reply,
            "review_text": self.review_text,
            "sample_scene": self.sample_scene,
        }


def _detect_intent(low: str) -> tuple[str, float]:
    if any(k in low for k in ("yorum analiz", "yorumu analiz", "duygu analiz", "absa", "yorum:")) or (
        "yorum" in low and any(k in low for k in ("analiz", "puanla", "değerlendir", "degerlendir"))
    ):
        return "analyze_review", 0.94
    if any(k in low for k in ("ne olurdu", "what if", "what-if", "karşı olgu", "karsi olgu", "olsaydı", "olsaydi", "neden seçildi", "neden secildi", "açıkla", "acikla")):
        return "what_if", 0.92
    if any(k in low for k in ("fotoğraf", "fotograf", "dashcam", "yolo", "kamera")) and any(
        k in low for k in ("tara", "tespit", "analiz", "bak", "algıla", "algila")
    ):
        return "detect_road", 0.90
    return "plan_trip", 0.92


def _extract_corridor(low: str) -> str | None:
    found = []
    for city, aliases in CITY_PATTERNS.items():
        for al in aliases:
            if re.search(rf"\b{re.escape(al)}", low):
                found.append(city)
                break
    if len(found) >= 2:
        for i in range(len(found)):
            for j in range(i + 1, len(found)):
                pair = frozenset({found[i], found[j]})
                if pair in CORRIDOR_PAIRS:
                    return CORRIDOR_PAIRS[pair]
    # Tek şehir ipuçları
    if "antalya" in found:
        return "ankara-antalya"
    if "izmir" in found:
        return "istanbul-izmir"
    if "bursa" in found:
        return "bursa-ankara"
    return None


def _extract_vehicle(low: str) -> str | None:
    if any(k in low for k in ("kompakt", "küçük araç", "kucuk arac", "50 kwh", "şehir aracı")):
        return "kompakt"
    if any(k in low for k in ("uzun menzil", "büyük batarya", "buyuk batarya", "85 kwh", "suv", "uzun")):
        return "uzun"
    if any(k in low for k in ("orta", "72 kwh", "sedan")):
        return "orta"
    return None


def _extract_soc(low: str) -> float | None:
    if any(k in low for k in ("tam dolu", "full şarj", "full sarj", "yüzde yüz", "yuzde yuz")):
        return 100.0
    for rx in _SOC_PATTERNS:
        m = rx.search(low)
        if m:
            val = float(m.group(1))
            if 5.0 <= val <= 100.0:
                return val
    return None


def _extract_hour(low: str) -> float | None:
    m = _TIME_COLON.search(low)
    if m:
        return round(int(m.group(1)) + int(m.group(2)) / 60.0, 2)
    m2 = _TIME_WORD.search(low)
    if m2:
        word, h = m2.group(1), int(m2.group(2))
        if word in ("akşam", "aksam") and 1 <= h <= 11:
            h += 12
        elif word == "gece" and 1 <= h <= 5:
            pass
        elif word == "gece" and 8 <= h <= 11:
            h += 12
        if 0 <= h <= 23:
            return float(h)
    if "sabah" in low:
        return 8.0
    if any(k in low for k in ("öğlen", "oglen", "öğle", "ogle")):
        return 12.5
    if any(k in low for k in ("akşam", "aksam")):
        return 18.0
    if "gece" in low:
        return 22.5
    return None


def _extract_month(low: str) -> int | None:
    for word, m in MONTH_MAP.items():
        if re.search(rf"\b{re.escape(word)}", low):
            return m
    return None


def _extract_mode(low: str) -> str | None:
    if any(k in low for k in ("mola kalite", "konfor", "keyifli mola", "iyi mola")):
        return "comfort"
    if any(k in low for k in ("en hızlı", "en hizli", "acele", "çabuk", "cabuk", "hızlıca", "hizlica")):
        return "fastest"
    if any(k in low for k in ("en ucuz", "ekonomik", "tasarruf", "düşük maliyet", "dusuk maliyet", "ucuz")):
        return "cheapest"
    if any(k in low for k in ("en yeşil", "en yesil", "yeşil", "yesil", "karbon", "co2", "çevreci", "cevreci")):
        return "greenest"
    if any(k in low for k in ("dayanıklı", "dayanikli", "yedek", "güvenli", "guvenli", "yolda kalma")):
        return "robust"
    if "dengeli" in low:
        return "balanced"
    return None


def _extract_break_profile(low: str) -> str | None:
    if any(k in low for k in ("aile", "çocuk", "cocuk", "bebek")):
        return "aile"
    if any(k in low for k in ("turistik", "manzara", "gezi", "doğa", "doga", "müze", "muze")):
        return "turistik"
    if any(k in low for k in ("yemek", "kahve", "lokanta", "restoran", "kafe", "kahvaltı", "kahvalti")):
        return "yemek_kahve"
    if any(k in low for k in ("hızlı mola", "hizli mola", "kısa mola", "kisa mola", "durmadan")):
        return "hizli_mola"
    return None


def _extract_waiting_model(low: str) -> str | None:
    if any(k in low for k in ("sinir ağı", "sinir agi", "lstm", "mlp", "derin")):
        return "ml_nn"
    if any(k in low for k in ("gbdt", "xgboost", "ml bekleme", "makine öğrenmesi", "makine ogrenmesi", "yapay zeka bekleme")):
        return "ml_gbdt"
    if "sentetik" in low:
        return "synthetic"
    return None


def _extract_road(low: str) -> tuple[float | None, float | None, str | None]:
    rdi = None
    scene = None
    if any(k in low for k in ("ağır çukur", "agir cukur", "çok bozuk", "cok bozuk", "toros", "çubukbeli")):
        rdi, scene = 0.75, "toros_potholes"
    elif any(k in low for k in ("bozuk yol", "çukur", "cukur", "çatlak", "catlak", "bolu", "yol çalışması", "yol calismasi")):
        rdi, scene = 0.45, "bolu_cracks"
    elif any(k in low for k in ("temiz yol", "temiz asfalt", "düzgün yol")):
        rdi, scene = 0.0, "clean_highway"
    speed = None
    m = _SPEED_RE.search(low)
    if m:
        val = float(m.group(1))
        if 30.0 <= val <= 130.0:
            speed = val
    return rdi, speed, scene


def parse_turkish_query(query: str, defaults: dict[str, Any] | None = None) -> NLUResult:
    """Serbest Türkçe sorguyu niyet + doğrulanmış optimizasyon slotlarına ayrıştırır."""
    text = str(query or "").strip()
    if not text:
        raise ValueError("Sorgu metni boş olamaz.")
    low = tr_lower(text)
    intent, base_conf = _detect_intent(low)

    extracted: dict[str, Any] = {}
    review_text = None
    if intent == "analyze_review":
        review_text = text.split(":", 1)[1].strip() if ":" in text else text

    corridor = _extract_corridor(low)
    if corridor:
        extracted["scenario"] = corridor
    veh = _extract_vehicle(low)
    if veh:
        extracted["vehicle"] = veh
    soc = _extract_soc(low)
    if soc is not None:
        extracted["soc"] = max(20.0, min(100.0, soc))
    hr = _extract_hour(low)
    if hr is not None:
        extracted["departure_hour"] = hr
    mon = _extract_month(low)
    if mon is not None:
        extracted["month"] = mon
    mode = _extract_mode(low)
    if mode:
        extracted["mode"] = mode
    bprof = _extract_break_profile(low)
    if bprof:
        extracted["break_profile"] = bprof
    wmod = _extract_waiting_model(low)
    if wmod:
        extracted["waiting_model"] = wmod
    rdi, speed, scene = _extract_road(low)
    if rdi is not None:
        extracted["road_rdi"] = rdi
    if speed is not None:
        extracted["speed_limit_kmh"] = speed

    merged = dict(defaults or {})
    merged.update(extracted)
    keys = tuple(extracted.keys())

    # Açıklayıcı Türkçe onay mesajı
    if intent == "analyze_review":
        reply = "Türkçe yorum ABSA analizine yönlendirildi (5 mola boyutu değerlendiriliyor)."
    elif intent == "detect_road":
        reply = f"Dashcam yol algılama sahnesi ({scene or 'bolu_cracks'}) çalıştırılıyor."
    else:
        summary_bits = []
        if "scenario" in extracted:
            summary_bits.append(f"koridor={extracted['scenario']}")
        if "vehicle" in extracted:
            summary_bits.append(f"araç={extracted['vehicle']}")
        if "soc" in extracted:
            summary_bits.append(f"SoC=%{int(extracted['soc'])}")
        if "departure_hour" in extracted:
            h = extracted["departure_hour"]
            summary_bits.append(f"kalkış={int(h):02d}:{int(round((h - int(h)) * 60)):02d}")
        if "month" in extracted:
            summary_bits.append(f"ay={extracted['month']}")
        if "mode" in extracted:
            summary_bits.append(f"mod={extracted['mode']}")
        if "break_profile" in extracted:
            summary_bits.append(f"mola={extracted['break_profile']}")
        if "waiting_model" in extracted:
            summary_bits.append(f"bekleme={extracted['waiting_model']}")
        if "road_rdi" in extracted:
            summary_bits.append(f"RDI=%{int(round(extracted['road_rdi'] * 100))}")
        verb = "Karşı-olgusal What-If analizi" if intent == "what_if" else "Rota ve mola planı"
        reply = (
            f"{verb} şu çıkarılan kısıtlarla çalıştırılıyor: {', '.join(summary_bits)}."
            if summary_bits else f"{verb} mevcut varsayılan ayarlarla çalıştırılıyor."
        )

    conf = min(0.98, base_conf + 0.01 * len(keys))
    return NLUResult(
        query=text,
        intent=intent,
        slots=merged,
        extracted_keys=keys,
        confidence=conf,
        reply=reply,
        review_text=review_text,
        sample_scene=scene,
    )


def tool_schema() -> dict[str, Any]:
    """Dış LLM ajanları (OpenAI/Gemini tool-calling) için doğrulanmış JSON araç şeması."""
    return {
        "name": "yolenerji_plan_trip",
        "description": "Türkiye karayollarında çok ölçütlü elektrikli araç şarj rotası, Türkçe ABSA mola önerisi ve yol riski planlar.",
        "parameters": {
            "type": "object",
            "properties": {
                "scenario": {"type": "string", "enum": ["istanbul-ankara", "istanbul-izmir", "ankara-antalya", "bursa-ankara"]},
                "vehicle": {"type": "string", "enum": ["kompakt", "orta", "uzun"]},
                "soc": {"type": "number", "minimum": 20, "maximum": 100},
                "departure_hour": {"type": "number", "minimum": 0, "maximum": 23.9},
                "month": {"type": "integer", "minimum": 1, "maximum": 12},
                "mode": {"type": "string", "enum": ["balanced", "comfort", "fastest", "cheapest", "greenest", "robust"]},
                "break_profile": {"type": "string", "enum": ["dengeli", "hizli_mola", "yemek_kahve", "aile", "turistik"]},
                "waiting_model": {"type": "string", "enum": ["synthetic", "ml_gbdt", "ml_nn"]},
                "road_rdi": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
        },
    }
