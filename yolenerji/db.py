"""Kalıcı SQLite veritabanı ve kitle kaynaklı (crowdsourced) yol hasarı / mola yorumu deposu (Issue #35).

Tablolar:
  * `trips`        — Planlanan EV rotalarının geçmişi ve özet metrikleri.
  * `road_hazards` — Sürücülerin dashcam/YOLOv8 ile bildirdiği GPS + km-segment yol hasarları.
                     Bir sürücünün kaydettiği hasar, sonraki sürücülerin `/api/plan` çağrısına
                     otomatik olarak `RoadSegmentRisk` biçiminde yansıtılır.
  * `poi_reviews`  — Mola sonrası bırakılan gerçek Türkçe kullanıcı yorumları ve canlı ABSA puanları.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from .road_risk import RoadSegmentRisk
from .road_tracker import haversine_m, heading_diff_deg

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = ROOT / "data" / "yolenerji.db"


class YolEnerjiDB:
    """Thread-safe, hafif SQLite kalıcılık katmanı (harici ORM bağımlılığı gerektirmez)."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS trips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    origin_name TEXT NOT NULL,
                    dest_name TEXT NOT NULL,
                    vehicle TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    total_min REAL,
                    cost_try REAL,
                    co2_kg REAL,
                    stops INTEGER,
                    break_quality REAL,
                    params_json TEXT
                );

                CREATE TABLE IF NOT EXISTS road_hazards (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    start_km REAL NOT NULL,
                    end_km REAL NOT NULL,
                    lat REAL,
                    lon REAL,
                    rdi REAL NOT NULL,
                    speed_limit_kmh REAL,
                    damage_classes TEXT DEFAULT '',
                    label TEXT DEFAULT '',
                    source TEXT DEFAULT 'crowdsourced-dashcam',
                    active INTEGER NOT NULL DEFAULT 1,
                    report_count INTEGER NOT NULL DEFAULT 1,
                    confidence REAL NOT NULL DEFAULT 0.75,
                    heading REAL,
                    last_seen_at TEXT,
                    expires_at TEXT
                );

                CREATE TABLE IF NOT EXISTS poi_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    poi_id TEXT NOT NULL,
                    poi_name TEXT NOT NULL,
                    scenario TEXT DEFAULT '',
                    text TEXT NOT NULL,
                    overall_score REAL NOT NULL,
                    overall_polarity TEXT NOT NULL,
                    aspects_json TEXT NOT NULL
                );
                """
            )
            self._ensure_hazard_columns(conn)

    @staticmethod
    def _ensure_hazard_columns(conn: sqlite3.Connection) -> None:
        """Eski SQLite veritabanlarını geriye dönük uyumlu şekilde v5 kümeleme sütunlarına yükseltir (Issue #49)."""
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(road_hazards)").fetchall()}
        migrations = (
            ("report_count", "INTEGER NOT NULL DEFAULT 1"),
            ("confidence", "REAL NOT NULL DEFAULT 0.75"),
            ("heading", "REAL"),
            ("last_seen_at", "TEXT"),
            ("expires_at", "TEXT"),
        )
        for col, ddl in migrations:
            if col not in existing:
                conn.execute(f"ALTER TABLE road_hazards ADD COLUMN {col} {ddl}")

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    # ---------------------------------------------------------------- trips
    def log_trip(
        self,
        scenario: str,
        origin_name: str,
        dest_name: str,
        vehicle: str,
        mode: str,
        chosen: dict[str, Any],
        params: dict[str, Any] | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trips (created_at, scenario, origin_name, dest_name, vehicle, mode,
                                   total_min, cost_try, co2_kg, stops, break_quality, params_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self._now_iso(),
                    str(scenario),
                    str(origin_name),
                    str(dest_name),
                    str(vehicle),
                    str(mode),
                    float(chosen.get("total_min", 0.0)),
                    float(chosen.get("cost_try", 0.0)),
                    float(chosen.get("co2_kg", 0.0)),
                    int(chosen.get("stops", 0)),
                    None if chosen.get("break_quality") is None else float(chosen["break_quality"]),
                    json.dumps(params or {}, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def list_trips(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trips ORDER BY id DESC LIMIT ?", (max(1, min(200, int(limit))),)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["params"] = json.loads(d.pop("params_json") or "{}")
            except json.JSONDecodeError:
                d["params"] = {}
            out.append(d)
        return out

    # ---------------------------------------------------------------- crowdsourced road hazards
    def add_hazard(
        self,
        scenario: str,
        start_km: float,
        end_km: float,
        rdi: float,
        speed_limit_kmh: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
        damage_classes: str = "",
        label: str = "",
        source: str = "crowdsourced-dashcam",
        heading: float | None = None,
        confidence: float = 0.75,
        cluster_radius_m: float = 30.0,
        ttl_days: int = 30,
    ) -> dict[str, Any]:
        # Doğrulama için RoadSegmentRisk inşa et
        seg = RoadSegmentRisk(
            start_km=float(start_km),
            end_km=float(end_km),
            rdi=float(rdi),
            speed_limit_kmh=None if speed_limit_kmh in (None, "", 0) else float(speed_limit_kmh),
            lat=None if lat is None else float(lat),
            lon=None if lon is None else float(lon),
            label=str(label or "Kitle Kaynaklı Hasar"),
        )
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        expires = (now_dt + timedelta(days=max(1, int(ttl_days)))).isoformat()
        conf = max(0.1, min(0.99, float(confidence)))
        hdg = None if heading in (None, "") else float(heading) % 360.0

        with self._connect() as conn:
            # Uzamsal-zamansal kümeleme (Issue #49): aynı koridor/yön üzerinde <= cluster_radius_m
            # mesafedeki mevcut aktif hasarla birleştir
            if seg.lat is not None and seg.lon is not None and cluster_radius_m > 0:
                candidates = conn.execute(
                    "SELECT * FROM road_hazards WHERE scenario = ? AND active = 1 AND lat IS NOT NULL AND lon IS NOT NULL",
                    (str(scenario),),
                ).fetchall()
                for row in candidates:
                    dist_m = haversine_m(seg.lat, seg.lon, float(row["lat"]), float(row["lon"]))
                    if dist_m > float(cluster_radius_m):
                        continue
                    if hdg is not None and row["heading"] is not None and heading_diff_deg(hdg, float(row["heading"])) > 60.0:
                        continue
                    old_cnt = max(1, int(row["report_count"] or 1))
                    new_cnt = old_cnt + 1
                    new_rdi = float((float(row["rdi"]) * old_cnt + seg.rdi) / new_cnt)
                    new_conf = min(0.99, max(float(row["confidence"] or 0.75), conf) + 0.08)
                    old_cls = [c.strip() for c in str(row["damage_classes"] or "").split(",") if c.strip()]
                    new_cls = [c.strip() for c in str(damage_classes or "").split(",") if c.strip()]
                    merged_cls = ",".join(dict.fromkeys(old_cls + new_cls))
                    merged_speed = seg.speed_limit_kmh
                    if row["speed_limit_kmh"] is not None:
                        merged_speed = (
                            min(float(row["speed_limit_kmh"]), float(seg.speed_limit_kmh))
                            if seg.speed_limit_kmh is not None
                            else float(row["speed_limit_kmh"])
                        )
                    conn.execute(
                        """
                        UPDATE road_hazards
                        SET rdi = ?, speed_limit_kmh = ?, damage_classes = ?, report_count = ?,
                            confidence = ?, last_seen_at = ?, expires_at = ?
                        WHERE id = ?
                        """,
                        (new_rdi, merged_speed, merged_cls, new_cnt, new_conf, now, expires, int(row["id"])),
                    )
                    return {
                        "id": int(row["id"]),
                        "created_at": row["created_at"],
                        "last_seen_at": now,
                        "expires_at": expires,
                        "scenario": str(scenario),
                        "damage_classes": merged_cls,
                        "source": str(source),
                        "report_count": new_cnt,
                        "confidence": round(new_conf, 3),
                        "heading": row["heading"] if row["heading"] is not None else hdg,
                        "clustered": True,
                        "start_km": round(float(row["start_km"]), 1),
                        "end_km": round(float(row["end_km"]), 1),
                        "rdi": round(new_rdi, 3),
                        "speed_limit_kmh": merged_speed,
                        "lat": float(row["lat"]),
                        "lon": float(row["lon"]),
                        "label": str(row["label"] or seg.label),
                    }

            cur = conn.execute(
                """
                INSERT INTO road_hazards (created_at, scenario, start_km, end_km, lat, lon, rdi,
                                          speed_limit_kmh, damage_classes, label, source, active,
                                          report_count, confidence, heading, last_seen_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?, ?, ?)
                """,
                (
                    now, str(scenario), seg.start_km, seg.end_km, seg.lat, seg.lon,
                    seg.rdi, seg.speed_limit_kmh, str(damage_classes), seg.label, str(source),
                    conf, hdg, now, expires,
                ),
            )
            hid = int(cur.lastrowid)
        return {
            "id": hid,
            "created_at": now,
            "last_seen_at": now,
            "expires_at": expires,
            "scenario": str(scenario),
            "damage_classes": str(damage_classes),
            "source": str(source),
            "report_count": 1,
            "confidence": round(conf, 3),
            "heading": hdg,
            "clustered": False,
            **seg.to_dict(),
        }

    def expire_stale_hazards(self, now_iso: str | None = None) -> int:
        """TTL süresi dolmuş eski yol hasarlarını pasife alır (Issue #49)."""
        ref = now_iso or self._now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE road_hazards SET active = 0 WHERE active = 1 AND expires_at IS NOT NULL AND expires_at < ?",
                (ref,),
            )
            return int(cur.rowcount)

    def list_hazards(self, scenario: str | None = None, active_only: bool = True, limit: int = 50) -> list[dict[str, Any]]:
        if active_only:
            self.expire_stale_hazards()
        q = "SELECT * FROM road_hazards WHERE 1=1"
        args: list[Any] = []
        if scenario:
            q += " AND scenario = ?"
            args.append(str(scenario))
        if active_only:
            q += " AND active = 1"
        q += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, min(200, int(limit))))
        with self._connect() as conn:
            rows = conn.execute(q, args).fetchall()
        return [dict(r) for r in rows]

    def active_hazard_segments(self, scenario: str) -> list[RoadSegmentRisk]:
        rows = self.list_hazards(scenario=scenario, active_only=True, limit=25)
        segs = []
        for r in rows:
            segs.append(
                RoadSegmentRisk(
                    start_km=float(r["start_km"]),
                    end_km=float(r["end_km"]),
                    rdi=float(r["rdi"]),
                    speed_limit_kmh=None if r["speed_limit_kmh"] is None else float(r["speed_limit_kmh"]),
                    lat=None if r["lat"] is None else float(r["lat"]),
                    lon=None if r["lon"] is None else float(r["lon"]),
                    label=str(r["label"] or f"Kitle Kaynaklı #{r['id']}"),
                )
            )
        return segs

    def deactivate_hazard(self, hazard_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("UPDATE road_hazards SET active = 0 WHERE id = ?", (int(hazard_id),))
            return cur.rowcount > 0

    # ---------------------------------------------------------------- live POI reviews
    def add_poi_review(
        self,
        poi_id: str,
        poi_name: str,
        text: str,
        analysis: dict[str, Any],
        scenario: str = "",
    ) -> dict[str, Any]:
        now = self._now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO poi_reviews (created_at, poi_id, poi_name, scenario, text,
                                         overall_score, overall_polarity, aspects_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now, str(poi_id), str(poi_name), str(scenario), str(text),
                    float(analysis.get("overall_score", 0.5)),
                    str(analysis.get("overall_polarity", "neutral")),
                    json.dumps(analysis.get("aspects", {}), ensure_ascii=False),
                ),
            )
            rid = int(cur.lastrowid)
        return {
            "id": rid,
            "created_at": now,
            "poi_id": str(poi_id),
            "poi_name": str(poi_name),
            "scenario": str(scenario),
            "text": str(text),
            "overall_score": float(analysis.get("overall_score", 0.5)),
            "overall_polarity": str(analysis.get("overall_polarity", "neutral")),
            "aspects": analysis.get("aspects", {}),
        }

    def list_poi_reviews(self, poi_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        q = "SELECT * FROM poi_reviews WHERE 1=1"
        args: list[Any] = []
        if poi_id:
            q += " AND poi_id = ?"
            args.append(str(poi_id))
        q += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, min(200, int(limit))))
        with self._connect() as conn:
            rows = conn.execute(q, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["aspects"] = json.loads(d.pop("aspects_json") or "{}")
            except json.JSONDecodeError:
                d["aspects"] = {}
            out.append(d)
        return out

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            t = int(conn.execute("SELECT COUNT(*) FROM trips").fetchone()[0])
            h = int(conn.execute("SELECT COUNT(*) FROM road_hazards WHERE active = 1").fetchone()[0])
            rv = int(conn.execute("SELECT COUNT(*) FROM poi_reviews").fetchone()[0])
        return {"trips": t, "active_hazards": h, "poi_reviews": rv}
