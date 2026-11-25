"""OCM dönüştürücü, tarife ve ağ yükleme testleri (çevrimdışı sahte verilerle)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolenerji.scenarios import load_network, load_tariffs, price_for  # noqa: E402
from yolenerji.stations import connector_code, normalize_ocm  # noqa: E402

REF = {"ConnectionTypes": [{"ID": 33, "Title": "CCS (Type 2)"}, {"ID": 2, "Title": "CHAdeMO"},
                           {"ID": 25, "Title": "Type 2 (Socket Only)"}, {"ID": 1, "Title": "Type 1 (J1772)"}],
       "CurrentTypes": [{"ID": 30, "Title": "DC"}, {"ID": 20, "Title": "AC (Three-Phase)"}]}


def poi(i, lat, lon, conns, op="ZES", operational=True, verified="2026-06-01T00:00:00Z"):
    return {"ID": i, "AddressInfo": {"Title": f"P{i}", "Latitude": lat, "Longitude": lon},
            "OperatorInfo": {"Title": op}, "StatusType": {"IsOperational": operational},
            "DateLastVerified": verified,
            "Connections": [{"ConnectionTypeID": c, "PowerKW": kw, "CurrentTypeID": cur, "Quantity": 2}
                            for c, kw, cur in conns]}


class OcmTests(unittest.TestCase):
    def test_connector_titles(self):
        self.assertEqual(connector_code("CCS (Type 2)"), "CCS2")
        self.assertEqual(connector_code("CHAdeMO"), "CHADEMO")
        self.assertEqual(connector_code("Type 2 (Socket Only)"), "TYPE2")
        self.assertIsNone(connector_code("Type 1 (J1772)"))

    def test_normalize_and_quality_report(self):
        pois = [poi(1, 40.0, 30.0, [(33, 120, 30), (25, 22, 20)]),
                poi(2, 40.0002, 30.0001, [(33, 60, 30)]),            # 50 m içinde, aynı operatör → yinelenen
                poi(3, 40.5, 30.5, [(1, 7, 20)]),                    # bilinmeyen konektör
                poi(4, 40.6, 30.6, [(33, 9999, 30)]),                # fiziksel olmayan güç
                {"ID": 5, "AddressInfo": {}, "Connections": []},     # koordinat yok
                poi(6, 41.0, 31.0, [(25, 22, 20)], op="Eşarj", operational=False)]
        df, rep = normalize_ocm(pois, REF, fetched_at=pd.Timestamp("2026-11-25", tz="UTC").to_pydatetime())
        self.assertEqual(set(df.station_id), {"OCM-1", "OCM-6"})
        one = df.set_index("station_id").loc["OCM-1"]
        self.assertEqual(one.connectors, "CCS2|TYPE2")
        self.assertTrue(one.dc)
        self.assertEqual(one.power_kw, 120)
        self.assertEqual(one.data_age_days, 177)
        self.assertEqual(rep["duplicate_location"], 1)
        self.assertEqual(rep["no_known_connector"], 1)
        self.assertEqual(rep["bad_power"], 1)
        self.assertEqual(rep["no_coordinates"], 1)
        self.assertEqual(rep["not_operational"], 1)


class TariffNetworkTests(unittest.TestCase):
    def test_tariff_lookup_and_default(self):
        t = pd.DataFrame([
            {"operator": "ZES", "operator_key": "zes", "kind": "DC", "price_try_per_kwh": 12.5,
             "valid_from": pd.Timestamp("2026-01-01"), "valid_to": pd.NaT},
            {"operator": "VARSAYILAN", "operator_key": "*", "kind": "DC", "price_try_per_kwh": 11.0,
             "valid_from": pd.Timestamp("2026-01-01"), "valid_to": pd.NaT}])
        self.assertEqual(price_for({"dc": True, "operator": "ZES Türkiye"}, t), (12.5, "ZES"))
        self.assertEqual(price_for({"dc": True, "operator": "Başka"}, t), (11.0, "varsayılan"))
        with self.assertRaises(ValueError):
            price_for({"dc": False, "operator": "ZES"}, t)

    def test_tariff_validity_window(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.csv"
            p.write_text("operator,operator_key,kind,price_try_per_kwh,valid_from,valid_to\n"
                         "A,a,DC,10,2025-01-01,2025-12-31\nA,a,DC,12,2026-01-01,\n", encoding="utf-8")
            self.assertEqual(list(load_tariffs(p, "2025-06-01").price_try_per_kwh), [10])
            self.assertEqual(list(load_tariffs(p, "2026-06-01").price_try_per_kwh), [12])

    def test_load_network_from_builder_json(self):
        net_json = {"scenario": "t", "origin": [40, 30], "dest": [40, 33], "origin_name": "A", "dest_name": "B",
                    "stations": [{"station_id": "OCM-1", "name": "P1", "lat": 40, "lon": 31, "operator": "x",
                                  "connectors": "CCS2|TYPE2", "dc": True, "power_kw": None, "data_age_days": 10}],
                    "km": [[0, 250, 90], [250, 0, 170], [90, 170, 0]],
                    "minutes": [[0, 160, 60], [160, 0, 110], [60, 110, 0]], "meta": {}}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "n.json"
            p.write_text(json.dumps(net_json), encoding="utf-8")
            net = load_network(p, load_tariffs(Path(__file__).resolve().parents[1] / "data/tariffs.csv"))
        self.assertEqual(net.n, 3)
        self.assertEqual(net.stations[0].power_kw, 50.0)  # eksik güç → DC sınıf varsayılanı
        self.assertIn("varsayılan", net.stations[0].source)
        self.assertTrue(np.allclose(net.km[0, 1], 250))


if __name__ == "__main__":
    unittest.main()
