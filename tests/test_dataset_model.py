import tempfile
import unittest
from pathlib import Path

from linux_game_perf.dataset import FEATURES, build_rows, group_split
from linux_game_perf.hardware import HardwareProfile
from linux_game_perf.model import PerformanceModel
from linux_game_perf.protondb import GameSummary, normalize_report


def make_rows():
    reports = []
    specs = [
        ("AMD Ryzen 5 5600", "NVIDIA GeForce RTX 3060", "64"),
        ("Intel Core i3-10100", "Intel UHD Graphics 630", "bronze"),
    ]
    for appid in (730, 570, 440):
        for cpu, gpu, rating in [
            (specs[0][0], specs[0][1], "platinum"),
            (specs[1][0], specs[1][1], "bronze"),
            (specs[0][0], specs[0][1], "gold"),
        ]:
            reports.append(normalize_report({
                "appId": appid, "rating": rating, "protonVersion": "Proton 9.0",
                "specs": {"cpu": cpu, "gpu": gpu, "ram": "16 GB"},
            }))
    return build_rows(reports)


class TestDataset(unittest.TestCase):
    def test_build_rows_dedupes(self):
        reports = [normalize_report({"appId": 1, "rating": "gold", "specs": {"cpu": "X", "gpu": "Y", "ram": "16 GB"}})] * 3
        self.assertEqual(len(build_rows(reports)), 1)

    def test_group_split_never_leaks_same_appid(self):
        rows = make_rows()
        train, test = group_split(rows, test_fraction=0.34, seed=42)
        train_ids = {r["appid"] for r in train}
        test_ids = {r["appid"] for r in test}
        self.assertFalse(train_ids & test_ids)
        self.assertEqual(len(train) + len(test), len(rows))

    def test_features_exclude_leaky_columns(self):
        for leaky in ("appid", "tier", "rating", "score", "summary_tier"):
            self.assertNotIn(leaky, FEATURES)


class TestModel(unittest.TestCase):
    def test_train_and_predict_ordering(self):
        rows = make_rows()
        model = PerformanceModel()
        metrics = model.train(rows)
        self.assertEqual(metrics["n_train"], len(rows))
        strong = HardwareProfile(cpu_model="Ryzen 9", cpu_cores=16, cpu_threads=32,
                                 ram_gb=32, gpu_model="NVIDIA GeForce RTX 4070", gpu_vendor="nvidia")
        weak = HardwareProfile(cpu_model="Core i3", cpu_cores=4, cpu_threads=4,
                               ram_gb=8, gpu_model="Intel UHD Graphics 630", gpu_vendor="intel")
        summary = GameSummary(appid=730, tier="gold", score=0.8, confidence="strong", total=100)
        p_strong = model.predict(strong, summary)
        p_weak = model.predict(weak, summary)
        self.assertGreater(p_strong.stability_score, p_weak.stability_score)
        self.assertGreater(p_strong.estimated_fps["high"], p_weak.estimated_fps["high"])
        self.assertIn(p_strong.expected_tier, {"platinum", "gold", "silver", "bronze", "borked"})

    def test_save_load_roundtrip(self):
        model = PerformanceModel()
        model.train(make_rows())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.json"
            model.save(path)
            loaded = PerformanceModel.load(path)
        self.assertEqual(loaded.backend, model.backend)


if __name__ == "__main__":
    unittest.main()
