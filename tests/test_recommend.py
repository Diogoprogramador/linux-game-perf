import unittest

from linux_game_perf.hardware import HardwareProfile
from linux_game_perf.model import PerformanceModel
from linux_game_perf.protondb import GameSummary
from linux_game_perf.recommend import format_recommendation, recommend


def strong_hw():
    return HardwareProfile(cpu_model="Ryzen 7", cpu_cores=8, cpu_threads=16, ram_gb=32,
                           gpu_model="NVIDIA GeForce RTX 4070", gpu_vendor="nvidia")


class TestRecommend(unittest.TestCase):
    def test_gold_game_on_strong_hardware(self):
        summary = GameSummary(appid=1245620, tier="gold", score=0.79, confidence="strong", total=2115)
        pred = PerformanceModel().predict(strong_hw(), summary)
        rec = recommend(strong_hw(), summary, pred)
        self.assertIn("MANGOHUD=1", rec.launch_options)
        self.assertIn("preset", rec.graphics_settings)
        self.assertEqual(rec.risks, [])

    def test_borked_game_warns(self):
        summary = GameSummary(appid=1, tier="borked", score=0.05, confidence="strong", total=50)
        pred = PerformanceModel().predict(strong_hw(), summary)
        rec = recommend(strong_hw(), summary, pred)
        self.assertTrue(rec.risks)
        self.assertIn("GE-Proton", rec.proton_version)

    def test_low_ram_note(self):
        hw = HardwareProfile(cpu_model="Old", cpu_cores=4, cpu_threads=4, ram_gb=8,
                             gpu_model="Intel UHD Graphics", gpu_vendor="intel")
        summary = GameSummary(appid=730, tier="platinum", score=0.95, confidence="strong", total=500)
        rec = recommend(hw, summary, PerformanceModel().predict(hw, summary))
        self.assertTrue(any("RAM" in n for n in rec.notes))

    def test_format_contains_game_and_fps(self):
        summary = GameSummary(appid=730, tier="gold", score=0.8, confidence="high", total=100)
        rec = recommend(strong_hw(), summary, PerformanceModel().predict(strong_hw(), summary))
        text = format_recommendation(rec, name="Counter-Strike 2")
        self.assertIn("Counter-Strike 2", text)
        self.assertIn("FPS", text)


if __name__ == "__main__":
    unittest.main()
