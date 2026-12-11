import unittest

from linux_game_perf.telemetry import (
    TelemetrySample,
    parse_mangohud_log,
    snapshot,
    summarize_samples,
)

MANGOHUD_CSV = """fps,frametime,cpu_load,cpu_temp,gpu_load,gpu_temp,ram,vram
60,16.6,45.0,70,80,65,8000,4000
30,33.3,60.0,72,95,70,8100,4100
bad,row,here
58,17.2,44.0,69,78,64,7990,3990
"""


class TestMangoHudParse(unittest.TestCase):
    def test_parse_skips_bad_rows(self):
        samples = parse_mangohud_log(MANGOHUD_CSV)
        self.assertEqual(len(samples), 3)
        self.assertEqual(samples[0].fps, 60.0)

    def test_summarize_avg_and_one_percent_low(self):
        summary = summarize_samples(parse_mangohud_log(MANGOHUD_CSV))
        self.assertAlmostEqual(summary["fps_avg"], 49.33, places=2)
        self.assertEqual(summary["fps_1pct_low"], 30.0)
        self.assertIn("cpu_pct_avg", summary)

    def test_summarize_empty(self):
        summary = summarize_samples([])
        self.assertEqual(summary["samples"], 0)


class TestSnapshot(unittest.TestCase):
    def test_snapshot_shape(self):
        s = snapshot()
        self.assertIsInstance(s, TelemetrySample)
        self.assertGreaterEqual(s.cpu_pct, 0.0)
        self.assertGreaterEqual(s.ram_used_gb, 0.0)


if __name__ == "__main__":
    unittest.main()
