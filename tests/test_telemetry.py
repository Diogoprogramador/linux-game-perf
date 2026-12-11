import tempfile
import unittest
from pathlib import Path

from linux_game_perf.telemetry import (
    TelemetrySample,
    parse_mangohud_log,
    parse_nvidia_smi_csv,
    read_amd_gpu,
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


class TestGpuUtilizationSources(unittest.TestCase):
    def test_read_amd_gpu_from_sysfs(self):
        with tempfile.TemporaryDirectory() as d:
            device = Path(d) / "card1" / "device"
            device.mkdir(parents=True)
            (device / "gpu_busy_percent").write_text("87\n", encoding="utf-8")
            (device / "mem_info_vram_used").write_text(str(8 * 1024**3), encoding="utf-8")
            gpu_pct, vram_gb = read_amd_gpu(d)
        self.assertEqual(gpu_pct, 87.0)
        self.assertEqual(vram_gb, 8.0)

    def test_read_amd_gpu_missing_root(self):
        self.assertEqual(read_amd_gpu("/caminho/que/nao/existe"), (None, None))

    def test_parse_nvidia_smi_csv(self):
        self.assertEqual(parse_nvidia_smi_csv("42, 2048\n"), (42.0, 2.0))
        self.assertEqual(parse_nvidia_smi_csv(""), (None, None))
        self.assertEqual(parse_nvidia_smi_csv("lixo"), (None, None))


if __name__ == "__main__":
    unittest.main()
