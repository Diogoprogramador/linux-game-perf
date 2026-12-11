import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from linux_game_perf.cli import main


def run(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(argv)
    return code, buf.getvalue()


class TestCLI(unittest.TestCase):
    def test_recommend_offline_summary_json(self):
        with tempfile.TemporaryDirectory() as d:
            summary = Path(d) / "summary.json"
            summary.write_text(json.dumps(
                {"tier": "gold", "score": 0.79, "confidence": "strong", "total": 2115}), encoding="utf-8")
            hw = Path(d) / "hw.json"
            hw.write_text(json.dumps({
                "cpu_model": "Ryzen 7", "cpu_cores": 8, "cpu_threads": 16, "ram_gb": 32,
                "gpu_model": "NVIDIA GeForce RTX 4070", "gpu_vendor": "nvidia",
                "kernel": "6.10", "distro": "arch", "driver": "nvidia 560",
                "display_server": "wayland",
            }), encoding="utf-8")
            code, out = run(["recommend", "--appid", "1245620", "--name", "Elden Ring",
                             "--offline-summary", str(summary), "--hardware", str(hw), "--json"])
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertEqual(data["appid"], 1245620)
            self.assertIn("prediction", data)
            self.assertIn("recommendation", data)

    def test_telemetry_from_mangohud_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "log.csv"
            log.write_text("fps,cpu_load,gpu_load\n60,40,80\n62,41,81\n", encoding="utf-8")
            code, out = run(["telemetry", "--mangohud-log", str(log), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["fps_avg"], 61.0)

    def test_train_from_jsonl_rows(self):
        with tempfile.TemporaryDirectory() as d:
            rows = Path(d) / "rows.jsonl"
            lines = []
            for appid in (1, 2, 3):
                lines.append(json.dumps({
                    "appid": appid, "rating_tier": "gold", "rating_rank": 3,
                    "cpu_cores": 8, "ram_gb": 16.0, "gpu_score": 0.8,
                    "proton_is_ge": 0.0, "driver_known": 1.0, "kernel_major": 6.0,
                }))
            rows.write_text("\n".join(lines), encoding="utf-8")
            out_model = Path(d) / "model.json"
            code, out = run(["train", "--data", str(rows), "--out", str(out_model), "--json"])
            self.assertEqual(code, 0)
            self.assertTrue(out_model.exists())
            self.assertEqual(json.loads(out)["n_train"], 3)


if __name__ == "__main__":
    unittest.main()
