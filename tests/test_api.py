import unittest

try:
    from fastapi.testclient import TestClient
    from linux_game_perf.api import create_app
    HAS_FASTAPI = True
except Exception:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "fastapi não instalado (pip install '.[api]')")
class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app())

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_predict_with_explicit_hardware_and_summary(self):
        r = self.client.post("/predict", json={
            "hardware": {"cpu_cores": 8, "ram_gb": 32, "gpu_model": "NVIDIA GeForce RTX 4070", "gpu_vendor": "nvidia"},
            "summary": {"tier": "gold", "score": 0.8, "confidence": "strong", "total": 100},
            "appid": 730,
            "name": "CS2",
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("prediction", body)
        self.assertIn("recommendation", body)


if __name__ == "__main__":
    unittest.main()
