import unittest

from linux_game_perf.protondb import (
    ProtonDBClient,
    extract_ram_gb,
    normalize_report,
)

SUMMARY_JSON = (
    '{"bestReportedTier":"platinum","confidence":"strong","score":0.79,'
    '"tier":"gold","total":2115,"trendingTier":"platinum"}'
)


def fake_fetcher(url):
    if url.endswith("/summaries/1245620.json"):
        return 200, SUMMARY_JSON
    if url.endswith("/summaries/999999999.json"):
        return 404, "<html>not found</html>"
    if url.endswith("/counts.json"):
        return 200, '{"reports": 463623, "timestamp": 1796702391}'
    return 404, ""


class TestSummaryClient(unittest.TestCase):
    def setUp(self):
        self.client = ProtonDBClient(fetcher=fake_fetcher)

    def test_get_summary(self):
        s = self.client.get_summary(1245620)
        self.assertIsNotNone(s)
        self.assertEqual(s.tier, "gold")
        self.assertEqual(s.effective_tier, "gold")
        self.assertEqual(s.total, 2115)
        self.assertAlmostEqual(s.score, 0.79)

    def test_summary_404_returns_none_not_crash(self):
        self.assertIsNone(self.client.get_summary(999999999))

    def test_pending_tier_falls_back_to_provisional(self):
        def fetcher(url):
            return 200, '{"tier":"pending","provisionalTier":"silver","score":0.5,"confidence":"inadequate","total":2}'
        s = ProtonDBClient(fetcher=fetcher).get_summary(1)
        self.assertEqual(s.effective_tier, "silver")


class TestNormalizeReport(unittest.TestCase):
    def test_maxp_shape(self):
        raw = {
            "appId": 1245620,
            "rating": "Gold",
            "protonVersion": "GE-Proton8-26",
            "gpuDriver": "nvidia 535.86",
            "os": "Arch Linux",
            "specs": {"cpu": "AMD Ryzen 7 5800X", "gpu": "NVIDIA GeForce RTX 3070", "ram": "32 GB"},
        }
        r = normalize_report(raw)
        self.assertIsNotNone(r)
        self.assertEqual(r.appid, 1245620)
        self.assertEqual(r.rating_tier, "gold")
        self.assertEqual(r.ram_gb, 32.0)
        self.assertEqual(r.proton_version, "GE-Proton8-26")

    def test_vmdb_nested_setup_shape(self):
        raw = {
            "setup": {
                "cpu": "Intel Core i7-12700K",
                "cpu_cores": 12,
                "gpu": "AMD Radeon RX 6800",
                "gpu_driver_version": "mesa 24",
                "ram_gb": 16,
                "proton_version": "Proton 9.0",
                "distro": "ubuntu",
                "kernel": "6.8",
            },
            "rating": "platinum",
        }
        r = normalize_report(raw, default_appid=730)
        self.assertIsNotNone(r)
        self.assertEqual(r.appid, 730)
        self.assertEqual(r.cpu_cores, 12)
        self.assertEqual(r.ram_gb, 16.0)

    def test_report_without_appid_or_rating_is_none(self):
        self.assertIsNone(normalize_report({"foo": "bar"}))

    def test_extract_ram_gb(self):
        self.assertEqual(extract_ram_gb("16 GB"), 16.0)
        self.assertEqual(extract_ram_gb("16384 MB"), 16.0)
        self.assertEqual(extract_ram_gb(8), 8.0)
        self.assertIsNone(extract_ram_gb("unknown"))


if __name__ == "__main__":
    unittest.main()
