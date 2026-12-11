import unittest

from linux_game_perf.hardware import (
    detect_hardware,
    gpu_score_from_name,
    parse_cpuinfo,
    parse_lspci,
    parse_meminfo_mb,
)


class TestParseHelpers(unittest.TestCase):
    def test_parse_lspci_nvidia(self):
        text = "01:00.0 VGA compatible controller: NVIDIA Corporation GA104 [GeForce RTX 3070]"
        model, vendor = parse_lspci(text)
        self.assertIn("RTX 3070", model)
        self.assertEqual(vendor, "nvidia")

    def test_parse_lspci_amd(self):
        model, vendor = parse_lspci("03:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Navi 32 [Radeon RX 7800 XT]")
        self.assertEqual(vendor, "amd")
        self.assertIn("7800", model)

    def test_parse_lspci_none(self):
        model, vendor = parse_lspci("")
        self.assertEqual((model, vendor), ("unknown", "unknown"))

    def test_parse_cpuinfo(self):
        text = "model name\t: AMD Ryzen 7 7800X3D 8-Core Processor\ncpu cores\t: 8\nprocessor\t: 0\nprocessor\t: 1\n"
        model, cores = parse_cpuinfo(text)
        self.assertIn("Ryzen 7 7800X3D", model)
        self.assertEqual(cores, 8)

    def test_parse_meminfo_mb(self):
        self.assertEqual(parse_meminfo_mb("MemTotal:       16384000 kB\n"), 16384000)

    def test_gpu_score_ordering(self):
        self.assertGreater(gpu_score_from_name("NVIDIA GeForce RTX 4070"), gpu_score_from_name("NVIDIA GeForce GT 1030"))
        self.assertGreater(gpu_score_from_name("NVIDIA GeForce GT 1030"), gpu_score_from_name("Intel UHD Graphics 630"))
        self.assertGreater(gpu_score_from_name("AMD Radeon RX 7800 XT"), gpu_score_from_name("Intel UHD Graphics"))


class TestDetectHardware(unittest.TestCase):
    def test_detect_on_linux(self):
        hw = detect_hardware()
        self.assertGreaterEqual(hw.cpu_cores, 1)
        self.assertGreater(hw.ram_gb, 0)
        self.assertTrue(hw.kernel)
        self.assertGreaterEqual(hw.gpu_score(), 0.0)
        self.assertLessEqual(hw.gpu_score(), 1.0)


if __name__ == "__main__":
    unittest.main()
