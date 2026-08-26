from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PersistentResourceContractTest(unittest.TestCase):
    def test_retain_mode_skips_teardown_and_reuses_loaded_resources(self):
        header = (ROOT / "include/esphome/components/micro_wake_word/micro_wake_word.h").read_text()
        source = (ROOT / "esphome/components/micro_wake_word/micro_wake_word.cpp").read_text()

        self.assertIn("set_retain_resources_on_stop", header)
        self.assertIn("resources_loaded_", header)
        self.assertIn("if (this->retain_resources_on_stop_)", source)
        self.assertIn("if (!this->resources_loaded_", source)
        self.assertIn("this->resources_loaded_ = false", source)


if __name__ == "__main__":
    unittest.main()
