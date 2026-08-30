import pathlib
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class OrderedStateStreamPrimerHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="ordered-primer-")
        build = pathlib.Path(cls.temporary.name)
        harness = build / "primer-test.cpp"
        harness.write_text(
            r'''
#include "esphome/components/micro_wake_word/ordered_state_stream_primer.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
using esphome::micro_wake_word::OrderedStateStreamPrimer;

int main(int argc, char **argv) {
  const size_t offset = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 2;
  const int8_t zero = -7;
  OrderedStateStreamPrimer primer(offset);
  int8_t feature[OrderedStateStreamPrimer::kFeatureSize];
  int8_t chunk[OrderedStateStreamPrimer::kStride]
              [OrderedStateStreamPrimer::kFeatureSize];
  for (int frame = 0; frame < 5; ++frame) {
    std::memset(feature, frame + 1, sizeof(feature));
    const bool emitted = primer.capture(feature, chunk, zero);
    std::printf("%d %zu %d", emitted, primer.captured_frames(), primer.primed());
    if (emitted) {
      for (size_t row = 0; row < OrderedStateStreamPrimer::kStride; ++row)
        std::printf(" %d", static_cast<int>(chunk[row][0]));
    }
    std::printf("\n");
  }
  primer.reset();
  std::printf("reset %zu %d\n", primer.captured_frames(), primer.primed());
}
'''
        )
        cls.binary = build / "primer-test"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-pedantic",
                "-I",
                str(ROOT / "include"),
                str(harness),
                "-o",
                str(cls.binary),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_primer(self, offset=2):
        return subprocess.check_output([str(self.binary), str(offset)], text=True).splitlines()

    def test_two_frame_primer_ignores_prefix_until_complete(self):
        lines = self.run_primer()
        self.assertEqual(lines[0], "0 1 0")
        # The first invocation is [quantized zero, observed frame 0, frame 1].
        self.assertEqual(lines[1], "1 2 1 -7 1 2")
        # Once primed, later features cannot create another primer invocation.
        self.assertEqual(lines[2], "0 2 1")
        self.assertEqual(lines[3], "0 2 1")

    def test_reset_restarts_capture_deterministically(self):
        lines = self.run_primer()
        self.assertEqual(lines[-1], "reset 0 0")

    def test_configurable_one_frame_offset(self):
        lines = self.run_primer(offset=1)
        self.assertEqual(lines[0], "1 1 1 -7 -7 1")


if __name__ == "__main__":
    unittest.main()
