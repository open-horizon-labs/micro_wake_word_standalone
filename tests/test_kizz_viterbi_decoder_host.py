import math
import pathlib
import random
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
TOKENS = 20
BLANK = 0
CANONICAL = (1, 2, 3, 1, 4, 5, 6, 7, 8, 9)
COLLISIONS = (
    (1, 2, 10, 3, 1, 4, 5, 6, 7, 8, 9),
    (1, 2, 11, 1, 4, 5, 6, 7, 8, 9),
    (12, 2, 11, 1, 4, 5, 6, 7, 8, 9),
    (13, 2, 3, 1, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 1, 4, 5, 6, 7, 8, 9, 14),
    (1, 2, 3, 1, 4, 5, 6, 7, 8, 9, 10),
    (1, 2, 3, 15, 16, 6, 7, 8, 9),
    (1, 2, 17, 4, 5, 1, 4, 5, 6, 7, 8, 9),
    (1, 2, 10, 3, 1, 18, 5, 6, 7, 8, 9),
)
WINDOWS = (19, 23, 27, 32, 39, 47, 54)


def log_softmax(frame):
    maximum = max(frame)
    normalizer = math.log(sum(math.exp(value - maximum) for value in frame))
    return [value - maximum - normalizer for value in frame]


def path_score(frames, path):
    expanded = [BLANK]
    for token in path:
        expanded.extend((token, BLANK))
    scores = [-math.inf] * len(expanded)
    scores[0] = frames[0][BLANK]
    scores[1] = frames[0][expanded[1]]
    for frame in frames[1:]:
        following = [-math.inf] * len(expanded)
        for state, token in enumerate(expanded):
            best = scores[state]
            if state:
                best = max(best, scores[state - 1])
            if state > 1 and token != BLANK and token != expanded[state - 2]:
                best = max(best, scores[state - 2])
            following[state] = best + frame[token]
        scores = following
    return max(scores[-1], scores[-2]) / len(path)


def reference_score(history, beta=-100.0):
    normalized = [log_softmax(frame) for frame in history]
    best = (0, len(history), -math.inf, -math.inf, -math.inf)
    for requested in WINDOWS:
        length = min(requested, len(normalized))
        frames = normalized[-length:]
        canonical = path_score(frames, CANONICAL)
        collision = max(path_score(frames, path) for path in COLLISIONS)
        if math.isfinite(canonical) and math.isfinite(collision):
            margin = canonical - collision
        elif math.isfinite(canonical):
            margin = math.inf
        else:
            margin = -math.inf
        candidate = (len(history) - length, len(history), canonical, collision, margin)
        if margin >= beta and (canonical, margin) > (best[2], best[4]):
            best = candidate
    return best


class KizzViterbiDecoderHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="kizz-viterbi-")
        build = pathlib.Path(cls.temporary.name)
        harness = build / "harness.cpp"
        harness.write_text(
            r'''
#include "esphome/components/micro_wake_word/kizz_viterbi_decoder.h"
#include <cstdio>
#include <cstdlib>
using esphome::micro_wake_word::KizzViterbiDecoder;
int main(int argc, char **argv) {
  KizzViterbiDecoder decoder;
  decoder.set_beta(argc > 1 ? std::strtof(argv[1], nullptr) : -100.0f);
  decoder.set_threshold(argc > 2 ? std::strtof(argv[2], nullptr) : 0.0f);
  float frame[KizzViterbiDecoder::kOutputCount];
  while (true) {
    for (size_t i = 0; i < KizzViterbiDecoder::kOutputCount; ++i)
      if (std::scanf("%f", &frame[i]) != 1) return 0;
    if (!decoder.step(frame)) return 2;
    const auto score = decoder.score();
    std::printf("%d %d %.9f %.9f %.9f %d %zu\n", score.start_frame,
                score.end_frame, score.canonical_fit, score.collision_fit,
                score.collision_margin, decoder.detected(),
                decoder.buffered_frames());
  }
}
'''
        )
        cls.binary = build / "decoder-test"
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
                str(
                    ROOT
                    / "esphome/components/micro_wake_word/kizz_viterbi_decoder.cpp"
                ),
                "-o",
                str(cls.binary),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_decoder(self, frames, *, beta=-100.0, threshold=0.0):
        payload = "\n".join(" ".join(f"{value:.9g}" for value in frame) for frame in frames)
        output = subprocess.check_output(
            [str(self.binary), str(beta), str(threshold)], input=payload.encode()
        )
        return [line.split() for line in output.decode().splitlines()]

    def test_randomized_scores_match_reference_with_bounded_memory(self):
        rng = random.Random(1234)
        frames = [[rng.gauss(0.0, 1.0) for _ in range(TOKENS)] for _ in range(80)]
        actual = self.run_decoder(frames)
        history = []
        for frame, fields in zip(frames, actual):
            history.append(frame)
            expected = reference_score(history)
            self.assertEqual(int(fields[0]), expected[0])
            self.assertEqual(int(fields[1]), expected[1])
            for value, wanted in zip(map(float, fields[2:5]), expected[2:]):
                if math.isfinite(wanted):
                    self.assertAlmostEqual(value, wanted, places=5)
                else:
                    self.assertTrue(math.isinf(value) and value < 0)
            self.assertLessEqual(int(fields[6]), max(WINDOWS))

    def test_collision_path_is_rejected_by_zero_margin(self):
        frames = []
        for token in COLLISIONS[0]:
            frame = [-8.0] * TOKENS
            frame[token] = 8.0
            frames.append(frame)
        fields = self.run_decoder(frames, beta=0.0, threshold=-100.0)[-1]
        self.assertLess(float(fields[4]), 0.0)
        self.assertEqual(int(fields[5]), 0)


if __name__ == "__main__":
    unittest.main()
