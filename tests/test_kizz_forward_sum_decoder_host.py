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


def log_add(left, right):
    if not math.isfinite(left):
        return right
    if not math.isfinite(right):
        return left
    maximum = max(left, right)
    return maximum + math.log1p(math.exp(min(left, right) - maximum))


def log_softmax(frame):
    maximum = max(frame)
    normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in frame))
    return [value - normalizer for value in frame]


def path_score(frames, path):
    expanded = [BLANK]
    for token in path:
        expanded.extend((token, BLANK))
    states = [-math.inf] * len(expanded)
    states[0] = frames[0][BLANK]
    states[1] = frames[0][expanded[1]]
    for frame in frames[1:]:
        following = [-math.inf] * len(expanded)
        for state, token in enumerate(expanded):
            incoming = states[state]
            if state:
                incoming = log_add(incoming, states[state - 1])
            if state > 1 and token != BLANK and token != expanded[state - 2]:
                incoming = log_add(incoming, states[state - 2])
            following[state] = incoming + frame[token]
        states = following
    return log_add(states[-1], states[-2]) / len(path)


def reference_score(history, beta=-100.0):
    normalized = [log_softmax(frame) for frame in history]
    best = (0, len(history), -math.inf, -math.inf, -math.inf)
    for requested in WINDOWS:
        length = min(requested, len(normalized))
        frames = normalized[-length:]
        canonical = path_score(frames, CANONICAL)
        collision = max(path_score(frames, path) for path in COLLISIONS)
        margin = canonical - collision
        candidate = (len(history) - length, len(history), canonical, collision, margin)
        if margin >= beta and (canonical, margin) > (best[2], best[4]):
            best = candidate
    return best


class KizzForwardSumDecoderHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="kizz-forward-sum-")
        build = pathlib.Path(cls.temporary.name)
        harness = build / "harness.cpp"
        harness.write_text(
            r'''
#include "esphome/components/micro_wake_word/kizz_forward_sum_decoder.h"
#include <cstdio>
#include <cstdlib>
using esphome::micro_wake_word::KizzForwardSumDecoder;
int main(int argc, char **argv) {
  KizzForwardSumDecoder decoder;
  const float beta = argc > 1 ? std::strtof(argv[1], nullptr) : -100.0f;
  const float threshold = argc > 2 ? std::strtof(argv[2], nullptr) : 0.0f;
  const size_t cooldown = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 0;
  const int mode = argc > 4 ? std::atoi(argv[4]) : 0;
  decoder.set_beta(beta);
  decoder.set_threshold(threshold);
  decoder.set_cooldown_frames(cooldown);
  if (argc > 5) {
    const uint8_t canonical[] = {1, 2};
    const uint8_t collisions[KizzForwardSumDecoder::kMaxPathLength] = {1, 3};
    const uint8_t collision_lengths[] = {2};
    const uint8_t windows[] = {3};
    if (!decoder.set_canonical_path(canonical, 2) ||
        !decoder.set_collision_paths(collisions, collision_lengths, 1) ||
        !decoder.set_window_lengths(windows, 1)) return 3;
  }
  if (argc > 6) decoder.reset();
  float frame[KizzForwardSumDecoder::kOutputCount];
  unsigned char quantized[KizzForwardSumDecoder::kOutputCount];
  while (true) {
    for (size_t i = 0; i < KizzForwardSumDecoder::kOutputCount; ++i)
      if (std::scanf("%f", &frame[i]) != 1) return 0;
    bool accepted = false;
    if (mode == 1) accepted = decoder.step_log_probs(frame);
    else if (mode == 2) {
      for (size_t i = 0; i < KizzForwardSumDecoder::kOutputCount; ++i)
        quantized[i] = static_cast<unsigned char>(frame[i]);
      accepted = decoder.step_quantized_uint8(quantized, 0.25f, 128);
    } else accepted = decoder.step(frame);
    if (!accepted) return 2;
    const auto score = decoder.score();
    std::printf("%d %d %.9f %.9f %.9f %d %zu %zu\n", score.start_frame,
                score.end_frame, score.canonical_fit, score.collision_fit,
                score.collision_margin, decoder.detected(),
                decoder.cooldown_remaining(),
                decoder.path_evaluation_count());
  }
}
'''
        )
        cls.binary = build / "decoder-test"
        subprocess.run(
            [
                "c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
                "-I", str(ROOT / "include"), str(harness),
                str(ROOT / "esphome/components/micro_wake_word/kizz_forward_sum_decoder.cpp"),
                "-o", str(cls.binary),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_decoder(self, frames, *, beta=-100.0, threshold=-100.0, cooldown=0, mode=0, custom=False, reset=False):
        payload = "\n".join(" ".join(f"{value:.9g}" for value in frame) for frame in frames)
        output = subprocess.check_output(
            [str(self.binary), str(beta), str(threshold), str(cooldown), str(mode)]
            + (["custom"] if custom else [])
            + (["reset"] if reset else []),
            input=payload.encode(),
        )
        return [line.split() for line in output.decode().splitlines()]

    def assert_score_matches(self, actual, expected):
        self.assertEqual(int(actual[0]), expected[0])
        self.assertEqual(int(actual[1]), expected[1])
        for value, wanted in zip(map(float, actual[2:5]), expected[2:]):
            if math.isfinite(wanted):
                self.assertAlmostEqual(value, wanted, places=5)
            else:
                self.assertTrue(math.isinf(value) and value < 0)

    def test_random_logits_match_forward_sum_reference_and_ring_bound(self):
        rng = random.Random(8128)
        frames = [[rng.gauss(0.0, 4.0) for _ in range(TOKENS)] for _ in range(80)]
        actual = self.run_decoder(frames)
        history = []
        for frame, fields in zip(frames, actual):
            history.append(frame)
            self.assert_score_matches(fields, reference_score(history))
            self.assertLessEqual(int(fields[1]) - int(fields[0]), max(WINDOWS))

    def test_normalized_log_probs_have_same_result_as_logits(self):
        rng = random.Random(91)
        frames = [[rng.uniform(-3.0, 3.0) for _ in range(TOKENS)] for _ in range(60)]
        logits = self.run_decoder(frames)
        normalized = [log_softmax(frame) for frame in frames]
        log_probs = self.run_decoder(normalized, mode=1)
        for left, right in zip(logits, log_probs):
            self.assertEqual(left[:2], right[:2])
            for a, b in zip(left[2:5], right[2:5]):
                self.assertAlmostEqual(float(a), float(b), places=5)

    def test_uint8_quantized_api_matches_dequantized_logits(self):
        rng = random.Random(7)
        quantized = [[rng.randrange(0, 256) for _ in range(TOKENS)] for _ in range(60)]
        dequantized = [[(value - 128) * 0.25 for value in frame] for frame in quantized]
        actual = self.run_decoder(quantized, mode=2)
        expected = self.run_decoder(dequantized)
        for left, right in zip(actual, expected):
            self.assertEqual(left[:2], right[:2])
            for a, b in zip(left[2:5], right[2:5]):
                self.assertAlmostEqual(float(a), float(b), places=5)

    def test_collision_margin_filters_window_before_selection(self):
        frames = []
        for token in COLLISIONS[0]:
            frame = [-8.0] * TOKENS
            frame[token] = 8.0
            frames.append(frame)
        fields = self.run_decoder(frames, beta=0.0, threshold=-100.0)[-1]
        self.assertEqual(int(fields[0]), 0)
        self.assertEqual(int(fields[5]), 0)

    def test_below_threshold_audio_skips_collision_paths_without_changing_decision(self):
        rng = random.Random(238)
        frames = [[rng.gauss(0.0, 1.0) for _ in range(TOKENS)] for _ in range(80)]
        threshold = -2.0
        actual = self.run_decoder(frames, beta=0.0, threshold=threshold)
        history = []
        for frame, fields in zip(frames, actual):
            history.append(frame)
            expected = reference_score(history, beta=0.0)
            expected_detection = int(
                math.isfinite(expected[2]) and expected[2] >= threshold
            )
            self.assertEqual(int(fields[5]), expected_detection)
        self.assertEqual(int(actual[-1][5]), 0)
        self.assertLessEqual(int(actual[-1][7]), len(WINDOWS))

    def test_threshold_candidate_still_evaluates_collision_paths(self):
        frames = []
        for token in CANONICAL:
            frame = [-8.0] * TOKENS
            frame[token] = 8.0
            frames.append(frame)
        fields = self.run_decoder(
            frames, beta=0.0, threshold=-100.0
        )[-1]
        self.assertEqual(int(fields[5]), 1)
        self.assertGreater(int(fields[7]), 1)

    def test_cooldown_is_deterministic_and_reset_is_reproducible(self):
        frames = []
        for token in CANONICAL:
            frame = [-8.0] * TOKENS
            frame[token] = 8.0
            frames.append(frame)
        fields = self.run_decoder(frames, beta=-100.0, threshold=-100.0, cooldown=3)
        detections = [int(row[5]) for row in fields]
        self.assertEqual(detections[-1], 1)
        self.assertEqual(int(fields[-1][6]), 3)
        self.assertEqual([int(row[6]) for row in fields[-1:]], [3])

    def test_paths_and_windows_are_configurable(self):
        frames = []
        for token in (1, 2, 1):
            frame = [-7.0] * TOKENS
            frame[token] = 7.0
            frames.append(frame)
        actual = self.run_decoder(frames, custom=True)
        normalized = [log_softmax(frame) for frame in frames]
        canonical = path_score(normalized, (1, 2))
        collision = path_score(normalized, (1, 3))
        self.assertEqual(int(actual[-1][0]), 0)
        self.assertEqual(int(actual[-1][1]), 3)
        self.assertAlmostEqual(float(actual[-1][2]), canonical, places=5)
        self.assertAlmostEqual(float(actual[-1][3]), collision, places=5)

    def test_custom_configuration_survives_reset(self):
        frames = []
        for token in (1, 2, 1):
            frame = [-7.0] * TOKENS
            frame[token] = 7.0
            frames.append(frame)
        before = self.run_decoder(frames, beta=0.0, threshold=-100.0,
                                  custom=True)
        after = self.run_decoder(frames, beta=0.0, threshold=-100.0,
                                 custom=True, reset=True)
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
