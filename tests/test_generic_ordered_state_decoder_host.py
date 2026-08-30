import math
import pathlib
import random
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUTS = 12
ORDERED = 10


def log_add(left, right):
    if not math.isfinite(left):
        return right
    if not math.isfinite(right):
        return left
    maximum = max(left, right)
    return maximum + math.log1p(math.exp(min(left, right) - maximum))


def reference(frames, threshold=math.inf, cooldown=0):
    scores = [-math.inf] * ORDERED
    starts = [-1] * ORDERED
    remaining = 0
    rows = []
    log_self = math.log(0.6)
    log_next = math.log(0.4)
    for frame_index, frame in enumerate(frames):
        maximum = max(frame)
        normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in frame))
        log_probs = [value - normalizer for value in frame]
        rejection = log_add(log_probs[0], log_probs[1])
        detected = False
        event_start = -1
        completion = -math.inf
        if remaining:
            remaining -= 1
            scores = [-math.inf] * ORDERED
            starts = [-1] * ORDERED
        else:
            following = [-math.inf] * ORDERED
            following_starts = [-1] * ORDERED
            for state in range(ORDERED):
                emission = log_probs[state + 2] - rejection
                candidates = []
                if state == 0:
                    candidates.append((emission, frame_index))
                if math.isfinite(scores[state]):
                    candidates.append((scores[state] + log_self + emission, starts[state]))
                if state and math.isfinite(scores[state - 1]):
                    candidates.append((scores[state - 1] + log_next + emission, starts[state - 1]))
                if candidates:
                    following[state], following_starts[state] = max(
                        candidates, key=lambda value: value[0]
                    )
            scores, starts = following, following_starts
            completion = scores[-1]
            if completion >= threshold:
                detected = True
                event_start = starts[-1]
                remaining = cooldown
                scores = [-math.inf] * ORDERED
                starts = [-1] * ORDERED
        rows.append((completion, detected, event_start, frame_index, rejection, remaining))
    return rows


class GenericOrderedStateDecoderHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="generic-ordered-state-")
        build = pathlib.Path(cls.temporary.name)
        harness = build / "harness.cpp"
        harness.write_text(
            r'''
#include "esphome/components/micro_wake_word/generic_ordered_state_decoder.h"
#include <cstdio>
#include <cstdlib>
using esphome::micro_wake_word::GenericOrderedStateDecoder;
int main(int argc, char **argv) {
  GenericOrderedStateDecoder decoder;
  const float threshold = argc > 1 ? std::strtof(argv[1], nullptr) : 1e30f;
  const size_t cooldown = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 0;
  const int mode = argc > 3 ? std::atoi(argv[3]) : 0;
  decoder.set_threshold(threshold);
  decoder.set_cooldown_frames(cooldown);
  float frame[GenericOrderedStateDecoder::kOutputCount];
  unsigned char quantized[GenericOrderedStateDecoder::kOutputCount];
  while (true) {
    for (size_t i = 0; i < GenericOrderedStateDecoder::kOutputCount; ++i)
      if (std::scanf("%f", &frame[i]) != 1) return 0;
    bool accepted = false;
    if (mode == 1) {
      for (size_t i = 0; i < GenericOrderedStateDecoder::kOutputCount; ++i)
        quantized[i] = static_cast<unsigned char>(frame[i]);
      accepted = decoder.step_quantized_uint8(quantized, 0.125f, 127);
    } else {
      accepted = decoder.step(frame);
    }
    if (!accepted) return 2;
    const auto event = decoder.event();
    std::printf("%.9f %d %d %d %.9f %zu\n", decoder.completion_score(),
                decoder.detected(), event.start_frame, event.end_frame,
                event.rejection_score, decoder.cooldown_remaining());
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
                    / "esphome/components/micro_wake_word/generic_ordered_state_decoder.cpp"
                ),
                "-o",
                str(cls.binary),
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_decoder(self, frames, *, threshold=1e30, cooldown=0, mode=0):
        payload = "\n".join(
            " ".join(f"{value:.9g}" for value in frame) for frame in frames
        )
        output = subprocess.check_output(
            [str(self.binary), str(threshold), str(cooldown), str(mode)],
            input=payload.encode(),
        )
        return [line.split() for line in output.decode().splitlines()]

    def test_random_logits_match_reference_recurrence(self):
        rng = random.Random(248)
        frames = [[rng.gauss(0.0, 2.5) for _ in range(OUTPUTS)] for _ in range(90)]
        actual = self.run_decoder(frames)
        expected = reference(frames)
        for fields, wanted in zip(actual, expected):
            completion = float(fields[0])
            if math.isfinite(wanted[0]):
                self.assertAlmostEqual(completion, wanted[0], places=4)
            else:
                self.assertTrue(math.isinf(completion) and completion < 0)
            self.assertEqual(int(fields[1]), int(wanted[1]))

    def test_canonical_path_emits_start_and_end(self):
        frames = []
        for ordered_state in range(ORDERED):
            frame = [-8.0] * OUTPUTS
            frame[ordered_state + 2] = 8.0
            frames.append(frame)
        expected = reference(frames, threshold=0.0)
        actual = self.run_decoder(frames, threshold=0.0)
        self.assertTrue(expected[-1][1])
        self.assertEqual(int(actual[-1][1]), 1)
        self.assertEqual(int(actual[-1][2]), 0)
        self.assertEqual(int(actual[-1][3]), 9)

    def test_reordered_path_does_not_cross_threshold(self):
        frames = []
        for ordered_state in reversed(range(ORDERED)):
            frame = [-8.0] * OUTPUTS
            frame[ordered_state + 2] = 8.0
            frames.append(frame)
        actual = self.run_decoder(frames, threshold=0.0)
        self.assertFalse(any(int(fields[1]) for fields in actual))

    def test_uint8_api_matches_explicit_dequantization(self):
        rng = random.Random(12)
        quantized = [[rng.randrange(0, 256) for _ in range(OUTPUTS)] for _ in range(70)]
        dequantized = [[(value - 127) * 0.125 for value in frame] for frame in quantized]
        actual = self.run_decoder(quantized, mode=1)
        expected = self.run_decoder(dequantized)
        for left, right in zip(actual, expected):
            self.assertEqual(left[1:4], right[1:4])
            left_score, right_score = float(left[0]), float(right[0])
            if math.isfinite(left_score) or math.isfinite(right_score):
                self.assertAlmostEqual(left_score, right_score, places=4)

    def test_detection_resets_path_and_honors_cooldown(self):
        frames = []
        for ordered_state in range(ORDERED):
            frame = [-8.0] * OUTPUTS
            frame[ordered_state + 2] = 8.0
            frames.append(frame)
        for _ in range(3):
            frame = [-8.0] * OUTPUTS
            frame[0] = 8.0
            frames.append(frame)
        for ordered_state in range(ORDERED):
            frame = [-8.0] * OUTPUTS
            frame[ordered_state + 2] = 8.0
            frames.append(frame)
        actual = self.run_decoder(frames, threshold=0.0, cooldown=3)
        detections = [index for index, fields in enumerate(actual) if int(fields[1])]
        self.assertEqual(detections, [9, 22])
        self.assertEqual([int(actual[index][5]) for index in (10, 11, 12)], [2, 1, 0])


if __name__ == "__main__":
    unittest.main()
