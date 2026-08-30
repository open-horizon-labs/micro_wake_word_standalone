#pragma once

#include <cstddef>
#include <cstdint>

namespace esphome {
namespace micro_wake_word {

// Compact phoneme contract for "Kizz Control":
// [blank, k, ɪ, z, ə, n, t, ɹ, oʊ, l, d, s, ð, h, ɚ, p, ɐ, tʃ, æ, OTHER].
// The model emits one frame of these 20 logits every 30 ms. The decoder keeps
// only the longest qualified suffix and performs no allocation while scoring.
class KizzViterbiDecoder final {
 public:
  static constexpr size_t kOutputCount = 20;
  static constexpr size_t kMaxWindowFrames = 54;
  static constexpr size_t kMaxWindowLengths = 7;
  static constexpr size_t kMaxPathStates = 25;

  struct Score {
    int32_t start_frame;
    int32_t end_frame;
    float canonical_fit;
    float collision_fit;
    float collision_margin;
  };

  KizzViterbiDecoder();

  void reset();
  void set_threshold(float threshold) { this->threshold_ = threshold; }
  void set_beta(float beta) { this->beta_ = beta; }
  bool set_window_lengths(const uint8_t *lengths, size_t count);

  bool step(const float logits[kOutputCount]);
  bool step_quantized(const uint8_t values[kOutputCount], float scale,
                      int32_t zero_point);

  Score score() const;
  bool detected() const { return this->last_detection_; }
  size_t buffered_frames() const { return this->frame_count_; }
  int32_t frame_index() const { return this->frame_index_; }

 private:
  static constexpr uint8_t kDefaultWindowLengths[kMaxWindowLengths] =
      {19, 23, 27, 32, 39, 47, 54};

  float score_path_(size_t length, const uint8_t *path, size_t path_length,
                    int32_t *start_frame) const;
  Score score_window_(size_t length, int32_t start_frame) const;
  static float log_softmax_(const float *logits, size_t index,
                            float maximum, float log_normalizer);

  float frames_[kMaxWindowFrames][kOutputCount]{};
  uint8_t window_lengths_[kMaxWindowLengths]{};
  uint8_t window_length_count_{kMaxWindowLengths};
  size_t frame_count_{0};
  int32_t frame_index_{0};
  float threshold_{0.0f};
  float beta_{0.0f};
  bool last_detection_{false};
};

}  // namespace micro_wake_word
}  // namespace esphome
