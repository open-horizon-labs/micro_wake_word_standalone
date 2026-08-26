#pragma once

#include <cstddef>
#include <cstdint>

namespace esphome {
namespace micro_wake_word {

// Bounded-memory CTC forward-sum decoder for the compact Kizz phone model.
//
// The decoder accepts either model logits (step/step_quantized*) or already
// normalized log probabilities (step_log_probs).  Each accepted frame is
// retained in a fixed-size ring buffer so suffix windows can be rescored.
// Scores are length-normalized by phone count, matching the ordered decoder's
// score contract.  A window is eligible only when canonical - best_collision
// >= beta; the eligible window with the greatest canonical score is selected.
// Canonical paths are evaluated first so collision paths can be skipped for
// windows below the immutable deployment threshold. This preserves every
// accept/reject decision while making ordinary non-wake audio much cheaper.
//
// There is no steady-state allocation.  Configuration is copied into bounded
// arrays during setup.  The forward recurrence uses fixed stack scratch sized
// by kMaxPathStates.  log_add_exp is intentionally math-library based for
// portability; an ESP32-S3 build may replace it with a small LUT/piecewise
// approximation if profiling shows libm cost matters.
class KizzForwardSumDecoder final {
 public:
  static constexpr size_t kOutputCount = 20;
  static constexpr size_t kMaxWindowFrames = 54;
  static constexpr size_t kMaxWindowLengths = 7;
  static constexpr size_t kMaxCollisionPaths = 16;
  static constexpr size_t kMaxPathLength = 12;
  static constexpr size_t kMaxPathStates = 2 * kMaxPathLength + 1;

  struct Score {
    int32_t start_frame;
    int32_t end_frame;
    float canonical_fit;
    float collision_fit;
    float collision_margin;
  };

  KizzForwardSumDecoder();

  void reset();
  void set_threshold(float threshold) {
    this->threshold_ = threshold;
    this->current_score_ = this->compute_score_();
  }
  void set_beta(float beta) {
    this->beta_ = beta;
    this->current_score_ = this->compute_score_();
  }
  void set_cooldown_frames(size_t frames) { this->cooldown_frames_ = frames; }

  bool set_canonical_path(const uint8_t *path, size_t length);
  bool set_collision_paths(const uint8_t *paths, const uint8_t *lengths,
                           size_t count);
  bool set_window_lengths(const uint8_t *lengths, size_t count);

  // Logits are converted with log-softmax before entering the decoder.
  bool step(const float logits[kOutputCount]);
  bool step_quantized_uint8(const uint8_t values[kOutputCount], float scale,
                            int32_t zero_point);
  bool step_quantized_int8(const int8_t values[kOutputCount], float scale,
                           int32_t zero_point);

  // Each value must be a finite or -INFINITY normalized log probability.
  bool step_log_probs(const float log_probs[kOutputCount]);

  // Returns the score computed for the most recently appended frame. Scoring
  // every configured suffix/path is intentionally done once per frame; callers
  // such as the UI may read this value without repeating the CTC recurrence.
  Score score() const { return this->current_score_; }
  bool detected() const { return this->last_detection_; }
  size_t buffered_frames() const { return this->frame_count_; }
  int32_t frame_index() const { return this->frame_index_; }
  size_t cooldown_remaining() const { return this->cooldown_remaining_; }
  size_t path_evaluation_count() const {
    return this->path_evaluation_count_;
  }

 private:
  static constexpr uint8_t kDefaultWindowLengths[kMaxWindowLengths] =
      {19, 23, 27, 32, 39, 47, 54};
  static constexpr uint8_t kDefaultCanonical[] = {1, 2, 3, 1, 4,
                                                   5, 6, 7, 8, 9};
  static constexpr uint8_t kDefaultCollisions[][kMaxPathLength] = {
      {1, 2, 10, 3, 1, 4, 5, 6, 7, 8, 9, 0},
      {1, 2, 11, 1, 4, 5, 6, 7, 8, 9, 0, 0},
      {12, 2, 11, 1, 4, 5, 6, 7, 8, 9, 0, 0},
      {13, 2, 3, 1, 4, 5, 6, 7, 8, 9, 0, 0},
      {1, 2, 3, 1, 4, 5, 6, 7, 8, 9, 14, 0},
      {1, 2, 3, 1, 4, 5, 6, 7, 8, 9, 10, 0},
      {1, 2, 3, 15, 16, 6, 7, 8, 9, 0, 0, 0},
      {1, 2, 17, 4, 5, 1, 4, 5, 6, 7, 8, 9},
      {1, 2, 10, 3, 1, 18, 5, 6, 7, 8, 9, 0},
  };
  static constexpr uint8_t kDefaultCollisionLengths[] =
      {11, 10, 10, 10, 11, 11, 9, 12, 11};

  static float log_add_exp_(float left, float right);
  static bool valid_log_prob_(float value);
  void initialize_defaults_();
  bool append_log_probs_(const float log_probs[kOutputCount]);
  Score compute_score_() const;
  float score_path_(size_t length, const uint8_t *path,
                    size_t path_length) const;

  float frames_[kMaxWindowFrames][kOutputCount]{};
  uint8_t canonical_[kMaxPathLength]{};
  uint8_t canonical_length_{0};
  uint8_t collisions_[kMaxCollisionPaths][kMaxPathLength]{};
  uint8_t collision_lengths_[kMaxCollisionPaths]{};
  uint8_t collision_count_{0};
  uint8_t window_lengths_[kMaxWindowLengths]{};
  uint8_t window_length_count_{0};
  size_t frame_count_{0};
  int32_t frame_index_{0};
  float threshold_{0.0f};
  float beta_{0.0f};
  size_t cooldown_frames_{0};
  size_t cooldown_remaining_{0};
  bool last_detection_{false};
  Score current_score_{};
  mutable size_t path_evaluation_count_{0};
};

}  // namespace micro_wake_word
}  // namespace esphome
