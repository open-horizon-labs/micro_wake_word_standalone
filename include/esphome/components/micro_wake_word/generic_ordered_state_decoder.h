#pragma once

#include <cstddef>
#include <cstdint>

namespace esphome {
namespace micro_wake_word {

// Allocation-free streaming Viterbi decoder for a model whose first two
// outputs are background/silence and whose remaining outputs are the ordered
// wake-phrase states. The recurrence intentionally matches
// microwakeword.ordered_state.OrderedStateDecoder.
class GenericOrderedStateDecoder final {
 public:
  static constexpr size_t kOutputCount = 12;
  static constexpr size_t kOrderedStateCount = kOutputCount - 2;
  static constexpr size_t kBackgroundIndex = 0;
  static constexpr size_t kSilenceIndex = 1;
  static constexpr size_t kFirstOrderedStateIndex = 2;

  struct Event {
    int32_t start_frame;
    int32_t end_frame;
    float score;
    float rejection_score;
  };

  GenericOrderedStateDecoder();

  void reset(int32_t next_frame = 0);
  void rearm();
  void set_threshold(float threshold);
  void set_transition_probabilities(float self_loop_probability,
                                    float next_state_probability);
  void set_cooldown_frames(size_t frames) { this->cooldown_frames_ = frames; }

  bool step(const float logits[kOutputCount]);
  bool step_quantized_uint8(const uint8_t values[kOutputCount], float scale,
                            int32_t zero_point);
  bool step_quantized_int8(const int8_t values[kOutputCount], float scale,
                           int32_t zero_point);

  bool detected() const { return this->detected_; }
  Event event() const { return this->event_; }
  float completion_score() const { return this->scores_[kOrderedStateCount - 1]; }
  int32_t next_frame_index() const { return this->next_frame_; }
  size_t cooldown_remaining() const { return this->cooldown_remaining_; }

 private:
  static float log_add_exp_(float left, float right);
  bool append_logits_(const float logits[kOutputCount]);

  float scores_[kOrderedStateCount]{};
  int32_t starts_[kOrderedStateCount]{};
  float log_self_{0.0f};
  float log_next_{0.0f};
  float threshold_{0.0f};
  size_t cooldown_frames_{0};
  size_t cooldown_remaining_{0};
  int32_t next_frame_{0};
  bool detected_{false};
  Event event_{};
};

}  // namespace micro_wake_word
}  // namespace esphome
