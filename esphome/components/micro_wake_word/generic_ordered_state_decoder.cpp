#include "esphome/components/micro_wake_word/generic_ordered_state_decoder.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace esphome {
namespace micro_wake_word {

namespace {
constexpr float kNegativeInfinity = -INFINITY;
}

GenericOrderedStateDecoder::GenericOrderedStateDecoder() {
  this->set_transition_probabilities(0.6f, 0.4f);
  this->reset();
}

void GenericOrderedStateDecoder::reset(int32_t next_frame) {
  this->next_frame_ = next_frame;
  this->cooldown_remaining_ = 0;
  this->detected_ = false;
  this->event_ = {-1, -1, kNegativeInfinity, kNegativeInfinity};
  for (size_t state = 0; state < kOrderedStateCount; ++state) {
    this->scores_[state] = kNegativeInfinity;
    this->starts_[state] = -1;
  }
}

void GenericOrderedStateDecoder::rearm() {
  const int32_t next_frame = this->next_frame_;
  this->reset(next_frame);
}

void GenericOrderedStateDecoder::set_threshold(float threshold) {
  if (std::isfinite(threshold)) this->threshold_ = threshold;
}

void GenericOrderedStateDecoder::set_transition_probabilities(
    float self_loop_probability, float next_state_probability) {
  if (std::isfinite(self_loop_probability) && self_loop_probability > 0.0f &&
      self_loop_probability <= 1.0f)
    this->log_self_ = std::log(self_loop_probability);
  if (std::isfinite(next_state_probability) && next_state_probability > 0.0f &&
      next_state_probability <= 1.0f)
    this->log_next_ = std::log(next_state_probability);
}

float GenericOrderedStateDecoder::log_add_exp_(float left, float right) {
  if (!std::isfinite(left)) return right;
  if (!std::isfinite(right)) return left;
  const float maximum = std::max(left, right);
  return maximum + std::log1p(std::exp(std::min(left, right) - maximum));
}

bool GenericOrderedStateDecoder::step(const float logits[kOutputCount]) {
  return this->append_logits_(logits);
}

bool GenericOrderedStateDecoder::step_quantized_uint8(
    const uint8_t values[kOutputCount], float scale, int32_t zero_point) {
  if (values == nullptr || !std::isfinite(scale) || scale <= 0.0f) return false;
  float logits[kOutputCount];
  for (size_t index = 0; index < kOutputCount; ++index)
    logits[index] = (static_cast<float>(values[index]) - zero_point) * scale;
  return this->append_logits_(logits);
}

bool GenericOrderedStateDecoder::step_quantized_int8(
    const int8_t values[kOutputCount], float scale, int32_t zero_point) {
  if (values == nullptr || !std::isfinite(scale) || scale <= 0.0f) return false;
  float logits[kOutputCount];
  for (size_t index = 0; index < kOutputCount; ++index)
    logits[index] = (static_cast<float>(values[index]) - zero_point) * scale;
  return this->append_logits_(logits);
}

bool GenericOrderedStateDecoder::append_logits_(
    const float logits[kOutputCount]) {
  if (logits == nullptr) return false;
  float maximum = -FLT_MAX;
  for (size_t index = 0; index < kOutputCount; ++index) {
    if (!std::isfinite(logits[index])) return false;
    maximum = std::max(maximum, logits[index]);
  }
  float total = 0.0f;
  for (size_t index = 0; index < kOutputCount; ++index)
    total += std::exp(logits[index] - maximum);
  if (!std::isfinite(total) || total <= 0.0f) return false;
  const float normalizer = maximum + std::log(total);
  float log_probs[kOutputCount];
  for (size_t index = 0; index < kOutputCount; ++index)
    log_probs[index] = logits[index] - normalizer;

  this->detected_ = false;
  const int32_t current_frame = this->next_frame_++;
  if (this->cooldown_remaining_ > 0) {
    --this->cooldown_remaining_;
    for (size_t state = 0; state < kOrderedStateCount; ++state) {
      this->scores_[state] = kNegativeInfinity;
      this->starts_[state] = -1;
    }
    return true;
  }

  const float rejection = log_add_exp_(log_probs[kBackgroundIndex],
                                       log_probs[kSilenceIndex]);
  float following[kOrderedStateCount];
  int32_t following_starts[kOrderedStateCount];
  for (size_t state = 0; state < kOrderedStateCount; ++state) {
    const float emission = log_probs[kFirstOrderedStateIndex + state] - rejection;
    float best = kNegativeInfinity;
    int32_t best_start = -1;
    if (state == 0) {
      best = emission;
      best_start = current_frame;
    }
    if (std::isfinite(this->scores_[state])) {
      const float candidate = this->scores_[state] + this->log_self_ + emission;
      if (candidate > best) {
        best = candidate;
        best_start = this->starts_[state];
      }
    }
    if (state > 0 && std::isfinite(this->scores_[state - 1])) {
      const float candidate =
          this->scores_[state - 1] + this->log_next_ + emission;
      if (candidate > best) {
        best = candidate;
        best_start = this->starts_[state - 1];
      }
    }
    following[state] = best;
    following_starts[state] = best_start;
  }
  for (size_t state = 0; state < kOrderedStateCount; ++state) {
    this->scores_[state] = following[state];
    this->starts_[state] = following_starts[state];
  }

  const float completion = this->completion_score();
  if (completion >= this->threshold_) {
    this->detected_ = true;
    this->event_ = {this->starts_[kOrderedStateCount - 1], current_frame,
                    completion, rejection};
    this->cooldown_remaining_ = this->cooldown_frames_;
    for (size_t state = 0; state < kOrderedStateCount; ++state) {
      this->scores_[state] = kNegativeInfinity;
      this->starts_[state] = -1;
    }
  }
  return true;
}

}  // namespace micro_wake_word
}  // namespace esphome
