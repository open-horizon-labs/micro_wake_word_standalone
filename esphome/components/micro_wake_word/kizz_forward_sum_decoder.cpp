#include "esphome/components/micro_wake_word/kizz_forward_sum_decoder.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace esphome {
namespace micro_wake_word {

namespace {
constexpr float kNegativeInfinity = -INFINITY;
constexpr uint8_t kBlank = 0;
}  // namespace

constexpr uint8_t KizzForwardSumDecoder::kDefaultWindowLengths[];
constexpr uint8_t KizzForwardSumDecoder::kDefaultCanonical[];
constexpr uint8_t KizzForwardSumDecoder::kDefaultCollisions[][kMaxPathLength];
constexpr uint8_t KizzForwardSumDecoder::kDefaultCollisionLengths[];

KizzForwardSumDecoder::KizzForwardSumDecoder() {
  this->initialize_defaults_();
  this->reset();
}

void KizzForwardSumDecoder::initialize_defaults_() {
  this->canonical_length_ = sizeof(kDefaultCanonical);
  for (size_t i = 0; i < this->canonical_length_; ++i)
    this->canonical_[i] = kDefaultCanonical[i];
  this->collision_count_ = sizeof(kDefaultCollisionLengths);
  for (size_t i = 0; i < this->collision_count_; ++i) {
    this->collision_lengths_[i] = kDefaultCollisionLengths[i];
    for (size_t j = 0; j < this->collision_lengths_[i]; ++j)
      this->collisions_[i][j] = kDefaultCollisions[i][j];
  }
  this->window_length_count_ = kMaxWindowLengths;
  for (size_t i = 0; i < kMaxWindowLengths; ++i)
    this->window_lengths_[i] = kDefaultWindowLengths[i];
}

void KizzForwardSumDecoder::reset() {
  this->frame_count_ = 0;
  this->frame_index_ = 0;
  this->cooldown_remaining_ = 0;
  this->last_detection_ = false;
  this->current_score_ = {0, 0, kNegativeInfinity, kNegativeInfinity,
                          kNegativeInfinity};
  this->path_evaluation_count_ = 0;
  for (size_t frame = 0; frame < kMaxWindowFrames; ++frame)
    for (size_t token = 0; token < kOutputCount; ++token)
      this->frames_[frame][token] = kNegativeInfinity;
}

bool KizzForwardSumDecoder::set_canonical_path(const uint8_t *path,
                                               size_t length) {
  if (path == nullptr || length == 0 || length > kMaxPathLength) return false;
  for (size_t i = 0; i < length; ++i)
    if (path[i] >= kOutputCount || path[i] == kBlank) return false;
  this->canonical_length_ = static_cast<uint8_t>(length);
  for (size_t i = 0; i < length; ++i) this->canonical_[i] = path[i];
  this->current_score_ = this->compute_score_();
  return true;
}

bool KizzForwardSumDecoder::set_collision_paths(const uint8_t *paths,
                                                const uint8_t *lengths,
                                                size_t count) {
  if (paths == nullptr || lengths == nullptr || count == 0 ||
      count > kMaxCollisionPaths)
    return false;
  for (size_t i = 0; i < count; ++i) {
    if (lengths[i] == 0 || lengths[i] > kMaxPathLength) return false;
    for (size_t j = 0; j < lengths[i]; ++j)
      if (paths[i * kMaxPathLength + j] >= kOutputCount ||
          paths[i * kMaxPathLength + j] == kBlank)
        return false;
  }
  this->collision_count_ = static_cast<uint8_t>(count);
  for (size_t i = 0; i < count; ++i) {
    this->collision_lengths_[i] = lengths[i];
    for (size_t j = 0; j < lengths[i]; ++j)
      this->collisions_[i][j] = paths[i * kMaxPathLength + j];
  }
  this->current_score_ = this->compute_score_();
  return true;
}

bool KizzForwardSumDecoder::set_window_lengths(const uint8_t *lengths,
                                               size_t count) {
  if (lengths == nullptr || count == 0 || count > kMaxWindowLengths) return false;
  for (size_t i = 0; i < count; ++i)
    if (lengths[i] == 0 || lengths[i] > kMaxWindowFrames) return false;
  this->window_length_count_ = static_cast<uint8_t>(count);
  for (size_t i = 0; i < count; ++i) this->window_lengths_[i] = lengths[i];
  this->current_score_ = this->compute_score_();
  return true;
}

float KizzForwardSumDecoder::log_add_exp_(float left, float right) {
  if (!std::isfinite(left)) return right;
  if (!std::isfinite(right)) return left;
  const float maximum = std::max(left, right);
  return maximum + std::log1p(std::exp(std::min(left, right) - maximum));
}

bool KizzForwardSumDecoder::valid_log_prob_(float value) {
  return std::isfinite(value) || value == kNegativeInfinity;
}

bool KizzForwardSumDecoder::step(const float logits[kOutputCount]) {
  if (logits == nullptr) return false;
  float maximum = -FLT_MAX;
  for (size_t i = 0; i < kOutputCount; ++i) {
    if (!std::isfinite(logits[i])) return false;
    maximum = std::max(maximum, logits[i]);
  }
  float total = 0.0f;
  for (size_t i = 0; i < kOutputCount; ++i)
    total += std::exp(logits[i] - maximum);
  if (!std::isfinite(total) || total <= 0.0f) return false;
  const float normalizer = maximum + std::log(total);
  float log_probs[kOutputCount];
  for (size_t i = 0; i < kOutputCount; ++i)
    log_probs[i] = logits[i] - normalizer;
  return this->append_log_probs_(log_probs);
}

bool KizzForwardSumDecoder::step_quantized_uint8(
    const uint8_t values[kOutputCount], float scale, int32_t zero_point) {
  if (values == nullptr || !std::isfinite(scale) || scale <= 0.0f) return false;
  float logits[kOutputCount];
  for (size_t i = 0; i < kOutputCount; ++i)
    logits[i] = (static_cast<float>(values[i]) - zero_point) * scale;
  return this->step(logits);
}

bool KizzForwardSumDecoder::step_quantized_int8(
    const int8_t values[kOutputCount], float scale, int32_t zero_point) {
  if (values == nullptr || !std::isfinite(scale) || scale <= 0.0f) return false;
  float logits[kOutputCount];
  for (size_t i = 0; i < kOutputCount; ++i)
    logits[i] = (static_cast<float>(values[i]) - zero_point) * scale;
  return this->step(logits);
}

bool KizzForwardSumDecoder::step_log_probs(
    const float log_probs[kOutputCount]) {
  return this->append_log_probs_(log_probs);
}

bool KizzForwardSumDecoder::append_log_probs_(
    const float log_probs[kOutputCount]) {
  if (log_probs == nullptr) return false;
  for (size_t i = 0; i < kOutputCount; ++i)
    if (!valid_log_prob_(log_probs[i])) return false;
  const size_t slot = this->frame_index_ % kMaxWindowFrames;
  for (size_t i = 0; i < kOutputCount; ++i) this->frames_[slot][i] = log_probs[i];
  if (this->frame_count_ < kMaxWindowFrames) ++this->frame_count_;
  ++this->frame_index_;
  this->last_detection_ = false;
  this->current_score_ = this->compute_score_();
  if (this->cooldown_remaining_ > 0) {
    --this->cooldown_remaining_;
    return true;
  }
  if (std::isfinite(this->current_score_.canonical_fit) &&
      this->current_score_.canonical_fit >= this->threshold_ &&
      this->current_score_.collision_margin >= this->beta_) {
    this->last_detection_ = true;
    this->cooldown_remaining_ = this->cooldown_frames_;
  }
  return true;
}

float KizzForwardSumDecoder::score_path_(size_t length, const uint8_t *path,
                                         size_t path_length) const {
  ++this->path_evaluation_count_;
  uint8_t expanded[kMaxPathStates]{};
  size_t state_count = 1;
  expanded[0] = kBlank;
  for (size_t i = 0; i < path_length; ++i) {
    expanded[state_count++] = path[i];
    expanded[state_count++] = kBlank;
  }
  float states[kMaxPathStates];
  float next[kMaxPathStates];
  for (size_t state = 0; state < state_count; ++state)
    states[state] = kNegativeInfinity;
  const int32_t start = this->frame_index_ - static_cast<int32_t>(length);
  auto frame_at = [this, start](size_t offset, size_t token) {
    const int32_t absolute = start + static_cast<int32_t>(offset);
    return this->frames_[static_cast<size_t>(absolute) % kMaxWindowFrames][token];
  };
  states[0] = frame_at(0, expanded[0]);
  states[1] = frame_at(0, expanded[1]);
  for (size_t offset = 1; offset < length; ++offset) {
    for (size_t state = 0; state < state_count; ++state) {
      float incoming = states[state];
      if (state > 0) incoming = log_add_exp_(incoming, states[state - 1]);
      if (state > 1 && expanded[state] != kBlank &&
          expanded[state] != expanded[state - 2])
        incoming = log_add_exp_(incoming, states[state - 2]);
      next[state] = incoming + frame_at(offset, expanded[state]);
    }
    for (size_t state = 0; state < state_count; ++state) states[state] = next[state];
  }
  return log_add_exp_(states[state_count - 1], states[state_count - 2]) /
         static_cast<float>(path_length);
}

KizzForwardSumDecoder::Score KizzForwardSumDecoder::compute_score_() const {
  this->path_evaluation_count_ = 0;
  Score raw_best{0, this->frame_index_, kNegativeInfinity, kNegativeInfinity,
                 kNegativeInfinity};
  if (this->frame_count_ == 0) return raw_best;

  Score candidates[kMaxWindowLengths]{};
  size_t candidate_count = 0;
  for (size_t i = 0; i < this->window_length_count_; ++i) {
    const size_t length =
        std::min(static_cast<size_t>(this->window_lengths_[i]), this->frame_count_);
    bool duplicate = false;
    for (size_t prior = 0; prior < candidate_count; ++prior) {
      if (static_cast<size_t>(candidates[prior].end_frame -
                              candidates[prior].start_frame) == length) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) continue;

    Score candidate{this->frame_index_ - static_cast<int32_t>(length),
                    this->frame_index_, kNegativeInfinity, kNegativeInfinity,
                    kNegativeInfinity};
    candidate.canonical_fit =
        score_path_(length, this->canonical_, this->canonical_length_);
    candidates[candidate_count++] = candidate;
    if (candidate.canonical_fit > raw_best.canonical_fit)
      raw_best = candidate;
  }

  // Collision scores cannot rescue a canonical score below threshold, so the
  // exact detector decision is already known. raw_best remains useful for
  // below-threshold UI/diagnostic telemetry.
  if (raw_best.canonical_fit < this->threshold_) return raw_best;

  bool evaluated[kMaxWindowLengths]{};
  Score best_eligible{0, this->frame_index_, kNegativeInfinity,
                      kNegativeInfinity, kNegativeInfinity};
  for (size_t pass = 0; pass < candidate_count; ++pass) {
    size_t selected = candidate_count;
    for (size_t i = 0; i < candidate_count; ++i) {
      if (evaluated[i]) continue;
      if (selected == candidate_count ||
          candidates[i].canonical_fit > candidates[selected].canonical_fit)
        selected = i;
    }
    if (selected == candidate_count ||
        candidates[selected].canonical_fit < this->threshold_)
      break;

    evaluated[selected] = true;
    Score candidate = candidates[selected];
    const size_t length = static_cast<size_t>(candidate.end_frame -
                                               candidate.start_frame);
    for (size_t i = 0; i < this->collision_count_; ++i) {
      candidate.collision_fit = std::max(
          candidate.collision_fit,
          score_path_(length, this->collisions_[i],
                      this->collision_lengths_[i]));
    }
    candidate.collision_margin =
        candidate.canonical_fit - candidate.collision_fit;
    if (candidate.start_frame == raw_best.start_frame)
      raw_best = candidate;
    if (candidate.collision_margin >= this->beta_ &&
        (candidate.canonical_fit > best_eligible.canonical_fit ||
         (candidate.canonical_fit == best_eligible.canonical_fit &&
          candidate.collision_margin > best_eligible.collision_margin)))
      best_eligible = candidate;

    float remaining_best = kNegativeInfinity;
    for (size_t i = 0; i < candidate_count; ++i)
      if (!evaluated[i])
        remaining_best =
            std::max(remaining_best, candidates[i].canonical_fit);
    if (std::isfinite(best_eligible.canonical_fit) &&
        remaining_best < best_eligible.canonical_fit)
      break;
  }
  return std::isfinite(best_eligible.canonical_fit) ? best_eligible : raw_best;
}

}  // namespace micro_wake_word
}  // namespace esphome
