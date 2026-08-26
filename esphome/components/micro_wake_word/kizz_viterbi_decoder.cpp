#include "esphome/components/micro_wake_word/kizz_viterbi_decoder.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace esphome {
namespace micro_wake_word {

namespace {

constexpr float kNegativeInfinity = -INFINITY;
constexpr uint8_t kBlank = 0;

// Generated from phoneme_student.compact_phone_contract(KIZZ_CONTROL). Keep
// these paths byte-for-byte aligned with the immutable training contract.
constexpr uint8_t kCanonical[] = {1, 2, 3, 1, 4, 5, 6, 7, 8, 9};
constexpr size_t kCanonicalLength = sizeof(kCanonical) / sizeof(kCanonical[0]);
constexpr uint8_t kCollisions[][12] = {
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
constexpr size_t kCollisionLengths[] = {11, 10, 10, 10, 11,
                                         11, 9, 12, 11};

}  // namespace

constexpr uint8_t KizzViterbiDecoder::kDefaultWindowLengths[];

KizzViterbiDecoder::KizzViterbiDecoder() { this->reset(); }

void KizzViterbiDecoder::reset() {
  this->frame_count_ = 0;
  this->frame_index_ = 0;
  this->last_detection_ = false;
  this->window_length_count_ = kMaxWindowLengths;
  for (size_t i = 0; i < kMaxWindowLengths; ++i)
    this->window_lengths_[i] = kDefaultWindowLengths[i];
  for (size_t frame = 0; frame < kMaxWindowFrames; ++frame)
    for (size_t token = 0; token < kOutputCount; ++token)
      this->frames_[frame][token] = kNegativeInfinity;
}

bool KizzViterbiDecoder::set_window_lengths(const uint8_t *lengths,
                                            size_t count) {
  if (lengths == nullptr || count == 0 || count > kMaxWindowLengths)
    return false;
  for (size_t i = 0; i < count; ++i) {
    if (lengths[i] == 0 || lengths[i] > kMaxWindowFrames) return false;
  }
  this->window_length_count_ = static_cast<uint8_t>(count);
  for (size_t i = 0; i < count; ++i) this->window_lengths_[i] = lengths[i];
  return true;
}

float KizzViterbiDecoder::log_softmax_(const float *logits, size_t index,
                                       float maximum,
                                       float log_normalizer) {
  return logits[index] - maximum - log_normalizer;
}

bool KizzViterbiDecoder::step_quantized(const uint8_t values[kOutputCount],
                                        float scale, int32_t zero_point) {
  if (values == nullptr || !std::isfinite(scale) || scale <= 0.0f)
    return false;
  float logits[kOutputCount];
  for (size_t i = 0; i < kOutputCount; ++i)
    logits[i] = (static_cast<float>(values[i]) - zero_point) * scale;
  return this->step(logits);
}

bool KizzViterbiDecoder::step(const float logits[kOutputCount]) {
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
  const float log_normalizer = std::log(total);

  const size_t slot = this->frame_index_ % kMaxWindowFrames;
  for (size_t i = 0; i < kOutputCount; ++i)
    this->frames_[slot][i] =
        log_softmax_(logits, i, maximum, log_normalizer);
  if (this->frame_count_ < kMaxWindowFrames) ++this->frame_count_;
  ++this->frame_index_;

  const Score current = this->score();
  this->last_detection_ = std::isfinite(current.canonical_fit) &&
                          current.canonical_fit >= this->threshold_ &&
                          current.collision_margin >= this->beta_;
  return true;
}

float KizzViterbiDecoder::score_path_(size_t length, const uint8_t *path,
                                      size_t path_length,
                                      int32_t *start_frame) const {
  uint8_t expanded[kMaxPathStates]{};
  size_t state_count = 0;
  expanded[state_count++] = kBlank;
  for (size_t i = 0; i < path_length; ++i) {
    expanded[state_count++] = path[i];
    expanded[state_count++] = kBlank;
  }
  float scores[kMaxPathStates];
  float next[kMaxPathStates];
  for (size_t state = 0; state < state_count; ++state)
    scores[state] = kNegativeInfinity;

  const int32_t start = this->frame_index_ - static_cast<int32_t>(length);
  *start_frame = start;
  auto frame_at = [this, start](size_t offset, size_t token) {
    const int32_t absolute = start + static_cast<int32_t>(offset);
    const size_t slot = static_cast<size_t>(absolute) % kMaxWindowFrames;
    return this->frames_[slot][token];
  };

  scores[0] = frame_at(0, expanded[0]);
  scores[1] = frame_at(0, expanded[1]);
  for (size_t offset = 1; offset < length; ++offset) {
    for (size_t state = 0; state < state_count; ++state) {
      float best = scores[state];
      if (state > 0) best = std::max(best, scores[state - 1]);
      if (state > 1 && expanded[state] != kBlank &&
          expanded[state] != expanded[state - 2])
        best = std::max(best, scores[state - 2]);
      next[state] = best + frame_at(offset, expanded[state]);
    }
    for (size_t state = 0; state < state_count; ++state)
      scores[state] = next[state];
  }
  return std::max(scores[state_count - 1], scores[state_count - 2]) /
         static_cast<float>(path_length);
}

KizzViterbiDecoder::Score KizzViterbiDecoder::score_window_(
    size_t length, int32_t start_frame) const {
  Score result{start_frame, start_frame + static_cast<int32_t>(length),
               kNegativeInfinity, kNegativeInfinity, kNegativeInfinity};
  result.canonical_fit =
      this->score_path_(length, kCanonical, kCanonicalLength,
                        &result.start_frame);
  for (size_t i = 0;
       i < sizeof(kCollisionLengths) / sizeof(kCollisionLengths[0]); ++i) {
    int32_t ignored_start = 0;
    result.collision_fit =
        std::max(result.collision_fit,
                 this->score_path_(length, kCollisions[i],
                                   kCollisionLengths[i], &ignored_start));
  }
  result.collision_margin = result.canonical_fit - result.collision_fit;
  return result;
}

KizzViterbiDecoder::Score KizzViterbiDecoder::score() const {
  Score best{0, this->frame_index_, kNegativeInfinity, kNegativeInfinity,
             kNegativeInfinity};
  if (this->frame_count_ == 0) return best;
  for (size_t i = 0; i < this->window_length_count_; ++i) {
    const size_t length =
        std::min(static_cast<size_t>(this->window_lengths_[i]),
                 this->frame_count_);
    const int32_t start = this->frame_index_ - static_cast<int32_t>(length);
    const Score candidate = this->score_window_(length, start);
    if (candidate.collision_margin < this->beta_) continue;
    if (candidate.canonical_fit > best.canonical_fit ||
        (candidate.canonical_fit == best.canonical_fit &&
         candidate.collision_margin > best.collision_margin))
      best = candidate;
  }
  return best;
}

}  // namespace micro_wake_word
}  // namespace esphome
