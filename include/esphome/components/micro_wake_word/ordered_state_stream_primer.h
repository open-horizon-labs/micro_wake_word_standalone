#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace esphome {
namespace micro_wake_word {

// The compact ordered student consumes exactly three frontend feature slices
// per invocation.  The training/evaluation stream may begin two slices into
// that stride, so the first invocation is a zero-prefixed primer.
class OrderedStateStreamPrimer final {
 public:
  static constexpr size_t kStride = 3;
  static constexpr size_t kFeatureSize = 40;
  static constexpr size_t kMaxPrimerFrames = kStride - 1;

  explicit OrderedStateStreamPrimer(size_t primer_offset = kMaxPrimerFrames)
      : primer_offset_(primer_offset > kMaxPrimerFrames ? kMaxPrimerFrames
                                                          : primer_offset),
        primed_(this->primer_offset_ == 0) {}

  void reset() {
    this->captured_frames_ = 0;
    this->primed_ = this->primer_offset_ == 0;
    std::memset(this->captured_, 0, sizeof(this->captured_));
  }

  // Captures the observed prefix.  On the call that completes the prefix,
  // writes one complete model input chunk and returns true.  The caller must
  // invoke that chunk once and ignore its output.  After priming this method
  // returns false; ordinary 3-frame streaming remains the caller's concern.
  bool capture(const int8_t features[kFeatureSize],
               int8_t primer[kStride][kFeatureSize], int8_t zero_value) {
    if (this->primed_) return false;

    std::memcpy(this->captured_ + this->captured_frames_ * kFeatureSize,
                features, kFeatureSize);
    ++this->captured_frames_;
    if (this->captured_frames_ != this->primer_offset_) return false;

    for (size_t row = 0; row < kStride; ++row)
      std::memset(primer[row], zero_value, kFeatureSize);
    const size_t first_observed_row = kStride - this->primer_offset_;
    for (size_t frame = 0; frame < this->primer_offset_; ++frame) {
      std::memcpy(primer[first_observed_row + frame],
                  this->captured_ + frame * kFeatureSize, kFeatureSize);
    }
    this->primed_ = true;
    return true;
  }

  size_t primer_offset() const { return this->primer_offset_; }
  size_t captured_frames() const { return this->captured_frames_; }
  bool primed() const { return this->primed_; }

 private:
  size_t primer_offset_;
  size_t captured_frames_{0};
  bool primed_{false};
  int8_t captured_[kMaxPrimerFrames * kFeatureSize]{};
};

}  // namespace micro_wake_word
}  // namespace esphome
