#include "esphome/components/microphone/external_audio_microphone.h"

namespace esphome {
namespace microphone {

ExternalAudioMicrophone::ExternalAudioMicrophone(size_t capacity_bytes) {
  if (capacity_bytes >= sizeof(int16_t))
    this->buffer_ = xStreamBufferCreate(capacity_bytes, sizeof(int16_t));
  this->update_queue_stats_();
}

ExternalAudioMicrophone::~ExternalAudioMicrophone() {
  if (this->buffer_ != nullptr) vStreamBufferDelete(this->buffer_);
}

void ExternalAudioMicrophone::start() {
  this->reset();
  this->state_ = STATE_RUNNING;
}

void ExternalAudioMicrophone::stop() {
  this->state_ = STATE_STOPPED;
  this->reset();
}

size_t ExternalAudioMicrophone::read(int16_t *buf, size_t len) {
  if (this->state_ != STATE_RUNNING || this->buffer_ == nullptr || buf == nullptr)
    return 0;
  const size_t bytes =
      xStreamBufferReceive(this->buffer_, buf, len, pdMS_TO_TICKS(20));
  this->update_queue_stats_();
  return bytes;
}

size_t ExternalAudioMicrophone::feed(const int16_t *samples, size_t sample_count,
                                     TickType_t wait_ticks) {
  const uint32_t offered = static_cast<uint32_t>(sample_count);
  this->offered_samples_.fetch_add(offered, std::memory_order_relaxed);
  if (this->state_ != STATE_RUNNING || this->buffer_ == nullptr ||
      samples == nullptr || sample_count == 0) {
    this->dropped_samples_.fetch_add(offered, std::memory_order_relaxed);
    this->update_queue_stats_();
    return 0;
  }
  const size_t bytes = xStreamBufferSend(
      this->buffer_, samples, sample_count * sizeof(int16_t), wait_ticks);
  const size_t accepted = bytes / sizeof(int16_t);
  this->accepted_samples_.fetch_add(static_cast<uint32_t>(accepted),
                                    std::memory_order_relaxed);
  this->dropped_samples_.fetch_add(
      static_cast<uint32_t>(sample_count - accepted), std::memory_order_relaxed);
  this->update_queue_stats_();
  return accepted;
}

ExternalAudioMicrophoneStats ExternalAudioMicrophone::stats() const {
  return {
      this->offered_samples_.load(std::memory_order_relaxed),
      this->accepted_samples_.load(std::memory_order_relaxed),
      this->dropped_samples_.load(std::memory_order_relaxed),
      this->queue_bytes_.load(std::memory_order_relaxed),
      this->queue_high_water_bytes_.load(std::memory_order_relaxed),
  };
}

void ExternalAudioMicrophone::reset_stats() {
  this->offered_samples_.store(0, std::memory_order_relaxed);
  this->accepted_samples_.store(0, std::memory_order_relaxed);
  this->dropped_samples_.store(0, std::memory_order_relaxed);
  this->queue_high_water_bytes_.store(0, std::memory_order_relaxed);
  this->update_queue_stats_();
}

void ExternalAudioMicrophone::update_queue_stats_() {
  const uint32_t queue_bytes = this->buffer_ == nullptr
                                   ? 0
                                   : static_cast<uint32_t>(
                                         xStreamBufferBytesAvailable(this->buffer_));
  this->queue_bytes_.store(queue_bytes, std::memory_order_relaxed);
  this->update_queue_high_water_(queue_bytes);
}

void ExternalAudioMicrophone::update_queue_high_water_(uint32_t queue_bytes) {
  uint32_t previous =
      this->queue_high_water_bytes_.load(std::memory_order_relaxed);
  while (previous < queue_bytes &&
         !this->queue_high_water_bytes_.compare_exchange_weak(
             previous, queue_bytes, std::memory_order_relaxed,
             std::memory_order_relaxed)) {
  }
}

void ExternalAudioMicrophone::reset() {
  if (this->buffer_ != nullptr) xStreamBufferReset(this->buffer_);
  this->update_queue_stats_();
}

}  // namespace microphone
}  // namespace esphome
