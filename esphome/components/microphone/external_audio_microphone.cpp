#include "esphome/components/microphone/external_audio_microphone.h"

namespace esphome {
namespace microphone {

ExternalAudioMicrophone::ExternalAudioMicrophone(size_t capacity_bytes) {
  if (capacity_bytes >= sizeof(int16_t))
    this->buffer_ = xStreamBufferCreate(capacity_bytes, sizeof(int16_t));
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
  return xStreamBufferReceive(this->buffer_, buf, len, pdMS_TO_TICKS(20));
}

size_t ExternalAudioMicrophone::feed(const int16_t *samples, size_t sample_count,
                                     TickType_t wait_ticks) {
  if (this->state_ != STATE_RUNNING || this->buffer_ == nullptr ||
      samples == nullptr || sample_count == 0)
    return 0;
  const size_t bytes = xStreamBufferSend(
      this->buffer_, samples, sample_count * sizeof(int16_t), wait_ticks);
  return bytes / sizeof(int16_t);
}

void ExternalAudioMicrophone::reset() {
  if (this->buffer_ != nullptr) xStreamBufferReset(this->buffer_);
}

}  // namespace microphone
}  // namespace esphome
