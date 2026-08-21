#pragma once

#include "esphome/components/microphone/microphone.h"

#include <freertos/FreeRTOS.h>
#include <freertos/stream_buffer.h>

namespace esphome {
namespace microphone {

/** A microphone source fed by PCM captured by the host application.
 *
 * This keeps board audio ownership in the board's supported SDK. For example,
 * an M5Unified application can capture through M5.Mic and pass the resulting
 * mono 16-bit/16 kHz samples to microWakeWord without configuring I2S twice.
 */
class ExternalAudioMicrophone final : public Microphone {
 public:
  explicit ExternalAudioMicrophone(size_t capacity_bytes = 8192);
  ~ExternalAudioMicrophone() override;

  ExternalAudioMicrophone(const ExternalAudioMicrophone &) = delete;
  ExternalAudioMicrophone &operator=(const ExternalAudioMicrophone &) = delete;

  bool is_ready() const { return this->buffer_ != nullptr; }

  void start() override;
  void stop() override;
  size_t read(int16_t *buf, size_t len) override;

  /** Queue mono signed-16 PCM. Returns the number of samples accepted. */
  size_t feed(const int16_t *samples, size_t sample_count,
              TickType_t wait_ticks = 0);

  void reset();

 protected:
  StreamBufferHandle_t buffer_{nullptr};
};

}  // namespace microphone
}  // namespace esphome
