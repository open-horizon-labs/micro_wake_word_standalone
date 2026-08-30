#pragma once

#include "esphome/components/microphone/microphone.h"

#include <freertos/FreeRTOS.h>
#include <freertos/stream_buffer.h>

#include <cstdint>
#include <atomic>

namespace esphome {
namespace microphone {

/** Cumulative feed accounting plus instantaneous stream-buffer occupancy. */
struct ExternalAudioMicrophoneStats {
  uint32_t offered_samples;
  uint32_t accepted_samples;
  uint32_t dropped_samples;
  uint32_t queue_bytes;
  uint32_t queue_high_water_bytes;
};

/** A microphone source fed by PCM captured by the host application.
 *
 * This keeps board audio ownership in the board's supported SDK. For example,
 * an M5Unified application can capture through M5.Mic and pass the resulting
 * mono 16-bit/16 kHz samples to microWakeWord without configuring I2S twice.
 */
class ExternalAudioMicrophone final : public Microphone {
 public:
  explicit ExternalAudioMicrophone(size_t capacity_bytes = 8192);
  ~ExternalAudioMicrophone();

  ExternalAudioMicrophone(const ExternalAudioMicrophone &) = delete;
  ExternalAudioMicrophone &operator=(const ExternalAudioMicrophone &) = delete;

  bool is_ready() const { return this->buffer_ != nullptr; }

  void start() override;
  void stop() override;
  size_t read(int16_t *buf, size_t len) override;

  /** Queue mono signed-16 PCM. Returns the number of samples accepted. */
  size_t feed(const int16_t *samples, size_t sample_count,
              TickType_t wait_ticks = 0);

  /**
   * Copies feed accounting. Each field is read atomically with relaxed
   * ordering; the returned fields are not a single transactional snapshot.
   * Counters wrap naturally at uint32_t.
   */
  ExternalAudioMicrophoneStats stats() const;

  /** Clears feed accounting while preserving the current queue occupancy. */
  void reset_stats();

  void reset();

 protected:
  StreamBufferHandle_t buffer_{nullptr};
  std::atomic<uint32_t> offered_samples_{0};
  std::atomic<uint32_t> accepted_samples_{0};
  std::atomic<uint32_t> dropped_samples_{0};
  std::atomic<uint32_t> queue_bytes_{0};
  std::atomic<uint32_t> queue_high_water_bytes_{0};

  void update_queue_stats_();
  void update_queue_high_water_(uint32_t queue_bytes);
};

}  // namespace microphone
}  // namespace esphome
