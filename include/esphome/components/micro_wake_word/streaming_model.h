#pragma once

#ifdef USE_ESP_IDF

#include "preprocessor_settings.h"
#include "esphome/components/micro_wake_word/generic_ordered_state_decoder.h"
#include "esphome/components/micro_wake_word/kizz_forward_sum_decoder.h"
#include "esphome/components/micro_wake_word/ordered_state_stream_primer.h"

#include <tensorflow/lite/core/c/common.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>

#include <cmath>
#include <cstdint>

namespace esphome {
namespace micro_wake_word {

static const uint32_t STREAMING_MODEL_VARIABLE_ARENA_SIZE = 1024;

/**
 * Lightweight timing event emitted immediately after a measured operation.
 *
 * The callback runs on the audio/inference task. It must not allocate, block,
 * or call back into the model. Durations are measured in microseconds and are
 * truncated to uint32_t, which is sufficient for an individual operation.
 */
enum class PerformanceEvent : uint8_t {
  FRONTEND,
  MODEL_INVOKE,
  ORDERED_PRIMER_INVOKE,
  PIPELINE_HOP,
};

using PerformanceCallback = void (*)(void *context, PerformanceEvent event,
                                     uint32_t elapsed_us);

class StreamingModel {
 public:
  virtual void log_model_config() = 0;
  virtual bool determine_detected() = 0;

  bool perform_streaming_inference(const int8_t features[PREPROCESSOR_FEATURE_SIZE]);

  /** Installs a non-owning, allocation-free callback for completed invokes. */
  void set_performance_callback(PerformanceCallback callback, void *context) {
    this->performance_callback_ = callback;
    this->performance_callback_context_ = context;
  }

  /// @brief Returns the mean probability in the active detection window.
  float current_probability() const;

  /// @brief Sets all recent_streaming_probabilities to 0
  void reset_probabilities();

  /// @brief Allocates tensor and variable arenas and sets up the model interpreter
  /// @param op_resolver MicroMutableOpResolver object that must exist until the model is unloaded
  /// @return True if successful, false otherwise
  bool load_model(tflite::MicroMutableOpResolver<20> &op_resolver);

  /// @brief Destroys the TFLite interpreter and frees the tensor and variable arenas' memory
  void unload_model();

 protected:
  virtual bool output_tensor_is_valid_(const TfLiteTensor *output) const = 0;
  virtual const char *output_tensor_contract_() const = 0;

  uint8_t current_stride_step_{0};

  float probability_cutoff_;
  size_t sliding_window_size_;
  size_t last_n_index_{0};
  size_t tensor_arena_size_;
  std::vector<uint8_t> recent_streaming_probabilities_;

  const uint8_t *model_start_;
  uint8_t *tensor_arena_{nullptr};
  uint8_t *var_arena_{nullptr};
  std::unique_ptr<tflite::MicroInterpreter> interpreter_;
  tflite::MicroResourceVariables *mrv_{nullptr};
  tflite::MicroAllocator *ma_{nullptr};
  PerformanceCallback performance_callback_{nullptr};
  void *performance_callback_context_{nullptr};

  void report_performance_(PerformanceEvent event, uint32_t elapsed_us) const {
    if (this->performance_callback_ != nullptr)
      this->performance_callback_(this->performance_callback_context_, event,
                                  elapsed_us);
  }
};

class WakeWordModel final : public StreamingModel {
 public:
  WakeWordModel(const uint8_t *model_start, float probability_cutoff, size_t sliding_window_average_size,
                const std::string &wake_word, size_t tensor_arena_size);

  void log_model_config() override;

  /// @brief Checks for the wake word by comparing the mean probability in the sliding window with the probability
  /// cutoff
  /// @return True if wake word is detected, false otherwise
  bool determine_detected() override;

  void set_detection_parameters(float probability_cutoff,
                                size_t sliding_window_size);

  const std::string &get_wake_word() const { return this->wake_word_; }

 protected:
  bool output_tensor_is_valid_(const TfLiteTensor *output) const override;
  const char *output_tensor_contract_() const override { return "1x1 uint8"; }
  std::string wake_word_;
};

// A single compact acoustic model emits phoneme logits. Phrase ordering,
// collision rejection, and thresholding are deterministic runtime operations;
// no second verifier model or tensor arena is involved.
class OrderedStateModel final : public StreamingModel {
 public:
  OrderedStateModel(const uint8_t *model_start, float raw_score_threshold,
                    float collision_beta, float display_probability_cutoff,
                    const std::string &wake_word, size_t tensor_arena_size,
                    size_t primer_offset =
                        OrderedStateStreamPrimer::kMaxPrimerFrames);

  void log_model_config() override;
  bool determine_detected() override;
  void set_detection_threshold(float raw_score_threshold,
                               float display_probability_cutoff);
  void reset_decoder();
  float ordered_probability() const;
  float completion_score() const { return this->completion_score_; }
  const std::string &get_wake_word() const { return this->wake_word_; }
  bool perform_ordered_inference(
      const int8_t features[PREPROCESSOR_FEATURE_SIZE]);
  size_t primer_offset() const { return this->primer_.primer_offset(); }
  size_t primer_captured_frames() const {
    return this->primer_.captured_frames();
  }
  bool primer_complete() const { return this->primer_.primed(); }

 protected:
  bool output_tensor_is_valid_(const TfLiteTensor *output) const override;
  const char *output_tensor_contract_() const override {
    return "1x1x20 uint8";
  }

  std::string wake_word_;
  float completion_score_{-INFINITY};
  float raw_score_threshold_{0.0f};
  float collision_beta_{0.0f};
  float display_probability_cutoff_{0.70f};
  KizzForwardSumDecoder decoder_;
  OrderedStateStreamPrimer primer_;
};

// Streaming wrapper for the generic background/silence + ordered-state model.
// Unlike OrderedStateModel, this class does not contain a CTC vocabulary or
// collision paths; it implements the exact left-to-right recurrence bound by
// the converted model artifact.
class GenericOrderedStateModel final : public StreamingModel {
 public:
  GenericOrderedStateModel(
      const uint8_t *model_start, float raw_score_threshold,
      float display_probability_cutoff, const std::string &wake_word,
      size_t tensor_arena_size,
      size_t primer_offset = OrderedStateStreamPrimer::kMaxPrimerFrames);

  void log_model_config() override;
  bool determine_detected() override;
  void set_detection_threshold(float raw_score_threshold,
                               float display_probability_cutoff);
  void reset_decoder();
  float ordered_probability() const;
  float completion_score() const { return this->completion_score_; }
  const std::string &get_wake_word() const { return this->wake_word_; }
  bool perform_ordered_inference(
      const int8_t features[PREPROCESSOR_FEATURE_SIZE]);
  size_t primer_offset() const { return this->primer_.primer_offset(); }
  bool primer_complete() const { return this->primer_.primed(); }

 protected:
  bool output_tensor_is_valid_(const TfLiteTensor *output) const override;
  const char *output_tensor_contract_() const override {
    return "1x1x12 uint8";
  }

  std::string wake_word_;
  float completion_score_{-INFINITY};
  float raw_score_threshold_{0.0f};
  float display_probability_cutoff_{0.70f};
  GenericOrderedStateDecoder decoder_;
  OrderedStateStreamPrimer primer_;
};

class VADModel final : public StreamingModel {
 public:
  VADModel(const uint8_t *model_start, float probability_cutoff, size_t sliding_window_size, size_t tensor_arena_size);

  void log_model_config() override;

  /// @brief Checks for voice activity by comparing the max probability in the sliding window with the probability
  /// cutoff
  /// @return True if voice activity is detected, false otherwise
  bool determine_detected() override;

 protected:
  bool output_tensor_is_valid_(const TfLiteTensor *output) const override;
  const char *output_tensor_contract_() const override { return "1x1 uint8"; }
};

}  // namespace micro_wake_word
}  // namespace esphome

#endif
