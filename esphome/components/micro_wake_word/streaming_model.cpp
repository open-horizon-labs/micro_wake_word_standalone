#ifdef USE_ESP_IDF

#include "esphome/components/micro_wake_word/streaming_model.h"

#include "esp_log.h"
#include "esp_timer.h"
#include "esphome/core/helpers.h"

#include <algorithm>
#include <cmath>
#include <cstring>

static const char *const TAG = "micro_wake_word";

namespace esphome {
namespace micro_wake_word {

void WakeWordModel::log_model_config() {
  ESP_LOGI(TAG, "    - Wake Word: %s", this->wake_word_.c_str());
  ESP_LOGI(TAG, "      Probability cutoff: %.3f", this->probability_cutoff_);
  ESP_LOGI(TAG, "      Sliding window size: %d", this->sliding_window_size_);
}

void VADModel::log_model_config() {
  ESP_LOGI(TAG, "    - VAD Model");
  ESP_LOGI(TAG, "      Probability cutoff: %.3f", this->probability_cutoff_);
  ESP_LOGI(TAG, "      Sliding window size: %d", this->sliding_window_size_);
}

bool StreamingModel::load_model(
    tflite::MicroMutableOpResolver<20> &op_resolver) {
  ExternalRAMAllocator<uint8_t> arena_allocator(
      ExternalRAMAllocator<uint8_t>::ALLOW_FAILURE);

  if (this->tensor_arena_ == nullptr) {
    this->tensor_arena_ = arena_allocator.allocate(this->tensor_arena_size_);
    if (this->tensor_arena_ == nullptr) {
      ESP_LOGE(TAG, "Could not allocate the streaming model's tensor arena.");
      return false;
    }
  }

  if (this->var_arena_ == nullptr) {
    this->var_arena_ =
        arena_allocator.allocate(STREAMING_MODEL_VARIABLE_ARENA_SIZE);
    if (this->var_arena_ == nullptr) {
      ESP_LOGE(
          TAG,
          "Could not allocate the streaming model's variable tensor arena.");
      return false;
    }
    this->ma_ = tflite::MicroAllocator::Create(
        this->var_arena_, STREAMING_MODEL_VARIABLE_ARENA_SIZE);
    this->mrv_ = tflite::MicroResourceVariables::Create(this->ma_, 20);
  }

  const tflite::Model *model = tflite::GetModel(this->model_start_);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(TAG, "Streaming model's schema is not supported");
    return false;
  }

  if (this->interpreter_ == nullptr) {
    this->interpreter_ = make_unique<tflite::MicroInterpreter>(
        tflite::GetModel(this->model_start_), op_resolver, this->tensor_arena_,
        this->tensor_arena_size_, this->mrv_);
    if (this->interpreter_->AllocateTensors() != kTfLiteOk) {
      ESP_LOGE(TAG, "Failed to allocate tensors for the streaming model");
      return false;
    }

    // Verify input tensor matches expected values
    // Dimension 3 will represent the first layer stride, so skip it may vary
    TfLiteTensor *input = this->interpreter_->input(0);
    if ((input->dims->size != 3) || (input->dims->data[0] != 1) ||
        (input->dims->data[2] != PREPROCESSOR_FEATURE_SIZE)) {
      ESP_LOGE(
          TAG,
          "Streaming model tensor input dimensions has improper dimensions.");
      return false;
    }

    if (input->type != kTfLiteInt8) {
      ESP_LOGE(TAG, "Streaming model tensor input is not int8.");
      return false;
    }

    // Each concrete runtime declares its exact output contract. This prevents
    // a scalar wake model and the 20-logit phoneme student from being silently
    // interchanged at deployment.
    TfLiteTensor *output = this->interpreter_->output(0);
    if (!this->output_tensor_is_valid_(output)) {
      ESP_LOGE(TAG, "Streaming model output does not satisfy %s.",
               this->output_tensor_contract_());
      return false;
    }
    this->current_stride_step_ = 0;
  }

  ESP_LOGI(TAG, "Actual tensor arena size is %d", this->interpreter_->arena_used_bytes());

  return true;
}

void StreamingModel::unload_model() {
  this->interpreter_.reset();
  this->current_stride_step_ = 0;

  ExternalRAMAllocator<uint8_t> arena_allocator(
      ExternalRAMAllocator<uint8_t>::ALLOW_FAILURE);

  arena_allocator.deallocate(this->tensor_arena_, this->tensor_arena_size_);
  this->tensor_arena_ = nullptr;
  arena_allocator.deallocate(this->var_arena_,
                             STREAMING_MODEL_VARIABLE_ARENA_SIZE);
  this->var_arena_ = nullptr;
}

bool StreamingModel::perform_streaming_inference(
    const int8_t features[PREPROCESSOR_FEATURE_SIZE]) {
  if (this->interpreter_ != nullptr) {
    TfLiteTensor *input = this->interpreter_->input(0);

    std::memmove((int8_t *)(tflite::GetTensorData<int8_t>(input)) +
                     PREPROCESSOR_FEATURE_SIZE * this->current_stride_step_,
                 features, PREPROCESSOR_FEATURE_SIZE);
    ++this->current_stride_step_;

    uint8_t stride = this->interpreter_->input(0)->dims->data[1];

    if (this->current_stride_step_ >= stride) {
      this->current_stride_step_ = 0;

      const int64_t invoke_started_at = esp_timer_get_time();
      TfLiteStatus invoke_status = this->interpreter_->Invoke();
      this->report_performance_(PerformanceEvent::MODEL_INVOKE,
                                static_cast<uint32_t>(
                                    esp_timer_get_time() - invoke_started_at));
      if (invoke_status != kTfLiteOk) {
        ESP_LOGW(TAG, "Streaming interpreter invoke failed");
        return false;
      }

      TfLiteTensor *output = this->interpreter_->output(0);

      ++this->last_n_index_;
      if (this->last_n_index_ == this->sliding_window_size_)
        this->last_n_index_ = 0;
      this->recent_streaming_probabilities_[this->last_n_index_] =
          output->data.uint8[0];  // probability;
    }
    return true;
  }
  ESP_LOGE(TAG, "Streaming interpreter is not initialized.");
  return false;
}

void StreamingModel::reset_probabilities() {
  for (auto &prob : this->recent_streaming_probabilities_) {
    prob = 0;
  }
}

float StreamingModel::current_probability() const {
  if (this->recent_streaming_probabilities_.empty()) return 0.0f;
  uint32_t sum = 0;
  for (const auto probability : this->recent_streaming_probabilities_)
    sum += probability;
  return static_cast<float>(sum) /
         static_cast<float>(255 * this->recent_streaming_probabilities_.size());
}

WakeWordModel::WakeWordModel(const uint8_t *model_start,
                             float probability_cutoff,
                             size_t sliding_window_average_size,
                             const std::string &wake_word,
                             size_t tensor_arena_size) {
  this->model_start_ = model_start;
  this->probability_cutoff_ = probability_cutoff;
  this->sliding_window_size_ = sliding_window_average_size;
  this->recent_streaming_probabilities_.resize(sliding_window_average_size, 0);
  this->wake_word_ = wake_word;
  this->tensor_arena_size_ = tensor_arena_size;
};

bool WakeWordModel::output_tensor_is_valid_(
    const TfLiteTensor *output) const {
  return output != nullptr && output->type == kTfLiteUInt8 &&
         output->dims->size == 2 && output->dims->data[0] == 1 &&
         output->dims->data[1] == 1;
}

bool WakeWordModel::determine_detected() {
  const float sliding_window_average = this->current_probability();

  // Detect the wake word if the sliding window average is above the cutoff
  if (sliding_window_average > this->probability_cutoff_) {
    ESP_LOGD(
        TAG,
        "The '%s' model sliding average probability is %.3f and most recent "
        "probability is %.3f",
        this->wake_word_.c_str(), sliding_window_average,
        this->recent_streaming_probabilities_[this->last_n_index_] / (255.0));
    return true;
  }
  return false;
}

void WakeWordModel::set_detection_parameters(float probability_cutoff,
                                              size_t sliding_window_size) {
  this->probability_cutoff_ = probability_cutoff;
  this->sliding_window_size_ = sliding_window_size;
  this->recent_streaming_probabilities_.assign(sliding_window_size, 0);
  this->last_n_index_ = 0;
}

VADModel::VADModel(const uint8_t *model_start, float probability_cutoff,
                   size_t sliding_window_size, size_t tensor_arena_size) {
  this->model_start_ = model_start;
  this->probability_cutoff_ = probability_cutoff;
  this->sliding_window_size_ = sliding_window_size;
  this->recent_streaming_probabilities_.resize(sliding_window_size, 0);
  this->tensor_arena_size_ = tensor_arena_size;
};

bool VADModel::output_tensor_is_valid_(const TfLiteTensor *output) const {
  return output != nullptr && output->type == kTfLiteUInt8 &&
         output->dims->size == 2 && output->dims->data[0] == 1 &&
         output->dims->data[1] == 1;
}

bool VADModel::determine_detected() {
  uint32_t sum = 0;
  for (auto &prob : this->recent_streaming_probabilities_) {
    sum += prob;
  }

  float sliding_window_average =
      static_cast<float>(sum) /
      static_cast<float>(255 * this->sliding_window_size_);

  return sliding_window_average > this->probability_cutoff_;
}

OrderedStateModel::OrderedStateModel(const uint8_t *model_start,
                                     float raw_score_threshold,
                                     float collision_beta,
                                     float display_probability_cutoff,
                                     const std::string &wake_word,
                                     size_t tensor_arena_size,
                                     size_t primer_offset) {
  this->model_start_ = model_start;
  this->tensor_arena_size_ = tensor_arena_size;
  this->wake_word_ = wake_word;
  this->collision_beta_ = collision_beta;
  this->sliding_window_size_ = 1;
  this->last_n_index_ = 0;
  this->recent_streaming_probabilities_.resize(1, 0);
  this->primer_ = OrderedStateStreamPrimer(primer_offset);
  this->reset_decoder();
  this->decoder_.set_beta(collision_beta);
  this->set_detection_threshold(raw_score_threshold,
                                display_probability_cutoff);
}

bool OrderedStateModel::output_tensor_is_valid_(
    const TfLiteTensor *output) const {
  return output != nullptr && output->type == kTfLiteUInt8 &&
         output->dims->size == 3 && output->dims->data[0] == 1 &&
         output->dims->data[1] == 1 &&
         output->dims->data[2] == KizzForwardSumDecoder::kOutputCount;
}

void OrderedStateModel::log_model_config() {
  ESP_LOGI(TAG, "    - Ordered Wake Word: %s", this->wake_word_.c_str());
  ESP_LOGI(TAG, "      Raw score threshold: %.6f",
           static_cast<double>(this->raw_score_threshold_));
  ESP_LOGI(TAG, "      Collision beta: %.6f",
           static_cast<double>(this->collision_beta_));
}

void OrderedStateModel::set_detection_threshold(
    float raw_score_threshold, float display_probability_cutoff) {
  if (!std::isfinite(raw_score_threshold)) return;
  this->raw_score_threshold_ = raw_score_threshold;
  this->display_probability_cutoff_ = std::max(
      0.001f, std::min(0.999f, display_probability_cutoff));
  this->decoder_.set_threshold(raw_score_threshold);
}

void OrderedStateModel::reset_decoder() {
  this->current_stride_step_ = 0;
  this->primer_.reset();
  this->decoder_.reset();
  this->decoder_.set_threshold(this->raw_score_threshold_);
  this->decoder_.set_beta(this->collision_beta_);
  this->completion_score_ = -INFINITY;
}

float OrderedStateModel::ordered_probability() const {
  if (!std::isfinite(this->completion_score_)) return 0.0f;
  const float cutoff_logit = std::log(
      this->display_probability_cutoff_ /
      (1.0f - this->display_probability_cutoff_));
  const float shifted = this->completion_score_ - this->raw_score_threshold_ +
                        cutoff_logit;
  if (shifted >= 40.0f) return 1.0f;
  if (shifted <= -40.0f) return 0.0f;
  return 1.0f / (1.0f + std::exp(-shifted));
}

bool OrderedStateModel::perform_ordered_inference(
    const int8_t features[PREPROCESSOR_FEATURE_SIZE]) {
  if (!this->primer_.primed()) {
    if (this->interpreter_ == nullptr) return false;

    TfLiteTensor *input = this->interpreter_->input(0);
    const uint8_t stride = input->dims->data[1];
    if (stride != OrderedStateStreamPrimer::kStride ||
        this->primer_.primer_offset() >= stride) {
      ESP_LOGE(TAG, "Ordered model primer requires a 3-frame input stride.");
      return false;
    }

    int8_t primer[OrderedStateStreamPrimer::kStride]
                 [PREPROCESSOR_FEATURE_SIZE];
    if (!this->primer_.capture(features, primer,
                               static_cast<int8_t>(input->params.zero_point)))
      return true;

    for (size_t row = 0; row < OrderedStateStreamPrimer::kStride; ++row) {
      std::memcpy(tflite::GetTensorData<int8_t>(input) +
                      row * PREPROCESSOR_FEATURE_SIZE,
                  primer[row], PREPROCESSOR_FEATURE_SIZE);
    }
    // This call establishes the same recurrent/streaming state as the
    // offline phase-primer.  Its logits correspond to the artificial zero
    // prefix and the observed frames 0/1, so they must not reach the decoder.
    const int64_t primer_invoke_started_at = esp_timer_get_time();
    const TfLiteStatus primer_invoke_status = this->interpreter_->Invoke();
    this->report_performance_(PerformanceEvent::ORDERED_PRIMER_INVOKE,
                              static_cast<uint32_t>(
                                  esp_timer_get_time() - primer_invoke_started_at));
    if (primer_invoke_status != kTfLiteOk) {
      ESP_LOGW(TAG, "Ordered model primer invoke failed");
      return false;
    }
    this->current_stride_step_ = 0;
    return true;
  }

  const uint8_t stride = this->interpreter_ == nullptr
                             ? 0
                             : this->interpreter_->input(0)->dims->data[1];
  const bool emits_frame =
      stride > 0 && this->current_stride_step_ + 1 >= stride;
  if (!this->perform_streaming_inference(features)) return false;
  if (!emits_frame) return true;

  const TfLiteTensor *output = this->interpreter_->output(0);
  if (!this->output_tensor_is_valid_(output) ||
      output->bytes < KizzForwardSumDecoder::kOutputCount)
    return false;
  if (!this->decoder_.step_quantized_uint8(
          output->data.uint8, output->params.scale,
          output->params.zero_point))
    return false;
  this->completion_score_ = this->decoder_.score().canonical_fit;
  return true;
}

bool OrderedStateModel::determine_detected() {
  return this->decoder_.detected();
}

GenericOrderedStateModel::GenericOrderedStateModel(
    const uint8_t *model_start, float raw_score_threshold,
    float display_probability_cutoff, const std::string &wake_word,
    size_t tensor_arena_size, size_t primer_offset) {
  this->model_start_ = model_start;
  this->tensor_arena_size_ = tensor_arena_size;
  this->wake_word_ = wake_word;
  this->sliding_window_size_ = 1;
  this->last_n_index_ = 0;
  this->recent_streaming_probabilities_.resize(1, 0);
  this->primer_ = OrderedStateStreamPrimer(primer_offset);
  this->reset_decoder();
  this->set_detection_threshold(raw_score_threshold,
                                display_probability_cutoff);
}

bool GenericOrderedStateModel::output_tensor_is_valid_(
    const TfLiteTensor *output) const {
  return output != nullptr && output->type == kTfLiteUInt8 &&
         output->dims->size == 3 && output->dims->data[0] == 1 &&
         output->dims->data[1] == 1 &&
         output->dims->data[2] == GenericOrderedStateDecoder::kOutputCount;
}

void GenericOrderedStateModel::log_model_config() {
  ESP_LOGI(TAG, "    - Generic Ordered Wake Word: %s",
           this->wake_word_.c_str());
  ESP_LOGI(TAG, "      Raw score threshold: %.6f",
           static_cast<double>(this->raw_score_threshold_));
}

void GenericOrderedStateModel::set_detection_threshold(
    float raw_score_threshold, float display_probability_cutoff) {
  if (!std::isfinite(raw_score_threshold)) return;
  this->raw_score_threshold_ = raw_score_threshold;
  this->display_probability_cutoff_ = std::max(
      0.001f, std::min(0.999f, display_probability_cutoff));
  this->decoder_.set_threshold(raw_score_threshold);
}

void GenericOrderedStateModel::reset_decoder() {
  this->current_stride_step_ = 0;
  this->primer_.reset();
  this->decoder_.reset();
  this->decoder_.set_threshold(this->raw_score_threshold_);
  this->decoder_.set_transition_probabilities(0.6f, 0.4f);
  this->completion_score_ = -INFINITY;
}

float GenericOrderedStateModel::ordered_probability() const {
  if (!std::isfinite(this->completion_score_)) return 0.0f;
  const float cutoff_logit = std::log(
      this->display_probability_cutoff_ /
      (1.0f - this->display_probability_cutoff_));
  const float shifted = this->completion_score_ - this->raw_score_threshold_ +
                        cutoff_logit;
  if (shifted >= 40.0f) return 1.0f;
  if (shifted <= -40.0f) return 0.0f;
  return 1.0f / (1.0f + std::exp(-shifted));
}

bool GenericOrderedStateModel::perform_ordered_inference(
    const int8_t features[PREPROCESSOR_FEATURE_SIZE]) {
  if (!this->primer_.primed()) {
    if (this->interpreter_ == nullptr) return false;
    TfLiteTensor *input = this->interpreter_->input(0);
    const uint8_t stride = input->dims->data[1];
    if (stride != OrderedStateStreamPrimer::kStride ||
        this->primer_.primer_offset() >= stride) {
      ESP_LOGE(TAG,
               "Generic ordered model primer requires a 3-frame input stride.");
      return false;
    }
    int8_t primer[OrderedStateStreamPrimer::kStride]
                 [PREPROCESSOR_FEATURE_SIZE];
    if (!this->primer_.capture(features, primer,
                               static_cast<int8_t>(input->params.zero_point)))
      return true;
    for (size_t row = 0; row < OrderedStateStreamPrimer::kStride; ++row) {
      std::memcpy(tflite::GetTensorData<int8_t>(input) +
                      row * PREPROCESSOR_FEATURE_SIZE,
                  primer[row], PREPROCESSOR_FEATURE_SIZE);
    }
    const int64_t primer_invoke_started_at = esp_timer_get_time();
    const TfLiteStatus status = this->interpreter_->Invoke();
    this->report_performance_(PerformanceEvent::ORDERED_PRIMER_INVOKE,
                              static_cast<uint32_t>(
                                  esp_timer_get_time() - primer_invoke_started_at));
    if (status != kTfLiteOk) {
      ESP_LOGW(TAG, "Generic ordered model primer invoke failed");
      return false;
    }
    this->current_stride_step_ = 0;
    return true;
  }

  const uint8_t stride = this->interpreter_ == nullptr
                             ? 0
                             : this->interpreter_->input(0)->dims->data[1];
  const bool emits_frame =
      stride > 0 && this->current_stride_step_ + 1 >= stride;
  if (!this->perform_streaming_inference(features)) return false;
  if (!emits_frame) return true;

  const TfLiteTensor *output = this->interpreter_->output(0);
  if (!this->output_tensor_is_valid_(output) ||
      output->bytes < GenericOrderedStateDecoder::kOutputCount)
    return false;
  if (!this->decoder_.step_quantized_uint8(
          output->data.uint8, output->params.scale,
          output->params.zero_point))
    return false;
  const GenericOrderedStateDecoder::Event event = this->decoder_.event();
  this->completion_score_ = this->decoder_.detected()
                                ? event.score
                                : this->decoder_.completion_score();
  return true;
}

bool GenericOrderedStateModel::determine_detected() {
  return this->decoder_.detected();
}

}  // namespace micro_wake_word
}  // namespace esphome

#endif
