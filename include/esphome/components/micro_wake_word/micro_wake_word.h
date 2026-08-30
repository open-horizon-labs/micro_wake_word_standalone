#pragma once

#ifdef USE_ESP_IDF

#include <frontend_util.h>
#include <tensorflow/lite/core/c/common.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>

#include "esphome/components/microphone/microphone.h"
#include "esphome/core/component.h"
#include "esphome/core/ring_buffer.h"
#include "preprocessor_settings.h"
#include "streaming_model.h"

namespace esphome
{
  namespace micro_wake_word
  {

    enum State
    {
      IDLE,
      START_MICROPHONE,
      STARTING_MICROPHONE,
      DETECTING_WAKE_WORD,
      STOP_MICROPHONE,
      STOPPING_MICROPHONE,
    };

    // The number of audio slices to process before accepting a positive detection
    static const uint8_t MIN_SLICES_BEFORE_DETECTION = 74;

    /** Cumulative audio-loss causes since the last explicit counter reset. */
    struct RuntimeCounters {
      uint32_t ring_buffer_overflow_resets;
      uint32_t partial_ring_writes;
      uint32_t partial_feature_reads;
    };

    using FeatureCallback = void (*)(
        void *context,
        const int8_t features[PREPROCESSOR_FEATURE_SIZE]);
    using CandidateGateCallback = bool (*)(void *context,
                                           const char *wake_word);

    class MicroWakeWord : public Component
    {
    public:
      void setup() override;
      void loop() override;
      float get_setup_priority() const override;
      void dump_config() override;

      void start();
      void stop();

      // Keep the frontend, tensor arena, and interpreter resident while the
      // microphone is stopped. Embedded clients that repeatedly hand one I2S
      // controller between microphone and speaker can then pause/re-arm without
      // allocator churn or changing inference state ownership.
      void set_retain_resources_on_stop(bool retain) {
        this->retain_resources_on_stop_ = retain;
      }

      /**
       * Installs a non-owning callback for completed frontend and model work.
       *
       * The callback runs synchronously in the wake-word loop and must not
       * allocate or block. Existing models and models added later use it.
       */
      void set_performance_callback(PerformanceCallback callback, void *context);

      // Feature observers and candidate gates run synchronously in the wake
      // loop. They must not allocate; a gate may perform one bounded verifier
      // inference before the microphone is stopped.
      void set_feature_callback(FeatureCallback callback, void *context) {
        this->feature_callback_ = callback;
        this->feature_callback_context_ = context;
      }
      void set_candidate_gate_callback(CandidateGateCallback callback,
                                       void *context) {
        this->candidate_gate_callback_ = callback;
        this->candidate_gate_callback_context_ = context;
      }

      /** Copies cumulative audio-loss counters. */
      RuntimeCounters runtime_counters() const { return this->runtime_counters_; }

      /** Clears cumulative runtime counters without changing pipeline state. */
      void reset_runtime_counters() { this->runtime_counters_ = {}; }

      bool is_running() const { return this->state_ != State::IDLE; }
      State get_state() const { return this->state_; }
      float get_wake_word_probability() const;
      float get_ordered_state_score() const;

      void set_features_step_size(uint8_t step_size)
      {
        this->features_step_size_ = step_size;
      }

      void set_microphone(microphone::Microphone *microphone)
      {
        this->microphone_ = microphone;
      }

      // Trigger<std::string> *get_wake_word_detected_trigger() const {
      //   return this->wake_word_detected_trigger_;
      // }

      void add_wake_word_model(const uint8_t *model_start, float probability_cutoff,
                               size_t sliding_window_average_size,
                               const std::string &wake_word,
                               size_t tensor_arena_size);

      void add_ordered_state_model(const uint8_t *model_start,
                                   float raw_score_threshold,
                                   float collision_beta,
                                   float display_probability_cutoff,
                                   const std::string &wake_word,
                                   size_t tensor_arena_size);

      void add_generic_ordered_state_model(
          const uint8_t *model_start, float raw_score_threshold,
          float display_probability_cutoff, const std::string &wake_word,
          size_t tensor_arena_size);

      void set_wake_word_model_parameters(float probability_cutoff,
                                          size_t sliding_window_size);
      void set_ordered_state_model_threshold(float raw_score_threshold,
                                             float display_probability_cutoff);
      void set_generic_ordered_state_model_threshold(
          float raw_score_threshold, float display_probability_cutoff);

      void add_detection_callback(std::function<void(std::string)> &&detection_callback)
      {
        this->detection_callbacks_.add(std::move(detection_callback));
      }

#ifdef USE_MICRO_WAKE_WORD_VAD
      void add_vad_model(const uint8_t *model_start, float probability_cutoff,
                         size_t sliding_window_size, size_t tensor_arena_size);
#endif

    protected:
      microphone::Microphone *microphone_{nullptr};
      // Trigger<std::string> *wake_word_detected_trigger_ =
      //     new Trigger<std::string>();
      State state_{State::IDLE};
      HighFrequencyLoopRequester high_freq_;

      std::unique_ptr<RingBuffer> ring_buffer_;

      std::vector<WakeWordModel> wake_word_models_;
      std::unique_ptr<OrderedStateModel> ordered_state_model_;
      std::unique_ptr<GenericOrderedStateModel> generic_ordered_state_model_;

#ifdef USE_MICRO_WAKE_WORD_VAD
      std::unique_ptr<VADModel> vad_model_;
#endif

      tflite::MicroMutableOpResolver<20> streaming_op_resolver_;

      // Audio frontend handles generating spectrogram features
      struct FrontendConfig frontend_config_;
      struct FrontendState frontend_state_;

      // When the wake word detection first starts, we ignore this many audio
      // feature slices before accepting a positive detection
      int16_t ignore_windows_{-MIN_SLICES_BEFORE_DETECTION};

      uint8_t features_step_size_;

      // Stores audio read from the microphone before being added to the ring
      // buffer.
      int16_t *input_buffer_{nullptr};
      // Stores audio to be fed into the audio frontend for generating features.
      int16_t *preprocessor_audio_buffer_{nullptr};

      bool detected_{false};
      std::string detected_wake_word_{""};
      CallbackManager<void(std::string)> detection_callbacks_{};
      bool resources_loaded_{false};
      bool retain_resources_on_stop_{false};
      PerformanceCallback performance_callback_{nullptr};
      void *performance_callback_context_{nullptr};
      RuntimeCounters runtime_counters_{};
      FeatureCallback feature_callback_{nullptr};
      void *feature_callback_context_{nullptr};
      CandidateGateCallback candidate_gate_callback_{nullptr};
      void *candidate_gate_callback_context_{nullptr};

      void set_state_(State state);

      /// @brief Tests if there are enough samples in the ring buffer to generate
      /// new features.
      /// @return True if enough samples, false otherwise.
      bool has_enough_samples_();

      /** Reads audio from microphone into the ring buffer
       *
       * Audio data (16000 kHz with int16 samples) is read into the input_buffer_.
       * Verifies the ring buffer has enough space for all audio data. If not, it
       * logs a warning and resets the ring buffer entirely.
       * @return Number of bytes written to the ring buffer
       */
      size_t read_microphone_();

      /// @brief Allocates memory for input_buffer_, preprocessor_audio_buffer_, and
      /// ring_buffer_
      /// @return True if successful, false otherwise
      bool allocate_buffers_();

      /// @brief Frees memory allocated for input_buffer_ and
      /// preprocessor_audio_buffer_
      void deallocate_buffers_();

      /// @brief Loads streaming models and prepares the feature generation frontend
      /// @return True if successful, false otherwise
      bool load_models_();

      /// @brief Deletes each model's TFLite interpreters and frees tensor arena
      /// memory. Frees memory used by the feature generation frontend.
      void unload_models_();

      /** Performs inference with each configured model
       *
       * If enough audio samples are available, it will generate one slice of new
       * features. It then loops through and performs inference with each of the
       * loaded models.
       */
      void update_model_probabilities_();

      /** Checks every model's recent probabilities to determine if the wake word
       * has been predicted
       *
       * Verifies the models have processed enough new samples for accurate
       * predictions. Sets detected_wake_word_ to the wake word, if one is detected.
       * @return True if a wake word is predicted, false otherwise
       */
      bool detect_wake_words_();
      bool candidate_gate_accepts_(const std::string &wake_word) const;

      /** Generates features for a window of audio samples
       *
       * Reads samples from the ring buffer and feeds them into the preprocessor
       * frontend. Adapted from TFLite microspeech frontend.
       * @param features int8_t array to store the audio features
       * @return True if successful, false otherwise.
       */
      bool generate_features_for_window_(
          int8_t features[PREPROCESSOR_FEATURE_SIZE]);

      /// @brief Resets the ring buffer, ignore_windows_, and sliding window
      /// probabilities
      void reset_states_();

      /// @brief Returns true if successfully registered the streaming model's
      /// TensorFlow operations
      bool register_streaming_ops_(tflite::MicroMutableOpResolver<20> &op_resolver);

      void apply_performance_callback_(StreamingModel *model);
      void report_performance_(PerformanceEvent event,
                               uint32_t elapsed_us) const;

      inline uint16_t new_samples_to_get_()
      {
        return (this->features_step_size_ * (AUDIO_SAMPLE_FREQUENCY / 1000));
      }
    };

  } // namespace micro_wake_word
} // namespace esphome

#endif // USE_ESP_IDF
