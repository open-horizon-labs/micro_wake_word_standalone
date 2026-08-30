"""Static contracts for allocation-free wake-word performance instrumentation."""

from pathlib import Path


ROOT = Path(__file__).parents[1]
MWW_HEADER = (ROOT / "include/esphome/components/micro_wake_word/micro_wake_word.h").read_text()
MODEL_HEADER = (ROOT / "include/esphome/components/micro_wake_word/streaming_model.h").read_text()
MIC_HEADER = (ROOT / "include/esphome/components/microphone/external_audio_microphone.h").read_text()
MWW = (ROOT / "esphome/components/micro_wake_word/micro_wake_word.cpp").read_text()
MODEL = (ROOT / "esphome/components/micro_wake_word/streaming_model.cpp").read_text()
MIC = (ROOT / "esphome/components/microphone/external_audio_microphone.cpp").read_text()


def test_callback_api_is_non_owning_and_covers_all_measured_operations():
    assert "enum class PerformanceEvent : uint8_t" in MODEL_HEADER
    for event in (
        "FRONTEND",
        "MODEL_INVOKE",
        "ORDERED_PRIMER_INVOKE",
        "PIPELINE_HOP",
    ):
        assert event in MODEL_HEADER
    assert "using PerformanceCallback = void (*)(void *context" in MODEL_HEADER
    assert "set_performance_callback(PerformanceCallback callback, void *context)" in MWW_HEADER
    assert "std::function" not in MODEL_HEADER

    frontend = MWW[MWW.index("bool MicroWakeWord::generate_features_for_window_") :]
    assert "frontend_started_at = esp_timer_get_time()" in frontend
    assert "PerformanceEvent::FRONTEND" in MWW

    hop = MWW[MWW.index("void MicroWakeWord::update_model_probabilities_") :]
    assert "hop_started_at = esp_timer_get_time()" in hop
    assert "PerformanceEvent::PIPELINE_HOP" in hop

    streaming = MODEL[MODEL.index("bool StreamingModel::perform_streaming_inference") :]
    invoke_at = streaming.index("this->interpreter_->Invoke()")
    event_at = streaming.index("PerformanceEvent::MODEL_INVOKE")
    assert invoke_at < event_at

    ordered = MODEL[MODEL.index("bool OrderedStateModel::perform_ordered_inference") :]
    primer_invoke_at = ordered.index("this->interpreter_->Invoke()")
    primer_event_at = ordered.index("PerformanceEvent::ORDERED_PRIMER_INVOKE")
    assert primer_invoke_at < primer_event_at


def test_runtime_loss_counters_keep_overflow_writes_and_reads_distinct():
    assert "struct RuntimeCounters" in MWW_HEADER
    assert "uint32_t ring_buffer_overflow_resets;" in MWW_HEADER
    assert "uint32_t partial_ring_writes;" in MWW_HEADER
    assert "uint32_t partial_feature_reads;" in MWW_HEADER
    assert "RuntimeCounters runtime_counters() const" in MWW_HEADER
    assert "void reset_runtime_counters() { this->runtime_counters_ = {}; }" in MWW_HEADER

    read_microphone = MWW[MWW.index("size_t MicroWakeWord::read_microphone_") :]
    assert "++this->runtime_counters_.ring_buffer_overflow_resets;" in read_microphone
    assert "if (bytes_written < bytes_read)" in read_microphone
    assert "++this->runtime_counters_.partial_ring_writes;" in read_microphone

    frontend = MWW[MWW.index("bool MicroWakeWord::generate_features_for_window_") :]
    assert "Partial Read of Data by Model" in frontend
    assert "++this->runtime_counters_.partial_feature_reads;" in frontend

    reset_states = MWW[MWW.index("void MicroWakeWord::reset_states_") :]
    assert "this->ring_buffer_->reset();" in reset_states
    assert "runtime_counters_" not in reset_states


def test_external_microphone_accounts_for_offered_accepted_dropped_and_queue_watermark():
    for field in (
        "offered_samples",
        "accepted_samples",
        "dropped_samples",
        "queue_bytes",
        "queue_high_water_bytes",
    ):
        assert f"uint32_t {field};" in MIC_HEADER
    assert "ExternalAudioMicrophoneStats stats() const;" in MIC_HEADER
    assert "void reset_stats();" in MIC_HEADER
    for field in (
        "offered_samples_",
        "accepted_samples_",
        "dropped_samples_",
        "queue_bytes_",
        "queue_high_water_bytes_",
    ):
        assert f"std::atomic<uint32_t> {field}" in MIC_HEADER

    feed = MIC[MIC.index("size_t ExternalAudioMicrophone::feed") :]
    assert "this->offered_samples_.fetch_add" in feed
    assert "this->accepted_samples_.fetch_add" in feed
    assert "this->dropped_samples_.fetch_add" in feed
    assert "std::memory_order_relaxed" in feed
    assert "this->update_queue_stats_();" in feed
    assert "xStreamBufferBytesAvailable" in MIC
    assert "compare_exchange_weak" in MIC
    assert "new " not in MIC


if __name__ == "__main__":
    test_callback_api_is_non_owning_and_covers_all_measured_operations()
    test_runtime_loss_counters_keep_overflow_writes_and_reads_distinct()
    test_external_microphone_accounts_for_offered_accepted_dropped_and_queue_watermark()
    print("Wake-word performance instrumentation contract passed")
