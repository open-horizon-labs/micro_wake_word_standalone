import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
HEADER = (
    ROOT / "include/esphome/components/micro_wake_word/micro_wake_word.h"
).read_text()
SOURCE = (
    ROOT / "esphome/components/micro_wake_word/micro_wake_word.cpp"
).read_text()


class CandidateGateContractTests(unittest.TestCase):
    def test_feature_observer_runs_before_detector_inference(self):
        update = SOURCE[SOURCE.index("void MicroWakeWord::update_model_probabilities_") :]
        feature_at = update.index("this->feature_callback_(")
        detector_at = update.index("model.perform_streaming_inference(audio_features)")
        self.assertLess(feature_at, detector_at)

    def test_rejected_generic_candidate_resets_without_stopping_microphone(self):
        detection = SOURCE[SOURCE.index("bool MicroWakeWord::detect_wake_words_") :]
        generic_at = detection.index("this->generic_ordered_state_model_->determine_detected()")
        generic_block = detection[generic_at : detection.index("return false;", generic_at)]
        self.assertIn("this->candidate_gate_accepts_", generic_block)
        self.assertIn("this->generic_ordered_state_model_->reset_decoder();", generic_block)
        self.assertNotIn("this->stop()", generic_block)
        self.assertNotIn("STOP_MICROPHONE", generic_block)

    def test_callbacks_are_non_owning_and_have_context(self):
        self.assertIn("using FeatureCallback = void (*)", HEADER)
        self.assertIn("using CandidateGateCallback = bool (*)", HEADER)
        self.assertIn("void *feature_callback_context_{nullptr};", HEADER)
        self.assertIn("void *candidate_gate_callback_context_{nullptr};", HEADER)


if __name__ == "__main__":
    unittest.main()
