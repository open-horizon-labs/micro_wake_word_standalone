# Micro Wake Word Standalone Component for ESP-IDF

This project is a standalone version of the micro wake word feature found in the ESPHome project. It allows for the detection of specific wake words using the ESP32 platform without the need for the full ESPHome setup.

## Usage
To use this component in your project simply add it as a dependency like so:
```
dependencies:
  micro_wake_word:
    git: https://github.com/open-horizon-labs/micro_wake_word_standalone.git
```

## Example

An example of how to use this component can be found in the `examples` folder. This example demonstrates how to initialize the micro wake word component, configure it, and handle wake word detection events.

Applications whose board SDK already owns the microphone can use
`ExternalAudioMicrophone` and feed mono signed-16 PCM at 16 kHz. This avoids a
second I2S configuration and keeps microphone pins, clocks, gain, and power
sequencing in the vendor-supported board library.

```cpp
#include <M5Unified.h>
#include "esphome/components/microphone/external_audio_microphone.h"

esphome::microphone::ExternalAudioMicrophone wake_audio(8192);

void capture_audio() {
  int16_t pcm[512];
  if (M5.Mic.record(pcm, 512, 16000, false)) {
    wake_audio.feed(pcm, 512);
  }
}
```

The host must remain the only owner of the microphone peripheral. Stop the
wake-word engine before handing audio ownership to a speaker, then restart it
after the vendor microphone API is running again.

### Thanks
This project would not even exist had it not been for all the hard work done by [@kahrendt](https://www.github.com/kahrendt) and the [ESPHome](https://github.com/esphome) team.
