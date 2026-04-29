#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Initialize the TFLite Micro Interpreter
void tflite_processor_init(void);

// Hot-swap the instrument model (0 = Guitar, 1 = Ukulele)
void tflite_processor_switch_model(int instrument_id);

// Pass exactly 64 32-bit floats corresponding to the log-mel features.
// Returns an index corresponding to the predicted note (0 to 61).
// Cent deviation output is populated in `out_cents`.
int tflite_processor_invoke(const float *mel_features, float *out_cents);

#ifdef __cplusplus
}
#endif
