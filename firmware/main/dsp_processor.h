#pragma once

#include <stdint.h>

#define DSP_N_FFT 1024
#define DSP_N_MELS 64

#ifdef __cplusplus
extern "C" {
#endif

// Initialize ESP-DSP resources (FFT plan, Hann window)
void dsp_processor_init(void);

// Process 1024 int16_t PCM samples into 64 Log-Mel features
// Outputs to feature_out array of size 64
void dsp_processor_compute_log_mel(const int16_t *audio_in, float *feature_out);

#ifdef __cplusplus
}
#endif
