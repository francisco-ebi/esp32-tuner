#include "dsp_processor.h"
#include "esp_dsp.h"
#include "esp_log.h"
#include "mel_constants.h"
#include <math.h>
#include <string.h>

static const char *TAG = "DSP";

static float wind[DSP_N_FFT];

// Needs to be size N*2 for complex FFT.
__attribute__((aligned(16)))
static float fft_workspace[DSP_N_FFT * 2]; 

void dsp_processor_init(void) {
    esp_err_t ret = dsps_fft2r_init_fc32(NULL, DSP_N_FFT);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Not possible to initialize FFT. Error = %i", ret);
        return;
    }
    // Generate Hann window
    dsps_wind_hann_f32(wind, DSP_N_FFT);
    ESP_LOGI(TAG, "DSP processor initialized (1024-pt FFT, 64 Mel bins)");
}

void dsp_processor_compute_log_mel(const int16_t *audio_in, float *feature_out) {
    // 1. RMS Normalization (Matches Python `normalize(frame, target_rms=0.1)`)
    // First, find the RMS of the integer audio
    float var_sum = 0.0f;
    for (int i = 0; i < DSP_N_FFT; i++) {
        float val = (float)audio_in[i] / 32768.0f;
        var_sum += val * val;
    }
    float rms = sqrtf(var_sum / DSP_N_FFT);
    float gain = 1.0f;
    if (rms > 1e-8f) {
        gain = 0.1f / rms;
    } else {
        gain = 0.0f; // Silent frame
    }

    // 2. Convert to float, apply Hann window, and pack for Real FFT
    for (int i = 0; i < DSP_N_FFT; i++) {
        float val = ((float)audio_in[i] / 32768.0f) * gain;
        fft_workspace[i * 2 + 0] = val * wind[i]; 
        fft_workspace[i * 2 + 1] = 0.0f;          
    }

    // 3. Perform FFT
    dsps_fft2r_fc32(fft_workspace, DSP_N_FFT);
    
    // 4. Bit reverse 
    dsps_bit_rev_fc32(fft_workspace, DSP_N_FFT);

    // 5. Calculate array of magnitudes
    // Since it's a real FFT, only the first N/2+1 bins are unique.
    for (int i = 0; i < N_BINS; i++) {
        float re = fft_workspace[i * 2 + 0];
        float im = fft_workspace[i * 2 + 1];
        // Note: dsps_fft2r_fc32 does NOT scale by 1/N. We don't scale it yet to match SciPy rfft behavior.
        // Actually, SciPy rfft does not scale by 1/N.
        fft_workspace[i] = sqrtf(re * re + im * im);
    }

    // 6. Multiply with Mel Filterbank
    // mel_energies = filterbank @ magnitude
    for (int i = 0; i < DSP_N_MELS; i++) {
        float energy = 0.0f;
        for (int j = 0; j < N_BINS; j++) {
            energy += mel_filterbank[i][j] * fft_workspace[j];
        }
        
        // 7. Log-Mel (np.log(np.maximum(mel, 1e-10)))
        if (energy < 1e-10f) {
            energy = 1e-10f;
        }
        feature_out[i] = logf(energy);
    }
}
