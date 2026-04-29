#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "bsp/esp-bsp.h"
#include "lvgl.h"
#include "esp_codec_dev.h"
#include <math.h>
#include "dsp_processor.h"
#include "tflite_processor.h"

static const char *TAG = "TUNER_MAIN";

static const char* NOTE_NAMES[] = {
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
};

// LVGL Shared UI Elements
static lv_obj_t *note_label;
static lv_obj_t *cent_bar;
static lv_obj_t *cent_label;

#define AUDIO_SAMPLE_RATE 16000
#define AUDIO_BUFFER_SIZE 1024
static int16_t audio_buffer[AUDIO_BUFFER_SIZE];

static SemaphoreHandle_t model_mutex;

static void btn_event_cb(lv_event_t * e) {
    static int mode = 0;
    mode = !mode; // Toggle between 0 (Guitar) and 1 (Ukulele)
    lv_obj_t *btn_label = lv_obj_get_child(lv_event_get_target(e), 0);
    
    xSemaphoreTake(model_mutex, portMAX_DELAY);
    if(mode == 0) {
        lv_label_set_text(btn_label, "Guitar");
        tflite_processor_switch_model(0);
    } else {
        lv_label_set_text(btn_label, "Ukulele");
        tflite_processor_switch_model(1);
    }
    xSemaphoreGive(model_mutex);
}

static void audio_capture_task(void *arg)
{
    ESP_LOGI(TAG, "Initializing Audio Pipeline...");
    
    /* Initialize I2S bus with default parameters */
    if (bsp_audio_init(NULL) != ESP_OK) {
        ESP_LOGE(TAG, "Failed to initialize I2S bus");
        vTaskDelete(NULL);
    }
    
    /* Initialize the microphone codec (ES7210 on ESP32-S3-Box-3) */
    esp_codec_dev_handle_t mic = bsp_audio_codec_microphone_init();
    if (mic == NULL) {
        ESP_LOGE(TAG, "Failed to initialize Microphone Codec");
        vTaskDelete(NULL);
    }
    
    /* Request exactly 16kHz, mono, 16-bit PCM data */
    esp_codec_dev_sample_info_t fs = {
        .sample_rate = AUDIO_SAMPLE_RATE,
        .channel = 1,
        .bits_per_sample = 16
    };
    esp_codec_dev_open(mic, &fs);
    esp_codec_dev_set_in_gain(mic, 30.0f); // Setup default gain
    
    dsp_processor_init();
    tflite_processor_init();
    static float mel_features[DSP_N_MELS];

    ESP_LOGI(TAG, "Microphone enabled! Capturing %d Hz...", AUDIO_SAMPLE_RATE);
    
    // Temporal smoothing window size 5
    int history_idx[5] = {-1, -1, -1, -1, -1};
    float history_cents[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int hist_ptr = 0;

    while(1) {
        esp_err_t ret = esp_codec_dev_read(mic, audio_buffer, sizeof(audio_buffer));
        if (ret == ESP_OK) {
            
            // 1. DSP Processing
            dsp_processor_compute_log_mel(audio_buffer, mel_features);
            
            // 2. Simple peak visualizer from audio_buffer
            uint32_t peak = 0;
            for(int i = 0; i < AUDIO_BUFFER_SIZE; i++) {
                uint32_t val = abs(audio_buffer[i]);
                if(val > peak) peak = val;
            }
            
            // 3. Neural Network Inference (Mutex protected)
            float cents = 0.0f;
            xSemaphoreTake(model_mutex, portMAX_DELAY);
            int predicted_idx = tflite_processor_invoke(mel_features, &cents);
            xSemaphoreGive(model_mutex);
            
            // Re-center around strong signal threshold
            if (peak > 1500) { 
                history_idx[hist_ptr] = predicted_idx;
                history_cents[hist_ptr] = cents;
                hist_ptr = (hist_ptr + 1) % 5;
                
                // Find mode of last 5 predictions
                int counts[5] = {0};
                int mode_idx = -1;
                int max_count = 0;
                
                for(int i = 0; i < 5; i++) {
                    if(history_idx[i] == -1) continue;
                    for(int j = 0; j < 5; j++) {
                        if (history_idx[i] == history_idx[j]) counts[i]++;
                    }
                    if (counts[i] > max_count) {
                        max_count = counts[i];
                        mode_idx = history_idx[i];
                    }
                }
                
                // Print visual volume bar and predicted Note if consensus reached
                if (mode_idx >= 0 && max_count >= 3) {
                    
                    // Smooth cents specifically for the consensus mode
                    float smooth_cents = 0.0f;
                    int c_count = 0;
                    for(int i = 0; i < 5; i++) {
                        if (history_idx[i] == mode_idx) {
                            smooth_cents += history_cents[i];
                            c_count++;
                        }
                    }
                    if (c_count > 0) smooth_cents /= c_count;

                    int midi_note = mode_idx + 28; // MIDI 28 = E1
                    const char *note_str = NOTE_NAMES[midi_note % 12];
                    int octave = (midi_note / 12) - 1;

                    bsp_display_lock(0);
                    // Update UI Labels
                    lv_label_set_text_fmt(note_label, "%s%d", note_str, octave);
                    lv_bar_set_value(cent_bar, (int32_t)smooth_cents, LV_ANIM_ON);
                    lv_label_set_text_fmt(cent_label, "%+.1f c", smooth_cents);
                    
                    // Color dynamically based on intuning
                    lv_color_t c_color;
                    if(fabs(smooth_cents) < 5.0f) c_color = lv_color_hex(0x00FF00); // Green
                    else if(fabs(smooth_cents) < 20.0f) c_color = lv_color_hex(0xFFFF00); // Yellow
                    else c_color = lv_color_hex(0xFF0000); // Red
                    
                    lv_obj_set_style_bg_color(cent_bar, c_color, LV_PART_INDICATOR);
                    bsp_display_unlock();

                    char bar[32] = {0};
                    int bars = (peak * 30) / 32768; 
                    for(int i = 0; i < bars && i < 30; i++) bar[i] = '|';
                    ESP_LOGI(TAG, "Note: %2s%d | Cents: %+5.1f | Vol: %s", note_str, octave, (double)smooth_cents, bar);
                }
            } else {
                // Decay history on silence
                history_idx[hist_ptr] = -1;
                hist_ptr = (hist_ptr + 1) % 5;
            }
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "Starting ESP32-S3-Box-3 Tuner Phase 2.1!");

    /* Initialize the board peripherals */
    bsp_i2c_init();
    
    /* Initialize display and LVGL */
    ESP_LOGI(TAG, "Starting display...");
    bsp_display_start();
    bsp_display_backlight_on();
    
    model_mutex = xSemaphoreCreateMutex();
    
    bsp_display_lock(0);
    lv_obj_t *scr = lv_scr_act();
    lv_obj_set_style_bg_color(scr, lv_color_hex(0x1a1a2e), 0);
    
    // 1. Note Label (Huge)
    note_label = lv_label_create(scr);
    lv_label_set_text(note_label, "--");
    lv_obj_set_style_text_font(note_label, &lv_font_montserrat_48, 0);
    lv_obj_set_style_text_color(note_label, lv_color_hex(0xffffff), 0);
    // Align horizontally center, a bit shifted UP
    lv_obj_align(note_label, LV_ALIGN_CENTER, 0, -30);
    
    // 2. Cent Bar (Symmetric)
    cent_bar = lv_bar_create(scr);
    lv_obj_set_size(cent_bar, 200, 20);
    lv_obj_align(cent_bar, LV_ALIGN_CENTER, 0, 30);
    lv_bar_set_mode(cent_bar, LV_BAR_MODE_SYMMETRICAL);
    lv_bar_set_range(cent_bar, -50, 50);
    lv_bar_set_value(cent_bar, 0, LV_ANIM_ON);

    // Initial Indicator Color
    lv_obj_set_style_bg_color(cent_bar, lv_color_hex(0x00FF00), LV_PART_INDICATOR);

    // 3. Cent Label beneath the bar
    cent_label = lv_label_create(scr);
    lv_label_set_text(cent_label, "0.0 c");
    lv_obj_set_style_text_font(cent_label, &lv_font_montserrat_24, 0);
    lv_obj_set_style_text_color(cent_label, lv_color_hex(0xaaaaaa), 0);
    lv_obj_align_to(cent_label, cent_bar, LV_ALIGN_OUT_BOTTOM_MID, 0, 10);
    
    // 4. Instrument Selector Button
    lv_obj_t *btn = lv_btn_create(scr);
    lv_obj_t *btn_label = lv_label_create(btn);
    lv_label_set_text(btn_label, "Guitar");
    lv_obj_set_style_text_font(btn_label, &lv_font_montserrat_14, 0);
    lv_obj_align(btn, LV_ALIGN_TOP_LEFT, 10, 10);
    lv_obj_add_event_cb(btn, btn_event_cb, LV_EVENT_CLICKED, NULL);

    bsp_display_unlock();
    
    ESP_LOGI(TAG, "Display initialized on ESP-BOX-3.");

    xTaskCreate(audio_capture_task, "audio_task", 4096, NULL, 5, NULL);

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
