#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "bsp/esp-bsp.h"
#include "lvgl.h"
#include "esp_codec_dev.h"
#include <math.h>

static const char *TAG = "TUNER_MAIN";

#define AUDIO_SAMPLE_RATE 16000
#define AUDIO_BUFFER_SIZE 1024
static int16_t audio_buffer[AUDIO_BUFFER_SIZE];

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
    
    ESP_LOGI(TAG, "Microphone enabled! Capturing %d Hz...", AUDIO_SAMPLE_RATE);
    
    while(1) {
        esp_err_t ret = esp_codec_dev_read(mic, audio_buffer, sizeof(audio_buffer));
        if (ret == ESP_OK) {
            uint32_t peak = 0;
            for(int i = 0; i < AUDIO_BUFFER_SIZE; i++) {
                uint32_t val = abs(audio_buffer[i]);
                if(val > peak) peak = val;
            }
            
            // Print a simple visual bar based on peak volume (~0 to 32767)
            if (peak > 500) { // slight noise gate
                char bar[32] = {0};
                int bars = (peak * 30) / 32768; // Scale to 30 chars max
                for(int i = 0; i < bars && i < 30; i++) bar[i] = '|';
                ESP_LOGI(TAG, "Peak: %5lu %s", (unsigned long)peak, bar);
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
    
    bsp_display_lock(0);
    lv_obj_t *scr = lv_scr_act();
    lv_obj_set_style_bg_color(scr, lv_color_hex(0x1a1a2e), 0);
    
    lv_obj_t *label = lv_label_create(scr);
    lv_label_set_text(label, "ESP32 Neural Tuner\nHardware OK!");
    lv_obj_set_style_text_color(label, lv_color_hex(0xffffff), 0);
    lv_obj_set_style_text_align(label, LV_TEXT_ALIGN_CENTER, 0);
    lv_obj_center(label);
    
    bsp_display_unlock();
    
    ESP_LOGI(TAG, "Display initialized on ESP-BOX-3.");

    xTaskCreate(audio_capture_task, "audio_task", 4096, NULL, 5, NULL);

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
