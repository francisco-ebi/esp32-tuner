#include "tflite_processor.h"
#include <new>
#include "esp_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

// From EMBED_FILES in CMakeLists.txt
extern const unsigned char guitar_model_data[] asm("_binary_guitar_model_int8_tflite_start");
extern const unsigned char ukulele_model_data[] asm("_binary_ukulele_model_int8_tflite_start");

static const char* TAG = "TFLITE";

constexpr int kTensorArenaSize = 60 * 1024;
__attribute__((aligned(16)))
static uint8_t tensor_arena[kTensorArenaSize];

static const tflite::Model* model = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output_pitch = nullptr;
static TfLiteTensor* output_cents = nullptr;

static tflite::MicroMutableOpResolver<12> resolver;
static uint8_t interpreter_buffer[sizeof(tflite::MicroInterpreter)];

void tflite_processor_init(void) {
    tflite::InitializeTarget();




    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddReshape();
    resolver.AddAveragePool2D();
    resolver.AddMaxPool2D();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddRelu();
    resolver.AddAdd();
    resolver.AddMul();

    tflite_processor_switch_model(0); // Default to Guitar model
}

void tflite_processor_switch_model(int instrument_id) {
    if (instrument_id == 0) {
        model = tflite::GetModel(guitar_model_data);
    } else {
        model = tflite::GetModel(ukulele_model_data);
    }
    
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model schema mismatch");
        return;
    }

    if (interpreter) {
        interpreter->~MicroInterpreter();
    }
    
    interpreter = new (interpreter_buffer) tflite::MicroInterpreter(
        model, resolver, tensor_arena, kTensorArenaSize);

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors() failed");
        return;
    }

    input = interpreter->input(0);
    TfLiteTensor* out0 = interpreter->output(0);
    TfLiteTensor* out1 = interpreter->output(1);
    
    if (out0->bytes > out1->bytes) {
        output_pitch = out0;
        output_cents = out1;
    } else {
        output_pitch = out1;
        output_cents = out0;
    }

    ESP_LOGI(TAG, "TFLite model loaded successfully!");
    ESP_LOGI(TAG, "Input Type: %d, Pitch Type: %d, Cents Type: %d", input->type, output_pitch->type, output_cents->type);
}

int tflite_processor_invoke(const float *mel_features, float *out_cents) {
    if (!interpreter) return -1;

    // The input was quantized to INT8! We must quantize the floats.
    if (input->type == kTfLiteInt8) {
        float scale = input->params.scale;
        int zero_point = input->params.zero_point;
        
        for (int i = 0; i < 64; i++) {
            int32_t val = (int32_t)(mel_features[i] / scale) + zero_point;
            if (val > 127) val = 127;
            if (val < -128) val = -128;
            input->data.int8[i] = (int8_t)val;
        }
    } else {
        // Fallback for float
        for (int i = 0; i < 64; i++) {
            input->data.f[i] = mel_features[i];
        }
    }

    if (interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "Error invoking TFLite");
        *out_cents = 0.0f;
        return -1;
    }

    // Find argmax for pitch
    int max_idx = 0;
    if (output_pitch->type == kTfLiteInt8) {
        int8_t max_val = -128;
        int output_len = output_pitch->bytes;
        for (int i = 0; i < output_len; i++) {
            if (output_pitch->data.int8[i] > max_val) {
                max_val = output_pitch->data.int8[i];
                max_idx = i;
            }
        }
    } else {
        float max_val = -9999.0f;
        int output_len = output_pitch->bytes / 4;
        for (int i = 0; i < output_len; i++) {
            if (output_pitch->data.f[i] > max_val) {
                max_val = output_pitch->data.f[i];
                max_idx = i;
            }
        }
    }

    // Decouple cents
    if (output_cents) {
        if (output_cents->type == kTfLiteInt8) {
            float scale = output_cents->params.scale;
            int zero_point = output_cents->params.zero_point;
            *out_cents = (output_cents->data.int8[0] - zero_point) * scale;
        } else {
            *out_cents = output_cents->data.f[0];
        }
    } else {
        if (out_cents) *out_cents = 0.0f;
    }

    return max_idx;
}
