// Tier 3, on-chip bearing-fault inference on a classic ESP32 with TFLite-Micro.
//
// CWRU is pre-recorded, so (honestly, and documented as such) we evaluate against a small set of
// real held-out *test* windows baked into flash by ml/export_test_data.py. The firmware runs the
// 7.3 KB scaled int8 model on-chip over those windows and reports, over the serial monitor:
//   * on-chip accuracy   (should match the PC int8 reference for the esp model, ~0.99)
//   * per-window latency  (microseconds, measured with esp_timer on the chip itself)
//   * tensor-arena high-water mark (the SRAM-fit check this whole tier is gated on)
//
// In the full Tier 2/3 integration the verdict is sent to the phone over BLE; here we focus on the
// measurement deliverables (accuracy / latency / SRAM). See README.md for the BLE notes.

#include <cstdint>

#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "test_data.h"

namespace {

const char* TAG = "cwru";
const char* kClassNames[] = {"normal", "inner_race", "outer_race", "ball"};

// The model's largest intermediate activation is small (~21 KB of tensors total); 40 KB of arena
// leaves comfortable headroom. If AllocateTensors() fails, raise this, but on a classic ESP32
// (~320 KB usable DRAM) this model fits easily, which is the point of the scaled architecture.
constexpr int kArenaSize = 40 * 1024;
alignas(16) uint8_t g_tensor_arena[kArenaSize];

}  // namespace

extern "C" void app_main(void) {
  tflite::InitializeTarget();

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(TAG, "model schema %lu != supported %d", model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  // Exactly the ops this model uses (see ml/export_test_data.py inspection): keeps the binary lean.
  static tflite::MicroMutableOpResolver<7> resolver;
  resolver.AddConv2D();
  resolver.AddExpandDims();
  resolver.AddFullyConnected();
  resolver.AddMaxPool2D();
  resolver.AddMean();
  resolver.AddReshape();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter interpreter(model, resolver, g_tensor_arena, kArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(TAG, "AllocateTensors() failed, increase kArenaSize");
    return;
  }

  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  ESP_LOGI(TAG, "model loaded | arena used: %d / %d bytes",
           (int)interpreter.arena_used_bytes(), kArenaSize);
  ESP_LOGI(TAG, "input bytes: %d | window len: %d | windows: %d",
           (int)input->bytes, kWindowLen, kNumTestWindows);

  int correct = 0;
  int64_t total_us = 0;

  for (int w = 0; w < kNumTestWindows; ++w) {
    // The exported windows are already int8-quantized with the model's input scale/zero-point.
    for (int i = 0; i < kWindowLen; ++i) {
      input->data.int8[i] = kTestWindows[w][i];
    }

    int64_t t0 = esp_timer_get_time();
    if (interpreter.Invoke() != kTfLiteOk) {
      ESP_LOGE(TAG, "Invoke() failed on window %d", w);
      return;
    }
    int64_t dt = esp_timer_get_time() - t0;
    total_us += dt;

    // argmax over the 4 int8 logits.
    int best = 0;
    int8_t best_val = output->data.int8[0];
    for (int c = 1; c < 4; ++c) {
      if (output->data.int8[c] > best_val) {
        best_val = output->data.int8[c];
        best = c;
      }
    }
    bool ok = (best == kTestLabels[w]);
    correct += ok ? 1 : 0;
    ESP_LOGI(TAG, "win %2d: pred=%-10s true=%-10s %-3s (%lld us)",
             w, kClassNames[best], kClassNames[kTestLabels[w]], ok ? "OK" : "X", dt);
  }

  float acc = (float)correct / (float)kNumTestWindows;
  ESP_LOGI(TAG, "================ TIER 3 RESULTS ================");
  ESP_LOGI(TAG, "on-chip accuracy : %d/%d = %.4f", correct, kNumTestWindows, acc);
  ESP_LOGI(TAG, "latency (mean)   : %.3f ms/window", (double)total_us / kNumTestWindows / 1000.0);
  ESP_LOGI(TAG, "model size       : %u bytes", g_model_len);
  ESP_LOGI(TAG, "arena used       : %d bytes", (int)interpreter.arena_used_bytes());
  ESP_LOGI(TAG, "===============================================");

  while (true) {
    vTaskDelay(pdMS_TO_TICKS(10000));
  }
}
