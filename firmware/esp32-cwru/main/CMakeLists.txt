idf_component_register(
    SRCS "main.cc" "model_data.cc" "test_data.cc"
    INCLUDE_DIRS "."
    REQUIRES esp-tflite-micro
)
