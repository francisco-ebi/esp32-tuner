idf_component_register(SRCS "firmware.c" "dsp_processor.c" "tflite_processor.cpp"
                    INCLUDE_DIRS "."
                    REQUIRES esp-box-3 lvgl esp-dsp
                    EMBED_FILES "../../python/saved_models/guitar_model_int8.tflite"
                                "../../python/saved_models/ukulele_model_int8.tflite")
