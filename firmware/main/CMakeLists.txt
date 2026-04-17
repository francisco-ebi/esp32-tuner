idf_component_register(SRCS "firmware.c" "dsp_processor.c" "tflite_processor.cpp"
                    INCLUDE_DIRS "."
                    REQUIRES esp-box-3 lvgl esp-dsp
                    EMBED_FILES "../../python/saved_models/lightweight_final_int8.tflite")
