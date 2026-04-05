idf_component_register(SRCS "firmware.c" "dsp_processor.c"
                    INCLUDE_DIRS "."
                    REQUIRES esp-box-3 lvgl esp-dsp)
