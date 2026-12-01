# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 / gfx906 HIP / Blackhole P150A C++20 TT-Metalium Build System
# Model: baidu/Unlimited-SVG (3.34B total / ~0.5B active MoE). Zero Python anywhere.

CXX      ?= g++
HIPCC    ?= /opt/rocm/bin/hipcc
GCC_DIR  ?= /usr/lib/gcc/x86_64-linux-gnu/11

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
CXXFLAGS := -std=c++17 -O3 -march=native -fopenmp -pthread -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP)
HIPFLAGS := --gcc-install-dir=$(GCC_DIR) -fPIC -std=c++17 -O3 --offload-arch=gfx906 -fno-gpu-rdc \
            -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-command-line-argument $(PREFIX_MAP)

ROCM_INC := -I/opt/rocm/include -Isrc -Imi50 -Ip150
ROCM_LIB := -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -lpcre2-8 -lz -ldl -fopenmp -pthread -lrt

BUILD := build
BIN   := bin

CORE_OBJS := $(BUILD)/usvg_tokenizer.o \
             $(BUILD)/usvg_kernels.o \
             $(BUILD)/usvg_mi50_runtime.o

BINS := $(BIN)/usvg_verify_unit \
        $(BIN)/unlimited_svg_fe \
        $(BIN)/unlimited_svg_bench \
        $(BIN)/unlimited_svg_chart_gen \
        $(BIN)/unlimited_svg_sanitize_verifier

.PHONY: all p150 audit-gfx906 verify-unit clean

all: $(BINS)

$(BUILD) $(BIN):
	@mkdir -p $(BUILD) $(BIN)

$(BUILD)/usvg_tokenizer.o: src/usvg_tokenizer.cpp src/usvg_tokenizer.hpp src/usvg_json.hpp src/usvg_config.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

$(BUILD)/usvg_kernels.o: mi50/usvg_kernels.hip mi50/usvg_kernels.hpp | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -c $< -o $@

$(BUILD)/usvg_mi50_runtime.o: mi50/usvg_mi50_runtime.cpp mi50/usvg_mi50_runtime.hpp mi50/usvg_kernels.hpp \
                              src/usvg_config.hpp src/usvg_hlut4.hpp src/usvg_image.hpp src/usvg_safetensors.hpp \
                              src/usvg_spec_draft.hpp src/usvg_svg_eval.hpp src/usvg_tokenizer.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) -c $< -o $@

$(BIN)/usvg_verify_unit: tools/usvg_verify_unit.cpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/unlimited_svg_fe: tools/unlimited_svg_fe.cpp src/usvg_p150_client.hpp p150/usvg_p150_shm.hpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/unlimited_svg_bench: tools/unlimited_svg_bench.cpp src/usvg_p150_client.hpp p150/usvg_p150_shm.hpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/unlimited_svg_chart_gen: tools/unlimited_svg_chart_gen.cpp src/usvg_image.hpp src/usvg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -lz -ldl -pthread -o $@

$(BIN)/unlimited_svg_sanitize_verifier: tools/unlimited_svg_sanitize_verifier.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -pthread -o $@

audit-gfx906: | $(BUILD)
	@echo "[audit-gfx906] Dumping gfx906 ISA for mi50/usvg_kernels.hip..."
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -S --cuda-device-only mi50/usvg_kernels.hip -o $(BUILD)/usvg_kernels_gfx906.s
	@KCNT=$$(grep -c 'amdhsa_private_segment_fixed_size' $(BUILD)/usvg_kernels_gfx906.s); \
	 NZ=$$(grep 'amdhsa_private_segment_fixed_size' $(BUILD)/usvg_kernels_gfx906.s | grep -vc ' 0$$' || true); \
	 TRIG=$$(grep -Ec 'v_sin_f32|v_cos_f32' $(BUILD)/usvg_kernels_gfx906.s || true); \
	 SLC=$$(grep -Ec '\bslc\b' $(BUILD)/usvg_kernels_gfx906.s || true); \
	 SPILL=$$(grep -Ec 'scratch_load|scratch_store|s_mov_b32 flat_scratch' $(BUILD)/usvg_kernels_gfx906.s || true); \
	 FDOT2=$$(grep -c 'v_dot2_f32_f16' $(BUILD)/usvg_kernels_gfx906.s || true); \
	 PYCNT=$$(find . -maxdepth 4 -name '*.py' | wc -l); \
	 echo "[audit-gfx906] kernels=$$KCNT nonzero_scratch=$$NZ spills=$$SPILL hw_trig=$$TRIG slc=$$SLC fdot2=$$FDOT2 py_files=$$PYCNT"; \
	 test "$$NZ" -eq 0 && test "$$TRIG" -eq 0 && test "$$SLC" -eq 0 && test "$$SPILL" -eq 0 && test "$$PYCNT" -eq 0
	@echo "[audit-gfx906] PASS (100% zero-scratch, 0 spills, 0 trig, 0 slc, 0 .py files)"

p150: | $(BIN)
	bash p150/build.sh

verify-unit: $(BIN)/usvg_verify_unit
	./$(BIN)/usvg_verify_unit

clean:
	rm -rf $(BUILD)/*.o $(BUILD)/*.s $(BIN)/*
