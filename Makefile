CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
NVCCFLAGS ?= -O3 -std=c++17
build/br: src/br.cpp src/textures.h src/screen.inc src/overlay.inc src/normal.inc src/bump.inc | build
	$(CXX) $(CXXFLAGS) -pthread $< -o $@
build/br-metal: src/metal.mm src/device.h src/textures.h src/screen.inc src/overlay.inc src/normal.inc src/bump.inc src/device_types.h src/gpu_bvh.h src/trace.metal.inc | build
	$(CXX) $(CXXFLAGS) -fobjc-arc -framework Foundation -framework Metal $< -o $@
build/br-cuda: src/cuda.cu src/cuda_bvh.cu src/cuda_trace.cuh src/device.h src/textures.h src/screen.inc src/overlay.inc src/normal.inc src/bump.inc src/device_types.h src/gpu_bvh.h | build
	nvcc $(NVCCFLAGS) $(filter %.cu,$^) -o $@
build:
	mkdir -p $@

.PHONY: references check
references: | build
	blender -b -t 4 --python-exit-code 1 -P tests/reference.py
	for scene in room offset; do blender -b build/$$scene.blend --python-exit-code 1 -P tools/export_blender.py -- build/$$scene.br || exit 1; done
check: build/br references
	python3 tests/verify.py build/br
	python3 tests/inputs.py build/br
	python3 tests/bump_exports.py
