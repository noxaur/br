# Use separate Cargo output directories so concurrent builds cannot swap backends.
.PHONY: build/br build/br-cuda build/br-metal fmt
build/br: | build
	cargo build --release --locked --bin br --target-dir target
	cp -f target/release/br $@

build/br-cuda: | build
	cargo build --release --locked --features cuda --bin br-gpu --target-dir target/cuda
	cp -f target/cuda/release/br-gpu $@

build/br-metal: | build
	cargo build --release --locked --features metal --bin br-gpu --target-dir target/metal
	cp -f target/metal/release/br-gpu $@

# cargo-fmt does not yet understand Cargo's preview edition metadata.
fmt:
	rustfmt --edition 2024 build.rs src/lib.rs src/main.rs src/gpu.rs

build:
	mkdir -p $@

.PHONY: references check cuda-preflight
cuda-preflight:
	python3 tools/cuda_preflight.py
references: | build
	blender -b -t 4 --python-exit-code 1 -P tests/reference.py
	for scene in room offset; do blender -b build/$$scene.blend --python-exit-code 1 -P tools/export_blender.py -- build/$$scene.br || exit 1; done
check: build/br references
	python3 tests/verify.py build/br
	python3 tests/inputs.py build/br
	python3 tests/bump_exports.py
	python3 tests/volume_exports.py
