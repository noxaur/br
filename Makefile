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
# RUSTFMT_FLAGS=--check verifies without rewriting (used by make test).
fmt:
	rustfmt --edition 2024 $(RUSTFMT_FLAGS) build.rs src/lib.rs src/main.rs src/gpu.rs

build:
	mkdir -p $@

.PHONY: references check check-cuda check-metal cuda-preflight test hooks
BLENDER ?= blender

# Each target below runs tools/check.py, which is silent on success and prints each failure with a fix.
# CHECK_FLAGS=--verbose also lists passing and skipped steps.
# Fast CPU-only regression checks; no GPU or CUDA. See python3 tools/check.py --list.
test:
	@python3 tools/check.py $(CHECK_FLAGS)

# make test strictly, plus fresh Cycles references and tests/verify.py. Needs NumPy and Blender.
check:
	@python3 tools/check.py --full $(CHECK_FLAGS)

# The CUDA preflight first, then make check plus build/br-cuda with inputs, verify, cuda_dense and cuda_fp64 on it.
# One recipe, so make -j cannot start the CUDA build or references before the preflight passes.
check-cuda:
	@python3 tools/check.py --cuda $(CHECK_FLAGS)

# Build this checkout's HEAD commit on the Mac and run its Metal checks there (inputs, slices, dense traversal).
# Works from Omarchy through BR_MAC_HOST or a connected Mac worker (python3 tools/job_reverse.py connect on the Mac).
# CHECK_FLAGS=--verbose also shows routing and each step.
check-metal:
	@./br run --device mac --backend metal --check $(filter --verbose,$(CHECK_FLAGS))

# Run make test before every git push from this clone. Refuses to replace existing hooks.
hooks:
	@sh tools/install-hooks.sh

cuda-preflight:
	@python3 tools/cuda_preflight.py

references: | build
	$(BLENDER) -b -t 4 --python-exit-code 1 -P tests/reference.py
	for scene in room offset; do $(BLENDER) -b build/$$scene.blend --python-exit-code 1 -P tools/export_blender.py -- build/$$scene.br || exit 1; done
