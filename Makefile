# Use separate Cargo output directories so concurrent builds cannot swap backends.
# install_exe copies to a unique temporary file beside the target and renames it into place. Overwriting the
# file in place (cp -f) changes the executable under renderers already running from it, which macOS kills with
# SIGKILL; a rename leaves them on the old file. The temporary file is removed if any step fails.
install_exe = tmp=$$(mktemp '$(dir $(2)).$(notdir $(2)).XXXXXX') \
	&& { cp '$(1)' "$$tmp" && chmod 755 "$$tmp" && mv -f "$$tmp" '$(2)'; } \
	|| { status=$$?; rm -f "$$tmp"; exit $$status; }
.PHONY: build/br build/br-cuda build/br-metal fmt
build/br: | build
	cargo build --release --locked --bin br --target-dir target
	@$(call install_exe,target/release/br,$@)

build/br-cuda: | build
	cargo build --release --locked --features cuda --bin br-gpu --target-dir target/cuda
	@$(call install_exe,target/cuda/release/br-gpu,$@)

build/br-metal: | build
	cargo build --release --locked --features metal --bin br-gpu --target-dir target/metal
	@$(call install_exe,target/metal/release/br-gpu,$@)

# cargo-fmt does not yet understand Cargo's preview edition metadata.
# RUSTFMT_FLAGS=--check verifies without rewriting (used by make test).
fmt:
	rustfmt --edition 2024 $(RUSTFMT_FLAGS) build.rs src/lib.rs src/cpu/main.rs src/gpu/main.rs

build:
	mkdir -p $@

.PHONY: references check check-cuda check-metal cuda-preflight test hooks
BLENDER ?= blender

# Public black-box smoke tests: only the CLI, exporter and rendered images, never renderer internals.
# make test, make check and make check-cuda run them on build/br after tools/check.py; make check-cuda also on build/br-cuda.
# Each failure is saved as ARTIFACTS/FAMILY-NAME-SEED-INDEX-RANDOM/failure.json with the reduced scene, commands and stderr,
# and the FAIL line prints the exact replay command. BLACKBOX_FLAGS adds tests/blackbox.py options, e.g. --only NAME.
# BR, ARTIFACTS and REPLAY may contain spaces; recipes single-quote them for the shell.
.PHONY: blackbox blackbox-extended blackbox-replay blackbox-cuda blackbox-metal
PYTHON ?= python3
BLACKBOX_FLAGS ?=
ARTIFACTS ?= build/blackbox-failures
# blackbox-extended draws a fresh seed each run unless SEED=N is set; the echoed command shows it for reruns.
SEED := $(or $(SEED),$(shell date +%s))
shell_quote = '$(subst ','\'',$(1))'
blackbox_on = $(PYTHON) tests/blackbox.py $(call shell_quote,$(1)) --artifacts $(call shell_quote,$(ARTIFACTS)) $(BLACKBOX_FLAGS) \
	&& $(PYTHON) tests/camera_shift.py $(call shell_quote,$(1))

# Each target below runs tools/check.py, which is silent on success and prints each failure with a fix.
# CHECK_FLAGS=--verbose also lists passing and skipped steps.
# Fast regression checks on build/br, the public Sun, area light, portal and water gates (their Blender parts are
# skipped with a reason when Blender is missing), then the black-box smoke tests. GPU backends this machine can
# run (Metal on an Apple silicon Mac, CUDA where tools/cuda_preflight.py passes) are built and get the public
# gates too, one at a time through the shared br queue; BR_TEST_GPU=none|metal|cuda|metal,cuda overrides that.
# On Omarchy, the controller, nothing builds or tests locally: only tools/test_workers.py dispatches to workers.
# Elsewhere tools/test_workers.py then runs the affected backend checks on reachable remote workers.
# See python3 tools/check.py --list.
test:
	@role=$$($(PYTHON) tools/check.py --role) || exit $$?; \
	if [ "$$role" = controller ]; then \
		echo "make test: this machine is the controller (Omarchy); no local builds or tests, dispatching to workers"; \
	else \
		ARTIFACTS=$(call shell_quote,$(ARTIFACTS)) $(PYTHON) tools/check.py --verbose $(CHECK_FLAGS) \
			&& $(call blackbox_on,build/br); \
	fi
	@$(PYTHON) tools/test_workers.py

# make test strictly, plus fresh Cycles references and tests/verify.py. Needs NumPy and Blender.
check:
	@python3 tools/check.py --full $(CHECK_FLAGS)
	@$(call blackbox_on,build/br)

# The CUDA preflight first, then make check plus build/br-cuda with inputs, verify, cuda_dense and cuda_fp64 on it.
# One recipe, so make -j cannot start the CUDA build or references before the preflight passes.
check-cuda:
	@python3 tools/check.py --cuda $(CHECK_FLAGS)
	@$(call blackbox_on,build/br)
	@$(call blackbox_on,build/br-cuda)

# Build this checkout's HEAD commit on the Mac and run its Metal checks there (inputs, slices, dense traversal).
# Works from Omarchy through BR_MAC_HOST or a connected Mac worker (python3 tools/job_reverse.py connect on the Mac).
# CHECK_FLAGS=--verbose also shows routing and each step.
check-metal:
	@./br run --device mac --backend metal --check $(filter --verbose,$(CHECK_FLAGS))

# Run make test before every git push from this clone. Refuses to replace existing hooks.
hooks:
	@sh tools/install-hooks.sh

# Only the black-box smoke tests: make blackbox, or BR=build/br-cuda or BR=build/br-metal for a GPU backend.
# BR=build/br, build/br-cuda or build/br-metal is built first; any other BR is used as it is.
BR ?= build/br
br_build = $(filter build/br build/br-cuda build/br-metal,$(BR))
blackbox: $(br_build)
	@$(call blackbox_on,$(BR))

blackbox-cuda:
	@$(MAKE) -s --no-print-directory blackbox BR=build/br-cuda

blackbox-metal:
	@$(MAKE) -s --no-print-directory blackbox BR=build/br-metal

# 20 cases per property and 60 per fuzzer for one seed, then camera_shift.py.
blackbox-extended: $(br_build)
	$(PYTHON) tests/blackbox.py $(call shell_quote,$(BR)) --extended --seed $(call shell_quote,$(SEED)) \
		--artifacts $(call shell_quote,$(ARTIFACTS)) $(BLACKBOX_FLAGS)
	@$(PYTHON) tests/camera_shift.py $(call shell_quote,$(BR))

# Rerun one reduced failure on the same revision:
# make blackbox-replay REPLAY=build/blackbox-failures/FAMILY-NAME-SEED-INDEX-RANDOM/failure.json (add BR= for another backend).
blackbox-replay: $(br_build)
	@test -n $(call shell_quote,$(REPLAY)) || { echo "make blackbox-replay: set REPLAY=PATH/failure.json from $(ARTIFACTS)" >&2; exit 2; }
	$(PYTHON) tests/blackbox.py $(call shell_quote,$(BR)) --replay $(call shell_quote,$(REPLAY)) $(BLACKBOX_FLAGS)

.PHONY: ingestion
# Scene packages: capture, verify, replay, refusals and seeded corruption (docs/ingestion.md). Needs Blender 5.3.
# INGESTION_FLAGS adds tests/ingestion.py options, e.g. --extended, --seed N or --only roundtrip.
ingestion: $(br_build)
	$(PYTHON) tests/ingestion.py --br $(call shell_quote,$(BR)) $(INGESTION_FLAGS)

cuda-preflight:
	@python3 tools/cuda_preflight.py

references: | build
	$(BLENDER) -b -t 4 --python-exit-code 1 -P tests/reference.py
	for scene in room offset; do $(BLENDER) -b build/$$scene.blend --python-exit-code 1 -P tools/export_blender.py -- build/$$scene.br || exit 1; done

.PHONY: corpus-farm
# Send the expanded public corpus to trusted workers: Blender export, Cycles reference, CPU and CUDA renders there,
# Metal here. Only pinned inputs from corpus/sources.json leave this machine (docs/corpus.md). CORPUS_FLAGS adds
# tools/corpus.py options, e.g. --plan, --device pc1 or --farm-only.
corpus-farm:
	$(PYTHON) tools/corpus.py run --expanded --farm --backend cpu --backend cuda --backend metal $(CORPUS_FLAGS)

.PHONY: parity
# Run the public feature matrix. On the controller only dispatch public worker fixtures.
parity:
	@role=$$($(PYTHON) tools/check.py --role) || exit $$?; \
	if [ "$$role" = controller ]; then \
		$(PYTHON) tools/test_workers.py --all --report build/parity/workers.json; \
	else \
		$(PYTHON) tools/parity.py $(PARITY_FLAGS); \
	fi
