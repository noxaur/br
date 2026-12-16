#!/usr/bin/env bash
# Diffuse panel replay: build this tree's CPU br (and Metal br-gpu on macOS), then score the frozen
# tests/panel_parity fixture and the held-out pack in tests/diffuse_replay/heldout through the public CLI.
# Works from a detached checkout or an extracted `git archive`; needs no network, Blender, NumPy or Cycles.
#
#   bash tests/diffuse_replay/replay.sh LABEL [OUT]       (OUT defaults to target/diffuse-replay/LABEL)
#
# Defaults: frozen --case diffuse_panel (FROZEN_CASES="" for every frozen case, or a list of names); every
# held-out case; backends cpu, plus metal on macOS (BACKENDS="cpu" or "metal" to restrict); CONTROLS=1 adds Metal
# BR_ACCEL=linear/bvh, BR_SLICES=1 and --grouped-lights on the frozen and held-out panel checks; STUDY=1 times
# each render process on the frozen diffuse_panel at SPP_LIST (default 16,64,1024), 6 seeds from master 7001.
# Serial; RAYON_NUM_THREADS defaults to 4 and cargo jobs to 2. Steps that fail are recorded and the run goes on.
set -uo pipefail
LABEL=${1:?usage: replay.sh LABEL [OUT]}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${2:-$ROOT/target/diffuse-replay/$LABEL}
SEED=1520157727
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-4}
JOBS=${CARGO_BUILD_JOBS:-2}
OS=$(uname -s)
BACKENDS=${BACKENDS-$([ "$OS" = Darwin ] && echo "cpu metal" || echo cpu)}
mkdir -p "$OUT/bin" || exit 1
OUT=$(cd "$OUT" && pwd)

if command -v shasum > /dev/null; then sumcheck() { shasum -a 256 -c "$@"; }; else sumcheck() { sha256sum -c "$@"; }; fi
(cd "$HERE" && sumcheck SHA256SUMS > /dev/null) || { echo "held-out pack hash mismatch" >&2; exit 1; }

now() { python3 -c 'import time; print(f"{time.monotonic():.3f}")'; }
step() {  # step NAME DIR CMD... -> OUT/NAME.txt with exit code and wall seconds, one line in OUT/summary.txt
  local name=$1 dir=$2 t0 t1 rc w; shift 2
  t0=$(now); (cd "$dir" && "$@") > "$OUT/$name.txt" 2>&1; rc=$?; t1=$(now)
  w=$(python3 -c "print(f'{$t1 - $t0:.2f}')")
  echo "exit $rc wall ${w}s" >> "$OUT/$name.txt"
  echo "$name exit=$rc wall=${w}s" | tee -a "$OUT/summary.txt"
}

{ echo "label $LABEL"; uname -a; [ "$OS" = Darwin ] && { sw_vers; sysctl -n machdep.cpu.brand_string; }
  echo "RAYON_NUM_THREADS=$RAYON_NUM_THREADS backends=$BACKENDS frozen=${FROZEN_CASES-diffuse_panel} controls=${CONTROLS:-0}"
  git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "no git metadata (archive)"; rustc --version; python3 --version
} > "$OUT/env.txt" 2>&1

CPU=$ROOT/target/release/br
METAL=$ROOT/target/metal/release/br-gpu
LIST=""
for b in $BACKENDS; do
  case $b in
    cpu) step build-cpu "$ROOT" cargo build --release --locked -j"$JOBS" --bin br --target-dir target
         LIST="$LIST cpu:$CPU" ;;
    metal) step build-metal "$ROOT" cargo build --release --locked -j"$JOBS" --features metal --bin br-gpu \
             --target-dir target/metal
           LIST="$LIST metal:$METAL" ;;
    *) echo "unknown backend $b" >&2; exit 2 ;;
  esac
done
for x in $CPU $METAL; do [ -x "$x" ] && (cd "$(dirname "$x")" && { shasum -a 256 "$(basename "$x")" 2> /dev/null || sha256sum "$(basename "$x")"; }); done > "$OUT/binaries.sha256"

# Metal controls as wrappers in OUT/bin; argv (scene out w h spp depth seed) passes through unchanged.
wrap() { printf '#!/bin/sh\n%s\nexec "%s" %s "$@"\n' "$2" "$METAL" "$3" > "$OUT/bin/$1"; chmod +x "$OUT/bin/$1"; }
if [ "${CONTROLS:-0}" = 1 ] && case " $BACKENDS " in *" metal "*) true ;; *) false ;; esac; then
  wrap metal-linear "export BR_ACCEL=linear" ""
  wrap metal-bvh "export BR_ACCEL=bvh" ""
  wrap metal-noslice "export BR_SLICES=1" ""
  wrap metal-grouped ":" "--grouped-lights"
  for c in metal-linear metal-bvh metal-noslice metal-grouped; do LIST="$LIST $c:$OUT/bin/$c"; done
fi

FROZEN_CASES=${FROZEN_CASES-diffuse_panel}
FCASE=""; for c in $FROZEN_CASES; do FCASE="$FCASE --case $c"; done
H=$HERE/heldout
for e in $LIST; do
  n=${e%%:*} x=${e#*:}
  [ -x "$x" ] || { echo "$n skipped: no binary" | tee -a "$OUT/summary.txt"; continue; }
  # $FCASE is intentionally unquoted: zero or more "--case NAME" pairs.
  step "$n-frozen" "$ROOT" python3 tests/panel_parity.py "$x" --seed $SEED $FCASE --report "$OUT/$n-frozen.json"
  step "$n-heldout" "$H" python3 tests/panel_parity.py "$x" --seed $SEED --report "$OUT/$n-heldout.json"
  case $n in cpu|metal) step "$n-dark" "$H" python3 dark_check.py . "$x" --seed $SEED --report "$OUT/$n-dark.json" ;; esac
done
if [ "${STUDY:-1}" = 1 ]; then
  for e in $LIST; do
    n=${e%%:*} x=${e#*:}
    case $n in cpu|metal) [ -x "$x" ] && step "$n-study" "$ROOT" python3 "$HERE/study.py" "$ROOT" "$x" \
      "$OUT/$n-study.json" "${SPP_LIST:-16,64,1024}" 6 7001 ;; esac
  done
fi
echo "done: $OUT"
