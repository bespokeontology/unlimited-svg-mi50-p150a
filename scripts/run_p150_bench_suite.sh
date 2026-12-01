#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
# Runs inside scripts/run_p150_usvg_window.sh (single /dev/tenstorrent acquisition):
# 1. Runs Gate-0 Suite 08 (--self-test) verifying on-device M=1/M=8 speed & >=0.9999 cosine.
# 2. Launches bin/p150_unlimited_svg_worker IPC daemon on /usvg_p150_ipc.
# 3. Runs bin/unlimited_svg_bench --mode p150 (standalone 0 GPU VRAM) AND --mode hybrid (MI50 vision + P150A L1 decoder).
# 4. Gracefully stops bin/p150_unlimited_svg_worker so outer trap immediately restores p150_ernie55_worker.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

MAX_TOKS="${1:-512}"
WLOG="$ROOT/logs/p150_usvg_bench_worker.log"
mkdir -p "$ROOT/logs"

echo "[p150-bench] === Step 1: Gate-0 Suite 08 (--self-test) ==="
./bin/p150_unlimited_svg_worker --weights "$ROOT/weights" --self-test

echo "[p150-bench] === Step 2: Launching p150_unlimited_svg_worker IPC server ==="
./bin/p150_unlimited_svg_worker --weights "$ROOT/weights" --shm /usvg_p150_ipc >"$WLOG" 2>&1 &
WPID=$!
cleanup_w() {
    kill -TERM "$WPID" 2>/dev/null || true
    wait "$WPID" 2>/dev/null || true
}
trap cleanup_w EXIT

READY=0
for _ in $(seq 1 60); do
    if grep -q 'IPC READY on /usvg_p150_ipc' "$WLOG" 2>/dev/null; then
        READY=1
        break
    fi
    if ! kill -0 "$WPID" 2>/dev/null; then
        echo "[p150-bench] Worker exited prematurely:" >&2
        cat "$WLOG" >&2
        exit 1
    fi
    /bin/sleep 0.5
done
if [ "$READY" -ne 1 ]; then
    echo "[p150-bench] Worker did not become READY in 30s" >&2
    cat "$WLOG" >&2
    exit 1
fi
echo "[p150-bench] Worker READY (PID=$WPID)."

echo "[p150-bench] === Step 3: World-First Benchmark --mode p150 (2x Blackhole P150A Standalone, 0 GPU VRAM) ==="
./bin/unlimited_svg_bench --weights "$ROOT/weights" --mode p150 --max-tokens "$MAX_TOKS" --examples-dir "$ROOT/examples" --receipt "$ROOT/artifacts/gate_unlimited_svg_v1_receipt.json"

echo "[p150-bench] === Step 4: World-First Benchmark --mode hybrid + Dense 10K+ Case (MI50 05:00.0 DeepEncoder + 2x P150A L1-SRAM Decoder) ==="
HIP_VISIBLE_DEVICES=3 ./bin/unlimited_svg_bench --weights "$ROOT/weights" --mode hybrid --max-tokens "$MAX_TOKS" --dense-10k --dense-max-tokens 12500 --examples-dir "$ROOT/examples" --receipt "$ROOT/artifacts/gate_unlimited_svg_v1_receipt.json"

echo "[p150-bench] All P150A + Hybrid benchmarks COMPLETE."
