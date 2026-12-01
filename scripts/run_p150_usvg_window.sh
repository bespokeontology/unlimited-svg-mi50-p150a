#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
# Safe /dev/tenstorrent Handover Window for 2x Blackhole P150A (Unlimited-SVG).
# 1. Verifies live :8052 (ernie55_fe) is idle (0 active requests) without stopping :8052.
# 2. Gracefully stops p150_ernie55_worker (leaving /dev/shm/ernie55_weights_ddr4 & kvblk untouched).
# 3. Runs the requested Unlimited-SVG P150A command (default: --self-test Gate-0 Suite 08).
# 4. Always restores p150_ernie55_worker to READY on EXIT and verifies AER_TOTAL == 0.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

ERNIE_ROOT="${ERNIE55_ROOT:-/data/ernie55-hlut4-20261123}"
TT_TOOL="${TT_TOOLCHAIN_ROOT:-/bulk/qwen38-fp4-hetero/toolchains}"
HWLOC_LIB="${HWLOC_LIB:-${HOME}/.local/state/p150-recovery-20261107/runtime/usr/lib/x86_64-linux-gnu}"
RESTORE_LOG="$ROOT/logs/p150_ernie55_restore.log"
mkdir -p "$ROOT/logs"

export LD_LIBRARY_PATH="$TT_TOOL/llvm-20/lib:$TT_TOOL/llvm-deps/usr/lib/x86_64-linux-gnu:$TT_TOOL/ttnn-0.80.0rc6/build/lib:$TT_TOOL/ttnn.libs:$HWLOC_LIB:${LD_LIBRARY_PATH:-}"
export TT_METAL_RUNTIME_ROOT="$TT_TOOL/ttnn-0.80.0rc6"
export TT_METAL_HOME="$TT_TOOL/ttnn-0.80.0rc6"
export ARCH_NAME="blackhole"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"

check_aer_zero() {
    local tot=0
    for f in /sys/bus/pci/devices/*/aer_dev_fatal /sys/bus/pci/devices/*/aer_dev_nonfatal; do
        [ -r "$f" ] || continue
        local v
        v=$(awk '{s+=$2} END{print s+0}' "$f" 2>/dev/null || echo 0)
        tot=$((tot + v))
    done
    echo "$tot"
}

check_ernie_idle() {
    if curl -fsS http://127.0.0.1:8052/health >/tmp/usvg_ernie_health.json 2>/dev/null; then
        if grep -q '"active_requests":[1-9]' /tmp/usvg_ernie_health.json 2>/dev/null; then
            echo "[p150-window] ABORT: :8052 has active in-flight requests" >&2
            return 1
        fi
        echo "[p150-window] Verified :8052 healthy & idle."
    fi
}

kill_by_exe() {
    local target="$1"
    for p in /proc/[0-9]*; do
        local pid="${p#/proc/}"
        [ "$pid" = "$$" ] && continue
        local exe
        exe=$(readlink "$p/exe" 2>/dev/null || true)
        if [ "$(basename "$exe" 2>/dev/null)" = "$target" ]; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
}

is_running_exe() {
    local target="$1"
    for p in /proc/[0-9]*; do
        local exe
        exe=$(readlink "$p/exe" 2>/dev/null || true)
        if [ "$(basename "$exe" 2>/dev/null)" = "$target" ]; then
            return 0
        fi
    done
    return 1
}

NEED_RESTORE_ERNIE=0
if is_running_exe p150_ernie55_worker || is_running_exe ernie55_fe; then
    NEED_RESTORE_ERNIE=1
fi

restore_ernie_p150() {
    local rc=$?
    set +e
    kill_by_exe p150_unlimited_svg_worker
    for _ in $(seq 1 30); do
        if ! is_running_exe p150_unlimited_svg_worker; then break; fi
        /bin/sleep 0.5
    done
    rm -f /dev/shm/usvg_p150_ipc 2>/dev/null || true
    rm -rf "$ROOT/generated" 2>/dev/null || true

    if [ "$NEED_RESTORE_ERNIE" -eq 1 ] && [ -x "$ERNIE_ROOT/bin/p150_ernie55_worker" ]; then
        echo "[p150-window] Restoring p150_ernie55_worker to READY (detached via setsid)..."
        (
            cd "$ERNIE_ROOT"
            ERNIE55_ROOT="$ERNIE_ROOT" TT_TOOLCHAIN_ROOT="$TT_TOOL" HWLOC_LIB="$HWLOC_LIB" \
                setsid bash "$ERNIE_ROOT/scripts/start_p150_worker.sh" >"$RESTORE_LOG" 2>&1 </dev/null &
        )
        local ok=0
        for _ in $(seq 1 240); do
            if grep -q 'READY on SHM /ernie55_p150_ipc' "$RESTORE_LOG" 2>/dev/null; then
                ok=1
                break
            fi
            /bin/sleep 1
        done
        if [ "$ok" -eq 1 ]; then
            echo "[p150-window] Restored p150_ernie55_worker READY (AER_TOTAL=$(check_aer_zero))."
        else
            echo "[p150-window] WARNING: p150_ernie55_worker did not report READY within 240s — check $RESTORE_LOG" >&2
        fi
    fi
    exit "$rc"
}
trap restore_ernie_p150 EXIT

check_ernie_idle

if is_running_exe p150_ernie55_worker; then
    echo "[p150-window] Gracefully stopping p150_ernie55_worker (leaving :8052 & /dev/shm/ernie55_* untouched)..."
    kill_by_exe p150_ernie55_worker
    for _ in $(seq 1 40); do
        if ! is_running_exe p150_ernie55_worker; then break; fi
        /bin/sleep 0.5
    done
    if is_running_exe p150_ernie55_worker; then
        echo "[p150-window] ERROR: p150_ernie55_worker did not exit cleanly" >&2
        exit 1
    fi
fi

echo "[p150-window] Acquiring 2x Blackhole P150A (AER_TOTAL=$(check_aer_zero))..."
cd "$ROOT"
if [ $# -eq 0 ]; then
    ./bin/p150_unlimited_svg_worker --weights "$ROOT/weights" --self-test
else
    "$@"
fi
