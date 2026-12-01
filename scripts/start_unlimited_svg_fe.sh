#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
# Start Unlimited-SVG Pure-C++17 HTTP/SSE Studio on 127.0.0.1:8054
# Default: --backend mi50 isolated to 0000:05:00.0 (HIP_VISIBLE_DEVICES=3, co-resident alongside :8052).

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

exec "$ROOT/bin/unlimited_svg_fe" \
  --host "${USVG_HOST:-127.0.0.1}" \
  --port "${USVG_PORT:-8054}" \
  --weights "${USVG_WEIGHTS:-$ROOT/weights}" \
  --backend "${USVG_BACKEND:-mi50}" \
  --precision "${USVG_PRECISION:-bf16}" \
  --pci-bus "${USVG_PCI_BUS:-0000:05:00.0}" \
  "$@"
