#!/usr/bin/env bash
# Run property tests and Kani proofs inside a CPU- and memory-capped cgroup.
#
# Usage: scripts/verify-bounded.sh [proptest|kani|all]   (default: all)
#
# Limits (override through the environment):
#   MEM_MAX      cgroup memory cap, the whole job is killed above it   (default 4G)
#   CPU_QUOTA    cgroup CPU cap, 100% = one core                       (default 400%)
#   JOBS         cargo build jobs and rayon worker threads             (default 4)
#   TIME_LIMIT   wall-clock limit per step                             (default 20m)
#   PROPTEST_CASES  cases per property that does not set its own count (default 256)
set -euo pipefail

MEM_MAX="${MEM_MAX:-4G}"
CPU_QUOTA="${CPU_QUOTA:-400%}"
JOBS="${JOBS:-4}"
TIME_LIMIT="${TIME_LIMIT:-20m}"
what="${1:-all}"

cd "$(dirname "$0")/.."

# MemorySwapMax=0 makes the cap hard: the job is killed instead of swapping.
bounded() {
    systemd-run --user --scope --quiet \
        -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 -p CPUQuota="$CPU_QUOTA" \
        -- env RAYON_NUM_THREADS="$JOBS" timeout "$TIME_LIMIT" "$@"
}

if [[ "$what" == proptest || "$what" == all ]]; then
    bounded cargo test --workspace -j "$JOBS" -- --test-threads="$JOBS"
fi

if [[ "$what" == kani || "$what" == all ]]; then
    # One harness at a time: CBMC memory use is the bottleneck, not cores.
    bounded cargo kani -p serrf
fi
