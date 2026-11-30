#!/usr/bin/env bash
# A/B the voxel-PAQ config search on the same region: global atomic queue
# (default) versus the old static chunk-range split.
set -u
ROOT=${ROOT:-/workspace/voxel-gpu}
REPO=${REPO:-/workspace/voxel-codec}
BIN=$REPO/target/release/voxel-codec
REGION=$ROOT/region
LIB=$ROOT/libpaq_cuda.so
OUT=${OUT:-$ROOT/ab}
GPUS=${GPUS:-2}
SEARCH=${SEARCH:-16}
mkdir -p "$OUT"
: > "$OUT/run.log"
for sched in queue static; do
  echo "=== $sched pack ===" | tee -a "$OUT/run.log"
  "$BIN" pack "$REGION" "$OUT/full_$sched.voxc" \
    --gpu-lib "$LIB" --gpus "$GPUS" --vpaq-search "$SEARCH" \
    --vpaq-search-sched "$sched" > "$OUT/${sched}.log" 2>&1
  echo "$sched pack exit $?" >> "$OUT/run.log"
  echo "=== $sched unpack ===" | tee -a "$OUT/run.log"
  rm -rf "$OUT/decoded_$sched"
  "$BIN" unpack "$OUT/full_$sched.voxc" "$OUT/decoded_$sched" \
    --gpu-lib "$LIB" --gpus "$GPUS" \
    > "$OUT/${sched}_unpack.log" 2>&1
  echo "$sched unpack exit $?" >> "$OUT/run.log"
  echo "=== $sched compare ===" | tee -a "$OUT/run.log"
  "$BIN" compare "$REGION" "$OUT/decoded_$sched" \
    > "$OUT/${sched}_compare.log" 2>&1
  echo "$sched compare exit $?" >> "$OUT/run.log"
done
sha256sum "$OUT/full_queue.voxc" "$OUT/full_static.voxc" > "$OUT/sha256.txt"
ls -l "$OUT/full_queue.voxc" "$OUT/full_static.voxc" >> "$OUT/run.log"
echo "done" >> "$OUT/run.log"
