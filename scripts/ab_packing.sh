#!/usr/bin/env bash
# A/B the runtime warp packing against the flat (config, chunk) mapping on the
# same region. Both runs use the same scheduler and candidate set, so the two
# archives must be byte-identical; the logs show which packing was faster.
set -u
ROOT=${ROOT:-/workspace/voxel-gpu}
REPO=${REPO:-/workspace/voxel-codec}
BIN=$REPO/target/release/voxel-codec
REGION=$ROOT/region
LIB=$ROOT/libpaq_cuda.so
OUT=${OUT:-$ROOT/ab_packing}
GPUS=${GPUS:-2}
SEARCH=${SEARCH:-16}
mkdir -p "$OUT"
: > "$OUT/run.log"
for pack in packed flat; do
  echo "=== $pack pack ===" | tee -a "$OUT/run.log"
  VOXC_VPAQ_SEARCH_PACK=$pack "$BIN" pack "$REGION" "$OUT/full_$pack.voxc" \
    --gpu-lib "$LIB" --gpus "$GPUS" --vpaq-search "$SEARCH" \
    > "$OUT/${pack}.log" 2>&1
  echo "$pack pack exit $?" >> "$OUT/run.log"
  echo "=== $pack unpack ===" | tee -a "$OUT/run.log"
  rm -rf "$OUT/decoded_$pack"
  "$BIN" unpack "$OUT/full_$pack.voxc" "$OUT/decoded_$pack" \
    --gpu-lib "$LIB" --gpus "$GPUS" \
    > "$OUT/${pack}_unpack.log" 2>&1
  echo "$pack unpack exit $?" >> "$OUT/run.log"
  echo "=== $pack compare ===" | tee -a "$OUT/run.log"
  "$BIN" compare "$REGION" "$OUT/decoded_$pack" \
    > "$OUT/${pack}_compare.log" 2>&1
  echo "$pack compare exit $?" >> "$OUT/run.log"
done
sha256sum "$OUT/full_packed.voxc" "$OUT/full_flat.voxc" > "$OUT/sha256.txt"
ls -l "$OUT/full_packed.voxc" "$OUT/full_flat.voxc" >> "$OUT/run.log"
echo "done" >> "$OUT/run.log"
