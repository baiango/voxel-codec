#!/bin/zsh
# Train one CNN width on a single region and measure the held-out hybrid
# stream. The model width changes both E and COUT, so each step rebuilds the
# codec with VOXC_CNN_E/VOXC_CNN_COUT and embeds that artifact.
#
#   scripts/cnn_size_sweep.sh
#   WIDTHS=16,32,64 scripts/cnn_size_sweep.sh
#
# Results go to /tmp/cnn_sweep (override with OUT=...). The script restores the
# shipped artifact and the default build on exit.
set -euo pipefail
cd "$(dirname "$0")/.."

REGION=${REGION:-"worlds/New World/dimensions/minecraft/overworld/region/r.0.-1.mca"}
OUT=${OUT:-/tmp/cnn_sweep}
WIDTHS=${WIDTHS:-16,24,32,48,64,96}
CHUNKS=${CHUNKS:-512}
VAL=${VAL:-128}
EPOCHS=${EPOCHS:-5}

mkdir -p "$OUT"
cp assets/cnn_1x32.bin "$OUT/original.bin"
restore() {
    cp "$OUT/original.bin" assets/cnn_1x32.bin
    unset VOXC_CNN_E VOXC_CNN_COUT
    cargo build --release >/dev/null 2>&1 || true
}
trap restore EXIT

csv="$OUT/sweep.csv"
echo "width,model_bytes,val_stream_bytes,encode_ms,decode_ms" > "$csv"

for w in ${(s:,:)WIDTHS}; do
    art="$OUT/cnn_${w}x${w}.bin"
    if [[ ! -f "$art" ]]; then
        echo "== train ${w}x${w} =="
        python3 scripts/train_cnn.py \
            --region "$REGION" --chunks "$CHUNKS" --val "$VAL" --epochs "$EPOCHS" \
            --emb "$w" --cout "$w" --out "$art" --val-out "$OUT/val_slots.txt" \
            > "$OUT/train_${w}.log" 2>&1
        tail -2 "$OUT/train_${w}.log"
    fi
    cp "$art" assets/cnn_1x32.bin
    VOXC_CNN_E=$w VOXC_CNN_COUT=$w cargo build --release >/dev/null 2>&1
    line=$(VOXC_CNN_E=$w VOXC_CNN_COUT=$w \
        VOXC_VAL_DIR="$REGION" VOXC_VAL_SLOTS="$(cat "$OUT/val_slots.txt")" \
        cargo test --release --lib cnn_size_val_stream -- --ignored --nocapture 2>&1 \
        | grep "cnn_size mode=hybrid")
    echo "$line"
    vals=$(echo "$line" | sed -E 's/.*stream_bytes=([0-9]+) encode_ms=([0-9.]+) decode_ms=([0-9.]+).*/\1,\2,\3/')
    bytes=$(wc -c < "$art" | tr -d ' ')
    echo "${w},${bytes},${vals}" >> "$csv"
done

# PAQ-only baseline on the same held-out slots.
cp "$OUT/original.bin" assets/cnn_1x32.bin
VOXC_CNN_E=32 VOXC_CNN_COUT=32 cargo build --release >/dev/null 2>&1
paq=$(VOXC_CNN_E=32 VOXC_CNN_COUT=32 VOXC_VAL_DIR="$REGION" VOXC_VAL_SLOTS="$(cat "$OUT/val_slots.txt")" VOXC_VAL_PAQ=1 \
    cargo test --release --lib cnn_size_val_stream -- --ignored --nocapture 2>&1 \
    | grep "cnn_size mode=paq")
echo "$paq"
echo "paq,$(echo "$paq" | sed -E 's/.*stream_bytes=([0-9]+).*/\1/')" > "$OUT/paq.csv"

cat "$csv"
