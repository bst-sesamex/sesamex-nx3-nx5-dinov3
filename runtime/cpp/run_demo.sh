#!/bin/sh
set -e
cd "$(dirname "$0")"
CHIP=$(echo "${1:-c1200}" | tr '[:upper:]' '[:lower:]')
if [ -n "${BSNN_ROOT:-}" ]; then
  export LD_LIBRARY_PATH="$BSNN_ROOT/lib:$LD_LIBRARY_PATH"
fi
M="../../model/$CHIP"
BIN="build-$CHIP"
"./$BIN/dinov3_infer" \
  --part1 "$M/dinov3_vits16_part1-$CHIP/dinov3_vits16_part1.meta" \
  --part2 "$M/dinov3_vits16_part2-$CHIP/dinov3_vits16_part2.meta" \
  --out "./out_cpp" \
  -v \
  ../../test_data/sample.jpg
