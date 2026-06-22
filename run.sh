#!/usr/bin/env bash
#
# End-to-end driver for the CUDA at Scale batch image pipeline.
#
#   1. Builds the binary with make.
#   2. Generates ~300 synthetic input images if data/input is empty.
#   3. Runs the GPU pipeline over the whole input directory.
#   4. Saves the console output to proof/run_log.txt as an execution artifact.
#
# Usage:
#   ./run.sh                 # default: op=edges over data/input
#   ./run.sh sobel           # choose an operation: grayscale|blur|sobel|edges
#   ./run.sh edges 500       # operation plus number of images to generate

set -euo pipefail
cd "$(dirname "$0")"

OP="${1:-edges}"
COUNT="${2:-300}"
INPUT_DIR="data/input"
OUTPUT_DIR="data/output"
LOG="proof/run_log.txt"

echo "==> Building project"
make

# Generate the dataset only when the input directory has no images yet.
if [ -z "$(find "$INPUT_DIR" -maxdepth 1 -type f -name '*.png' 2>/dev/null)" ]; then
  echo "==> Generating $COUNT synthetic images"
  python3 scripts/generate_dataset.py --count "$COUNT" --output "$INPUT_DIR"
else
  echo "==> Reusing existing images in $INPUT_DIR"
fi

mkdir -p "$OUTPUT_DIR" proof

echo "==> Running pipeline (op=$OP)"
./bin/batch_image_pipeline \
  --input "$INPUT_DIR" \
  --output "$OUTPUT_DIR" \
  --op "$OP" | tee "$LOG"

# Copy a few before/after pairs into proof/samples as visual evidence.
echo "==> Collecting before/after samples into proof/samples"
mkdir -p proof/samples
count=0
for src in $(find "$INPUT_DIR" -maxdepth 1 -type f -name '*.png' | sort | head -4); do
  stem="$(basename "${src%.*}")"
  out="$OUTPUT_DIR/${stem}_${OP}.png"
  if [ -f "$out" ]; then
    cp "$src" "proof/samples/${stem}_input.png"
    cp "$out" "proof/samples/${stem}_${OP}.png"
    count=$((count + 1))
  fi
done
echo "==> Saved $count before/after pair(s) to proof/samples"

echo "==> Done. Log written to $LOG"
echo "==> Output images are in $OUTPUT_DIR"
