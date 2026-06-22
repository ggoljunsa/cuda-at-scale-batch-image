#!/usr/bin/env bash
#
# Packages the proof/ directory into proof.zip for upload as the assignment's
# "Proof of execution artifacts". Run this AFTER ./run.sh has executed the
# pipeline on a CUDA-capable machine (e.g. the Coursera lab), so that
# proof/run_log.txt and the before/after images in proof/samples/ exist.

set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f proof/run_log.txt ]; then
  echo "WARNING: proof/run_log.txt not found."
  echo "  Run ./run.sh on a GPU machine first so there is real execution"
  echo "  evidence to package."
fi

echo "==> Contents to be zipped:"
find proof -type f | sort

rm -f proof.zip
zip -r proof.zip proof >/dev/null
echo "==> Created proof.zip ($(du -h proof.zip | cut -f1)). Upload this file."
