# Proof of Execution

This folder holds evidence that the pipeline runs on many images.

Generated automatically by `./run.sh`:

- **`run_log.txt`** — the full console log of a single execution, including the
  detected GPU, NPP version, per-image timing for all ~300 images, and the
  final throughput summary.
- **`samples/`** — a few before/after pairs:
  - `*_input.png` — the original input image.
  - `*_edges.png` — the GPU-produced edge map (or `*_blur.png`, etc.).

The `*_input.png` files committed here are sample inputs from the synthetic
dataset. After running `./run.sh` in a CUDA-capable environment (e.g. the
Coursera lab), `run_log.txt` and the matching `*_edges.png` outputs are added,
completing the before/after evidence.
