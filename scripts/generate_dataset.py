#!/usr/bin/env python3
"""Generate a synthetic dataset of small images for the batch pipeline.

The CUDA assignment requires processing "hundreds of small images" in a single
run. To keep the project fully self-contained and offline, this script
fabricates a configurable number of small images filled with varied geometric
content (gradients, shapes, lines, and noise) so the edge-detection pipeline
has meaningful structure to work on.

Usage:
    python3 scripts/generate_dataset.py --count 300 --size 256 \
        --output data/input

Requires Pillow:  pip install pillow
"""

import argparse
import os
import random

from PIL import Image, ImageDraw


def random_color(rng):
    return (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))


def make_image(index, size, rng):
    """Builds one small RGB image with a deterministic seed per index."""
    img = Image.new("RGB", (size, size), random_color(rng))
    draw = ImageDraw.Draw(img)

    # A diagonal background gradient gives every image a smooth region.
    base = random_color(rng)
    for y in range(size):
        shade = int(255 * y / size)
        draw.line(
            [(0, y), (size, y)],
            fill=((base[0] + shade) % 256,
                  (base[1] + shade) % 256,
                  (base[2] + shade) % 256),
        )

    # Random shapes give the pipeline crisp edges to detect.
    for _ in range(rng.randint(4, 10)):
        shape = rng.choice(["rect", "ellipse", "line"])
        x0, y0 = rng.randint(0, size - 1), rng.randint(0, size - 1)
        x1, y1 = rng.randint(0, size - 1), rng.randint(0, size - 1)
        box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        color = random_color(rng)
        if shape == "rect":
            draw.rectangle(box, fill=color, outline=(0, 0, 0), width=2)
        elif shape == "ellipse":
            draw.ellipse(box, fill=color, outline=(0, 0, 0), width=2)
        else:
            draw.line([x0, y0, x1, y1], fill=color, width=rng.randint(1, 4))

    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=300,
                        help="number of images to generate (default 300)")
    parser.add_argument("--size", type=int, default=256,
                        help="square image side length in pixels (default 256)")
    parser.add_argument("--output", default="data/input",
                        help="output directory (default data/input)")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    for index in range(args.count):
        rng = random.Random(index)  # Reproducible per-image content.
        img = make_image(index, args.size, rng)
        path = os.path.join(args.output, "img_{:04d}.png".format(index))
        img.save(path)

    print("Generated {} images of size {}x{} in {}".format(
        args.count, args.size, args.size, args.output))


if __name__ == "__main__":
    main()
