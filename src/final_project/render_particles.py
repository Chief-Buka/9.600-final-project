"""Render every timepoint of a particles JSON file to its own PNG.

Each PNG shows all the particles at that timepoint on one page, each labelled
with exp(lw), and is titled with the timepoint (its position in the list).

Usage:
    python render_particles.py /path/to/drawingtasks particles.json out_dir/

Writes out_dir/timepoint_000.png, out_dir/timepoint_001.png, ...
"""
import json
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt


def make_renderer(drawingtasks_path):
    """Return a function: program text -> uint8 image (black lines on white)."""
    sys.path.insert(0, drawingtasks_path)  # the repo, with dreamcoder/ inside it
    from dreamcoder.program import Program
    import primitives.gadgets_primitives  # noqa: F401  registers l, c, r, M, T, C, repeat, ...
    from primitives.object_primitives import render_parsed_program

    def render(program_text):
        img = render_parsed_program(Program.parse(program_text))  # float array, lines > 0
        return np.where(img > 0, 0, 255).astype(np.uint8)

    return render


def plot_timepoint(t, particles, render, out_path, ncols=5):
    nrows = math.ceil(len(particles) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.3 * nrows), squeeze=False)
    cache = {}  # particles often repeat; render each program once

    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i >= len(particles):
            ax.axis("off")
            continue

        h, lw = particles[i]["h"], particles[i]["lw"]
        p = math.exp(lw)
        if h not in cache:
            try:
                cache[h] = render(h)
            except Exception as e:  # a malformed program shouldn't stop the page
                cache[h] = e

        img = cache[h]
        if isinstance(img, Exception):
            ax.text(0.5, 0.5, f"could not render\n{type(img).__name__}",
                    ha="center", va="center", fontsize=9, color="crimson",
                    transform=ax.transAxes)
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"#{i}   p = {p:.3g}", fontsize=10)

    fig.suptitle(f"Timepoint {t}", fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def main():
    drawingtasks_path, json_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    render = make_renderer(drawingtasks_path)

    with open(json_path) as f:
        timepoints = json.load(f)

    for t, step in enumerate(timepoints):
        out_path = os.path.join(out_dir, f"timepoint_{t:03d}.png")
        plot_timepoint(t, step["particles"], render, out_path)
        print("wrote", out_path)


if __name__ == "__main__":
    main()