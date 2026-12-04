"""Render a LAX drawing program to a PNG.
 
Usage:
    python render.py /path/to/drawingtasks "(T c (M 2 0 0 0))" out.png
"""
import sys
 
sys.path.insert(0, sys.argv[1])  # the drawingtasks repo (with dreamcoder/ inside it)
 
import numpy as np
import imageio
from dreamcoder.program import Program
import primitives.gadgets_primitives  # noqa: F401  registers l, c, r, M, T, C, repeat, ...
from primitives.object_primitives import render_parsed_program
 
program_text, out_path = sys.argv[2], sys.argv[3]
img = render_parsed_program(Program.parse(program_text))  # float array, lines > 0
png = np.where(img > 0, 0, 255).astype(np.uint8)          # black lines on white
imageio.imwrite(out_path, png)
print("wrote", out_path, png.shape)
