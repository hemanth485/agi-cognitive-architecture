"""Abstraction tasks in the spirit of ARC (Chollet, 2019).

Small grid-transformation puzzles with few demonstrations, used to
evaluate skill-acquisition efficiency rather than memorised skill.
Includes a tiny program-search solver over composable primitives,
illustrating compositionality / learning-to-learn.
"""
from __future__ import annotations
from itertools import product

Grid = list  # list[list[int]]

def rotate90(grid): return [list(row) for row in zip(*grid[::-1])]
def flip_h(grid): return [row[::-1] for row in grid]
def flip_v(grid): return grid[::-1]
def transpose(grid): return [list(row) for row in zip(*grid)]
def recolour(grid, mapping=None):
    mapping=mapping or {}
    return [[mapping.get(c,c) for c in row] for row in grid]
def invert_colours(grid):
    colours=sorted({c for row in grid for c in row})
    if len(colours)!=2: return grid
    a,b=colours
    return recolour(grid,{a:b,b:a})

PRIMITIVES={
    "identity": lambda g:g,
    "rotate90": rotate90,
    "rotate180": lambda g: rotate90(rotate90(g)),
    "flip_h": flip_h,
    "flip_v": flip_v,
    "transpose": transpose,
    "invert": invert_colours,
}

def solve_by_program_search(demonstrations, test_input, max_depth=2):
    """Search compositions of primitives fitting all demonstrations.

    demonstrations: list of (input_grid, output_grid).
    Returns (program_names, predicted_output) or (None, None).
    """
    names=list(PRIMITIVES)
    for depth in range(1,max_depth+1):
        for program in product(names,repeat=depth):
            def apply(grid):
                for name in program: grid=PRIMITIVES[name](grid)
                return grid
            if all(apply(inp)==out for inp,out in demonstrations):
                return list(program), apply(test_input)
    return None,None

def make_task(transform_name, grids):
    fn=PRIMITIVES[transform_name]
    return [(g,fn(g)) for g in grids]
