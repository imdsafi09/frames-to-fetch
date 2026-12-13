"""Lesson 11.2 exercises: graph search (BFS, Dijkstra, A*).

Fill in every function marked TODO, then run the tests:

    pytest modules/11-motion-planning/02-graph-search

3 uses 1, 2 and 6; 5 uses 1, 2 and 4 (dijkstra, just below astar, is given); 8 uses 1; 9 uses 4 and 8; 11 uses 10.

Conventions
-----------
* A grid is a 2D boolean array: True means blocked. A cell is a tuple (row, col).
* 8-connected moves: the 4 straight moves cost 1, the 4 diagonals cost √2. A diagonal is allowed only when
  both straight cells it passes between are free (no cutting corners). With connectivity=4, straight only.
* An optional cost array (same shape, values ≥ 1) makes cells more expensive to enter: a move costs its
  length times the cost of the cell it enters.
* Searches return (path, cost, expanded): path is a list of cells from start to goal (None if unreachable,
  with cost = inf), expanded is the number of cells taken off the frontier and expanded.
"""

from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np

SQ2 = math.sqrt(2.0)


# ==========================================================================
# 1. Neighbours on a grid
def neighbors(grid, cell, connectivity=8):
    """The free cells reachable from `cell` in one move, as a list of (cell, move_length)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Following the parent pointers back
def reconstruct_path(came_from, goal):
    """came_from maps each reached cell to its parent (the start maps to None). Return the list of cells
    from the start to goal, or None if goal was never reached."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Breadth-first search
def bfs(grid, start, goal, connectivity=8):
    """Breadth-first search: the path with the fewest MOVES (not the shortest length, when diagonals cost
    √2). Return (path, cost, expanded), with cost the path's length in cell units."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Heuristics
def heuristic(a, b, kind="octile"):
    """An estimate of the cost from cell a to cell b on an empty grid:
    'zero' → 0; 'manhattan' → |dr| + |dc|; 'euclidean' → √(dr² + dc²);
    'octile' → max + (√2 − 1)·min of |dr| and |dc| (exact for 8-connected moves on an empty grid)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. A* (and Dijkstra, which is A* with h = 0)
def astar(grid, start, goal, kind="octile", weight=1.0, cost=None, connectivity=8):
    """A*: expand the frontier cell with the smallest f = g + weight·h. g is the best known cost from the
    start; when a cheaper way to a cell is found, update it and push it again (skip stale heap entries when
    they are popped). Stop when the goal is popped. Return (path, cost, expanded)."""
    # TODO
    raise NotImplementedError


def dijkstra(grid, start, goal, cost=None, connectivity=8):
    """Dijkstra's algorithm: A* with the zero heuristic. (Given: it works as soon as astar does.)"""
    return astar(grid, start, goal, kind="zero", cost=cost, connectivity=connectivity)


# --------------------------------------------------------------------------
# 6. The cost of a path
def path_cost(path, cost=None):
    """Sum of move lengths (1 or √2) times the cost of each cell entered (1 if cost is None)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Dijkstra on any graph
def dijkstra_graph(adj, start, goal):
    """adj maps a node to a list of (neighbour, edge_cost ≥ 0). Return (path, cost); (None, inf) if the
    goal can't be reached. This is the same algorithm, on a roadmap instead of a grid (Lesson 11.3)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Cost-to-go: Dijkstra from the goal
def cost_to_go(grid, goal, connectivity=8):
    """The true cost h*(c) from every cell to the goal (inf for blocked or unreachable cells): Dijkstra run
    backwards from the goal, never stopping early. Moves are symmetric, so forwards and backwards agree."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Is a heuristic admissible?
def max_overestimate(grid, goal, kind):
    """The largest h(c, goal) − h*(c) over every free cell that can reach the goal. A heuristic is
    admissible (never overestimates, so A* returns optimal paths) when this is ≤ 0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. Distance to the nearest obstacle
def obstacle_distance(grid):
    """For every cell, the 8-connected path distance (1 and √2 moves, through any cells) to the nearest
    blocked cell: 0 on obstacles. A multi-source Dijkstra (a "brushfire") started from every blocked cell.
    Cells outside the grid are not obstacles."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 11. A costmap: inflation plus a penalty near walls
def costmap(grid, robot_radius, falloff, penalty=10.0):
    """Lesson 11.1's C-space for a disk robot, on a grid, with a soft margin. Using D = obstacle_distance:
    blocked where D ≤ robot_radius (in cells); elsewhere cost = 1 + penalty·exp(−(D − robot_radius)/falloff).
    Return (blocked, cost)."""
    # TODO
    raise NotImplementedError
