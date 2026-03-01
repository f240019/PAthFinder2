

import tkinter as tk
from tkinter import ttk, messagebox
import heapq
import random
import time
import math

# ── Grid / window constants ──
CELL_SIZE    = 32
MIN_GRID     = 5
MAX_GRID     = 40
DEFAULT_ROWS = 20
DEFAULT_COLS = 30
DEFAULT_DENS = 0.30

# ── Colour palette ──
C_EMPTY   = "#1e1e2e"
C_WALL    = "#45475a"
C_START   = "#a6e3a1"
C_GOAL    = "#f38ba8"
C_FRONT   = "#f9e2af"
C_VISITED = "#89b4fa"
C_PATH    = "#a6e3a1"
C_AGENT   = "#cba6f7"
C_GRID_LN = "#313244"
C_TEXT    = "#cdd6f4"
C_BG      = "#181825"
C_PANEL   = "#1e1e2e"
C_BTN     = "#313244"
C_BTN_A   = "#585b70"
C_ACCENT  = "#cba6f7"

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 4-connectivity


# ── Heuristics ──────────────────────────────────────────────────────────────

def h_manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def h_euclidean(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

HEURISTICS = {
    "Manhattan": h_manhattan,
    "Euclidean": h_euclidean,
}


# ── Search algorithms ────────────────────────────────────────────────────────

def gbfs(grid, start, goal, hfn, rows, cols):
    """
    Greedy Best-First Search. f(n) = h(n) only.
    Returns (path, visited_order, frontier_history, nodes_visited, path_cost).
    """
    pq          = [(hfn(start, goal), start)]
    came_from   = {start: None}
    visited_set = set()
    visited_order    = []
    frontier_history = []

    while pq:
        _, cur = heapq.heappop(pq)
        if cur in visited_set:
            continue
        visited_set.add(cur)
        visited_order.append(cur)

        if cur == goal:
            path = _reconstruct(came_from, goal)
            return path, visited_order, frontier_history, len(visited_order), len(path) - 1

        snap = set()
        for dr, dc in DIRS:
            nb = (cur[0] + dr, cur[1] + dc)
            if (0 <= nb[0] < rows and 0 <= nb[1] < cols
                    and grid[nb[0]][nb[1]] == 0
                    and nb not in visited_set):
                if nb not in came_from:
                    came_from[nb] = cur
                heapq.heappush(pq, (hfn(nb, goal), nb))
                snap.add(nb)
        frontier_history.append(snap)

    return [], visited_order, frontier_history, len(visited_order), 0


def astar(grid, start, goal, hfn, rows, cols):
    """
    A* Search. f(n) = g(n) + h(n).
    Returns (path, visited_order, frontier_history, nodes_visited, path_cost).
    """
    pq          = [(hfn(start, goal), 0, start)]
    came_from   = {start: None}
    g_cost      = {start: 0}
    visited_set = set()
    visited_order    = []
    frontier_history = []

    while pq:
        _, g, cur = heapq.heappop(pq)
        if cur in visited_set:
            continue
        visited_set.add(cur)
        visited_order.append(cur)

        if cur == goal:
            path = _reconstruct(came_from, goal)
            return path, visited_order, frontier_history, len(visited_order), g_cost[goal]

        snap = set()
        for dr, dc in DIRS:
            nb = (cur[0] + dr, cur[1] + dc)
            if (0 <= nb[0] < rows and 0 <= nb[1] < cols
                    and grid[nb[0]][nb[1]] == 0
                    and nb not in visited_set):
                new_g = g + 1
                if new_g < g_cost.get(nb, float("inf")):
                    g_cost[nb]    = new_g
                    came_from[nb] = cur
                    heapq.heappush(pq, (new_g + hfn(nb, goal), new_g, nb))
                snap.add(nb)
        frontier_history.append(snap)

    return [], visited_order, frontier_history, len(visited_order), 0


def _reconstruct(came_from, goal):
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = came_from[node]
    path.reverse()
    return path


def run_search(algo, grid, start, goal, hfn, rows, cols):
    if algo == "A*":
        return astar(grid, start, goal, hfn, rows, cols)
    return gbfs(grid, start, goal, hfn, rows, cols)
