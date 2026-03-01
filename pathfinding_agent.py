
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
DEFAULT_DENS = 0.31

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
