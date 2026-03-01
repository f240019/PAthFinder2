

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


# ── GUI Application ──────────────────────────────────────────────────────────

class PathfindingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Dynamic Pathfinding Agent")
        self.configure(bg=C_BG)
        self.resizable(True, True)

        # Grid state
        self.rows  = DEFAULT_ROWS
        self.cols  = DEFAULT_COLS
        self.grid  = [[0] * self.cols for _ in range(self.rows)]
        self.start = (0, 0)
        self.goal  = (self.rows - 1, self.cols - 1)
        self.mode  = "wall"

        # Control variables
        self.algo_var    = tk.StringVar(value="GBFS")
        self.heur_var    = tk.StringVar(value="Manhattan")
        self.density_var = tk.DoubleVar(value=DEFAULT_DENS * 100)
        self.row_var     = tk.IntVar(value=DEFAULT_ROWS)
        self.col_var     = tk.IntVar(value=DEFAULT_COLS)
        self.dynamic_var = tk.BooleanVar(value=False)
        self.spawn_var   = tk.DoubleVar(value=5.0)
        self.speed_var   = tk.IntVar(value=30)

        # Visualisation state
        self.visited_cells  = set()
        self.frontier_cells = set()
        self.path_cells     = []
        self._path_set      = set()   # O(1) membership check for path
        self.agent_pos      = None

        # Metrics
        self.nodes_visited = 0
        self.path_cost     = 0
        self.exec_time_ms  = 0.0

        # Animation
        self._anim_id   = None
        self._running   = False
        self._frames    = []
        self._frame_idx = 0
        self._anim_path = []

        self._build_ui()
        self._draw_grid()

    # ── UI ───────────────────────────────────────

    def _build_ui(self):
        self.canvas_frame = tk.Frame(self, bg=C_BG)
        self.canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.panel = tk.Frame(self, bg=C_PANEL, width=280)
        self.panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 4), pady=4)
        self.panel.pack_propagate(False)

        self.h_scroll = tk.Scrollbar(self.canvas_frame, orient=tk.HORIZONTAL)
        self.v_scroll = tk.Scrollbar(self.canvas_frame, orient=tk.VERTICAL)
        self.canvas = tk.Canvas(
            self.canvas_frame, bg=C_EMPTY,
            xscrollcommand=self.h_scroll.set,
            yscrollcommand=self.v_scroll.set,
            highlightthickness=0
        )
        self.h_scroll.config(command=self.canvas.xview)
        self.v_scroll.config(command=self.canvas.yview)
        self.h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas.bind("<Button-1>",  self._on_click)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<Button-3>",  self._on_rclick)
        self.canvas.bind("<B3-Motion>", self._on_rdrag)

        self._section("GRID SETTINGS")
        self._spin("Rows",       self.row_var,     MIN_GRID, MAX_GRID)
        self._spin("Cols",       self.col_var,     MIN_GRID, MAX_GRID)
        self._scale("Obstacle %", self.density_var, 0, 70, 1)
        row = tk.Frame(self.panel, bg=C_PANEL)
        row.pack(fill=tk.X, padx=8, pady=3)
        self._btn(row, "Apply Grid", self._apply_grid,   side=tk.LEFT)
        self._btn(row, "Gen Map",    self._generate_map, side=tk.LEFT)
        self._btn(row, "Clear",      self._clear_grid,   side=tk.LEFT)

        self._section("EDIT MODE")
        self._build_mode_btns()

        self._section("ALGORITHM")
        af = tk.Frame(self.panel, bg=C_PANEL)
        af.pack(fill=tk.X, padx=8, pady=2)
        for algo in ("GBFS", "A*"):
            tk.Radiobutton(
                af, text=algo, variable=self.algo_var, value=algo,
                bg=C_PANEL, fg=C_TEXT, activebackground=C_BTN_A,
                activeforeground=C_TEXT, selectcolor=C_BTN,
                indicatoron=0, relief=tk.FLAT, padx=10, pady=4, cursor="hand2"
            ).pack(side=tk.LEFT, padx=2)

        self._section("HEURISTIC")
        hf = tk.Frame(self.panel, bg=C_PANEL)
        hf.pack(fill=tk.X, padx=8, pady=2)
        for h in ("Manhattan", "Euclidean"):
            tk.Radiobutton(
                hf, text=h, variable=self.heur_var, value=h,
                bg=C_PANEL, fg=C_TEXT, activebackground=C_BTN_A,
                activeforeground=C_TEXT, selectcolor=C_BTN,
                indicatoron=0, relief=tk.FLAT, padx=6, pady=4, cursor="hand2"
            ).pack(side=tk.LEFT, padx=1)

        self._section("ANIMATION")
        self._scale("Speed (ms)", self.speed_var, 10, 300, 10)

        self._section("DYNAMIC MODE")
        tk.Checkbutton(
            self.panel, text="Enable Dynamic Obstacles",
            variable=self.dynamic_var, bg=C_PANEL, fg=C_TEXT,
            activebackground=C_BTN_A, activeforeground=C_TEXT,
            selectcolor=C_BTN, cursor="hand2"
        ).pack(anchor=tk.W, padx=8, pady=2)
        self._scale("Spawn % / step", self.spawn_var, 0, 25, 1)

        self._section("CONTROLS")
        ctrl = tk.Frame(self.panel, bg=C_PANEL)
        ctrl.pack(fill=tk.X, padx=8, pady=4)
        self._btn(ctrl, "▶  Start", self._start_search, side=tk.TOP, pady=2, fill=tk.X)
        self._btn(ctrl, "⏹  Stop",  self._stop_search,  side=tk.TOP, pady=2, fill=tk.X)
        self._btn(ctrl, "↺  Reset", self._reset,         side=tk.TOP, pady=2, fill=tk.X)

        self._section("METRICS")
        self.lbl_nodes  = self._metric("Nodes Visited", "0")
        self.lbl_cost   = self._metric("Path Cost",     "0")
        self.lbl_time   = self._metric("Exec Time (ms)","0.00")
        self.lbl_status = self._metric("Status",        "Idle")

        self._section("LEGEND")
        for colour, label in [
            (C_START, "Start"), (C_GOAL,    "Goal"),
            (C_WALL,  "Wall"),  (C_FRONT,   "Frontier"),
            (C_VISITED,"Visited"),(C_AGENT,  "Agent"),
            (C_PATH,  "Path"),
        ]:
            lf = tk.Frame(self.panel, bg=C_PANEL)
            lf.pack(anchor=tk.W, padx=8, pady=1)
            tk.Label(lf, bg=colour, width=2, height=1).pack(side=tk.LEFT, padx=(0, 4))
            tk.Label(lf, text=label, bg=C_PANEL, fg=C_TEXT,
                     font=("Consolas", 9)).pack(side=tk.LEFT)

    def _build_mode_btns(self):
        mf = tk.Frame(self.panel, bg=C_PANEL)
        mf.pack(fill=tk.X, padx=8, pady=2)
        self._mode_btns = {}
        for label, val in [("Wall", "wall"), ("Start", "start"), ("Goal", "goal")]:
            b = tk.Button(
                mf, text=label, bg=C_BTN, fg=C_TEXT,
                activebackground=C_BTN_A, activeforeground=C_TEXT,
                relief=tk.FLAT, padx=8, pady=4, cursor="hand2",
                command=lambda v=val: self._set_mode(v)
            )
            b.pack(side=tk.LEFT, padx=2)
            self._mode_btns[val] = b
        self._highlight_mode()

    def _set_mode(self, val):
        self.mode = val
        self._highlight_mode()

    def _highlight_mode(self):
        for val, btn in self._mode_btns.items():
            btn.configure(
                bg=C_ACCENT if val == self.mode else C_BTN,
                fg="#1e1e2e" if val == self.mode else C_TEXT
            )

    # ── Widget helpers ────────────────────────────

    def _section(self, title):
        tk.Label(self.panel, text=title, bg=C_PANEL, fg=C_ACCENT,
                 font=("Consolas", 9, "bold"), anchor=tk.W
                 ).pack(fill=tk.X, padx=8, pady=(10, 0))
        ttk.Separator(self.panel).pack(fill=tk.X, padx=8, pady=1)

    def _btn(self, parent, text, cmd, side=tk.LEFT, pady=1, fill=None):
        b = tk.Button(parent, text=text, command=cmd,
                      bg=C_BTN, fg=C_TEXT, activebackground=C_BTN_A,
                      activeforeground=C_TEXT, relief=tk.FLAT,
                      padx=8, pady=4, cursor="hand2", font=("Consolas", 9))
        kw = dict(side=side, pady=pady, padx=2)
        if fill:
            kw["fill"] = fill
        b.pack(**kw)
        return b

    def _spin(self, label, var, mn, mx):
        f = tk.Frame(self.panel, bg=C_PANEL)
        f.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(f, text=label, bg=C_PANEL, fg=C_TEXT,
                 width=12, anchor=tk.W, font=("Consolas", 9)).pack(side=tk.LEFT)
        tk.Spinbox(f, textvariable=var, from_=mn, to=mx, width=5,
                   bg=C_BTN, fg=C_TEXT, buttonbackground=C_BTN_A,
                   relief=tk.FLAT, font=("Consolas", 9)).pack(side=tk.LEFT)

    def _scale(self, label, var, mn, mx, res):
        f = tk.Frame(self.panel, bg=C_PANEL)
        f.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(f, text=label, bg=C_PANEL, fg=C_TEXT,
                 anchor=tk.W, font=("Consolas", 9)).pack(side=tk.LEFT)
        tk.Label(f, textvariable=var, bg=C_PANEL, fg=C_ACCENT,
                 width=4, font=("Consolas", 9)).pack(side=tk.RIGHT)
        tk.Scale(self.panel, variable=var, from_=mn, to=mx, resolution=res,
                 orient=tk.HORIZONTAL, bg=C_PANEL, fg=C_TEXT,
                 troughcolor=C_BTN, highlightthickness=0, showvalue=False
                 ).pack(fill=tk.X, padx=8)

    def _metric(self, label, initial):
        f = tk.Frame(self.panel, bg=C_PANEL)
        f.pack(fill=tk.X, padx=8, pady=1)
        tk.Label(f, text=label + ":", bg=C_PANEL, fg=C_TEXT,
                 anchor=tk.W, width=15, font=("Consolas", 9)).pack(side=tk.LEFT)
        var = tk.StringVar(value=initial)
        tk.Label(f, textvariable=var, bg=C_PANEL, fg=C_ACCENT,
                 anchor=tk.W, font=("Consolas", 9, "bold")).pack(side=tk.LEFT)
        return var

    # ── Grid drawing ──────────────────────────────

    def _draw_grid(self):
        self.canvas.delete("all")
        w = self.cols * CELL_SIZE
        h = self.rows * CELL_SIZE
        self.canvas.config(scrollregion=(0, 0, w, h))
        for r in range(self.rows):
            for c in range(self.cols):
                self._draw_cell(r, c)
        for r in range(self.rows + 1):
            self.canvas.create_line(0, r * CELL_SIZE, w, r * CELL_SIZE,
                                    fill=C_GRID_LN, tags="gridline")
        for c in range(self.cols + 1):
            self.canvas.create_line(c * CELL_SIZE, 0, c * CELL_SIZE, h,
                                    fill=C_GRID_LN, tags="gridline")

    def _cell_colour(self, r, c):
        pos = (r, c)
        if pos == self.start:          return C_START
        if pos == self.goal:           return C_GOAL
        if self.grid[r][c] == 1:       return C_WALL
        if pos == self.agent_pos:      return C_AGENT
        if pos in self._path_set:      return C_PATH
        if pos in self.frontier_cells: return C_FRONT
        if pos in self.visited_cells:  return C_VISITED
        return C_EMPTY

    def _draw_cell(self, r, c):
        x1 = c * CELL_SIZE + 1
        y1 = r * CELL_SIZE + 1
        x2 = x1 + CELL_SIZE - 2
        y2 = y1 + CELL_SIZE - 2
        tag = f"cell_{r}_{c}"
        self.canvas.delete(tag)
        self.canvas.create_rectangle(x1, y1, x2, y2,
                                     fill=self._cell_colour(r, c),
                                     outline="", tags=tag)
        if (r, c) == self.start:
            self.canvas.create_text((x1+x2)//2, (y1+y2)//2, text="S",
                                    fill="#1e1e2e", font=("Consolas", 10, "bold"), tags=tag)
        elif (r, c) == self.goal:
            self.canvas.create_text((x1+x2)//2, (y1+y2)//2, text="G",
                                    fill="#1e1e2e", font=("Consolas", 10, "bold"), tags=tag)

    def _full_redraw(self):
        for r in range(self.rows):
            for c in range(self.cols):
                self._draw_cell(r, c)

    # ── Canvas interaction ────────────────────────

    def _cell_at(self, event):
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        c, r = int(x // CELL_SIZE), int(y // CELL_SIZE)
        return (r, c) if 0 <= r < self.rows and 0 <= c < self.cols else (None, None)

    def _on_click(self,  event): self._edit(*self._cell_at(event), erase=False)
    def _on_drag(self,   event): self._edit(*self._cell_at(event), erase=False)
    def _on_rclick(self, event): self._edit(*self._cell_at(event), erase=True)
    def _on_rdrag(self,  event): self._edit(*self._cell_at(event), erase=True)

    def _edit(self, r, c, erase):
        if r is None:
            return
        pos = (r, c)
        if self.mode == "start":
            old, self.start = self.start, pos
            self._draw_cell(*old)
            self._draw_cell(r, c)
            self.lbl_status.set("Start moved")
        elif self.mode == "goal":
            old, self.goal = self.goal, pos
            self._draw_cell(*old)
            self._draw_cell(r, c)
            self.lbl_status.set("Goal moved")
        else:
            if pos in (self.start, self.goal):
                return
            self.grid[r][c] = 0 if erase else 1
            self._draw_cell(r, c)

    # ── Grid management ───────────────────────────

    def _apply_grid(self):
        self._stop_search()
        self.rows  = max(MIN_GRID, min(MAX_GRID, self.row_var.get()))
        self.cols  = max(MIN_GRID, min(MAX_GRID, self.col_var.get()))
        self.grid  = [[0] * self.cols for _ in range(self.rows)]
        self.start = (0, 0)
        self.goal  = (self.rows - 1, self.cols - 1)
        self._reset_viz()
        self._draw_grid()
        self.lbl_status.set("Grid applied")

    def _generate_map(self):
        self._stop_search()
        density = self.density_var.get() / 100.0
        self.grid = [[0] * self.cols for _ in range(self.rows)]
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) not in (self.start, self.goal):
                    self.grid[r][c] = 1 if random.random() < density else 0
        self._reset_viz()
        self._draw_grid()
        self.lbl_status.set("Map generated")

    def _clear_grid(self):
        self._stop_search()
        self.grid = [[0] * self.cols for _ in range(self.rows)]
        self._reset_viz()
        self._draw_grid()
        self.lbl_status.set("Grid cleared")

    def _reset_viz(self):
        self.visited_cells  = set()
        self.frontier_cells = set()
        self.path_cells     = []
        self._path_set      = set()
        self.agent_pos      = None
        self._set_metrics(0, 0, 0.0)
        self.lbl_status.set("Idle")

    def _reset(self):
        self._stop_search()
        self._reset_viz()
        self._full_redraw()

    # ── Search & animation ────────────────────────

    def _start_search(self):
        if self._running:
            return
        self._stop_search()
        self._reset_viz()
        self._full_redraw()

        hfn  = HEURISTICS[self.heur_var.get()]
        algo = self.algo_var.get()

        t0 = time.perf_counter()
        path, visited, frontiers, nv, cost = run_search(
            algo, self.grid, self.start, self.goal, hfn, self.rows, self.cols
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        self._set_metrics(nv, cost, elapsed)

        if not path:
            self.lbl_status.set("No path found!")
            messagebox.showwarning("No Path", "No path exists between Start and Goal.")
            return

        # Build animation frames: visit → frontier → path → agent walk
        self._frames = []
        fh_iter = iter(frontiers)
        for node in visited:
            self._frames.append(("visit", node))
            try:
                self._frames.append(("frontier", next(fh_iter)))
            except StopIteration:
                pass
        self._frames.append(("path", path))
        for idx in range(len(path)):
            self._frames.append(("agent", idx))

        self._frame_idx = 0
        self._anim_path = path
        self._running   = True
        self.lbl_status.set("Animating…")
        self._tick()

    def _tick(self):
        if not self._running:
            return
        if self._frame_idx >= len(self._frames):
            self.lbl_status.set("Done ✓")
            self._running = False
            return

        kind, data = self._frames[self._frame_idx]
        self._frame_idx += 1

        if kind == "visit":
            if data not in (self.start, self.goal):
                self.visited_cells.add(data)
                self._draw_cell(*data)

        elif kind == "frontier":
            # Clear stale frontier highlights
            for n in self.frontier_cells:
                if n not in self.visited_cells and n not in (self.start, self.goal):
                    self._draw_cell(*n)
            self.frontier_cells = set(data) - self.visited_cells
            for n in self.frontier_cells:
                if n not in (self.start, self.goal):
                    self._draw_cell(*n)

        elif kind == "path":
            self.path_cells = data
            self._path_set  = set(data)
            self.frontier_cells = set()
            for n in data:
                self._draw_cell(*n)

        elif kind == "agent":
            old_pos        = self.agent_pos
            self.agent_pos = self._anim_path[data]
            if old_pos is not None:
                self._draw_cell(*old_pos)   # always restore old cell's real colour
            self._draw_cell(*self.agent_pos)

            if self.dynamic_var.get():
                self._maybe_spawn(data)

        self._anim_id = self.after(self.speed_var.get(), self._tick)

    def _maybe_spawn(self, agent_idx):
        if random.random() > self.spawn_var.get() / 100.0:
            return

        free = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.grid[r][c] == 0
            and (r, c) not in (self.start, self.goal, self.agent_pos)
        ]
        if not free:
            return

        r, c = random.choice(free)
        self.grid[r][c] = 1
        self._draw_cell(r, c)

        # Replan only if new wall blocks remaining path
        remaining = set(self._anim_path[agent_idx:])
        if (r, c) in remaining:
            self._replan(agent_idx)

    def _replan(self, agent_idx):
        if self.agent_pos is None:
            return
        hfn  = HEURISTICS[self.heur_var.get()]
        algo = self.algo_var.get()

        t0 = time.perf_counter()
        path, _, _, nv, cost = run_search(
            algo, self.grid, self.agent_pos, self.goal, hfn, self.rows, self.cols
        )
        extra_ms = (time.perf_counter() - t0) * 1000.0

        if not path:
            self._stop_search()
            self.lbl_status.set("Re-plan failed – path blocked!")
            messagebox.showwarning("Replanning Failed",
                                   "All paths to the goal are now blocked!")
            return

        # Accumulate metrics across re-plans (fixed: single assignment)
        self._set_metrics(
            self.nodes_visited + nv,
            cost,
            self.exec_time_ms + extra_ms
        )
        self.lbl_status.set("Re-planned!")

        self._anim_path = path
        self.path_cells = path
        self._path_set  = set(path)

        # Replace remaining frames with the new agent walk
        new_frames = [("agent", i) for i in range(len(path))]
        self._frames = self._frames[:self._frame_idx] + new_frames
        self._full_redraw()

    def _stop_search(self):
        if self._anim_id:
            self.after_cancel(self._anim_id)
            self._anim_id = None
        self._running = False

    def _set_metrics(self, nv, cost, ms):
        self.nodes_visited = nv
        self.path_cost     = cost
        self.exec_time_ms  = ms
        self.lbl_nodes.set(str(nv))
        self.lbl_cost.set(str(cost))
        self.lbl_time.set(f"{ms:.2f}")


if __name__ == "__main__":
    PathfindingApp().mainloop()
