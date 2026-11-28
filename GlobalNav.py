"""
Global navigation on the occupancy grid (A*, 4-connected).

Conventions (same as map.py / position_from_IR_sensors.py)
----------------------------------------------------------
* maze_map[row, col]: 1 = obstacle (black), 0 = free.
* Positions and the goal are given in METRES in the board frame
  (x to the right = column direction, y downwards = row direction).
* find_path() returns waypoints in MILLIMETRES (cell centres), start cell
  first, or None when there is no path.  Use find_path_cells() for (row, col).
"""

import heapq

import numpy as np

SQUARE_SIZE = 0.149          # m, one maze cell (= CELL_SIZE_M in map.py)
CELL_MM = SQUARE_SIZE * 1000.0


class global_nav:

    def __init__(self, map, thymio_pos_m, goal_pos, goal_in_cells=False):
        """
        map           : occupancy matrix (1 = obstacle)
        thymio_pos_m  : (x, y) of the robot in metres
        goal_pos      : (x, y) of the goal in metres, or (row, col) if goal_in_cells=True
        """
        # Work on a copy: the start and goal cells must always be traversable.
        # The Thymio and arrival ArUco markers are black, so cam_find_map()
        # reads the cells under them as walls - which made the goal
        # unreachable and the planner return nothing.
        self.map = np.array(map, dtype=np.uint8, copy=True)
        self.rows, self.cols = self.map.shape
        self.directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

        self.thymio_pos_m = thymio_pos_m
        self.thymio_pos = self.Thymio_pos_on_matrix(thymio_pos_m)
        if goal_in_cells:
            self.goal_pos = (int(goal_pos[0]), int(goal_pos[1]))
        else:
            self.goal_pos = self.Thymio_pos_on_matrix(goal_pos)

        self.map[self.thymio_pos] = 0
        self.map[self.goal_pos] = 0

    # ------------------------------------------------------------------
    def Thymio_pos_on_matrix(self, pos_m):
        """(x, y) metres -> (row, col), clamped to the grid."""
        col = int(np.floor(pos_m[0] / SQUARE_SIZE))
        row = int(np.floor(pos_m[1] / SQUARE_SIZE))
        return (min(max(row, 0), self.rows - 1), min(max(col, 0), self.cols - 1))

    def path_taille_relle(self, path):
        """(col, row) cells -> (x, y) in mm, at the cell centres."""
        return [((x + 0.5) * CELL_MM, (y + 0.5) * CELL_MM) for x, y in path]

    # ------------------------------------------------------------------
    def find_path_cells(self):
        """A* from the robot cell to the goal cell. Returns [(row, col), ...] or None."""
        start, goal = self.thymio_pos, self.goal_pos
        if start == goal:
            return [start]

        def h(c):
            return abs(c[0] - goal[0]) + abs(c[1] - goal[1])

        g = {start: 0.0}
        parent = {start: None}
        heap = [(h(start), 0.0, start)]
        closed = set()

        while heap:
            _, g_cur, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            closed.add(cur)

            if cur == goal:
                cells = []
                while cur is not None:
                    cells.append(cur)
                    cur = parent[cur]
                return cells[::-1]

            for dr, dc in self.directions:
                nxt = (cur[0] + dr, cur[1] + dc)
                if not (0 <= nxt[0] < self.rows and 0 <= nxt[1] < self.cols):
                    continue
                if self.map[nxt] == 1:
                    continue
                g_new = g_cur + 1.0
                if g_new < g.get(nxt, float("inf")):
                    g[nxt] = g_new
                    parent[nxt] = cur
                    heapq.heappush(heap, (g_new + h(nxt), g_new, nxt))

        return None   # goal enclosed by walls

    def find_path(self):
        """Waypoints in mm [(x, y), ...] (start cell first) or None."""
        cells = self.find_path_cells()
        if cells is None:
            return None
        return self.path_taille_relle([(c, r) for r, c in cells])

    def update_new_obstacle(self, map):
        self.map = np.array(map, dtype=np.uint8, copy=True)
        self.map[self.thymio_pos] = 0
        self.map[self.goal_pos] = 0
        return self.find_path()


def main():
    import cv2
    import Affichage

    grid = [
        [0, 0, 0, 0],
        [1, 1, 1, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 0],
    ]
    pos = [0.030, 0.110]            # metres
    goal = [0.45, 0.45]             # metres
    nav = global_nav(grid, pos, goal)
    path = nav.find_path()
    print(path)
    img = Affichage.draw_path_on_image(cv2.imread("quadrillage.jpg"), path, pos, 30, 20,
                                       np.array([[0, 0], [0, 0], [0, 0]], np.int32), grid)
    cv2.imshow("Image with Path", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# main()