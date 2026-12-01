import numpy as np

SENSOR_ID = 2
SENSOR_OFFSET = 0.080
IR_THRESHOLD = 500
DISTANCES = np.array([.02,.03,.04,.05,.06,.08,.09,.10,.11,.12,.13,.14,.15,.16])
VALUES = np.array([4870.9,4761.1,4462.8,3910,3617.6,3048,2857.6,2642.5,2479.8,2295.4,2120.2,1900,1689.2,1279.1])


def path_clear(pos, theta, target, obstacle_map, resolution, node):
    pos = np.asarray(pos, dtype=float)
    target = np.asarray(target, dtype=float)
    try:
        raw = float(node['prox.horizontal'][SENSOR_ID])
    except (KeyError, IndexError, TypeError, ValueError):
        print('IR reading error')
        return False, None
    if not np.isfinite(raw):
        return False, None
    if raw < IR_THRESHOLD or raw < VALUES[-1]:
        return True, None
    if raw > VALUES[0]:
        print('Obstacle too close')
        return False, None
    distance = float(np.interp(raw, VALUES[::-1], DISTANCES[::-1]))
    obstacle_pos = pos + (SENSOR_OFFSET + distance) * np.array([np.cos(theta), -np.sin(theta)])
    col = int(np.floor(obstacle_pos[0] / resolution))
    row = int(np.floor(obstacle_pos[1] / resolution))
    col_next = int(np.floor(target[0] / resolution))
    row_next = int(np.floor(target[1] / resolution))
    rows, cols = obstacle_map.shape
    if not (0 <= row < rows and 0 <= col < cols):
        print('Obstacle outside map')
        return False, None
    known = obstacle_map[row, col] == 1
    next_cell = (row, col) == (row_next, col_next)
    print('IR distance:', distance)
    print('Obstacle cell:', (row, col))
    print('Target cell:', (row_next, col_next))
    print('Known obstacle:', known)
    if known:
        return True, None
    if next_cell:
        print('New obstacle detected')
        return False, (row, col)
    return True, None
