import numpy as np
import time
from itertools import permutations

FORWARD_SPEED = 50
ROTATION_SPEED = 50
IR_CRITICAL_THRESHOLD = 4750
IR_FRONT_THRESHOLD = 3500
ROBOT_RADIUS = 0.100
CLEARANCE = 0.020
WAYPOINT_TOLERANCE = 0.010
ANGLE_TOLERANCE = 0.05
MAX_AVOIDANCE_DISTANCE = 1.0
AVOIDANCE_TIMEOUT = 90.0


def motors(left=0, right=0):
    return {'motor.left.target': [int(left)],
            'motor.right.target': [int(right)]}


def normalize_angle(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def initialize_local_state(obstacle_cell):
    return {'obstacle_cell': tuple(obstacle_cell), 'mode': 'INIT',
            'start_time': None, 'previous_pos': None,
            'travelled_distance': 0., 'points': [], 'index': 0,
            'rejoin_index': None}


def cell_bounds(cell, resolution):
    row, col = cell
    lo = resolution * np.array([col, row], dtype=float)
    return lo, lo + resolution


def segment_clear(a, b, obstacle_map, resolution, radius=ROBOT_RADIUS):
    # Sample the swept disk. Extra padding covers gaps between samples.
    a, b = np.asarray(a), np.asarray(b)
    n = max(1, int(np.ceil(np.linalg.norm(b-a)/0.005)))
    points = np.linspace(a, b, n+1)
    r = radius + 0.003
    limits = resolution * np.array(obstacle_map.shape[::-1])
    if np.any(points < r) or np.any(points > limits-r):
        return False
    for cell in np.argwhere(obstacle_map == 1):
        lo, hi = cell_bounds(cell, resolution)
        nearest = np.clip(points, lo, hi)
        if np.any(np.linalg.norm(points-nearest, axis=1) <= r):
            return False
    return True


def find_detour(pos, path, waypoint_index, obstacle_map, resolution, cell):
    # Only use corners of the detected obstacle, not a new global A*.
    lo, hi = cell_bounds(cell, resolution)
    d = ROBOT_RADIUS + CLEARANCE
    corners = [np.array([x,y]) for x in (lo[0]-d, hi[0]+d)
               for y in (lo[1]-d, hi[1]+d)]
    best = None
    for j in range(waypoint_index+1, len(path)):
        goal = path[j]
        # The original path must be usable after rejoining.
        if not segment_clear(goal, goal, obstacle_map, resolution):
            continue
        if j+1 < len(path) and not segment_clear(goal, path[j+1], obstacle_map, resolution):
            continue
        for k in range(5):
            for via in permutations(corners, k):
                points = [pos, *via, goal]
                length = sum(np.linalg.norm(b-a) for a,b in zip(points, points[1:]))
                if length > MAX_AVOIDANCE_DISTANCE:
                    continue
                if best is not None and length >= best[0]:
                    continue
                if all(segment_clear(a,b,obstacle_map,resolution,ROBOT_RADIUS+0.010)
                       for a,b in zip(points,points[1:])):
                    best = (length, list(points[1:]), j)
        if best is not None:
            return best
    return None


async def local_navigation(pos, theta, path, waypoint_index,
                           obstacle_map, resolution, state, node):
    pos = np.asarray(pos, dtype=float)
    path = np.asarray(path, dtype=float)

    async def stop(status, reason):
        await node.set_variables(motors())
        print(reason)
        return status, waypoint_index

    try:
        raw = np.array([float(node['prox.horizontal'][i]) for i in range(7)])
    except (KeyError, IndexError, TypeError, ValueError):
        return await stop('BLOCKED', 'IR reading error')
    if not np.all(np.isfinite(raw)) or np.any(raw < 0) or not np.all(np.isfinite(pos)) or not np.isfinite(theta):
        return await stop('BLOCKED', 'Invalid pose or IR')
    if np.max(raw) >= IR_CRITICAL_THRESHOLD:
        return await stop('BLOCKED', 'Critical proximity')
    if not segment_clear(pos, pos, obstacle_map, resolution):
        return await stop('BLOCKED', 'Insufficient footprint clearance')

    if state['mode'] == 'INIT':
        await node.set_variables(motors())
        result = find_detour(pos, path, waypoint_index, obstacle_map,
                             resolution, state['obstacle_cell'])
        if result is None:
            return await stop('REPLAN', 'No safe local detour found')
        _, state['points'], state['rejoin_index'] = result
        state['start_time'] = time.monotonic()
        state['previous_pos'] = pos.copy()
        state['mode'] = 'ROTATE'
        print('Local detour:', state['points'])
        return 'RUNNING', waypoint_index

    state['travelled_distance'] += np.linalg.norm(pos-state['previous_pos'])
    state['previous_pos'] = pos.copy()
    if (time.monotonic()-state['start_time'] > AVOIDANCE_TIMEOUT or
            state['travelled_distance'] > MAX_AVOIDANCE_DISTANCE):
        return await stop('REPLAN', 'Local avoidance limit reached')

    target = state['points'][state['index']]
    delta = target-pos
    distance = np.linalg.norm(delta)
    if distance <= WAYPOINT_TOLERANCE:
        await node.set_variables(motors())
        state['index'] += 1
        if state['index'] == len(state['points']):
            print('Original path recovered')
            return 'DONE', state['rejoin_index']
        state['mode'] = 'ROTATE'
        return 'RUNNING', waypoint_index

    if not segment_clear(pos, target, obstacle_map, resolution):
        return await stop('REPLAN', 'Local segment no longer clear')
    error = normalize_angle(np.arctan2(-delta[1], delta[0])-theta)
    print('Local mode:', state['mode'], 'target:', target, 'IR:', raw)
    if state['mode'] == 'ROTATE':
        if np.max(raw) >= IR_FRONT_THRESHOLD:
            return await stop('BLOCKED', 'Obstacle close during rotation')
        if abs(error) <= ANGLE_TOLERANCE:
            await node.set_variables(motors())
            state['mode'] = 'FORWARD'
        else:
            turn = np.sign(error)*min(ROTATION_SPEED, max(20, 80*abs(error)))
            await node.set_variables(motors(-turn, turn))
        return 'RUNNING', waypoint_index

    if np.max(raw[:5]) >= IR_FRONT_THRESHOLD:
        return await stop('BLOCKED', 'Unexpected proximity during detour')
    if abs(error) > 0.12:
        await node.set_variables(motors())
        state['mode'] = 'ROTATE'
        return 'RUNNING', waypoint_index
    speed = min(FORWARD_SPEED, max(20, 1000*distance))
    # No steering towards a lost side IR signal.
    correction = np.clip(60*error, -8, 8)
    await node.set_variables(motors(speed-correction, speed+correction))
    return 'RUNNING', waypoint_index
