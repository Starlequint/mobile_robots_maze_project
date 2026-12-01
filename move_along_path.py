import numpy as np
import time


# ==========================================================
# 1. PARAMETERS
# ==========================================================

FORWARD_SPEED = 150
ROTATION_SPEED = 70

BRAKING_TIME = 0.5

Kp_angle = 80

DT = 0.05
WAYPOINT_TOLERANCE = 0.020
ANGLE_TOLERANCE = 0.050
MAX_FORWARD_ERROR = 0.15
OVERSHOOT_TOLERANCE = 0.020


# ==========================================================
# 2. AUXILIARY FUNCTIONS
# ==========================================================

def motors(left_speed=0, right_speed=0):
    return {
        "motor.left.target": [
            int(np.clip(left_speed, -500, 500))
        ],
        "motor.right.target": [
            int(np.clip(right_speed, -500, 500))
        ]
    }


def normalize_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def initialize_path_state():
    return {
        "brake_start": 0.0
    }


# ==========================================================
# 3. PATH FOLLOWING
# ==========================================================

async def move_along_path(
    path, current_pos, current_theta,
    waypoint_index, mode, state,
    node, client, speed=FORWARD_SPEED
):

    path = np.asarray(path, dtype=float)
    pos = np.asarray(current_pos, dtype=float)

    # Validate localization.
    if (
        pos.shape != (2,)
        or not np.all(np.isfinite(pos))
        or current_theta is None
        or not np.isfinite(current_theta)
    ):
        await node.set_variables(motors())
        raise ValueError("Invalid robot pose")

    # Validate path.
    if (
        path.ndim != 2
        or path.shape[1] != 2
        or len(path) < 2
        or not np.all(np.isfinite(path))
        or waypoint_index < 1
    ):
        await node.set_variables(motors())
        raise ValueError("Invalid path")

    # Final destination reached.
    if waypoint_index >= len(path):
        await node.set_variables(motors())
        return waypoint_index, "STOP", True

    # Wait until the robot has stopped.
    if mode == "BRAKE":

        await node.set_variables(motors())

        if time.monotonic() - state["brake_start"] >= BRAKING_TIME:
            mode = "ROTATE"

        await client.sleep(DT)

        return waypoint_index, mode, False

    # Current waypoint.
    start = path[waypoint_index - 1]
    target = path[waypoint_index]

    delta = target - pos
    distance = np.linalg.norm(delta)

    # ======================================================
    # WAYPOINT VALIDATION
    # ======================================================

    if distance <= WAYPOINT_TOLERANCE:

        await node.set_variables(motors())

        print("Waypoint reached:", waypoint_index)

        waypoint_index += 1

        # Final waypoint reached.
        if waypoint_index >= len(path):
            return waypoint_index, "STOP", True

        # Stop before moving towards the next waypoint.
        state["brake_start"] = time.monotonic()

        await client.sleep(DT)

        return waypoint_index, "BRAKE", False

    # ======================================================
    # OVERSHOOT PROTECTION
    # ======================================================

    segment = target - start
    length = np.linalg.norm(segment)

    if length < 1e-9:
        await node.set_variables(motors())
        raise ValueError("Invalid path segment")

    direction = segment / length
    progress = np.dot(pos - start, direction)

    if progress > length + OVERSHOOT_TOLERANCE:

        await node.set_variables(motors())

        raise RuntimeError(
            f"Waypoint {waypoint_index} exceeded"
        )

    # ======================================================
    # ANGULAR ERROR
    # ======================================================

    # Target angle from the actual robot position.
    target_theta = np.arctan2(-delta[1], delta[0])

    angle_error = normalize_angle(
        target_theta - current_theta
    )

    # ======================================================
    # ROTATION
    # ======================================================

    if mode == "ROTATE":

        if abs(angle_error) <= ANGLE_TOLERANCE:

            await node.set_variables(motors())
            await client.sleep(BRAKING_TIME)

            return waypoint_index, "FORWARD", False

        turn = np.sign(angle_error) * min(
            ROTATION_SPEED,
            max(20, Kp_angle * abs(angle_error))
        )

        await node.set_variables(motors(-turn, turn))
        await client.sleep(DT)

        return waypoint_index, "ROTATE", False

    # ======================================================
    # FORWARD MOVEMENT
    # ======================================================

    # Stop and realign if the direction is incorrect.
    if abs(angle_error) > MAX_FORWARD_ERROR:

        await node.set_variables(motors())

        state["brake_start"] = time.monotonic()

        await client.sleep(DT)

        return waypoint_index, "BRAKE", False

    # Slow down when approaching the waypoint.
    forward_speed = min(
        speed,
        max(40, 1500 * distance)
    )

    # Move straight.
    await node.set_variables(motors(
        forward_speed,
        forward_speed
    ))

    await client.sleep(DT)

    return waypoint_index, "FORWARD", False