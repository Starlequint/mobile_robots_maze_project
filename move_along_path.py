
import numpy as np
import time


# ==========================================================
# 1. PARAMETERS
# ==========================================================

FORWARD_SPEED = 150
ROTATION_SPEED = 70

K_STOP_LEFT = 0.00400
K_STOP_RIGHT = 0.00450
BRAKING_TIME = 0.5

Kp_angle = 80
Kp_lateral = 300
MAX_CORRECTION = 30

DT = 0.05
WAYPOINT_TOLERANCE = 0.020
ANGLE_TOLERANCE = 0.5
MAX_FORWARD_ERROR = 0.35


# ==========================================================
# 2. AUXILIARY FUNCTIONS
# ==========================================================

def motors(left_speed=0, right_speed=0):
    return {
        "motor.left.target": [int(np.clip(left_speed, -500, 500))],
        "motor.right.target": [int(np.clip(right_speed, -500, 500))]
    }


def normalize_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def initialize_path_state():
    return {
        "rotation_direction": None,
        "stop_error": 0.0,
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

    # Manage waypoints.
    while True:

        start = path[waypoint_index - 1]
        target = path[waypoint_index]

        segment = target - start
        length = np.linalg.norm(segment)

        if length < 1e-9:
            await node.set_variables(motors())
            raise ValueError("Invalid path segment")

        direction = segment / length
        distance = np.linalg.norm(target - pos)
        progress = np.dot(pos - start, direction)

        if mode != "FORWARD":
            break

        if waypoint_index == len(path) - 1:
            # if progress >= length:
            #     await node.set_variables(motors())
            #     raise RuntimeError("Final waypoint exceeded")
            # break

        next_segment = path[waypoint_index + 1] - target
        next_length = np.linalg.norm(next_segment)

        if next_length < 1e-9:
            await node.set_variables(motors())
            raise ValueError("Invalid next segment")

        same_direction = np.allclose(
            direction, next_segment / next_length,
            atol=1e-6
        )

        # Continue without stopping on straight segments.
        if same_direction and (
            distance <= WAYPOINT_TOLERANCE
            or progress >= length
        ):
            waypoint_index += 1
            continue

        # Stop before changing direction.
        if distance <= WAYPOINT_TOLERANCE:
            waypoint_index += 1
            return await brake("BRAKE")

        if progress >= length:
            break

        break

    # Angular and lateral errors.
    target_theta = np.arctan2(-direction[1], direction[0])

    angle_error = normalize_angle(
        target_theta - current_theta
    )

    # Rotate towards the waypoint.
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

    # Stop and realign if the robot deviates significantly.
    if abs(angle_error) > MAX_FORWARD_ERROR:
        await node.set_variables(motors())
        state["brake_start"] = time.monotonic()

        await client.sleep(DT)
        return waypoint_index, "BRAKE", False

    # Slow down when approaching the waypoint.
    forward_speed = min(speed, max(40, 1500 * distance))

    # Move straight without continuous steering correction.
    await node.set_variables(motors(
        forward_speed,
        forward_speed
    ))

    await client.sleep(DT)

    return waypoint_index, "FORWARD", False
