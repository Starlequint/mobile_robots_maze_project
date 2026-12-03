#!/usr/bin/env python3
"""
STEP 1/3 - Record raw sensor data for covariance tuning (standalone)
====================================================================

No dependency on map.py or the notebook: the ArUco detection below is a copy of
detect_board() / cam_find_ends() from main.ipynb.

How the pose is obtained (same as the notebook):
    * ArUco IDs 0..3 on the board corners  -> homography H (all 4 must be visible)
    * ArUco ID 4 on the Thymio             -> x, y [m] and heading
    * (the "pink square" drawn in the notebook is only the overlay of detected markers)

Logs at every camera frame:
    t, cam_x, cam_y [m], cam_th [rad], vl, vr [Thymio units], gt_x, gt_y, gt_th

Examples
--------
  STATIC (robot sits still):
      python 1_record_tuning_data.py --out logs/static_A.csv --duration 30 --gt 0.30 0.22 0
  MOVING (built-in excitation pattern; watch the robot!):
      python 1_record_tuning_data.py --out logs/moving_A.csv --duration 90 --drive
  Camera only, to check detection first:
      python 1_record_tuning_data.py --out logs/test.csv --duration 10 --no-thymio

Press q in the preview window (or Ctrl-C) to stop early.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import cv2

# ---------------------------------------------------------------------------
# Board / ArUco parameters  (copied from main.ipynb)
# ---------------------------------------------------------------------------
SQUARE_SIZE = 0.149
N_ROWS, N_COLS = 5, 7
CELL_PX = 40
CELL_SIZE_M = SQUARE_SIZE
BOARD_W = N_COLS * CELL_PX
BOARD_H = N_ROWS * CELL_PX
OFFSET = 0 / 14.9 * CELL_PX

THYMIO_ID = 4
CAM_THETA_SIGN = +1.0          # notebook convention: degrees 0..360, then deg2rad + wrap

detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))

COLUMNS = ["t", "cam_x", "cam_y", "cam_th",
           "vl", "vr",
           "gt_x", "gt_y", "gt_th"]

# Excitation pattern for --drive: (left multiplier, right multiplier, seconds)
DRIVE_SCRIPT = [
    (1.0, 1.0, 2.5), (0.8, -0.8, 1.5), (1.0, 1.0, 2.0), (-0.8, 0.8, 3.0),
    (1.0, 0.6, 2.5), (0.6, 1.0, 2.5), (-1.0, -1.0, 1.5), (0.0, 0.0, 1.0),
]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# Camera: one detection pass per frame
# ---------------------------------------------------------------------------
def detect_markers(frame):
    corners, ids, _ = detector.detectMarkers(frame)
    markers = {}
    if ids is not None:
        for mid, c in zip(ids.flatten(), corners):
            markers[int(mid)] = c[0]
    return markers


def board_homography(markers):
    """Homography camera px -> board px, or None if markers 0..3 are not all seen."""
    if not all(i in markers for i in range(4)):
        return None
    src = np.float32([markers[0][2], markers[1][3], markers[2][0], markers[3][1]])
    dst = np.float32([[-OFFSET, -OFFSET],
                      [BOARD_W + OFFSET, -OFFSET],
                      [BOARD_W + OFFSET, BOARD_H + OFFSET],
                      [-OFFSET, BOARD_H + OFFSET]])
    return cv2.getPerspectiveTransform(src, dst)


def thymio_pose(markers, H):
    """Return (x_m, y_m, theta_rad) from marker 4, or None."""
    if H is None or THYMIO_ID not in markers:
        return None
    pts = markers[THYMIO_ID]

    def to_board(p):
        return cv2.perspectiveTransform(np.float32([[p]]), H)[0, 0]

    x, y = to_board(np.mean(pts, axis=0))
    fx, fy = to_board((pts[0] + pts[1]) / 2)
    theta_deg = np.degrees(np.arctan2(y - fy, fx - x)) % 360
    x_m = x / CELL_PX * CELL_SIZE_M
    y_m = y / CELL_PX * CELL_SIZE_M
    return x_m, y_m, wrap(CAM_THETA_SIGN * np.deg2rad(theta_deg))


# ---------------------------------------------------------------------------
# Thymio helpers
# ---------------------------------------------------------------------------
def connect_thymio():
    from tdmclient import ClientAsync
    client = ClientAsync()
    node = client.aw(client.wait_for_node())
    client.aw(node.lock())
    client.aw(node.wait_for_variables({"motor.left.speed", "motor.right.speed"}))
    return client, node


def scalar(node, name):
    return float(np.asarray(node[name], dtype=float).ravel()[0])


def drive_command(t, speed):
    total = sum(s[2] for s in DRIVE_SCRIPT)
    tt = t % total
    for a, b, dur in DRIVE_SCRIPT:
        if tt < dur:
            return int(a * speed), int(b * speed)
        tt -= dur
    return 0, 0


def set_motors(client, node, left, right):
    client.aw(node.set_variables({
        "motor.left.target": [int(left)],
        "motor.right.target": [int(right)],
    }))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--duration", type=float, default=60.0, help="seconds")
    ap.add_argument("--camera", type=int, default=1, help="cv2.VideoCapture index (notebook uses 1)")
    ap.add_argument("--no-thymio", action="store_true", help="camera only (no encoders)")
    ap.add_argument("--drive", action="store_true",
                    help="drive the robot with a built-in excitation pattern (it can leave the board)")
    ap.add_argument("--speed", type=float, default=100.0, help="base motor speed for --drive")
    ap.add_argument("--gt", nargs=3, type=float, metavar=("X_M", "Y_M", "THETA_DEG"),
                    help="hand-measured ground-truth pose for STATIC logs")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera} (try --camera 0)")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)     # same as project_FSM
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    client = node = None
    if not args.no_thymio:
        client, node = connect_thymio()

    if args.gt:
        gt = [args.gt[0], args.gt[1], wrap(CAM_THETA_SIGN * np.deg2rad(args.gt[2]))]
    else:
        gt = [np.nan] * 3

    rows = []
    last_cmd = None
    H = None                         # board is fixed: keep the last valid homography
    n_board = n_pose = 0
    last_print = 0.0
    t0 = time.time()
    print(f"Recording for {args.duration:.0f} s ... (q to stop)")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.time() - t0
            if t > args.duration:
                break

            markers = detect_markers(frame)
            Hn = board_homography(markers)
            if Hn is not None:
                H = Hn                # refresh when all 4 corners are visible
                n_board += 1
            pose = thymio_pose(markers, H)

            cam_row = [np.nan] * 3
            if pose is not None:
                cam_row = list(pose)
                n_pose += 1

            vl = vr = np.nan
            if node is not None:
                if args.drive:
                    cmd = drive_command(t, args.speed)
                    if cmd != last_cmd:
                        set_motors(client, node, *cmd)
                        last_cmd = cmd
                client.aw(client.sleep(0.01))     # let tdmclient refresh variables
                vl = scalar(node, "motor.left.speed")
                vr = scalar(node, "motor.right.speed")

            rows.append([t] + cam_row + [vl, vr] + gt)

            if t - last_print > 1.0:              # 1 Hz diagnostic
                last_print = t
                print(f"  t={t:5.1f}s  markers seen={sorted(markers)}  "
                      f"board H={'ok' if H is not None else 'MISSING (need ids 0-3)'}  "
                      f"robot id{THYMIO_ID}={'ok' if pose is not None else 'not seen'}")

            if not args.no_preview:
                cv2.aruco.drawDetectedMarkers(
                    frame, [m.reshape(1, 4, 2) for m in markers.values()],
                    np.array(list(markers.keys())).reshape(-1, 1) if markers else None)
                msg = (f"t={t:5.1f}s rows={len(rows)} "
                       f"board={'OK' if H is not None else 'NO'} "
                       f"robot={'OK' if pose is not None else 'NO'}")
                cv2.putText(frame, msg, (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0) if pose is not None else (0, 0, 255), 2)
                cv2.imshow("recording", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                set_motors(client, node, 0, 0)
                client.aw(node.unlock())
            except Exception:
                pass
        cap.release()
        cv2.destroyAllWindows()

    if not rows:
        sys.exit("No data recorded.")

    arr = np.array(rows, dtype=float)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out, arr, delimiter=",", header=",".join(COLUMNS), comments="")

    cam_ok = np.isfinite(arr[:, 1:4]).all(axis=1).mean() * 100
    rate = (len(arr) - 1) / max(arr[-1, 0] - arr[0, 0], 1e-9)
    print(f"\nSaved {len(arr)} rows to {out}  (~{rate:.1f} Hz)")
    print(f"  camera valid     : {cam_ok:5.1f} %")
    if cam_ok < 50:
        print("  -> low: check the 1 Hz lines above. 'MISSING' = the 4 corner markers "
              "(ids 0-3) are not all visible; 'not seen' = robot marker id 4 is hidden "
              "or the wrong id.")
    print("\nNext: python 2_estimate_R_from_logs.py --static logs/static_*.csv --moving logs/moving_*.csv")


if __name__ == "__main__":
    main()