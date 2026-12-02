#!/usr/bin/env python3
"""
STEP 1/3 - Record raw sensor data for covariance tuning
=======================================================

Logs, at every camera frame:
    * camera pose        (cam_x, cam_y [m], cam_th [rad])      <- map.py
    * wheel speeds       (vl, vr  [Thymio units])              <- encoders / motor.*.speed
    * optional ground truth (gt_x, gt_y, gt_th) that YOU measured with a ruler

Record two kinds of logs (the more, the better):

  A) STATIC  - the robot sits still somewhere on the board. This gives the
               camera noise floor.

        python 1_record_tuning_data.py --out logs/static_A.csv --duration 30 \
               --gt 0.30 0.22 0

  B) MOVING  - the robot drives around (use --drive for a built-in excitation
               pattern, or push it by hand with --no-drive and motors off).
               This gives dynamic errors, odometry drift and the data that is
               used to tune Q.

        python 1_record_tuning_data.py --out logs/moving_A.csv --duration 90 --drive

Press q in the preview window (or Ctrl-C) to stop early.

NOTE ON IMPORTING map.py
------------------------
map.py calls main_loop() at import time, which would block. This script loads
it with that last line stripped, so you do not need to modify map.py.
(You should still guard it with `if __name__ == "__main__":` at some point.)
"""

import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np
import cv2

# ---------------------------------------------------------------------------
# Convention switch
# ---------------------------------------------------------------------------
# map.py returns theta in degrees, 0..360.
CAM_THETA_SIGN = +1.0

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


def scalar(v):
    return float(np.asarray(v, dtype=float).ravel()[0])


# ---------------------------------------------------------------------------
# Loading the user's modules
# ---------------------------------------------------------------------------
def load_map_module(map_path):
    """Execute map.py without its trailing `main_loop()` call."""
    lines = Path(map_path).read_text().rstrip().splitlines()
    while lines and lines[-1].strip() == "main_loop()":
        lines.pop()

    try:
        import Affichage  # noqa: F401
    except ImportError:
        sys.modules["Affichage"] = types.ModuleType("Affichage")

    mod = types.ModuleType("thymio_map")
    exec(compile("\n".join(lines), str(map_path), "exec"), mod.__dict__)
    return mod


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------
def get_cam_pose(mod, frame, H):
    """Return (xy [m], theta [rad]) or None."""
    if H is None:
        return None
    res = mod.cam_find_ends(frame, H)      # may be a 3- or 4-tuple (see map.py)
    pose = res[0]
    if pose is None:
        return None
    x, y, th_deg = pose
    return np.array([x, y]), wrap(CAM_THETA_SIGN * np.deg2rad(th_deg))


# ---------------------------------------------------------------------------
# Thymio helpers
# ---------------------------------------------------------------------------
def connect_thymio():
    from tdmclient import ClientAsync
    client = ClientAsync()
    node = client.aw(client.wait_for_node())
    client.aw(node.lock())
    client.aw(node.wait_for_variables(
        {"motor.left.speed", "motor.right.speed"}))
    return client, node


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
    ap.add_argument("--camera", type=int, default=1, help="cv2.VideoCapture index")
    ap.add_argument("--code-dir", default=".", help="folder with map.py")
    ap.add_argument("--no-thymio", action="store_true", help="camera only (no encoders)")
    ap.add_argument("--drive", action="store_true",
                    help="drive the robot with a built-in excitation pattern (WATCH IT: it can leave the board)")
    ap.add_argument("--speed", type=float, default=100.0, help="base motor speed for --drive")
    ap.add_argument("--gt", nargs=3, type=float, metavar=("X_M", "Y_M", "THETA_DEG"),
                    help="hand-measured ground-truth pose for STATIC logs "
                         "(same convention as the map.py overlay)")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    code_dir = Path(args.code_dir).resolve()
    mod = load_map_module(code_dir / "map.py")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera}")

    client = node = None
    if not args.no_thymio:
        client, node = connect_thymio()

    if args.gt:
        gt = [args.gt[0], args.gt[1], wrap(CAM_THETA_SIGN * np.deg2rad(args.gt[2]))]
    else:
        gt = [np.nan] * 3

    rows = []
    last_cmd = None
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

            H = mod.detect_board(frame)
            cam = get_cam_pose(mod, frame, H)
            cam_row = [np.nan] * 3
            if cam is not None:
                cam_row = [cam[0][0], cam[0][1], cam[1]]

            vl = vr = np.nan

            if node is not None:
                if args.drive:
                    cmd = drive_command(t, args.speed)
                    if cmd != last_cmd:
                        set_motors(client, node, *cmd)
                        last_cmd = cmd

                client.aw(client.sleep(0.01))   # let tdmclient refresh variables
                vl = scalar(node["motor.left.speed"])
                vr = scalar(node["motor.right.speed"])

            rows.append([t] + cam_row + [vl, vr] + gt)

            if not args.no_preview:
                cv2.putText(frame, f"t={t:5.1f}s  rows={len(rows)}", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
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
    print("\nNext: python 2_estimate_R_from_logs.py --static logs/static_*.csv --moving logs/moving_*.csv")


if __name__ == "__main__":
    main()