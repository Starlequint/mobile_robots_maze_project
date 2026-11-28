#!/usr/bin/env python3
"""
STEP 2/3 - Estimate the measurement covariances R_cam, R_ir, R_enc
==================================================================

Inputs : CSV logs written by 1_record_tuning_data.py
Output : tuned_R.json  (read automatically by 3_tune_Q_and_check.py)
         + a block you can paste into PoseKalman.__init__

    python 2_estimate_R_from_logs.py --static logs/static_*.csv --moving logs/moving_*.csv

How each R is obtained
----------------------
R_cam  Static logs: scatter of the camera pose around its own mean (pure
       noise).  No static log? Falls back to the second-difference method on
       the moving logs (Var[x(k+1) - 2x(k) + x(k-1)] = 6 sigma^2 for white noise).

R_ir   Scatter of (IR pose - camera pose) on the moving logs, minus the camera
       variance (they are independent).  Static IR scatter is used as a lower
       bound.  Robust (MAD-based) so the occasional wrong wall association does
       not blow the value up; outlier fraction is reported - use a gate for those.

R_enc  Odometry is dead-reckoned over windows of --lag samples starting from
       the camera pose and compared with the camera pose at the end of the
       window.  Speed factor, effective wheel base and sign conventions are
       fitted first (grid search), then the residual is converted to a
       per-step variance (random-walk assumption: var_step = var_window / lag).
       Because your notebook builds pos_enc from the *previous filtered pose*,
       the previous posterior variance (~ camera variance) is added too.

All values are VARIANCES in m^2 and rad^2 (what np.diag() in the filter wants).
"""

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_SPEED_FACTOR = 0.0004      # m/s per Thymio speed unit (map.py)
DEFAULT_WHEEL_BASE = 0.095         # m (map.py)

# Never return a variance below this (avoids a singular / over-trusting filter)
MIN_VAR = np.array([0.001 ** 2, 0.001 ** 2, np.deg2rad(0.3) ** 2])


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def circ_mean(a):
    return np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a)))


def load(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    return {n: np.atleast_1d(d[n]).astype(float) for n in d.dtype.names}


def robust_sigma(r):
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return np.nan
    return 1.4826 * np.median(np.abs(r - np.median(r)))


def robust_mse(r):
    """Robust variance + squared bias (median)."""
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return np.nan
    return robust_sigma(r) ** 2 + np.median(r) ** 2


def outlier_fraction(r, k=4.0):
    r = r[np.isfinite(r)]
    s = robust_sigma(r)
    if len(r) == 0 or not np.isfinite(s) or s == 0:
        return 0.0
    return float(np.mean(np.abs(r - np.median(r)) > k * s))


def fmt(var):
    """Pretty print: sigma in mm, mm, deg."""
    s = np.sqrt(var)
    return f"sigma = [{s[0]*1e3:6.2f} mm, {s[1]*1e3:6.2f} mm, {np.degrees(s[2]):6.2f} deg]"


# ---------------------------------------------------------------------------
# R_cam and the static part of R_ir
# ---------------------------------------------------------------------------
def static_variances(logs, prefix, min_samples=10):
    """Scatter around the per-file mean. Returns (var[3], residuals[3 lists]) or None."""
    res = [[], [], []]
    for d in logs:
        x, y, th = d[f"{prefix}_x"], d[f"{prefix}_y"], d[f"{prefix}_th"]
        m = np.isfinite(x) & np.isfinite(y) & np.isfinite(th)
        if m.sum() < min_samples:
            continue
        res[0].append(x[m] - np.median(x[m]))
        res[1].append(y[m] - np.median(y[m]))
        res[2].append(wrap(th[m] - circ_mean(th[m])))
    if not res[0]:
        return None
    res = [np.concatenate(r) for r in res]
    return np.array([robust_mse(r) for r in res]), res


def report_static_bias(logs, prefix):
    for d in logs:
        gt = np.array([d["gt_x"][0], d["gt_y"][0], d["gt_th"][0]])
        if not np.all(np.isfinite(gt)):
            continue
        m = np.isfinite(d[f"{prefix}_x"]) & np.isfinite(d[f"{prefix}_y"]) & np.isfinite(d[f"{prefix}_th"])
        if m.sum() < 10:
            continue
        b = np.array([np.median(d[f"{prefix}_x"][m]) - gt[0],
                      np.median(d[f"{prefix}_y"][m]) - gt[1],
                      wrap(circ_mean(d[f"{prefix}_th"][m]) - gt[2])])
        print(f"      bias vs hand-measured pose ({prefix}): "
              f"[{b[0]*1e3:+.1f} mm, {b[1]*1e3:+.1f} mm, {np.degrees(b[2]):+.2f} deg]")


def second_difference_variance(logs):
    """Camera noise from moving logs, white-noise assumption."""
    res = [[], [], []]
    for d in logs:
        for j, key in enumerate(["cam_x", "cam_y", "cam_th"]):
            v = d[key]
            ok = np.isfinite(v[2:]) & np.isfinite(v[1:-1]) & np.isfinite(v[:-2])
            e = v[2:] - 2 * v[1:-1] + v[:-2]
            if j == 2:
                e = wrap(e)
            res[j].append(e[ok])
    res = [np.concatenate(r) if r else np.array([]) for r in res]
    if any(len(r) < 10 for r in res):
        return None
    return np.array([robust_mse(r) / 6.0 for r in res])


# ---------------------------------------------------------------------------
# R_ir on moving logs
# ---------------------------------------------------------------------------
def ir_residuals(logs):
    """IR - camera, for positions and heading (separately: heading is often missing)."""
    rx, ry, rt = [], [], []
    n_rows = n_pos = n_full = 0
    for d in logs:
        cam_ok = np.isfinite(d["cam_x"]) & np.isfinite(d["cam_y"]) & np.isfinite(d["cam_th"])
        pos_ok = cam_ok & np.isfinite(d["ir_x"]) & np.isfinite(d["ir_y"])
        full_ok = pos_ok & np.isfinite(d["ir_th"])
        n_rows += cam_ok.sum()
        n_pos += pos_ok.sum()
        n_full += full_ok.sum()
        rx.append((d["ir_x"] - d["cam_x"])[pos_ok])
        ry.append((d["ir_y"] - d["cam_y"])[pos_ok])
        rt.append(wrap(d["ir_th"] - d["cam_th"])[full_ok])
    cat = lambda l: np.concatenate(l) if l else np.array([])
    return cat(rx), cat(ry), cat(rt), n_rows, n_pos, n_full


# ---------------------------------------------------------------------------
# Odometry fitting (R_enc, speed factor, wheel base, sign conventions)
# ---------------------------------------------------------------------------
def prep_windows(d, L):
    t = d["t"]
    n = len(t)
    if n <= L + 2:
        return None
    dt = np.diff(t, prepend=t[0])
    starts = np.arange(0, n - L, L)
    ends = starts + L
    idx = starts[:, None] + np.arange(1, L + 1)[None, :]
    VL, VR, DT = d["vl"][idx], d["vr"][idx], dt[idx]

    cx, cy, ct = d["cam_x"], d["cam_y"], d["cam_th"]
    ok = (np.isfinite(cx[starts]) & np.isfinite(cy[starts]) & np.isfinite(ct[starts])
          & np.isfinite(cx[ends]) & np.isfinite(cy[ends]) & np.isfinite(ct[ends])
          & np.all(np.isfinite(VL) & np.isfinite(VR) & (DT > 0) & (DT < 0.5), axis=1))
    if ok.sum() < 3:
        return None
    s, e = starts[ok], ends[ok]
    return dict(VL=VL[ok], VR=VR[ok], DT=DT[ok],
                x0=cx[s], y0=cy[s], t0=ct[s],
                x1=cx[e], y1=cy[e], t1=ct[e])


def window_errors(w, kv, b, ys, ts):
    dist = kv * (w["VL"] + w["VR"]) / 2 * w["DT"]
    dth = ts * kv * (w["VR"] - w["VL"]) * w["DT"] / b
    th_before = w["t0"][:, None] + np.cumsum(dth, axis=1) - dth
    th_mid = th_before + dth / 2
    px = w["x0"] + np.sum(dist * np.cos(th_mid), axis=1)
    py = w["y0"] + ys * np.sum(dist * np.sin(th_mid), axis=1)
    pth = w["t0"] + dth.sum(axis=1)
    return w["x1"] - px, w["y1"] - py, wrap(w["t1"] - pth)


def fit_cost(windows, kv, b, ys, ts, sig_p=0.01, sig_t=0.05):
    cost, n = 0.0, 0
    for w in windows:
        ex, ey, et = window_errors(w, kv, b, ys, ts)
        c = np.minimum((ex ** 2 + ey ** 2) / sig_p ** 2 + et ** 2 / sig_t ** 2, 25.0)
        cost += c.sum()
        n += len(c)
    return cost / max(n, 1)


def fit_odometry(windows):
    best = None
    for ys in (-1.0, 1.0):
        for ts in (1.0, -1.0):
            for ks in np.arange(0.6, 1.601, 0.025):
                for bs in np.arange(0.7, 1.401, 0.025):
                    c = fit_cost(windows, DEFAULT_SPEED_FACTOR * ks, DEFAULT_WHEEL_BASE * bs, ys, ts)
                    if best is None or c < best[0]:
                        best = (c, ks, bs, ys, ts)
    _, ks0, bs0, ys, ts = best
    # refine
    for ks in np.arange(ks0 - 0.025, ks0 + 0.0251, 0.005):
        for bs in np.arange(bs0 - 0.025, bs0 + 0.0251, 0.005):
            c = fit_cost(windows, DEFAULT_SPEED_FACTOR * ks, DEFAULT_WHEEL_BASE * bs, ys, ts)
            if c < best[0]:
                best = (c, ks, bs, ys, ts)
    c, ks, bs, ys, ts = best
    return DEFAULT_SPEED_FACTOR * ks, DEFAULT_WHEEL_BASE * bs, ys, ts, c


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--static", nargs="*", default=[], help="static CSV logs")
    ap.add_argument("--moving", nargs="*", default=[], help="moving CSV logs")
    ap.add_argument("--lag", type=int, default=10, help="odometry window length (samples)")
    ap.add_argument("--enc-prior-factor", type=float, default=1.0,
                    help="multiple of camera variance added to R_enc (prior-pose uncertainty)")
    ap.add_argument("--inflate", type=float, default=1.0,
                    help="final safety multiplier on all three R (>1 = trust sensors less)")
    ap.add_argument("--out", default="tuned_R.json")
    args = ap.parse_args()

    static = [load(p) for p in args.static]
    moving = [load(p) for p in args.moving]
    if not static and not moving:
        ap.error("give at least one --static or --moving log")

    result = {}

    # ----------------------------- R_cam ---------------------------------
    print("\n=== R_cam ===")
    sv = static_variances(static, "cam")
    if sv is not None:
        R_cam = sv[0]
        print(f"  from static logs      : {fmt(R_cam)}")
        report_static_bias(static, "cam")
    else:
        R_cam = second_difference_variance(moving) if moving else None
        if R_cam is None:
            raise SystemExit("Not enough camera data to estimate R_cam.")
        print(f"  from 2nd differences  : {fmt(R_cam)}   (no static log; slightly pessimistic)")
    R_cam = np.maximum(R_cam, MIN_VAR)

    # ----------------------------- R_ir ----------------------------------
    print("\n=== R_ir ===")
    R_ir_static = None
    sv = static_variances(static, "ir")
    if sv is not None:
        R_ir_static = sv[0]
        print(f"  static scatter        : {fmt(R_ir_static)}   outliers>4sigma: "
              f"{[f'{outlier_fraction(r)*100:.1f}%' for r in sv[1]]}")
        report_static_bias(static, "ir")

    R_ir_moving = None
    if moving:
        rx, ry, rt, n_rows, n_pos, n_full = ir_residuals(moving)
        if n_rows:
            print(f"  IR position valid in {100*n_pos/n_rows:.1f} % of camera frames, "
                  f"position+heading in {100*n_full/n_rows:.1f} %")
        if len(rx) >= 10:
            raw = np.array([robust_mse(rx), robust_mse(ry),
                            robust_mse(rt) if len(rt) >= 10 else np.nan])
            if len(rt) < 10:
                raw[2] = R_ir_static[2] + R_cam[2] if R_ir_static is not None else np.deg2rad(3) ** 2
                print("  (too few IR headings for a heading estimate, using fallback)")
            print(f"  (IR - cam) residuals  : {fmt(raw)}   outliers>4sigma: "
                  f"{outlier_fraction(rx)*100:.1f}% / {outlier_fraction(ry)*100:.1f}%")
            R_ir_moving = np.maximum(raw - R_cam, 0.1 * raw)
            print(f"  minus camera variance : {fmt(R_ir_moving)}")
            if np.sqrt(raw[0]) > 0.05 or np.sqrt(raw[2]) > np.deg2rad(20):
                print("  WARNING: IR and camera disagree by a lot. Most likely the angle/axis "
                      "conventions differ (see CAM_THETA_SIGN in file 1), or the map resolution/"
                      "units passed to position_from_ir_sensors are wrong.")
        else:
            print("  too few simultaneous IR+camera samples on the moving logs.")

    candidates = [v for v in (R_ir_static, R_ir_moving) if v is not None]
    if candidates:
        R_ir = np.maximum.reduce(candidates)
    else:
        R_ir = np.array([0.03, 0.03, 0.03])
        print("  no usable IR data - keeping the notebook default.")
    R_ir = np.maximum(R_ir, MIN_VAR)

    # ----------------------------- R_enc ---------------------------------
    print("\n=== R_enc / odometry calibration ===")
    kv, wb, ys, ts = DEFAULT_SPEED_FACTOR, DEFAULT_WHEEL_BASE, -1.0, 1.0
    R_enc = np.array([0.02, 0.02, 0.02])
    windows = [w for w in (prep_windows(d, args.lag) for d in moving) if w is not None]
    if windows:
        kv, wb, ys, ts, c = fit_odometry(windows)
        print(f"  windows used          : {sum(len(w['x0']) for w in windows)} x {args.lag} samples")
        print(f"  speed factor          : {kv:.6f} m/s per unit   (map.py uses {DEFAULT_SPEED_FACTOR})")
        print(f"  effective wheel base  : {wb*1e3:.1f} mm           (map.py uses {DEFAULT_WHEEL_BASE*1e3:.0f})")
        print(f"  y_sign / turn_sign    : {ys:+.0f} / {ts:+.0f}")
        ex, ey, et = [np.concatenate(a) for a in zip(*[window_errors(w, kv, wb, ys, ts) for w in windows])]
        win_var = np.array([robust_mse(ex), robust_mse(ey), robust_mse(et)])
        print(f"  window error ({args.lag} steps) : {fmt(win_var)}")
        odo_step = np.maximum(win_var - 2 * R_cam, 0.1 * win_var) / args.lag
        print(f"  per-step odometry     : {fmt(odo_step)}")
        R_enc = odo_step + args.enc_prior_factor * R_cam
        R_enc = np.maximum(R_enc, MIN_VAR)
        print(f"  R_enc (+prior var)    : {fmt(R_enc)}")
    else:
        print("  no usable moving log with wheel speeds - keeping notebook default for R_enc "
              "(record a --moving log with the Thymio connected).")

    # ----------------------------- output --------------------------------
    R_cam, R_ir, R_enc = (args.inflate * R_cam, args.inflate * R_ir, args.inflate * R_enc)

    result = {
        "R_cam": R_cam.tolist(), "R_ir": R_ir.tolist(), "R_enc": R_enc.tolist(),
        "speed_factor": kv, "wheel_base": wb, "y_sign": ys, "turn_sign": ts,
        "lag": args.lag,
        "units": "variances: m^2, m^2, rad^2",
    }
    Path(args.out).write_text(json.dumps(result, indent=2))

    print(f"\nSaved {args.out}\n")
    print("Paste into PoseKalman.__init__ (units: m, m, rad):")
    print("-" * 60)
    for name, R in (("R_cam", R_cam), ("R_ir", R_ir), ("R_enc", R_enc)):
        print(f"self.{name} = np.diag([{R[0]:.3e}, {R[1]:.3e}, {R[2]:.3e}])")
    print("-" * 60)
    print("Then run: python 3_tune_Q_and_check.py --moving logs/moving_*.csv")


if __name__ == "__main__":
    main()