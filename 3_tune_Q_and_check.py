#!/usr/bin/env python3
"""
STEP 3/3 - Tune the process noise Q and check filter consistency
================================================================

Replays recorded moving logs through an exact copy of your PoseKalman
(state [x, y, theta, vx, vy, omega], sequential encoder -> camera updates,
encoder "measurement" = previous filtered pose + odometry increment) and
finds the Q that maximises the innovation likelihood:

    NLL = sum over updates of 0.5 * ( log det S + y^T S^-1 y )

R_cam / R_enc are taken from tuned_R.json (step 2) and held fixed,
because Q and R are not jointly identifiable from innovations alone.
Add --tune-R-scale to also fit one multiplier per R as a final polish.

IMPORTANT - encoder model
-------------------------
In your notebook pos_enc = previous *filtered* pose + odometry increment. That
"measurement" is built from the filter's own state, so it largely repeats the
prediction and its innovations are NOT independent information (NIS enc comes
out far below 3, and Q gets pushed to its lower bound if you let it count).
By default the encoder innovations are therefore left out of the likelihood
(the encoder update still runs inside the filter). The cleaner fix is to feed
the encoders as a velocity measurement [vx, vy, omega] on the velocity states,
or as a control input in predict(); then R_enc becomes a normal sensor noise.

    python 3_tune_Q_and_check.py --moving logs/moving_*.csv
    python 3_tune_Q_and_check.py --moving logs/moving_*.csv --tune-R-scale --plot

Diagnostics printed before / after tuning
-----------------------------------------
NIS   mean normalised innovation squared per sensor; should be ~3 (3 dof).
        above the band -> filter over-confident (R or Q too small)
        below the band -> filter under-confident (R or Q too large)
Whiteness  lag-1 autocorrelation of camera innovations; should be ~0.
Dropout test  camera withheld during the first second of every 3 s; the filter
        has to coast on encoders + model, and is scored against the withheld
        camera pose.
"""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from scipy.optimize import minimize
except ImportError:  # fallback below
    minimize = None

DEFAULT_Q = np.array([1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2])   # as in the notebook
DEFAULT_R = {
    "R_cam": [0.005**2, 0.005**2, 0.030**2],
    "R_enc": [0.020**2, 0.020**2, 0.100**2],
}
LOG10_Q_BOUNDS = (-10.0, 2.0)
LOG10_RS_BOUNDS = (-1.0, 1.0)
BURN_IN = 20


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    return {n: np.atleast_1d(d[n]).astype(float) for n in d.dtype.names}


# ---------------------------------------------------------------------------
# Filter (identical equations to the notebook's PoseKalman)
# ---------------------------------------------------------------------------
class PoseKF:
    def __init__(self, dt, q_diag, x0, P0):
        self.F = np.eye(6)
        self.F[0, 3] = self.F[1, 4] = self.F[2, 5] = dt
        self.Q = np.diag(q_diag)
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.x = np.zeros(6)
        self.x[:3] = x0
        self.P = P0.copy()

    def predict(self, dt):
        self.F[0, 3] = self.F[1, 4] = self.F[2, 5] = dt
        self.x = self.F @ self.x
        self.x[2] = wrap(self.x[2])
        self.P = self.F @ self.P @ self.F.T + self.Q * (dt / 0.05)

    def update(self, z, R):
        y = z - self.H @ self.x[:]
        y[2] = wrap(y[2])
        S = self.H @ self.P @ self.H.T + R
        K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T
        self.x = self.x + K @ y
        self.x[2] = wrap(self.x[2])
        A = np.eye(6) - K @ self.H
        self.P = A @ self.P @ A.T + K @ R @ K.T
        nis = float(y @ np.linalg.solve(S, y))
        logdet = np.linalg.slogdet(S)[1]
        return y, nis, logdet


def odom_step(pose, vl, vr, dt, odo):
    kv, b, ys, ts = odo["speed_factor"], odo["wheel_base"], odo["y_sign"], odo["turn_sign"]
    d = kv * (vl + vr) / 2 * dt
    dth = ts * kv * (vr - vl) * dt / b
    thm = pose[2] + dth / 2
    return np.array([pose[0] + d * np.cos(thm),
                     pose[1] + ys * d * np.sin(thm),
                     wrap(pose[2] + dth)])


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------
def replay(d, q, Rs, odo, dt, cam_mask=None, collect=False, nll_enc=False):
    n = len(d["t"])
    cam = np.c_[d["cam_x"], d["cam_y"], d["cam_th"]]
    cam_ok = np.isfinite(cam).all(axis=1)
    enc_ok = np.isfinite(d["vl"]) & np.isfinite(d["vr"])
    step_dt = np.diff(d["t"], prepend=d["t"][0])
    step_dt = np.where((step_dt > 0) & (step_dt < 0.5), step_dt, dt)
    step_dt = np.clip(step_dt, 1e-3, 0.25)

    use_cam = cam_ok if cam_mask is None else (cam_ok & ~cam_mask)
    if not use_cam.any():
        return None
    k0 = int(np.argmax(use_cam))

    P0 = np.eye(6)
    P0[:3, :3] = Rs["R_cam"]
    kf = PoseKF(dt, q, cam[k0], P0)
    nll, n_upd = 0.0, 0
    nis = {"cam": [], "enc": []}
    cam_innov = []
    track = np.full((n, 3), np.nan)

    for k in range(k0 + 1, n):
        prev_pose = np.array([*track[k - 1, :2], track[k - 1, 2]]) if k - 1 > k0 else np.r_[cam[k0]]
        if not np.all(np.isfinite(prev_pose)):
            prev_pose = kf.x[:3].copy()

        z_enc = None
        if enc_ok[k]:
            z_enc = odom_step(prev_pose, d["vl"][k], d["vr"][k], step_dt[k], odo)

        camera_used = bool(use_cam[k])
        if camera_used and z_enc is not None:
            innovation = cam[k] - z_enc
            innovation[2] = wrap(innovation[2])
            covariance = kf.P[:3, :3] + Rs["R_enc"] + Rs["R_cam"]
            distance = float(innovation @ np.linalg.solve(covariance, innovation))
            camera_used = np.isfinite(distance) and distance <= 16.27

        kf.predict(step_dt[k])
        counted = (k - k0) > BURN_IN
        if z_enc is not None:
            y, s, ld = kf.update(z_enc, Rs["R_enc"])
            if counted:
                nis["enc"].append(s)
                if nll_enc:   # off by default: z is built from the previous posterior, so it is not independent
                    nll += 0.5 * (ld + s); n_upd += 1
        if camera_used:
            y, s, ld = kf.update(cam[k], Rs["R_cam"])
            if counted:
                nll += 0.5 * (ld + s); n_upd += 1; nis["cam"].append(s)
            cam_innov.append(y)

        track[k] = kf.x[:3]

    out = {"nll": nll / max(n_upd, 1), "n_upd": n_upd, "track": track}
    if collect:
        out["nis"] = {k: np.array(v) for k, v in nis.items()}
        out["cam_innov"] = np.array(cam_innov)
    return out


def total_nll(logs, q, Rs, odo, dt, nll_enc=False):
    tot, cnt = 0.0, 0
    for d in logs:
        r = replay(d, q, Rs, odo, dt, nll_enc=nll_enc)
        if r is None:
            continue
        tot += r["nll"] * r["n_upd"]
        cnt += r["n_upd"]
    return tot / cnt if cnt else 1e9


def dropout_mask(t, period=3.0, width=1.0):
    return ((t - t[0]) % period < width) & ((t - t[0]) > period)


def dropout_rmse(logs, q, Rs, odo, dt):
    ep, eth = [], []
    for d in logs:
        mask = dropout_mask(d["t"])
        r = replay(d, q, Rs, odo, dt, cam_mask=mask)
        if r is None:
            continue
        cam = np.c_[d["cam_x"], d["cam_y"], d["cam_th"]]
        sel = mask & np.isfinite(cam).all(axis=1) & np.isfinite(r["track"]).all(axis=1)
        if sel.any():
            e = r["track"][sel] - cam[sel]
            ep.append(np.hypot(e[:, 0], e[:, 1]))
            eth.append(np.abs(wrap(e[:, 2])))
    if not ep:
        return np.nan, np.nan
    ep, eth = np.concatenate(ep), np.concatenate(eth)
    return float(np.sqrt(np.mean(ep ** 2))), float(np.sqrt(np.mean(eth ** 2)))


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------
def coordinate_descent(f, x0, bounds, step=0.8, min_step=0.02, max_rounds=60):
    x = np.array(x0, float)
    fx = f(x)
    for _ in range(max_rounds):
        improved = False
        for i in range(len(x)):
            for sgn in (+1, -1):
                y = x.copy()
                y[i] = np.clip(y[i] + sgn * step, *bounds[i])
                fy = f(y)
                if fy < fx - 1e-9:
                    x, fx, improved = y, fy, True
        if not improved:
            step *= 0.5
            if step < min_step:
                break
    return x, fx


def optimise(f, x0, bounds, verbose=True):
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])

    def g(x):
        xc = np.clip(x, lo, hi)
        return f(xc) + 10.0 * np.sum((x - xc) ** 2)

    if minimize is not None:
        res = minimize(g, x0, method="Nelder-Mead",
                       options={"maxiter": 800, "xatol": 1e-2, "fatol": 1e-4,
                                "initial_simplex": None, "adaptive": True})
        x = np.clip(res.x, lo, hi)
        if verbose:
            print(f"  Nelder-Mead: {res.nfev} evaluations, final NLL/update = {res.fun:.4f}")
        return x
    if verbose:
        print("  scipy not found -> coordinate descent")
    x, fx = coordinate_descent(f, x0, bounds)
    if verbose:
        print(f"  coordinate descent: final NLL/update = {fx:.4f}")
    return x


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def consistency_report(logs, q, Rs, odo, dt, title):
    all_nis = {"cam": [], "enc": []}
    innov = []
    for d in logs:
        r = replay(d, q, Rs, odo, dt, collect=True)
        if r is None:
            continue
        for k in all_nis:
            all_nis[k].append(r["nis"][k])
        innov.append(r["cam_innov"])
    print(f"\n--- {title} ---")
    print(f"  Q = diag({', '.join(f'{v:.2e}' for v in q)})")
    for k, v in all_nis.items():
        v = np.concatenate(v) if v else np.array([])
        if len(v) < 5:
            print(f"  NIS {k:3s}: n={len(v)}  (too few updates)")
            continue
        half = 1.96 * np.sqrt(6.0 / len(v))      # mean of n chi2(3) variables
        lo, hi = 3 - half, 3 + half
        m = v.mean()
        verdict = "ok" if lo <= m <= hi else ("OVER-confident" if m > hi else "under-confident")
        print(f"  NIS {k:3s}: mean {m:6.2f}   95% band [{lo:.2f}, {hi:.2f}]   n={len(v):5d}   {verdict}")
    cam_inn = np.vstack(innov) if innov else np.zeros((0, 3))
    if len(cam_inn) > 10:
        ac = [np.corrcoef(cam_inn[:-1, j], cam_inn[1:, j])[0, 1] for j in range(3)]
        print(f"  camera innovation lag-1 autocorr: x {ac[0]:+.2f}  y {ac[1]:+.2f}  th {ac[2]:+.2f}   (want ~0)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--moving", nargs="+", required=True, help="moving CSV logs")
    ap.add_argument("--R", default="tuned_R.json", help="JSON from step 2")
    ap.add_argument("--dt", type=float, default=None,
                    help="filter dt (default: median log period; use the dt of your real loop)")
    ap.add_argument("--tune-R-scale", action="store_true",
                    help="also fit one multiplier per sensor R (after Q)")
    ap.add_argument("--include-enc-nll", action="store_true",
                    help="also count encoder innovations in the likelihood (not recommended with the "
                         "notebook's encoder model, see docstring note)")
    ap.add_argument("--out", default="tuned_filter_params.json")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    logs = [load(p) for p in args.moving]
    dt = args.dt or float(np.median(np.concatenate([np.diff(d["t"]) for d in logs])))
    print(f"filter dt = {dt*1e3:.1f} ms")

    odo = {"speed_factor": 0.00032, "wheel_base": 0.098, "y_sign": -1.0, "turn_sign": 1.0}
    Rjson = dict(DEFAULT_R)
    if Path(args.R).exists():
        j = json.loads(Path(args.R).read_text())
        for k in ("R_cam", "R_enc"):
            Rjson[k] = j[k]
        for k in odo:
            odo[k] = j.get(k, odo[k])
        print(f"loaded R and odometry calibration from {args.R}")
    else:
        print(f"WARNING: {args.R} not found -> notebook default R values and odometry constants. "
              "Run step 2 first for meaningful results.")
    Rs = {k: np.diag(v) for k, v in Rjson.items()}

    # -- before ------------------------------------------------------------
    consistency_report(logs, DEFAULT_Q, Rs, odo, dt, "BEFORE (notebook Q)")
    rp0, rt0 = dropout_rmse(logs, DEFAULT_Q, Rs, odo, dt)
    print(f"  dropout test: position RMSE {rp0*1e3:.1f} mm, heading RMSE {np.degrees(rt0):.2f} deg")

    # -- tune Q ------------------------------------------------------------
    print("\nTuning Q ...")
    x0 = np.log10(DEFAULT_Q)
    f_q = lambda x: total_nll(logs, 10 ** x, Rs, odo, dt, args.include_enc_nll)
    xq = optimise(f_q, x0, [LOG10_Q_BOUNDS] * 6)
    q = 10 ** xq

    # -- optional R scales -------------------------------------------------
    scales = np.ones(2)
    if args.tune_R_scale:
        print("\nPolishing R multipliers (Q fixed) ...")

        def Rscaled(s):
            return {"R_cam": Rs["R_cam"] * s[0], "R_enc": Rs["R_enc"] * s[1]}

        f_r = lambda x: total_nll(logs, q, Rscaled(10 ** x), odo, dt, args.include_enc_nll)
        xs = optimise(f_r, np.zeros(2), [LOG10_RS_BOUNDS] * 2)
        scales = 10 ** xs
        Rs = Rscaled(scales)
        print(f"  multipliers: cam x{scales[0]:.2f}, enc x{scales[1]:.2f}")

    # -- after -------------------------------------------------------------
    consistency_report(logs, q, Rs, odo, dt, "AFTER (tuned)")
    rp1, rt1 = dropout_rmse(logs, q, Rs, odo, dt)
    print(f"  dropout test: position RMSE {rp1*1e3:.1f} mm, heading RMSE {np.degrees(rt1):.2f} deg")
    if np.isfinite(rp0) and rp1 > rp0 * 1.05:
        print("  NOTE: likelihood improved but the dropout error got worse -> the model is mis-specified "
              "(or logs are too short). Prefer the notebook Q, or record more varied motion.")

    out = {
        "Q_diag": q.tolist(),
        "R_cam": np.diag(Rs["R_cam"]).tolist(),
        "R_enc": np.diag(Rs["R_enc"]).tolist(),
        "dt": dt,
        "odometry": odo,
        "dropout_rmse_before_m": rp0, "dropout_rmse_after_m": rp1,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))

    print(f"\nSaved {args.out}\n\nPaste into PoseKalman.__init__ (units: m, m, rad, m/s, m/s, rad/s):")
    print("-" * 70)
    print("self.Q = np.diag([" + ", ".join(f"{v:.3e}" for v in q) + "])")
    for k in ("R_cam", "R_enc"):
        print(f"self.{k} = np.diag([" + ", ".join(f"{v:.3e}" for v in np.diag(Rs[k])) + "])")
    print(f"MOTOR_TO_MS = {odo['speed_factor']:.8g}")
    print(f"WHEEL_BASE = {odo['wheel_base']:.8g}")
    print(f"ENCODER_Y_SIGN = {odo['y_sign']:+.0f}")
    print(f"ENCODER_TURN_SIGN = {odo['turn_sign']:+.0f}")
    print("-" * 70)
    print(f"Use dt = {dt:.3f} in PoseKalman(dt=...) so F matches the real loop period.")

    if args.plot:
        import matplotlib.pyplot as plt
        d = logs[0]
        r = replay(d, q, Rs, odo, dt, collect=True)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(d["cam_x"], d["cam_y"], ".", ms=2, label="camera")
        ax[0].plot(r["track"][:, 0], r["track"][:, 1], "-", lw=1, label="filtered")
        ax[0].invert_yaxis(); ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("path (m)")
        for k, v in r["nis"].items():
            if len(v):
                ax[1].plot(v, ".", ms=2, label=k)
        ax[1].axhline(3, color="k", lw=0.8); ax[1].set_yscale("log")
        ax[1].set_title("NIS per update (should hover around 3)"); ax[1].legend()
        plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()