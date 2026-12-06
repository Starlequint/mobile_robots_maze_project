#!/usr/bin/env python3
"""
Plot the logs recorded by 1_record_tuning_data.py (figures for the report)
=========================================================================

Columns of the CSV:  t, cam_x, cam_y, cam_th, vl, vr, gt_x, gt_y, gt_th
(x, y in m, theta in rad, wheel speeds in Thymio units, NaN when the marker was not seen)

Usage
-----
  python plot_tuning_data.py --static logs/static_*.csv --moving logs/moving_*.csv --outdir figures

  --static   logs with the robot at rest      -> camera noise (R_cam)
  --moving   logs with the robot driving      -> odometry error (R_enc) and drift
  Either one can be omitted. Wildcards are expanded by the script (works on Windows too).

Figures written to --outdir (PNG, 200 dpi):
  fig_static_noise.png       histograms + Gaussian fit, x-y cloud, time series, autocorrelation
  fig_moving_overview.png    camera path vs free-running dead reckoning, wheel speeds, camera dropouts
  fig_odometry_residuals.png one-step camera-vs-encoder residuals in the robot frame, cumulative drift
  fig_drift_vs_time.png      odometry error as a function of the time without camera (real data)
  fig_sampling.png           frame period and camera validity

A text summary with the numbers (in the units of R_cam / R_enc of the notebook) is printed
and saved as summary.txt.
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle

# --- same constants as the notebook -----------------------------------------------------
MOTOR_TO_MS = 0.0003248      # [m/s per Thymio unit]
WHEEL_BASE = 0.09853         # [m]
ENCODER_Y_SIGN = -1.0        # image y axis points down, theta is counter-clockwise
ENCODER_TURN_SIGN = 1.0
SQUARE_SIZE = 0.149
N_ROWS, N_COLS = 5, 7

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 100, "savefig.bbox": "tight"})
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------
def expand(patterns):
    files = []
    for p in patterns or []:
        hits = sorted(glob.glob(p))
        files += hits if hits else [p]
    return files


def load(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    return {k: np.atleast_1d(d[k]).astype(float) for k in d.dtype.names}


def concat(logs):
    return {k: np.concatenate([l[k] for l in logs]) for k in logs[0]}


# ---------------------------------------------------------------------------------------
# Dead reckoning (identical model to position_from_encoders in the notebook)
# ---------------------------------------------------------------------------------------
def encoder_step(x, y, th, vl, vr, dt):
    dl, dr = vl * MOTOR_TO_MS * dt, vr * MOTOR_TO_MS * dt
    d = 0.5 * (dl + dr)
    dth = ENCODER_TURN_SIGN * (dr - dl) / WHEEL_BASE
    thm = th + 0.5 * dth
    return x + d * np.cos(thm), y + ENCODER_Y_SIGN * d * np.sin(thm), wrap(th + dth)


def robot_frame(err_xy, theta):
    """World error (x, y) -> (forward, lateral) in the robot frame."""
    s = ENCODER_Y_SIGN
    f = np.array([np.cos(theta), s * np.sin(theta)])
    l = np.array([-s * np.sin(theta), np.cos(theta)])
    return float(err_xy @ f), float(err_xy @ l)


# ---------------------------------------------------------------------------------------
# STATIC: camera noise
# ---------------------------------------------------------------------------------------
def analyse_static(files, trim, outdir):
    logs = [load(f) for f in files]
    per_file = []
    for f, L in zip(files, logs):
        ok = np.isfinite(L["cam_x"]) & np.isfinite(L["cam_y"]) & np.isfinite(L["cam_th"]) & (L["t"] >= trim)
        per_file.append((f, L, ok))

    # remove the mean of each log (robot placed differently in each log), then pool
    dx, dy, dth, t_all, gt_bias = [], [], [], [], []
    n_total = n_valid = 0
    for f, L, ok in per_file:
        n_total += int(np.sum(L["t"] >= trim)); n_valid += int(ok.sum())
        if ok.sum() < 10:
            say(f"  {f}: only {ok.sum()} valid frames, skipped")
            continue
        mx, my = L["cam_x"][ok].mean(), L["cam_y"][ok].mean()
        mth = np.angle(np.mean(np.exp(1j * L["cam_th"][ok])))
        dx.append(L["cam_x"][ok] - mx); dy.append(L["cam_y"][ok] - my)
        dth.append(wrap(L["cam_th"][ok] - mth)); t_all.append(L["t"][ok])
        gt = np.array([L["gt_x"][0], L["gt_y"][0], L["gt_th"][0]])
        if np.all(np.isfinite(gt)):
            gt_bias.append((f, 1000 * (mx - gt[0]), 1000 * (my - gt[1]), np.degrees(wrap(mth - gt[2]))))
    if not dx:
        say("STATIC: no usable data"); return None

    X, Y, T = np.concatenate(dx), np.concatenate(dy), np.concatenate(dth)
    sx, sy, st = X.std(ddof=1), Y.std(ddof=1), T.std(ddof=1)
    rho = np.corrcoef(X, Y)[0, 1]

    say("=" * 72)
    say(f"STATIC  ({len(files)} log(s), {len(X)} frames used, camera valid {100 * n_valid / max(n_total, 1):.1f} %)")
    say("=" * 72)
    say(f"  sigma x     = {1000 * sx:7.3f} mm      variance = {sx**2:.3e} m^2")
    say(f"  sigma y     = {1000 * sy:7.3f} mm      variance = {sy**2:.3e} m^2")
    say(f"  sigma theta = {np.degrees(st):7.3f} deg     variance = {st**2:.3e} rad^2")
    say(f"  correlation x-y = {rho:+.2f}")
    say(f"  R_cam = np.diag([{sx**2:.3e}, {sy**2:.3e}, {st**2:.3e}])")
    if gt_bias:
        say("  camera error against the hand-measured ground truth (mean of the log - gt):")
        for f, bx, by, bt in gt_bias:
            say(f"    {Path(f).name}: dx = {bx:+.1f} mm, dy = {by:+.1f} mm, dtheta = {bt:+.2f} deg")

    # ---- figure
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.4))
    for a, v, scale, unit, name in ((ax[0, 0], X, 1000, "mm", "x"), (ax[0, 1], Y, 1000, "mm", "y"),
                                    (ax[0, 2], np.degrees(T), 1, "deg", r"$\theta$")):
        s = v.std(ddof=1) if unit == "deg" else v.std(ddof=1) * scale
        vv = v * scale if unit == "mm" else v
        a.hist(vv, bins=40, density=True, color="tab:blue", alpha=0.6, label="measured")
        g = np.linspace(vv.min(), vv.max(), 300)
        a.plot(g, np.exp(-0.5 * (g / s) ** 2) / (s * np.sqrt(2 * np.pi)), "k", lw=1.5,
               label=rf"Gaussian, $\sigma$ = {s:.3g} {unit}")
        a.set_xlabel(f"{name} error [{unit}]"); a.set_ylabel("density")
        a.set_ylim(0, a.get_ylim()[1] * 1.3); a.legend(fontsize=8, loc="upper right")
    fig.suptitle("Camera noise of the static robot", fontsize=11)

    a = ax[1, 0]
    a.plot(1000 * X, 1000 * Y, ".", ms=2, alpha=0.4)
    w, v = np.linalg.eigh(np.cov(np.vstack([X, Y]) * 1000))
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    a.add_patch(Ellipse((0, 0), 2 * 2 * np.sqrt(w[1]), 2 * 2 * np.sqrt(w[0]), angle=ang,
                        fill=False, color="tab:red", lw=1.5, label=r"2$\sigma$ ellipse"))
    a.set_aspect("equal"); a.set_xlabel("x error [mm]"); a.set_ylabel("y error [mm]"); a.legend(fontsize=8)

    a = ax[1, 1]
    t0 = t_all[0]
    a.plot(t0 - t0[0], 1000 * dx[0], lw=0.8, label="x"); a.plot(t0 - t0[0], 1000 * dy[0], lw=0.8, label="y")
    a2 = a.twinx(); a2.plot(t0 - t0[0], np.degrees(dth[0]), "tab:green", lw=0.8, alpha=0.7)
    a2.set_ylabel(r"$\theta$ error [deg] (green)"); a2.grid(False)
    a.set_xlabel("time [s]"); a.set_ylabel("position error [mm]"); a.legend(fontsize=8, loc="upper right")
    a.set_title(f"first log: {Path(files[0]).name}")

    a = ax[1, 2]
    maxlag = 30
    for v, name in ((dx[0], "x"), (dy[0], "y"), (dth[0], r"$\theta$")):
        v = v - v.mean(); ac = np.correlate(v, v, "full")[len(v) - 1:len(v) + maxlag]; ac /= ac[0]
        a.plot(np.arange(maxlag + 1), ac, "o-", ms=3, lw=1, label=name)
    n0 = len(dx[0]); a.axhline(1.96 / np.sqrt(n0), color="gray", ls="--", lw=0.8)
    a.axhline(-1.96 / np.sqrt(n0), color="gray", ls="--", lw=0.8)
    a.set_xlabel("lag [frames]"); a.set_ylabel("autocorrelation"); a.legend(fontsize=8)
    a.set_title("Is the camera noise white?  (dashed: 95 % band)")
    fig.tight_layout(); fig.savefig(outdir / "fig_static_noise.png", dpi=200); plt.close(fig)
    return dict(sx=sx, sy=sy, st=st)


# ---------------------------------------------------------------------------------------
# MOVING: odometry error, drift
# ---------------------------------------------------------------------------------------
def analyse_moving(files, outdir, cam_static, horizon, min_speed):
    logs = [load(f) for f in files]
    say(); say("=" * 72)
    say(f"MOVING  ({len(files)} log(s))"); say("=" * 72)

    res_all, drift_buckets = [], {}
    dt_all, valid_all = [], []
    bins = np.arange(0.0, horizon + 1e-9, 0.1)

    figs_data = []
    for f, L in zip(files, logs):
        t, vl, vr = L["t"], L["vl"], L["vr"]
        cam = np.column_stack([L["cam_x"], L["cam_y"], L["cam_th"]])
        ok = np.all(np.isfinite(cam), axis=1)
        if not (np.all(np.isfinite(vl)) and np.all(np.isfinite(vr))):
            say(f"  {f}: wheel speeds missing (recorded with --no-thymio?), skipped"); continue
        n = len(t); dt = np.r_[np.nan, np.diff(t)]
        dt_all.append(dt[1:]); valid_all.append(ok)
        moving = (np.abs(vl) + np.abs(vr)) > min_speed

        # (1) one-step residual: camera(k) - encoder step applied to camera(k-1)   [robot frame]
        for k in range(1, n):
            if ok[k] and ok[k - 1] and 0 < dt[k] < 0.25 and moving[k]:
                x, y, th = encoder_step(*cam[k - 1], vl[k], vr[k], dt[k])
                nu = np.array([cam[k, 0] - x, cam[k, 1] - y])
                fwd, lat = robot_frame(nu, th)
                res_all.append((fwd, lat, float(wrap(cam[k, 2] - th)), dt[k]))

        # (2) free-running dead reckoning from the first valid camera pose (for the path plot)
        i0 = int(np.argmax(ok)); dr = np.full((n, 3), np.nan); dr[i0] = cam[i0]
        for k in range(i0 + 1, n):
            dr[k] = encoder_step(*dr[k - 1], vl[k], vr[k], dt[k]) if 0 < dt[k] < 0.25 else dr[k - 1]
        figs_data.append((f, L, ok, dr, cam))

        # (3) error growth without camera: restart dead reckoning from the camera pose every 0.5 s
        stride = max(int(round(0.5 / np.nanmedian(dt))), 1)
        for i in range(0, n - 2, stride):
            if not (ok[i] and moving[i]):
                continue
            p = cam[i].copy(); el = 0.0
            for k in range(i + 1, n):
                if not (0 < dt[k] < 0.25):
                    break
                p = np.array(encoder_step(*p, vl[k], vr[k], dt[k])); el += dt[k]
                if el > horizon:
                    break
                if ok[k]:
                    e = robot_frame(cam[k, :2] - p[:2], cam[k, 2])
                    b = int(round(el / 0.1))
                    drift_buckets.setdefault(b, []).append((e[0], e[1], float(wrap(cam[k, 2] - p[2]))))

    if not res_all:
        say("  no usable moving data"); return
    R = np.array(res_all)

    mean = R[:, :3].mean(axis=0); std = R[:, :3].std(axis=0, ddof=1)
    var = R[:, :3].var(axis=0, ddof=1)
    say(f"  one-step residual  nu = camera(k) - [camera(k-1) + encoder step]   ({len(R)} steps, robot moving)")
    say(f"    forward : mean = {1000 * mean[0]:+7.3f} mm, sigma = {1000 * std[0]:6.3f} mm   (systematic part = scale error)")
    say(f"    lateral : mean = {1000 * mean[1]:+7.3f} mm, sigma = {1000 * std[1]:6.3f} mm")
    say(f"    heading : mean = {np.degrees(mean[2]):+7.3f} deg, sigma = {np.degrees(std[2]):6.3f} deg   (mean != 0: wheel asymmetry)")
    say(f"    variance of the residual: forward {var[0]:.3e} m^2, lateral {var[1]:.3e} m^2, heading {var[2]:.3e} rad^2")
    if cam_static:
        r = np.array([max(var[0] - 2 * cam_static["sx"] ** 2, 0), max(var[1] - 2 * cam_static["sy"] ** 2, 0),
                      max(var[2] - 2 * cam_static["st"] ** 2, 0)])
        say("    The residual contains the camera noise of two frames, so the encoder step variance is about")
        say("    var(nu) - 2 R_cam (forward, lateral, heading):")
        say(f"    R_enc (estimate) = np.diag([{r[0]:.3e}, {r[1]:.3e}, {r[2]:.3e}])")
        if np.any(r == 0):
            say("    (an entry of 0 means the encoder step error is below what the camera noise can resolve in one step;")
            say("     the drift figure below is then the better measure of the odometry error)")
    else:
        say("    (give --static logs to subtract the camera noise and get an estimate of R_enc)")

    # ---- figure: residuals + cumulative drift
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.4))
    for j, (a, scale, unit, name) in enumerate(((ax[0, 0], 1000, "mm", "forward"), (ax[0, 1], 1000, "mm", "lateral"),
                                               (ax[0, 2], 180 / np.pi, "deg", "heading"))):
        v = R[:, j] * scale
        a.hist(v, bins=50, density=True, color="tab:blue", alpha=0.6)
        g = np.linspace(v.min(), v.max(), 300); s = v.std(ddof=1)
        a.plot(g, np.exp(-0.5 * ((g - v.mean()) / s) ** 2) / (s * np.sqrt(2 * np.pi)), "k", lw=1.5)
        a.axvline(0, color="gray", lw=0.8); a.axvline(v.mean(), color="tab:red", lw=1.2)
        a.set_title(f"{name}: mean {v.mean():+.3g} {unit} (red), $\\sigma$ {s:.3g} {unit}")
        a.set_xlabel(f"one-step residual [{unit}]"); a.set_ylabel("density")
    f0, L0, ok0, dr0, cam0 = figs_data[0]
    t0 = L0["t"]
    a = ax[1, 0]
    err = np.linalg.norm(dr0[:, :2] - cam0[:, :2], axis=1) * 1000
    a.plot(t0, np.where(ok0, err, np.nan), lw=1); a.set_xlabel("time [s]"); a.set_ylabel("position error [mm]")
    a.set_title("Free-running dead reckoning vs camera")
    a = ax[1, 1]
    a.plot(t0, np.degrees(wrap(dr0[:, 2] - cam0[:, 2])), lw=1, color="tab:green")
    a.set_xlabel("time [s]"); a.set_ylabel("heading error [deg]"); a.set_title("Heading drift (wheel asymmetry)")
    a = ax[1, 2]
    d = R[:, 3]
    a.plot(np.arange(len(R)), np.cumsum(R[:, 0]) * 1000, label="forward")
    a.plot(np.arange(len(R)), np.cumsum(R[:, 1]) * 1000, label="lateral")
    a.set_xlabel("step"); a.set_ylabel("cumulated residual [mm]"); a.legend(fontsize=8)
    a.set_title("Systematic part accumulates")
    fig.tight_layout(); fig.savefig(outdir / "fig_odometry_residuals.png", dpi=200); plt.close(fig)

    # ---- figure: overview of the first moving log
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.1, 1.4]})
    a = ax[0]
    a.add_patch(Rectangle((0, 0), N_COLS * SQUARE_SIZE, N_ROWS * SQUARE_SIZE, fill=False, ec="k", lw=1.2))
    a.plot(cam0[ok0, 0], cam0[ok0, 1], ".", ms=2, color="tab:blue", label="camera")
    a.plot(dr0[:, 0], dr0[:, 1], "-", lw=1.2, color="tab:orange", label="encoders only (dead reckoning)")
    a.plot(*cam0[int(np.argmax(ok0)), :2], "go", label="start")
    a.set_xlim(-0.05, N_COLS * SQUARE_SIZE + 0.05); a.set_ylim(N_ROWS * SQUARE_SIZE + 0.05, -0.05)
    a.set_aspect("equal"); a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.legend(fontsize=8, loc="lower left")
    a.set_title(f"Path ({Path(f0).name})")
    a = ax[1]
    a.plot(t0, L0["vl"], lw=1, label="left"); a.plot(t0, L0["vr"], lw=1, label="right")
    miss = ~ok0
    a.fill_between(t0, a.get_ylim()[0], a.get_ylim()[1], where=miss, color="red", alpha=0.2, label="marker not seen")
    a.set_xlabel("time [s]"); a.set_ylabel("wheel speed [Thymio units]"); a.legend(fontsize=8, ncol=3)
    a.set_title("Excitation and camera dropouts")
    fig.tight_layout(); fig.savefig(outdir / "fig_moving_overview.png", dpi=200); plt.close(fig)

    # ---- figure: error growth without camera
    if drift_buckets:
        ks = sorted(drift_buckets)
        el = np.array(ks) * 0.1
        rows = []
        for k in ks:
            A = np.array(drift_buckets[k])
            pos = np.hypot(A[:, 0], A[:, 1])
            rows.append([np.percentile(np.abs(A[:, 0]), [50, 90]) * 1000, np.percentile(np.abs(A[:, 1]), [50, 90]) * 1000,
                         np.degrees(np.percentile(np.abs(A[:, 2]), [50, 90])), np.percentile(pos, [50, 90]) * 1000,
                         len(A)])
        fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
        for j, (a, name, unit) in enumerate(zip(ax, ("forward error", "lateral error", "heading error", "position error"),
                                               ("mm", "mm", "deg", "mm"))):
            med = np.array([r[j][0] for r in rows]); p90 = np.array([r[j][1] for r in rows])
            a.plot(el, med, label="median"); a.plot(el, p90, label="90th percentile")
            a.fill_between(el, med, p90, alpha=0.2)
            a.set_xlabel("time without camera [s]"); a.set_ylabel(f"|{name}| [{unit}]"); a.set_title(name)
            a.legend(fontsize=8)
        fig.suptitle("Odometry error when the camera does not see the robot (dead reckoning restarted from the camera pose)", fontsize=9)
        fig.tight_layout(); fig.savefig(outdir / "fig_drift_vs_time.png", dpi=200); plt.close(fig)
        say(); say("  odometry error without camera (median / 90th percentile):")
        for T in (0.5, 1.0, 2.0, 3.0):
            if T <= horizon and int(round(T / 0.1)) in drift_buckets:
                r = rows[ks.index(int(round(T / 0.1)))]
                say(f"    after {T:3.1f} s: position {r[3][0]:5.1f} / {r[3][1]:5.1f} mm, heading {r[2][0]:4.2f} / {r[2][1]:4.2f} deg"
                    f"   ({r[4]} windows)")

    # ---- sampling
    dts = np.concatenate(dt_all); dts = dts[np.isfinite(dts) & (dts > 0)]
    valid = np.concatenate(valid_all)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].hist(1000 * dts[dts < 0.2], bins=50, color="tab:blue", alpha=0.7)
    ax[0].set_xlabel("frame period [ms]"); ax[0].set_ylabel("count")
    ax[0].set_title(f"median {1000 * np.median(dts):.1f} ms ({1 / np.median(dts):.1f} Hz)")
    ax[1].bar(["marker seen", "marker not seen"], [100 * valid.mean(), 100 * (1 - valid.mean())], color=["tab:green", "tab:red"])
    ax[1].set_ylabel("% of frames"); ax[1].set_title("Camera validity")
    fig.tight_layout(); fig.savefig(outdir / "fig_sampling.png", dpi=200); plt.close(fig)
    say(); say(f"  frame period: median {1000 * np.median(dts):.1f} ms ({1 / np.median(dts):.1f} Hz), "
               f"95th percentile {1000 * np.percentile(dts, 95):.1f} ms; marker seen in {100 * valid.mean():.1f} % of the frames")


# ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--static", nargs="*", help="CSV logs with the robot at rest")
    ap.add_argument("--moving", nargs="*", help="CSV logs with the robot driving")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--trim", type=float, default=1.0, help="seconds ignored at the start of static logs")
    ap.add_argument("--horizon", type=float, default=3.0, help="longest time without camera shown in the drift plot [s]")
    ap.add_argument("--min-speed", type=float, default=5.0, help="|vl|+|vr| above which the robot counts as moving")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    stat, mov = expand(args.static), expand(args.moving)
    if not stat and not mov:
        ap.error("give at least one of --static / --moving")
    cam = analyse_static(stat, args.trim, outdir) if stat else None
    if mov:
        analyse_moving(mov, outdir, cam, args.horizon, args.min_speed)
    (outdir / "summary.txt").write_text("\n".join(LINES), encoding="utf-8")
    print(f"\nFigures and summary.txt written to {outdir.resolve()}")


if __name__ == "__main__":
    main()
