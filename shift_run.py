"""Moves a saved run sideways as the wearer saw it: every lamp position, every cell and the solved camera.

When the lamp is not exactly at the tracked point (a phone held beside the
controller), every position is off by that gap, and the solved camera is off by
the same gap: the pictures cannot show it, because a camera moved along with
the points explains them just as well. The wearer can: the pyramid's tip sits
beside the real camera. This applies that correction to a copy of the run.

    python shift_run.py runs\\20261127_174428 --right-cm 5.3
    python shift_run.py runs\\20261127_174428 --pixels 54        the same, given as pixels at the lamp's usual distance

"Right" and "left" are the wearer's own, standing where they stood on average
and facing the solved camera. Writes <run>_shifted beside the run.
"""
import argparse
import csv
import json
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--right-cm", type=float, default=None, help="move everything this far to the wearer's right (negative: left)")
    ap.add_argument("--pixels", type=float, default=None, help="the same, as pixels in the camera's picture at the lamp's usual distance")
    ap.add_argument("--up-cm", type=float, default=0.0)
    ap.add_argument("--away-cm", type=float, default=0.0, help="away from the wearer, towards the camera")
    a = ap.parse_args()
    run = a.run.rstrip("\\/")
    info = json.load(open(os.path.join(run, "session.json")))
    fit = info.get("fit")
    if not fit:
        raise SystemExit("this run has no solved camera to take the wearer's left and right from")
    head = np.array([[float(r["x_m"]), float(r["y_m"]), float(r["z_m"])]
                     for r in csv.DictReader(open(os.path.join(run, "head.csv")))])
    C = np.array(fit["C"])
    fwd = C - head.mean(0)
    fwd[1] = 0.0
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0])

    rows = list(csv.DictReader(open(os.path.join(run, "samples.csv"))))
    placed = [r for r in rows if r["placed"] == "1" and r["seen"] == "1"]
    X = np.array([[float(r["x_m"]), float(r["y_m"]), float(r["z_m"])] for r in placed])
    usual = float(np.median(np.linalg.norm(X - C, axis=1)))
    right_m = a.right_cm / 100.0 if a.right_cm is not None else 0.0
    if a.pixels is not None:
        right_m = a.pixels * usual / fit["f"]
    shift = right * right_m + np.array([0.0, a.up_cm / 100.0, 0.0]) + fwd * a.away_cm / 100.0
    print("the wearer stood %.2f m from the solved camera; the lamp was usually %.2f m from it" % (
        float(np.linalg.norm((C - head.mean(0))[[0, 2]])), usual))
    print("moving everything by %s m (%.1f cm to the wearer's right, %.1f up, %.1f away)" % (
        np.round(shift, 3), right_m * 100, a.up_cm, a.away_cm))

    out = run + "_shifted"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "samples.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            if r["placed"] == "1":
                r = dict(r)
                for key, d in zip(("x_m", "y_m", "z_m"), shift):
                    r[key] = "%.4f" % (float(r[key]) + d)
            w.writerow(r)
    with open(os.path.join(run, "veillogram.ply")) as fh:
        lines = fh.read().split("\n")
    end = lines.index("end_header")
    for i in range(end + 1, len(lines)):
        parts = lines[i].split()
        if len(parts) >= 3:
            parts[:3] = ["%.4f" % (float(parts[j]) + shift[j]) for j in range(3)]
            lines[i] = " ".join(parts)
    with open(os.path.join(out, "veillogram.ply"), "w") as fh:
        fh.write("\n".join(lines))
    fit = dict(fit)
    fit["C"] = (C + shift).tolist()
    fit["corners"] = [(np.array(c) + shift).tolist() for c in fit["corners"]]
    info["fit"] = fit
    info["shifted_by_m"] = shift.tolist()
    info["shift_note"] = ("every position and the solved camera moved together by this much, from what the wearer "
                          "saw; the pictures themselves cannot show such a shift")
    with open(os.path.join(out, "session.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    for name in ("head.csv", "long_exposure.png", "poses.csv"):
        if os.path.exists(os.path.join(run, name)):
            shutil.copy(os.path.join(run, name), os.path.join(out, name))
    print("solved camera: %s -> %s" % (np.round(C, 3), np.round(C + shift, 3)))
    print("wrote", out)


if __name__ == "__main__":
    main()
