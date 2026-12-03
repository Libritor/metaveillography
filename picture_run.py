"""Pictures of a saved run, for a page or a talk.

    python picture_run.py runs\\<stamp>                 writes into runs\\<stamp>\\pictures
    python picture_run.py runs\\<stamp> --out docs\\x    writes there instead

Three pictures come out, all drawn from what the run itself saved:

    veillogram.png        the cells in the room (veillogram.ply, in the instrument's own
                          colours), the camera as solved and the wearer's head: one view
                          of the room, then from above and from the side
    camera_picture.png    where the lamp was found in the camera's own picture, next to the
                          long exposure the camera kept (when the run has one)
    agreement.png         how far each sighting lies from where the solved camera would put
                          it, against its distance from that camera

Pictures that were placed while the wand was not being followed are left out of the
first and the third: the headset then reports one and the same point, to a tenth of
a millimetre, picture after picture, which a hand never does. The count is printed.

Needs matplotlib besides what the instrument itself needs. Nothing is measured here
that the run did not already hold; the numbers printed at the end are the ones the
pictures show.
"""
import argparse
import csv
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager                               # noqa: E402
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.collections import EllipseCollection, LineCollection   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap       # noqa: E402
from matplotlib.lines import Line2D                         # noqa: E402

from veil_core import glow                                  # noqa: E402   the instrument's own ramp

# The instrument's own page, so a picture reads like the headset and the computer's
# view. The ramp for "seen" runs from dull red to near white: dark to light all the
# way, which is what carries the order (also for eyes that do not tell red from green).
SURFACE = "#0b0d10"
INK = "#e9e6df"
INK_2 = "#a9b1bb"
INK_3 = "#7c8591"
GRID = "#1d232b"
FLOOR = "#252c35"
NOT_SEEN = (0.43, 0.53, 0.65)        # as written into veillogram.ply
CAMERA = "#9fe8ff"                   # the pyramid in the page
ACCENT = "#3987e5"                   # one series colour for the plain chart
STILL_RUN = 4                        # this many pictures in a row at one same point: the wand was not followed

GLOW = LinearSegmentedColormap.from_list("glow", [glow(v) for v in np.linspace(0, 1, 64)])

_have = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
FONT = next((f for f in ("Segoe UI", "Helvetica Neue", "Arial") if f in _have), "DejaVu Sans")

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 9.5,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "xtick.color": INK_3,
    "ytick.color": INK_3,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
})


# ------------------------------------------------------------------ what the run saved
def _f(s):
    return float(s) if s not in ("", None) else float("nan")


def load(run):
    info = json.load(open(os.path.join(run, "session.json")))
    rows = list(csv.DictReader(open(os.path.join(run, "samples.csv"))))
    S = {
        "t": np.array([_f(r["t_s"]) for r in rows]),
        "seen": np.array([r["seen"] == "1" for r in rows]),
        "placed": np.array([r["placed"] == "1" for r in rows]),
        "resp": np.array([_f(r["response"]) for r in rows]),
        "uv": np.array([[_f(r["u_px"]), _f(r["v_px"])] for r in rows]),
        "X": np.array([[_f(r["x_m"]), _f(r["y_m"]), _f(r["z_m"])] for r in rows]),
    }
    S["still"] = not_followed(S)
    cells = []
    with open(os.path.join(run, "veillogram.ply")) as fh:
        for line in fh:
            if line.strip() == "end_header":
                break
        for line in fh:
            p = line.split()
            if len(p) >= 8:
                cells.append([float(v) for v in p[:8]])
    cells = np.array(cells).reshape(-1, 8)
    head = None
    hp = os.path.join(run, "head.csv")
    if os.path.exists(hp):
        head = np.array([[_f(v) for v in r.values()] for r in csv.DictReader(open(hp))])
    photo = os.path.join(run, "long_exposure.png")
    return info, S, cells, head, (photo if os.path.exists(photo) else None)


def not_followed(S):
    """Pictures placed at the very same point as their neighbours, STILL_RUN or more
    in a row: the wand was not moving with the lamp (not tracked, or put down)."""
    X, placed = S["X"], S["placed"]
    out = np.zeros(len(X), bool)
    idx = np.nonzero(placed)[0]
    if len(idx) < STILL_RUN:
        return out
    same = np.all(np.abs(np.diff(X[idx], axis=0)) < 5e-5, axis=1)       # idx[k+1] sits where idx[k] did
    start = 0
    for k in range(len(idx)):
        if k == len(idx) - 1 or not same[k]:
            if k - start + 1 >= STILL_RUN:
                out[idx[start:k + 1]] = True
            start = k + 1
    return out


def followed_cells(info, S, cells):
    """The saved cells without the pictures placed while the wand was not followed.
    A cell left with no picture is dropped; one left with some is judged again by the
    instrument's own rule (seen where more pictures saw the lamp than did not)."""
    cell = info["cell_m"]
    lo, hi = info.get("response_log10_range", [2.0, 4.0])
    keys = {}
    for i in np.nonzero(S["still"])[0]:
        k = tuple(int(np.floor(v / cell)) for v in S["X"][i])
        keys.setdefault(k, []).append(i)
    if not keys:
        return cells, 0, 0
    out, dropped, changed = [], 0, 0
    for row in cells:
        k = tuple(int(round(v / cell - 0.5)) for v in row[:3])
        if k not in keys:
            out.append(row)
            continue
        took = np.array(keys[k])
        n_seen = row[6] - S["seen"][took].sum()
        n_unseen = row[7] - (~S["seen"][took]).sum()
        if n_seen + n_unseen <= 0:
            dropped += 1
            continue
        here = (S["placed"] & ~S["still"]
                & np.all(np.floor(np.nan_to_num(S["X"], nan=1e9) / cell) == np.array(k), axis=1))
        new = row.copy()
        new[6], new[7] = n_seen, n_unseen
        if n_seen > n_unseen and (here & S["seen"]).any():
            m = np.log10(np.maximum(S["resp"][here & S["seen"]], 1.0)).mean()
            new[3:6] = np.array(glow(min(1.0, max(0.0, (m - lo) / (hi - lo))))) * 255
        else:
            new[3:6] = np.array(NOT_SEEN) * 255
        changed += 1
        out.append(new)
    return np.array(out).reshape(-1, 8), dropped, changed


def sweep_head(S, head):
    """The wearer's head while the wand was being followed."""
    if head is None or not len(head):
        return None
    live = S["placed"] & ~S["still"]
    if not live.any():
        return head
    t0, t1 = S["t"][live].min(), S["t"][live].max()
    m = (head[:, 0] >= t0) & (head[:, 0] <= t1)
    return head[m] if m.sum() >= 5 else head


def project(fit, X):
    """The solved camera's pixels for 3-D points, and their depth along its axis."""
    Xc = (np.asarray(X, float) - np.array(fit["C"])) @ np.array(fit["R"]).T
    z = Xc[:, 2]
    zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
    xn, yn = Xc[:, 0] / zz, Xc[:, 1] / zz
    d = 1.0 + fit["k1"] * (xn * xn + yn * yn)
    return np.c_[fit["f"] * xn * d + fit["cx"], fit["f"] * yn * d + fit["cy"]], z


def when(run):
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    d = os.path.basename(os.path.normpath(run)).split("_")[0]
    try:
        return "%d %s %s" % (int(d[6:8]), months[int(d[4:6]) - 1], d[0:4])
    except (ValueError, IndexError):
        return os.path.basename(os.path.normpath(run))


def thousands(n):
    return "{:,}".format(int(n))


def cell_colours(cells):
    return np.clip(cells[:, 3:6] / 255.0, 0, 1)


def pyramid_lines(fit):
    C = np.array(fit["C"])
    K = np.array(fit["corners"])
    return C, [(C, k) for k in K] + [(K[i], K[(i + 1) % 4]) for i in range(4)]


# ------------------------------------------------------------------ picture 1: the cells in the room
class Eye:
    """A place to look from: points in the room -> places in the picture."""

    def __init__(self, eye, target):
        self.eye = np.asarray(eye, float)
        f = np.asarray(target, float) - self.eye
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, [0.0, 1.0, 0.0])
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)

    def __call__(self, P):
        d = np.asarray(P, float).reshape(-1, 3) - self.eye
        z = np.maximum(d @ self.f, 1e-3)
        return np.c_[(d @ self.r) / z, (d @ self.u) / z], z


def choose_eye(cells, fit):
    """From the side of the camera's view and a little above, so that its pyramid
    opens across the picture."""
    G = cells[:, :3].mean(0)
    if fit:
        a = np.array(fit["forward"], float)
        a[1] = 0.0
        a /= max(np.linalg.norm(a), 1e-6)
        s = np.cross([0.0, 1.0, 0.0], a)
        G = 0.5 * (G + np.array(fit["C"]) + 0.5 * fit["far_m"] * np.array(fit["forward"]))
        return Eye(G - 2.3 * s + 0.9 * a + np.array([0.0, 0.62, 0.0]), G + np.array([0.0, -0.2, 0.0]))
    return Eye(G + np.array([-2.2, 0.9, 1.4]), G)


def draw_room(ax, cells, fit, head):
    eye = choose_eye(cells, fit)
    col = cell_colours(cells)
    seen = cells[:, 6] > cells[:, 7]
    p, z = eye(cells[:, :3])
    lim = [p.min(0), p.max(0)]

    def take(points):
        q, _ = eye(points)
        lim[0], lim[1] = np.minimum(lim[0], q.min(0)), np.maximum(lim[1], q.max(0))
        return q

    # the floor, in quarter-metre squares under the cells and the pyramid
    pts = [cells[:, :3]]
    if fit:
        pts.append(np.array([fit["C"]] + list(fit["corners"])))
    allp = np.vstack(pts)
    q = 0.25
    x0, x1 = np.floor(allp[:, 0].min() / q) * q, np.ceil(allp[:, 0].max() / q) * q
    z0, z1 = np.floor(allp[:, 2].min() / q) * q, np.ceil(allp[:, 2].max() / q) * q
    segs = []
    for x in np.arange(x0, x1 + 1e-6, q):
        segs.append(take([[x, 0, z0], [x, 0, z1]]))
    for zz in np.arange(z0, z1 + 1e-6, q):
        segs.append(take([[x0, 0, zz], [x1, 0, zz]]))
    ax.add_collection(LineCollection(segs, colors=FLOOR, linewidths=0.7, zorder=0))

    # the wearer's head: its middle place, standing on the floor
    if head is not None:
        hm = np.median(head[:, 1:4], axis=0)
        foot = take([hm, [hm[0], 0, hm[2]]])
        ax.plot(foot[:, 0], foot[:, 1], color=INK_3, lw=0.8, zorder=1)
        ax.scatter([foot[1, 0]], [foot[1, 1]], s=14, c=INK_3, linewidths=0, zorder=1)
        ax.scatter([foot[0, 0]], [foot[0, 1]], s=90, facecolors=SURFACE, edgecolors=INK, linewidths=1.5, zorder=7)
        ax.annotate("the wearer's head", foot[1], xytext=(8, -3), textcoords="offset points", color=INK_2, fontsize=9.5,
                    va="top", zorder=8)

    # the cells, far ones first, each the size a 4 cm ball would have from here
    order = np.argsort(-z)
    w = 2 * 0.0185 / z
    halo = EllipseCollection(2.6 * w[order][seen[order]], 2.6 * w[order][seen[order]], 0, units="xy",
                             offsets=p[order][seen[order]], offset_transform=ax.transData,
                             facecolors=np.c_[col[order][seen[order]], np.full(seen.sum(), 0.07)], edgecolors="none",
                             zorder=2)
    ax.add_collection(halo)
    alpha = np.where(seen[order], 0.96, 0.85)
    ax.add_collection(EllipseCollection(w[order], w[order], 0, units="xy", offsets=p[order],
                                        offset_transform=ax.transData, facecolors=np.c_[col[order], alpha],
                                        edgecolors="none", zorder=3))

    # the camera as solved: its pyramid, standing on the floor
    if fit:
        C, lines = pyramid_lines(fit)
        ax.add_collection(LineCollection([take([a, b]) for a, b in lines], colors=CAMERA, linewidths=1.1, alpha=0.9,
                                         zorder=5, capstyle="round"))
        foot = take([C, [C[0], 0, C[2]]])
        ax.plot(foot[:, 0], foot[:, 1], color=CAMERA, lw=0.8, alpha=0.45, zorder=1)
        ax.scatter([foot[1, 0]], [foot[1, 1]], s=14, c=CAMERA, alpha=0.6, linewidths=0, zorder=1)
        ax.scatter([foot[0, 0]], [foot[0, 1]], s=60, c=CAMERA, edgecolors=SURFACE, linewidths=1.2, zorder=7)
        ax.annotate("the webcam, as solved", foot[0], xytext=(-10, 10), textcoords="offset points", color=CAMERA,
                    fontsize=9.5, ha="right", zorder=8)
    corner = take([[x0, 0, z1]])[0]
    ax.annotate("the floor, in quarter-metre squares", corner, xytext=(2, -8), textcoords="offset points", color=INK_3,
                fontsize=8.5, ha="left", va="top")
    pad = 0.03 * (lim[1] - lim[0])
    ax.set_xlim(lim[0][0] - pad[0] * 4.0, lim[1][0] + pad[0])
    ax.set_ylim(lim[0][1] - pad[1] * 2.6, lim[1][1] + pad[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()


def draw_flat(ax, cells, fit, head, a, b, depth, labels, flip_a=False, flip_b=False):
    """One side of the room: axes a and b of (x, y, z), nearer cells drawn last."""
    col = cell_colours(cells)
    seen = cells[:, 6] > cells[:, 7]
    pts = [cells[:, :3]]
    if fit:
        pts.append(np.array([fit["C"]] + list(fit["corners"])))
    allp = np.vstack(pts)
    pad = 0.08
    ax.set_xlim(allp[:, a].min() - pad, allp[:, a].max() + pad)
    ax.set_ylim(allp[:, b].min() - pad, allp[:, b].max() + pad)
    if flip_a:
        ax.invert_xaxis()
    if flip_b:
        ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    order = np.argsort(depth(cells))
    order = np.r_[order[~seen[order]], order[seen[order]]]         # grey first: the glowing cells are the finding
    alpha = np.where(seen[order], 0.96, 0.8)
    w = np.full(len(order), 0.04 * 0.9)
    ax.add_collection(EllipseCollection(w, w, 0, units="xy", offsets=cells[order][:, [a, b]],
                                        offset_transform=ax.transData, facecolors=np.c_[col[order], alpha],
                                        edgecolors="none", zorder=2))
    if head is not None:
        h = np.median(head[:, 1:4], axis=0)
        ax.scatter([h[a]], [h[b]], s=58, facecolors=SURFACE, edgecolors=INK, linewidths=1.4, zorder=6)
    if fit:
        C, lines = pyramid_lines(fit)
        ax.add_collection(LineCollection([[(p[a], p[b]), (q[a], q[b])] for p, q in lines], colors=CAMERA,
                                         linewidths=1.0, alpha=0.9, zorder=4, capstyle="round"))
        ax.scatter([C[a]], [C[b]], s=40, c=CAMERA, edgecolors=SURFACE, linewidths=1.2, zorder=5)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def picture_veillogram(run, out, info, S, cells, head):
    fit = info.get("fit")
    shown, dropped, changed = followed_cells(info, S, cells)
    n_seen = int((shown[:, 6] > shown[:, 7]).sum())
    head = sweep_head(S, head)
    fig = plt.figure(figsize=(11.0, 6.4), dpi=160)
    ax_room = fig.add_axes([0.01, 0.075, 0.655, 0.765])
    ax_top = fig.add_axes([0.725, 0.50, 0.255, 0.30])
    ax_side = fig.add_axes([0.725, 0.105, 0.255, 0.30])
    draw_room(ax_room, shown, fit, head)
    draw_flat(ax_top, shown, fit, head, 0, 2, lambda c: c[:, 1], ("left to right (m)", "front to back (m)"), flip_b=True)
    ax_top.set_title("From above", loc="left", color=INK, fontsize=10.5, pad=6)
    draw_flat(ax_side, shown, fit, head, 2, 1, lambda c: c[:, 0], ("front to back (m)", "height (m)"))
    ax_side.set_title("From the left side", loc="left", color=INK, fontsize=10.5, pad=6)

    fig.text(0.03, 0.955, "Where a webcam saw a lamp, and where it did not", fontsize=15.5, fontweight="bold",
             color=INK, va="center")
    sub = "%s · %s cells of %d cm: in %s the webcam saw the lamp, in %s it did not · lamp: a phone's blinking screen" % (
        when(run), thousands(len(shown)), round(info["cell_m"] * 100), thousands(n_seen),
        thousands(len(shown) - n_seen))
    fig.text(0.03, 0.912, sub, fontsize=10, color=INK_2, va="center")
    if fit:
        fig.text(0.03, 0.874, "The pyramid is the camera worked out from the sightings alone. In this run it is rough: "
                 "the sightings disagree on it by %.0f px of a picture %d px wide." % (fit["rms_px"], fit["size"][0]),
                 fontsize=10, color=INK_3, va="center")

    # the key
    y, x = 0.04, 0.03
    fig.add_artist(Line2D([x + 0.005], [y], marker="o", markersize=7, color=NOT_SEEN, linestyle="none",
                          transform=fig.transFigure))
    fig.text(x + 0.016, y, "not seen", fontsize=9.5, color=INK_2, va="center")
    cax = fig.add_axes([x + 0.145, y - 0.008, 0.11, 0.016])
    cax.imshow(np.linspace(0, 1, 128)[None, :], aspect="auto", cmap=GLOW)
    cax.set_axis_off()
    fig.text(x + 0.139, y, "seen: faint", fontsize=9.5, color=INK_2, va="center", ha="right")
    fig.text(x + 0.261, y, "strong", fontsize=9.5, color=INK_2, va="center")
    x += 0.335
    if fit:
        fig.add_artist(Line2D([x + 0.005], [y], marker="o", markersize=6.5, color=CAMERA, linestyle="none",
                              transform=fig.transFigure))
        fig.text(x + 0.016, y, "the webcam, as solved", fontsize=9.5, color=INK_2, va="center")
        x += 0.15
    if head is not None:
        fig.add_artist(Line2D([x + 0.005], [y], marker="o", markersize=7.5, markerfacecolor=SURFACE,
                              markeredgecolor=INK, markeredgewidth=1.4, linestyle="none", transform=fig.transFigure))
        fig.text(x + 0.017, y, "the wearer's head, its middle place", fontsize=9.5, color=INK_2, va="center")
    path = os.path.join(out, "veillogram.png")
    fig.savefig(path)
    plt.close(fig)
    return path, {"cells_shown": int(len(shown)), "cells_shown_seen": n_seen, "cells_left_out": int(dropped),
                  "cells_judged_again": int(changed)}


# ------------------------------------------------------------------ picture 2: the camera's own picture
def picture_camera(run, out, info, S, photo):
    W, H = info["picture_size"]
    ok = S["seen"] & ~np.isnan(S["uv"][:, 0])
    lr = np.log10(np.maximum(S["resp"][ok], 1.0))
    lo, hi = info.get("response_log10_range") or np.quantile(lr, [0.05, 0.95])
    v = np.clip((lr - lo) / (hi - lo), 0, 1)
    two = photo is not None
    fig = plt.figure(figsize=(11.0, 5.05) if two else (6.2, 5.3), dpi=160)
    if two:
        ax_p = fig.add_axes([0.03, 0.115, 0.455, 0.70])
        ax_s = fig.add_axes([0.515, 0.115, 0.455, 0.70])
        ax_p.imshow(plt.imread(photo), extent=(0, W, H, 0), interpolation="bilinear")
        ax_p.set_xlim(0, W)
        ax_p.set_ylim(H, 0)
        ax_p.set_xticks([])
        ax_p.set_yticks([])
        for s in ax_p.spines.values():
            s.set_color(GRID)
        ax_p.set_title("The webcam's long exposure: the brightest each pixel ever was",
                       loc="left", color=INK, fontsize=10.5, pad=7)
    else:
        ax_s = fig.add_axes([0.06, 0.115, 0.90, 0.70])
    order = np.argsort(v)                                         # strong on top
    ax_s.scatter(S["uv"][ok][order, 0], S["uv"][ok][order, 1], s=9, c=v[order], cmap=GLOW, vmin=0, vmax=1,
                 linewidths=0, alpha=0.95)
    ax_s.set_xlim(0, W)
    ax_s.set_ylim(H, 0)
    ax_s.set_aspect("equal", adjustable="box")
    ax_s.set_xticks([])
    ax_s.set_yticks([])
    for s in ax_s.spines.values():
        s.set_color("#2a313a")
    ax_s.set_title("Where the program found the lamp's rhythm: %s sightings" % thousands(ok.sum()),
                   loc="left", color=INK, fontsize=10.5, pad=7)
    fig.text(0.03, 0.945, "The lamp in the webcam's own picture", fontsize=15.5, fontweight="bold", color=INK, va="center")
    fig.text(0.03, 0.892, ("%s · %d by %d pixels · both panels are the same frame" if two else "%s · %d by %d pixels")
             % (when(run), W, H), fontsize=10, color=INK_2, va="center")
    y = 0.05
    x0 = ax_s.get_position().x0
    cax = fig.add_axes([x0 + 0.185, y - 0.009, 0.11, 0.018])
    cax.imshow(np.linspace(0, 1, 128)[None, :], aspect="auto", cmap=GLOW)
    cax.set_axis_off()
    fig.text(x0 + 0.179, y, "camera's response to the lamp: faint", fontsize=9.5, color=INK_2, va="center", ha="right")
    fig.text(x0 + 0.301, y, "strong", fontsize=9.5, color=INK_2, va="center")
    path = os.path.join(out, "camera_picture.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ picture 3: do the sightings agree on one camera
def picture_agreement(run, out, info, S):
    fit = info.get("fit")
    if not fit:
        return None, {}
    ok = S["seen"] & S["placed"] & ~S["still"] & ~np.isnan(S["uv"][:, 0])
    proj, _ = project(fit, S["X"][ok])
    err = np.hypot(*(proj - S["uv"][ok]).T)
    dist = np.linalg.norm(S["X"][ok] - np.array(fit["C"]), axis=1)
    edges = np.array([0.0, 0.5, 0.75, 1.0, 1.5])
    med, cnt = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (dist >= a) & (dist < b)
        cnt.append(int(m.sum()))
        med.append(float(np.median(err[m])) if m.sum() else float("nan"))
    W = info["picture_size"][0]
    fig = plt.figure(figsize=(11.0, 4.4), dpi=160)
    ax = fig.add_axes([0.065, 0.165, 0.905, 0.565])
    top = 200.0
    over = err > top
    ax.scatter(dist[~over], err[~over], s=8, c=ACCENT, alpha=0.3, linewidths=0, zorder=2)
    for (a, b), m, c in zip(zip(edges[:-1], edges[1:]), med, cnt):
        if not np.isnan(m):
            ax.plot([a + 0.008, b - 0.008], [m, m], color=INK, lw=2.0, solid_capstyle="round", zorder=4)
            ax.text((a + b) / 2, m + 7, "%.0f px" % m, color=INK, fontsize=10.5, ha="center", va="bottom",
                    fontweight="bold", zorder=5)
            ax.text((a + b) / 2, -0.125 * top, "%s sightings" % thousands(c), color=INK_3, fontsize=8.5, ha="center",
                    va="top")
    for e in edges[1:-1]:
        ax.axvline(e, color=GRID, lw=0.8, zorder=1)
    ax.set_xlim(0, edges[-1])
    ax.set_ylim(0, top)
    ax.set_xticks(edges)
    ax.set_xticklabels(["0", "0.5", "0.75", "1.0", "1.5 m"])
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_yticklabels(["0", "50", "100", "150", "200 px"])
    ax.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("distance of the lamp from the camera as solved", labelpad=21)
    fig.text(0.03, 0.94, "Do the sightings agree on one camera? Far from it they do, near it they do not",
             fontsize=15.5, fontweight="bold", color=INK, va="center")
    fig.text(0.03, 0.872, "%s · each dot is one sighting: how far it lies, in the picture, from where the solved camera "
             "would put it (the picture is %d px wide)" % (when(run), W), fontsize=10, color=INK_2, va="center")
    fig.text(0.03, 0.822, "White bars: the middle value in each band of distance."
             + (" %d sightings lie above %d px and are not drawn." % (int(over.sum()), int(top)) if over.sum() else ""),
             fontsize=10, color=INK_2, va="center")
    path = os.path.join(out, "agreement.png")
    fig.savefig(path)
    plt.close(fig)
    return path, {"band_edges_m": edges.tolist(), "median_px": [round(v, 1) for v in med], "sightings": cnt,
                  "sightings_used": int(ok.sum()), "median_all_px": round(float(np.median(err)), 1),
                  "above_%d_px" % top: int(over.sum())}


# ------------------------------------------------------------------ the numbers the pictures show
def numbers(info, S, cells, head):
    fit = info.get("fit")
    still = S["still"]
    live = S["placed"] & ~still
    out = {
        "pictures_judged": int(len(S["t"])),
        "sightings": int(S["seen"].sum()),
        "placed": int(S["placed"].sum()),
        "minutes_of_pictures": round(float(S["t"][-1] - S["t"][0]) / 60.0, 1),
        "cells_saved": int(len(cells)),
        "cells_saved_seen": int((cells[:, 6] > cells[:, 7]).sum()),
        "wand_not_followed": {"pictures": int(still.sum()), "of_them_seen": int((still & S["seen"]).sum())},
        "wand_followed": {"pictures": int(live.sum()), "of_them_seen": int((live & S["seen"]).sum()),
                          "minutes": round(float(S["t"][live].max() - S["t"][live].min()) / 60.0, 1) if live.any() else 0},
    }
    if fit:
        proj, z = project(fit, np.nan_to_num(S["X"]))
        W, H = fit["size"]
        inside = (z > 0) & (proj[:, 0] >= 0) & (proj[:, 0] <= W) & (proj[:, 1] >= 0) & (proj[:, 1] <= H)
        a, b = live & inside, live & ~inside
        out["inside_solved_view"] = {"pictures": int(a.sum()), "seen": int((a & S["seen"]).sum())}
        out["outside_solved_view"] = {"pictures": int(b.sum()), "seen": int((b & S["seen"]).sum())}
        out["solved_camera"] = {"height_m": round(fit["C"][1], 2), "hfov_deg": round(fit["hfov_deg"], 1),
                                "rms_px": round(fit["rms_px"], 1)}
        hs = sweep_head(S, head)
        if hs is not None:
            d = np.linalg.norm(hs[:, 1:4] - np.array(fit["C"]), axis=1)
            out["head_to_solved_camera_m"] = {"middle": round(float(np.median(d)), 2), "least": round(float(d.min()), 2),
                                              "most": round(float(d.max()), 2)}
    return out


def main():
    ap = argparse.ArgumentParser(description="Pictures of a saved run.")
    ap.add_argument("run", help="a run's folder, runs\\<stamp>")
    ap.add_argument("--out", default=None, help="where to write (default: <run>\\pictures)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "pictures")
    os.makedirs(out, exist_ok=True)
    info, S, cells, head, photo = load(a.run)
    num = numbers(info, S, cells, head)
    p1, num["veillogram_picture"] = picture_veillogram(a.run, out, info, S, cells, head)
    made = [p1, picture_camera(a.run, out, info, S, photo)]
    p3, num["agreement_picture"] = picture_agreement(a.run, out, info, S)
    if p3:
        made.append(p3)
    for p in made:
        print("wrote", p)
    print(json.dumps(num, indent=1))


if __name__ == "__main__":
    main()
