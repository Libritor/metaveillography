"""Core of the Quest metaveillograph.

A probe light is carried through a room on a tracked controller. A camera under
test either sees the light or does not. Each camera frame is matched to where
the light was at that moment, and the answer is kept in a grid of cells: the
veillogram. From the sightings (3-D light position, 2-D image position) the
camera's own position, direction and field of view are solved: the
metaveillogrammetry.

Frame of reference: the headset's WebXR 'local-floor' space (metres, y up,
right-handed, the wearer faces -z when the session starts).
Camera convention: x right, y down, z forward; x_cam = R (X - C).
Quaternions are (x, y, z, w).
"""
import bisect
import collections
import csv
import json
import math
import os

import numpy as np
from scipy.linalg import rq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    import cv2
except Exception:  # the fit and the veillogram work without OpenCV
    cv2 = None


# --------------------------------------------------------------------------
# poses
# --------------------------------------------------------------------------

def quat_rotate(q, v):
    """Rotate v (3,) or (N,3) by q (4,) or (N,4), xyzw."""
    q = np.asarray(q, float)
    v = np.asarray(v, float)
    u = q[..., :3]
    w = q[..., 3:4]
    v = np.broadcast_to(v, u.shape)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


class PoseBuffer:
    """Every wand pose of the session, with time on the PC's clock."""

    def __init__(self, max_gap=0.08):
        self.t = []
        self.p = []
        self.q = []
        self.k = []
        self.max_gap = max_gap
        self._arr = None

    def __len__(self):
        return len(self.t)

    def add(self, t, p, q, tracked=True):
        if self.t and t <= self.t[-1]:
            return False
        self.t.append(float(t))
        self.p.append((float(p[0]), float(p[1]), float(p[2])))
        self.q.append((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        self.k.append(bool(tracked))
        return True

    def light_one(self, t, offset):
        """Light position at time t, or None when no tracked pose brackets it."""
        i = bisect.bisect_right(self.t, t)
        if i == 0 or i == len(self.t):
            return None
        t0, t1 = self.t[i - 1], self.t[i]
        if t1 - t0 > self.max_gap or not (self.k[i - 1] and self.k[i]):
            return None
        a = (t - t0) / (t1 - t0)
        p = (1 - a) * np.array(self.p[i - 1]) + a * np.array(self.p[i])
        q0 = np.array(self.q[i - 1])
        q1 = np.array(self.q[i])
        if float(q0 @ q1) < 0:
            q1 = -q1
        q = (1 - a) * q0 + a * q1
        n = np.linalg.norm(q)
        if n < 1e-9:
            return None
        return p + quat_rotate(q / n, np.asarray(offset, float))

    def _arrays(self):
        if self._arr is None or len(self._arr[0]) != len(self.t):
            self._arr = (np.array(self.t, float),
                         np.array(self.p, float).reshape(-1, 3),
                         np.array(self.q, float).reshape(-1, 4),
                         np.array(self.k, bool))
        return self._arr

    def lights(self, ts, offset):
        """Light positions at many times: (N,3) array and a mask of valid rows."""
        t, p, q, k = self._arrays()
        ts = np.atleast_1d(np.asarray(ts, float))
        out = np.full((len(ts), 3), np.nan)
        n = len(t)
        if n < 2:
            return out, np.zeros(len(ts), bool)
        i = np.searchsorted(t, ts, side="right")
        good = (i > 0) & (i < n)
        i0 = np.clip(i - 1, 0, n - 2)
        i1 = i0 + 1
        dt = t[i1] - t[i0]
        good &= (dt <= self.max_gap) & k[i0] & k[i1]
        a = ((ts - t[i0]) / np.where(dt > 0, dt, 1.0))[:, None]
        pp = (1 - a) * p[i0] + a * p[i1]
        q0 = q[i0]
        q1 = q[i1].copy()
        flip = np.sum(q0 * q1, axis=1) < 0
        q1[flip] *= -1
        qq = (1 - a) * q0 + a * q1
        nrm = np.linalg.norm(qq, axis=1, keepdims=True)
        good &= nrm[:, 0] > 1e-9
        qq = qq / np.where(nrm > 1e-9, nrm, 1.0)
        out = pp + quat_rotate(qq, np.asarray(offset, float))
        out[~good] = np.nan
        return out, good


class ClockMap:
    """Headset clock -> PC clock, from the fastest message of the last window.

    The constant part of the delay that this cannot see is absorbed by the
    latency that the camera fit solves for.
    """

    def __init__(self, window=20.0):
        self.window = window
        self.q = collections.deque()
        self.offset = None

    def update(self, t_page, t_recv):
        d = t_recv - t_page
        while self.q and self.q[-1][1] >= d:
            self.q.pop()
        self.q.append((t_recv, d))
        while self.q and self.q[0][0] < t_recv - self.window:
            self.q.popleft()
        self.offset = self.q[0][1]
        return t_page + self.offset


# --------------------------------------------------------------------------
# the light in the camera's picture
# --------------------------------------------------------------------------

class LightDetector:
    """Finds the probe light in a grey picture.

    The first frames are kept as the ceiling of what the scene looks like
    without the light. After that a pixel counts when it is bright in absolute
    terms and brighter than that ceiling by a margin. No picture is stored.
    """

    def __init__(self, bright=200, rise=60, min_area=3, learn_frames=45):
        self.bright = int(bright)
        self.rise = int(rise)
        self.min_area = int(min_area)
        self.learn_frames = int(learn_frames)
        self.relearn()

    def relearn(self):
        self.bg = None
        self.n = 0

    @property
    def ready(self):
        return self.n >= self.learn_frames

    def step(self, gray):
        """Returns None (not seen, or still learning) or dict u, v, r, area."""
        if not self.ready:
            self.bg = gray.copy() if self.bg is None else np.maximum(self.bg, gray)
            self.n += 1
            if self.ready:
                self.bg = cv2.dilate(self.bg, np.ones((5, 5), np.uint8))
            return None
        ex = gray.astype(np.int16) - self.bg
        mask = ((gray >= self.bright) & (ex >= self.rise)).astype(np.uint8)
        if int(mask.sum()) < self.min_area:
            return None
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        w = np.where(mask > 0, ex, 0).astype(np.float64)
        sums = np.bincount(lab.ravel(), weights=w.ravel(), minlength=n)
        sums[0] = 0
        j = int(np.argmax(sums))
        if j == 0 or stats[j, cv2.CC_STAT_AREA] < self.min_area:
            return None
        x0, y0 = stats[j, cv2.CC_STAT_LEFT], stats[j, cv2.CC_STAT_TOP]
        ww, hh = stats[j, cv2.CC_STAT_WIDTH], stats[j, cv2.CC_STAT_HEIGHT]
        sub = np.where(lab[y0:y0 + hh, x0:x0 + ww] == j, w[y0:y0 + hh, x0:x0 + ww], 0.0)
        tot = float(sub.sum())
        if tot <= 0:
            return None
        ys, xs = np.mgrid[0:hh, 0:ww]
        return {"u": float((xs * sub).sum() / tot) + x0,
                "v": float((ys * sub).sum() / tot) + y0,
                "r": tot,
                "area": int(stats[j, cv2.CC_STAT_AREA])}


# --------------------------------------------------------------------------
# solving the camera from the sightings
# --------------------------------------------------------------------------

def dlt(X, x):
    """Projection matrix (3x4) from 3-D points X (N,3) and pixels x (N,2)."""
    mX = X.mean(0)
    sX = math.sqrt(((X - mX) ** 2).sum(1).mean() / 3.0) or 1.0
    mx = x.mean(0)
    sx = math.sqrt(((x - mx) ** 2).sum(1).mean() / 2.0) or 1.0
    Xn = (X - mX) / sX
    xn = (x - mx) / sx
    n = len(X)
    Xh = np.c_[Xn, np.ones(n)]
    A = np.zeros((2 * n, 12))
    A[0::2, 0:4] = Xh
    A[0::2, 8:12] = -xn[:, 0:1] * Xh
    A[1::2, 4:8] = Xh
    A[1::2, 8:12] = -xn[:, 1:2] * Xh
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Pn = Vt[-1].reshape(3, 4)
    T = np.array([[1 / sx, 0, -mx[0] / sx], [0, 1 / sx, -mx[1] / sx], [0, 0, 1]])
    U = np.eye(4)
    U[:3, :3] /= sX
    U[:3, 3] = -mX / sX
    return np.linalg.inv(T) @ Pn @ U


def project_P(P, X):
    h = X @ P[:, :3].T + P[:, 3]
    return h[:, :2] / h[:, 2:3]


def decompose(P):
    """P -> K (upper triangular, positive diagonal), R (det +1), C."""
    M = P[:, :3]
    if np.linalg.det(M) < 0:
        P = -P
        M = -M
    K, R = rq(M)
    S = np.diag(np.sign(np.diag(K)))
    K = K @ S
    R = S @ R
    C = -np.linalg.solve(M, P[:, 3])
    return K / K[2, 2], R, C


def project_cam(par, X):
    """par = rotvec(3), C(3), f, cx, cy, k1 -> pixels (N,2), depth (N,)."""
    R = Rotation.from_rotvec(par[0:3]).as_matrix()
    Xc = (X - par[3:6]) @ R.T
    z = Xc[:, 2]
    zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
    xn = Xc[:, 0] / zz
    yn = Xc[:, 1] / zz
    d = 1.0 + par[9] * (xn * xn + yn * yn)
    return np.c_[par[6] * xn * d + par[7], par[6] * yn * d + par[8]], z


def fit_camera(poses, frames, offset, size, latency, search=(-0.06, 0.40), seed=0):
    """Solve the camera under test from the sightings.

    frames: rows (t, seen, r, u, v). Returns (fit dict, None) or (None, reason).
    The delay between the light being somewhere and its frame arriving is
    solved too, as the delay that lets one pinhole camera explain the track.
    """
    W, H = size
    F = np.asarray(frames, float).reshape(-1, 5)
    seen = F[:, 1] > 0.5
    if int(seen.sum()) < 60:
        return None, "need 60 sightings, have %d" % int(seen.sum())
    t = F[seen, 0]
    uv = F[seen, 3:5]
    if len(t) > 1500:
        idx = np.sort(np.random.default_rng(seed).choice(len(t), 1500, replace=False))
        t = t[idx]
        uv = uv[idx]

    X0, ok0 = poses.lights(t - latency, offset)
    if int(ok0.sum()) < 60:
        return None, "need 60 sightings with a tracked wand, have %d" % int(ok0.sum())
    sv = np.linalg.svd(X0[ok0] - X0[ok0].mean(0), compute_uv=False) / math.sqrt(ok0.sum())
    if sv[2] < 0.04:
        return None, "the sightings lie almost in one plane: move the light nearer and farther too"
    if uv[ok0].std(0).max() < 0.08 * W:
        return None, "the light stayed in one part of the picture: cover more of the view"

    def cost(L, keep=0.85):
        X, ok = poses.lights(t - L, offset)
        if int(ok.sum()) < 40:
            return float("inf"), None
        Xo, xo = X[ok], uv[ok]
        try:
            P = dlt(Xo, xo)
            e = np.linalg.norm(project_P(P, Xo) - xo, axis=1)
            for _ in range(2):
                k = e <= np.quantile(e, keep)
                P = dlt(Xo[k], xo[k])
                e = np.linalg.norm(project_P(P, Xo) - xo, axis=1)
            k = e <= np.quantile(e, keep)
            return float(np.sqrt((e[k] ** 2).mean())), (P, Xo, xo, k)
        except np.linalg.LinAlgError:
            return float("inf"), None

    coarse = np.arange(search[0], search[1] + 1e-9, 0.02)
    cc = np.array([cost(L)[0] for L in coarse])
    if not np.isfinite(cc).any():
        return None, "no delay in the searched range gives a usable set of sightings"
    Lc = float(coarse[int(np.argmin(cc))])
    fine = np.arange(Lc - 0.02, Lc + 0.0201, 0.004)
    cf = np.array([cost(L)[0] for L in fine])
    j = int(np.argmin(cf))
    L = float(fine[j])
    if 0 < j < len(fine) - 1 and np.isfinite(cf[j - 1:j + 2]).all():
        a, b, c = cf[j - 1], cf[j], cf[j + 1]
        den = a - 2 * b + c
        if den > 1e-12:
            L += 0.004 * 0.5 * (a - c) / den
    c_best = cost(L)[0]
    side = min(cost(L - 0.05)[0], cost(L + 0.05)[0])
    sharp = bool(np.isfinite(side) and (side - c_best) > 0.5 * max(c_best, 0.3))
    if not sharp:
        L = float(latency)

    c_fin, pack = cost(L)
    if pack is None:
        return None, "the fit failed at the chosen delay"
    P, Xo, xo, k = pack
    K, R, C = decompose(P)
    f0 = 0.5 * (K[0, 0] + K[1, 1])
    if not (0.15 * W < f0 < 25 * W):
        return None, "the sightings do not pin the camera down yet (focal length came out at %.0f px)" % f0
    if np.median(((Xo[k] - C) @ R.T)[:, 2]) <= 0:
        return None, "the sightings do not pin the camera down yet (points behind the camera)"

    par0 = np.r_[Rotation.from_matrix(R).as_rotvec(), C, f0, K[0, 2], K[1, 2], 0.0]

    def resid(par):
        p, _ = project_cam(par, Xo[k])
        return (p - xo[k]).ravel()

    try:
        sol = least_squares(resid, par0, loss="soft_l1", f_scale=2.0,
                            x_scale=[0.1, 0.1, 0.1, 0.2, 0.2, 0.2, f0, W, H, 0.2])
        par = sol.x
    except Exception:
        par = par0
    p_all, z_all = project_cam(par, Xo)
    e = np.linalg.norm(p_all - xo, axis=1)
    rms_k = float(np.sqrt((e[k] ** 2).mean()))
    inl = (e <= max(3.0 * rms_k, 4.0)) & (z_all > 0)
    if int(inl.sum()) < 40:
        return None, "too few sightings agree with one camera (%d)" % int(inl.sum())
    rms = float(np.sqrt((e[inl] ** 2).mean()))
    f, cx, cy, k1 = (float(v) for v in par[6:10])
    Rm = Rotation.from_rotvec(par[0:3]).as_matrix()
    Cw = par[3:6]
    far = float(max(1.0, np.quantile(z_all[inl], 0.95)))
    corners = []
    for (u, v) in ((0, 0), (W, 0), (W, H), (0, H)):
        ray = np.array([(u - cx) / f, (v - cy) / f, 1.0])
        corners.append((Cw + Rm.T @ ray * far).tolist())
    return {
        "C": [float(v) for v in Cw],
        "R": Rm.tolist(),
        "forward": [float(v) for v in Rm[2]],
        "f": f, "cx": cx, "cy": cy, "k1": k1,
        "size": [int(W), int(H)],
        "hfov_deg": float(math.degrees(2 * math.atan(W / (2 * f)))),
        "vfov_deg": float(math.degrees(2 * math.atan(H / (2 * f)))),
        "rms_px": rms,
        "n": int(len(e)),
        "inlier_frac": float(inl.mean()),
        "latency_s": float(L),
        "latency_solved": sharp,
        "far_m": far,
        "corners": corners,
    }, None


def inside_view(fit, X, margin_px=0.0):
    """Which 3-D points the fitted camera's picture contains."""
    par = np.r_[Rotation.from_matrix(np.array(fit["R"])).as_rotvec(), fit["C"],
                fit["f"], fit["cx"], fit["cy"], fit["k1"]]
    p, z = project_cam(par, np.asarray(X, float).reshape(-1, 3))
    W, H = fit["size"]
    return ((z > 0) & (p[:, 0] >= -margin_px) & (p[:, 0] <= W + margin_px)
            & (p[:, 1] >= -margin_px) & (p[:, 1] <= H + margin_px))


# --------------------------------------------------------------------------
# the instrument
# --------------------------------------------------------------------------

class Metaveillograph:
    def __init__(self, cell=0.04, offset=(0.0, 0.0, -0.03), latency=0.10, size=(640, 480)):
        self.cell = float(cell)
        self.offset = tuple(float(v) for v in offset)
        self.latency = float(latency)
        self.size = tuple(int(v) for v in size)
        self.poses = PoseBuffer()
        self.head = []                      # (t, x, y, z) of the wearer's head
        self.frames = []                    # [t, seen, r, u, v]
        self.pending = collections.deque()  # frames waiting for their pose
        self.cells = {}                     # (i,j,k) -> [n_seen, n_unseen, sum_log_r]
        self.fit = None
        self.fit_note = "no fit yet"
        self.paused = False

    # ---- input
    def add_pose(self, t, p, q, tracked=True):
        return self.poses.add(t, p, q, tracked)

    def add_frame(self, t, det):
        if self.paused:
            return
        if det:
            self.frames.append([float(t), 1.0, float(det["r"]), float(det["u"]), float(det["v"])])
        else:
            self.frames.append([float(t), 0.0, 0.0, float("nan"), float("nan")])
        self.pending.append(len(self.frames) - 1)

    def flush(self, now):
        """Place the frames whose pose has arrived. Returns [(key, cell, X, frame)]."""
        out = []
        while self.pending:
            i = self.pending[0]
            fr = self.frames[i]
            t = fr[0] - self.latency
            if self.poses.t and self.poses.t[-1] > t:
                self.pending.popleft()
                X = self.poses.light_one(t, self.offset)
                if X is not None:
                    key = self._acc(X, fr)
                    out.append((key, self.cells[key], X, fr))
            elif now - fr[0] > 0.6:
                self.pending.popleft()
            else:
                break
        return out

    def _acc(self, X, fr):
        key = (int(math.floor(X[0] / self.cell)), int(math.floor(X[1] / self.cell)),
               int(math.floor(X[2] / self.cell)))
        c = self.cells.get(key)
        if c is None:
            c = self.cells[key] = [0, 0, 0.0]
        if fr[1] > 0.5:
            c[0] += 1
            c[2] += math.log10(max(fr[2], 1.0))
        else:
            c[1] += 1
        return key

    # ---- the veillogram
    def rebuild(self):
        """Place every frame again (after the delay estimate changed)."""
        self.cells.clear()
        self.pending.clear()
        if not self.frames:
            return
        F = np.asarray(self.frames, float)
        X, ok = self.poses.lights(F[:, 0] - self.latency, self.offset)
        for i in np.nonzero(ok)[0]:
            self._acc(X[i], self.frames[i])

    def clear(self):
        self.frames.clear()
        self.pending.clear()
        self.cells.clear()
        self.fit = None
        self.fit_note = "cleared"

    @staticmethod
    def cell_record(key, c):
        """[i, j, k, n_seen, n_unseen, mean log10 response of the sightings]."""
        return [key[0], key[1], key[2], c[0], c[1], round(c[2] / c[0], 3) if c[0] else 0.0]

    def cell_records(self):
        return [self.cell_record(k, c) for k, c in self.cells.items()]

    def response_range(self):
        """5th and 95th percentile of log10 response over the sightings."""
        r = [math.log10(max(f[2], 1.0)) for f in self.frames if f[1] > 0.5]
        if len(r) < 5:
            return (2.0, 4.0)
        lo, hi = np.quantile(r, [0.05, 0.95])
        if hi - lo < 0.2:
            hi = lo + 0.2
        return (float(lo), float(hi))

    def counts(self):
        seen = sum(1 for c in self.cells.values() if c[0] > c[1])
        return {"frames": len(self.frames),
                "sightings": int(sum(1 for f in self.frames if f[1] > 0.5)),
                "cells": len(self.cells), "cells_seen": seen,
                "cells_unseen": len(self.cells) - seen, "poses": len(self.poses)}

    # ---- the measurement
    def refit(self):
        fit, why = fit_camera(self.poses, self.frames, self.offset, self.size, self.latency)
        if fit is None:
            self.fit_note = why
            return None
        self.fit = fit
        self.fit_note = "ok"
        return fit

    # ---- files
    def save(self, folder, extra=None):
        os.makedirs(folder, exist_ok=True)
        F = np.asarray(self.frames, float).reshape(-1, 5)
        if len(F):
            X, ok = self.poses.lights(F[:, 0] - self.latency, self.offset)
        else:
            X, ok = np.zeros((0, 3)), np.zeros(0, bool)
        with open(os.path.join(folder, "samples.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "seen", "response", "u_px", "v_px", "x_m", "y_m", "z_m", "placed"])
            for i in range(len(F)):
                w.writerow(["%.4f" % F[i, 0], int(F[i, 1]), "%.1f" % F[i, 2],
                            "" if np.isnan(F[i, 3]) else "%.2f" % F[i, 3],
                            "" if np.isnan(F[i, 4]) else "%.2f" % F[i, 4],
                            "" if not ok[i] else "%.4f" % X[i, 0],
                            "" if not ok[i] else "%.4f" % X[i, 1],
                            "" if not ok[i] else "%.4f" % X[i, 2], int(ok[i])])
        lo, hi = self.response_range()
        rows = []
        for key, c in self.cells.items():
            x, y, z = ((key[0] + 0.5) * self.cell, (key[1] + 0.5) * self.cell, (key[2] + 0.5) * self.cell)
            if c[0] > c[1]:
                v = min(1.0, max(0.0, (c[2] / c[0] - lo) / (hi - lo)))
                rgb = glow(v)
            else:
                rgb = (0.43, 0.53, 0.65)
            rows.append((x, y, z, rgb, c))
        with open(os.path.join(folder, "veillogram.ply"), "w") as fh:
            fh.write("ply\nformat ascii 1.0\ncomment Quest metaveillograph, metres, y up\n")
            fh.write("element vertex %d\n" % len(rows))
            fh.write("property float x\nproperty float y\nproperty float z\n")
            fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            fh.write("property int n_seen\nproperty int n_unseen\nend_header\n")
            for x, y, z, rgb, c in rows:
                fh.write("%.4f %.4f %.4f %d %d %d %d %d\n" % (
                    x, y, z, int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255), c[0], c[1]))
        if self.head:
            with open(os.path.join(folder, "head.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t_s", "x_m", "y_m", "z_m"])
                for r in self.head:
                    w.writerow(["%.3f" % r[0], "%.4f" % r[1], "%.4f" % r[2], "%.4f" % r[3]])
        info = {"cell_m": self.cell, "light_offset_m": list(self.offset),
                "latency_s": self.latency, "picture_size": list(self.size),
                "counts": self.counts(), "response_log10_range": [lo, hi],
                "fit": self.fit, "fit_note": self.fit_note}
        if extra:
            info.update(extra)
        with open(os.path.join(folder, "session.json"), "w") as fh:
            json.dump(info, fh, indent=1)
        return folder


def glow(v):
    """0..1 -> the colour of a lamp from dull red to near white."""
    stops = [(0.0, (0.60, 0.07, 0.03)), (0.4, (1.00, 0.42, 0.06)),
             (0.75, (1.00, 0.86, 0.30)), (1.0, (1.00, 1.00, 0.92))]
    v = min(1.0, max(0.0, v))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if v <= b:
            w = (v - a) / (b - a)
            return tuple(ca[i] + w * (cb[i] - ca[i]) for i in range(3))
    return stops[-1][1]


# --------------------------------------------------------------------------
# a made-up camera and wand, for tests and for a first try on the headset
# --------------------------------------------------------------------------

class SimCamera:
    """A camera whose place, view and delay are known, drawing real pictures."""

    def __init__(self, C=(1.4, 1.9, -2.2), look_at=(0.2, 1.0, -0.5), hfov_deg=48.0,
                 size=(640, 480), latency=0.09, seed=1):
        self.C = np.array(C, float)
        fwd = np.array(look_at, float) - self.C
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        self.R = np.array([right, down, fwd])
        self.W, self.H = size
        self.hfov_deg = float(hfov_deg)
        self.f = self.W / (2 * math.tan(math.radians(hfov_deg) / 2))
        self.cx, self.cy = self.W / 2.0, self.H / 2.0
        self.latency = float(latency)
        self.rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        bg = 34 + 18 * np.sin(xx / 37.0) * np.cos(yy / 29.0) + 10 * np.sin((xx + yy) / 11.0)
        self.window = (40, 30, 90, 70)     # a bright window in the scene: x0, y0, x1, y1
        x0, y0, x1, y1 = self.window
        bg[y0:y1, x0:x1] = 250
        self.bg = bg

    def project(self, X):
        Xc = self.R @ (np.asarray(X, float) - self.C)
        if Xc[2] <= 0.05:
            return None
        return (self.f * Xc[0] / Xc[2] + self.cx, self.f * Xc[1] / Xc[2] + self.cy, float(Xc[2]))

    def in_picture(self, X, margin=0.0):
        p = self.project(X)
        return (p is not None and margin <= p[0] <= self.W - 1 - margin
                and margin <= p[1] <= self.H - 1 - margin)

    def render(self, X):
        """Grey picture (uint8) with the light at X, or without it when X is None."""
        img = self.bg + self.rng.normal(0, 2.0, self.bg.shape)
        p = None if X is None else self.project(X)
        if p is not None:
            u, v, d = p
            sig = max(0.9, 2.2 / d)
            amp = min(4000.0, 255.0 * (6.0 / d) ** 2)
            r = int(math.ceil(4 * sig)) + 1
            x0, x1 = int(math.floor(u)) - r, int(math.floor(u)) + r + 1
            y0, y1 = int(math.floor(v)) - r, int(math.floor(v)) + r + 1
            xa, xb, ya, yb = max(x0, 0), min(x1, self.W), max(y0, 0), min(y1, self.H)
            if xa < xb and ya < yb:
                yy, xx = np.mgrid[ya:yb, xa:xb]
                img[ya:yb, xa:xb] += amp * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * sig * sig))
        return np.clip(img, 0, 255).astype(np.uint8)

    def truth(self):
        return {"C": self.C.tolist(), "forward": self.R[2].tolist(), "hfov_deg": self.hfov_deg,
                "size": [self.W, self.H], "latency_s": self.latency}


def sim_wand(t):
    """A made-up sweep of the wand: position (3,) and quaternion (4,) at time t."""
    c = np.array([0.0, 1.1, -0.6])
    e = np.array([1.3, 0.8, 1.2])
    s = np.array([
        0.62 * math.sin(0.83 * t + 0.3) + 0.38 * math.sin(2.31 * t + 1.1),
        0.60 * math.sin(0.57 * t + 2.0) + 0.40 * math.sin(1.93 * t + 0.4),
        0.65 * math.sin(0.71 * t + 4.1) + 0.35 * math.sin(2.77 * t + 2.6)])
    rv = 0.6 * np.array([math.sin(0.31 * t), math.sin(0.23 * t + 1.0), math.sin(0.17 * t + 2.0)])
    return c + e * s, Rotation.from_rotvec(rv).as_quat()
