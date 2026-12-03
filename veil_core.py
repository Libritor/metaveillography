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

    def wand(self, ts):
        """The wand itself at many times: positions (N,3), quaternions (N,4), mask of valid rows."""
        t, p, q, k = self._arrays()
        ts = np.atleast_1d(np.asarray(ts, float))
        n = len(t)
        if n < 2:
            return np.full((len(ts), 3), np.nan), np.tile([0.0, 0.0, 0.0, 1.0], (len(ts), 1)), np.zeros(len(ts), bool)
        i = np.searchsorted(t, ts, side="right")
        good = (i > 0) & (i < n)
        i0 = np.clip(i - 1, 0, n - 2)
        i1 = i0 + 1
        dt = t[i1] - t[i0]
        good &= (dt <= self.max_gap) & k[i0] & k[i1]
        a = ((ts - t[i0]) / np.where(dt > 0, dt, 1.0))[:, None]
        pp = (1 - a) * p[i0] + a * p[i1]
        q1 = q[i1].copy()
        q1[np.sum(q[i0] * q1, axis=1) < 0] *= -1
        qq = (1 - a) * q[i0] + a * q1
        nrm = np.linalg.norm(qq, axis=1, keepdims=True)
        good &= nrm[:, 0] > 1e-9
        return pp, qq / np.where(nrm > 1e-9, nrm, 1.0), good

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


class LockIn:
    """Finds a blinking lamp by its rhythm in the camera's pictures.

    After Mann's wand that "steps through light patterns and senses the
    response": the lamp is on during the even half-periods of its own clock and
    off during the odd ones. A place in the picture counts as "the lamp is seen
    here" only when it went bright, dark, bright, dark in step with that
    rhythm: every pair of neighbouring half-periods must show on-minus-off of
    the same sign and of similar size. Somebody walking past, or a lamp
    being switched on, changes one pair and not the others.

    Times given to push() are on the lamp's clock (seconds), as well as the PC
    can tell. The delay between the lamp's schedule and the pictures (screen,
    exposure, USB) is not known beforehand: it is found from the pictures as
    the delay at which the rhythm shows best, and then held.

    push() returns events:
      ("fb", tp, seen, r, z, r2)   once per half-period: is the lamp seen now, and how strongly
                                   (r2: the same in the second colour, if one is given)
      ("sight", tp, det)           once per picture taken while the lamp was on:
                                   det = {u, v, r, area, z} or None (not seen)
    r is in grey levels x pixels (the lamp's light summed over the picture).
    No picture is kept longer than the few half-periods being compared.
    """

    def __init__(self, half, size=(640, 480), tile=32, halves=4, margin=0.012, k_sigma=8.0,
                 min_levels=0.06, sigma_floor=0.012, agree=0.35, step=0.008, wide=5, find_halves=8):
        self.half = float(half)
        self.period = 2.0 * self.half
        self.size = (int(size[0]), int(size[1]))
        self.tw = max(4, self.size[0] // tile)
        self.th = max(3, self.size[1] // tile)
        self.tile_px = (self.size[0] / self.tw) * (self.size[1] / self.th)
        self.halves = int(halves)
        self.find_halves = max(int(find_halves), self.halves)   # a longer stretch while the delay is not yet known
        self.margin = float(margin)
        self.k_sigma = float(k_sigma)
        self.min_levels = float(min_levels)
        self.sigma_floor = float(sigma_floor)
        self.agree = float(agree)
        self.step = float(step)
        self.scales = (3, int(wide)) if wide and wide > 3 else (3,)
        self.keep = (self.find_halves + 4) * self.half + 0.15
        self.frames = collections.deque()       # (t, tp, tiles, picture)
        self._t = np.zeros(0)
        self._tiles = np.zeros((0, self.th, self.tw), np.float32)
        self._aux = None
        self.locked = False
        self.delay = None
        self.history = collections.deque()      # (tp, delay) of recent strong finds
        self.done = None                        # newest half-period already judged
        self.last = None                        # the last judgement, for the status line
        self._since_scan = 0
        self._last_scan_tp = -1e9
        self._other = 0
        self.relocks = 0

    # ---- small helpers
    def _circ(self, a, b):
        """a - b on the circle of one blink period, in (-period/2, period/2]."""
        return (a - b + self.period / 2) % self.period - self.period / 2

    def _classify(self, d):
        t = self._t - d
        h = np.floor(t / self.half).astype(np.int64)
        x = t - h * self.half
        return h, (x >= self.margin) & (x <= self.half - self.margin)

    def _measure(self, d, h_end=None, halves=None, with_aux=False):
        """On-minus-off at every neighbourhood of the picture, for delay d, over
        the `halves` half-periods ending at h_end (default: the newest complete one)."""
        halves = halves or self.halves
        if len(self._t) < 2 * halves:
            return None
        h, pure = self._classify(d)
        last = int(h[-1]) - 1 if h_end is None else int(h_end)
        hs = [last - halves + 1 + i for i in range(halves)]
        means = []
        for hh in hs:
            idx = np.nonzero((h == hh) & pure)[0]
            if len(idx) == 0:
                return None
            means.append(self._tiles[idx].mean(0))
        diffs = np.stack([(1.0 if hs[i] % 2 == 0 else -1.0) * (means[i] - means[i + 1])
                          for i in range(halves - 1)])
        best = None
        for n in self.scales:
            D = np.stack([cv2.blur(x, (n, n), borderType=cv2.BORDER_REPLICATE) for x in diffs])
            med = np.median(D, axis=0)
            common = float(np.median(med))          # light that reaches the whole picture alike
            sigma = max(self.sigma_floor * 3.0 / n, 1.4826 * float(np.median(np.abs(med - common))))
            mn, mx = D.min(0), D.max(0)
            score = np.where((mn > 0) & (mn >= self.agree * mx), med - common, 0.0)
            j = int(np.argmax(score))
            ty, tx = divmod(j, self.tw)
            peak = float(score[ty, tx])
            z = peak / sigma
            if best is None or z > best["z"]:
                best = {"peak": peak, "z": z, "ty": ty, "tx": tx, "n": n, "sigma": sigma,
                        "flux": peak * n * n * self.tile_px}
        best.update({"hs": hs, "h": h, "pure": pure})
        best["seen"] = bool(best["z"] >= self.k_sigma and best["peak"] * (best["n"] / 3.0) ** 2 >= self.min_levels)
        if with_aux and self._aux is not None:
            # the same on-minus-off in the second colour, at the place the lamp was found
            n = best["n"]
            am = [self._aux[np.nonzero((h == hh) & pure)[0]].mean(0) for hh in hs]
            ad = np.stack([cv2.blur((1.0 if hs[i] % 2 == 0 else -1.0) * (am[i] - am[i + 1]), (n, n),
                                    borderType=cv2.BORDER_REPLICATE) for i in range(halves - 1)])
            amed = np.median(ad, axis=0)
            best["aux"] = max(0.0, float(amed[best["ty"], best["tx"]] - np.median(amed))) * n * n * self.tile_px
        return best

    def _scan(self):
        """The delay at which the rhythm shows best, and the measurement there."""
        cands = np.arange(0.0, self.period - 1e-9, self.step)
        ms = [self._measure(float(d), None, self.find_halves) for d in cands]
        zs = np.array([m["z"] if m else 0.0 for m in ms])
        if not len(zs) or zs.max() <= 0:
            return None, None
        j = int(np.argmax(zs))
        # several neighbouring delays sort the pictures the same way: take the middle of them
        good = zs >= 0.97 * zs[j]
        a = b = j
        n = len(cands)
        while good[(a - 1) % n] and (b - a) < n - 1:
            a -= 1
        while good[(b + 1) % n] and (b - a) < n - 1:
            b += 1
        d = float((cands[j] + self.step * ((a + b) / 2.0 - j)) % self.period)
        return d, ms[j]

    def _locate(self, img, off, ty, tx, n):
        """Where the lamp is in one picture taken while it was on: centre of the
        brightest connected patch of (this picture minus the off pictures)."""
        W, H = self.size
        cx = (tx + 0.5) * W / self.tw
        cy = (ty + 0.5) * H / self.th
        bx = int((n / 2.0 + 1.0) * W / self.tw)
        by = int((n / 2.0 + 1.0) * H / self.th)
        x0, x1 = max(0, int(cx) - bx), min(W, int(cx) + bx)
        y0, y1 = max(0, int(cy) - by), min(H, int(cy) + by)
        D = img[y0:y1, x0:x1].astype(np.float32) - off[y0:y1, x0:x1]
        noise = 1.4826 * float(np.median(np.abs(D - np.median(D))))
        peak = float(D.max())
        if peak < max(6.0, 6.0 * noise):
            return None
        thr = max(0.35 * peak, 4.0 * noise, 4.0)
        mask = (D > thr).astype(np.uint8)
        cnt, lab = cv2.connectedComponents(mask, connectivity=8)
        py, px = np.unravel_index(int(np.argmax(D)), D.shape)
        part = lab == lab[py, px]
        w = np.where(part, D, 0.0).astype(np.float64)
        tot = float(w.sum())
        if tot <= 0:
            return None
        ys, xs = np.mgrid[0:D.shape[0], 0:D.shape[1]]
        return {"u": float((xs * w).sum() / tot) + x0, "v": float((ys * w).sum() / tot) + y0,
                "r": tot, "area": int(part.sum())}

    # ---- the pictures
    def push(self, t, img, tp=None, aux=None):
        """One picture in the lamp's probe colour; `aux` is the same picture in
        a second colour, whose on-minus-off at the lamp is reported with each
        judgement (the light that is fed back)."""
        tp = float(t if tp is None else tp)
        tiles = cv2.resize(img.astype(np.float32), (self.tw, self.th), interpolation=cv2.INTER_AREA)
        atiles = None if aux is None else cv2.resize(aux.astype(np.float32), (self.tw, self.th),
                                                    interpolation=cv2.INTER_AREA)
        self.frames.append((float(t), tp, tiles, img, atiles))
        while self.frames and self.frames[0][0] < t - self.keep:
            self.frames.popleft()
        self._t = np.array([f[0] for f in self.frames])
        self._tiles = np.stack([f[2] for f in self.frames])
        self._aux = None if any(f[4] is None for f in self.frames) else np.stack([f[4] for f in self.frames])
        events = []
        self._since_scan += 1
        if not self.locked:
            if self._since_scan >= 3:
                self._since_scan = 0
                d, m = self._scan()
                if m is None:
                    events.append(("fb", tp, False, 0.0, 0.0, 0.0))
                else:
                    self.last = m
                    strong = m["z"] >= 1.5 * self.k_sigma and m["seen"]
                    # nothing is called seen until the rhythm has been held for a second:
                    # one stretch that happens to fit (a television) is not the lamp
                    events.append(("fb", tp, False, 0.0, m["z"], 0.0))
                    if strong:
                        self.history.append((tp, d))
                    while self.history and self.history[0][0] < tp - 3.0:
                        self.history.popleft()
                    if strong:
                        same = [x for x in self.history if abs(self._circ(x[1], d)) <= 0.012]
                        if len(same) >= 5 and tp - same[0][0] >= 1.0:
                            ang = np.array([x[1] for x in same]) * 2 * math.pi / self.period
                            mean = math.atan2(np.sin(ang).mean(), np.cos(ang).mean()) * self.period / (2 * math.pi)
                            self.locked, self.delay = True, float(mean % self.period)
                            self.done = None
                            self.history.clear()
            return events

        h, pure = self._classify(self.delay)
        complete = int(h[-1]) - 1
        if self.done is None or complete - self.done > 3:
            self.done = complete - 1
        while self.done < complete:
            self.done += 1
            m = self._measure(self.delay, self.done, None, True)
            if m is None:
                continue
            # stay in the middle of the delays that sort the pictures the same way
            if m["seen"] and m["z"] > 3 * self.k_sigma:
                lo = self._measure((self.delay - self.step) % self.period, None)
                hi = self._measure((self.delay + self.step) % self.period, None)
                zl = lo["z"] if lo else 0.0
                zh = hi["z"] if hi else 0.0
                if zl < 0.9 * m["z"] <= zh / 0.999:
                    self.delay = (self.delay + 0.001) % self.period
                elif zh < 0.9 * m["z"] <= zl / 0.999:
                    self.delay = (self.delay - 0.001) % self.period
            self.last = m
            events.append(("fb", tp, m["seen"], m["flux"] if m["seen"] else 0.0, m["z"],
                           m.get("aux", 0.0) if m["seen"] else 0.0))
            if self.done % 2 != 0:              # an off half-period ended: the on one before it has off on both sides
                hon = self.done - 1
                on_idx = np.nonzero((m["h"] == hon) & m["pure"])[0]
                off_idx = np.nonzero(((m["h"] == hon - 1) | (m["h"] == hon + 1)) & m["pure"])[0]
                off = None
                for i in on_idx:
                    det = None
                    if m["seen"] and len(off_idx):
                        if off is None:
                            off = np.mean([self.frames[k][3] for k in off_idx], axis=0, dtype=np.float32)
                        det = self._locate(self.frames[i][3], off, m["ty"], m["tx"], m["n"])
                        if det is not None:
                            det["z"] = m["z"]
                    events.append(("sight", self.frames[i][1], det))

        # now and then, look whether the rhythm shows better at another delay (the lamp page was reloaded)
        if tp - self._last_scan_tp > 1.0:
            self._last_scan_tp = tp
            d, m = self._scan()
            here = self._measure(self.delay, None, self.find_halves)
            if (m is not None and m["seen"] and m["z"] >= 2 * self.k_sigma and abs(self._circ(d, self.delay)) > 0.024
                    and (here is None or here["z"] < 0.5 * m["z"])):
                self._other += 1
                if self._other >= 3:
                    self.delay, self.done, self._other = d, None, 0
                    self.relocks += 1
            else:
                self._other = 0
        return events


class Feedback:
    """How bright the lamp is told to be, from how strongly the camera sees it.

    The lamp shows two lights at once, blinking together:

    - a probe, in blue, always at the same strength. Blue is dim to the eye
      and plain to a camera, so the lamp "always glows a little" (Mann's
      words) and can always be found;
    - the fed-back light, in red and green, at brightness `a`.

    "loop" is Mann's video feedback (his 1975 bulb). What the camera gets of
    the lamp's fed-back light, in its green pictures, sets that light:

        a = floor + green response / critical        (never above full)

    The green response is itself `a` times how well the camera sees that
    place, so the brightness the camera sees raises the brightness. Far from
    the camera, or outside its view, the lamp stays a dim blue; where the
    camera's response per unit of lamp light passes `critical` the loop runs
    away and the lamp goes to full white. For a small lamp that response falls
    with the square of the distance, so there is a distance inside which the
    lamp is full on.

    "graded" has no loop: `a` follows the camera's response to the probe on a
    log scale (full at `critical`, floor at critical / span). "off" keeps the
    lamp at full white.

    Brightness is in the screen's own (encoded) units, 0..1, which a webcam's
    grey levels follow nearly in proportion; the light given off goes roughly
    with its 2.2th power. `a` may change by at most `slew` times per
    judgement, so that the pictures being compared show nearly the same lamp.
    """

    def __init__(self, mode="loop", floor=0.06, critical=1.0e6, probe=0.7, span=30.0, slew=1.25, lag=(0.12, 0.50)):
        self.mode = mode
        self.floor = float(floor)
        self.critical = float(critical)
        self.probe = float(probe)
        self.span = float(span)
        self.slew = float(slew)
        self.lag = lag                          # the stretch a judgement at time t was measured over: t - lag[1] .. t - lag[0]
        self.a = 1.0 if mode == "off" else self.floor
        self.hist = collections.deque(maxlen=600)   # (from when, brightness told)
        self.hist.append((-1e12, self.a))
        self.s = 0.0                            # the camera's response per unit of probe light, last judgement

    def blue(self, a=None):
        """The lamp's blue for a given fed-back brightness: the probe, or more once the lamp is brighter than it."""
        return max(self.probe, self.a if a is None else a)

    def told(self, t0, t1=None):
        """Mean fed-back brightness the lamp had been told over [t0, t1] (or at t0)."""
        h = list(self.hist)
        if t1 is None or t1 <= t0:
            for t, a in reversed(h):
                if t <= t0:
                    return a
            return h[0][1]
        total = 0.0
        for i, (t, a) in enumerate(h):
            end = h[i + 1][0] if i + 1 < len(h) else float("inf")
            lo, hi = max(t, t0), min(end, t1)
            if hi > lo:
                total += a * (hi - lo)
        return total / (t1 - t0)

    def probe_shown(self, t0, t1=None):
        """The lamp's blue in the pictures of that time."""
        return max(0.02, self.blue(self.told(t0, t1)))

    def set(self, t, a):
        a = min(1.0, max(self.floor if self.mode != "off" else 1.0, a))
        if abs(a - self.a) > 1e-6:
            self.a = a
            self.hist.append((t, a))
        return self.a

    def update(self, tp, seen, r_probe, r_loop=0.0):
        """One judgement: the camera's response to the probe and to the fed-back
        light (grey levels x pixels). Returns the brightness to tell the lamp."""
        self.s = r_probe / self.probe_shown(tp - self.lag[1], tp - self.lag[0]) if seen else 0.0
        if self.mode == "off":
            return self.set(tp, 1.0)
        target = self.floor
        if seen and self.mode == "loop":
            target = self.floor + r_loop / self.critical
        elif seen and self.s > 0:
            target = self.floor + (1.0 - self.floor) * min(1.0, max(
                0.0, 1.0 + math.log(self.s / self.critical) / math.log(self.span)))
        return self.set(tp, min(max(target, self.a / self.slew), self.a * self.slew))

    def quiet(self, t):
        """No word from the camera: back to the floor."""
        return self.set(t, self.floor if self.mode != "off" else 1.0)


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


def fit_camera(poses, frames, offset, size, latency, search=(-0.06, 0.40), seed=0, solve_offset=False,
               _second=False, offset_prior=None):
    """Solve the camera under test from the sightings.

    frames: rows (t, seen, r, u, v). Returns (fit dict, None) or (None, reason).
    The delay between the light being somewhere and its frame arriving is
    solved too, as the delay that lets one pinhole camera explain the track.
    With solve_offset, where the light sits on the wand is solved as well
    (within 25 cm of `offset_prior`, the place first given, towards which it
    is held wherever the sightings cannot tell): it shows as the wand turns in
    the hand.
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
    o0 = np.asarray(offset, float)
    o_fit = o0
    scale = [0.1, 0.1, 0.1, 0.2, 0.2, 0.2, f0, W, H, 0.2]

    def resid(par):
        p, _ = project_cam(par, Xo[k])
        return (p - xo[k]).ravel()

    try:
        par = least_squares(resid, par0, loss="soft_l1", f_scale=2.0, x_scale=scale).x
    except Exception:
        par = par0
    if solve_offset:
        _, ok = poses.lights(t - L, offset)
        pw, qw, _ = poses.wand(t - L)
        pw, qw = pw[ok], qw[ok]

        prior = o0 if offset_prior is None else np.asarray(offset_prior, float)

        def resid_o(par):
            p, _ = project_cam(par, pw[k] + quat_rotate(qw[k], par[10:13]))
            return np.r_[(p - xo[k]).ravel(), (par[10:13] - prior) / 0.10]

        try:
            start = np.clip(o0, prior - 0.249, prior + 0.249)
            sol = least_squares(resid_o, np.r_[par, start], loss="soft_l1", f_scale=2.0, x_scale=scale + [0.05] * 3,
                                bounds=(np.r_[np.full(10, -np.inf), prior - 0.25],
                                        np.r_[np.full(10, np.inf), prior + 0.25]))
            before = float(np.sqrt((resid(par) ** 2).mean()))
            after = float(np.sqrt((resid_o(sol.x)[:-3] ** 2).mean()))
            if after < before:
                par, o_fit = sol.x[:10], sol.x[10:13]
                Xo = pw + quat_rotate(qw, o_fit)
        except Exception:
            pass
    p_all, z_all = project_cam(par, Xo)
    e = np.linalg.norm(p_all - xo, axis=1)
    rms_k = float(np.sqrt((e[k] ** 2).mean()))
    inl = (e <= max(3.0 * rms_k, 4.0)) & (z_all > 0)
    if int(inl.sum()) < 40:
        return None, "too few sightings agree with one camera (%d)" % int(inl.sum())
    rms = float(np.sqrt((e[inl] ** 2).mean()))
    if solve_offset and not _second and float(np.abs(o_fit - o0).max()) > 0.01:
        # the delay was searched with the light in the wrong place on the wand: once more from the solved place
        again, _ = fit_camera(poses, frames, tuple(o_fit), size, L, search, seed, True, True,
                              o0 if offset_prior is None else offset_prior)
        if again is not None and again["rms_px"] < rms:
            return again, None
    limit = max(12.0, 0.05 * W)
    if rms > limit:
        return None, ("the sightings do not agree on one camera yet (%.0f px apart): keep the light fixed to "
                      "the wand and sweep farther from the camera" % rms)
    f, cx, cy, k1 = (float(v) for v in par[6:10])
    Rm = Rotation.from_rotvec(par[0:3]).as_matrix()
    Cw = par[3:6]
    far = float(max(1.0, np.quantile(z_all[inl], 0.95)))
    corners = []
    for (u, v) in ((0, 0), (W, 0), (W, H), (0, H)):
        ray = np.array([(u - cx) / f, (v - cy) / f, 1.0])
        corners.append((Cw + Rm.T @ ray * far).tolist())
    return {
        "offset": [float(v) for v in o_fit],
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
    def __init__(self, cell=0.04, offset=(0.0, 0.0, -0.03), latency=0.10, size=(640, 480), solve_offset=True):
        self.cell = float(cell)
        self.solve_offset = bool(solve_offset)
        self.offset = tuple(float(v) for v in offset)
        self.offset0 = self.offset              # the place first given: the solved place is held towards it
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
        """Solve the camera. When the light's place on the wand comes out more
        than half a centimetre from where it was taken to be, that place is
        adopted and every frame is placed again (fit["offset_changed"])."""
        fit, why = fit_camera(self.poses, self.frames, self.offset, self.size, self.latency,
                              solve_offset=self.solve_offset, offset_prior=self.offset0)
        if fit is None:
            self.fit_note = why
            return None
        fit["offset_changed"] = False
        if self.solve_offset and max(abs(a - b) for a, b in zip(fit["offset"], self.offset)) > 0.005:
            self.offset = tuple(fit["offset"])
            self.rebuild()
            fit["offset_changed"] = True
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
        with open(os.path.join(folder, "poses.csv"), "w", newline="") as fh:    # the wand itself, to solve again later
            w = csv.writer(fh)
            w.writerow(["t_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw", "tracked"])
            for tt, p, q, k in zip(self.poses.t, self.poses.p, self.poses.q, self.poses.k):
                w.writerow(["%.4f" % tt] + ["%.4f" % v for v in p] + ["%.5f" % v for v in q] + [int(k)])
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

    def render_lamp(self, X, level, glow=0.0, radius=0.035, t=None, distract=False):
        """Green picture (uint8) with a phone-like lamp at X: a flat disc of
        `radius` metres whose brightness is `level` (0..1: the share of the
        exposure during which it was on). `glow` (0..1) is the "seen" colour
        leaking into the green channel. With `distract`, things that are not
        the lamp move and flicker in the picture (needs the time t)."""
        img = self.bg + self.rng.normal(0, 2.0, self.bg.shape)
        if distract and t is not None:
            img *= 1.0 + 0.01 * math.sin(2 * math.pi * 1.3 * t)           # the room light wavers
            wx = int(320 + 250 * math.sin(0.9 * t))                      # somebody in a light shirt walks about
            img[200:420, max(0, wx - 25):min(self.W, wx + 25)] = 160
            k = int(math.floor(t / 0.08))                                # a television, new brightness 12 times a second
            img[60:130, 500:600] = 40 + (k * 2654435761 % 181)
        p = None if X is None else self.project(X)
        if p is not None:
            u, v, d = p
            rp_true = self.f * radius / d
            rp = max(1.2, rp_true)
            r = int(math.ceil(rp)) + 2
            xa, xb = max(int(u) - r, 0), min(int(u) + r + 1, self.W)
            ya, yb = max(int(v) - r, 0), min(int(v) + r + 1, self.H)
            if xa < xb and ya < yb:
                yy, xx = np.mgrid[ya:yb, xa:xb]
                cov = np.clip(rp + 0.5 - np.hypot(xx - u, yy - v), 0.0, 1.0) * min(1.0, (rp_true / 1.2) ** 2)
                value = 8.0 + 232.0 * level + 18.0 * glow
                img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - cov) + value * cov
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
