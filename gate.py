"""Checks the metaveillograph against a made-up camera whose answer is known.

    python gate.py            the instrument alone, made-up time (a few seconds)
    python gate.py --live     also the server, a wand over the socket, and the page

Nothing here touches a real camera or the headset.
"""
import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

from veil_core import ClockMap, Feedback, LightDetector, LockIn, Metaveillograph, SimCamera, quat_rotate, sim_wand

HERE = os.path.dirname(os.path.abspath(__file__))
results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print("%s  %-46s %s" % ("PASS" if ok else "FAIL", name, detail))


def offline(label, lim, seconds=150.0, pose_hz=72.0, cam_fps=30.0, pose_noise=0.0007,
            time_jitter=0.0008, offset_error=(0.0, 0.0, 0.0), false_rate=0.0):
    """One made-up session. `lim` = allowed error: position m, direction deg,
    field of view deg, delay s, fit px, frame agreement, cell fractions."""
    print("\n" + label)
    rng = np.random.default_rng(7)
    cam = SimCamera()
    mv = Metaveillograph(cell=0.04, latency=0.10, size=(cam.W, cam.H))
    det = LightDetector()
    # where the light really sits on the controller; the instrument is told mv.offset
    offset = np.array(mv.offset) + np.array(offset_error)

    def light_true(t):
        p, q = sim_wand(t)
        return p + quat_rotate(q, offset)

    # the scene without the light, so the detector learns it
    for _ in range(det.learn_frames):
        det.step(cam.render(None))

    events = []
    t = 0.0
    while t < seconds:                      # poses reach the PC 6 ms after they were true
        events.append((t + 0.006, "pose", t))
        t += 1.0 / pose_hz
    t = 0.5
    while t < seconds - 0.5:                # frames arrive `latency` after the light was there
        events.append((t, "frame", t))
        t += 1.0 / cam_fps
    events.sort()

    truth = {}
    lost = -1.0
    false_frames = set()
    for _, kind, tt in events:
        if kind == "pose":
            p, q = sim_wand(tt)
            if rng.random() < 0.002:
                lost = tt + rng.uniform(0.1, 0.5)
            mv.add_pose(tt + rng.normal(0, time_jitter), p + rng.normal(0, pose_noise, 3), q,
                        tracked=tt > lost)
        else:
            X = light_true(tt - cam.latency)
            d = det.step(cam.render(X))
            if rng.random() < false_rate:   # a reflection outshines the light, somewhere else
                d = {"u": float(rng.uniform(0, cam.W)), "v": float(rng.uniform(0, cam.H)),
                     "r": float(rng.uniform(500, 5000)), "area": 9}
                false_frames.add(len(mv.frames))
            p = cam.project(X)
            edge = None
            if p is not None:
                edge = min(p[0], p[1], cam.W - 1 - p[0], cam.H - 1 - p[1])
                x0, y0, x1, y1 = cam.window
                in_window = x0 - 6 <= p[0] <= x1 + 6 and y0 - 6 <= p[1] <= y1 + 6
            else:
                in_window = False
            truth[len(mv.frames)] = (p is not None and edge >= 0, edge, in_window, X)
            mv.add_frame(tt, d)
        mv.flush(tt)

    fit = mv.refit()
    check("camera solved", fit is not None, mv.fit_note)
    if fit is None:
        return mv, cam
    if abs(fit["latency_s"] - mv.latency) > 0.006:
        mv.latency = fit["latency_s"]
        mv.rebuild()

    dC = float(np.linalg.norm(np.array(fit["C"]) - cam.C))
    check("camera position", dC < lim["pos"], "%.2f cm from the true place" % (dC * 100))
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(fit["forward"], cam.R[2]))))))
    check("camera direction", ang < lim["dir"], "%.3f deg from the true direction" % ang)
    dfov = fit["hfov_deg"] - cam.hfov_deg
    check("field of view", abs(dfov) < lim["fov"], "%.3f deg wide, true %.1f" % (fit["hfov_deg"], cam.hfov_deg))
    dL = fit["latency_s"] - cam.latency
    check("delay", fit["latency_solved"] and abs(dL) < lim["delay"],
          "%.1f ms, true %.0f ms" % (fit["latency_s"] * 1000, cam.latency * 1000))
    check("fit error", fit["rms_px"] < lim["px"], "%.2f px, %.0f %% of %d sightings agree" % (
        fit["rms_px"], 100 * fit["inlier_frac"], fit["n"]))
    dO = float(np.linalg.norm(np.array(fit["offset"]) - offset))
    check("the light's place on the wand", dO < lim["off"], "%.2f cm from the true place (it was told %.2f cm off)" % (
        dO * 100, float(np.linalg.norm(offset_error)) * 100))

    agree = n = skipped = 0
    for i, (seen_true, edge, in_window, _) in truth.items():
        if in_window or i in false_frames or (edge is not None and abs(edge) < 4):
            skipped += 1
            continue
        n += 1
        agree += int((mv.frames[i][1] > 0.5) == seen_true)
    check("seen / not seen, frame by frame", agree / n > 0.985,
          "%.2f %% of %d frames (%d left out: picture's edge, bright window, made-up reflections)" % (
              100.0 * agree / n, n, skipped))

    half = mv.cell * math.sqrt(3) / 2
    good = bad = 0
    out_good = out_bad = 0
    for key, c in mv.cells.items():
        centre = (np.array(key) + 0.5) * mv.cell
        p = cam.project(centre)
        margin = cam.f * half / p[2] if p is not None else 0.0
        inside = p is not None and -margin <= p[0] <= cam.W - 1 + margin and -margin <= p[1] <= cam.H - 1 + margin
        strictly = p is not None and margin <= p[0] <= cam.W - 1 - margin and margin <= p[1] <= cam.H - 1 - margin
        if c[0] > c[1]:
            good += int(inside)
            bad += int(not inside)
        elif strictly:
            x0, y0, x1, y1 = cam.window
            if not (x0 - 8 <= p[0] <= x1 + 8 and y0 - 8 <= p[1] <= y1 + 8):
                out_bad += 1
        else:
            out_good += 1
    check("glowing cells lie in the true view", good / max(1, good + bad) > lim["glow"],
          "%d of %d" % (good, good + bad))
    check("grey cells lie outside it", out_bad / max(1, out_good + out_bad) < lim["grey"],
          "%d of %d grey cells are well inside the true view" % (out_bad, out_good + out_bad))
    c = mv.counts()
    print("      %d frames, %d sightings, %d cells (%d glowing, %d grey), %d poses" % (
        c["frames"], c["sightings"], c["cells"], c["cells_seen"], c["cells_unseen"], c["poses"]))
    return mv, cam


def lamp_offline(label, lim, seconds=110.0, speed=0.25, distract=True, lamp=True, cam_fps=31.2, seed=11,
                 feedback="loop", critical=1.5e5, gone_after=None, solve=True):
    """One made-up session with a blinking phone as the lamp, found by its rhythm.

    The phone has its own clock, shows a new picture 60 times a second, 30 ms
    late; the camera exposes for 16 ms and its pictures arrive 70 ms later,
    with jitter and a few dropped; the phone's word reaches the PC over a
    network of uneven delay. What the instrument is told is only the pictures,
    the phone's ticks and the wand's poses."""
    print("\n" + label)
    rng = np.random.default_rng(seed)
    cam = SimCamera(latency=0.070)
    half = round(3.0 / cam_fps, 3)
    mv = Metaveillograph(cell=0.04, latency=0.10, size=(cam.W, cam.H), offset=(0.0, 0.0, 0.0))
    lock = LockIn(half, size=(cam.W, cam.H))
    fbk = Feedback(feedback, 0.06, critical)        # the camera's response sets the lamp's brightness
    clock = ClockMap()
    LAMP_CLOCK, T60, PH60, LD, E, RADIUS = 4321.0, 1 / 60.0, 0.0041, 0.030, 0.016, 0.035

    def lamp_on(tau):                       # what the phone's screen shows at true time tau
        raf = math.floor((tau - LD - PH60) / T60) * T60 + PH60
        return int(math.floor((raf + LAMP_CLOCK) / half)) % 2 == 0

    told = [(-1.0, fbk.a, False)]           # (from when the screen shows it, brightness, white or green)

    def told_at(tau):
        for t0, a_, s_ in reversed(told):
            if t0 <= tau:
                return a_, s_
        return told[0][1], told[0][2]

    bright = []                             # (distance from the camera, steadily in view, the lamp's brightness)

    def light_true(t):
        return sim_wand(speed * t)[0]

    def inside(t):
        """(how far the lamp's centre is inside the picture, the lamp's radius), px; None behind the camera."""
        p = cam.project(light_true(t))
        if p is None:
            return None
        return min(p[0], p[1], cam.W - 1 - p[0], cam.H - 1 - p[1]), cam.f * RADIUS / p[2]

    events = []
    t = 0.0
    while t < seconds:
        events.append((t + 0.006, 0, "pose", t))
        t += 1.0 / 72.0
    t = 0.05
    while t < seconds:
        events.append((t + 0.002 + rng.exponential(0.004), 1, "tick", t))
        t += 0.1
    te = 0.5
    while te < seconds - 0.5:
        if rng.random() > 0.02:             # 2 % of the pictures never arrive
            events.append((te + E / 2 + cam.latency + abs(rng.normal(0, 0.002)), 2, "frame", te))
        te += 1.0 / cam_fps + rng.normal(0, 0.0015)
    events.sort()

    truth = {}                              # arrival time of a picture -> (steadily inside, steadily outside, X, pixel)
    fb = []                                 # (time, lamp told "seen", truly inside, truly outside)
    first_inside = locked_at = None
    for ta, _, kind, tt in events:
        if kind == "pose":
            p, q = sim_wand(speed * tt)
            mv.add_pose(tt + rng.normal(0, 0.0008), p + rng.normal(0, 0.0007, 3), q)
        elif kind == "tick":
            clock.update(tt + LAMP_CLOCK, ta)
        elif clock.offset is not None:
            gone = gone_after is not None and tt >= gone_after      # the phone was put in a pocket
            X = light_true(tt) if lamp and not gone else None
            a_now, _ = told_at(tt)
            on = float(np.mean([lamp_on(tt + s) for s in np.linspace(-E / 2, E / 2, 8)]))
            blue = max(fbk.probe, a_now)            # the probe; the camera's blue pictures
            img = cam.render_lamp(X, on * blue, 0.0, RADIUS, t=tt, distract=distract)
            # the fed-back light; a little of the blue shows in the camera's green too
            img2 = cam.render_lamp(X, on * (a_now + 0.08 * blue), 0.0, RADIUS, t=tt, distract=distract)
            edges = [inside(tt - s) for s in (0.0, 0.15, 0.3, 0.45, 0.6)] if lamp else [None]
            steady_in = not gone and all(e is not None and e[0] - e[1] > 3 for e in edges)
            steady_out = all(e is None or e[0] + e[1] < -3 for e in edges)
            if gone_after is not None and tt >= gone_after - 0.7:
                steady_out = tt >= gone_after + 0.7
            if steady_in and first_inside is None:
                first_inside = ta
            pr = cam.project(X) if X is not None else None
            truth[round(ta, 6)] = (steady_in, steady_out, pr)
            if X is not None:
                bright.append((float(np.linalg.norm(X - cam.C)), steady_in, a_now, ta))
            for ev in lock.push(ta - clock.offset, img, ta, aux=img2):
                if ev[0] == "fb":
                    fb.append((ta, ev[2], steady_in, steady_out))
                    told.append((ta + 0.012 + LD, fbk.update(ta, ev[2], ev[3], ev[5]), bool(ev[2])))
                else:
                    det = ev[2]
                    if det:
                        det = dict(det, r=det["r"] / fbk.probe_shown(ev[1] - 0.12))
                    mv.add_frame(ev[1], det)
            if lock.locked and locked_at is None:
                locked_at = ta
        mv.flush(ta)

    sights = [(f, truth.get(round(f[0], 6))) for f in mv.frames]
    if not lamp:
        n_fb = sum(1 for x in fb if x[1])
        n_s = sum(1 for f, _ in sights if f[1] > 0.5)
        check("no lamp in the room: nothing is called seen", n_fb <= lim["false_fb"] and n_s == 0,
              "%d of %d judgements said seen, %d sightings (somebody walking, a television, wavering light)" % (
                  n_fb, len(fb), n_s))
        return mv, cam, lock

    check("the rhythm is found", lock.locked and locked_at is not None and first_inside is not None
          and locked_at - first_inside < lim["lock_s"],
          "%.1f s after the lamp first sat in the view" % ((locked_at or 1e9) - (first_inside or 0)))
    d_true = LD + T60 / 2 + E / 2 + cam.latency + 0.0016 - 0.002
    d_err = abs(lock._circ(lock.delay, d_true)) if lock.locked else 9.0
    check("delay of the rhythm", d_err < lim["phase"], "%.0f ms found, %.0f ms made up" % (
        (lock.delay or 0) * 1000, d_true * 1000))
    a_in = [f[1] > 0.5 for f, tr in sights if tr and tr[0]]
    a_out = [f[1] < 0.5 for f, tr in sights if tr and tr[1]]
    left = sum(1 for f, tr in sights if not tr or not (tr[0] or tr[1]))
    check("seen while steadily in the view", np.mean(a_in) > lim["in"], "%.2f %% of %d pictures" % (
        100 * np.mean(a_in), len(a_in)))
    check("not seen while steadily outside it", np.mean(a_out) > lim["out"],
          "%.2f %% of %d pictures (%d near the edge left out)" % (100 * np.mean(a_out), len(a_out), left))
    err = [math.hypot(f[3] - tr[2][0], f[4] - tr[2][1]) for f, tr in sights
           if f[1] > 0.5 and tr and tr[0] and tr[2] is not None]
    check("the lamp's place in the picture", np.median(err) < lim["pix"],
          "median %.2f px, 95 %% within %.1f px" % (np.median(err), np.quantile(err, 0.95)))
    t_lock = locked_at or 0.0
    told_in = [s for (ta, s, i, o) in fb if i and ta > t_lock + 0.6]
    told_out = [not s for (ta, s, i, o) in fb if o and ta > t_lock + 0.6]
    check("the lamp is told 'seen' inside the view", np.mean(told_in) > lim["fb_in"], "%.2f %% of %d" % (
        100 * np.mean(told_in), len(told_in)))
    check("the lamp is told 'not seen' outside it", np.mean(told_out) > lim["fb_out"], "%.2f %% of %d" % (
        100 * np.mean(told_out), len(told_out)))

    # the lamp's brightness against its distance, once the rhythm had been found
    B = np.array([(d_, a_) for d_, in_, a_, t_ in bright if in_ and t_ > t_lock + 1.5]).reshape(-1, 2)
    if gone_after is not None:
        pass                                # too short a stay to say anything about brightness
    elif feedback == "loop" and len(B):
        d_crit = math.sqrt(4.61e5 / critical)       # this made-up lamp gives 4.61e5 / d^2 per unit of its light
        near, far = B[B[:, 0] < 0.85 * d_crit, 1], B[B[:, 0] > 1.6 * d_crit, 1]
        check("fed back: the lamp runs up to full near the camera", len(near) > 20 and np.median(near) > 0.9,
              "median brightness %.2f in %d pictures nearer than %.2f m" % (
                  np.median(near) if len(near) else 0, len(near), 0.85 * d_crit))
        check("and stays dim far from it", len(far) > 20 and np.median(far) < 0.2,
              "median brightness %.2f in %d pictures farther than %.2f m (floor %.2f)" % (
                  np.median(far) if len(far) else 0, len(far), 1.6 * d_crit, fbk.floor))
    elif feedback == "graded" and len(B):
        bands = [B[B[:, 0] < 1.8, 1], B[(B[:, 0] >= 1.8) & (B[:, 0] < 2.6), 1], B[B[:, 0] >= 2.6, 1]]
        med = [float(np.median(x)) if len(x) else -1.0 for x in bands]
        check("graded: the nearer, the brighter", min(len(x) for x in bands) > 20 and med[0] > med[1] > med[2]
              and med[0] > 1.5 * med[2],
              "median brightness %.2f nearer than 1.8 m, %.2f to 2.6 m, %.2f beyond (%d, %d, %d pictures)" % (
                  med[0], med[1], med[2], len(bands[0]), len(bands[1]), len(bands[2])))

    fit = mv.refit() if solve else None     # 25 s of slow sweeping is too little to solve a camera from
    if solve:
        check("camera solved from the blinking lamp", fit is not None, mv.fit_note)
    if fit is not None:
        dC = float(np.linalg.norm(np.array(fit["C"]) - cam.C))
        check("camera position (lamp)", dC < lim["pos"], "%.2f cm from the true place" % (dC * 100))
        check("field of view (lamp)", abs(fit["hfov_deg"] - cam.hfov_deg) < lim["fov"],
              "%.2f deg wide, true %.1f" % (fit["hfov_deg"], cam.hfov_deg))
        true_delay = E / 2 + cam.latency
        check("delay (lamp)", abs(fit["latency_s"] - true_delay) < lim["delay"],
              "%.0f ms, true %.0f ms" % (fit["latency_s"] * 1000, true_delay * 1000))
    c = mv.counts()
    print("      %d pictures judged, %d sightings, %d cells (%d glowing, %d grey); re-locks %d" % (
        c["frames"], c["sightings"], c["cells"], c["cells_seen"], c["cells_unseen"], lock.relocks))
    return mv, cam, lock


async def live(port, shot):
    import aiohttp
    py = sys.executable
    proc = subprocess.Popen([py, os.path.join(HERE, "metaveil.py"), "--camera", "sim",
                             "--port", str(port), "--no-save", "--refit-every", "3"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = "http://127.0.0.1:%d" % port
    try:
        async with aiohttp.ClientSession() as s:
            for _ in range(60):
                try:
                    async with s.get(base + "/state") as r:
                        if r.status == 200:
                            break
                except aiohttp.ClientError:
                    pass
                await asyncio.sleep(0.25)
            else:
                check("server starts", False, "no answer on %s" % base)
                return
            check("server starts", True, base)
            async with s.get(base + "/") as r:
                page = await r.text()
            check("page is served", r.status == 200 and "Metaveillograph" in page, "%d bytes" % len(page))

            got = {"cells": 0, "now": 0, "fit": 0}
            async with s.ws_connect(base + "/ws") as ws:
                await ws.send_json({"type": "hello", "role": "wand"})

                async def reader():
                    async for m in ws:
                        if m.type != aiohttp.WSMsgType.TEXT:
                            continue
                        d = json.loads(m.data)
                        if d["type"] == "cells":
                            got["cells"] += len(d["c"])
                        elif d["type"] == "now":
                            got["now"] += 1
                        elif d["type"] == "fit" and d.get("fit"):
                            got["fit"] += 1
                rd = asyncio.ensure_future(reader())

                page_task = asyncio.ensure_future(view_page(base, shot))
                t0 = time.perf_counter()
                seconds = 34.0
                n = 0
                while True:
                    t = time.perf_counter() - t0
                    if t > seconds:
                        break
                    p, q = sim_wand(t * 2.2)            # a brisk sweep
                    # the headset's clock is not the PC's: 5,000 s apart here
                    await ws.send_json({"type": "pose", "t": (t + 5000.0) * 1000.0,
                                        "p": [round(float(v), 4) for v in p],
                                        "q": [round(float(v), 5) for v in q], "k": 1, "c": "c"})
                    n += 1
                    await asyncio.sleep(max(0.0, t0 + n / 72.0 - time.perf_counter()))
                async with s.get(base + "/state") as r:
                    st = await r.json()
                page_result = await page_task
                rd.cancel()

            check("cells reach a client", got["cells"] > 200, "%d cell updates" % got["cells"])
            check("frame-by-frame signal reaches a client", got["now"] > 300, "%d" % got["now"])
            fit, tr = st.get("fit"), st.get("sim_truth")
            check("camera solved through the socket", bool(fit), st.get("fit_note", ""))
            if fit:
                dC = float(np.linalg.norm(np.array(fit["C"]) - np.array(tr["C"])))
                check("camera position (live)", dC < 0.06, "%.1f cm" % (dC * 100))
                check("field of view (live)", abs(fit["hfov_deg"] - tr["hfov_deg"]) < 2.5,
                      "%.2f deg, true %.1f" % (fit["hfov_deg"], tr["hfov_deg"]))
                check("delay (live)", abs(fit["latency_s"] - tr["latency_s"]) < 0.03,
                      "%.0f ms solved, %.0f ms made up, plus the socket's own" % (
                          fit["latency_s"] * 1000, tr["latency_s"] * 1000))
            if page_result is None:
                print("SKIP  the page in a browser                          Playwright or Chrome not available")
            else:
                names = ["the page draws the veillogram", "headset code with a stand-in controller"]
                for name, (ok, detail) in zip(names, page_result):
                    check(name, ok, detail)
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except Exception:
            proc.kill()


def long_exposure_check():
    """A made-up film of a lamp crossing a dark room: green on the left half, white on the right."""
    import tempfile

    import cv2

    from longexp import long_exposure
    print("\nLong exposure out of a film")
    folder = tempfile.mkdtemp(prefix="metaveil_")
    path = os.path.join(folder, "film.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    rng = np.random.default_rng(3)
    for k in range(90):
        frame = rng.integers(8, 22, (240, 320, 3), dtype=np.uint8)
        x = 20 + 3 * k
        if k % 6 < 3:                                   # the lamp blinks
            cv2.circle(frame, (x, 120), 6, (0, 255, 0) if x < 160 else (255, 255, 255), -1)
        out.write(frame)
    out.release()
    img, n = long_exposure(path)
    left, right = img[114:127, 30:140].reshape(-1, 3), img[114:127, 180:280].reshape(-1, 3)
    lit_l, lit_r = left[left[:, 1] > 150], right[right[:, 1] > 150]
    dark = img[20:60, :, :].mean()
    ok = (n == 90 and len(lit_l) > 200 and len(lit_r) > 200 and lit_l[:, 2].mean() < 90 and lit_l[:, 0].mean() < 90
          and lit_r[:, 2].mean() > 170 and lit_r[:, 0].mean() > 170 and dark < 40)
    check("the trail is kept, in its colours", ok,
          "%d pictures; left trail red %.0f (green lamp), right trail red %.0f (white lamp), room %.0f" % (
              n, lit_l[:, 2].mean() if len(lit_l) else -1, lit_r[:, 2].mean() if len(lit_r) else -1, dark))
    try:
        os.remove(path)
        os.rmdir(folder)
    except OSError:
        pass


async def live_lamp(port):
    """The server with a made-up camera, the real lamp page in a browser, a wand over the socket."""
    import aiohttp
    print("\nLive: the lamp page in a browser, found by its rhythm (made-up camera, a walker and a television in view)")
    try:
        from playwright.async_api import async_playwright
    except Exception:
        print("SKIP  the lamp page in a browser                     Playwright not available")
        return
    proc = subprocess.Popen([sys.executable, os.path.join(HERE, "metaveil.py"), "--camera", "sim", "--lamp", "page",
                             "--local", "--distract", "--port", str(port), "--no-save", "--refit-every", "3",
                             "--critical", "1.5e5"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = "http://127.0.0.1:%d" % port
    cam = SimCamera(latency=0.07)
    offset = np.array([0.0, 0.0, -0.03])
    try:
        async with aiohttp.ClientSession() as s:
            for _ in range(60):
                try:
                    async with s.get(base + "/state") as r:
                        if r.status == 200:
                            break
                except aiohttp.ClientError:
                    pass
                await asyncio.sleep(0.25)
            else:
                check("server starts (lamp)", False, "no answer on %s" % base)
                return
            async with async_playwright() as pw:
                br = await pw.chromium.launch(channel="chrome")
                pg = await br.new_page(viewport={"width": 390, "height": 800})
                errors = []
                pg.on("pageerror", lambda e: errors.append(str(e)))
                await pg.goto(base + "/lamp?auto=1")
                async with s.ws_connect(base + "/ws") as ws:
                    async def reader():
                        async for _ in ws:
                            pass
                    rd = asyncio.ensure_future(reader())
                    t0 = time.perf_counter()
                    seconds, n, samples, hist = 50.0, 0, [], []
                    next_sample = 2.0
                    locked_after = None
                    while True:
                        t = time.perf_counter() - t0
                        if t > seconds:
                            break
                        p, q = sim_wand(t * 0.35)
                        await ws.send_json({"type": "pose", "t": (t + 7000.0) * 1000.0,
                                            "p": [round(float(v), 4) for v in p],
                                            "q": [round(float(v), 5) for v in q], "k": 1, "c": "c"})
                        pr = cam.project(p + quat_rotate(q, offset))
                        m = 5 + cam.f * 0.035 / pr[2] if pr is not None else 0.0     # the lamp's own radius, px
                        hist.append((t, pr is not None and m < pr[0] < cam.W - m and m < pr[1] < cam.H - m,
                                     pr is None or pr[0] < -m or pr[0] > cam.W + m or pr[1] < -m or pr[1] > cam.H + m))
                        n += 1
                        if t >= next_sample:
                            next_sample += 0.25
                            st = await pg.evaluate("({seen: __lamp.seen, flips: __lamp.flips, hz: __lamp.hz, a: __lamp.a, "
                                                   "ws: __lamp.ws, half: __lamp.halfMs, t: performance.now(), "
                                                   "colour: getComputedStyle(document.getElementById('lamp')).backgroundColor})")
                            st["d"] = float(np.linalg.norm(p + quat_rotate(q, offset) - cam.C))
                            recent = [h for h in hist if t - 1.0 <= h[0] <= t - 0.3]
                            st["in"] = bool(recent) and all(h[1] for h in recent)
                            st["out"] = bool(recent) and all(h[2] for h in recent)
                            st["at"] = t
                            samples.append(st)
                            if locked_after is None:
                                async with s.get(base + "/state") as r:
                                    if (await r.json())["lamp_state"]["locked"]:
                                        locked_after = t
                        await asyncio.sleep(max(0.0, t0 + n / 72.0 - time.perf_counter()))
                    async with s.get(base + "/state") as r:
                        state = await r.json()
                    rd.cancel()
                await br.close()

            a, b = samples[0], samples[-1]
            rate = (b["flips"] - a["flips"]) / ((b["t"] - a["t"]) / 1000.0)
            want = 1000.0 / b["half"]
            check("the lamp page blinks in the rhythm it was given", abs(rate - want) < 0.1 * want and b["hz"] >= 50
                  and b["ws"] == "open" and not errors,
                  "%.2f changes a second, wanted %.2f; screen %d Hz; page errors: %s" % (
                      rate, want, b["hz"], errors[:2] or "none"))
            ls = state["lamp_state"]
            check("the rhythm is found (live)", ls["locked"] and locked_after is not None and locked_after < 12.0,
                  "after %s s; delay %s ms; re-locks %d" % (
                      "%.1f" % locked_after if locked_after else "never", ls["delay_ms"], ls["relocks"]))
            later = [x for x in samples if locked_after is not None and x["at"] > locked_after + 1.0]
            ins = [x["seen"] for x in later if x["in"]]
            outs = [not x["seen"] for x in later if x["out"]]
            check("the page is told 'seen' in the view", len(ins) > 10 and np.mean(ins) > 0.9,
                  "%.0f %% of %d looks at the page" % (100 * np.mean(ins) if ins else 0, len(ins)))
            check("and 'not seen' outside it", len(outs) > 3 and np.mean(outs) > 0.9,
                  "%.0f %% of %d looks at the page" % (100 * np.mean(outs) if outs else 0, len(outs)))
            near = [x["a"] for x in later if x["in"] and x["d"] < 1.6]
            far = [x["a"] for x in later if x["in"] and x["d"] > 2.8]
            check("the page is brighter near the camera than far from it",
                  len(near) > 3 and len(far) > 3 and np.median(near) > 2 * np.median(far),
                  "median brightness %.2f nearer than 1.6 m (%d looks), %.2f beyond 2.8 m (%d looks); colours seen: %s" % (
                      np.median(near) if near else 0, len(near), np.median(far) if far else 0, len(far),
                      sorted(set(x["colour"] for x in later))[:4]))
            fit, tr = state.get("fit"), state.get("sim_truth")
            check("camera solved from the page's blinking", bool(fit), state.get("fit_note", ""))
            if fit:
                dC = float(np.linalg.norm(np.array(fit["C"]) - np.array(tr["C"])))
                check("camera position (live, lamp)", dC < 0.06, "%.1f cm" % (dC * 100))
                check("field of view (live, lamp)", abs(fit["hfov_deg"] - tr["hfov_deg"]) < 2.5,
                      "%.2f deg, true %.1f" % (fit["hfov_deg"], tr["hfov_deg"]))
            c = state["counts"]
            print("      %d pictures judged, %d sightings, %d cells (%d glowing, %d grey)" % (
                c["frames"], c["sightings"], c["cells"], c["cells_seen"], c["cells_unseen"]))
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except Exception:
            proc.kill()


async def view_page(base, shot):
    try:
        from playwright.async_api import async_playwright
    except Exception:
        return None
    try:
        async with async_playwright() as pw:
            br = await pw.chromium.launch(channel="chrome", args=[
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                "--ignore-gpu-blocklist"])
            pg = await br.new_page(viewport={"width": 1280, "height": 800})
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            await pg.goto(base + "/")
            state = {}
            for _ in range(120):
                await asyncio.sleep(0.25)
                state = await pg.evaluate("window.__mv ? JSON.parse(JSON.stringify(window.__mv)) : {}")
                if state.get("seen", 0) > 60 and state.get("fit"):
                    break
            await asyncio.sleep(0.5)
            if shot:
                await pg.screenshot(path=shot)
            ok = state.get("seen", 0) > 60 and state.get("unseen", 0) > 20 and bool(state.get("fit")) and not errors
            detail = "%d glowing, %d grey, fit drawn: %s, page errors: %s" % (
                state.get("seen", 0), state.get("unseen", 0), bool(state.get("fit")), errors[:2] or "none")

            # the headset code path, driven by a stand-in controller (no socket, no headset)
            await pg.close()
            pg2 = await br.new_page(viewport={"width": 800, "height": 600})
            errors2 = []
            pg2.on("pageerror", lambda e: errors2.append(str(e)))
            await pg2.goto(base + "/?nosocket=1")
            for _ in range(40):
                if await pg2.evaluate("typeof (window.__mv && window.__mv.xrTick) === 'function'"):
                    break
                await asyncio.sleep(0.25)
            mock = await pg2.evaluate(MOCK_JS)
            await br.close()
            sent = mock["sent"]
            poses = [m for m in sent if m["type"] == "pose"]
            cmds = [m["cmd"] for m in sent if m["type"] == "cmd"]
            want = [0.1, 1.2, -0.5 - 0.03]          # the light sits 3 cm in front of the pointing origin
            at = mock["look"]["lampAt"]
            ok2 = (len(poses) == mock["ticks"] and cmds == ["save", "clear"] and mock["look"]["lamp"]
                   and mock["look"]["panel"] and max(abs(a - b) for a, b in zip(at, want)) < 1e-4
                   and any("h" in m for m in poses) and poses[-1]["k"] == 0 and not errors2)
            detail2 = "%d poses in %d frames, commands %s, lamp at %s, panel shown %s, errors: %s" % (
                len(poses), mock["ticks"], cmds, [round(v, 3) for v in at], mock["look"]["panel"],
                errors2[:2] or "none")
            return [(ok, detail), (ok2, detail2)]
    except Exception as e:
        return [(False, "browser check could not run: %s" % str(e)[:160])]


# A stand-in for the headset: a right controller that is the wand (B pressed
# once, A held for more than a second), a left controller for the panel.
MOCK_JS = """
async () => {
  const mv = window.__mv;
  mv.capture = true;
  const pose = (x, y, z, emulated) => ({ emulatedPosition: !!emulated,
    transform: { position: { x, y, z }, orientation: { x: 0, y: 0, z: 0, w: 1 } } });
  const btn = () => ({ pressed: false });
  const pad = { buttons: [btn(), btn(), btn(), btn(), btn(), btn()],
                hapticActuators: [{ pulse: async () => true }] };
  const right = { handedness: 'right', targetRaySpace: { id: 'ray' }, gamepad: pad };
  const left = { handedness: 'left', gripSpace: { id: 'grip' } };
  const session = { inputSources: [right, left] };
  let emulated = false;
  const frame = {
    getPose: (space) => space.id === 'ray' ? pose(0.1, 1.2, -0.5, emulated) : pose(-0.2, 1.0, -0.3),
    getViewerPose: () => pose(0, 1.6, 0),
  };
  let ticks = 0;
  const tick = () => { mv.xrTick(frame, session, {}); ticks++; };
  for (let i = 0; i < 9; i++) tick();
  const look = mv.look();
  pad.buttons[5].pressed = true; tick(); pad.buttons[5].pressed = false; tick();
  pad.buttons[4].pressed = true; tick();
  await new Promise(r => setTimeout(r, 1100));
  tick(); tick();
  pad.buttons[4].pressed = false;
  emulated = true; tick();
  return { sent: mv.sent, ticks, look };
}
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--port", type=int, default=8197)
    ap.add_argument("--shot", default="")
    ap.add_argument("--save", default="", help="folder to write the offline run's files into")
    ap.add_argument("--only", default="", help="'lamp': only the blinking-lamp checks")
    a = ap.parse_args()
    if a.only != "lamp":
        offline("Clean: light where the instrument is told, tracking noise 0.7 mm",
                {"pos": 0.01, "dir": 0.3, "fov": 0.3, "delay": 0.004, "px": 1.0, "glow": 0.99, "grey": 0.01,
                 "off": 0.005})
        mv, cam = offline(
            "Rough: light 2.4 cm from where it is told, tracking noise 3 mm, clock jitter 4 ms, 4 % false sightings",
            {"pos": 0.08, "dir": 2.0, "fov": 3.0, "delay": 0.02, "px": 8.0, "glow": 0.93, "grey": 0.08, "off": 0.012},
            pose_noise=0.003, time_jitter=0.004, offset_error=(0.015, -0.012, 0.014), false_rate=0.04)
        if a.save:
            mv.save(a.save, {"sim_truth": cam.truth()})
            print("      wrote", a.save)
    LAMP = {"lock_s": 2.5, "phase": 0.015, "in": 0.96, "out": 0.99, "pix": 2.0, "fb_in": 0.95, "fb_out": 0.98,
            "pos": 0.03, "fov": 1.0, "delay": 0.012, "false_fb": 2}
    lamp_offline("Blinking phone lamp, found by its rhythm; somebody walking, a television, wavering light", LAMP)
    lamp_offline("The same, and the phone is put away after 25 s (three minutes of television and walking)",
                 dict(LAMP, out=0.98), seconds=205.0, gone_after=25.0, seed=12, solve=False)
    lamp_offline("The same room with no lamp in it", LAMP, seconds=90.0, lamp=False)
    lamp_offline("Brightness set by the response on a log scale instead of by the loop", LAMP, seconds=70.0,
                 feedback="graded", critical=4.0e5, seed=13)
    long_exposure_check()
    if a.live:
        if a.only != "lamp":
            asyncio.run(live(a.port, a.shot))
        asyncio.run(live_lamp(a.port + 1))
    print("\n%d of %d checks passed" % (sum(results), len(results)))
    sys.exit(0 if all(results) else 1)
