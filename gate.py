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

from veil_core import LightDetector, Metaveillograph, SimCamera, quat_rotate, sim_wand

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
    a = ap.parse_args()
    offline("Clean: light where the instrument is told, tracking noise 0.7 mm",
            {"pos": 0.01, "dir": 0.3, "fov": 0.3, "delay": 0.004, "px": 1.0, "glow": 0.99, "grey": 0.01})
    mv, cam = offline(
        "Rough: light 2.4 cm from where it is told, tracking noise 3 mm, clock jitter 4 ms, 4 % false sightings",
        {"pos": 0.08, "dir": 2.0, "fov": 3.0, "delay": 0.02, "px": 8.0, "glow": 0.93, "grey": 0.08},
        pose_noise=0.003, time_jitter=0.004, offset_error=(0.015, -0.012, 0.014), false_rate=0.04)
    if a.save:
        mv.save(a.save, {"sim_truth": cam.truth()})
        print("      wrote", a.save)
    if a.live:
        asyncio.run(live(a.port, a.shot))
    print("\n%d of %d checks passed" % (sum(results), len(results)))
    sys.exit(0 if all(results) else 1)
