"""Quest metaveillograph, PC side.

Serves the headset page, takes the wand's poses from it, watches the camera
under test for the probe light, and sends back where the camera saw it.

    python metaveil.py --camera sim             a made-up camera (no light needed)
    python metaveil.py --camera 0               the laptop's webcam, a phone as the blinking lamp
    python metaveil.py --camera 0 --lamp none   the webcam and a plain steady light
    python metaveil.py --camera rtsp://...      any stream OpenCV can open

The lamp (after Mann's wand that brightens where a camera sees it): open
/lamp on a phone. Its screen blinks green in a known rhythm; the PC looks for
that rhythm in the camera's pictures and tells the phone, which turns white
and magenta while the camera sees it.

Headset: USB or Wi-Fi adb, `adb reverse tcp:8097 tcp:8097`, then open
http://localhost:8097/ in the Quest Browser. No picture from the camera is
stored or sent anywhere unless --photo is given: only whether and where the
light was seen.
"""
import argparse
import asyncio
import collections
import json
import math
import os
import socket
import threading
import time

import numpy as np
from aiohttp import WSMsgType, web

from veil_core import ClockMap, Feedback, LightDetector, LockIn, Metaveillograph, SimCamera, cv2, quat_rotate

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
STOP_FILE = os.path.join(HERE, "STOP_METAVEIL")
CAMERA_BEFORE = os.path.join(HERE, "camera_before.json")


def lan_address():
    """This computer's address on the network the traffic leaves by (nothing is sent)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


def restore_camera(index):
    """Put a webcam back to automatic exposure and its earlier gain."""
    before = {}
    if os.path.exists(CAMERA_BEFORE):
        try:
            with open(CAMERA_BEFORE) as fh:
                before = json.load(fh)
        except (OSError, ValueError):
            before = {}
    cap = cv2.VideoCapture(int(index), cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(int(index))
    if not cap.isOpened():
        print("camera %s did not open" % index)
        return False
    if "gain" in before:
        cap.set(cv2.CAP_PROP_GAIN, before["gain"])
    if before.get("auto_wb", 1) != 0:
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
    ok = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    cap.read()
    cap.release()
    if os.path.exists(CAMERA_BEFORE):
        os.remove(CAMERA_BEFORE)
    print("camera %s is back on automatic exposure" % index if ok else "camera %s did not take the setting" % index)
    return ok


class Lamp:
    """The phone (or any browser) that shows the lamp page."""

    def __init__(self):
        self.ws = None
        self.clock = ClockMap(window=120.0)          # a phone's Wi-Fi holds messages back unevenly: take the fastest of two minutes
        self.last_tick = -1e9
        self.trans = collections.deque(maxlen=600)   # made-up camera only: (lamp time, on) as the screen showed it
        self.glow = collections.deque(maxlen=300)    # made-up camera only: (lamp time, "seen" brightness)
        self.info = {}
        self.sent = None                             # the last (seen, v) told to the lamp

    def fresh(self, now):
        return self.ws is not None and now - self.last_tick < 1.0 and self.clock.offset is not None


class Instrument:
    def __init__(self, a):
        self.a = a
        self.sim = None
        if a.camera == "sim":
            self.sim = SimCamera(latency=0.07) if a.lamp == "page" else SimCamera()
        size = (self.sim.W, self.sim.H) if self.sim else (a.width, a.height)
        self.mv = Metaveillograph(cell=a.cell, offset=a.offset, latency=a.latency, size=size,
                                  solve_offset=not a.fixed_offset)
        self.offset0 = tuple(float(v) for v in a.offset)    # the offset the session began with
        self.det = LightDetector(bright=a.bright, rise=a.rise, min_area=a.min_area)
        self.clock = ClockMap()
        self.clients = set()
        self.dirty = {}
        self.now_msg = None
        self.cam_note = "starting"
        self.cam_times = collections.deque(maxlen=90)
        self.pose_times = collections.deque(maxlen=300)
        self.last_pose = -1e9
        self.relearn = False
        self.quit = False
        self.loop = None
        self.t0 = time.perf_counter()
        self.saved = ""
        # the blinking lamp
        self.lamp = Lamp()
        self.lock = None
        self.half = round(a.half_frames / 31.2, 3) if self.sim else None
        self.fb = {"seen": False, "r": 0.0, "z": 0.0, "t": -1e9, "r2": 0.0}
        self.two_colours = True
        self.feedback = Feedback(a.feedback, a.floor, a.critical, a.probe)
        self.lan = None
        self.photo = None
        self.cam_setup = {}
        if self.sim and a.lamp == "page":
            self.new_lock()

    # ---- messages out
    def hello(self):
        return {"type": "hello", "cell": self.mv.cell, "offset": list(self.mv.offset), "offset0": list(self.offset0),
                "camera": "made-up camera" if self.sim else str(self.a.camera),
                "simcam": self.sim.C.tolist() if self.sim else None, "lamp": self.a.lamp}

    def lamp_note(self):
        if self.a.lamp != "page":
            return ""
        now = time.perf_counter()
        where = "http://%s:%d/lamp" % (self.lan or "localhost", self.a.port)
        if self.lamp.ws is None:
            return "open %s on the phone" % where
        if not self.lamp.fresh(now):
            return "the lamp page is open but silent (screen off, or another tab in front)"
        if self.lock is None:
            return "waiting for the camera"
        if not self.lock.locked:
            return "looking for the lamp's rhythm: hold it still in the camera's view"
        return "seen" if self.fb["seen"] and now - self.fb["t"] < 0.5 else "not seen"

    def status(self):
        now = time.perf_counter()
        lo, hi = self.mv.response_range()
        c = self.mv.counts()
        f = self.mv.fit
        lock = self.lock
        return {"type": "status", "counts": c, "lo": round(lo, 3), "hi": round(hi, 3),
                "paused": self.mv.paused, "camera": self.cam_note,
                "cam_fps": round(sum(1 for t in self.cam_times if t > now - 2) / 2.0, 1),
                "pose_hz": round(sum(1 for t in self.pose_times if t > now - 2) / 2.0, 1),
                "latency_ms": round(self.mv.latency * 1000),
                "latency_solved": bool(f and f["latency_solved"]),
                "fit_note": self.mv.fit_note, "saved": self.saved,
                "lamp": self.lamp_note(),
                "lamp_state": {"mode": self.a.lamp, "page": self.lamp.ws is not None,
                               "fresh": self.lamp.fresh(now),
                               "half_ms": round(self.half * 1000, 1) if self.half else None,
                               "locked": bool(lock and lock.locked),
                               "delay_ms": round(lock.delay * 1000) if lock and lock.locked else None,
                               "relocks": lock.relocks if lock else 0,
                               "seen": bool(self.fb["seen"] and now - self.fb["t"] < 0.5),
                               "z": round(self.fb["z"], 1), "info": self.lamp.info,
                               "feedback": self.feedback.mode, "floor": self.feedback.floor,
                               "critical": self.feedback.critical, "probe": self.feedback.probe,
                               "brightness": round(self.feedback.a, 3),
                               "fed_back_response": round(self.fb.get("r2", 0.0)),
                               "response": round(self.fb["r"]),
                               "response_per_light": round(self.feedback.s)}}

    async def send(self, ws, obj):
        try:
            await ws.send_str(json.dumps(obj, separators=(",", ":")))
        except Exception:
            self.clients.discard(ws)

    async def broadcast(self, obj):
        if not self.clients:
            return
        s = json.dumps(obj, separators=(",", ":"))
        for ws in list(self.clients):
            try:
                await ws.send_str(s)
            except Exception:
                self.clients.discard(ws)

    async def send_cells(self, ws=None, reset=False):
        recs = self.mv.cell_records()
        targets = [ws] if ws else list(self.clients)
        for w in targets:
            if reset:
                await self.send(w, {"type": "reset"})
            for i in range(0, len(recs), 3000):
                await self.send(w, {"type": "cells", "c": recs[i:i + 3000]})

    # ---- messages in
    async def ws_handler(self, request):
        ws = web.WebSocketResponse(heartbeat=15, max_msg_size=1 << 20)
        await ws.prepare(request)
        self.clients.add(ws)
        try:
            await self.send(ws, self.hello())
            await self.send(ws, {"type": "reset"})      # a page that outlived a restart still shows the old dots
            await self.send_cells(ws)
            await self.send(ws, {"type": "fit", "fit": self.mv.fit})
            await self.send(ws, self.status())
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    continue
                t_recv = time.perf_counter()
                try:
                    d = json.loads(m.data)
                except ValueError:
                    continue
                kind = d.get("type")
                if kind == "pose":
                    self.on_pose(d, t_recv)
                elif kind == "cmd":
                    await self.on_cmd(d.get("cmd"))
        finally:
            self.clients.discard(ws)
        return ws

    def on_pose(self, d, t_recv):
        try:
            t = self.clock.update(float(d["t"]) / 1000.0, t_recv)
            p = np.array(d["p"][:3], float)
            q = np.array(d["q"][:4], float)
            if d.get("c") == "h":       # a fingertip is the light itself: undo the controller offset
                p = p - quat_rotate(q, np.array(self.offset0))
            if not (np.isfinite(p).all() and np.isfinite(q).all()):
                return
            self.mv.add_pose(t, p, q, bool(d.get("k", 1)))
            h = d.get("h")
            if h:
                self.mv.head.append((t, float(h[0]), float(h[1]), float(h[2])))
        except (KeyError, TypeError, ValueError):
            return
        self.pose_times.append(t_recv)
        self.last_pose = t_recv
        self.place(t_recv)

    async def on_cmd(self, cmd):
        if cmd == "pause":
            self.mv.paused = not self.mv.paused
        elif cmd == "clear":
            self.mv.clear()
            self.dirty.clear()
            self.photo = None
            await self.broadcast({"type": "reset"})
            await self.broadcast({"type": "fit", "fit": None})
        elif cmd == "save":
            self.save()
        elif cmd == "relearn":
            self.relearn = True
        await self.broadcast(self.status())

    # ---- the lamp page
    def lamp_cfg(self):
        return {"type": "cfg", "half_ms": round(self.half * 1000, 3) if self.half else None,
                "sim": bool(self.sim), "a": round(self.feedback.a, 3), "probe": self.feedback.probe}

    def new_lock(self):
        if self.half:
            self.lock = LockIn(self.half, size=self.mv.size, k_sigma=self.a.k_sigma)

    async def lamp_send(self, obj):
        ws = self.lamp.ws
        if ws is None:
            return
        try:
            await ws.send_str(json.dumps(obj, separators=(",", ":")))
        except Exception:
            pass

    async def lamp_handler(self, request):
        ws = web.WebSocketResponse(heartbeat=15)
        await ws.prepare(request)
        old = self.lamp.ws
        self.lamp = lamp = Lamp()
        lamp.ws = ws
        self.new_lock()                     # a new page has a new clock: find the rhythm again
        if old is not None:
            try:
                await old.close()
            except Exception:
                pass
        print("lamp page connected from", request.remote)
        await self.lamp_send(self.lamp_cfg())
        try:
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    continue
                t_recv = time.perf_counter()
                try:
                    d = json.loads(m.data)
                    kind = d.get("type")
                    if kind == "tick":
                        lamp.clock.update(float(d["t"]) / 1000.0, t_recv)
                        lamp.last_tick = t_recv
                    elif kind == "tr":
                        lamp.trans.append((float(d["t"]) / 1000.0, bool(d["on"])))
                    elif kind == "gl":
                        lamp.glow.append((float(d["t"]) / 1000.0, float(d["a"]), bool(d.get("s"))))
                    elif kind == "info":
                        lamp.info = {k: d[k] for k in ("hz", "w", "h", "wake", "hidden") if k in d}
                except (ValueError, KeyError, TypeError):
                    continue
        finally:
            if self.lamp.ws is ws:
                self.lamp.ws = None
                print("lamp page gone")
        return ws

    def lamp_step(self, t, blue, green=None):
        """One picture, in lamp mode: its blue (the lamp's probe) and its green (the
        fed-back light). Runs where the picture was made. Returns the detector's events."""
        lamp, lock = self.lamp, self.lock
        if lock is None or not lamp.fresh(t):
            return None
        return lock.push(t - lamp.clock.offset, blue, t, aux=green)

    def on_lock_events(self, events):
        for ev in events:
            if ev[0] == "fb":
                _, tp, seen, r, z, r2 = ev
                self.fb = {"seen": bool(seen), "r": float(r), "z": float(z), "t": tp, "r2": float(r2)}
                # the camera's response to the lamp's own light sets that light: the loop
                a = self.feedback.update(tp, seen, r, r2 if self.two_colours else r)
                msg = (bool(seen), round(a, 2))
                if msg != self.lamp.sent:
                    self.lamp.sent = msg
                    asyncio.ensure_future(self.lamp_send({"type": "fb", "s": int(seen), "a": msg[1]}))
            else:
                det = ev[2]
                if det:                 # what is kept is the camera's response per unit of lamp light
                    det = dict(det, r=det["r"] / self.feedback.probe_shown(ev[1] - 0.12))
                self.on_frame(ev[1], det)

    # ---- frames
    def on_frame(self, t, det):
        if time.perf_counter() - self.last_pose > 1.0:
            return                      # no wand: nothing to place the frame against
        self.mv.add_frame(t, det)
        self.place(time.perf_counter())

    def place(self, now):
        for key, c, X, fr in self.mv.flush(now):
            self.dirty[key] = self.mv.cell_record(key, c)
            seen = fr[1] > 0.5
            self.now_msg = {"type": "now", "s": int(seen),
                            "v": round(math.log10(max(fr[2], 1.0)), 3) if seen else 0,
                            "p": [round(float(v), 4) for v in X]}

    def set_size(self, w, h):
        self.mv.size = (int(w), int(h))

    def set_half(self, half):
        self.half = float(half)
        self.new_lock()
        asyncio.ensure_future(self.lamp_send(self.lamp_cfg()))

    def prepare_camera(self, cap):
        """Lamp mode needs every picture on time and alike: a fixed, short
        exposure. (Left on automatic, this laptop's webcam halves its rate in a
        dim room and changes its exposure as the lamp blinks.) Returns pictures
        per second."""
        a = self.a
        if a.lamp == "page" and isinstance(self.src, int) and os.name == "nt":
            before = {"gain": cap.get(cv2.CAP_PROP_GAIN), "auto_wb": cap.get(cv2.CAP_PROP_AUTO_WB)}
            try:
                with open(CAMERA_BEFORE, "w") as fh:
                    json.dump(before, fh)
            except OSError:
                pass
            self.cam_setup = {"before": before, "exposure": a.exposure}
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)          # DirectShow: 0 = manual, 1 = automatic
            cap.set(cv2.CAP_PROP_EXPOSURE, a.exposure)
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)                # or the lamp's own colours would shift the camera's

            def level(n=10):
                vals = []
                for i in range(n):
                    ok, fr = cap.read()
                    if ok and i >= n - 4:
                        g = fr[:, :, 1] if fr.ndim == 3 else fr
                        vals.append((float(np.median(g)), float((g > 250).mean())))
                return (np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals])) if vals else (0.0, 0.0)

            if a.gain is not None:
                cap.set(cv2.CAP_PROP_GAIN, a.gain)
                chosen, lv = a.gain, level()[0]
            else:                                           # the room at a dim grey: the lamp keeps its headroom
                chosen, lv = 0, 0.0
                for g in (0, 4, 8, 12, 16, 24, 32, 48, 64):
                    if not cap.set(cv2.CAP_PROP_GAIN, g):
                        break
                    lv, sat = level()
                    chosen = g
                    if lv >= a.room_level or sat > 0.03:
                        break
            self.cam_setup.update({"gain": chosen, "room_level": round(float(lv), 1)})
            print("camera on fixed exposure %s, gain %s: the room sits at grey level %.0f" % (a.exposure, chosen, lv))
        times = []
        for _ in range(50):
            ok, _fr = cap.read()
            if ok:
                times.append(time.perf_counter())
        fps = 30.0
        if len(times) > 20:
            fps = 1.0 / float(np.median(np.diff(times[10:])))
        return fps

    def camera_thread(self):
        a = self.a
        src = self.src = int(a.camera) if str(a.camera).isdigit() else a.camera
        if isinstance(src, int) and os.name == "nt":
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(src)
        if isinstance(src, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
            cap.set(cv2.CAP_PROP_FPS, 30)
        if not cap.isOpened():
            self.cam_note = "could not open camera %r" % (a.camera,)
            print(self.cam_note)
            return
        lamp_mode = a.lamp == "page"
        try:
            if lamp_mode:
                self.cam_note = "setting the camera up"
                fps = self.prepare_camera(cap)
                half = round(a.half_frames / fps, 3)
                self.cam_setup["fps"] = round(fps, 1)
                print("camera gives %.1f pictures a second: the lamp blinks every %.0f ms (%.1f times a second)" % (
                    fps, half * 1000, 0.5 / half))
            elif a.exposure_plain is not None:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                cap.set(cv2.CAP_PROP_EXPOSURE, a.exposure_plain)
            first = True
            misses = 0
            last_det = None
            while not self.quit:
                ok, frame = cap.read()
                t = time.perf_counter()
                if not ok:
                    misses += 1
                    if misses > 100:
                        self.cam_note = "the camera stopped giving pictures"
                        print(self.cam_note)
                        break
                    time.sleep(0.02)
                    continue
                misses = 0
                self.cam_times.append(t)
                if lamp_mode:
                    gray = frame[:, :, 0] if frame.ndim == 3 else frame     # the lamp's probe blinks in blue
                    green = frame[:, :, 1] if frame.ndim == 3 else None     # the fed-back light shows in green
                    self.two_colours = green is not None
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                if first:
                    first = False
                    self.loop.call_soon_threadsafe(self.set_size, gray.shape[1], gray.shape[0])
                    print("camera gives %d x %d" % (gray.shape[1], gray.shape[0]))
                    if lamp_mode:
                        self.loop.call_soon_threadsafe(self.set_half, half)
                    continue
                if lamp_mode:
                    self.cam_note = "watching for the lamp's rhythm"
                    if a.photo:
                        self.photo = frame.copy() if self.photo is None else np.maximum(self.photo, frame)
                    events = self.lamp_step(t, np.ascontiguousarray(gray),
                                            None if green is None else np.ascontiguousarray(green))
                    if events:
                        for ev in events:
                            if ev[0] == "sight" and ev[2]:
                                last_det = (t, ev[2])
                        self.loop.call_soon_threadsafe(self.on_lock_events, events)
                    d = last_det[1] if last_det and t - last_det[0] < 0.35 else None
                else:
                    if self.relearn:
                        self.relearn = False
                        self.det.relearn()
                    was_ready = self.det.ready
                    d = self.det.step(gray)
                    if not was_ready:
                        self.cam_note = "learning the scene: keep the light out of view"
                        continue
                    self.cam_note = "watching"
                    self.loop.call_soon_threadsafe(self.on_frame, t, d)
                if a.preview:
                    show = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    if d:
                        cv2.circle(show, (int(d["u"]), int(d["v"])), 14, (0, 220, 255), 2)
                    cv2.imshow("camera under test (not saved)", show)
                    cv2.waitKey(1)
        finally:
            if self.cam_setup.get("before") is not None:
                cap.set(cv2.CAP_PROP_GAIN, self.cam_setup["before"]["gain"])
                if self.cam_setup["before"].get("auto_wb", 1) != 0:
                    cap.set(cv2.CAP_PROP_AUTO_WB, 1)
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
                cap.read()
                try:
                    os.remove(CAMERA_BEFORE)
                except OSError:
                    pass
                print("camera back on automatic exposure")
            cap.release()
            self.cam_done = True

    # ---- the made-up camera
    def sim_lamp(self, te, exposure=0.016):
        """What the lamp page's screen showed around time te (PC clock): the
        share of the exposure it was on, and its "seen" brightness."""
        lamp = self.lamp
        off = lamp.clock.offset
        if off is None or not lamp.trans:
            return 0.0, 0.0
        tr = list(lamp.trans)
        level = 0.0
        for s in np.linspace(-exposure / 2, exposure / 2, 6):
            tl = te + s - off
            on = False
            for t0, state in reversed(tr):
                if t0 <= tl:
                    on = state
                    break
            level += on / 6.0
        bright = self.feedback.floor if self.feedback.mode != "off" else 1.0
        for t0, a, s in reversed(list(lamp.glow)):
            if t0 <= te - off:
                bright = a
                break
        blue = max(self.feedback.probe, bright)
        return level * blue, level * (bright + 0.08 * blue)     # a little of the blue shows in the camera's green

    async def sim_task(self):
        lamp_mode = self.a.lamp == "page"
        period = 1.0 / (31.2 if lamp_mode else 30.0)
        nxt = time.perf_counter()
        while not self.quit:
            t = time.perf_counter()
            self.cam_times.append(t)
            if lamp_mode:
                te = t - self.sim.latency
                X = self.mv.poses.light_one(te, self.offset0)       # where the made-up light really is, whatever is solved
                blue, green = self.sim_lamp(te)
                img = self.sim.render_lamp(X, blue, t=te, distract=self.a.distract)
                img2 = self.sim.render_lamp(X, green, t=te, distract=self.a.distract)
                self.cam_note = "watching for the lamp's rhythm (made-up camera)"
                events = self.lamp_step(t, img, img2)
                if events:
                    self.on_lock_events(events)
            else:
                if self.relearn:
                    self.relearn = False
                    self.det.relearn()
                was_ready = self.det.ready
                X = self.mv.poses.light_one(t - self.sim.latency, self.offset0) if was_ready else None
                d = self.det.step(self.sim.render(X))
                if was_ready:
                    self.cam_note = "watching (made-up camera)"
                    self.on_frame(t, d)
                else:
                    self.cam_note = "learning the scene"
            nxt = max(nxt + period, time.perf_counter() - period)
            await asyncio.sleep(max(0.0, nxt - time.perf_counter()))

    # ---- housekeeping
    async def sender_task(self):
        last_status = 0.0
        while not self.quit:
            await asyncio.sleep(1.0 / 30.0)
            if self.now_msg:
                msg, self.now_msg = self.now_msg, None
                await self.broadcast(msg)
            if self.dirty:
                recs, self.dirty = list(self.dirty.values()), {}
                await self.broadcast({"type": "cells", "c": recs})
            now = time.perf_counter()
            if self.lamp.sent and now - self.fb["t"] > 0.6:
                a = self.feedback.quiet(now)        # the camera or the lamp went quiet: nothing is seen
                if self.lamp.sent != (False, round(a, 2)):
                    self.lamp.sent = (False, round(a, 2))
                    await self.lamp_send({"type": "fb", "s": 0, "a": round(a, 2)})
            if now - last_status > 1.0:
                last_status = now
                await self.broadcast(self.status())
                if os.path.exists(STOP_FILE) or (self.a.seconds and now - self.t0 > self.a.seconds):
                    self.quit = True

    async def refit_task(self):
        while not self.quit:
            await asyncio.sleep(self.a.refit_every)
            if self.mv.paused or len(self.mv.frames) < 60:
                continue
            before = self.mv.fit
            fit = self.mv.refit()
            if fit is None:
                continue
            moved = fit.get("offset_changed")
            if fit["latency_solved"] and abs(fit["latency_s"] - self.mv.latency) > 0.006:
                self.mv.latency = fit["latency_s"]
                self.mv.rebuild()
                moved = True
            if moved:
                self.dirty.clear()
                await self.send_cells(reset=True)
            if before is None:
                print("camera solved: %.2f, %.2f, %.2f m, %.1f deg wide, %.2f px, delay %.0f ms, light at %s on the wand" % (
                    fit["C"][0], fit["C"][1], fit["C"][2], fit["hfov_deg"], fit["rms_px"],
                    fit["latency_s"] * 1000, [round(v, 3) for v in fit["offset"]]))
            await self.broadcast({"type": "fit", "fit": fit})

    def save(self):
        if not self.mv.frames:
            return ""
        folder = os.path.join(self.a.out, time.strftime("%Y%m%d_%H%M%S"))
        extra = {"camera": "made-up camera" if self.sim else str(self.a.camera), "lamp": self.a.lamp}
        if self.a.lamp == "page":
            lock = self.lock
            extra["lock_in"] = {"half_period_s": self.half, "locked": bool(lock and lock.locked),
                                "delay_s": lock.delay if lock and lock.locked else None,
                                "relocks": lock.relocks if lock else 0, "k_sigma": self.a.k_sigma,
                                "camera_setup": self.cam_setup}
            extra["feedback"] = {"mode": self.feedback.mode, "floor": self.feedback.floor,
                                 "critical": self.feedback.critical, "probe": self.feedback.probe,
                                 "span": self.feedback.span}
        else:
            extra["detector"] = {"bright": self.det.bright, "rise": self.det.rise, "min_area": self.det.min_area}
        if self.sim:
            extra["sim_truth"] = self.sim.truth()
        self.mv.refit()
        self.saved = self.mv.save(folder, extra)
        if self.photo is not None:
            cv2.imwrite(os.path.join(folder, "long_exposure.png"), self.photo)
        print("saved", self.saved)
        return self.saved

    async def debug_handler(self, request):
        """Numbers about what the camera sees of the lamp's rhythm (no picture)."""
        lock, lamp = self.lock, self.lamp
        out = {"lamp_fresh": lamp.fresh(time.perf_counter()), "half_s": self.half,
               "clock_offset_s": lamp.clock.offset, "camera_setup": self.cam_setup}
        if lock is None:
            return web.json_response(out)
        frames = list(lock.frames)
        out["pictures_held"] = len(frames)
        if len(frames) >= 12:
            t = np.array([f[0] for f in frames])
            tiles = np.stack([f[2] for f in frames])            # (n, th, tw) mean green level of each tile
            newest = frames[-1][3]
            out["picture"] = {"median": float(np.median(newest)), "p999": float(np.quantile(newest, 0.999)),
                              "max": int(newest.max()), "saturated_share": float((newest > 250).mean())}
            out["frame_gap_ms"] = {"median": float(np.median(np.diff(t)) * 1000), "max": float(np.diff(t).max() * 1000)}
            x = tiles - tiles.mean(0)
            swing = tiles.max(0) - tiles.min(0)                 # how much each tile changed at all
            ph = np.exp(-1j * math.pi * t / lock.half)
            amp = np.abs(np.tensordot(ph, x, axes=(0, 0))) * 2.0 / len(t) * (math.pi / 4)   # square-wave size at the blink rate
            j = int(np.argmax(amp))
            ty, tx = divmod(j, lock.tw)
            out["at_blink_rate"] = {"largest_tile_levels": float(amp.max()), "median_tile_levels": float(np.median(amp)),
                                    "tile": [tx, ty], "that_tile_series": [round(float(v), 1) for v in tiles[:, ty, tx]],
                                    "times_ms": [round(float((v - t[0]) * 1000)) for v in t]}
            k = int(np.argmax(swing))
            sy, sx = divmod(k, lock.tw)
            out["largest_change"] = {"levels": float(swing.max()), "tile": [sx, sy],
                                     "series": [round(float(v), 1) for v in tiles[:, sy, sx]]}
            cands = np.arange(0.0, lock.period - 1e-9, lock.step)
            scan = []
            for d in cands:
                m = lock._measure(float(d), None, lock.find_halves)
                scan.append([round(float(d) * 1000), round(m["z"], 1) if m else None,
                             round(m["peak"], 3) if m else None, [m["tx"], m["ty"], m["n"]] if m else None])
            out["scan_delay_ms_z_peak_tile"] = scan
        out["locked"] = lock.locked
        out["delay_s"] = lock.delay
        out["history"] = [[round(a, 2), round(b * 1000)] for a, b in lock.history]
        return web.json_response(out)

    async def set_handler(self, request):
        """Change the lamp's feedback while it runs: /set?mode=loop&floor=0.06&critical=1000000&probe=0.7"""
        q = request.query
        fb = self.feedback
        try:
            if q.get("mode") in ("loop", "graded", "off"):
                fb.mode = q["mode"]
            if "floor" in q:
                fb.floor = min(0.9, max(0.02, float(q["floor"])))
            if "critical" in q:
                fb.critical = max(1.0, float(q["critical"]))
            if "span" in q:
                fb.span = max(2.0, float(q["span"]))
            if "probe" in q:
                fb.probe = min(1.0, max(0.1, float(q["probe"])))
                asyncio.ensure_future(self.lamp_send(self.lamp_cfg()))
        except ValueError:
            return web.json_response({"error": "numbers, please"}, status=400)
        fb.quiet(time.perf_counter())
        return web.json_response({"mode": fb.mode, "floor": fb.floor, "critical": fb.critical, "span": fb.span,
                                  "probe": fb.probe})

    async def state_handler(self, request):
        st = self.status()
        st.update({"fit": self.mv.fit, "sim_truth": self.sim.truth() if self.sim else None,
                   "clients": len(self.clients)})
        return web.json_response(st)


async def index(request):
    return web.FileResponse(os.path.join(WEB, "index.html"), headers={"Cache-Control": "no-store"})


async def lamp_page(request):
    return web.FileResponse(os.path.join(WEB, "lamp.html"), headers={"Cache-Control": "no-store"})


async def awake_video(request):
    return web.FileResponse(os.path.join(WEB, "awake.mp4"))


async def run(a):
    inst = Instrument(a)
    inst.loop = asyncio.get_running_loop()
    inst.cam_done = True
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/lamp", lamp_page)
    app.router.add_get("/awake.mp4", awake_video)
    app.router.add_get("/ws", inst.ws_handler)
    app.router.add_get("/lws", inst.lamp_handler)
    app.router.add_get("/state", inst.state_handler)
    app.router.add_get("/debug", inst.debug_handler)
    app.router.add_get("/set", inst.set_handler)
    app.router.add_static("/vendor", os.path.join(WEB, "vendor"))
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, a.host, a.port).start()
    print("metaveillograph on http://%s:%d/  (camera under test: %s)" % (
        "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host, a.port,
        "made-up" if inst.sim else a.camera))
    if a.lamp == "page" and not a.local and a.host == "127.0.0.1":
        ip = lan_address()
        if ip:
            try:
                await web.TCPSite(runner, ip, a.port).start()
                inst.lan = ip
            except OSError as exc:
                print("could not listen on %s: %s" % (ip, exc))
        if inst.lan:
            print("the lamp: open http://%s:%d/lamp on a phone on the same Wi-Fi" % (inst.lan, a.port))
        else:
            print("no network address found: the lamp page is only at http://localhost:%d/lamp" % a.port)
    print("stop: Ctrl-C, or New-Item %s" % STOP_FILE)
    tasks = [asyncio.ensure_future(inst.sender_task()), asyncio.ensure_future(inst.refit_task())]
    if inst.sim:
        tasks.append(asyncio.ensure_future(inst.sim_task()))
    else:
        inst.cam_done = False
        threading.Thread(target=inst.camera_thread, daemon=True).start()
    try:
        while not inst.quit:
            await asyncio.sleep(0.2)
    finally:
        inst.quit = True
        for t in tasks:
            t.cancel()
        for _ in range(40):                 # let the camera thread put the webcam back as it was
            if inst.cam_done:
                break
            await asyncio.sleep(0.05)
        if not a.no_save:
            inst.save()
        for ws in list(inst.clients) + ([inst.lamp.ws] if inst.lamp.ws is not None else []):
            try:                            # open pages would otherwise hold the shutdown for a minute
                await asyncio.wait_for(ws.close(), 1.0)
            except Exception:
                pass
        try:
            await asyncio.wait_for(runner.cleanup(), 5.0)
        except Exception:
            pass
        if os.path.exists(STOP_FILE):
            os.remove(STOP_FILE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="sim", help="sim, a camera number, or a stream address / video file")
    ap.add_argument("--lamp", default=None, choices=("page", "none"),
                    help="page: a phone showing /lamp, found by its blinking (default with a real camera); "
                         "none: a steady light, found by its brightness (default with the made-up camera)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--local", action="store_true", help="do not listen on the network (the lamp page then only works on this computer)")
    ap.add_argument("--cell", type=float, default=0.04, help="cell size of the veillogram, metres")
    ap.add_argument("--offset", type=lambda s: tuple(float(v) for v in s.split(",")), default=(0.0, 0.0, -0.03),
                    help="where the light sits in the controller's pointing frame, metres: right, up, back")
    ap.add_argument("--fixed-offset", action="store_true",
                    help="trust --offset; otherwise the light's place on the wand is solved with the camera")
    ap.add_argument("--latency", type=float, default=0.10, help="first guess of the camera's delay, seconds")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--exposure", type=float, default=-6.0,
                    help="lamp mode: the webcam's fixed exposure (driver units; -6 is about 1/64 s)")
    ap.add_argument("--gain", type=float, default=None, help="lamp mode: the webcam's gain (default: chosen at the start)")
    ap.add_argument("--room-level", type=float, default=30.0, help="lamp mode: grey level the room should sit at")
    ap.add_argument("--half-frames", type=float, default=3.0, help="lamp mode: camera pictures per half blink")
    ap.add_argument("--k-sigma", type=float, default=8.0, help="lamp mode: how far above the noise counts as seen")
    ap.add_argument("--feedback", default="loop", choices=("loop", "graded", "off"),
                    help="lamp mode: loop = Mann's video feedback, the camera's response is fed back into the lamp's "
                         "brightness; graded = brightness follows the response, no loop; off = always full")
    ap.add_argument("--floor", type=float, default=0.06,
                    help="lamp mode: the fed-back (red and green) light when nothing sees the lamp (0..1)")
    ap.add_argument("--probe", type=float, default=0.7,
                    help="lamp mode: the blue the lamp always blinks with, so that it can be found (0..1)")
    ap.add_argument("--critical", type=float, default=1.0e6,
                    help="lamp mode: the camera's response per unit of lamp light (grey levels x pixels) at which "
                         "the loop runs the lamp up to full")
    ap.add_argument("--photo", action="store_true",
                    help="lamp mode: keep the brightest value of every pixel (a long exposure from the camera "
                         "under test's own place) and save it with the run")
    ap.add_argument("--distract", action="store_true", help="made-up camera: a walker and a television in the picture")
    ap.add_argument("--exposure-plain", type=float, default=None, help="steady light: fixed exposure for a webcam")
    ap.add_argument("--bright", type=int, default=200, help="steady light: a light pixel is at least this bright (0-255)")
    ap.add_argument("--rise", type=int, default=60, help="steady light: and this much brighter than the scene without it")
    ap.add_argument("--min-area", type=int, default=3)
    ap.add_argument("--preview", action="store_true", help="show the camera's picture in a window (not saved)")
    ap.add_argument("--refit-every", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this long")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--restore-camera", default=None, metavar="N",
                    help="put webcam N back on automatic exposure (after a run that was killed) and leave")
    a = ap.parse_args()
    if a.restore_camera is not None:
        restore_camera(a.restore_camera)
        return
    if a.lamp is None:
        a.lamp = "none" if a.camera == "sim" else "page"
    try:
        asyncio.run(run(a))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
