"""Quest metaveillograph, PC side.

Serves the headset page, takes the wand's poses from it, watches the camera
under test for the probe light, and sends back where the camera saw it.

    python metaveil.py --camera sim       a made-up camera (no light needed)
    python metaveil.py --camera 0         the laptop's webcam
    python metaveil.py --camera rtsp://…  any stream OpenCV can open

Headset: USB or Wi-Fi adb, `adb reverse tcp:8097 tcp:8097`, then open
http://localhost:8097/ in the Quest Browser. No picture from the camera is
stored or sent anywhere: only whether and where the light was seen.
"""
import argparse
import asyncio
import collections
import json
import math
import os
import threading
import time

import numpy as np
from aiohttp import WSMsgType, web

from veil_core import ClockMap, LightDetector, Metaveillograph, SimCamera, cv2, quat_rotate

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
STOP_FILE = os.path.join(HERE, "STOP_METAVEIL")


class Instrument:
    def __init__(self, a):
        self.a = a
        self.sim = SimCamera() if a.camera == "sim" else None
        size = (self.sim.W, self.sim.H) if self.sim else (a.width, a.height)
        self.mv = Metaveillograph(cell=a.cell, offset=a.offset, latency=a.latency, size=size)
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

    # ---- messages out
    def hello(self):
        return {"type": "hello", "cell": self.mv.cell, "offset": list(self.mv.offset),
                "camera": "made-up camera" if self.sim else str(self.a.camera),
                "simcam": self.sim.C.tolist() if self.sim else None}

    def status(self):
        now = time.perf_counter()
        lo, hi = self.mv.response_range()
        c = self.mv.counts()
        f = self.mv.fit
        return {"type": "status", "counts": c, "lo": round(lo, 3), "hi": round(hi, 3),
                "paused": self.mv.paused, "camera": self.cam_note,
                "cam_fps": round(sum(1 for t in self.cam_times if t > now - 2) / 2.0, 1),
                "pose_hz": round(sum(1 for t in self.pose_times if t > now - 2) / 2.0, 1),
                "latency_ms": round(self.mv.latency * 1000),
                "latency_solved": bool(f and f["latency_solved"]),
                "fit_note": self.mv.fit_note, "saved": self.saved}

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
                p = p - quat_rotate(q, np.array(self.mv.offset))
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
            await self.broadcast({"type": "reset"})
            await self.broadcast({"type": "fit", "fit": None})
        elif cmd == "save":
            self.save()
        elif cmd == "relearn":
            self.relearn = True
        await self.broadcast(self.status())

    # ---- frames
    def on_frame(self, t, det):
        self.cam_times.append(time.perf_counter())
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

    def camera_thread(self):
        a = self.a
        src = int(a.camera) if str(a.camera).isdigit() else a.camera
        if isinstance(src, int) and os.name == "nt":
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(src)
        if isinstance(src, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        if a.exposure is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, a.exposure)
        if not cap.isOpened():
            self.cam_note = "could not open camera %r" % (a.camera,)
            print(self.cam_note)
            return
        first = True
        misses = 0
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
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            if first:
                first = False
                self.loop.call_soon_threadsafe(self.set_size, gray.shape[1], gray.shape[0])
                print("camera gives %d x %d" % (gray.shape[1], gray.shape[0]))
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
                show = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                if d:
                    cv2.circle(show, (int(d["u"]), int(d["v"])), 14, (0, 220, 255), 2)
                cv2.imshow("camera under test (not saved)", show)
                cv2.waitKey(1)
        cap.release()

    async def sim_task(self):
        period = 1.0 / 30.0
        nxt = time.perf_counter()
        while not self.quit:
            t = time.perf_counter()
            if self.relearn:
                self.relearn = False
                self.det.relearn()
            was_ready = self.det.ready
            X = self.mv.poses.light_one(t - self.sim.latency, self.mv.offset) if was_ready else None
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
            if fit["latency_solved"] and abs(fit["latency_s"] - self.mv.latency) > 0.006:
                self.mv.latency = fit["latency_s"]
                self.mv.rebuild()
                self.dirty.clear()
                await self.send_cells(reset=True)
            if before is None:
                print("camera solved: %.2f, %.2f, %.2f m, %.1f deg wide, %.2f px, delay %.0f ms" % (
                    fit["C"][0], fit["C"][1], fit["C"][2], fit["hfov_deg"], fit["rms_px"],
                    fit["latency_s"] * 1000))
            await self.broadcast({"type": "fit", "fit": fit})

    def save(self):
        if not self.mv.frames:
            return ""
        folder = os.path.join(self.a.out, time.strftime("%Y%m%d_%H%M%S"))
        extra = {"camera": "made-up camera" if self.sim else str(self.a.camera),
                 "detector": {"bright": self.det.bright, "rise": self.det.rise, "min_area": self.det.min_area}}
        if self.sim:
            extra["sim_truth"] = self.sim.truth()
        self.mv.refit()
        self.saved = self.mv.save(folder, extra)
        print("saved", self.saved)
        return self.saved

    async def state_handler(self, request):
        st = self.status()
        st.update({"fit": self.mv.fit, "sim_truth": self.sim.truth() if self.sim else None,
                   "clients": len(self.clients)})
        return web.json_response(st)


async def index(request):
    return web.FileResponse(os.path.join(WEB, "index.html"), headers={"Cache-Control": "no-store"})


async def run(a):
    inst = Instrument(a)
    inst.loop = asyncio.get_running_loop()
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", inst.ws_handler)
    app.router.add_get("/state", inst.state_handler)
    app.router.add_static("/vendor", os.path.join(WEB, "vendor"))
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, a.host, a.port).start()
    print("metaveillograph on http://%s:%d/  (camera under test: %s)" % (
        "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host, a.port,
        "made-up" if inst.sim else a.camera))
    print("stop: Ctrl-C, or New-Item %s" % STOP_FILE)
    tasks = [asyncio.ensure_future(inst.sender_task()), asyncio.ensure_future(inst.refit_task())]
    if inst.sim:
        tasks.append(asyncio.ensure_future(inst.sim_task()))
    else:
        threading.Thread(target=inst.camera_thread, daemon=True).start()
    try:
        while not inst.quit:
            await asyncio.sleep(0.2)
    finally:
        inst.quit = True
        for t in tasks:
            t.cancel()
        if not a.no_save:
            inst.save()
        await runner.cleanup()
        if os.path.exists(STOP_FILE):
            os.remove(STOP_FILE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="sim", help="sim, a camera number, or a stream address / video file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--cell", type=float, default=0.04, help="cell size of the veillogram, metres")
    ap.add_argument("--offset", type=lambda s: tuple(float(v) for v in s.split(",")), default=(0.0, 0.0, -0.03),
                    help="where the light sits in the controller's pointing frame, metres: right, up, back")
    ap.add_argument("--latency", type=float, default=0.10, help="first guess of the camera's delay, seconds")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--exposure", type=float, default=None, help="fixed exposure for a webcam (driver units)")
    ap.add_argument("--bright", type=int, default=200, help="a light pixel is at least this bright (0-255)")
    ap.add_argument("--rise", type=int, default=60, help="and this much brighter than the scene without the light")
    ap.add_argument("--min-area", type=int, default=3)
    ap.add_argument("--preview", action="store_true", help="show the camera's picture in a window (not saved)")
    ap.add_argument("--refit-every", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this long")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    try:
        asyncio.run(run(a))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
