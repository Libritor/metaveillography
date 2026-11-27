# Metaveillograph for the Meta Quest 3S

Makes a camera's sight visible in the room, after Steve Mann's metaveillography.
A probe light is carried on the Quest controller. A camera under test either sees
the light or does not. Where it does, a glowing dot stays in the air in passthrough
(brighter where the camera's response is stronger); where it does not, a grey one.
The tracked controller stands in for the wand, and the headset's map of the room
stands in for the long exposure.

From the same sightings the PC solves where the camera is, which way it points and
how wide it sees, and draws that as a wire pyramid. If the pyramid's tip sits on
the real camera, the whole chain is right.

## Run it

    .\start_metaveil.ps1                      a made-up camera: first try, no light needed
    .\start_metaveil.ps1 -Camera 0 -Preview   the laptop's webcam
    .\start_metaveil.ps1 -Camera rtsp://...   any stream OpenCV can open
    .\start_metaveil.ps1 -NoHeadset           only the page on this computer

The headset must be on adb (USB, or `adb connect <ip>:5555`). The script forwards
the port and opens `http://localhost:8097/` in the Quest Browser; put the headset
on and press **Enter passthrough**. The same address on the computer shows the
veillogram as it is made.

In the headset: trigger pauses, hold A for a second clears, B saves.
Stop with Ctrl-C (the run is saved) or `New-Item STOP_METAVEIL`.

## With a real camera

- Fix a small bright light to the front of the right controller. It should be
  visible from all sides (a bare LED, or a light under a bit of white plastic):
  a torch that points away from the camera reads as "not seen".
- Tell the program where the light sits in the controller's pointing frame, in
  metres (right, up, back): `-Offset "0,0.02,-0.04"`. The default is 3 cm in front.
- For the first two seconds keep the light out of the camera's view: the program
  learns the scene without it. `-Preview` shows the camera's picture with a ring
  on the light, so the thresholds (`--bright`, `--rise` in `metaveil.py`) can be set.
- Sweep slowly, near and far, in and out of the view. The camera is solved once
  60 sightings are spread through depth.

## What a run leaves

`runs\<stamp>\`: `samples.csv` (every frame: seen or not, response, pixel, place),
`veillogram.ply` (the cells, coloured), `head.csv` (where the wearer stood),
`session.json` (the solved camera, the delay, the settings). No picture from the
camera under test is stored or sent.

## What has been checked

`python gate.py --live` (anaconda python), 28 checks, all against a made-up camera
whose answer is known:

- clean session: camera placed to 0.05 cm, field of view to 0.01 deg, delay to 0.1 ms;
- rough session (light 2.4 cm from where the program is told, 3 mm tracking noise,
  4 ms clock jitter, 4 % false sightings): 2.4 cm, 0.03 deg, 0.6 ms, 99 % of the
  glowing cells inside the true view;
- the server, a wand over the socket on a different clock, and the page in Chrome;
- the headset code driven by a stand-in controller.

## What has not

- Nothing has run on the headset: the session start, passthrough, dot sizes in the
  headset and the controller buzz are untested.
- No real camera and no real light have been used.

## Limits to keep in mind

- Mann's wand lights up through a feedback loop, so the picture lines up by physics.
  Here the dots are placed by tracking and timing, so they are as good as those are.
- "Not seen" is a threshold on the camera's picture, not a physical zero.
- In front of a bright window or lamp the light cannot be told from the scene.
- A dot is placed in the headset session's own frame. Recentring, or a new session,
  starts a new frame: make one veillogram per session.
