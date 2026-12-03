# Metaveillograph for the Meta Quest 3S

Makes a camera's sight visible in the room, after Steve Mann's metaveillography.
A probe light is carried through the room. A camera under test either sees the
light or does not. Where it does, a glowing dot stays in the air in passthrough
(brighter where the camera's response is stronger); where it does not, a grey one.
The tracked controller (or fingertip) stands in for the wand, and the headset's
map of the room stands in for the long exposure.

From the same sightings the PC solves where the camera is, which way it points and
how wide it sees, and draws that as a wire pyramid. If the pyramid's tip sits on
the real camera, the whole chain is right.

## The last run, in pictures

27 November 2026. The camera under test was a laptop's own webcam, the lamp was an
iPhone's blinking screen, and the wearer had a Quest 3S on in passthrough. The run
lasted seven minutes; the lamp was carried with the tracked hand for 3.7 of them.

![The cells of the room in which the webcam saw the lamp glow, the others are grey; shown as a view of the room, from above and from the left side, with the camera as solved drawn as a pyramid](docs/run_20261127/veillogram.png)

Each dot is a 4 cm cell of the room that the lamp passed through. It glows where
the webcam saw the lamp (brighter where the webcam's response was stronger) and is
grey where it did not. The glowing cells fill a wedge that opens from the laptop:
that is the webcam's sight, left standing in the room.

The pyramid is the camera as the program solved it from the sightings alone: where
it is, which way it points, how wide it sees. The pictures in which the lamp was
not seen took no part in that. Of the 227 pictures taken with the lamp outside the
solved camera's view, 201 (89 %) did not see the lamp; of the 2,155 taken with it
inside, 1,695 (79 %) did. In this run the pyramid is rough (see the third
picture), and to the wearer its tip seemed to sit to the left of the real webcam.

![Left, the webcam's long exposure with the lamp's trails; right, the 2,044 places in the same frame where the program found the lamp](docs/run_20261127/camera_picture.png)

The same run in the webcam's own picture. On the left is its long exposure, the
brightest value each pixel ever had: the lamp's trail from the camera under test's
own place (Mann's photograph is taken from the side, by a second camera). It is
washed out: the phone, close to the webcam at full brightness, flooded the frame.
On the right are the places where the program found the lamp by its rhythm. The
dots on the right follow the trails on the left.

![For each sighting, how far it lies in the picture from where the solved camera would put it, against its distance from that camera: a middle value of 64 px within half a metre, 11 px beyond one metre](docs/run_20261127/agreement.png)

What this run did not do well. If every sighting agreed on one camera, each would
lie where that camera puts it. Beyond a metre they do, to a middle value of 11 px;
within half a metre they are 64 px off. A few centimetres between the phone's
screen and the tracked hand are a large angle close to the camera, and that gap is
the likely reason. The solver has since been taught to solve the gap along with the
camera; that has not yet been tried on real sightings.

The pictures are made by `python picture_run.py runs\<stamp>` from what the run
saved. For the first minute of the run's pictures, and for the last 77 seconds,
the headset reported the wand at one fixed point: it was not moving with the
phone. The 1,663 pictures placed while the wand stood still, nearly all of them in
those two stretches, are left out of the first and third pictures (832 of the
run's 834 cells are drawn). The run's own files stay on the computer that made it;
only these pictures are kept here.

## The lamp: Mann's way

In Mann's method the light itself is the display. His 1975 bulb is always slightly
on and goes to full where the camera sees it; his 2014 wand shows a green "test
colour", steps through light patterns, and switches each lamp the camera sees to a
second colour ("The Sightfield", CVPR Workshops 2014; "Metaveillance", CVPR
Workshops 2016). A long exposure from a second camera keeps the result.

Here a phone is the lamp. Open the lamp page on it and hold the screen towards the
camera under test:

- the screen blinks about five times a second, in a rhythm the PC knows. It always
  blinks a blue **probe**: dim to the eye, plain to a camera, so the lamp "always
  glows a little" and can always be found;
- the PC looks for that rhythm in the camera's blue pictures: a place counts as
  "the lamp is seen here" only when it went bright, dark, bright, dark in step
  with it, so a bright window, somebody walking past or a lamp being switched on
  is not mistaken for it;
- **the feedback loop**: the lamp's red and green light is set by what the camera
  gets of that same light (in its green pictures):
  `brightness = floor + green response / critical`. What the camera sees of the
  lamp raises the lamp, which the camera then sees more of. Away from the camera,
  or outside its view, the lamp stays a dim blue; where the camera's response per
  unit of lamp light passes `critical`, the loop runs away and the lamp goes to
  full white. That is Mann's bulb.

So a long exposure of the phone being carried about shows a dim blue trail where
the camera sees little or nothing of it and a bright white one close in front of
the camera, while the headset keeps the seen and not-seen places in three
dimensions.

`--feedback graded` sets the brightness from the response on a log scale with no
loop (a gentler slope with distance); `--feedback off` keeps the lamp at full
white. While it runs, the loop can be changed without a restart, for example
`http://localhost:8097/set?critical=500000` (a lower number makes the lamp run up
to full farther from the camera), `?floor=0.1`, `?probe=0.5`, `?mode=graded`.

## Run it

    .\start_metaveil.ps1                      a made-up camera: first try, no light needed
    .\start_metaveil.ps1 -Camera 0            the laptop's webcam, a phone as the blinking lamp
    .\start_metaveil.ps1 -Camera 0 -Photo     the same, and keep a long exposure from the webcam
    .\start_metaveil.ps1 -Camera 0 -Lamp none -Preview    the webcam and a plain steady light
    .\start_metaveil.ps1 -Camera rtsp://...   any stream OpenCV can open
    .\start_metaveil.ps1 -NoHeadset           only the pages on this computer

The headset must be on adb (USB, or `adb connect <ip>:5555`). The script forwards
the port and opens `http://localhost:8097/` in the Quest Browser; put the headset
on and press **Enter passthrough**. The same address on the computer shows the
veillogram as it is made.

In the headset: trigger (or a pinch of the wand hand) pauses, hold A for a second
clears, B saves. Stop with Ctrl-C (the run is saved) or `New-Item STOP_METAVEIL`.

## With the phone as the lamp

1. Start with `-Camera 0`. The program prints the lamp's address, for example
   `http://192.168.1.20:8097/lamp`. Open it on a phone on the same Wi-Fi, turn the
   phone's brightness all the way up and press **Start the lamp**. If the screen
   dims or locks after a while, set the phone's auto-lock to "never" for the
   session.
2. Hold the phone so that it moves with the wand: together with the right
   controller in one hand is the surest. The headset tracks the controller, not
   the phone, so the dots are right to about the size of the phone.
3. Hold the screen still towards the camera under test for two seconds: with the
   laptop's webcam that means the phone's screen faces the laptop, and the wearer
   looks at the back of the phone. The headset panel and the computer's page say
   "looking for the lamp's rhythm" and then "seen".
4. Sweep slowly, about a hand's width a second, near and far, in and out of the
   view. The screen must face the camera: turned away, it reads as "not seen".
   The camera is solved once 60 sightings are spread through depth. Work mostly
   a metre or more from the camera, and turn the wrist a little as you go: the
   gap between the phone and the tracked hand is solved with the camera, and it
   shows only as the hand turns. No pyramid is drawn while the sightings disagree
   on one camera by more than 5 % of the picture's width.

The lamp flashes about five times a second. Do not use it near anybody for whom
flashing light is a problem.

While the program runs, the webcam is on a fixed short exposure and a fixed white
balance (left on automatic, this laptop's webcam drops to 15 pictures a second in
a dim room and changes its exposure and colours as the lamp blinks). Both are put
back on automatic when the program stops. If a run is killed and the webcam stays dark in other programs:

    python metaveil.py --restore-camera 0

## The photograph

- `-Photo` keeps the brightest value every pixel of the webcam's picture ever had
  and saves it with the run as `long_exposure.png`. This is a long exposure from
  the camera under test's own place: the lamp's trail in its own picture.
- Mann's photograph is taken from the side by a second camera. Film the session
  with one (another phone, a tablet) in a dim room and run
  `python longexp.py film.mp4`.

## When the pyramid's tip sits beside the real camera

If the lamp is not exactly at the tracked point, every position is off by that gap
and so is the solved camera; the pictures cannot show it, because a camera moved
along with the points explains them just as well. The wearer can. To move a saved
run by what was seen:

    python shift_run.py runs\<stamp> --right-cm 5          the wearer's own right, facing the camera
    python shift_run.py runs\<stamp> --pixels 54           the same, given as pixels at the lamp's usual distance

## With a steady light instead (`-Lamp none`)

- Fix a small bright light to the front of the right controller. It should be
  visible from all sides (a bare LED, or a light under a bit of white plastic).
- Tell the program where the light sits in the controller's pointing frame, in
  metres (right, up, back): `-Offset "0,0.02,-0.04"`. The default is 3 cm in front.
- For the first two seconds keep the light out of the camera's view: the program
  learns the scene without it. `-Preview` shows the camera's picture with a ring
  on the light, so the thresholds (`--bright`, `--rise` in `metaveil.py`) can be set.

## What a run leaves

`runs\<stamp>\`: `samples.csv` (every picture judged: seen or not, response, pixel,
place), `veillogram.ply` (the cells, coloured), `poses.csv` (the wand itself, so a
run can be solved again), `head.csv` (where the wearer stood), `session.json` (the
solved camera, the light's solved place on the wand, the delay, the settings). No picture from the
camera under test is stored or sent, unless `-Photo` is given.

`python picture_run.py runs\<stamp>` draws a saved run as three pictures (the cells
in the room, the lamp in the camera's own picture, and how well the sightings agree
on one camera) into `runs\<stamp>\pictures`, or into `--out <folder>`. It needs
matplotlib, and prints the numbers the pictures show.

## What has been checked

`python gate.py --live` (anaconda python), 72 checks. All but the last three groups
are against a made-up camera whose answer is known.

- Steady light, clean session: camera placed to 0.05 cm, field of view to 0.01 deg.
- Steady light, rough session (light 2.4 cm from where the program is told, 3 mm
  tracking noise, 4 ms clock jitter, 4 % false sightings): the light's place on the
  wand is solved to 0.05 cm and the camera to 0.13 cm.
- Blinking phone lamp with its own clock, a 60 Hz screen 30 ms late, pictures
  arriving 70 ms late with jitter and 2 % dropped, while a walker, a television
  changing 12 times a second and wavering room light share the picture: rhythm
  found in 1.8 s, 97 % of pictures seen while the lamp is in the view, 100 % not
  seen outside it, camera placed to 0.1 cm.
- The feedback loop on that lamp: full brightness nearer than the loop's own
  distance, 0.11 of full beyond 1.6 times that distance (floor 0.06).
- The phone put away for three minutes with that television in view: 1.3 % of the
  pictures are wrongly called seen. A real television changes far less often.
- No lamp in the room at all: nothing is called seen.
- The server, a wand over the socket on a different clock, the page in Chrome,
  the headset code driven by a stand-in controller, and the lamp page in Chrome:
  found by its rhythm, and brighter near the made-up camera than far from it.
- **On the headset** (27 Nov 2026, made-up camera, the wearer's right index
  fingertip as the wand): passthrough started, 90 poses a second, camera solved
  to 0.04 cm.
- **The real webcam, no lamp** (27 Nov 2026): fixed exposure gives 31 pictures a
  second; in 45 s of the real room nothing was called seen.
- **The real webcam and an iPhone as the lamp** (27 Nov 2026, the earlier lamp:
  full green, white while seen, no brightness loop): the lamp page ran at 60
  frames a second and kept the screen on; the webcam's picture swung about 70
  grey levels with the blink; the rhythm was found and held for 7 minutes, 2,044
  sightings, 834 cells (the lamp moved with the tracked hand for 3.7 of those
  minutes: 1,721 sightings). The camera was not solved well in that run: the
  sightings disagreed by 54 px, about 4 cm between the phone's screen and the
  tracked hand, worst within half a metre of the camera; from 1 to 1.5 m they
  agreed to 11 px. The solver has since been given the gap to solve and a refusal
  above 32 px. The pictures at the top of this page are of this run.

## What has not

- The feedback loop has not run with a real phone and the real webcam: where it
  runs up to full depends on `critical`, guessed from the run above.
- The solved gap between phone and hand, and the camera it gives, have not been
  tried on real sightings.
- The controller as the wand, its buttons and its buzz have not been confirmed on
  the headset.
- `-Photo` gave a washed-out picture in the real run: the phone, close to the
  webcam at full brightness, flooded most of the frame.

## Limits to keep in mind

- Mann's first lamp lit up through a feedback loop in the hardware. Here the loop
  goes through the PC and takes about half a second a turn, so the lamp takes a
  second or so to run up or die down, and lags a quick sweep; the headset's dots
  are put where the lamp was, not where it is.
- The camera must be one whose pictures the PC can read. A camera that cannot be
  read needs a stand-in camera put in its place (Mann's third scenario).
- "Not seen" means the rhythm did not show above the noise, not a physical zero.
- In front of a window bright enough to saturate the camera, nothing can be seen.
- A dot is placed in the headset session's own frame. Recentring, or a new session,
  starts a new frame: make one veillogram per session.
- The pages are served without a password to whoever is on the same network while
  the program runs with a phone lamp.
