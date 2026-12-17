# Remote web control for the can inspection rig

Adds a browser control panel to the Oct 30 code. Copy these files into the
same folder as `can_tester.py`, `rejector.py` and `can_grading_model.pt`.

| File | Runs on | Job |
|---|---|---|
| `pi_server.py` | Pi | Owns the camera, belt and camera lift; takes commands over TCP |
| `inspection_engine.py` | Pi | The `can_tester.py` inspection loop, headless and start/stop-able |
| `motion.py` | Pi | Belt relays and camera-lift stepper (dry run without GPIO) |
| `web_app.py` + `templates/yards_panel.html` | Any computer on the network, or the Pi | The control page |
| `protocol.py` | Both | Shared TCP message format |

`can_tester.py` is not changed and still runs on its own. Don't run it at the
same time as `pi_server.py`; both want the camera and GPIO 17.

## How it connects

```
browser --HTTP :8000--> web_app.py --TCP :5050 (commands, JSON)--> pi_server.py
                                   <--TCP :5051 (preview JPEG frames)--
```

Inspection always uses the full-resolution frame on the Pi. Only a 960 px
preview at about 12 fps crosses the network.

## Running

On the Pi:

```bash
pip install ultralytics opencv-python numpy gpiozero
python pi_server.py
```

On a laptop on the same network (or on the Pi with `--pi 127.0.0.1`):

```bash
pip install flask opencv-python numpy
python web_app.py --pi <pi-ip-address>
```

Open `http://localhost:8000`, press **Connect**, then **Run program**. Find
the Pi's address with `hostname -I`.

To try everything without the rig (no camera, model or GPIO):

```bash
python pi_server.py --simulate test_images/test_images
python web_app.py --pi 127.0.0.1
```

To require a shared password on the TCP link, set the same value on both
machines before starting: `export CAN_LINK_TOKEN=something-long`.

## Controls

- **Connect / Run program / Stop program**: one button that follows the state.
  Run loads the model and opens the camera (a few seconds the first time).
- **Belt left / right** start the belt in that direction; the center button
  starts or stops it. Switching direction while running stops the motor briefly
  before it reverses.
- **Camera up / down** move only while held. The browser repeats the command
  every 200 ms and the Pi stops the lift if 0.5 s passes without one, so a
  dropped connection can't leave it running.
- **Presets** move the camera so the lens sits 18.5 in above the rim
  (`CAMERA_DISTANCE` in `can_tester.py`): can height + 18.5 in.
- **Pass / Defect** counts come from the inspection engine; Reset counts
  zeroes them.
- Keyboard: arrows for belt and camera, space to start or stop the belt.

## Safety behavior

- Camera loss or a crash stops the belt and shows the fault on the page,
  instead of exiting while cans pass uninspected.
- Stopping the program stops the belt. The page warns if the belt is started
  again without inspection running.
- The rejector only fires while the belt runs toward it (`BELT_FORWARD` in
  `motion.py`). Running the other way is flagged on the page.
- If every control client disconnects, the belt and lift stop
  (`STOP_MOTION_ON_DISCONNECT` in `pi_server.py`).

## Before running on the real rig

The Oct 30 code has no belt or lift hardware yet, so `motion.py` is a
proposal. Check and set, at the top of `motion.py`:

- `BELT_RUN_PIN`, `BELT_DIR_PIN` (relays, active LOW) and which direction is
  `BELT_FORWARD`
- `LIFT_STEP_PIN`, `LIFT_DIR_PIN`, `LIFT_ENABLE_PIN`, `LIFT_STEPS_PER_INCH`,
  `LIFT_UP_IS_DIR_HIGH`, and the soft limits `LIFT_MIN_IN` / `LIFT_MAX_IN`
- `LIFT_START_IN`: there is no limit switch, so the lift assumes it starts at
  this height. Park the camera there before starting `pi_server.py`.
- The 19.2 oz can height (7.40 in is a placeholder)

The chosen pins (5, 6, 13, 19, 26) avoid 17, 22, 23 and 27. GPIO 17 is still
shared by the rejector valve and the green stack light, as noted in the
README.
