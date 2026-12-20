# SO-101 SDK

This standalone Python package contains a kinematic SO-101 follower, a read-only browser viewer and a Behavior Controllers adapter. Use an editable install so the viewer can serve local model files and npm modules. Simulation needs no LeRobot import or physical device. An optional SDK backend can drive a calibrated LeRobot follower.

Keep this `lerobot` checkout next to `behavior_controllers`. Follow the model and API key setup in `behavior_controllers/docs/so101.md`. Run these commands from `behavior_controllers` in PowerShell. The laptop session uses the webcam and speaker and sends live microphone audio to OpenAI.

```powershell
uv run python ../lerobot/so101_sdk/sim/setup_model.py
Push-Location ../lerobot/so101_sdk/sim
npm.cmd ci --ignore-scripts
Pop-Location
uv run --with-editable ../lerobot/so101_sdk python -m behavior_controllers serve so101/laptop
```

Open [Behavior Studio](http://127.0.0.1:8765/) and try Curious. Press Ctrl+C to stop the session.

## Ownership

- `arm.py` exposes the motion API. `motions.py` defines poses and gestures, and `playback.py` samples them for either backend.
- `backends/` maps model degrees to LeRobot position actions and observations. `sim/` serves the read-only browser viewer.
- `laptop/` owns the webcam, microphone and speaker. A `Laptop` session opens each device on first use and releases it on exit.
- `adapter/__init__.py` registers the providers. `adapter/arm.py` and `adapter/laptop.py` translate controller requests into SDK calls. The controller profile chooses the behaviors and their coordination rules.

## Sleep and wake

Both providers support rest. The arm stops motion and accepts only the sleep and wake poses (`droop` and `neutral`). The laptop closes the camera, microphone and speaker, then reopens each on first use after wake. A new session on the same SDK instance can adopt its rest state. A fresh simulator process starts with a new instance, so the controller profile determines scheduled sleep at startup.

## Motion API

```python
from so101_sdk import Arm

arm = Arm()
handle = arm.start("curious")
print(handle.poll())
print(arm.latest_state())
handle.cancel()
```

Motion is sampled against a monotonic clock. Poll until completion before starting another operation or cancel the current handle to hold its interpolated pose. Sway loops until cancelled. The adapter exposes `arm.state` for diagnostics and `body.posture` for shared behavior checks.

The [SO-101 follower model](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101) is from TheRobotStudio. The setup script downloads its license alongside the assets. All six simulated joint values are angular degrees in the new-calibration URDF frame. The gripper angle is distinct from the normalized opening used by LeRobot.

This model visualizes gestures. It does not simulate collisions, loads or motor dynamics.

## Optional physical follower

The `so101/laptop` adapter always starts the simulator. Hardware is an explicit SDK context, with no automatic port detection or switch based on installed packages. Keep this checkout in a separate Python 3.12 environment for hardware work. Its LeRobot package requires NumPy 2 and filelock 4, while the current controller pins earlier versions. From the LeRobot root, verify the packages without opening a port.

```powershell
uv run --no-project --isolated --python 3.12 --with-editable ".[feetech]" --with-editable ./so101_sdk python -c "from lerobot.robots.so_follower import SO101Follower; from so101_sdk.backends.hardware import open_hardware"
```

The explicit entry point is `so101_sdk.backends.hardware.open_hardware(port=..., robot_id=..., ranges=..., max_relative_target=...)`. It yields the same `Arm` API as simulation. Opening the context calls LeRobot's real `connect(calibrate=False)`, which configures the motors and can change torque. Exiting stops active playback and disconnects. LeRobot disables torque on disconnect by default.

- Supply the port and ID of an already calibrated follower. The SDK checks for six stored calibration entries before connecting and checks the driver's calibration match after connecting.
- Supply one `so101_sdk.backends.JointRange(low_deg, high_deg, at_low, at_high)` per joint. The first two numbers specify the verified travel interval in model degrees. The last two give corresponding LeRobot readings in order, accounting for offsets or reversed axes. Body joints use degrees. The gripper uses normalized opening from 0 to 100. Never substitute the simulator's model limits for measured ranges.
- Choose a positive `max_relative_target` up to 5. LeRobot applies this per command in degrees or gripper percentage points. Speed, torque and collision checks need separate validation.
- Poll regularly to send interpolated targets. State reads never advance physical motion. Playback checks measured positions at completion, with a one-degree model tolerance and a two-second settling allowance. Cancellation requests a hold at the measured pose. A failed command or timeout blocks further motion until a new hardware session.

Physical motion and stopping are unverified. Before playing gestures on a real arm, verify joint directions, range mapping, timing, feedback and stop behavior on the bench. A software hold requires a working connection.

## Offline tests

From `behavior_controllers`, run `uv run --with-editable ../lerobot/so101_sdk python -m unittest discover -s ../lerobot/so101_sdk/tests`. The suite covers playback, cancellation, model limits, mocked follower feedback and laptop sessions. It never connects to motors or laptop devices. To include the real LeRobot follower test with a fake serial bus, run the suite in the hardware environment from the LeRobot root.

```powershell
uv run --no-project --isolated --python 3.12 --with-editable ".[feetech]" --with-editable ./so101_sdk python -m unittest discover -s so101_sdk/tests
```
