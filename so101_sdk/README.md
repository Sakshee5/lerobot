# SO-101 SDK

This standalone Python package contains a kinematic SO-101 follower, a read-only browser viewer and a Behavior Controllers adapter. Use an editable install so the viewer can serve local model files and npm modules. No LeRobot import or physical device is required for motion playback.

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

- `arm.py` and `sim/` implement the native motions and viewer.
- `laptop/` owns the webcam, microphone and speaker. A `Laptop` session opens each device on first use and releases it on exit.
- `adapter/` describes these capabilities to the controller and maps requests to the SDK. The controller profile chooses the behaviors and their coordination rules.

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

This model is for visualizing gestures. It has no collision, load or motor simulation. Do not replay these targets directly on a physical arm. A hardware backend needs calibrated conversions, measured feedback, motion constraints and verified stop behavior.

From `behavior_controllers`, run `uv run --with-editable ../lerobot/so101_sdk python -m unittest discover -s ../lerobot/so101_sdk/tests` to check playback, cancellation, model limits and laptop sessions with fake devices.
