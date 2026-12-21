# SO-101 SDK

This standalone Python package contains a kinematic SO-101 follower, a read-only browser viewer and a Behavior Controllers adapter. Use an editable install so the viewer can serve local model files and npm modules. Simulation needs no LeRobot import or physical device. An optional SDK backend can drive a calibrated LeRobot follower.

Keep this `lerobot` checkout next to `behavior_controllers`. Follow the [controller setup](https://github.com/Sakshee5/robot-behavior-controllers/blob/main/docs/so101.md) for detector models and voice. The two projects share the independently installable `behavior_adapter` package and communicate over loopback. Each runs in its own environment.

Open PowerShell in `lerobot/so101_sdk`. The SDK and its adapter share `so101_sdk/.venv`. The first `uv run` installs the SDK and the shared `behavior_adapter` package from the neighboring controller checkout. This development dependency stays out of native library installations. Prepare the simulator once.

```powershell
uv run python sim/setup_model.py
npm.cmd --prefix sim ci --ignore-scripts
```

Start the service from the same folder whenever you want to run the arm.

```powershell
uv run robot serve so101/laptop
```

Wait for `READY`. In a second terminal in `behavior_controllers`, run `uv run behaviors serve so101/laptop`. Open [Behavior Studio](http://127.0.0.1:8765/) and try Curious. [Explorer](http://127.0.0.1:8765/explorer) shows the complete behavior profile. The laptop session uses the webcam and speaker and sends microphone audio to OpenAI while awake. Stop the controller and then the service with Ctrl+C. The service listens on port 8764. The simulation viewer listens on 8766 while an arm session is open. Pass `--no-viewer` to run headless.

## Inspect the profile offline

From `lerobot/so101_sdk`, run this command to see both providers without starting the viewer or opening any devices.

```powershell
uv run robot check so101/laptop
```

The `providers` list contains the arm and laptop descriptions. Append `--output ../../behavior_controllers/profiles/so101/laptop.manifest.json` to refresh the same document for offline Explorer. Live discovery also includes the simulator URL when the viewer is enabled.

## Ownership

- `arm.py` exposes the motion API. `motions.py` defines poses and gestures, and `playback.py` samples them for either backend.
- `backends/` maps model degrees to LeRobot position actions and observations. `sim/` serves the read-only browser viewer.
- `laptop/` owns the webcam, microphone and speaker. A `Laptop` session opens each device on first use and releases it on exit.
- `adapter/profile.py` builds providers with `load_profile("so101/laptop")`. `adapter/service.py` serves them over loopback. Clients use `behavior_adapter.connect("so101", config="laptop")`. `adapter/arm.py` and `adapter/laptop.py` translate controller requests into SDK calls. The controller profile chooses the behaviors and their coordination rules.

## Shared schemas

Both providers use `behavior_adapter.schemas` for image points, posture, gestures, camera frames and audio. A manifest identifies shared inputs by ID. For example, call `schemas.parameters(operation)` on the `look_at` descriptor to inspect its accepted fields. The service checks shared payloads while the SDK owns gesture trajectories, device access and calibration.

The diagnostic `so101-state.v1` stream is specific to the arm. Shared behaviors can use `body.posture` instead. The native `so101_sdk.Arm` API runs independently of the adapter package.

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

`arm.start("spin")` turns the base and rolls the wrist together for three cycles. Each cycle goes to (+54°, +90°), then (−54°, −90°), then back to the starting angles. These are gesture targets. Shoulder lift, elbow flex, wrist flex and jaw opening stay fixed.

This model visualizes gestures. It does not simulate collisions, loads or motor dynamics.

## Optional physical follower

The [SDK adapter profile](adapter/profiles/so101/laptop.yaml) defaults to `arm: {type: simulated}`. The controller's separate behavior profile stays the same. The adapter reads the SDK profile on startup. Only a physical session imports LeRobot and opens the configured port. The viewer is exclusive to simulation.

Use the SDK service's Python 3.12 environment with the optional hardware extra and this LeRobot checkout. Validate the profile from `lerobot/so101_sdk` without opening any devices.

```powershell
uv run --extra hardware robot check so101/laptop
```

Calibrate the follower with LeRobot first, using the ID and port for your device. For example, substitute your values in `uv run --extra hardware lerobot-calibrate --robot.type=so101_follower --robot.port=COM4 --robot.id=desk_arm`. Follow the [SO-101 calibration guide](https://huggingface.co/docs/lerobot/main/en/so101#calibration-video). Use the same LeRobot calibration directory and robot ID when running the SDK.

For hardware, replace only the `arm` mapping in the SDK profile. Use your actual deployment values. These placeholders deliberately cannot run a robot.

```yaml
arm:
  type: lerobot
  port: <serial port>
  robot_id: <LeRobot calibration ID>
  max_relative_target: <verified numeric limit>
```

Remove the old `calibration` key if upgrading. The SDK reads the calibration through LeRobot when the session opens. There is no separate ranges file. The five arm joints use LeRobot degrees directly. The gripper converts the model's −10° to 100° jaw interval to LeRobot's 0 to 100 opening scale. Verify joint directions and zero positions before enabling automatic gestures, especially if a previous mapping used offsets or reversed axes.

The offline `check` command validates settings only. Keep the edited hardware profile out of commits. Restore `arm: {type: simulated}` to switch back. The laptop camera and audio configuration stays in place.

After bench validation, replace `check` with `serve` and restart. A live session can trigger autonomous gestures, sleep transitions and audio capture. Opening the arm calls LeRobot's `connect(calibrate=False)`, which configures motors and can change torque. Closing the session stops active playback and disconnects. LeRobot disables torque on disconnect by default.

### Native Python API

The adapter uses `so101_sdk.backends.hardware.open_hardware(port=..., robot_id=..., max_relative_target=...)`. You can also use this context manager independently of Behavior Controller. It yields the same `Arm` API as simulation.

- Supply the port and ID of an already calibrated follower. The SDK checks for six stored calibration entries before connecting and checks the driver's calibration match after connecting.
- The SDK checks each keyframe against the degree interval from LeRobot's saved encoder endpoints and motor resolution. The simulator's joint limits apply only to simulation. Encoder travel alone cannot establish mechanical clearance.
- Choose a verified positive `max_relative_target`. LeRobot applies this per command in degrees or gripper percentage points. Speed, torque and collision checks need separate validation.
- Poll regularly to send interpolated targets. State reads never advance physical motion. Playback checks measured positions at completion, with a one-degree model tolerance and a two-second settling allowance. Cancellation requests a hold at the measured pose. A failed command or timeout blocks further motion until a new hardware session.

Physical motion and stopping are unverified. Before playing gestures on a real arm, verify joint directions, range mapping, timing, feedback and stop behavior on the bench. A software hold requires a working connection.

## Offline tests

From `lerobot/so101_sdk`, run the suite with simulation alone or include the real LeRobot driver with a mocked serial bus.

```powershell
uv run python -m unittest discover -s tests
uv run --extra hardware python -m unittest discover -s tests
```
