# SO-101 SDK

This standalone Python package contains a kinematic SO-101 follower, a read-only browser viewer and a Behavior Controllers adapter. Use an editable install so the viewer can serve local model files and npm modules. Simulation needs no LeRobot import or physical device. An optional SDK backend can drive a calibrated LeRobot follower.

Keep this `lerobot` checkout next to a folder named `behavior_controllers`. The SDK resolves `../../behavior_controllers/behavior_adapter` relative to `lerobot/so101_sdk`. Run `uv sync --locked --dry-run` there to check the layout without installing packages. Follow the [controller setup](https://github.com/Sakshee5/robot-behavior-controllers/blob/main/docs/so101.md) for detector models and voice. The two projects share the independently installable `behavior_adapter` package and communicate over loopback. Each runs in its own environment.

Open PowerShell in `lerobot/so101_sdk`. The SDK and its adapter share `so101_sdk/.venv`. The first `uv run` installs the SDK and the shared `behavior_adapter` package from the neighboring controller checkout. This development dependency stays out of native library installations. For a [physical follower](#optional-physical-follower), skip simulator setup. For simulation, prepare the viewer once.

```powershell
uv run python sim/setup_model.py
npm.cmd --prefix sim ci --ignore-scripts
```

Start the simulator service from the same folder.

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

By default Neutral points the gripper 10° below level. The `robot-with-camera` profile can override the physical roll and tilt for a particular mount. Fixed webcam aiming still uses a level center. The shared `nod` operation snaps the gripper once, holding the measured arm angles and restoring the initial jaw opening. Keep the jaws clear.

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

Use [so101/robot-base](adapter/profiles/so101/robot-base.yaml) in both terminals. This profile exposes only the arm. It needs no simulator assets, webcam, audio devices or API key. Use `so101/laptop` in both terminals to return to simulation.

From `lerobot/so101_sdk`, use Python 3.12 and the hardware extra. [Calibrate the follower](https://huggingface.co/docs/lerobot/main/en/so101#calibrate) with LeRobot first. Substitute your port and chosen ID in the example.

```sh
uv run --extra hardware lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=desk_arm
```

### Teach the supported parking pose

With motor power disconnected, secure the unloaded arm on a fixed cradle that bears its weight, with clearance for the wrist and opening jaws. Check clearance for startup, gestures and the path through Droop to the support, including cables. Leave the support in place throughout the session. With everyone clear, power the board and read the stationary encoders. Replace the example port and ID with your own.

```sh
uv run --extra hardware robot read-park --port /dev/ttyACM0 --robot-id desk_arm
```

This command checks calibration, position mode, motor status, stability and disabled torque. It only reads the bus. Create the Git-ignored `adapter/profiles/so101/robot-base.local.yaml` beside `robot-base.yaml`. Paste the printed `park_ticks` mapping under `arm`, indented two spaces. Keep the same calibration, ID and physical support. Repeat the measurement if any of them change.

```yaml
arm:
  port: <serial port>
  robot_id: <LeRobot calibration ID>
  park_ticks:
    shoulder_pan: <raw count>
    shoulder_lift: <raw count>
    elbow_flex: <raw count>
    wrist_flex: <raw count>
    wrist_roll: <raw count>
    gripper: <raw count>
```

Run `uv run --extra hardware robot check so101/robot-base` to validate the settings offline. It does not open the serial port. Machine settings stay out of the manifest.

### Start and stop Studio

Start `uv run --extra hardware robot serve so101/robot-base`. Wait for `READY`, then run `uv run behaviors serve so101/robot-base` from `behavior_controllers`. **Connecting the controller starts motion.** The unloaded arm can start in any stationary pose within its calibration with torque off. Verify a clear path to Neutral before connecting. The SDK checks the motor status and position mode, validates the shutdown targets, and sends the measured pose as the first target. This first write can already enable torque. The SDK verifies the targets and checks that the arm stayed still before proceeding to Neutral. The servos hold the last target between gestures. The software cannot detect obstacles or self-collisions.

Stop the controller first with Ctrl+C. Closing the browser leaves the controller running. A normal session close cancels active motion, follows the two Droop keyframes at parking speed and continues to the taught `park_ticks` pose, independent of the startup pose. Before releasing torque the SDK checks five times over at least 0.2 seconds that every joint is within 11 encoder counts of park and within two counts of the initial settling reading. The arm provider requests a 90-second close timeout to cover all three parking segments and verification. Wait for parking and controller exit before stopping the SDK. The Studio Droop button alone keeps torque on.

The readings verify joint position only. **The support must be in place and bearing the arm at park.** Encoders cannot detect a missing or displaced support.

Startup and parking use the same cubic interpolation as Studio gestures, with a peak speed of 18 model degrees per second. The SDK targets 56 updates per second during travel, including time spent reading feedback and writing commands. It skips missed deadlines to avoid bursts of commands.

Above 1.25° of tracking error, the SDK gradually slows all six axes together. It filters speed changes over 100 ms and limits each step to the remaining margin below 2° of error. At 2° it waits for feedback. Error above 5° immediately faults the transition.

Each transition starts with its planned duration plus two seconds to reach the final command. During startup only, each 0.1° reduction in the worst remaining error gives the arm at least two seconds to keep advancing, up to 17 seconds of total travel. Parking keeps its original deadline.

After the final command, the SDK looks for five consecutive readings within 1° on every axis. If the elbow has moved toward Neutral but holds slightly short after two seconds, startup also accepts up to 1.5° of elbow error. All five readings must then meet the Neutral limits and stay within 0.18° of the first sample. The other joints still require 1°. The physical Neutral flag uses those same angular limits. Parking always requires the full 1° check.

### Gesture feedback and recovery

At the end of a gesture segment the physical arm advances immediately when all six joints are within 1° of the target. For errors up to 1.5°, the SDK also accepts five or more stable readings spanning at least 80 ms. Readings must stay within 0.18° of the first sample, with no gaps over 100 ms. The SDK checks motor status, torque, position mode and calibration before accepting the offset.

The SDK compares consecutive targets joint by joint. An axis with a changed target that starts more than 1.5° away and finishes outside 1° must move at least 0.1° closer. An unchanged joint or one already within tolerance can stay still. A repeated pose, such as the lean in Curious, counts stable readings during the hold and still runs for its full duration.

Cancelling an active gesture requests a hold at the measured pose. Before reporting cancellation the SDK checks the motor state and compares five encoder readings with the goal registers and the first reading, within two counts. A failed check faults the arm and blocks handoff to another gesture.

A stable miss of up to 2° that meets the applicable progress checks fails only the gesture at its deadline if the arm can confirm a hold. The SDK holds the measured position and verifies five raw readings against the hold target and the first reading, within two encoder counts. If those checks pass, the next gesture and normal shutdown remain available. A stall, unstable timeout, larger error, failed motor check, driver failure during playback or unverified hold faults the session and blocks automatic parking. Keep clear and arrange supported recovery in that case.

If the arm faults or cannot verify parking, the SDK reports an error and does not intentionally release a suspended arm. **Torque may remain on even after the connection closes.** Keep clear, use the physical stop if necessary, and arrange supported recovery before restarting. Power loss, a broken link or a killed process can prevent parking.

### Measure a physical session

From `lerobot/so101_sdk`, start the SDK with an output path in an existing directory. The following command uses the ignored build directory.

```sh
mkdir -p build
uv run --extra hardware robot serve so101/robot-base --measurements build/motion.jsonl
```

The SDK opens the file in append mode when the controller opens the arm session, before enabling torque. Use the normal controller command and shutdown sequence above. The trace uses existing feedback and commands, with no additional motor I/O. Each JSON line records one event.

- `start` gives the gesture or transition name and its planned duration. Startup, the two shutdown Droop segments and the final move to park have separate records.
- `read` and `write` include elapsed seconds, follower call time in milliseconds and the six joint angles in model degrees. Writes use the targets LeRobot reports sending. Call times include driver overhead and any retries. They exclude separate status and torque checks.
- `keyframe` compares the goal with the feedback that satisfied it. `wait_s` counts the extra time between the first poll due at the endpoint and confirmation, including the settling checks for startup and parking.
- `end` reports completion, cancellation or failure, elapsed and planned seconds, command rate and longest gap, mean read and write times, and peak absolute joint error against the most recent command. A peak during motion differs from the error at a settled keyframe. A completed park move still requires separate raw position verification before torque release.

The SDK flushes the trace after each motion. An invalid output path prevents connection. A write failure during the session disables logging and leaves the motor lifecycle running.

### Native Python API

The adapter uses `so101_sdk.backends.hardware.open_hardware(port=..., robot_id=..., park_ticks=...)`. Pass `measurements=Path("motion.jsonl")` to record a trace. You can also use this context manager independently of Behavior Controller. It yields the same `Arm` API as simulation.

- Supply the port and ID of an already calibrated follower. The SDK checks for six stored calibration entries before connecting and checks the driver's calibration match after connecting.
- The SDK checks each keyframe against the degree interval from LeRobot's saved encoder endpoints and motor resolution. The simulator's joint limits apply only to simulation. Encoder travel alone cannot establish mechanical clearance.
- Omitting `max_relative_target` uses LeRobot’s default (`None`). Gesture targets follow the simulator’s interpolation and timing without a per-command cap. A positive value opts into a limit in degrees or gripper percentage points per command.
- Poll regularly to send interpolated targets. State reads never advance physical motion. A polling gap longer than 100 ms advances the trajectory by at most 100 ms to avoid a sudden jump on resume. If a limit is configured, each step scales the axes together. A segment gets its planned duration plus two seconds, extended while feedback closes the remaining gap. Physical playback reports elapsed time, which can exceed the simulator duration. Cancellation holds the measured pose. See [Gesture feedback and recovery](#gesture-feedback-and-recovery) for the keyframe checks and fault handling.

Physical motion and stopping are unverified. Before playing gestures on a real arm, verify joint directions, range mapping, timing, feedback and stop behavior on the bench. A software hold requires a working connection.

## Wrist camera

[so101/robot-with-camera](adapter/profiles/so101/robot-with-camera.yaml) reuses the calibrated follower and park pose in `robot-base.local.yaml`. Add a Git-ignored `adapter/profiles/so101/robot-with-camera.local.yaml` with a `camera` mapping and an explicit `device` (OpenCV index or Linux V4L path). Run `uv run --extra hardware robot check so101/robot-with-camera` to validate the profile offline. See the [controller guide](https://github.com/Sakshee5/robot-behavior-controllers/blob/main/docs/so101.md#wrist-camera-on-the-physical-follower) for calibration and startup. **Connecting the `robot-with-camera` controller enables automatic gestures in addition to the startup motion.**

Optional `camera.neutral_roll_deg` (−90 to +90, default 0) and `camera.neutral_down_deg` (0 to 25, default 10) set the `robot-with-camera` profile's physical Neutral for startup, wake, manual returns and greetings. Viewed from behind the arm looking along the gripper, −90 rolls clockwise. The separate `camera.roll_deg` describes the fixed sensor mounting angle for aiming. It does not command a joint or rotate the pixels. Restart the SDK to reload local settings.

The wrist provider exposes `camera.rgb` and `capture_frame` without audio. Its `motion_resource` identifies the arm output that changes the view. On this profile `look_at` and `greet_image` advertise an `eye_in_hand` aiming point and tolerance. The wrist `look_at` handle supports `retarget(point)` while running. Poll continuously and update the same handle only with fresh camera samples. Each destination is bounded relative to measured joints. The arm eases to a stop at the last destination if updates cease. Send `greet_image` only after aligning the face. The SDK snaps twice at the measured bearing and returns to Neutral.

An optional `camera.resolution` pair such as `[1280, 960]` requests a capture size on every open. The wrist camera must deliver a frame at startup. During operation the Linux reader requests MJPEG and reopens the configured device after a failed read or one second of silence. Reopen attempts back off from 0.25 to 4 seconds. Use a stable V4L device link so the reader can find the same camera after reconnection. While waiting, `latest("camera.rgb")` raises `BlockingIOError`. Retry after a short delay. The arm session stays open throughout.

## Offline tests

From `lerobot/so101_sdk`, run the suite with simulation alone or include the real LeRobot driver with a mocked serial bus.

```powershell
uv run python -m unittest discover -s tests
uv run --extra hardware python -m unittest discover -s tests
```
