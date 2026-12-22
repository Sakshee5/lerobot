"""Serve one SO-101 deployment through the shared loopback protocol."""

import argparse
from pathlib import Path

import yaml
from behavior_adapter import RobotServer, write_manifest

from ..backends.hardware import read_park
from .profile import load_profile


def main() -> None:
    """Describe providers offline or open a local service for the controller."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    park = commands.add_parser("read-park", help="Read supported joint positions with torque off")
    park.add_argument("--port", required=True, help="Serial device path")
    park.add_argument("--robot-id", required=True, help="LeRobot calibration ID")
    check = commands.add_parser("check")
    check.add_argument("profile")
    check.add_argument("--output", help="Save a portable offline manifest")
    serve = commands.add_parser("serve")
    serve.add_argument("profile")
    serve.add_argument("--port", type=int, default=8764)
    serve.add_argument("--viewer-port", type=int, default=8766)
    serve.add_argument("--no-viewer", action="store_true")
    serve.add_argument("--measurements", type=Path, help="Append physical motion measurements to a JSONL file")
    args = parser.parse_args()
    try:
        if args.command == "read-park":
            print(yaml.safe_dump({"park_ticks": read_park(args.port, args.robot_id)}, sort_keys=False), end="")
            return
        viewer = args.viewer_port if args.command == "serve" and not args.no_viewer else None
        if viewer is not None and (viewer == args.port or not 0 < viewer <= 65535):
            raise ValueError("Choose a valid viewer port distinct from the service port")
        measurements = args.measurements if args.command == "serve" else None
        providers = load_profile(args.profile, viewer_port=viewer, measurements=measurements)
        robot, config = args.profile.split("/")
        if args.command == "check":
            write_manifest(args.output, robot, config, providers)
            return
        with RobotServer(robot, providers, args.port, config=config) as host:
            print(f"READY {args.profile} on 127.0.0.1:{host.server_address[1]}", flush=True)
            host.serve_forever()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        parser.exit(1, f"FAILED {exc}\n")


if __name__ == "__main__":
    main()
