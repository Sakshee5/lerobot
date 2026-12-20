"""Serve one SO-101 deployment through the shared loopback protocol."""

import argparse
import json

from behavior_adapter import RobotServer, write_manifest

from . import connect


def main() -> None:
    """Describe providers offline or open a local service for the controller."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("profile")
    check.add_argument("--output", help="Save a portable offline manifest")
    serve = commands.add_parser("serve")
    serve.add_argument("profile")
    serve.add_argument("--port", type=int, default=8764)
    serve.add_argument("--viewer-port", type=int, default=8766)
    serve.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()
    try:
        robot, config = args.profile.split("/")
        viewer = args.viewer_port if args.command == "serve" and not args.no_viewer else None
        if viewer is not None and (viewer == args.port or not 0 < viewer <= 65535):
            raise ValueError("Choose a valid viewer port distinct from the service port")
        providers = connect(robot, viewer, config=config)
        if args.command == "check":
            if args.output:
                write_manifest(args.output, robot, config, providers)
            else:
                print(json.dumps([p.describe() for p in providers], indent=2))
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
