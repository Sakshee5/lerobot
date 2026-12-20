"""Read-only loopback visualization of the current simulation."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from ..arm import Arm

ROOT = Path(__file__).resolve().parent
TYPES = {".html": "text/html", ".js": "text/javascript", ".urdf": "application/xml", ".stl": "model/stl"}


@contextmanager
def viewer(arm: Arm, port: int | None) -> Iterator[None]:
    if port is None:
        yield
        return
    for asset in ("model/arm.urdf", "node_modules/three/build/three.module.js", "node_modules/urdf-loader/src/URDFLoader.js"):
        if not (ROOT / asset).is_file():
            raise RuntimeError(f"Missing {asset}. Run sim/setup_model.py and npm ci in sim per so101_sdk/README.md.")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            name = urlsplit(self.path).path.lstrip("/") or "index.html"
            if name == "state":
                data = json.dumps(arm.latest_state()[1]).encode()
                mime = "application/json"
            else:
                path = (ROOT / name).resolve()
                mime = TYPES.get(path.suffix.lower())
                if not mime or not path.is_relative_to(ROOT) or not path.is_file():
                    self.send_error(404)
                    return
                data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store" if name == "state" else "no-cache")
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join()
