"""Receive one run's checkpoint ZIPs over HTTPS through a temporary tunnel."""

import argparse
import hashlib
import hmac
import io
import json
import re
import secrets
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def serve(args):
    prefix = args.prefix.rstrip("/") + "/"
    pattern = re.compile(re.escape(prefix) +
                         r"(?:checkpoints/(?:chunk-\d+\.json|run_config\.json)|"
                         r"spadl\.xlsx|actions\.csv|events\.json|spadl\.notes\.json)")
    token = secrets.token_urlsafe(32)
    last_digest = None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, message):
            body = message.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            nonlocal last_digest
            if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                self.reply(403, "Forbidden")
                return
            if self.path == "/finish":
                self.reply(200, "Finished")
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if self.path != "/backup":
                self.reply(404, "Unknown endpoint")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 20_000_000:
                    raise ValueError("Invalid request size")
                payload = self.rfile.read(size)
                with ZipFile(io.BytesIO(payload)) as backup:
                    entries = backup.infolist()
                    if (not entries or len({entry.filename for entry in entries}) != len(entries)
                            or sum(entry.file_size for entry in entries) > 50_000_000
                            or any(not pattern.fullmatch(entry.filename) for entry in entries)):
                        raise ValueError("Unexpected archive contents")
                    if not any(entry.filename == prefix + "checkpoints/run_config.json" for entry in entries):
                        raise ValueError("Missing run configuration")
                    if backup.testzip():
                        raise ValueError("Invalid archive checksum")
            except (OSError, ValueError, BadZipFile):
                self.reply(400, "Invalid checkpoint bundle")
                return
            digest = hashlib.sha256(payload).hexdigest()
            if digest != last_digest:
                stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
                destination = args.downloads / f"spadl-backup-{stamp}-relay-{digest[:12]}.zip"
                pending = destination.with_suffix(".tmp")
                pending.write_bytes(payload)
                pending.replace(destination)
                last_digest = digest
                print(f"Received {destination.name} ({size} bytes)", flush=True)
            self.reply(202, "Checkpoint received")

    with HTTPServer(("127.0.0.1", 0), Handler) as server, args.tunnel_log.open("w", encoding="utf-8") as log:
        tunnel = subprocess.Popen([str(args.tunnel_bin), "tunnel", "--no-autoupdate", "--protocol", "http2",
                                   "--url", f"http://127.0.0.1:{server.server_port}"],
                                  stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 60
            while tunnel.poll() is None and time.monotonic() < deadline:
                match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", args.tunnel_log.read_text(encoding="utf-8"))
                if match:
                    args.connection.write_text(json.dumps({"url": match.group(0), "token": token}), encoding="utf-8")
                    break
                time.sleep(1)
            else:
                raise RuntimeError("Temporary HTTPS tunnel did not start")
            print("Checkpoint relay ready.", flush=True)
            timer = threading.Timer(args.hours * 3600, server.shutdown)
            timer.daemon = True
            timer.start()
            server.serve_forever()
            timer.cancel()
        finally:
            tunnel.terminate()
            tunnel.wait(timeout=15)
            args.connection.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--tunnel-bin", required=True, type=Path)
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--tunnel-log", required=True, type=Path)
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--hours", type=float, default=10)
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
