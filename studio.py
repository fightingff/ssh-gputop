"""Read-only loopback dashboard. Only a per-run path can reach the four assets or live data."""
import asyncio
import json
import math
import re
import secrets
import time
from collections import defaultdict
from pathlib import Path

_ASSETS = {"index.html": "text/html", "studio.css": "text/css",
           "city.js": "text/javascript", "studio.js": "text/javascript"}
_HEADERS = (
    "Connection: close\r\n"
    "Cache-Control: no-store\r\n"
    "Referrer-Policy: no-referrer\r\n"
    "X-Content-Type-Options: nosniff\r\n"
    "X-Frame-Options: DENY\r\n"
    "Cross-Origin-Resource-Policy: same-origin\r\n"
    "Cross-Origin-Opener-Policy: same-origin\r\n"
    "Content-Security-Policy: default-src 'none'; script-src 'self'; connect-src 'self'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'none'\r\n"
)


def _number(value):
    return value if type(value) in (float, int) and math.isfinite(value) and value >= 0 else None


def _label(value):
    # Only names, never paths, control sequences, or raw device identifiers.
    if (not value or not value.isprintable() or re.search(r"[/\\<>]", value) or
            re.search(r"\b(?:GPU-|MIG-)?[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", value, re.I)):
        return "未知"
    return value[:256]


def snapshot(monitor, args):
    """Project only display fields. One instant determines freshness for every node."""
    now = time.monotonic()
    nodes = []
    for node in monitor.nodes:
        sample = node.current if node.fresh_at(now) else None
        state = "online" if sample else "stale" if node.current else "offline" if node.error else "pending"
        metrics = sample.telemetry if sample else None
        cards = []
        nodes.append({"host": _label(node.host), "state": state,
                      "partial": bool(sample and (sample.gpu_warning or sample.warning)),
                      "cpu": _number(metrics.cpu) if metrics else None,
                      "ramUsed": _number(metrics.ram_used) if metrics else None,
                      "ramTotal": _number(metrics.ram_total) if metrics else None, "gpus": cards})
        if not sample:
            continue

        groups = defaultdict(list)
        for proc in sample.processes:
            if not args.user or proc.user == args.user:
                groups[proc.uuid].append({"pid": proc.pid, "user": _label(proc.user),
                                          "memory": _number(proc.memory)})
        for gpu in sorted(sample.gpus, key=lambda g: g.index):
            availability = gpu.availability(args.max_used)
            processes = groups.get(gpu.uuid, [])
            if (args.idle and availability != "idle") or (args.user and not processes):
                continue
            processes.sort(key=lambda p: (p["user"], -(p["memory"] or 0), p["pid"]))
            history = [_number(n) for n in node.history.get(gpu.uuid, ())][-36:]
            cards.append({
                "index": gpu.index, "name": _label(gpu.name), "used": _number(gpu.used),
                "total": _number(gpu.total), "free": _number(gpu.free), "util": _number(gpu.util),
                "temp": _number(gpu.temp), "power": _number(gpu.power), "limit": _number(gpu.limit),
                "idle": availability == "idle", "low": availability == "low",
                "history": [None] * (36 - len(history)) + history, "processes": processes,
            })
    return {"demo": args.demo, "interval": monitor.interval, "motion": args.motion, "nodes": nodes}


def _assets():
    # Static allowlist, loaded once before accepting clients. Never turn request paths into filenames.
    docs = Path(__file__).resolve().parent / "docs"
    files = {}
    for name, mime in _ASSETS.items():
        path = docs / name
        if docs.is_symlink() or path.is_symlink() or not path.is_file():
            raise OSError("Studio assets unavailable")
        files[name] = mime, path.read_bytes()
    return files


def _route(request, address, token):
    """A single bodyless request per TCP connection. No redirects or CORS."""
    lines = request[:-4].split(b"\r\n")
    bad = ("400 Bad Request", None, False)
    denied = ("403 Forbidden", None, False)
    missing = ("404 Not Found", None, False)
    parts = lines[0].split(b" ")
    if len(parts) != 3 or parts[2] not in (b"HTTP/1.1", b"HTTP/1.0"):
        return bad
    method, path, _ = parts
    if method not in (b"GET", b"HEAD"):
        return "405 Method Not Allowed", None, False
    headers = {}
    for line in lines[1:]:
        name, sep, value = line.partition(b":")
        name = name.lower()
        if (not sep or not re.fullmatch(rb"[a-z0-9_-]+", name) or
                re.search(rb"[\x00-\x08\x0a-\x1f\x7f]", value) or name in headers):
            return bad
        headers[name] = value.strip(b" \t")
    if b"transfer-encoding" in headers or headers.get(b"content-length", b"0") != b"0":
        return bad
    origin = b"http://" + address
    if (headers.get(b"host") != address or headers.get(b"origin", origin) != origin or
            headers.get(b"sec-fetch-site", b"none") not in (b"same-origin", b"none") or
            (b"referer" in headers and not headers[b"referer"].startswith(origin + b"/"))):
        return denied
    prefix, slash, name = path[1:].partition(b"/")
    if not path.startswith(b"/") or not slash or not secrets.compare_digest(prefix, token):
        return missing
    name = name.decode("ascii", errors="replace") or "index.html"
    if name not in _ASSETS and name != "data.json":
        return missing
    return "200 OK", name, method == b"HEAD"


async def serve(monitor, args):
    """Run until cancellation or Ctrl+C. Requests never start probes or modify monitoring."""
    files = _assets()
    token = secrets.token_urlsafe(32).encode("ascii")
    clients = {}

    async def handle(reader, writer):
        try:
            request = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 4)
            status, name, head = _route(request, address, token)
            mime, body = "text/plain", b""
            if name == "data.json":
                try:
                    body = json.dumps(snapshot(monitor, args), allow_nan=False,
                                      ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                    mime = "application/json"
                except Exception:
                    # Never reflect sample contents or local exception messages to a client.
                    status = "503 Service Unavailable"
            elif name:
                mime, body = files[name]
            header = (f"HTTP/1.1 {status}\r\n{_HEADERS}Content-Type: {mime}; charset=utf-8\r\n"
                      f"Content-Length: {len(body)}\r\n\r\n")
            writer.write(header.encode("ascii"))
            if not head:
                writer.write(body)
            await asyncio.wait_for(writer.drain(), 4)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, OSError):
            pass
        finally:
            writer.close()

    def accept(reader, writer):
        if len(clients) >= 32:
            writer.close()
            return
        task = asyncio.create_task(handle(reader, writer))
        clients[task] = writer
        task.add_done_callback(clients.pop)

    server = await asyncio.start_server(accept, "127.0.0.1", 0, limit=16384, start_serving=False)
    address = f"127.0.0.1:{server.sockets[0].getsockname()[1]}".encode("ascii")
    try:
        monitor.start()
        await server.start_serving()
        print(f"http://{address.decode()}/{token.decode()}/", flush=True)
        while True:
            monitor.check()
            await asyncio.sleep(.2)
    finally:
        server.close()
        for task, writer in clients.items():
            writer.close()
            task.cancel()
        await asyncio.gather(*clients, return_exceptions=True)
        await monitor.close()
        await server.wait_closed()
