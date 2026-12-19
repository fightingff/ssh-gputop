"""Loopback tests with simulated samples only. Never read aliases, run SSH, or open a browser."""
import asyncio
import json
import math
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import gputop as g
import studio


def demo():
    args = SimpleNamespace(demo=True, interval=5, timeout=1, jobs=4,
                           idle=False, max_used=None, user=None, motion=True)
    monitor = g.Monitor(g.demo_hosts(), args, g.demo_probe)
    g.seed_demo(monitor.nodes, args.interval)
    return monitor, args


class Snapshot(unittest.IsolatedAsyncioTestCase):
    async def test_projection_and_freshness(self):
        monitor, args = demo()
        monitor.nodes[1].stale_at = 0
        monitor.nodes[2].current.gpus.reverse()
        data = studio.snapshot(monitor, args)
        self.assertEqual(set(data), {"demo", "interval", "motion", "nodes"})
        nodes = data["nodes"]
        self.assertEqual([n["state"] for n in nodes], ["online", "stale", "online", "stale", "pending"])
        for i in (1, 3, 4):
            self.assertEqual(nodes[i]["gpus"], [])
            self.assertIsNone(nodes[i]["cpu"])
            self.assertIsNone(nodes[i]["ramUsed"])
            self.assertIsNone(nodes[i]["ramTotal"])
        self.assertEqual([card["index"] for card in nodes[2]["gpus"]], [0, 1])
        monitor.nodes[4].record(g.Result(error="private failure"), 5)
        self.assertEqual(studio.snapshot(monitor, args)["nodes"][4]["state"], "offline")
        self.assertEqual(len(nodes[0]["gpus"][0]["history"]), 36)
        self.assertEqual(nodes[0]["gpus"][0]["history"][-1], nodes[0]["gpus"][0]["util"])
        for value in ("/home/", "GPU-node-", "command", "uuid", "error", "warning", "private failure"):
            self.assertNotIn(value, json.dumps(studio.snapshot(monitor, args)))

    async def test_labels_do_not_leak_diagnostics_or_paths(self):
        monitor, args = demo()
        node = monitor.nodes[0]
        node.host = "ssh://sensitive/host"
        device = replace(node.current.gpus[0], name="GPU-ffffffff-0000-1111-2222-333333333333")
        proc = g.Process(device.uuid, 123, "/path/to/user", 12, "/secret/command")
        node.record(g.Result(g.Snapshot([device], [proc], warning="private warning")), 5)
        data = json.dumps(studio.snapshot(monitor, args))
        for value in ("sensitive", "GPU-ffffffff", "/path/to", "/secret", "private warning"):
            self.assertNotIn(value, data)

    async def test_partial_cards_missing_metrics_filters_and_exact_idle_threshold(self):
        monitor, args = demo()
        node = monitor.nodes[0]
        previous = node.current.gpus[0]
        idle = replace(previous, index=7, uuid="secret-id", used=1024, total=10240, util=19, free=None)
        boundary = replace(idle, index=3, uuid="other-id", util=20)
        missing = replace(idle, index=5, uuid="third-id", used=None, util=None, power=math.nan)
        procs = [g.Process("secret-id", 53, "a", 800, "/secret/file"),
                 g.Process("secret-id", 54, "ab", 224, "/secret/file"),
                 g.Process("missing-gpu", 55, "a", 420, "/secret/file")]
        node.record(g.Result(g.Snapshot([idle, missing, boundary], procs, warning="private note")), 5)

        def cards():
            return studio.snapshot(monitor, args)["nodes"][0]["gpus"]

        self.assertTrue(studio.snapshot(monitor, args)["nodes"][0]["partial"])
        a, b, c = cards()
        self.assertEqual([a["index"], b["index"], c["index"]], [3, 5, 7])
        self.assertTrue(a["low"] and not a["idle"])
        self.assertFalse(b["idle"] or b["low"])
        self.assertIsNone(b["power"])
        self.assertEqual(b["history"], [None] * 36)
        self.assertTrue(c["idle"] and not c["low"])
        self.assertIsNone(c["free"])
        self.assertEqual(c["history"], [None] * 35 + [19])
        self.assertEqual(len(c["processes"]), 2)
        args.max_used = .5
        self.assertEqual(len(cards()), 3)
        self.assertFalse(cards()[-1]["idle"])
        args.idle = True
        self.assertEqual(cards(), [])
        args.max_used, args.user = 1, "a"
        self.assertEqual(cards()[0]["processes"], [{"pid": 53, "user": "a", "memory": 800}])
        self.assertEqual(cards()[0]["used"], 1024)
        args.user = "absent"
        self.assertEqual(cards(), [])
        args.motion = False
        self.assertFalse(studio.snapshot(monitor, args)["motion"])


class Loopback(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.monitor, self.args = demo()
        files = {k: (mime, k.encode()) for k, mime in studio._ASSETS.items()}
        output = asyncio.get_running_loop().create_future()

        def capture(url, *, flush):
            self.assertTrue(flush)
            output.set_result(url)

        with patch.object(studio, "_assets", return_value=files), patch.object(studio, "print", capture, create=True):
            self.task = asyncio.create_task(studio.serve(self.monitor, self.args))
            self.addAsyncCleanup(self.shutdown)
            done, _ = await asyncio.wait([self.task, output], timeout=3, return_when=asyncio.FIRST_COMPLETED)
            if self.task in done:
                await self.task
            self.assertIn(output, done)
        self.url = urlsplit(output.result())
        self.assertEqual(self.url.hostname, "127.0.0.1")
        self.assertRegex(self.url.path, r"^/[A-Za-z0-9_-]{40,}/$")

    async def shutdown(self):
        if not self.task.done():
            self.task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await self.task
        self.assertTrue(all(t.done() for t in self.monitor.tasks))

    async def get(self, name="", *, method="GET", host=None, extra="", path=None):
        reader, writer = await asyncio.open_connection(self.url.hostname, self.url.port)
        try:
            target = self.url.path + name if path is None else path
            query = f"{method} {target} HTTP/1.1\r\nHost: {host or self.url.netloc}\r\n{extra}\r\n"
            writer.write(query.encode())
            await writer.drain()
            header, body = (await asyncio.wait_for(reader.read(), 3)).split(b"\r\n\r\n", 1)
            return int(header.split()[1]), header, body
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_public_surface_and_shutdown(self):
        for path in ("", "index.html", "city.js", "studio.js", "studio.css"):
            status, headers, body = await self.get(path)
            self.assertEqual(status, 200)
            self.assertEqual(body, (path or "index.html").encode())
            self.assertIn(b"Cache-Control: no-store", headers)
            self.assertIn(b"Referrer-Policy: no-referrer", headers)
            self.assertIn(b"frame-ancestors 'none'", headers)
            self.assertNotIn(b"Access-Control-Allow-Origin", headers)
        self.assertEqual((await self.get(method="HEAD"))[2], b"")
        status, headers, body = await self.get("data.json", extra=(
            f"Origin: http://{self.url.netloc}\r\nSec-Fetch-Site: same-origin\r\n"))
        self.assertEqual(status, 200)
        self.assertIn(b"application/json", headers)
        self.assertEqual(len(json.loads(body)["nodes"]), 5)
        self.assertNotIn(b"/home/", body)
        await self.shutdown()
        with self.assertRaises(OSError):
            await asyncio.open_connection(self.url.hostname, self.url.port)

    async def test_fresh_data_and_error_redaction(self):
        # A client read does not trigger a probe, and an error does not poison the next request.
        with patch.object(studio, "snapshot", side_effect=ValueError("/secret/config")):
            status, header, body = await self.get("data.json")
            self.assertEqual((status, body), (503, b""))
            self.assertNotIn(b"/secret", header)
        await asyncio.wait_for(self._ready(), 2)
        first = json.loads((await self.get("data.json"))[2])
        self.assertEqual(first["nodes"][-1]["state"], "offline")
        self.monitor.nodes[0].stale_at = 0
        updated = json.loads((await self.get("data.json"))[2])
        self.assertEqual(updated["nodes"][0]["state"], "stale")
        self.assertEqual(updated["nodes"][0]["gpus"], [])

    async def _ready(self):
        while not self.monitor.nodes[-1].error:
            await asyncio.sleep(.01)

    async def test_shutdown_with_incomplete_request(self):
        reader, writer = await asyncio.open_connection(self.url.hostname, self.url.port)
        try:
            writer.write(b"GET / HTTP/1.1\r\n")
            await writer.drain()
            await asyncio.wait_for(self.shutdown(), 1)
            self.assertEqual(await asyncio.wait_for(reader.read(), 1), b"")
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_cross_origin_wrong_host_mutations_and_non_assets_never_return_data(self):
        for name in ("../gputop.py", "%2e%2e/README.md", ".git/config", "images/users.png",
                     "data.json?next=server", "../data.json", "studio.py", "/data.json"):
            self.assertEqual((await self.get(name))[0], 404)
        for options in (
                dict(path="/data.json"), dict(path="/wrong/data.json"), dict(path=self.url.path[:-1]),
                dict(host="localhost"), dict(extra="Origin: null\r\n"), dict(extra="Origin: https://example.org\r\n"),
                dict(extra="Sec-Fetch-Site: same-site\r\n"), dict(extra="Sec-Fetch-Site: cross-site\r\n"),
                dict(extra="Referer: https://example.org/\r\n"), dict(extra="Host: example.org\r\n"),
                dict(extra="Transfer-Encoding: chunked\r\n"), dict(extra="Content-Length: 12\r\n"),
                dict(method="POST"), dict(method="OPTIONS")):
            with self.subTest(options=options):
                status, headers, body = await self.get("data.json", **options)
                self.assertGreaterEqual(status, 400)
                self.assertEqual(body, b"")
                self.assertNotIn(self.url.path.encode(), headers)
