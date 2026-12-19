"""No terminals or SSH servers needed. All snapshots are synthetic."""
import asyncio
import contextlib
import curses
import io
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import gputop as g


class Screen:
    def __init__(self, w, h):
        self.w, self.h = w, h

    def getmaxyx(self):
        return self.h, self.w

    def erase(self):
        self.rows = [[" "] * self.w for _ in range(self.h)]
        self.tones = []

    def addstr(self, y, x, text, attr):
        assert 0 <= y < self.h and 0 <= x and x + g.width(text) < self.w
        self.tones.append(attr)
        for ch in text:
            size = g.width_of(ch)
            if size:
                self.rows[y][x:x + size] = [ch] + [""] * (size - 1)
            x += size

    def refresh(self):
        self.text = "\n".join("".join(row) for row in self.rows)


class Radar(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(radar=True, demo=True, table=False, idle=False, user=None, max_used=None,
                                    no_mouse=False, color=True, motion=True, jobs=2, interval=5, timeout=4)
        self.monitor = g.Monitor(g.demo_hosts(), self.args, g.demo_probe)
        g.seed_demo(self.monitor.nodes, self.args.interval)
        self.app = g.Dashboard(self.monitor, self.args)
        self.radar = self.app.radar
        self.now = time.monotonic()

    def render(self, w=144, h=34, motion=False, now=None):
        screen = Screen(w, h)

        def color(name):
            self.assertIn(name, g.Palette.COLORS)
            return 0

        self.app.render(g.Canvas(screen, color, self.now if now is None else now, motion))
        return screen.text

    def test_dimensions_and_static_render(self):
        for w, h in [(20, 5), (31, 8), (34, 16), (57, 17), (76, 20), (90, 24), (101, 25),
                     (108, 28), (125, 30), (144, 34), (185, 48), (240, 80)]:
            with self.subTest(w=w, h=h):
                self.app.handle("g")
                first = self.render(w, h)
                self.assertEqual(first, self.render(w, h, now=self.now + .32))
                self.render(w, h, motion=True)
                self.app.handle("G")
                self.render(w, h)
                self.app.handle("v")
                self.render(w, h)
                self.app.handle("v")
        self.app.handle("g")
        self.assertNotEqual(self.render(motion=True), self.render(motion=True, now=self.now + .32))

    def test_sorted_gpus_cursor_gaps_and_stale_capacity(self):
        node = self.monitor.nodes[0]
        node.host = "演示集群-超长节点-0001"
        node.current.gpus.reverse()
        bad = g.replace(node.current.gpus[0], used=None, util=None)
        node.current.gpus[0] = bad
        node.current.gpu_warning = "GPU 06 读取失败"
        samples = node.history[bad.uuid]
        samples.clear()
        samples.extend([0, 100, None, 77, None])
        text = self.render()
        self.assertIn("可读 9 卡", text)
        self.assertIn("缓存", text)
        self.assertIn("缺测", text)
        self.assertIn("GPU 06 读取失败", text)
        self.assertIn("×", text)
        self.assertEqual([card.index for i, card in self.radar.rows if i == 0 and card], list(range(4)))
        self.assertEqual(set(self.radar.spans.values()), set(range(g.HISTORY_SIZE)))
        for _ in range(3):
            self.app.handle("j")
        self.app.handle(curses.KEY_LEFT)
        self.assertIn("前 1 次 77%", self.render())
        self.assertIn("有效 3/5", self.render())
        self.radar.seek(99)
        self.assertEqual(self.radar.offset, 35)
        self.assertIn(35, self.radar.spans.values())
        self.render(31, 8)
        self.assertIn(35, self.radar.spans.values())
        self.app.handle("0")
        self.assertEqual(self.radar.offset, 0)
        node.stale_at = self.now
        self.assertIn("可读 5 卡", self.render())
        self.assertIn("过期", self.render())

    def test_refresh_filter_return_and_uuid_selection(self):
        self.render()
        self.app.handle("r")
        self.assertTrue(self.monitor.nodes[0].refresh.is_set())
        self.app.handle("i")
        self.render()
        self.assertEqual(len(self.radar.rows), 2)
        self.assertTrue(all(gpu.idle() for _, gpu in self.radar.rows))
        self.app.handle("i")
        self.render()
        self.assertEqual(self.radar.selected[1].index, 1)
        self.app.handle("j")
        self.app.process.query = "old search"
        self.app.handle("\n")
        self.assertEqual((self.app.view, self.app.process.query), ("detail", "gpu:2"))
        self.render()
        self.assertTrue(self.app.process.rows)
        self.assertTrue(all(p.uuid == self.radar.selected[1].uuid for p in self.app.process.rows))
        self.app.handle("q")
        self.assertEqual((self.app.view, self.app.process.query), ("radar", "old search"))
        self.app.handle("a")
        self.app.handle("q")
        self.assertEqual(self.app.view, "radar")
        self.app.handle("w")
        self.assertEqual(self.app.view, "overview")
        self.app.handle("w")
        self.app.user = "not-present"
        self.assertIn("没有符合条件", self.render(63, 17))
        self.app.handle("\n")
        self.assertEqual(self.app.view, "radar")

    def test_mouse_recall_and_paging(self):
        self.render(82, 14)
        self.app.handle(curses.KEY_NPAGE)
        self.render(82, 14)
        self.assertIn(self.radar.index, self.radar.targets.values())
        self.app.handle("g")
        self.render()
        x = next(x for x, offset in self.radar.spans.items() if offset == 10)
        y = next(y for y, i in self.radar.targets.items() if i == 2)
        self.app.handle((0, x + 1, y + 1))
        self.assertEqual((self.radar.index, self.radar.offset), (2, 10))
        self.app.handle((0, x + 1, y + 1))
        self.assertEqual((self.app.view, self.app.process.query), ("detail", "gpu:2"))

    def test_cli_modes_are_exclusive_and_demo_stays_offline(self):
        # Python 3.9 binds asyncio.Event to the thread loop on construction.
        if sys.version_info < (3, 10):
            self.addCleanup(asyncio.set_event_loop, asyncio.get_event_loop())
        server = AsyncMock()
        with patch.object(g, "ssh_targets", side_effect=AssertionError("no SSH")), \
                patch.object(g.curses, "setupterm", side_effect=AssertionError("no curses")), \
                patch.dict(sys.modules, {"studio": SimpleNamespace(serve=server)}), \
                patch.object(sys.stdin, "isatty", return_value=False):
            self.assertEqual(g.main(["--studio", "--demo"]), 0)
            server.assert_awaited_once()
            monitor, args = server.await_args.args
            self.assertIs(monitor.collector, g.demo_probe)
            self.assertTrue(args.demo)
            self.assertEqual(len(next(iter(monitor.nodes[0].history.values()))), g.HISTORY_SIZE)
            with contextlib.redirect_stderr(io.StringIO()):
                for flag in ("--radar", "--once", "--debug", "--list", "--users", "--pie"):
                    with self.assertRaises(SystemExit):
                        g.main(["--studio", flag, "--demo"])
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(g.main(["--radar", "--demo", "--no-motion", "--no-color"]), 0)
            self.assertIn("最近 36 次采样", stream.getvalue())
            self.assertIn("演示节点未连通", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
