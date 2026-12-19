"""Offline integration checks for the 3D terminal view and demo tour."""
import asyncio
import contextlib
import curses
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gputop as g
from test_radar import Screen


class City(unittest.TestCase):
    def setUp(self):
        timer = patch.object(g.time, "monotonic", return_value=1008.0)
        self.clock = timer.start()
        self.addCleanup(timer.stop)
        args = SimpleNamespace(city=True, demo=True, table=False, idle=False, user=None, max_used=None,
                               no_mouse=False, color=True, motion=True, jobs=2, interval=5, timeout=4)
        monitor = g.Monitor(g.demo_hosts(), args, g.demo_probe)
        self.nodes = monitor.nodes
        g.seed_demo(self.nodes, args.interval)
        self.app = g.Dashboard(monitor, args)
        self.city = self.app.city

    def render(self, w=146, h=40, dt=0):
        self.clock.return_value += dt
        screen = Screen(w, h)
        self.app.render(g.Canvas(screen, lambda name: g.Palette.COLORS[name][0],
                                 self.clock.return_value, self.app.motion))
        return screen.text

    def test_rotation_freeze_reset_and_metric_switch(self):
        angle = self.city.angle
        self.render()
        self.render(dt=.15)
        self.assertNotEqual(self.city.angle, angle)
        self.app.handle(" ")
        paused = self.city.angle
        self.render(dt=.22)
        self.assertEqual(self.city.angle, paused)
        self.app.handle("]")
        self.assertNotEqual(self.city.angle, paused)
        self.app.handle("[")
        self.assertAlmostEqual(self.city.angle, paused)
        self.assertFalse(self.city.spinning)
        self.app.handle("0")
        self.assertTrue(self.city.spinning)
        self.assertAlmostEqual(self.city.angle, angle)
        self.app.handle("m")
        self.assertFalse(self.app.motion)
        fixed = self.render()
        self.assertEqual(self.render(dt=.22), fixed)
        for i, (_, label) in enumerate(self.city.METRICS):
            with self.subTest(metric=label):
                self.assertEqual(self.city.mode, i)
                self.assertIn(label, self.render().splitlines()[0])
                self.app.handle("\t")
        self.assertEqual(self.city.mode, 0)
        self.app.handle(curses.KEY_BTAB)
        self.assertEqual(self.city.mode, len(self.city.METRICS) - 1)

    def test_resize_projection_and_compact_fallback(self):
        self.app.motion = False
        self.render()
        self.app.handle("j")
        chosen = self.city.selected[1].uuid
        sizes = [(31, 8), (56, 18), (57, 19), (75, 22), (93, 21),
                 (117, 31), (136, 37), (146, 40), (180, 56)]
        self.render(20, 5)
        for w, h in sizes:
            with self.subTest(w=w, h=h):
                self.app.handle(curses.KEY_RESIZE)
                self.render(w, h)
                self.assertEqual(self.city.selected[1].uuid, chosen)
                self.assertIn(self.city.index, self.city.hits.values())
                self.assertTrue(all(0 <= x < w - 1 and 0 <= y < h - 1 for x, y in self.city.hits))
                self.app.handle("v")
                self.assertIn("GPU 01", self.render(w, h))
                self.app.handle("v")
        self.render(90, 24)
        small = len(self.city.hits)
        self.render(180, 56)
        self.assertGreater(len(self.city.hits), small)

    def test_gpu_order_refresh_uuid_and_live_filters(self):
        node = self.nodes[0]
        node.current.gpus.reverse()
        self.render()
        self.assertEqual([gpu.index for i, gpu in self.city.rows if i == 0], [0, 1, 2, 3])
        self.assertTrue(all(self.nodes[i].live for i, _ in self.city.rows))
        self.app.handle("j")
        self.app.handle("j")
        old = self.city.selected[1]
        replacement = g.replace(old, index=8, util=91)
        peers = [gpu for gpu in node.current.gpus if gpu.uuid != old.uuid]
        node.record(g.Result(g.replace(node.current, gpus=[replacement] + peers)), 5)
        self.render(dt=.2)
        self.assertEqual(self.city.selected, (0, replacement))
        self.assertEqual(node.history[old.uuid][-1], 91)
        self.app.handle("i")
        self.render()
        self.assertTrue(self.city.rows)
        self.assertTrue(all(gpu.idle() for _, gpu in self.city.rows))
        self.app.handle("i")
        owner = next(iter(node.current.owners[old.uuid]))
        for key in "u" + owner + "\n":
            self.app.handle(key)
        self.render()
        self.assertIn((0, replacement), self.city.rows)
        self.assertTrue(all(owner in self.nodes[i].current.owners[gpu.uuid] for i, gpu in self.city.rows))
        node.stale_at = self.clock.return_value + .1
        self.render(dt=.2)
        self.assertFalse(any(i == 0 for i, _ in self.city.rows))
        self.app.user = ""
        for n in self.nodes:
            n.error = "offline"
        self.assertIn("没有符合条件", self.render())
        self.assertFalse(self.city.hits)
        self.assertIsNone(self.city.selected)
        self.app.handle("\n")
        self.assertEqual(self.app.view, "city")

    def test_missing_readings_do_not_become_zero_or_hide_peers(self):
        node = self.nodes[0]
        gpu = g.replace(node.current.gpus[0], util=None, used=None, total=None, free=None,
                        temp=None, power=None, limit=None)
        node.record(g.Result(g.replace(node.current, gpus=[gpu] + node.current.gpus[1:],
                                       warning="缺项", gpu_warning="GPU 08")), 5)
        for metric, _ in self.city.METRICS:
            with self.subTest(metric=metric):
                self.assertIn("—", self.render())
                self.assertEqual(self.city.selected, (0, gpu))
                self.assertIn(1, self.city.hits.values())
                self.app.handle("v")
                row = next(line for line in self.render().splitlines() if "GPU 00" in line)
                self.assertIn("—", row)
                self.assertNotIn("0%", row)
                self.app.handle("v")
                self.app.handle("\t")

    def test_history_navigation_preserves_gaps_and_card_selection(self):
        self.render()
        node = self.nodes[0]
        gpu = self.city.selected[1]
        samples = node.history[gpu.uuid]
        samples.clear()
        samples.extend([0, None, 73, gpu.util])
        self.app.handle("t")
        self.assertTrue(self.city.terrain)
        self.assertIn("◉", self.render())
        self.app.handle(curses.KEY_LEFT)
        self.assertEqual(self.city.sample(node, gpu), 73)
        self.assertIn("73%", self.render(75, 24))
        self.app.handle("h")
        self.assertIsNone(self.city.sample(node, gpu))
        self.assertNotIn("◉", self.render(75, 24))
        self.assertIn("GPU 00 —", self.render(55, 16))
        self.app.handle("h")
        self.assertEqual(self.city.sample(node, gpu), 0)
        self.assertIn("GPU 00 0%", self.render(55, 16))
        self.assertEqual(self.city.selected[1].uuid, gpu.uuid)
        self.city.seek(10**6)
        self.assertEqual(self.city.offset, g.HISTORY_SIZE - 1)
        self.assertIsNone(self.city.sample(node, gpu))
        self.render()
        self.app.handle("j")
        self.assertEqual(self.city.index, 1)
        self.app.handle("0")
        self.assertEqual(self.city.offset, 0)
        self.app.handle("t")
        self.assertFalse(self.city.terrain)
        self.assertEqual(self.city.index, 1)

    def test_pagination_keeps_absolute_mouse_targets(self):
        node = self.nodes[0]
        count = 2 * self.city.PAGE + 1
        cards = [g.replace(node.current.gpus[0], uuid=f"card-{i}", index=i) for i in reversed(range(count))]
        node.record(g.Result(g.Snapshot(cards, [])), 5)
        for n in self.nodes[1:]:
            n.error = "offline"
        for w, h in ((146, 40), (41, 11)):
            with self.subTest(w=w, h=h):
                self.app.handle("g")
                self.render(w, h)
                page = self.app.page_size
                self.assertLess(page, count)
                self.app.handle(curses.KEY_NPAGE)
                self.render(w, h)
                self.assertEqual(self.city.index, page)
                self.assertTrue(all(page <= i < 2 * page for i in self.city.hits.values()))
                (x, y), index = next((xy, i) for xy, i in self.city.hits.items() if i > page)
                self.app.handle((0, x + 1, y + 1))
                self.assertEqual(self.city.selected[1].index, index)
                self.app.handle(curses.KEY_PPAGE)
                self.assertEqual(self.city.index, index - page)
                self.app.handle("G")
                self.render(w, h)
                self.assertIn(count - 1, self.city.hits.values())

    def test_click_drilldown_and_query_restore(self):
        self.render()
        pos = next(k for k, i in self.city.hits.items() if i == 2)
        click = (0, pos[0] + 1, pos[1] + 1)
        self.app.process.query = "train"
        self.app.handle(click)
        selected = self.city.selected[1]
        self.assertEqual(selected.index, 2)
        self.app.handle(click)
        self.assertEqual((self.app.view, self.app.process.query), ("detail", "gpu:2"))
        self.render()
        self.assertTrue(self.app.process.rows)
        self.assertTrue(all(p.uuid == selected.uuid for p in self.app.process.rows))
        self.app.handle("q")
        self.assertEqual((self.app.view, self.app.process.query), ("city", "train"))
        self.assertEqual(self.city.selected[1].uuid, selected.uuid)
        self.app.handle((65, 1, 1))
        self.assertEqual(self.city.index, 3)
        self.app.handle((64, 1, 1))
        self.assertEqual(self.city.index, 2)
        self.app.handle("z")
        self.assertEqual(self.app.view, "overview")
        self.app.handle("z")
        self.assertEqual(self.app.view, "city")

    def test_terrain_tracks_history_gaps_and_current_data_separately(self):
        self.app.motion = False
        self.render()
        node = self.nodes[0]
        gpu = self.city.selected[1]
        node.history[gpu.uuid] = [97, None, 0, gpu.util]
        self.app.handle("t")
        self.assertIn("负载地形", self.render())
        self.assertIn("当前负载", self.render())
        self.app.handle(curses.KEY_LEFT)
        self.assertEqual(self.city.sample(node, gpu), 0)
        self.assertIn("前 1 次", self.render())
        self.app.handle("h")
        self.assertIsNone(self.city.sample(node, gpu))
        self.assertIn("—", self.render())
        self.app.handle("h")
        self.assertEqual(self.city.sample(node, gpu), 97)
        self.assertIn("97%", self.render())
        self.app.handle("0")
        self.assertEqual(self.city.sample(node, gpu), gpu.util)
        self.app.handle("t")
        self.assertIn("立体机房", self.render())

    def test_tour_and_overview_render_with_small_windows_and_long_names(self):
        self.nodes[0].host = "长主机名" * 30
        self.assertIn("/  GPU 00", self.render())
        self.app.handle("q")
        for w, h in ((31, 8), (77, 18), (80, 24), (100, 22), (132, 28), (146, 40)):
            self.app.handle(curses.KEY_RESIZE)
            page = self.render(w, h)
            if w >= 80:
                self.assertIn("空闲 GPU", page)
                self.assertIn("平均负载", page)
                self.assertIn("GPU 01", page)
            self.app.handle("\n")
            self.render(w, h)
            self.app.handle("q")
        self.app.tour_start = self.clock.return_value
        seen = set()
        for tick in range(33):
            if self.app.advance_tour(self.app.tour_start + tick):
                self.render()
                seen.add((self.app.view, self.city.terrain, self.app.users.pie))
        self.assertIn(("city", True, False), seen)
        self.assertIn(("users", False, True), seen)
        self.assertEqual(self.app.view, "overview")

    def test_header_buttons_restore_filters_without_stale_counts(self):
        def click(target):
            self.render()
            left, right = next((l, r) for l, r, key in self.app.navigation if key == target)
            self.app.handle((0, (left + right) // 2 + 1, 1))

        self.assertIn("9 GPU", self.render().splitlines()[0])
        self.app.handle("i")
        self.assertIn("2 GPU", self.render().splitlines()[0])
        self.app.handle("i")
        self.app.process.query = "train"
        self.app.handle("\n")
        self.assertEqual(self.app.view, "detail")
        self.assertEqual(self.app.process.query, "gpu:1")
        click("overview")
        self.assertEqual(self.app.process.query, "train")
        click("pie")
        self.assertTrue(self.app.users.pie)
        click("users")
        self.assertFalse(self.app.users.pie)
        click("radar")
        self.assertEqual(self.app.view, "radar")
        click("city")
        self.assertEqual(self.app.view, "city")
        self.render(80, 24)
        self.assertEqual(self.app.navigation, [])

    def test_terrain_sidebar_follows_cursor_and_hit_targets(self):
        self.app.handle("t")
        self.app.handle("h")
        self.render()
        target = 2
        x, y = next((xy for xy, i in self.city.hits.items() if xy[0] >= 112 and i == target))
        self.app.handle((0, x + 1, y + 1))
        self.assertEqual(self.city.index, target)
        host, gpu = self.city.selected
        expected = self.nodes[host].history[gpu.uuid][-2]
        self.assertEqual(self.city.sample(self.nodes[host], gpu), expected)
        self.assertIn(g.percent(expected), self.render().splitlines()[y])

    def test_memory_free_reading_and_estimate_agree_across_views(self):
        gpu = self.nodes[0].current.gpus[0]
        for free, expected in [(1024, 1024), (None, 3072), (5000, 3072)]:
            card = g.replace(gpu, total=4096, used=1024, free=free)
            self.assertEqual(card.available_mib, expected)
            self.assertEqual(card.free_memory_label(), f"余{expected/1024:.1f}G")
        self.assertEqual(g.replace(gpu, total=None).free_memory_label(), "—")


class DemoTour(unittest.TestCase):
    def test_interactive_demo_never_discovers_or_contacts_ssh_hosts(self):
        if sys.version_info < (3, 10):
            self.addCleanup(asyncio.set_event_loop, asyncio.get_event_loop())
        apps = []

        async def capture(app, screen):
            self.assertTrue(app.demo)
            self.assertIs(app.monitor.collector, g.demo_probe)
            self.assertEqual([n.host for n in app.nodes], g.demo_hosts())
            apps.append(app)

        forbidden = AssertionError("real host discovery or SSH in demo")
        with patch.object(g, "ssh_targets", side_effect=forbidden), \
                patch.object(g, "probe", side_effect=forbidden), \
                patch.object(asyncio, "create_subprocess_exec", side_effect=forbidden), \
                patch.object(g.Dashboard, "run", capture), \
                patch.object(sys.stdin, "isatty", return_value=True), \
                patch.object(sys.stdout, "isatty", return_value=True), \
                patch.dict(os.environ, {"TERM": "xterm-256color"}), \
                patch.object(curses, "setupterm"), \
                patch.object(curses, "wrapper", side_effect=lambda fn: fn(Screen(120, 34))):
            for flags in (["--demo", "--city", "--no-motion"], ["--tour"], ["--demo", "--tour"]):
                self.assertEqual(g.main(flags), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    g.main(["--tour", "--city"])
        city, tour, second = apps
        self.assertEqual(city.view, "city")
        self.assertFalse(city.motion)
        self.assertIsNone(city.tour_start)
        self.assertFalse(second.handle("q"))
        start = tour.tour_start
        self.assertIsNotNone(start)
        tour.handle(curses.KEY_RESIZE)
        self.assertEqual(tour.tour_start, start)
        visited = set()
        expected = {"overview", "city", "terrain", "users", "pie", "radar"}
        for elapsed in range(180):
            if tour.advance_tour(start + elapsed):
                visited.add("terrain" if tour.view == "city" and tour.city.terrain else
                            "pie" if tour.view == "users" and tour.users.pie else tour.view)
                if expected <= visited:
                    break
        self.assertFalse(expected - visited)
        self.assertTrue(tour.handle("m"))
        self.assertIsNone(tour.tour_start)
        self.assertFalse(tour.advance_tour(start + 300))


if __name__ == "__main__":
    unittest.main()
