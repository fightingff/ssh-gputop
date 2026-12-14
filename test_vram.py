"""Offline checks for capacity accounting, ring layout and navigation."""
import contextlib
import io
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import gputop as g
from test_users import Screen


class Distribution(unittest.TestCase):
    def setUp(self):
        self.card = g.GPU(0, "demo", "A", 5, 200, 1000, None, None, None, 750)
        self.sample = g.Snapshot([self.card], [g.Process("A", 1, "a", 120, "a.py"),
                                               g.Process("A", 2, "b", 70, "b.py")])
        self.nodes = [g.HostState("demo", self.sample)]
        self.args = SimpleNamespace(users=False, pie=True, table=False, demo=False, no_mouse=False,
                                    color=True, user=None, idle=False, max_used=None, debug=False)
        self.monitor = SimpleNamespace(nodes=self.nodes)

    def split(self, query="", idle=False):
        samples = g.active_samples(self.nodes, 100)
        split = g.VramSplit(samples, g.UserUsage(samples, query, idle), idle)
        self.assertEqual(split.total, sum(part[1] or 0 for part in split.parts))
        self.assertGreaterEqual(split.other, 0)
        return split

    def test_driver_reading_and_legacy(self):
        payload = ("__GPUTOP_V2_GPU__\n0, NVIDIA Demo, A, 5, 200, 1000, 45, 75, 300{}\n"
                   "__GPUTOP_V2_GPU_STATUS__ 0\n__GPUTOP_V2_APPS__ 0\n"
                   "__GPUTOP_V2_PS__\n__GPUTOP_V2_END__\n")
        for suffix, free, estimate in [(", 750", 750, 0), ("", 800, 1), (", N/A", 800, 1)]:
            self.nodes[0].current = g.parse_probe(payload.format(suffix)).snapshot
            split = self.split()
            self.assertEqual((split.free, split.estimated), (free, estimate))
        self.assertIn("memory.free", g.REMOTE_PROBE)

    def test_total_capacity_filters_and_driver_reservations(self):
        v = self.split()
        self.assertEqual((v.total, v.free, v.assigned, v.other), (1000, 750, 190, 60))
        self.assertEqual((v.share("a"), v.share("")), (.12, .19))
        filtered = self.split("user:b")
        self.assertEqual((filtered.free, filtered.other, filtered.assigned), (750, 180, 70))
        self.nodes.append(g.HostState("busy", g.Snapshot([replace(self.card, util=90)], [])))
        self.assertEqual(self.split(idle=True).total, 1000)
        self.assertEqual(self.split().total, 2000)

    def test_conflicts_unknowns_and_stale_hosts(self):
        self.nodes.extend([g.HostState("stale", self.sample, stale_at=99),
                           g.HostState("down", self.sample, error="offline"),
                           g.HostState("lost", g.Snapshot([replace(self.card, total=None)], [])),
                           g.HostState("skew", replace(self.sample, gpus=[replace(self.card, free=950)]))])
        v = self.split()
        self.assertEqual((v.total, v.skipped, v.conflicts), (2000, 1, 1))
        self.assertEqual((v.free, v.assigned, v.other), (1700, 190, 110))
        self.nodes[0].current = replace(self.sample, processes=[g.Process("A", 5, "n", None, "test")])
        self.assertIsNone(self.split().share("n"))

    def test_interaction_and_resizes(self):
        d = g.Dashboard(self.monitor, self.args)
        def render(w, h):
            screen = Screen(w, h)
            d.render(g.Canvas(screen, lambda tone: g.Palette.COLORS[tone][0], motion=False))
            return " ".join(screen.text)
        for w, h in [(31, 8), (31, 24), (42, 16), (75, 23), (90, 24), (132, 32), (160, 54)]:
            self.assertIn("75.0%", render(w, h))
        x, y, *_ = next(item for item in d.users.targets if item[4] == "a" and item[2] == 1)
        d.handle((0, x + 1, y + 1))
        self.assertEqual(d.users.name, "a")
        self.assertIn("12.0%", render(90, 24))
        d.handle("p")
        self.assertIn("全员显存趋势", render(90, 24))
        d.handle("q")
        d.handle("p")
        self.assertTrue(d.users.pie)
        self.assertEqual(d.view, "users")
        self.nodes[0].current = replace(self.sample, processes=[])
        self.assertIn("其他占用", render(90, 24))
        for free, percent in [(0, "0.0%"), (1000, "100.0%")]:
            card = replace(self.card, free=free, used=1000 - free)
            self.nodes[0].current = g.Snapshot([card], [])
            self.assertIn(percent, render(132, 32))
            self.assertEqual(self.split().other, card.used)
        self.nodes[0].error = "offline"
        self.assertIn("暂无可计入", render(90, 24))

    def test_large_share_in_both_views(self):
        d = g.Dashboard(self.monitor, self.args)
        for cols, height in [(77, 22), (90, 24), (132, 32), (150, 42)]:
            for pie in (True, False):
                d.users.pie = pie
                screen = Screen(cols, height)
                with patch.object(g, "share_digits", wraps=g.share_digits) as digits:
                    d.render(g.Canvas(screen, lambda tone: g.Palette.COLORS[tone][0], motion=False))
                    digits.assert_called_once()
                    self.assertEqual(digits.call_args.args[3:], ("75.0%", "vacant"))
                self.assertTrue(any("\u2801" <= text <= "\u28ff" for text in screen.text))
                self.assertIn("750 MiB", screen.text)
        d.users.pie = True
        d.handle("1")
        with patch.object(g, "share_digits", wraps=g.share_digits) as digits:
            d.render(g.Canvas(Screen(90, 24), lambda tone: g.Palette.COLORS[tone][0]))
            self.assertEqual(digits.call_args.args[3:], ("12.0%", "gold"))

    def test_dial_clearance_and_extreme_shares(self):
        for rows in (12, 13, 15, 19, 27):
            cols = 2 * round(rows * 1.06)
            ring = {(y, x) for y, x, samples in g.ring_cells(cols, rows)}
            for ratio in (None, 0, .0001, .123, .9999, 1):
                screen = Screen(cols, rows)
                canvas = g.Canvas(screen, lambda tone: g.Palette.COLORS[tone][0])
                with patch.object(canvas, "put", wraps=canvas.put) as put:
                    g.share_digits(canvas, cols // 2, rows // 2, g.share_label(ratio), "vacant")
                self.assertEqual(len(screen.text), 3)
                for call in put.call_args_list:
                    y, x, text = call.args[:3]
                    self.assertFalse(any((y, x + i) in ring for i in range(g.width(text))))
                if ratio == .0001:
                    self.assertIn("<", screen.text[1])
                if ratio is None:
                    self.assertNotIn("%", "".join(screen.text))

    def test_snapshot(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            g.print_nodes(self.monitor, self.args)
        for text in ("75.0%", "12.0%", "7.0%", "6.0%", "空闲显存", "其他占用"):
            self.assertIn(text, output.getvalue())


if __name__ == "__main__":
    unittest.main()
