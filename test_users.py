"""Offline checks for the cross-host GPU user view."""
import contextlib
import curses
import io
import time
import unittest
from types import SimpleNamespace

import gputop as g


class Screen:
    def __init__(self, cols, height):
        self.size = height, cols
        self.erase()

    def getmaxyx(self):
        return self.size

    def erase(self):
        self.text = []

    def addstr(self, y, x, text, attr):
        assert 0 <= y < self.size[0] and 0 <= x < self.size[1] - g.width(text)
        self.text.append(text)

    def refresh(self):
        pass


def samples():
    a = g.GPU(1, "demo", "A", 0, 150, 8192, None, None, None)
    b = g.GPU(3, "demo", "B", 80, 5100, 8192, None, None, None)
    first = g.Snapshot([b, a], [
        g.Process("B", 42, "alice", 4096, "python train.py --flag"),
        g.Process("B", 51, "bob", 1000, "job"),
        g.Process("A", 42, "alice", 128, "python train.py --flag"),
    ], gpu_warning="GPU 02")
    second = g.Snapshot([a], [
        g.Process("A", 42, "alice", 64, "eval"),
        g.Process("A", 77, "bob", None, "job"),
        g.Process("other", 44, "未知", None, "task"),
    ], warning="unknown owner")
    return [g.HostState("west", first), g.HostState("east", second)]


class Users(unittest.TestCase):
    def setUp(self):
        self.nodes = samples()
        self.args = SimpleNamespace(users=True, table=False, demo=False, no_mouse=False, color=True,
                                    user=None, idle=False, max_used=None, debug=False)
        self.monitor = SimpleNamespace(nodes=self.nodes)
        self.d = g.Dashboard(self.monitor, self.args)

    def render(self, cols=132, height=32):
        screen = Screen(cols, height)
        self.d.render(g.Canvas(screen, lambda name: 0))
        return " ".join(screen.text)

    def test_cross_host_and_multi_gpu(self):
        usage = g.UserUsage(g.active_samples(self.nodes, time.monotonic()))
        self.assertEqual(usage.names, ["alice", "bob", "未知"])
        u = usage.users["alice"]
        self.assertEqual((u.pids, u.cards, u.hosts, u.mib), (2, 3, 2, 4288))
        self.assertEqual([r.device for r in u.rows], ["01", "01", "03"])
        self.assertEqual((usage.partial, usage.total.missing, usage.total.pids), (2, 2, 5))
        self.assertEqual(usage.users["bob"].size, "1000 MiB+")
        self.assertEqual(usage.users["未知"].size, "—")
        self.assertEqual(usage.users["未知"].rows[0].device, "?")

    def test_filters_and_freshness(self):
        now = time.monotonic()
        self.nodes[1].stale_at = now
        active = g.active_samples(self.nodes, now)
        usage = g.UserUsage(active, idle=True)
        self.assertEqual((usage.online, usage.total.mib), (1, 128))
        self.assertFalse(g.UserUsage(active, idle=True, max_used=.01).names)
        self.assertEqual(g.UserUsage(active, "host:WEST gpu:3 pid:42 TRAin").total.mib, 4096)
        self.nodes[0].error = "offline"
        self.assertIn("暂无在线节点", self.render())

    def test_view_navigation_and_refresh(self):
        d = self.d
        self.assertIn("显存排行", self.render())
        d.handle(curses.KEY_RIGHT)
        self.assertEqual(d.users.name, "alice")
        d.handle("\n")
        self.assertEqual(d.node.host, "east")
        self.assertIn("完整命令", self.render())
        d.handle("q")
        d.handle(curses.KEY_END)
        d.handle("j")
        self.assertEqual(d.users.index, 2)
        self.nodes[1].error = "lost"
        self.render()
        self.assertEqual(d.users.index, 1)
        self.assertEqual(d.users.rows[1].device, "03")
        d.handle("0")
        for ch in "/user:bob\n":
            d.handle(ch)
        self.render()
        self.assertEqual(d.users.usage.names, ["bob"])
        for ch in "uabsent\n":
            d.handle(ch)
        self.assertIn("暂无匹配", self.render())
        d.handle("0")
        d.handle("q")
        self.assertEqual((d.view, d.node.host, d.user, d.process.query), ("overview", "west", "", ""))
        d.handle("\n")
        d.handle("a")
        self.assertEqual(d.view, "users")
        d.handle("q")
        self.assertEqual(d.view, "detail")

    def test_many_users_and_mouse(self):
        gpu = self.nodes[0].current.gpus[0]
        procs = [g.Process(gpu.uuid, i + 1, f"user{i % 30}", i, "python demo.py") for i in range(200)]
        self.nodes[:] = [g.HostState("node", g.Snapshot([gpu], procs))]
        d = self.d
        for cols, rows in [(31, 8), (48, 12), (80, 14), (90, 24), (108, 18), (132, 32)]:
            self.render(cols, rows)
            d.handle("G")
            self.render(cols, rows)
            self.assertEqual(d.users.index, 199)
            self.assertEqual(d.users.start + d.users.capacity, 200)
            d.handle("g")
        seen = set()
        for _ in range(30):
            d.handle("l")
            seen.add(d.users.name)
            self.render(90, 24)
        self.assertEqual(len(seen), 30)
        d.handle("0")
        self.render()
        x, y, _, _, name = next(t for t in d.users.targets if t[1] > 4 and t[4])
        d.handle((0, x + 1, y + 1))
        self.assertEqual(d.users.name, name)
        self.render()
        click = (0, d.users.split + 2, d.users.row_y + 1)
        d.handle(click)
        d.handle(click)
        self.assertIs(d.process.inspected, d.users.rows[0].proc)

    def test_all_curves_and_rank_shortcuts(self):
        from unittest.mock import patch
        gpu = self.nodes[0].current.gpus[0]
        rows = [g.Process(gpu.uuid, n, f"user-{n}", 20 * n, "run") for n in range(1, 31)]
        self.nodes[:] = [g.HostState("demo", g.Snapshot([gpu], rows))]
        with patch.object(g, "plot_trends", wraps=g.plot_trends) as draw:
            self.assertIn("全员显存趋势", self.render(132, 36))
            self.assertEqual(len(draw.call_args.args[5]), 30)
            self.assertEqual(draw.call_count, 4)
            self.d.handle("9")
            self.assertEqual(self.d.users.name, "user-22")
            self.d.handle("t")
            self.assertIn("最近", self.render(90, 24))
            self.assertEqual(len(draw.call_args.args[5]), 30)
            self.assertEqual(draw.call_args.args[5][0][0][-1], 440)
            self.d.handle("0")
            self.assertEqual(len(self.d.users.rows), 30)
            self.d.handle("t")
            self.assertFalse(self.d.users.expanded)
        self.render(77, 22)
        self.render(77, 32)

    def test_history_attribution_and_gaps(self):
        view = self.d.users
        view.update(self.nodes, 10, False, None)
        self.assertEqual(view.history.series("alice"), [4288])
        self.assertEqual(view.history.series("bob"), [None])
        self.assertNotIn("未知", view.usage.ranks)
        s = self.nodes[0].current
        b = s.processes[1]
        self.nodes[0].current = g.Snapshot(s.gpus, [g.replace(b, memory=9000)] + s.processes[::2],
                                           gpu_warning=s.gpu_warning)
        self.nodes[1].current = g.Snapshot(self.nodes[1].current.gpus, self.nodes[1].current.processes[:1],
                                           warning="unknown owner")
        view.update(self.nodes, 15, False, None)
        self.assertEqual(view.usage.leaders[0], "bob")
        self.assertEqual(view.history.series("alice"), [4288, 4288])
        self.assertEqual(view.history.series("bob"), [None, 9000])
        self.nodes[1].error = "lost"
        view.update(self.nodes, 20, False, None)
        self.assertEqual(view.history.series("alice")[-3:], [4288, None, 4224])
        view.query = "gpu:1"
        view.update(self.nodes, 21, False, None)
        self.assertEqual(view.history.series("alice"), [128])
        for n in range(50):
            self.nodes[0].current = g.replace(s)
            view.update(self.nodes, 26 + 5 * n, False, None)
        self.assertEqual(len(view.history.points), g.HISTORY_SIZE)

    def test_sparse_and_small_layouts(self):
        for width in (31, 57, 77, 90, 109, 140):
            for height in (8, 17, 18, 22, 24, 32):
                for large in (True, False):
                    self.d.users.expanded = large
                    self.render(width, height)
                    self.assertLess(self.d.users.row_y, height - 1)
        self.d.users.expanded = False
        self.nodes[0].current = g.Snapshot([], [])
        self.nodes[1].current = g.Snapshot([], [g.Process("missing", 9, "未知", None, "task")])
        self.render()
        self.assertEqual(self.d.users.usage.leaders, [])
        self.assertEqual(self.d.users.rows[0].proc.pid, 9)

    def test_podium_preserves_large_memory_and_name(self):
        from unittest.mock import patch
        gpu = self.nodes[0].current.gpus[0]
        users = ["user-01", "user-02", "user-03"]
        rows = [g.Process(gpu.uuid, n, name, 81920 - n * 1024, "train") for n, name in enumerate(users)]
        self.nodes[:] = [g.HostState("demo", g.Snapshot([gpu], rows))]
        for cols, height in [(90, 24), (132, 32), (150, 42)]:
            with patch.object(g, "paint_name", wraps=g.paint_name) as titles, \
                    patch.object(g, "paint_digits", wraps=g.paint_digits) as digits:
                podium = self.render(cols, height).split("全员显存趋势")[0]
                self.assertCountEqual([c.args[4] for c in titles.call_args_list], users)
                self.assertEqual(digits.call_count, 12)
                for call in titles.call_args_list:
                    _, y, _, room, name, _, _ = call.args
                    self.assertEqual(podium.count(name), 1)
                    self.assertTrue(any(d.args[1] == y + 3 for d in digits.call_args_list))
                self.assertGreaterEqual(self.d.users.capacity, 5)

    def test_nameplate_preserves_case_and_distinct_suffixes(self):
        for name in ("O0I1l_MiX.07", "研究员甲", "long_username_with_underscores_001", "用户-0123456789_项目组"):
            for cols in (18, 21, 36):
                lines = g.name_lines(name, cols)
                self.assertLessEqual(len(lines), 2)
                self.assertTrue(all(g.width(line) <= cols for line in lines))
                self.assertEqual("".join(lines), name)
        for cols in range(17, 34):
            for suffix in ("_0001", "_0002"):
                name = "非常长的用户名" * 7 + suffix
                lines = g.name_lines(name, cols)
                self.assertTrue(all(g.width(line) <= cols for line in lines))
                self.assertTrue(lines[-1].endswith(suffix))
                self.assertIn("…", lines[-1])

    def test_long_names_and_large_values(self):
        gpu = self.nodes[0].current.gpus[0]
        names = ["研究员甲", "long_username_with_underscores_001", "MiX-ed.02"]
        rows = [g.Process(gpu.uuid, n, name, 512000 - n, "train") for n, name in enumerate(names)]
        self.nodes[:] = [g.HostState("demo", g.Snapshot([gpu], rows))]
        for cols in (77, 90, 124, 165):
            text = self.render(cols, 24)
            self.assertIn("研究员甲", text)
            self.assertIn("MiX-ed.02", text)
            self.assertIn("GiB", text)
            self.assertIn("001", text)

    def test_missing_sample_and_focus_label(self):
        self.render()
        self.d.handle("1")
        self.assertIn(" 4.19 GiB ", self.render())
        self.d.handle("2")
        self.assertIsNone(self.d.users.history.series("bob")[-1])
        screen = Screen(45, 10)
        g.plot_trends(g.Canvas(screen, lambda name: 0), 1, 1, 25, 4,
                      [([2048, None], "gold", "normal")], (0, 4096), "rule", None)
        self.assertNotIn("●", screen.text)
        self.assertNotIn(" 1000 MiB ", self.render().split("全员显存趋势")[1].split("显存排行")[0])

    def test_cli(self):
        self.args.user = "alice"
        with contextlib.redirect_stdout(io.StringIO()) as out:
            g.print_nodes(self.monitor, self.args)
        self.assertEqual(out.getvalue().count("PID 42"), 3)
        self.assertIn("4.19 GiB  2 进程", out.getvalue())
        self.assertNotIn("bob", out.getvalue())
        self.assertNotIn("--flag", out.getvalue())


if __name__ == "__main__":
    unittest.main()
