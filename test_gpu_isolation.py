"""Offline checks for the actual SSH payload. No GPU or SSH connection required."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import gputop as g


SMI = """#!/bin/sh
case "$1" in
  --query-gpu=*) kind=gpu ;;
  --query-compute-apps=*) kind=apps ;;
  *) exit 1 ;;
esac
id=${4:-all}
echo "$kind $id" >> calls
case "$MODE:$kind:$id" in
  partial:gpu:all)
    echo '0, RTX, GPU-0, 0, 0, 10000, 42, 40, 200'
    echo '2, RTX, GPU-2, 0, 0, 10000, 42, 40, 200'
    exit 255 ;;
  hang:gpu:all|hang:gpu:2) exec sleep 10 ;;
  partial:gpu:2|bad:gpu:all|bad:gpu:2|bad:gpu:3|down:gpu:*|apps:apps:all|apps:apps:2)
    echo 'Unable to determine the device handle for GPU0000:AA:00.0: Unknown Error' >&2
    exit 255 ;;
esac
if [ "$id" = all ]; then set -- 0 1 2 3; else set -- "$id"; fi
for n do
    if [ "$kind" = gpu ]; then
        echo "$n, NVIDIA RTX, GPU-$n, 0, 0, 10000, 42, 40, 200"
    else
        echo "GPU-$n, 100$n, 32, python"
    fi
done
"""


class Isolation(unittest.TestCase):
    def collect(self, mode):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for n in range(4):
                (folder / f"nvidia{n}").touch()
            for tool, body in [('nvidia-smi', SMI), ('ps', '#!/bin/sh\necho "1001 demo python task.py"')]:
                script = folder / tool
                script.write_text(body)
                script.chmod(0o755)
            probe = g.REMOTE_PROBE.replace('/dev/nvidia', './nvidia')
            # Use the normal 1.5 s probe limit. Cold starts of temporary scripts
            # on macOS can exceed 400 ms even when the fake GPU is healthy.
            env = dict(os.environ, MODE=mode, PATH=tmp + os.pathsep + os.environ['PATH'], smi_limit='1.5')
            result = subprocess.run(['sh', '-c', probe], cwd=tmp, env=env, text=True,
                                    capture_output=True, timeout=6, check=True)
            self.calls = (folder / 'calls').read_text().splitlines()
            return g.parse_probe(result.stdout)

    def test_batch_and_recovery(self):
        node = g.HostState('demo')
        good = self.collect('healthy')
        self.assertEqual(self.calls, ['gpu all', 'apps all'])
        node.record(good, 5)
        node.record(self.collect('bad'), 5)
        self.assertTrue(node.live)
        self.assertEqual(node.current.gpu_warning, 'GPU 02, 03 读取失败')
        self.assertEqual([gpu.index for gpu in g.live_gpus([node])], [0, 1])
        self.assertEqual([gpu.index for gpu in g.matching_gpus(node, True, None, None)], [0, 1])
        self.assertEqual([gpu.index for gpu in g.matching_gpus(node, False, 'demo', None)], [1])
        self.assertEqual({p.pid for p in node.current.processes}, {1000, 1001})
        self.assertNotIn('apps all', self.calls)
        self.assertNotIn('apps 2', self.calls)
        self.assertNotIn('GPU-2', node.history)
        node.record(good, 5)
        self.assertFalse(node.current.gpu_warning)
        self.assertEqual(len(node.current.gpus), 4)
        node.record(self.collect('down'), 5)
        self.assertIn('Unknown Error', node.error)
        self.assertFalse(node.live)
        self.assertEqual(g.live_gpus([node]), [])

    def test_process_only_failure(self):
        sample = self.collect('apps').snapshot
        self.assertEqual(len(sample.gpus), 4)
        self.assertFalse(sample.gpu_warning)
        self.assertIn('GPU 02 进程查询失败', sample.warning)
        self.assertEqual({p.pid for p in sample.processes}, {1000, 1001, 1003})

    def test_partial_batch_and_failed_retry(self):
        sample = self.collect('partial').snapshot
        self.assertEqual([d.index for d in sample.gpus], [0, 1, 3])
        self.assertEqual(sample.gpu_warning, 'GPU 02 读取失败')
        self.assertNotIn('apps 2', self.calls)
        self.assertEqual(len(sample.processes), 3)

    @unittest.skipUnless(shutil.which('timeout'), 'timeout not installed')
    def test_hung_card(self):
        sample = self.collect('hang').snapshot
        self.assertEqual([d.index for d in sample.gpus], [0, 1, 3])
        self.assertIn('GPU 02', sample.gpu_warning)


if __name__ == '__main__':
    unittest.main()
