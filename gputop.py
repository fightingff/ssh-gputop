#!/usr/bin/env python3
"""Terminal dashboard for NVIDIA GPUs on SSH hosts. Python 3.9+, OpenSSH."""
import argparse
from bisect import bisect_right
from functools import cached_property, lru_cache
import asyncio
import csv
import curses
import fnmatch
import glob
import math
import os
import re
import shlex
import shutil
import signal
import sys
import time
import unicodedata
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

VERSION = "3.1.1"
TARGET_PATTERNS = ("gpu*", "cuda*", "nvidia*", "4090*", "5090*")
EXCLUDED_HOSTS = {"github.com", "gitlab.com", "gitee.com", "bitbucket.org",
                  "ssh.github.com"}
HISTORY_SIZE = 36
SAMPLE_PULSE = .15
SWEEP_SECONDS = .65
ECHO_SECONDS = .80
NAV_SECONDS = .58
SWEEP_STEP = .05
PEAK_SAMPLES = 12
IDLE_TOTAL_PERCENT = 30
LOW_VRAM_RATIO = .50
MARKER = "__GPUTOP_V2_"
DIGIT_KEYS = "123456789"
BRAILLE_MASKS = ((1, 8), (2, 16), (4, 32), (64, 128))
GPU_AVAILABILITY = {
    "idle": ("空闲", "good"),
    "low": ("低载", "warn"),
}
GPU_CARD_BACKGROUNDS = {"idle": 235, "low": 234}
IDLE_GPU_EDGE = "▌"
GPU_CARD_ROLES = {
    "card", "card_muted", "card_edge", "card_aqua", "card_aqua_deep", "card_violet", "card_violet_deep",
    "gpu_frame", "lane_warn", "rail_aqua", "rail_aqua_tip", "rail_violet", "rail_violet_tip", "peak",
}

# Restrict ps to PIDs returned by nvidia-smi. A failed ps lookup can mean a process
# exited between the two queries, so keep the GPU data and report unknown owners.
REMOTE_PROBE = r"""export LC_ALL=C
gpu_query=--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,memory.free
app_query=--query-compute-apps=gpu_uuid,pid,used_memory,process_name
fmt=--format=csv,noheader,nounits
smi() {
    if command -v timeout >/dev/null 2>&1; then
        timeout -k 0.2 "${smi_limit:-1.5}" nvidia-smi "$@"
    else
        nvidia-smi "$@"
    fi
}

# Run cards concurrently without writing files on the host. Keep each line
# in a separate small write so multiple processes can share the same pipe.
per_card() {
    query=$1
    shift
    for id do
        (
            rows=$(smi "$query" "$fmt" -i "$id" 2>/dev/null)
            rc=$?
            if [ "$query" = "$gpu_query" ]; then
                case "$rows" in "$id,"*) ;; *) rc=1 ;; esac
            fi
            if [ "$rc" -ne 0 ]; then
                printf '!failed %s\n' "$id"
            elif [ -n "$rows" ]; then
                printf '%s\n' "$rows" | while IFS= read -r row; do printf '%s\n' "$row"; done
            fi
        ) &
    done
    wait
}

printf '\n__GPUTOP_V2_HOST_START__\n'
awk '$1 == "cpu" { print; exit }' /proc/stat 2>/dev/null
printf '\n__GPUTOP_V2_GPU__\n'
gpus=$(smi "$gpu_query" "$fmt" 2>&1)
gpu_status=$?
case "$gpus" in *"Unable to determine"*|*"GPU is lost"*|"") gpu_status=1 ;; esac
if [ "$gpu_status" -ne 0 ]; then
    ids=
    for dev in /dev/nvidia[0-9]*; do
        id=${dev##*/nvidia}
        case "$id" in *[!0-9]*|"") continue ;; esac
        ids="$ids $id"
    done
    if [ -n "$ids" ] && command -v nvidia-smi >/dev/null 2>&1; then
        recovered=$(per_card "$gpu_query" $ids)
        gpus=$(printf '%s\n%s\n' "$gpus" "$recovered")
    fi
fi
printf '%s\n__GPUTOP_V2_GPU_STATUS__ %s\n' "$gpus" "$gpu_status"

# If GPU enumeration failed, skip the second all-device NVML call altogether.
apps=
apps_status=$gpu_status
if [ "$gpu_status" -eq 0 ]; then
    apps=$(smi "$app_query" "$fmt" 2>&1)
    apps_status=$?
    case "$apps" in *"Unable to determine"*|*"GPU is lost"*) apps_status=1 ;; esac
fi
if [ "$apps_status" -ne 0 ]; then
    readable=$(printf '%s\n' "$gpus" | awk -F, '
        NF >= 9 && $1 ~ /^[0-9]+$/ {ok[$1]=1}
        /^!failed [0-9]+$/ {delete ok[substr($0,9)]}
        END {for (id in ok) print id}
    ')
    if [ -n "$readable" ]; then
        apps=$(per_card "$app_query" $readable)
        apps_status=0
    fi
fi
printf '__GPUTOP_V2_APPS__ %s\n%s\n__GPUTOP_V2_PS__\n' "$apps_status" "$apps"
if [ "$apps_status" -eq 0 ] && [ -n "$apps" ]; then
    printf '%s\n' "$apps" | awk -F, '
        $2 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ {
            gsub(/[[:space:]]/, "", $2)
            if (!seen[$2]++) ids = ids (ids == "" ? "" : ",") $2
        }
        END { if (ids != "") print ids }
    ' | while IFS= read -r ids; do ps -ww -p "$ids" -o pid= -o user:64= -o args= 2>/dev/null; done
fi
printf '__GPUTOP_V2_HOST__\n'
awk '
    $1 == "cpu" { print }
    $1 ~ /^cpu[0-9]+$/ { cores++ }
    END { if (cores) print "cores", cores }
' /proc/stat 2>/dev/null
awk '$1 == "MemTotal:" || $1 == "MemAvailable:" { print }' /proc/meminfo 2>/dev/null
awk 'NR == 1 { print "load", $1; exit }' /proc/loadavg 2>/dev/null
printf '__GPUTOP_V2_END__\n'
"""


def clean(text):
    return "".join(" " if ch == "\t" else ch for ch in text
                   if ch == "\t" or not unicodedata.category(ch).startswith("C"))


@lru_cache(maxsize=4096)
def width_of(ch):
    if unicodedata.category(ch) in {"Mn", "Me", "Cf"}:
        return 0
    return 2 if unicodedata.east_asian_width(ch) in {"F", "W"} else 1


def width(text):
    return sum(map(width_of, text))


def clip(text, columns):
    if text.isascii():
        return text[:max(0, columns)]
    end = 0
    for ch in text:
        columns -= width_of(ch)
        if columns < 0:
            break
        end += 1
    return text[:end]


def shorten(text, columns):
    return text if width(text) <= columns else (clip(text, columns - 1) + "…" if columns else "")


def pad(text, columns):
    text = shorten(text, columns)
    return text + " " * (columns - width(text))


def tail_from(text, offset):
    i = 0
    while i < len(text) and offset > 0:
        offset -= width_of(text[i])
        i += 1
    return text[i:]


def number(field):
    try:
        value = float(field.split()[0])
    except (ValueError, IndexError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    uuid: str
    util: Optional[float]
    used: Optional[float]
    total: Optional[float]
    temp: Optional[float]
    power: Optional[float]
    limit: Optional[float]
    free: Optional[float] = None

    @property
    def memory_ratio(self):
        return self.used / self.total if self.used is not None and self.total else None

    def idle(self, max_used=None):
        return self.availability(max_used) == "idle"

    def availability(self, max_used=None):
        ratio = self.memory_ratio
        if ratio is None:
            return None
        if (self.util is not None and self.used * 100 < (IDLE_TOTAL_PERCENT - self.util) * self.total
                and (max_used is None or self.used <= max_used * 1024)):
            return "idle"
        return "low" if ratio <= LOW_VRAM_RATIO else None

    @property
    def available_mib(self):
        if self.memory_ratio is None:
            return None
        free = self.free if self.free is not None and self.free <= self.total else self.total - self.used
        return max(0, free)

    def free_memory_label(self):
        free = self.available_mib
        return f"余{free / 1024:.1f}G" if free is not None else "—"


@dataclass(frozen=True)
class Process:
    uuid: str
    pid: int
    user: str
    memory: Optional[float]
    command: str


@dataclass(frozen=True)
class CpuTicks:
    total: int
    idle: int

    def load_since(self, earlier):
        if earlier is None:
            return None
        elapsed = self.total - earlier.total
        idle = self.idle - earlier.idle
        if elapsed <= 0 or not 0 <= idle <= elapsed:
            return None
        return 100 * (elapsed - idle) / elapsed


@dataclass(frozen=True)
class Telemetry:
    ticks: Optional[CpuTicks] = None
    cpu: Optional[float] = None
    logical_cpus: Optional[int] = None
    ram_used: Optional[float] = None  # MiB
    ram_total: Optional[float] = None  # MiB
    load_1m: Optional[float] = None

    @property
    def ram_ratio(self):
        return self.ram_used / self.ram_total if self.ram_used is not None and self.ram_total else None


def cpu_ticks(lines):
    for line in lines:
        fields = line.split()
        if fields and fields[0] == "cpu" and len(fields) >= 5:
            try:
                values = [int(field) for field in fields[1:9]]
            except ValueError:
                continue
            if min(values) < 0:
                continue
            # Guest ticks are already included in user/nice. I/O wait is not CPU work.
            return CpuTicks(sum(values), sum(values[3:5]))
    return None


def parse_telemetry(start, end):
    fields = dict(line.split(maxsplit=1) for line in end if len(line.split(maxsplit=1)) == 2)
    total = number(fields.get("MemTotal:", ""))
    available = number(fields.get("MemAvailable:", ""))
    used = (total - available) / 1024 if total and available is not None and available <= total else None
    cores = number(fields.get("cores", ""))
    ticks = cpu_ticks(end)
    return Telemetry(ticks, ticks.load_since(cpu_ticks(start)) if ticks else None,
                     int(cores) if cores else None, used, total / 1024 if total else None,
                     number(fields.get("load", "")))


@dataclass
class Snapshot:
    gpus: list[GPU]
    processes: list[Process]
    warning: str = ""
    telemetry: Telemetry = field(default_factory=Telemetry)
    gpu_warning: str = ""
    owners: dict = field(init=False, repr=False)

    def __post_init__(self):
        self.owners = defaultdict(dict)
        for proc in self.processes:
            users = self.owners[proc.uuid]
            if proc.user not in users:
                users[proc.user] = None
            if proc.memory is not None:
                users[proc.user] = (users[proc.user] or 0) + proc.memory

    def owner_summary(self, uuid):
        owners = self.owners.get(uuid, {})
        return ", ".join(f"{user} {memory / 1024:.1f}G" if memory is not None else user
                         for user, memory in sorted(owners.items(), key=lambda item: -(item[1] or 0)))


@dataclass(frozen=True)
class Result:
    snapshot: Optional[Snapshot] = None
    error: str = ""
    latency: float = 0


def diagnostic(output, default):
    messages = [clean(line.strip()) for line in output.splitlines() if line.strip()]
    return next((line for line in messages if not line.startswith("Warning: ")), default)[:300]


def parse_probe(stdout):
    prefix = re.escape(MARKER)
    marker = re.compile(r"^" + prefix + r"(HOST_START|GPU|GPU_STATUS|APPS|PS|HOST|END)__(?: (\d+))?$")
    sections = {}
    statuses = {}
    current = None
    for line in stdout.splitlines():
        match = marker.fullmatch(line)
        if match:
            current = match[1]
            sections[current] = []
            if match[2] is not None:
                statuses[current] = int(match[2])
        elif current:
            sections[current].append(line)

    gpu_sections = [key for key in sections if key not in {"HOST_START", "HOST"}]
    if gpu_sections != ["GPU", "GPU_STATUS", "APPS", "PS", "END"] or statuses.keys() != {"GPU_STATUS", "APPS"}:
        return Result(error="GPU 探测返回不完整")

    def failed_ids(section):
        return {int(line[8:]) for line in sections[section] if re.fullmatch(r"!failed [0-9]+", line)}

    def card_labels(indices):
        return "GPU " + ", ".join(f"{idx:02d}" for idx in sorted(indices))

    # Some NVML failures still return good CSV records alongside diagnostics.
    missing = failed_ids("GPU")
    gpus = {}
    for row in csv.reader(sections["GPU"], skipinitialspace=True):
        cols = [clean(value.strip()) for value in row]
        if len(cols) not in (9, 10) or not re.fullmatch(r"\d+", cols[0]) or not cols[2]:
            continue
        name = re.sub(r"^(?:NVIDIA (?:GeForce )?|Tesla )", "", cols[1])
        util, used, total, temp, power, limit = map(number, cols[3:9])
        free = number(cols[9]) if len(cols) == 10 else None
        if util is not None and util > 100:
            util = None
        index = int(cols[0])
        if index in missing:
            continue
        gpus[index] = GPU(index, name, cols[2], util, used, total, temp, power, limit, free)
    if not gpus:
        errors = "\n".join(line for line in sections["GPU"] if not line.startswith("!failed "))
        return Result(error=diagnostic(errors, "未检测到 NVIDIA GPU"))

    gpu_warning = ""
    if missing:
        gpu_warning = card_labels(missing) + " 读取失败"
    elif statuses["GPU_STATUS"]:
        gpu_warning = "整机查询异常，显示可读取的 GPU"
    warning = ""
    proc_rows = []
    if statuses["APPS"]:
        warning = diagnostic("\n".join(sections["APPS"]), "计算进程查询失败")
    else:
        owners = {}
        for line in sections["PS"]:
            fields = line.split(maxsplit=2)
            if len(fields) >= 2 and re.fullmatch(r"\d+", fields[0]):
                owners[int(fields[0])] = clean(fields[1]), clean(fields[2]) if len(fields) == 3 else ""
        for row in csv.reader(sections["APPS"], skipinitialspace=True):
            if len(row) < 3 or not re.fullmatch(r"\d+", row[1].strip()):
                continue
            uuid, pid, memory = clean(row[0].strip()), int(row[1]), number(row[2])
            user, command = owners.get(pid, ("未知", ""))
            proc_rows.append(Process(uuid, pid, user, memory,
                                     command or clean(", ".join(row[3:]).strip()) or "—"))
        warnings = []
        app_failures = failed_ids("APPS")
        if app_failures:
            warnings.append(card_labels(app_failures) + " 进程查询失败")
        uuids = {gpu.uuid for gpu in gpus.values()}
        if any(proc.uuid not in uuids for proc in proc_rows):
            warnings.append("部分 GPU UUID 未映射，以 ? 标记")
        if any(proc.pid not in owners for proc in proc_rows):
            warnings.append("部分 PID 的用户无法读取")
        warning = " · ".join(warnings)
    telemetry = parse_telemetry(sections.get("HOST_START", ()), sections.get("HOST", ()))
    return Result(Snapshot([gpus[i] for i in sorted(gpus)], proc_rows, warning, telemetry, gpu_warning))


async def stop_ssh(proc, read_task=None):
    # ProxyJump/ProxyCommand can have children. The session is dedicated to this probe.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if read_task is None:
        await proc.communicate()
    else:
        await read_task


async def probe(host, timeout):
    started = time.monotonic()
    # Up to three sequential rounds, leaving time for SSH, ps and cleanup.
    remote = f"smi_limit={max(.05, timeout / 4):.3f}\n" + REMOTE_PROBE
    args = ["ssh", "-nT", "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes",
            "-o", "ControlMaster=no", "-o", "PermitLocalCommand=no",
            "-o", "ConnectionAttempts=1", "-o", f"ConnectTimeout={math.ceil(timeout)}",
            "--", host, remote]
    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True))
    try:
        proc = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        try:
            proc = await spawn
        except OSError:
            pass
        else:
            await stop_ssh(proc)
        raise
    except OSError as exc:
        return Result(error=f"无法启动 SSH · {exc}")

    read = asyncio.create_task(proc.communicate())
    try:
        stdout, stderr = await asyncio.wait_for(asyncio.shield(read), timeout)
    except asyncio.TimeoutError:
        await stop_ssh(proc, read)
        return Result(error=f"SSH/GPU 探测超时（{timeout:g}s）", latency=timeout * 1000)
    except asyncio.CancelledError:
        await stop_ssh(proc, read)
        raise

    latency = (time.monotonic() - started) * 1000
    if proc.returncode:
        return Result(error=diagnostic(stderr.decode("utf-8", "replace"),
                                       f"SSH 退出码 {proc.returncode}"), latency=latency)
    try:
        result = parse_probe(stdout.decode("utf-8", "replace"))
    except csv.Error:
        return Result(error="GPU 探测返回了无法解析的 CSV", latency=latency)
    return Result(result.snapshot, result.error, latency)


def matches(host, patterns):
    def match(pattern):
        return re.fullmatch(re.escape(pattern.lower()).replace(r"\*", ".*").replace(r"\?", "."), host.lower())
    return (any(match(p) for p in patterns if not p.startswith("!"))
            and not any(match(p[1:]) for p in patterns if p.startswith("!")))


def ssh_targets(config=Path("~/.ssh/config")):
    """Discover explicit aliases and the first static HostName applying to each alias."""
    config = config.expanduser()
    directives = []

    def read(path, stack):
        real_path = path.resolve()
        if real_path in stack or len(stack) >= 16:
            return
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        for line in text.splitlines():
            match = re.match(r"^\s*([a-zA-Z][a-zA-Z0-9]*)\s*(?:=\s*)?(.*)$", line)
            if not match:
                continue
            key = match[1].lower()
            if key not in {"match", "host", "hostname", "include"}:
                continue
            try:
                args = shlex.split(match[2], comments=True)
            except ValueError:
                continue
            if key == "include":
                for pattern in args:
                    include = Path(pattern).expanduser()
                    for file in sorted(glob.glob(str(config.parent / include))):
                        start = len(directives)
                        read(Path(file), stack | {real_path})
                        if len(directives) != start:
                            directives.insert(start, ("include_start", []))
                            directives.append(("include_end", []))
            else:
                directives.append((key, args))

    read(config, set())
    aliases = {}
    for key, patterns in directives:
        if key == "host":
            for alias in patterns:
                if not any(c in alias for c in "*?!") and not alias.startswith("-"):
                    aliases.setdefault(alias.lower(), alias)

    hosts = {}
    for alias in aliases.values():
        applies = True
        parents = []
        hostname = ""
        for key, args in directives:
            if key == "include_start":
                parents.append(applies)
            elif key == "include_end":
                applies = parents.pop()
            elif key == "host":
                applies = all(parents) and matches(alias, args)
            elif key == "match":
                applies = all(parents) and [arg.lower() for arg in args] == ["all"]
            elif key == "hostname" and applies and args:
                hostname = args[0].replace("%h", alias)
                break
        hosts[alias] = hostname
    return hosts


def select_targets(aliases, patterns, include_all):
    def allowed(host):
        return host.lower() not in EXCLUDED_HOSTS

    if patterns:
        targets = []
        for pattern in patterns:
            matches_pattern = [alias for alias in aliases if fnmatch.fnmatchcase(alias.lower(), pattern.lower())]
            if not matches_pattern and not any(c in pattern for c in "*?["):
                matches_pattern = [pattern]
            targets.extend(matches_pattern)
        return dict.fromkeys(targets, "")

    targets = {}
    for alias, hostname in aliases.items():
        if not allowed(alias):
            continue
        if include_all:
            targets[alias] = ""
            continue
        if any(service in alias.lower() for service in ("github", "gitlab", "gitee")):
            continue
        for pattern in TARGET_PATTERNS:
            if matches(alias, [pattern]):
                targets[alias] = f"Host 匹配 {pattern}"
                break
            if hostname and matches(hostname, [pattern]):
                targets[alias] = f"HostName 匹配 {pattern}"
                break
    return targets


@dataclass
class HostState:
    host: str
    current: Optional[Snapshot] = None
    error: str = ""
    successful_at: float = 0
    stale_at: float = math.inf
    interval: float = 5
    changed: set = field(default_factory=set)
    latency: float = 0
    due: float = 0
    busy: bool = False
    queued: bool = False
    failures: int = 0
    history: dict = field(default_factory=dict)
    cpu_history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_SIZE))

    # Read-only snapshots may be created with no running loop. In Python 3.9
    # Event binds to its loop at construction, so create it on first use.
    @cached_property
    def refresh(self):
        return asyncio.Event()

    def fresh_at(self, now):
        return self.current is not None and not self.error and now < self.stale_at

    @property
    def live(self):
        return self.fresh_at(time.monotonic())

    def pulsing(self, now):
        return self.fresh_at(now) and 0 <= now - self.successful_at < SAMPLE_PULSE

    def sweep_phase(self, now):
        if self.changed and self.fresh_at(now):
            return effect_phase(now, self.successful_at, SWEEP_SECONDS)
        return None

    def effect_tick(self, now):
        phase = self.sweep_phase(now)
        step = None if phase is None else int(phase * SWEEP_SECONDS / SWEEP_STEP)
        return self.pulsing(now), step

    @property
    def status(self):
        if self.error:
            return ("缓存", "warn") if self.current else ("失败", "bad")
        if self.current:
            return ("在线", "good") if self.live else ("过期", "warn")
        return ("连接中", "muted")

    def record(self, result, interval):
        now = time.monotonic()
        previous = self.current
        previous_ticks = previous.telemetry.ticks if self.fresh_at(now) else None
        self.error = result.error
        self.latency = result.latency
        self.interval = interval
        self.changed.clear()
        if result.snapshot is not None:
            sample = result.snapshot
            telemetry = sample.telemetry
            measured = telemetry.ticks.load_since(previous_ticks) if telemetry.ticks else None
            if measured is not None:
                sample = replace(sample, telemetry=replace(telemetry, cpu=measured))
            self.changed = changed_metrics(previous, sample)
            self.current = sample
            self.cpu_history.append(sample.telemetry.cpu)
            self.successful_at = now
            # Allow a normal SSH turnaround while detecting a probe that has not returned.
            self.stale_at = now + max(2 * interval, interval + result.latency / 1000 + .25)
            self.failures = 0
            self.history = {gpu.uuid: self.history.get(gpu.uuid, deque(maxlen=HISTORY_SIZE))
                            for gpu in self.current.gpus}
            for gpu in self.current.gpus:
                self.history[gpu.uuid].append(gpu.util)
        else:
            self.failures += 1
            self.cpu_history.append(None)
            for samples in self.history.values():
                samples.append(None)
        delay = interval * 2 ** min(max(0, self.failures - 1), 6)
        self.due = now + max(interval, min(delay, 60))


class Monitor:
    def __init__(self, hosts, args, collector=probe):
        self.nodes = [HostState(host) for host in hosts]
        self.slots = asyncio.Semaphore(args.jobs)
        self.interval = args.interval
        self.timeout = args.timeout
        self.collector = collector
        self.revision = 0
        self.tasks = []

    async def sample(self, node):
        node.queued = True
        async with self.slots:
            node.queued = False
            node.busy = True
            self.revision += 1
            try:
                result = await self.collector(node.host, self.timeout)
                node.record(result, self.interval)
            finally:
                node.busy = False
                self.revision += 1

    async def track(self, node):
        while True:
            node.refresh.clear()
            await self.sample(node)
            try:
                await asyncio.wait_for(node.refresh.wait(), max(0, node.due - time.monotonic()))
            except asyncio.TimeoutError:
                pass

    def refresh(self):
        for node in self.nodes:
            if not node.busy and not node.queued:
                node.refresh.set()

    def start(self):
        self.tasks = [asyncio.create_task(self.track(node)) for node in self.nodes]

    def check(self):
        for task in self.tasks:
            if task.done():
                task.result()

    async def once(self):
        await asyncio.gather(*(self.sample(node) for node in self.nodes))

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


def demo_hosts():
    return ["node-01", "node-02", "node-03", "node-04", "node-05"]


def demo_snapshot(host, index, step):
    specs = [("RTX 4090", 24564, 4), ("RTX 5090", 32607, 3),
             ("A100 80GB", 81920, 2), ("RTX 3090", 24576, 2)]
    name, vram, count = specs[index]
    users = ("user-01", "user-02", "user-03", "user-04")
    scripts = ("train_diffusion.py", "eval_retrieval.py", "pretrain_vit.py", "finetune.py")
    gpus, procs = [], []
    for i in range(count):
        idle = (index + i) % 4 == 1
        wave = (math.sin(step * 0.51 + i * 1.3 + index) + 1) / 2
        util = round(wave * 5 if idle else 22 + 76 * wave)
        if index == 0 and i == 3:  # Simulate a quiet process that still holds VRAM.
            util = 3 + round(9 * wave)
        used = int(512 * wave if idle else vram * (0.22 + 0.14 * (i + 1) + 0.03 * wave))
        uuid = f"GPU-{host}-{i}"
        gpus.append(GPU(i, name, uuid, util, used, vram, 39 + round(util * .48),
                        31 + round(util * 2.7), 450, vram - used))
        if not idle:
            user = users[(i + index) % len(users)]
            command = (f"/home/{user}/.venv/bin/python -u /srv/experiments/vision/{scripts[i]}"
                       " --config configs/model.yaml --batch-size 64 --precision bf16"
                       " --checkpoint-dir /mnt/checkpoints/vision/experiment-042")
            workers = 2 if i % 2 == 0 else 1
            procs.append(Process(uuid, 89130 + index * 100 + i, user, max(0, used - 164 - workers * 384), command))
            for worker in range(workers):
                worker_command = (f"/home/{user}/.venv/bin/python -B -c from multiprocessing.spawn import spawn_main;"
                                  f" spawn_main(tracker_fd=60, pipe_handle={64 + worker}) --multiprocessing-fork")
                procs.append(Process(uuid, 90130 + index * 100 + 4 * i + worker, user, 384, worker_command))
    cpu_wave = (math.sin(step * .57 + index * .8) + 1) / 2
    ram_total = (256 if index < 2 else 512) * 1024
    telemetry = Telemetry(cpu=20 + cpu_wave * 57, logical_cpus=(64, 48, 128, 32)[index],
                          ram_used=ram_total * (.30 + .23 * cpu_wave), ram_total=ram_total,
                          load_1m=5 + index * 2 + cpu_wave * 19)
    return Snapshot(gpus, procs, telemetry=telemetry)


async def demo_probe(host, timeout):
    index = demo_hosts().index(host)
    await asyncio.sleep(0.03 + index * 0.06)
    if index in (3, 4):
        message = "演示连接中断" if index == 3 else "演示节点未连通"
        return Result(error=message, latency=238)
    return Result(demo_snapshot(host, index, time.monotonic()), latency=28 + index * 34)


def seed_demo(nodes, interval):
    for index, node in enumerate(nodes):
        if index >= 4:
            continue
        for step in range(HISTORY_SIZE, 0, -1):
            node.record(Result(demo_snapshot(node.host, index, time.monotonic() - step), latency=28 + index * 34),
                        interval)
        if index == 3:
            node.successful_at -= 17
            node.record(Result(error="演示连接中断", latency=238), interval)


def percent(value, *, threshold=None):
    if value is None:
        return "—"
    rounded = f"{value:.0f}%"
    if threshold is not None and value > threshold and rounded == f"{threshold:g}%":
        return ">" + rounded
    return rounded


def system_memory(telemetry):
    if not telemetry.ram_total:
        return "—"
    used = "—" if telemetry.ram_used is None else f"{telemetry.ram_used / 1024:.1f}"
    return f"{used}/{telemetry.ram_total / 1024:.1f} GiB"


def memory(gpu):
    used = "—" if gpu.used is None else f"{gpu.used / 1024:.1f}"
    total = "—" if not gpu.total else f"{gpu.total / 1024:.1f}"
    return f"{used}/{total}G"


def ram_percent(telemetry):
    ratio = telemetry.ram_ratio
    return percent(None if ratio is None else ratio * 100)


def gpu_vram_percent(gpu):
    ratio = gpu.memory_ratio
    return percent(None if ratio is None else ratio * 100, threshold=LOW_VRAM_RATIO * 100)


def sample_metrics(sample):
    telemetry = sample.telemetry
    values = {"cpu": percent(telemetry.cpu), "ram": ram_percent(telemetry),
              "ram_capacity": system_memory(telemetry), "gpu_mean": percent(average_load(sample.gpus))}
    for gpu in sample.gpus:
        values[(gpu.uuid, "util")] = percent(gpu.util)
        values[(gpu.uuid, "vram")] = gpu_vram_percent(gpu)
        values[(gpu.uuid, "capacity")] = memory(gpu)
    for proc in sample.processes:
        values[process_identity(proc)] = process_size(proc.memory)
    return values


def changed_metrics(previous, current):
    if previous is None:
        return set()
    before = sample_metrics(previous)
    return {key for key, value in sample_metrics(current).items()
            if key in before and value != before[key]}


def process_memory(proc):
    return "—" if proc.memory is None else f"{proc.memory:.0f}M"


def live_gpus(nodes):
    return [gpu for node in nodes if node.live for gpu in node.current.gpus]


def memory_totals(gpus):
    known = [gpu for gpu in gpus if gpu.memory_ratio is not None]
    if not known:
        return "—"
    partial = "*" if len(known) != len(gpus) else ""
    return f"{sum(gpu.used for gpu in known)/1024:.0f}/{sum(gpu.total for gpu in known)/1024:.0f}G{partial}"


def age(seconds):
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds // 60 % 60:02d}m"


def matching_gpus(node, idle_only, user, max_used):
    if not node.current or ((idle_only or user) and not node.live):
        return []
    return [gpu for gpu in node.current.gpus
            if (not idle_only or gpu.idle(max_used))
            and (not user or user in node.current.owners.get(gpu.uuid, {}))]


def bar(value, size):
    if value is None:
        return "─" * size
    eighths = round(max(0, min(value, 1)) * size * 8)
    full, partial = divmod(eighths, 8)
    return ("█" * full + "▏▎▍▌▋▊▉"[partial - 1] * bool(partial)).ljust(size, "─")


def spark(values, size):
    return "".join("·" if value is None else "▁▂▃▄▅▆▇█"[round(value * 7 / 100)]
                   for value in list(values)[-size:]).rjust(size)


def temp_tone(temp):
    if temp is None:
        return "muted"
    if temp >= 80:
        return "bad"
    return "warn" if temp >= 70 else "normal"


GPU_FIELDS = {
    "device": "GPU / 型号",
    "util": "负载",
    "memory": "显存 / GiB",
    "temp": "温度",
    "power": "功耗",
    "trend": "最近负载",
    "users": "占用用户",
}


def gpu_columns(columns, detail=False):
    if columns < 54:
        return [("device", max(6, columns - 19)), ("util", 6), ("memory", 13)]
    if columns < 72:
        return [("device", columns - 38), ("util", 13), ("memory", 18), ("temp", 7)]
    fields = [("device", 18), ("util", 14), ("memory", 21), ("temp", 7), ("power", 10 if detail and columns >= 90 else 7)]
    remaining = columns - sum(size for _, size in fields)
    if remaining >= 26:
        fields.append(("trend", 14))
        remaining -= 14
    fields.append(("users", remaining))
    return fields


def gpu_cell(node, gpu, key, size, max_used):
    if key == "device":
        state = gpu.availability(max_used) if node.live else None
        label, tone = GPU_AVAILABILITY.get(state, ("", "normal"))
        device = f"#{gpu.index:02d}"
        if state and size >= 10:
            device += f" {label}"
        return f"{device} {gpu.name}", tone
    if key == "util":
        value = percent(gpu.util)
        if size >= 11:
            value = bar(None if gpu.util is None else gpu.util / 100, size - 7) + f" {value:>4}"
        return value, "aqua"
    if key == "memory":
        value = memory(gpu)
        if size >= 18:
            value = bar(gpu.memory_ratio, size - 15) + f" {value:>12}"
        return value, "violet"
    if key == "temp":
        return ("—" if gpu.temp is None else f"{gpu.temp:.0f}°"), temp_tone(gpu.temp)
    if key == "power":
        value = "—" if gpu.power is None else f"{gpu.power:.0f}"
        if size >= 10 and gpu.limit is not None:
            return f"{value}/{gpu.limit:.0f}W", "normal"
        return f"{value}W" if gpu.power is not None else value, "normal"
    if key == "trend":
        return spark(node.history.get(gpu.uuid, ()), size - 2), "aqua"
    owners = node.current.owner_summary(gpu.uuid)
    state = gpu.availability(max_used) if node.live else None
    if state:
        _, tone = GPU_AVAILABILITY[state]
        return gpu.free_memory_label() + (f" · {owners}" if owners else ""), tone
    return owners or "—", "normal"


NUMBER_ART = {
    "0": ("▛▀▜", "▌ ▐", "▙▄▟"),
    "1": (" ▟ ", " ▐ ", " ▟ "),
    "2": ("▀▀▜", "▛▀▀", "▙▄▄"),
    "3": ("▀▀▜", " ▀▜", "▄▄▟"),
    "4": ("▌ ▐", "▙▄▟", "  ▐"),
    "5": ("▛▀▀", "▀▀▜", "▄▄▟"),
    "6": ("▛▀▀", "▛▀▜", "▙▄▟"),
    "7": ("▀▀▜", "  ▐", "  ▐"),
    "8": ("▛▀▜", "▛▀▜", "▙▄▟"),
    "9": ("▛▀▜", "▀▀▜", "▄▄▟"),
    "—": ("   ", "▀▀▀", "   "),
}
CARD_HEIGHT = 4
CARD_STRIDE = CARD_HEIGHT + 1
DETAIL_CARD_HEIGHT = CARD_HEIGHT + 1
DETAIL_CARD_STRIDE = DETAIL_CARD_HEIGHT + 1


def average_load(gpus):
    values = [gpu.util for gpu in gpus if gpu.util is not None]
    return sum(values) / len(values) if values else None


def effect_phase(now, started, duration):
    elapsed = now - started
    return elapsed / duration if 0 <= elapsed < duration else None


def effect_tick(now, started, duration):
    phase = effect_phase(now, started, duration)
    return None if phase is None else int(phase * duration / SWEEP_STEP)


def plot_sample_y(sample, height, bottom, top):
    last_dot = 4 * height - 1
    return last_dot - round(min(1, max(0, (sample - bottom) / (top - bottom))) * last_dot)


def braille_plot(samples, columns, height, stretch=False, bottom=0, top=100, thick=False):
    """Plot recent samples on a two-by-four dot grid per terminal cell."""
    if columns <= 0 or height <= 0:
        return []
    dots = [[0] * columns for _ in range(height)]
    values = list(samples)[-2 * columns:]
    last = None

    def set_dot(x, y):
        dots[y // 4][x // 2] |= BRAILLE_MASKS[y % 4][x % 2]
        if thick:
            edge = y + 1 if y < 4 * height - 1 else y - 1
            dots[edge // 4][x // 2] |= BRAILLE_MASKS[edge % 4][x % 2]

    for index, sample in enumerate(values):
        if sample is None:
            last = None
            continue
        if stretch and len(values) > 1:
            x = round(index * (2 * columns - 1) / (len(values) - 1))
        else:
            x = 2 * columns - len(values) + index
        y = plot_sample_y(sample, height, bottom, top)
        set_dot(x, y)
        if last is not None:
            prev_x, prev_y = last
            steps = max(x - prev_x, abs(y - prev_y))
            for step in range(1, steps):
                set_dot(prev_x + round(step * (x - prev_x) / steps),
                        prev_y + round(step * (y - prev_y) / steps))
        last = x, y
    return ["".join(chr(0x2800 + mark) if mark else " " for mark in row) for row in dots]


def paint_sample_echo(canvas, y, x, columns, sample_y, phase, height):
    """Paint the expanding half rings under the measured samples."""
    origin = 2 * columns - 1
    radius = 3 + min(44, origin) * (1 - (1 - phase) ** 1.5)
    primary = "card_aqua" if phase < .55 else "card_plot_low"
    for reach, tone in ((radius - 8, "card_plot_low"), (radius, primary)):
        marks = {}
        for dot_y in range(4 * height):
            vertical = (dot_y - sample_y) * 2
            if reach <= abs(vertical):
                continue
            dot_x = origin - round(math.sqrt(reach * reach - vertical * vertical))
            if dot_x >= 0:
                cell = dot_y // 4, dot_x // 2
                marks[cell] = marks.get(cell, 0) | BRAILLE_MASKS[dot_y % 4][dot_x % 2]
        for (row, col), mask in marks.items():
            canvas.put(y + row, x + col, chr(0x2800 + mask), tone)


def paint_navigation_arc(canvas, y, origin, accent, phase):
    trail = "✦▰▰▪▪··· · ·"
    reach = 1 - (1 - phase) ** 1.4
    exit_distance = len(trail) * max(0, (phase - .72) / .28)
    for direction, span in ((-1, origin), (1, canvas.cols - origin - 1)):
        travel = round(span * reach + exit_distance)
        for offset, glyph in enumerate(trail):
            distance = travel - offset
            if 0 <= distance <= span and glyph != " ":
                tone = "flash_base" if offset == 0 else accent if offset < 5 else "ink_purple"
                canvas.put(y, origin + direction * distance, glyph, tone, offset < 5)


def card_columns(columns):
    if columns >= 140:
        return 4
    return 3 if columns >= 119 else 2


def detail_card_columns(columns, count):
    limit = 2 if count <= 4 else card_columns(columns)
    return min(limit, max(1, count))


def card_batches(cards, columns):
    if not cards:
        return
    rows = math.ceil(len(cards) / columns)
    width_, extra = divmod(len(cards), rows)
    start = 0
    for row in range(rows):
        end = start + width_ + (row < extra)
        yield cards[start:end]
        start = end


def server_accent(index):
    colors = ("aqua", "violet", "good", "warn", "rose", "blue", "teal")
    return colors[index % len(colors)]


def server_status_mark(state):
    return {"在线": "●", "缓存": "◆", "过期": "◐", "失败": "×", "连接中": "○"}[state]


def recent_peak(history):
    known = [sample for sample in list(history)[-PEAK_SAMPLES:] if sample is not None]
    return max(known) / 100 if len(known) > 1 else None


def paint_digits(canvas, y, x, value, tone):
    colors = METER_COLORS.get(tone)
    stripe = (colors[2], tone, colors[1]) if colors else (tone,) * 3
    for line, color in enumerate(stripe):
        canvas.put(y + line, x, " ".join(NUMBER_ART[digit][line] for digit in value), color, True)
    return len(value) * 4 - 1


def paint_gpu_title(canvas, y, x, room, node, gpu, state):
    live = node.fresh_at(canvas.now)
    title = "gpu_title" if live else "panel"
    canvas.band(y, x, room, "", title)
    if state == "idle":
        canvas.put(y, x, IDLE_GPU_EDGE, "idle_edge")
    else:
        edge = "lane_warn" if state == "low" else "gpu_frame" if live else "rule"
        canvas.for_gpu_state(state).put(y, x, "▎", edge, True)
    primary = "idle_number" if state == "idle" else title if live else "card_muted"
    secondary = "gpu_secondary" if live else "card_muted"
    canvas.put(y, x + 2, f"GPU {gpu.index:02d}", primary, True)
    temp = f"{gpu.temp:.0f}°C" if gpu.temp is not None else "—"
    power = f"{gpu.power:.0f}W" if gpu.power is not None and room >= 31 else ""
    right = x + room - 1
    if power:
        size = max(4, width(power))
        canvas.put(y, right - size, power.rjust(size), secondary)
        right -= size + 1
    ink = {"bad": "gpu_title_alarm", "warn": "gpu_title_hot"}.get(temp_tone(gpu.temp), secondary)
    canvas.put(y, right - width(temp), temp, ink if live else secondary, live and ink != secondary)
    canvas.put(y, x + 10, shorten(gpu.name, max(0, right - width(temp) - x - 11)), secondary)


def paint_scope(c, x, y, w, h, history, echo=None):
    """Trace measured load on a Braille raster, keeping holes for missing polls."""
    values = list(history)[-2*w:]
    known = [sample for sample in values if sample is not None]
    if not known or w < 3:
        return
    lo = max(0, min(80, math.floor(min(known) / 10) * 10 - 5))
    hi = min(100, max(lo + 20, math.ceil(max(known) / 10) * 10 + 5))
    traces = braille_plot(values, w, h, stretch=True, bottom=lo, top=hi, thick=True)
    if echo is not None and values[-1] is not None:
        paint_sample_echo(c, y, x, w, plot_sample_y(values[-1], h, lo, hi), echo, h)
    head = (c.now * 9) % (w + 12) if c.motion else -1
    for col in range(w):
        under = False
        distance = head - col
        for row, trace in enumerate(traces):
            ch = trace[col]
            if ch != " ":
                under = True
                ink = ("rail_aqua_tip" if row == 0 or 0 <= distance < 3 or col == w - 1
                       else "card_aqua" if row < h - 1 else "rail_aqua")
                c.put(y + row, x + col, ch, ink, True)
            elif under:
                ink = "scope_fill" if row < h - 1 else "scope_low"
                c.put(y + row, x + col, "⠅" if col % 2 == 0 else "⠨",
                      "card_plot_low" if 0 <= distance < 2 else ink)
            elif col % 4 == 0:
                c.put(y + row, x + col, "·", "chart_grid")


@lru_cache(maxsize=160)
def orbit_cells(w, step):
    """Tilt a sphere in 3D and project its meridians and orbital rings."""
    height = 20
    radius = min(8.7, w * .63)
    grid = {}

    def dot(x, y, priority):
        px, py = round(w - .5 + x * radius), round(9.5 + y * radius)
        if 0 <= px < 2 * w and 0 <= py < height:
            key = (px // 2, py // 4)
            bits, old = grid.get(key, (0, 0))
            grid[key] = bits | BRAILLE_MASKS[py % 4][px % 2], max(priority, old)

    def project(t, lat):
        xx, yy, zz = math.cos(t)*math.cos(lat), math.sin(lat), math.sin(t)*math.cos(lat)
        yy = .94 * yy - .34 * zz
        dot(.95*xx + .31*yy, .95*yy - .31*xx, 2 if zz > 0 else 0)

    for n in range(48):
        a = n * math.tau / 48
        for line in range(6):
            project((line + step/80) * math.pi/3, a/2 - math.pi/2)
        for lat in (-.94, -.48, 0, .48, .94):
            project(a, lat)
        dot(math.cos(a), math.sin(a), 2)
    for i in range(100):
        a = math.tau * i / 100
        xx = 1.55 * math.cos(a)
        dot(xx, -.37*xx + .32*math.sin(a), 3 if i <= 50 else 1)
    return tuple((col, row, chr(0x2800 + bits), tone) for (col, row), (bits, tone) in grid.items())


def paint_orbit(c, x, y, w):
    if w < 10:
        return
    step = int(c.now * 10) % 80 if c.motion else 0
    tones = ("scope_fill", "card_plot_low", "orbit_mesh", "rail_aqua_tip")
    for col, row, ch, tone in orbit_cells(w, step):
        c.put(y + row, x + col, ch, tones[tone])
    a = step * math.tau / 80
    radius = min(8.7, w * .63)
    u = 1.55 * math.cos(a)
    v = -.37*u + .32*math.sin(a)
    c.put(y + int((10 + v*radius)/4), x + min(w-1, int((w + u*radius)/2)), "●", "card", True)


def paint_banks(c, x, y, w, gpus):
    """Group adjacent devices only when space runs out, weighted by VRAM."""
    n = min(len(gpus), (w + 1)//2)
    if n < 1:
        return
    for i in range(n):
        group = gpus[len(gpus)*i//n:len(gpus)*(i+1)//n]
        known = [g for g in group if g.memory_ratio is not None]
        start, end = x + i*w//n, x + (i+1)*w//n
        cells = max(1, end - start - 1)
        if not known:
            c.put(y + 2, start, "—" * cells, "card_muted")
            continue
        ratio = sum(g.used for g in known) / sum(g.total for g in known)
        level = min(24, max(int(ratio > 0), round(24 * ratio)))
        for row, tone in enumerate(("card_violet_deep", "rail_violet", "card_violet")):
            amount = min(8, max(0, level - 8 * row))
            if amount and level <= 8 * (row + 1):
                tone = "rail_violet_tip" if c.motion and (int(c.now * 5) - i) % (n+6) < 2 else "card_violet"
            c.put(y + 2 - row, start, ("·▁▂▃▄▅▆▇█"[amount]) * cells, tone if amount else "chart_grid")


def paint_card_row(canvas, y, x, room, node, gpu, line, max_used):
    live = node.fresh_at(canvas.now)
    state = gpu.availability(max_used) if live else None
    if line == 0:
        paint_gpu_title(canvas, y, x, room, node, gpu, state)
        return
    c = canvas.for_gpu_state(state)
    c.band(y, x, room, "", "card")
    if state == "idle" and line == 1:
        c.put(y, x, IDLE_GPU_EDGE, "idle_edge")
    else:
        c.put(y, x, "│", "lane_warn" if state == "low" else "gpu_frame" if live else "rule")
    left, right = x + 2, x + room - 1
    if line in (1, 2):
        load = line == 1
        ratio = (None if gpu.util is None else gpu.util / 100) if load else gpu.memory_ratio
        value = percent(gpu.util) if load else gpu_vram_percent(gpu)
        key = (gpu.uuid, "util" if load else "vram")
        tone = ("card_aqua" if load else "card_violet") if live else "card_muted"
        c.put(y, left, "负载" if load else "显存", "card_muted")
        c.put(y, left + 5, value.rjust(4), c.metric_tone(node, key, tone), True)
        # Reserve a fixed right gutter so that the two gauges have the same scale.
        tail = min(14, max(10, room // 3))
        capacity = memory(gpu)
        if width(capacity) > tail:
            capacity = shorten(f"{gpu.used / 1024:.1f}G", tail) if gpu.used is not None else "—"
        if load:
            trend = braille_plot(node.history.get(gpu.uuid, ()), tail, 1, stretch=True)[0]
            c.put(y, right - tail, trend, "rail_aqua" if live else "card_muted")
        else:
            c.put(y, right - width(capacity), capacity,
                  c.metric_tone(node, (gpu.uuid, "capacity"), tone), True)
        peak = recent_peak(node.history.get(gpu.uuid, ())) if load and live else None
        c.meter(y, left + 10, right - left - 11 - tail, ratio, tone, "card_edge",
                peak=peak, sweep=c.sweep(node, key))
        return
    owner = node.current.owner_summary(gpu.uuid)
    tail = gpu.free_memory_label() if gpu.memory_ratio is not None and live else ""
    if state == "idle" and not owner:
        c.put(y, left, "空闲", "idle_title", True)
    elif owner:
        owner_room = right - left - width(tail) - 1
        c.put(y, left, shorten(owner, max(0, owner_room)), "card" if live else "card_muted")
    else:
        c.put(y, left, "—", "card_muted")
    if tail:
        c.put(y, right - width(tail), tail, "idle_title" if state == "idle" else "card_muted", state == "idle")



MEDALS = ("gold", "silver", "bronze")
RANK_COLORS = MEDALS + ("violet", "good", "rose", "blue", "teal", "warn", "aqua")


# Braille supplies four vertical samples per cell for the motherboard traces.
CITY_COLORS = {
    "city_grid": (235, 232, 4, -1),
    "city_wire": (24, 232, 4, -1),
    "city_bus": (31, 232, 6, -1),
    "city_plate": (234, 232, 4, -1),
    "city_step": (232, 236, 4, -1),
    "city_frame": (236, 234, 6, -1),
    "city_node": (153, 235, 7, 4),
    "city_target": (16, 231, 0, 7),
    "city_ray": (255, 232, 7, -1),
    "city_trim": (234, 236, 4, -1),
}
for _name, _edge, _mid, _deep, _base in (
    ("mint", 158, 79, 23, 2),
    ("ice", 159, 74, 24, 6),
    ("iris", 225, 147, 60, 5),
    ("fire", 223, 215, 94, 3),
    ("gray", 250, 243, 238, 7),
):
    CITY_COLORS.update({
        f"city_{_name}_cap": (_mid, 232, _base, -1),
        f"city_{_name}_roof": (_edge, _mid, 7, _base if _base != 7 else 0),
        f"city_{_name}_lip": (_deep, _mid, _base, -1),
        f"city_{_name}_edge": (_edge, _deep, 7, _base if _base != 7 else 0),
        f"city_{_name}_rack": (_mid, _deep, _base, -1),
        f"city_{_name}_side": (_deep, 234, _base, -1),
        f"city_{_name}_tag": (_edge, 235, _base, -1),
        f"city_{_name}_line": (_mid, 234, _base, -1),
        f"city_{_name}_foot": (234, _deep, 0, _base),
    })


def paint_city(c, x, y, w, h, cards, selected, angle, metric):
    """Project the GPU racks and return the card index at each clickable screen cell."""
    if not cards or w < 5 or h < 3:
        return {}
    tick = c.now if c.motion else 0
    co, si = math.cos(angle), math.sin(angle)
    grouped = {}
    for i, (host, gpu, idle) in enumerate(cards):
        grouped.setdefault(host, []).append((i, gpu, idle))

    # One socket per host. Spread three small hosts into a triangle to keep
    # the back row visible through the gap between the foreground racks.
    boards, towers = [], []
    dims = []
    for host, group in grouped.items():
        cols = math.ceil(math.sqrt(len(group)))
        dims.append((host, group, cols, math.ceil(len(group) / cols)))
    wide = max(d[2] for d in dims)
    deep = max(d[3] for d in dims)
    bands = math.ceil(math.sqrt(len(dims)))
    levels = math.ceil(len(dims) / bands)
    triangle = len(dims) == 3 and wide <= 2 and dims[2][3] == 1
    pitch = 2.05
    for num, (host, group, cols, rows) in enumerate(dims):
        if triangle:
            u, v = ((-2.69, .37), (2.42, -2.77), (2.05, 2.63))[num]
        else:
            row, col = divmod(num, bands)
            count = min(bands, len(dims) - row * bands)
            u = (col - (count - 1) / 2) * (wide * pitch + 1)
            v = (row - (levels - 1) / 2) * (deep * pitch + 1)
        boards.append((u, v, cols * pitch, rows * pitch, host))
        for pos, (i, gpu, idle) in enumerate(group):
            row, col = divmod(pos, cols)
            if len(group) == 3 and row == 1:
                col = 1
            a = u + (col - (cols - 1) / 2) * pitch
            b = v + (row - (rows - 1) / 2) * pitch
            ratio = gpu.memory_ratio
            if metric == "memory":
                value = None if ratio is None else ratio * 100
            else:
                value = getattr(gpu, metric)
            if idle:
                kind = "mint"
            elif value is None:
                kind = "gray"
            elif gpu.temp is not None and gpu.temp >= 80:
                kind = "fire"
            elif ratio is None:
                kind = "gray"
            elif ratio <= LOW_VRAM_RATIO:
                kind = "ice"
            else:
                kind = "iris"
            # Keep a short, unlit socket for missing data. Zero still has a
            # complete base rack and an explicit numeric readout.
            if value is None:
                level, reading = .18, "—"
            else:
                level = .58 + min(1, max(0, value / 100)) * 2.43
                reading = f"{value:.0f}" + ("°" if metric == "temp" else "%")
            towers.append((a, b, level, i, f"city_{kind}_", gpu.index, reading, idle))

    def depth(item):
        return item[0] * si + item[1] * co

    def view(a, b, z=0):
        return a * co - b * si, (a * si + b * co) * .277 - z * .405

    def corners(a, b, dw, dh):
        return [(a + dx * dw / 2, b + dy * dh / 2)
                for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    # A fixed upper bound keeps the camera steady as utilization changes.
    bounds = [view(*p) for a, b, dw, dh, _ in boards for p in corners(a, b, dw, dh)]
    left = min(p[0] for p in bounds)
    right = max(p[0] for p in bounds)
    top = min(view(a, b, 3.53)[1] for a, b, *_ in towers)
    bottom = max(p[1] for p in bounds)
    horizontal = (w - 2) / (right - left)
    scale = min(horizontal, max(1, h - 3) / (bottom - top))
    horizontal = min(scale * 1.22, horizontal)
    ox = w / 2 - horizontal * (left + right) / 2
    oy = h / 2 - scale * (bottom + top) / 2

    # Keep the scene centered on a half-cell lattice. A subtle change in
    # rotation should move the silhouette, not re-dither the whole rack.
    ox = round(ox * 2) / 2
    oy = round(oy * 4) / 4

    def project(a, b, z=0):
        u, v = view(a, b, z)
        return ox + u * horizontal, oy + v * scale

    # Store the owner with each glyph so occluded walls cannot receive clicks.
    buf = [[(" ", "base", None)] * w for _ in range(h)]

    def cell(u, v, ch, tone, owner=None):
        if 0 <= u < w and 0 <= v < h:
            buf[v][u] = (ch, tone, owner)

    def pixel(u, v, tone):
        ix, iy = round(u * 2), round(v * 4)
        if not (0 <= ix < w * 2 and 0 <= iy < h * 4):
            return
        old = ord(buf[iy // 4][ix // 2][0])
        mask = old if 0x2800 <= old <= 0x28ff else 0x2800
        dot = BRAILLE_MASKS[iy % 4][ix % 2]
        buf[iy // 4][ix // 2] = (chr(mask | dot), tone, None)

    def trace(start, end, tone, pulse=-1, stride=1):
        u, v = start
        du, dv = end[0] - u, end[1] - v
        n = max(1, round(max(abs(du) * 2, abs(dv) * 4)))
        for j in range(0, n + 1, stride):
            t = j / n
            pixel(u + t * du, v + t * dv, "aqua" if abs(t - pulse) < .05 else tone)

    def columns(pts):
        """Intersect each column with the far and near edges of a projected rectangle."""
        left = min(p[0] for p in pts)
        right = max(p[0] for p in pts)
        pairs = list(zip(pts, pts[1:] + pts[:1]))
        for px in range(math.floor(left), math.ceil(right)):
            mid = max(left + .0001, min(right - .0001, px + .5))
            crosses = [p[1] + (q[1] - p[1]) * (mid - p[0]) / (q[0] - p[0])
                       for p, q in pairs if min(p[0], q[0]) <= mid < max(p[0], q[0])]
            if len(crosses) == 2:
                yield px, mid, min(crosses), max(crosses)

    # Fine grid and right-angle traces leading into the host sockets.
    for j in range(-6, 7):
        for a, b in ((1, 0), (0, 1)):
            p, q = j * a * 1.7, j * b * 1.7
            start = project(p - 10 * b, q - 10 * a)
            end = project(p + 10 * b, q + 10 * a)
            trace(start, end, "city_grid", stride=5)
    for num, (a, b, dw, _, _) in enumerate(boards):
        dst = a + (-1 if num % 2 == 0 else 1) * (dw / 2 + 1.24)
        for j in range(2):
            v = b + (j - .5) * .25
            pts = [project(a, v), project(dst, v), project(dst + .9, v - 1), project(dst + 4, v - 1)]
            for p, q in zip(pts, pts[1:]):
                trace(p, q, "city_wire", (tick * .21 + j * .34) % 1)

    def split_at(y_edge):
        # A single cell represents two adjacent planes. Eighth blocks give
        # the sloped edge a much finer silhouette than whole character rows.
        return "█▇▆▅▄▃▂▁ "[round((y_edge % 1) * 8)]

    names = []
    for a, b, dw, dh, host in sorted(boards, key=depth):
        pts = [project(*p) for p in corners(a, b, dw, dh)]
        for col, _, far, near in columns(pts):
            cell(col, math.floor(far), split_at(far), "city_plate")
            for row in range(math.ceil(far), math.floor(near)):
                cell(col, row, " ", "city_frame")
            cell(col, math.floor(near), split_at(near), "city_frame")
            cell(col, math.floor(near) + 1, split_at(near), "city_step")
        groove = [project(*p) for p in corners(a, b, dw - .24, dh - .24)]
        for start, end in zip(groove, groove[1:] + groove[:1]):
            trace(start, end, "city_ice_side")
        names.append((*max(pts, key=lambda p: p[1]), host))

    towers.sort(key=depth)
    for a, b, _, i, ink, _, _, _ in towers:
        pts = [project(*p) for p in corners(a, b, 1.35, 1.35)]
        for col, _, far, near in columns(pts):
            cell(col, math.floor(far), split_at(far), "city_frame", i)
            for row in range(math.ceil(far), math.floor(near)):
                cell(col, row, " ", "city_trim", i)
            cell(col, math.floor(near), split_at(near), "city_trim", i)
        if i == selected:
            for p, q in zip(pts, pts[1:] + pts[:1]):
                trace(p, q, "city_ray", (tick * .19) % 1)

    tags = []
    for a, b, level, i, ink, index, reading, idle in towers:
        u, v = project(a, b)
        rise = max(.75, level * scale * .405)
        # Translate the roof as a single unit so the rack lights do not
        # move independently when panning by a fraction of a cell.
        u, v = round(u * 2) / 2, round(v * 2) / 2
        roof = [(u + dx * horizontal, v - rise + dy * scale)
                for dx, dy in (view(*p) for p in corners(0, 0, .88, .88))]
        face = max(roof, key=lambda p: p[1])[0]
        crest = min(p[1] for p in roof)
        left = round(min(p[0] for p in roof))
        right = round(max(p[0] for p in roof)) - 1
        joint = math.floor(face)
        for px, mid, far, near in columns(roof):
            if not left <= px <= right:
                continue
            front = mid < face
            y0 = math.floor(far)
            y1 = math.floor(near)
            y2 = max(y1 + 1, math.floor(near + rise))
            cell(px, y0, split_at(far), ink + "cap", i)
            for py in range(y0 + 1, y1):
                cell(px, py, " ", ink + "roof", i)
            if y1 > y0:
                cell(px, y1, split_at(near), ink + "lip", i)
            for py in range(y1 + 1, y2):
                if px == joint:
                    ch, tone = "│", ink + "edge"
                elif px == left:
                    ch, tone = "│", ink + "rack"
                elif px == right:
                    ch, tone = "│", ink + "line"
                elif reading == "—":
                    ch, tone = "┊", ink + "side"
                elif front:
                    ch = "▪" if px == joint - 1 else "▁"
                    tone = ink + ("edge" if px == joint - 1 else "rack")
                else:
                    ch, tone = "▁", ink + "side"
                cell(px, py, ch, tone, i)
            if front or px == joint:
                cell(px, y2, split_at(near + rise), ink + "foot", i)
            else:
                cell(px, y2, split_at(near + rise), "city_frame", i)
        cap = "?" if reading == "—" else "◉"
        cell(math.floor(u), math.floor(v - rise), cap, ink + "roof", i)
        tags.append((i, round(u), math.floor(crest) - 1, index, reading, idle, ink))
        if i == selected:
            for j in range(1, 5):
                col, row = math.floor(u), math.floor(crest) - 1 - j
                if 0 <= col < w and 0 <= row < h and buf[row][col][2] is None:
                    tone = "city_ray" if int(tick * 2) % 4 == j - 1 else "city_bus"
                    cell(col, row, "│", tone, i)

    # Flush identical colors in runs to minimize curses calls.
    hits = {}
    for py, row in enumerate(buf):
        start = 0
        for px, (_, tone, owner) in enumerate(row):
            if owner is not None:
                hits[x + px, y + py] = owner
            if px + 1 == w or tone != row[px + 1][1]:
                c.put(y + py, x + start, "".join(t[0] for t in row[start:px + 1]), tone)
                start = px + 1

    occupied = set()

    def label(u, v, text, tone, owner=None):
        size = width(text)
        if size > w:
            return
        half = size // 2
        offsets = [(0, 0), (0, -1), (-1, 0), (1, 0), (-half, 0), (half, 0),
                   (-half, -1), (half, -1), (0, -2), (0, 1)]
        if owner is None:
            # Seek free space beside or below the front corner before
            # moving a host name onto the face of a neighboring tower.
            offsets.extend((dx, dy) for dy in (1, 2, -2) for dx in (0, -half, half, -size, size))
        best = None
        for dx, dy in offsets:
            px = min(w - size, max(0, u + dx - half))
            py = min(h - 1, max(0, v + dy))
            if any((col, py) in occupied for col in range(px, px + size)):
                continue
            covered = sum((x + col, y + py) in hits for col in range(px - 1, px + size + 1))
            close = any((col, py + offset) in occupied for col in range(px, px + size) for offset in (-1, 1))
            covered = covered * 2 + abs(dx) + abs(dy) + int(close) * 3
            if best is None or covered < best[0]:
                best = covered, px, py
            if not covered:
                break
        if best is None:
            return
        _, px, py = best
        c.put(y + py, x + px, text, tone, True)
        for col in range(px, px + size):
            key = x + col, y + py
            if owner is None:
                hits.pop(key, None)
            else:
                hits[key] = owner
        occupied.update((col, py) for col in range(px - 1, px + size + 1))

    for i, u, v, index, reading, idle, ink in sorted(tags, key=lambda t: (t[0] != selected, not t[5])):
        if w >= 89 or i == selected:
            text = f"{index:02} " + ("空闲" if idle else reading)
        else:
            text = f"{index:02}" + ("空" if idle else "—" if reading == "—" else "")
        if i == selected:
            label(u, v, f" {text} ", "city_target", i)
        else:
            label(u, v, " " + text + " " if w >= 98 else text, ink + "tag", i)
    for u, v, host in names:
        text = shorten(host, max(5, min(14, w // 5)))
        label(round(u), round(v) + 1, " " + text + " " if w >= 98 else text, "city_node")
    return hits


class Palette:
    # Foreground, background, and fallback foreground/background for eight-color terminals.
    COLORS = {
        "base": (252, 232, 7, -1),
        "vacant": (48, 232, 2, -1),
        "vacant_trail": (29, 232, 2, -1),
        "overhead": (247, 232, 7, -1),
        "overhead_trail": (241, 232, 7, -1),
        "normal": (252, 232, 7, -1),
        "muted": (247, 232, 7, -1),
        "aqua": (87, 232, 6, -1),
        "violet": (183, 232, 5, -1),
        "good": (85, 232, 2, -1),
        "warn": (221, 232, 3, -1),
        "bad": (211, 232, 1, -1),
        "rose": (213, 232, 5, -1),
        "blue": (117, 232, 6, -1),
        "teal": (79, 232, 6, -1),
        "brand": (255, 234, 7, 4),
        "nav_active": (159, 24, 7, 4),
        "gpu_secondary": (249, 235, 7, 4),
        "edge_aqua": (30, 232, 6, -1),
        "edge_violet": (60, 232, 5, -1),
        "edge_mint": (29, 232, 2, -1),
        "brand_aqua": (87, 234, 6, 4),
        "brand_muted": (250, 234, 7, 4),
        "panel": (252, 234, 7, -1),
        "focus": (255, 236, 7, 4),
        "focus_muted": (250, 236, 7, 4),
        "focus_aqua": (87, 236, 6, 4),
        "focus_violet": (189, 236, 7, 4),
        "focus_stale": (246, 236, 7, 4),
        "rule": (238, 232, 4, -1),
        "ink_blue": (39, 232, 4, -1),
        "ink_purple": (141, 232, 5, -1),
        "card": (255, 234, 7, -1),
        "card_muted": (248, 234, 7, -1),
        "card_edge": (239, 234, 4, -1),
        "card_aqua": (123, 234, 6, -1),
        "card_aqua_deep": (31, 234, 6, -1),
        "card_violet": (189, 234, 5, -1),
        "card_violet_deep": (98, 234, 5, -1),
        "card_good": (85, 234, 2, -1),
        "card_warn": (222, 234, 3, -1),
        "card_bad": (211, 234, 1, -1),
        "card_plot_mid": (44, 234, 6, -1),
        "card_plot_low": (31, 234, 6, -1),
        "scope_low": (237, 234, 4, -1),
        "tag_aqua": (87, 235, 6, -1),
        "tag_violet": (183, 235, 5, -1),
        "tag_good": (120, 235, 2, -1),
        "tag_warn": (221, 235, 3, -1),
        "tag_muted": (246, 235, 7, -1),
        "lane_aqua": (44, 234, 6, -1),
        "lane_violet": (99, 234, 5, -1),
        "lane_good": (108, 234, 2, -1),
        "lane_warn": (101, 234, 3, -1),
        "lane_muted": (245, 234, 7, -1),
        "gpu_title": (255, 235, 7, 4),
        "gpu_title_hot": (222, 235, 3, 4),
        "gpu_title_alarm": (210, 235, 1, 4),
        "gpu_frame": (239, 234, 4, -1),
        "idle_edge": (85, 235, 2, -1),
        "idle_number": (121, 235, 2, 4),
        "idle_title": (151, 235, 2, -1),
        "low_title": (180, 233, 3, -1),
        "telemetry_cpu": (120, 234, 2, -1),
        "telemetry_cpu_deep": (35, 234, 2, -1),
        "tag_rose": (213, 235, 5, -1),
        "tag_blue": (117, 235, 4, -1),
        "tag_teal": (79, 235, 6, -1),
        "tab_bar": (252, 232, 7, -1),
        "tab_good": (85, 232, 2, -1),
        "tab_warn": (221, 232, 3, -1),
        "tab_bad": (211, 232, 1, -1),
        "tab_muted": (246, 232, 7, -1),
        "brand_stale": (221, 234, 3, 4),
        "flash_brand": (231, 24, 7, 4),
        "flash_base": (231, 236, 7, -1),
        "flash_card": (231, 238, 7, -1),
        "flash_focus": (231, 31, 7, 4),
        "rail_aqua": (45, 234, 6, -1),
        "rail_aqua_tip": (159, 234, 7, -1),
        "rail_violet": (141, 234, 5, -1),
        "rail_violet_tip": (225, 234, 7, -1),
        "rail_cpu": (77, 234, 2, -1),
        "rail_cpu_tip": (194, 234, 7, -1),
        "peak": (249, 234, 7, -1),
        "chart_grid": (238, 234, 4, -1),
    }
    for metal, fg, bright, middle, deep, basic in (
        ("gold", 222, 230, 179, 136, 3),
        ("silver", 153, 195, 110, 67, 6),
        ("bronze", 216, 223, 173, 130, 1),
    ):
        COLORS[metal] = (fg, 232, basic, -1)
        COLORS[metal + "_face"] = (fg, 234, basic, -1)
        COLORS[metal + "_light"] = (bright, 234, 7, -1)
        COLORS[metal + "_mid"] = (middle, 234, basic, -1)
        COLORS[metal + "_dim"] = (deep, 234, basic, -1)
        COLORS[metal + "_badge"] = (232, fg, 0, basic)
    for hue, tint in (("vacant", 158), ("gold", 230), ("silver", 195), ("bronze", 223)):
        COLORS[hue + "_glint"] = (tint, 232, 7, -1)
    COLORS["ghost"] = (242, 232, 7, -1)
    for hue, shadow in zip(RANK_COLORS, (136, 67, 130, 98, 35, 132, 32, 36, 172, 37)):
        COLORS[hue + "_trail"] = (shadow, 232, COLORS[hue][2], -1)
        if hue in MEDALS:
            COLORS[hue + "_face_trail"] = (shadow, 234, COLORS[hue][2], -1)
    COLORS.update({
        f"gpu_{state}_{role}": (fg, background, basic_fg, basic_bg)
        for role, (fg, _, basic_fg, basic_bg) in COLORS.items() if role in GPU_CARD_ROLES
        for state, background in GPU_CARD_BACKGROUNDS.items()
    })

    COLORS.update(CITY_COLORS)
    COLORS["scope_fill"] = (23, 234, 4, -1)
    COLORS["orbit_mesh"] = (79, 234, 2, -1)
    for hue in ("aqua", "violet", "good", "warn", "bad", "rose", "blue", "teal", "muted"):
        COLORS["chip_" + hue] = (232, COLORS[hue][0], 0, COLORS[hue][2])

    def __init__(self, enabled=True):
        self.attrs = {}
        if not enabled or not curses.has_colors():
            return
        try:
            curses.use_default_colors()
            default_bg = -1
        except curses.error:
            default_bg = curses.COLOR_BLACK
        pairs = {}
        for name, colors in self.COLORS.items():
            fg, bg = colors[:2] if curses.COLORS >= 256 else colors[2:]
            key = fg, default_bg if bg == -1 else bg
            if key not in pairs:
                if len(pairs) + 1 >= min(curses.COLOR_PAIRS, 256):
                    continue
                pairs[key] = len(pairs) + 1
                curses.init_pair(pairs[key], *key)
            self.attrs[name] = curses.color_pair(pairs[key])

    def __call__(self, name):
        if name.startswith(("gpu_idle_", "gpu_low_")) and name not in self.attrs:
            name = name.split("_", 2)[2]
        return self.attrs.get(name, curses.A_REVERSE if name == "brand"
                              or name.startswith(("focus", "flash", "chip_", "city_target", "nav_active")) else 0)


METER_COLORS = {
    **{m + "_face": (m + "_dim", m + "_mid", m + "_light") for m in MEDALS},
    "card_aqua": ("card_aqua_deep", "rail_aqua", "rail_aqua_tip"),
    "card_violet": ("card_violet_deep", "rail_violet", "rail_violet_tip"),
    "telemetry_cpu": ("telemetry_cpu_deep", "rail_cpu", "rail_cpu_tip"),
}


class Canvas:
    def __init__(self, screen, palette, now=None, motion=True):
        self.screen = screen
        self.color = palette
        self.now = time.monotonic() if now is None else now
        self.motion = motion
        self.height, cols = screen.getmaxyx()
        self.cols = max(0, cols - 1)

    def for_gpu_state(self, state):
        if state not in GPU_CARD_BACKGROUNDS:
            return self

        def shade(tone):
            return self.color(f"gpu_{state}_{tone}" if tone in GPU_CARD_ROLES else tone)

        return Canvas(self.screen, shade, self.now, self.motion)

    def put(self, y, x, text, tone="normal", bold=False):
        if not 0 <= y < self.height or not 0 <= x < self.cols:
            return
        text = clip(text, self.cols - x)
        if text:
            self.screen.addstr(y, x, text, self.color(tone) | (curses.A_BOLD if bold else 0))

    def band(self, y, x, columns, text, tone, bold=False):
        if columns > 0:
            self.put(y, x, pad(text, columns), tone, bold)

    def strip(self, y, text, tone):
        self.band(y, 0, self.cols, text, tone, True)

    def meter(self, y, x, columns, value, tone, track, *, peak=None, sweep=None):
        if columns <= 0:
            return
        filled, half = divmod(round(max(0, min(1, value or 0)) * columns * 2), 2)
        self.put(y, x, "·" * columns, track)
        colors = METER_COLORS.get(tone)
        if colors and filled >= 4:
            deep, middle, bright = colors
            first, second = round(filled * .35), round(filled * .72)
            self.put(y, x, "▰" * first, deep)
            self.put(y, x + first, "▰" * (second - first), middle)
            self.put(y, x + second, "▰" * (filled - second), tone)
            self.put(y, x + filled - 1, "▰", bright, True)
        else:
            self.put(y, x, "▰" * filled, tone)
        if half:
            self.put(y, x + filled, "▪", tone)
        if colors and self.motion and sweep is not None and filled + half:
            deep, middle, bright = colors
            head = int((filled + half + 4) * sweep)
            for offset, flare in enumerate(("flash_card", bright, tone, middle, deep)):
                position = head - offset
                if 0 <= position < filled + half:
                    glyph = "▰" if position < filled else "▪"
                    self.put(y, x + position, glyph, flare, offset < 2)
        if peak is not None and value is not None and peak > value and columns >= 6:
            marker = min(columns - 1, round(peak * (columns - 1)))
            if marker >= filled + half:
                self.put(y, x + marker, "│", "peak", True)

    def sweep(self, node, key):
        return node.sweep_phase(self.now) if self.motion and key in node.changed else None

    def metric_tone(self, node, key, tone, *, pulse="flash_card", stale="card_muted"):
        if not node.fresh_at(self.now):
            return stale
        return pulse if self.motion and key in node.changed and node.pulsing(self.now) else tone

    def box(self, y, x, columns, rows, tone):
        for row in range(y + 1, y + rows - 1):
            self.band(row, x, columns, "", "card")
            self.put(row, x, "│", tone)
            self.put(row, x + columns - 1, "│", tone)
        self.put(y, x, "╭" + "─" * (columns - 2) + "╮", tone)
        self.put(y + rows - 1, x, "╰" + "─" * (columns - 2) + "╯", tone)

    def rule(self, y):
        self.put(y, 0, "─" * self.cols, "rule")

    def cells(self, y, fields):
        x = 2
        for text, size, tone in fields:
            if size <= 0:
                continue
            self.put(y, x, pad(text, size - 1), tone)
            x += size


SGR_MOUSE = re.compile(r"^\x1b\[<(\d+);(\d+);(\d+)([Mm])$")
CSI_KEYS = {"A": curses.KEY_UP, "B": curses.KEY_DOWN, "C": curses.KEY_RIGHT,
            "D": curses.KEY_LEFT, "H": curses.KEY_HOME, "F": curses.KEY_END,
            "5~": curses.KEY_PPAGE, "6~": curses.KEY_NPAGE, "Z": curses.KEY_BTAB,
            "1~": curses.KEY_HOME, "4~": curses.KEY_END}


class TerminalInput:
    """Decode SGR mouse reports, including wheel buttons missing in macOS curses."""
    def __init__(self, screen):
        self.screen = screen
        self.pending = ""
        self.deadline = 0
        self.sgr_key = curses.tigetstr("kmous") == b"\x1b[<"

    def events(self):
        events = []
        for _ in range(128):
            try:
                key = self.screen.get_wch()
            except curses.error:
                break
            if key == curses.KEY_MOUSE and self.sgr_key:
                self.pending = "\x1b[<"
            elif key == "\x1b":
                if self.pending == "\x1b":
                    events.append("\x1b")
                self.pending = key
            elif not self.pending:
                events.append(key)
                continue
            elif isinstance(key, str):
                self.pending += key
            else:
                self.pending = ""
                events.append(key)
                continue

            self.deadline = time.monotonic() + .09
            if self.pending.startswith("\x1b[<"):
                if self.pending.endswith(("M", "m")):
                    report = SGR_MOUSE.fullmatch(self.pending)
                    if report and report[4] == "M":
                        events.append(tuple(map(int, report.groups()[:3])))
                    self.pending = ""
                elif len(self.pending) > 32:
                    self.pending = ""
            elif self.pending.startswith(("\x1b[", "\x1bO")):
                if len(self.pending) > 2 and self.pending[-1] in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz~":
                    command = CSI_KEYS.get(self.pending[2:])
                    if command is not None:
                        events.append(command)
                    self.pending = ""
                elif len(self.pending) > 24:
                    self.pending = ""
            elif len(self.pending) > 1:
                events.extend(("\x1b", key))
                self.pending = ""

        if self.pending and time.monotonic() >= self.deadline:
            if self.pending == "\x1b":
                events.append("\x1b")
            self.pending = ""
        return events


PYTHON_EXECUTABLE = re.compile(r"python(?:\d+(?:\.\d+)*)?")
PYTHON_FLAGS = r"(?:-[bBuOdEIsSqv]+\s+)*"
PYTHON_ENTRY = re.compile(r"^" + PYTHON_FLAGS + r"(?:(-m)\s+)?([^\s-]\S*)(?:\s+(.*))?$")
PYTHON_INLINE = re.compile(r"^" + PYTHON_FLAGS + r"-c\s+(.*)$")
PROCESS_SORTS = ("GPU", "显存", "PID", "用户")


def process_identity(proc):
    return proc.uuid, proc.pid


def process_gpu_order(proc, gpus):
    gpu = gpus.get(proc.uuid)
    memory = proc.memory if proc.memory is not None else -1
    return gpu.index if gpu else sys.maxsize, -memory, proc.pid


def process_usage(proc, gpu):
    if proc.memory is None or not gpu or not gpu.total:
        return None
    return proc.memory / gpu.total


def process_size(mib):
    if mib is None:
        return "—"
    return f"{mib / 1024:.2f} GiB" if mib >= 1024 else f"{mib:.0f} MiB"


def task_command(command):
    """Keep the entry point visible when a Python environment path is long."""
    exe, _, args = command.partition(" ")
    exe = os.path.basename(exe) or exe
    if PYTHON_EXECUTABLE.fullmatch(exe):
        inline = PYTHON_INLINE.match(args)
        if inline:
            payload = inline[1].lstrip("'\"")
            if payload.startswith("from multiprocessing.spawn import spawn_main"):
                return "multiprocessing worker", ""
            if payload.startswith("from multiprocessing.resource_tracker import main"):
                return "multiprocessing tracker", ""
        entry = PYTHON_ENTRY.fullmatch(args)
        if entry and (entry[1] or entry[2].endswith(".py")):
            return os.path.basename(entry[2]), entry[3] or ""
    return exe, args


def command_lines(command, columns):
    """Soft-wrap on word boundaries and hard-wrap individual long tokens."""
    rows = []
    remaining = command
    while remaining:
        part = clip(remaining, columns)
        if not part:
            break
        end = len(part)
        if end < len(remaining) and remaining[end] != " ":
            space = part.rfind(" ")
            if space >= len(part) // 3:
                end = space
            else:
                slash = part.rfind("/")
                if slash >= len(part) // 3:
                    end = slash + 1
        rows.append(remaining[:end])
        remaining = remaining[end:].lstrip(" ")
    return rows or ["—"]


def command_line(canvas, y, x, line, base, accent):
    canvas.put(y, x, line, base)
    for flag in re.finditer(r"(?<!\S)--?[a-zA-Z][\w-]*(?=[=\s]|$)", line):
        canvas.put(y, x + width(line[:flag.start()]), flag[0], accent)


class ProcessView:
    def __init__(self):
        self.query = ""
        self.sort = 0
        self.full = False
        self.horizontal = 0
        self.inspected = None
        self.inspect_scroll = 0
        self.reset_selection()

    def reset_selection(self):
        self._source = None
        self._filters = None
        self.rows = []
        self.gpus = {}
        self.index = 0
        self.scroll = 0
        self.horizontal = 0
        self.clicked_rows = {}
        self.list_width = 0

    @property
    def selected(self):
        return self.rows[self.index] if self.rows else None

    def update(self, sample, user, query):
        filters = (user, query, self.sort)
        if self._source is sample and self._filters == filters:
            return
        previous = process_identity(self.selected) if self.selected else None
        changed_query = self._filters is not None and filters[:2] != self._filters[:2]
        self._source, self._filters = sample, filters
        self.gpus = {gpu.uuid: gpu for gpu in sample.gpus} if sample else {}
        terms = query.casefold().split()
        rows = []
        for proc in sample.processes if sample else ():
            if user and proc.user != user:
                continue
            if terms and not self.matches(proc, terms):
                continue
            rows.append(proc)

        def memory_key(proc):
            return -(proc.memory if proc.memory is not None else -1)

        def gpu_index(proc):
            gpu = self.gpus.get(proc.uuid)
            return gpu.index if gpu else sys.maxsize

        order = (lambda p: (gpu_index(p), p.user.casefold(), p.user, memory_key(p), p.pid),
                 lambda p: (memory_key(p), gpu_index(p), p.pid),
                 lambda p: (p.pid, gpu_index(p)),
                 lambda p: (p.user.casefold(), memory_key(p), gpu_index(p), p.pid))
        rows.sort(key=order[self.sort])
        self.rows = rows
        fallback = 0 if changed_query else min(self.index, max(0, len(rows) - 1))
        self.index = next((i for i, p in enumerate(rows) if process_identity(p) == previous), fallback)

    def matches(self, proc, terms):
        gpu = self.gpus.get(proc.uuid)
        gpu_label = str(gpu.index) if gpu else "?"
        fields = {
            "gpu": gpu_label,
            "pid": str(proc.pid),
            "user": proc.user.casefold(),
        }
        task, _ = task_command(proc.command)
        text = f"gpu:{gpu_label} {proc.pid} {proc.user} {task} {proc.command}".casefold()
        for term in terms:
            key, sep, value = term.partition(":")
            if sep and key in fields:
                if fields[key] != value:
                    return False
            elif term not in text:
                return False
        return True

    def move(self, delta):
        self.index = max(0, min(self.index + delta, len(self.rows) - 1))

    def open(self):
        if self.selected:
            self.inspected = self.selected
            self.inspect_scroll = 0

    def group_for(self, proc):
        gpu = self.gpus.get(proc.uuid)
        return gpu.index if gpu else None

    def viewport(self, capacity, grouped):
        """Keep the selected row on screen while reserving space for GPU headings."""
        self.scroll = min(self.scroll, self.index, max(0, len(self.rows) - capacity))
        need = 2 if grouped else 1
        first = self.index
        while first > self.scroll:
            boundary = grouped and self.group_for(self.rows[first - 1]) != self.group_for(self.rows[first])
            size = 1 + boundary
            if need + size > capacity:
                break
            first -= 1
            need += size
        self.scroll = first

        previous_gpu = object()
        used = 0
        for index in range(self.scroll, len(self.rows)):
            gpu = self.group_for(self.rows[index])
            starts_group = grouped and gpu != previous_gpu
            if used + 1 + starts_group > capacity:
                break
            if starts_group:
                yield None, gpu
                used += 1
            yield index, gpu
            used += 1
            previous_gpu = gpu

    def render(self, canvas, y, node, user, query):
        self.update(node.current, user, query)
        filtered = user or query
        total = len(node.current.processes) if node.current else 0
        count = f"{len(self.rows)}/{total}" if filtered else str(total)
        caption = f"  进程 {count}"
        if self.sort:
            caption += f"  ·  按{PROCESS_SORTS[self.sort]}排序"
        if user:
            caption += f"  ·  用户 {user}"
        if query:
            caption += f"  ·  搜索 {query}"
        canvas.rule(y)
        canvas.put(y, 1, shorten(caption[1:] + " ", canvas.cols - 2), "violet", True)
        if node.current and node.current.warning and canvas.height - y >= 5:
            canvas.put(y + 1, 2, node.current.warning, "warn")
            y += 1

        if not self.rows:
            message = ("没有匹配的进程" if filtered and node.current else
                       "进程数据不完整" if node.current and node.current.warning else
                       "暂无计算进程" if node.current else "暂无进程数据")
            canvas.put(y + 1, 2, message, "muted")
            return 1, ""

        sidebar = canvas.cols >= 110 and canvas.height - y >= 13
        aside_w = min(52, canvas.cols * 35 // 100) if sidebar else 0
        list_w = canvas.cols - (aside_w + 3 if sidebar else 0)
        self.list_width = list_w
        if sidebar:
            self.render_sidebar(canvas, y + 1, list_w + 2, aside_w, node)

        header_y = y + 1
        capacity = max(1, canvas.height - header_y - 2)
        grouped = self.sort == 0 and capacity >= 3
        gpu_w = (5 if list_w >= 43 else 4) if not grouped else 0
        pid_w = 9 if list_w >= 53 else 8
        user_w = min(17, max(7, list_w // 7))
        show_meter = list_w >= 66
        mem_w = 16 if show_meter else (11 if list_w >= 54 else 8)
        command_w = list_w - gpu_w - pid_w - user_w - mem_w - 3
        show_command = command_w >= 6
        mem_start = 2 + gpu_w + pid_w + user_w
        task_start = mem_start + mem_w
        headers = [("用户", user_w), ("PID", pid_w), ("显存", mem_w)] if grouped else [
            ("GPU", gpu_w), ("PID", pid_w), ("用户", user_w), ("显存", mem_w)]
        if show_command:
            headers.append(("完整命令" if self.full else "任务 / 参数", command_w))

        entries = list(self.viewport(capacity, grouped))
        counts = Counter(self.group_for(proc) for proc in self.rows) if grouped else {}
        shown = [self.rows[index] for index, _ in entries if index is not None]
        if show_command and self.horizontal:
            max_command = max(width(proc.command if self.full else " ".join(task_command(proc.command)).rstrip())
                              for proc in shown)
            self.horizontal = min(self.horizontal, max(0, max_command - command_w + 1))
        elif not show_command:
            self.horizontal = 0
        canvas.cells(header_y, ((title, size, "muted") for title, size in headers))
        if self.horizontal:
            shift = f"+{self.horizontal}"
            canvas.put(header_y, list_w - len(shift) - 1, shift, "muted")

        previous_owner = None
        # Add space between groups only when every row fits.
        spaced = grouped and len(shown) == len(self.rows) and len(entries) + len(counts) - 1 <= capacity
        row = header_y
        for index, gpu_index in entries:
            row += 1
            if index is None and spaced and previous_owner is not None:
                row += 1
            channel = self.channel(gpu_index)
            if index is None:
                self.render_group(canvas, row, list_w, gpu_index, channel, counts[gpu_index], node)
                continue
            proc = self.rows[index]
            self.clicked_rows[row] = index
            selected = index == self.index
            shade = not grouped and index % 2 == 0
            normal, muted, accent, memory_tone = (
                ("focus", "focus_muted", "focus_aqua", "focus_violet") if selected else
                ("card", "card_muted", "card_aqua", "card_violet") if shade else
                ("normal", "muted", "aqua", "violet"))
            if selected or shade:
                canvas.band(row, 0, list_w, "", normal)
            if selected:
                canvas.put(row, 0, "▸", accent, True)

            gpu = self.gpus.get(proc.uuid)
            vram = process_size(proc.memory)
            if mem_w < 11:
                vram = vram.replace(" GiB", "G").replace(" MiB", "M")
            number_width = mem_w - (6 if show_meter else 1)
            vram = vram.rjust(number_width)
            pulse = "flash_focus" if selected else ("flash_card" if shade else "flash_base")
            stale_tone = "focus_stale" if selected else muted
            value_tone = canvas.metric_tone(node, process_identity(proc), memory_tone, pulse=pulse, stale=stale_tone)
            if grouped:
                owner = (gpu_index, proc.user)
                user_label = proc.user
                if owner == previous_owner:
                    following = self.rows[index + 1] if index + 1 < len(self.rows) else None
                    continues = following and (following.uuid, following.user) == (proc.uuid, proc.user)
                    user_label = " ├" if continues else " ╰"
                fields = [(user_label, muted if owner == previous_owner else accent), (str(proc.pid), muted), (vram, value_tone)]
                previous_owner = owner
            else:
                fields = [(str(gpu_index) if gpu else "?", accent), (str(proc.pid), muted),
                          (proc.user, normal), (vram, value_tone)]
            if not node.live and not selected:
                fields = [(text, muted) for text, _ in fields]
            canvas.cells(row, ((value, size, tone) for (value, tone), (_, size) in zip(fields, headers)))
            if selected:
                pid_x = 2 + (user_w if grouped else gpu_w)
                canvas.put(row, pid_x, str(proc.pid), "focus_aqua" if node.live else "focus_stale", True)
            if show_meter:
                canvas.meter(row, mem_start + 11, 4, process_usage(proc, gpu),
                             memory_tone if node.live else muted, muted)
            if show_command:
                task, args = (proc.command, "") if self.full else task_command(proc.command)
                if self.horizontal:
                    command = f"{task} {args}".rstrip()
                    canvas.band(row, task_start, command_w - 1, tail_from(command, self.horizontal), normal)
                else:
                    task = shorten(task, command_w - 1)
                    canvas.put(row, task_start, task, normal if node.live else muted, selected)
                    free = command_w - width(task) - 2
                    if args and free > 0:
                        canvas.put(row, task_start + width(task) + 1, shorten(args, free), muted)

        return len(shown), f"{self.index + 1}/{len(self.rows)}"

    @staticmethod
    def channel(gpu_index):
        channels = ("aqua", "violet")
        return channels[gpu_index % len(channels)] if gpu_index is not None else "muted"

    def render_group(self, canvas, y, columns, gpu_index, channel, count, node):
        live = node.fresh_at(canvas.now)
        tone = "tag_" + channel if live else "panel"
        label = f" GPU {gpu_index:02d} " if gpu_index is not None else " GPU  ? "
        canvas.band(y, 0, columns, "", "panel")
        canvas.band(y, 0, 9, label, tone, True)
        count_label = f"{count} 进程"
        right = columns - 2 - width(count_label)
        canvas.put(y, right, count_label, "panel", True)
        gpu = next((g for g in self.gpus.values() if g.index == gpu_index), None)
        if gpu and right >= 48:
            canvas.put(y, 11, shorten(gpu.name, right - 34), "card_muted")
            canvas.put(y, right - 23, "GPU       VRAM", "card_muted")
            canvas.put(y, right - 19, percent(gpu.util).rjust(4), "card_aqua" if live else "card_muted")
            canvas.put(y, right - 8, gpu_vram_percent(gpu).rjust(4), "card_violet" if live else "card_muted")

    def render_sidebar(self, canvas, y, x, room, node):
        proc = self.selected
        gpu = self.gpus.get(proc.uuid)
        channel = self.channel(gpu.index if gpu else None)
        color = "card_" + channel if node.live else "card_muted"
        inner = room - 4
        rows = canvas.height - y - 2
        canvas.box(y, x, room, rows, "rule")
        left = x + 2
        bottom = y + rows - 1
        label = f" GPU {gpu.index:02d} " if gpu else " GPU  ? "
        canvas.put(y, left, " 进程预览 ", "violet", True)
        canvas.band(y + 1, left, 9, label, "tag_" + channel if node.live else "panel", True)
        pid = f"PID {proc.pid}"
        canvas.put(y + 1, left + inner - width(pid), pid, "card_muted")
        task, _ = task_command(proc.command)
        canvas.put(y + 2, left, shorten(task, inner), color, True)
        canvas.put(y + 3, left, "用户", "card_muted")
        canvas.put(y + 3, left + 5, shorten(proc.user, inner - 5), "card", True)
        ratio = process_usage(proc, gpu)
        usage = process_size(proc.memory)
        if ratio is not None:
            usage += f"  ·  {ratio * 100:.1f}%"
        value_tone = canvas.metric_tone(node, process_identity(proc), "card_violet")
        if rows >= 17:
            canvas.put(y + 5, left, "显存  /  单卡占比", "card_muted")
            canvas.put(y + 6, left, process_size(proc.memory), value_tone, True)
            if ratio is not None:
                digits = str(min(100, max(0, round(ratio * 100))))
                paint_digits(canvas, y + 5, left + inner - len(digits) * 4 - 1, digits, value_tone)
                canvas.put(y + 7, left + inner - 1, "%", value_tone, True)
            meter_y = y + 7
            command_y = y + 9
        else:
            canvas.put(y + 4, left, "显存", "card_muted")
            canvas.put(y + 4, left + 5, shorten(usage, inner - 5), value_tone, True)
            meter_y = y + 5
            command_y = y + 6
        meter_w = inner - 15 if rows >= 17 and ratio is not None else inner
        canvas.meter(meter_y, left, meter_w, ratio, "card_violet" if node.live else "card_muted", "card_edge",
                     sweep=canvas.sweep(node, process_identity(proc)))
        canvas.put(command_y, left, "命令预览", "card_muted")
        canvas.put(command_y, left + 9, "─" * (inner - 9), "card_edge")
        room_for_command = max(0, bottom - command_y - 2)
        if room_for_command:
            lines = command_lines(proc.command, inner)
            for i, line in enumerate(lines[:room_for_command], command_y + 1):
                command_line(canvas, i, left, line, "card" if node.live else "card_muted",
                             "card_aqua" if node.live else "card_muted")
            hint = "Enter 展开全部" if len(lines) > room_for_command else ("缓存样本" if not node.live else "")
            canvas.put(bottom - 1, left, hint, "card_muted")

    def render_inspector(self, canvas, node):
        frozen = self.inspected
        sample = node.current
        current = next((proc for proc in sample.processes
                        if process_identity(proc) == process_identity(frozen)), None) if sample else None
        proc = self.inspected = current or frozen
        gpu = next((gpu for gpu in sample.gpus if gpu.uuid == proc.uuid), None) if sample else None
        task, _ = task_command(proc.command)
        canvas.put(1, 0, "▎", "focus_aqua", True)
        canvas.put(1, 2, shorten(task, canvas.cols - 4), "aqua" if node.live else "muted", True)
        card = f"GPU {gpu.index} · {gpu.name}" if gpu else "GPU ?"
        canvas.put(2, 2, shorten(f"{card}  ·  PID {proc.pid}", canvas.cols - 4), "normal")
        canvas.put(3, 2, shorten(f"用户 {proc.user}", canvas.cols - 4), "normal")
        ratio = process_usage(proc, gpu)
        share = f"  /  单卡容量 {ratio * 100:.1f}%" if ratio is not None else ""
        tone = canvas.metric_tone(node, process_identity(proc), "violet", pulse="flash_base", stale="muted")
        canvas.put(4, 2, "显存", "muted")
        canvas.put(4, 7, shorten(f"{process_size(proc.memory)}{share}", canvas.cols - 9),
                   tone if current else "muted", True)
        stale = "缓存样本" if not node.live else "当前采样中已无此进程" if current is None else ""
        if stale and canvas.height >= 10:
            canvas.put(5, 2, stale, "warn")
        header_y = 6 if canvas.height >= 10 else 5
        canvas.rule(header_y)
        canvas.put(header_y, 2, " 完整命令 ", "chip_aqua" if node.live and current else "panel", True)
        if canvas.cols >= 66:
            canvas.meter(4, 40, canvas.cols - 44, ratio, tone if current else "muted", "rule")
        wrapped = command_lines(proc.command, canvas.cols - 6)
        page_size = max(1, canvas.height - header_y - 2)
        self.inspect_scroll = min(self.inspect_scroll, max(0, len(wrapped) - page_size))
        page = wrapped[self.inspect_scroll:self.inspect_scroll + page_size]
        readable = current is not None and node.live
        for offset, line in enumerate(page):
            command_line(canvas, header_y + 1 + offset, 3, line,
                         "normal" if readable else "muted", "aqua" if readable else "muted")
        end = self.inspect_scroll + len(page)
        return page_size, f"{self.inspect_scroll + 1}–{end}/{len(wrapped)}"


@dataclass(frozen=True)
class Allocation:
    host: str
    gpu: Optional[GPU]
    proc: Process

    @property
    def key(self):
        return self.host, self.proc.user, self.proc.uuid, self.proc.pid

    @property
    def device(self):
        return f"{self.gpu.index:02d}" if self.gpu else "?"

    def matches(self, terms):
        p = self.proc
        fields = {"gpu": str(self.gpu.index) if self.gpu else "?", "host": self.host.casefold(),
                  "user": p.user.casefold(), "pid": str(p.pid)}
        text = f"{self.host} {p.user} {p.pid} {p.command}".casefold()
        for term in terms:
            key, sep, value = term.partition(":")
            if sep and key in fields:
                if fields[key] != value:
                    return False
            elif term not in text:
                return False
        return True


@dataclass
class Usage:
    rows: list[Allocation]
    mib: float = field(init=False)
    missing: int = field(init=False)
    pids: int = field(init=False)
    cards: int = field(init=False)
    hosts: int = field(init=False)

    def __post_init__(self):
        self.mib = sum(r.proc.memory or 0 for r in self.rows)
        self.missing = sum(r.proc.memory is None for r in self.rows)
        self.pids = len({(r.host, r.proc.pid) for r in self.rows})
        self.cards = len({(r.host, r.proc.uuid) for r in self.rows})
        self.hosts = len({r.host for r in self.rows})

    @property
    def size(self):
        if self.missing and self.missing == len(self.rows):
            return "—"
        return process_size(self.mib) + ("+" if self.missing else "")


class UserUsage:
    """One entry per device allocation, but count a multi-GPU PID only once per host."""
    def __init__(self, samples, query="", idle=False, max_used=None, user=""):
        grouped = defaultdict(list)
        self.online = self.partial = 0
        terms = query.casefold().split()
        for host, sample in samples:
            if sample is None:
                continue
            self.online += 1
            self.partial += int(bool(sample.warning or sample.gpu_warning))
            devices = {gpu.uuid: gpu for gpu in sample.gpus}
            for proc in sample.processes:
                if user and proc.user != user:
                    continue
                gpu = devices.get(proc.uuid)
                if idle and not (gpu and gpu.idle(max_used)):
                    continue
                row = Allocation(host, gpu, proc)
                if not terms or row.matches(terms):
                    grouped[proc.user].append(row)
        self.users = {}
        for name, rows in grouped.items():
            rows.sort(key=lambda r: (r.host, r.gpu.index if r.gpu else sys.maxsize,
                                     -(r.proc.memory if r.proc.memory is not None else -1), r.proc.pid))
            self.users[name] = Usage(rows)
        self.names = sorted(self.users, key=lambda name: (-self.users[name].mib, name.casefold(), name))
        self.total = Usage([row for name in self.names for row in self.users[name].rows])
        self.leaders = [name for name in self.names if name != "未知"
                        and self.users[name].missing < len(self.users[name].rows)]
        self.ranks = {name: i for i, name in enumerate(self.leaders, 1)}
        self.tones = {name: RANK_COLORS[i] if i < len(RANK_COLORS) else server_accent(i - len(RANK_COLORS))
                      for i, name in enumerate(self.leaders)}
        for name in self.names:
            self.tones.setdefault(name, "muted")

    def notice(self):
        notes = []
        if self.partial:
            notes.append(f"{self.partial} 台数据不全")
        if self.total.missing:
            notes.append(f"{self.total.missing} 条显存未知")
        return " · ".join(notes)


def share_label(ratio):
    if ratio is None:
        return "—"
    if 0 < ratio < .0005:
        return "<0.1%"
    return f"{ratio:.1%}"


class VramSplit:
    """Reconcile per-process readings against each physical card before summing."""
    def __init__(self, samples, usage, idle=False, max_used=None):
        self.total = self.free = self.assigned = 0
        self.cards = self.skipped = self.estimated = self.conflicts = 0
        self.amounts = {}
        per_card = defaultdict(Counter)
        for row in usage.total.rows:
            if row.gpu and row.proc.memory is not None:
                per_card[row.host, row.gpu.uuid][row.proc.user] += row.proc.memory
        for host, sample in samples:
            if sample is None:
                continue
            for gpu in sample.gpus:
                if idle and not gpu.idle(max_used):
                    continue
                free = gpu.free
                if not gpu.total or (free is None and gpu.used is None):
                    self.skipped += 1
                    continue
                if free is None:
                    free = gpu.total - gpu.used
                    self.estimated += 1
                if not 0 <= free <= gpu.total:
                    self.skipped += 1
                    continue
                self.cards += 1
                self.total += gpu.total
                self.free += free
                owners = per_card[host, gpu.uuid]
                # GPU and process queries can straddle a job start. Never invent
                # per-user amounts or let one inconsistent card eat another's free space.
                if sum(owners.values()) > gpu.total - free:
                    self.conflicts += 1
                    continue
                for name, amount in owners.items():
                    self.amounts[name] = self.amounts.get(name, 0) + amount
                    self.assigned += amount
        self.other = max(0, self.total - self.free - self.assigned)
        self.parts = [("空闲显存", self.free, "vacant", "")]
        self.parts.extend((name, self.amounts.get(name), usage.tones[name], name) for name in usage.names)
        self.parts.append(("其他占用", self.other, "overhead", ""))

    def ratio(self, value):
        return value / self.total if self.total and value is not None else None

    def share(self, name):
        return self.ratio(self.amounts.get(name) if name else self.assigned)

    def note(self):
        notes = []
        if self.skipped:
            notes.append(f"{self.skipped} 卡未计")
        if self.estimated:
            notes.append("空闲估算")
        if self.conflicts:
            notes.append(f"{self.conflicts} 卡归属待核")
        return " · ".join(notes)


@lru_cache(maxsize=8)
def ring_cells(cols, rows):
    """Sample the dial on the terminal's 2 x 4 Braille grid once per size."""
    cells = defaultdict(list)
    large = rows >= 12
    inner, outer = (.65, .89) if large else (.53, 1)

    def sample(x, y, angle, radius):
        bit = BRAILLE_MASKS[y % 4][x % 2]
        cells[y // 4, x // 2].append((bit, angle, radius))

    for y in range(4 * rows):
        for x in range(2 * cols):
            u = (x + .5) / cols - 1
            v = (y + .5) / (2 * rows) - 1
            radius = math.hypot(u, v)
            if inner <= radius <= outer:
                sample(x, y, (math.atan2(u, -v) / math.tau) % 1, radius)
    if large:
        # Project every tick onto the grid so none disappear on small dials.
        ticks = 96 if rows >= 18 else 48
        for tick in range(ticks):
            angle = tick / ticks
            for radius in ((.93, .96, .99) if tick % (ticks // 12) == 0 else (.98,)):
                x = int(cols * (1 + radius * math.sin(math.tau * angle)))
                y = int(2 * rows * (1 - radius * math.cos(math.tau * angle)))
                sample(x, y, angle, radius)
    return [(row, col, dots) for (row, col), dots in cells.items()]


def share_digits(c, cx, cy, percent, tone, *, spacious=False):
    """Keep three rows of digits clear of the dial even at its smallest size."""
    value = percent.rstrip("%")
    if value == "100.0":
        value = "100"
    prefix = value.startswith("<")
    value = value.lstrip("<")
    for line in range(3):
        text = " ".join(("▄" if line == 2 else " ") if digit == "." else NUMBER_ART[digit][line]
                        for digit in value)
        if prefix:
            text = ("<" if line == 1 else " ") + text
        if percent.endswith("%"):
            text += (" " if spacious else "") + ("%" if line == 2 else " ")
        color = tone + "_glint" if line < 2 and tone + "_glint" in Palette.COLORS else tone
        c.put(cy + line - 1, cx - len(text) // 2, text, color, True)


@lru_cache(maxsize=8)
def dial_sectors(cols, rows, edges):
    """Precompute the full subcell mask, cutting only at real sector boundaries."""
    result = []
    for row, col, samples in ring_cells(cols, rows):
        masks = {}
        for bit, angle, radius in samples:
            i = min(bisect_right(edges, angle), len(edges) - 1)
            start = edges[i - 1] if i else 0
            if rows >= 12 and radius < .9 and len(edges) > 1:
                gap = min(.06 / rows, (edges[i] - start) * .09)
                if min(angle - start, edges[i] - angle) < gap:
                    continue
            masks[i] = masks.get(i, 0) | bit
        if not masks:
            continue
        # Only a single foreground per terminal cell. Keep the dominant sector.
        i = max(masks, key=lambda j: bin(masks[j]).count("1"))
        mask = masks[i]
        _, angle, radius = min((s for s in samples if s[0] & mask), key=lambda s: s[2])
        result.append((row, col, chr(0x2800 | mask), angle, radius, i))
    return result


def draw_ring(c, x, y, cols, rows, split, selected, phase, targets):
    if not split.total or rows < 3:
        return
    edges, sectors = [], []
    used = 0
    for part in split.parts:
        if part[1]:
            used += part[1]
            edges.append(used / split.total)
            sectors.append(part)
    for row, col, glyph, angle, radius, i in dial_sectors(cols, rows, tuple(edges)):
        _, _, tone, name = sectors[i]
        active = not selected or name == selected
        glint = tone + "_glint" if tone + "_glint" in Palette.COLORS else "normal"
        # A fine dark bevel beneath the luminous rim. The outer graduated scale
        # has its own travelling highlight, but the capacity arcs stay fixed.
        sweep = (phase - angle) % 1 if phase is not None else 1
        if not active:
            tone = "ghost" if tone == "muted" else tone + "_trail"
        elif rows >= 12 and radius >= .91:
            tone = "normal" if sweep < .04 else tone if round(angle * 96) % 8 == 0 else "ghost"
        elif sweep < .012:
            tone = "normal"
        elif rows >= 12 and radius < .71:
            tone = "ghost" if tone == "muted" else tone + "_trail"
        elif sweep < .04 or (rows >= 18 and radius > .828):
            tone = glint
        c.put(y + row, x + col, glyph, tone, active)
        targets.append((x + col, y + row, 1, 1, name))


def capacity_ribbon(c, y, x, span, split, focus):
    """A second, linear scale makes small shares easier to compare."""
    if not split.total or span < 12:
        return
    used = start = 0
    for _, amount, tone, name in split.parts:
        used += amount or 0
        end = round(used * span / split.total)
        if end > start:
            if focus and name != focus:
                tone = "ghost" if tone == "muted" else tone + "_trail"
            c.put(y, x + start, "─" * (end - start), tone)
        start = end


def user_phase(c, changed_at):
    if not c.motion:
        return None
    # Briefly accelerate on data changes, then settle into a slow orbit.
    t = max(0, c.now - changed_at)
    return (t / 14 + .20 * (1 - math.exp(-1.8 * t))) % 1 if math.isfinite(t) else None


def dial_readout(c, cx, cy, rows, split, part):
    label, amount, tone, _ = part
    percent = share_label(split.ratio(amount))
    if rows < 12:
        c.put(cy, cx - width(percent) // 2, percent, tone, True)
        return
    share_digits(c, cx, cy, percent, tone, spacious=rows >= 15)
    offset = 3 if rows >= 15 else 2
    for delta, text, color in [(-offset, label, tone), (offset, process_size(amount), "normal")]:
        text = shorten(text, rows - 2)
        c.put(cy + delta, cx - width(text) // 2, text, color, True)


def active_samples(nodes, now):
    return [(node.host, node.current if node.fresh_at(now) else None) for node in nodes]


def print_users(monitor, args):
    samples = active_samples(monitor.nodes, time.monotonic())
    usage = UserUsage(samples, idle=args.idle, max_used=args.max_used, user=args.user)
    if getattr(args, "pie", False):
        split = VramSplit(samples, usage, args.idle, args.max_used)
        size = process_size(split.total) if split.total else "—"
        print(f"gputop  显存分布  在线 {usage.online}/{len(samples)}  总容量 {size}  "
              f"{split.cards} GPU  {usage.notice()}  {split.note()}".rstrip())
        if split.total:
            for label, amount, _, _ in split.parts:
                print(f"{share_label(split.ratio(amount)):>7}  {process_size(amount):>11}  {label}")
        return
    print(f"gputop  用户视图  在线 {usage.online}/{len(monitor.nodes)}  "
          f"进程显存 {usage.total.size}  {usage.total.pids} 进程  {usage.notice()}".rstrip())
    if not usage.names:
        print("没有匹配的 GPU 进程" if usage.online else "暂无在线节点")
    for name in usage.names:
        group = usage.users[name]
        rank = usage.ranks.get(name)
        label = f"{rank:02d}" if rank else "—"
        print(f"\n{label}  {name}  {group.size}  {group.hosts} 台  {group.cards} GPU  {group.pids} 进程")
        for row in group.rows:
            proc = row.proc
            task = proc.command if args.debug else task_command(proc.command)[0]
            print(f"  {row.host}  GPU {row.device}  PID {proc.pid}  {process_size(proc.memory)}  {task}")


class UserTrends:
    """Keep only measured per-user totals, never historical process commands."""
    def __init__(self, interval=5):
        self.interval = interval
        self.points = deque(maxlen=HISTORY_SIZE)
        self.filters = self.scope = None
        self.started = -math.inf

    def record(self, samples, usage, now, filters):
        # A different set of readable hosts or cards changes the basis of comparison.
        scope = tuple((host, tuple(g.uuid for g in s.gpus), bool(s.warning), s.gpu_warning)
                      for host, s in samples if s)
        if filters != self.filters:
            self.points.clear()
            self.filters = filters
        values = {name: u.mib if not u.missing else None for name, u in usage.users.items()}
        if self.points and (scope != self.scope or now - self.started > self.interval * 2.5):
            if self.points[-1] is not None:
                self.points.append(None)
        elif self.points and now - self.started < self.interval * .8:
            # Several SSH results usually land together. Refine this point in place.
            self.points[-1] = values if scope else None
            return
        self.started = now
        self.scope = scope
        self.points.append(values if scope else None)

    def series(self, name):
        return [point.get(name) if point is not None else None for point in self.points]


def trend_range(series):
    known = [v for line in series for v in line if v is not None]
    if not known:
        return 0, 1
    low, high = min(known), max(known)
    margin = max(10 if high >= 1024 else 1, (high - low) * .08)
    return max(0, low - margin), high + margin


def plot_trends(c, x, y, w, h, lines, limits, grid, phase):
    """Composite curves at subcell resolution. The first series wins color ties."""
    if w < 2 or h < 1:
        return
    low, high = limits
    columns = w - 1  # Leave a separate column for current readings.
    focused = len(lines) == 1 or any(tone == "ghost" for _, tone, _ in lines)
    ink = [[None] * columns for _ in range(h)]
    dots = [[0] * columns for _ in range(h)]
    tips = {}
    head = round(phase * (columns + 4)) if phase is not None else -1
    for samples, tone, tip in reversed(lines):
        active = tone != "ghost"
        thick = active and (focused or len(lines) <= h or tone in MEDALS)
        points = braille_plot(samples, columns, h, stretch=True, bottom=low, top=high, thick=thick)
        trail = tone + "_trail" if tone + "_trail" in Palette.COLORS else tone
        for row, line in enumerate(points):
            for match in re.finditer(r"\S+", line):
                for col in range(match.start(), match.end()):
                    mask = ord(line[col]) - 0x2800
                    if active and focused:
                        # Do not paint a background curve in the selected user's color.
                        dots[row][col] = mask
                    else:
                        dots[row][col] |= mask
                    color = trail if col < columns // 4 else tone
                    if active and head - 2 <= col <= head:
                        color = tip
                    ink[row][col] = color
        if samples and samples[-1] is not None:
            end = plot_sample_y(samples[-1], h, low, high) // 4
            tips[end] = tone
        if focused and active:
            # Fade down from the trace. Empty time columns stay empty on data loss.
            for col in range(columns):
                depth = 0
                for row in range(h):
                    if points[row][col] != " ":
                        depth = 1
                    elif depth:
                        if not dots[row][col]:
                            dots[row][col] = (0x55 if col % 2 == 0 else 0x42) if depth == 1 else 0x40
                            ink[row][col] = trail if depth == 1 else grid
                        depth += 1
    for row in range(h):
        # Group adjacent cells with the same color into one terminal write.
        start = 0
        while start < columns:
            tone = ink[row][start]
            end = start + 1
            while end < columns and ink[row][end] == tone:
                end += 1
            if tone:
                text = "".join(chr(0x2800 + mask) for mask in dots[row][start:end])
            else:
                text = "".join("┊" if col % 12 == 0 else "·" if col % 4 == 0 else " "
                               for col in range(start, end))
            c.put(y + row, x + start, text, tone or grid, tone not in (None, "ghost", grid))
            start = end
        if row in tips:
            c.put(y + row, x + columns, "●" if tips[row] != "ghost" else "·", tips[row], True)


def name_lines(name, columns):
    """Fit the login without losing case or the suffix that distinguishes similar names."""
    size = width(name)
    if size <= columns:
        return [name]
    first = clip(name, columns)
    if width(name[len(first):]) > columns:
        tail = clip(name[-6:], columns // 2)
        return [first, clip(name[len(first):], columns - width(tail) - 1) + "…" + tail]
    # Prefer a break after a separator, then the closest legal break to the centre.
    candidates = []
    left = 0
    for i, ch in enumerate(first, 1):
        left += width_of(ch)
        if size - left <= columns and width_of(name[i]):
            candidates.append((ch not in "-_.", abs(size - left * 2), i))
    split = min(candidates)[2] if candidates else len(first)
    return [name[:split], name[split:]]


def paint_name(c, y, center, room, name, metal, phase):
    """One high-contrast nameplate, with room for a long login on two lines."""
    lines = name_lines(name, room - 2)
    span = min(room, max(13, max(map(width, lines)) + 4))
    left = center - span // 2
    for row, text in enumerate(lines, y + 2 - len(lines)):
        c.band(row, left, span, " " * ((span - width(text)) // 2) + text, "focus", True)
        c.put(row, left, "▏", metal + "_face")
        c.put(row, left + span - 1, "▕", metal + "_face")


def podium_memory(c, y, center, room, size, metal):
    """Keep digits at full height and tighten spacing only when necessary."""
    value, unit = size.split()
    digits_w = sum(1 if ch == "." else 3 for ch in value)
    required = digits_w + width(unit) + 1
    if required > room:
        c.band(y + 1, center - (width(size) + 2) // 2, width(size) + 2, " " + size, metal + "_badge", True)
        return
    spaces = min(len(value) - 1, room - required)
    pos = center - (required + spaces) // 2
    color = metal + "_light"
    for i, char in enumerate(value):
        if char == ".":
            c.put(y + 2, pos, "▄", color)
            pos += 1
        else:
            pos += paint_digits(c, y, pos, char, color)
        if i < spaces:
            pos += 1
    c.put(y + 2, pos + 1, unit, metal + "_face", True)


class UsersView:
    def __init__(self, user="", history=None):
        self.history = history or UserTrends()
        self.expanded = False
        self.pie = False
        self.name = user
        self.query = ""
        self.index = self.start = 0
        self.filters = self.usage = None
        self.samples = []
        self.options = [""]
        self.rows = []
        self.inspector_host = None
        self.targets = []
        self.split = self.row_y = self.capacity = 0
        self.motion_at = -math.inf

    def update(self, nodes, now, idle, max_used):
        samples = active_samples(nodes, now)
        filters = self.query, idle, max_used
        if (self.filters == filters and len(self.samples) == len(samples)
                and all(h == prev and s is old for (h, s), (prev, old) in zip(samples, self.samples))):
            return
        key = self.rows[self.index].key if self.rows and self.filters == filters else None
        self.filters = filters
        self.samples = samples
        self.nodes = {node.host: node for node in nodes}
        previous = self.usage
        self.usage = UserUsage(samples, self.query, idle, max_used)
        self.vram = VramSplit(samples, self.usage, idle, max_used)
        self.history.record(samples, self.usage, now, filters)
        if previous is None or previous.ranks != self.usage.ranks or previous.total.mib != self.usage.total.mib:
            self.motion_at = now
        start = self.start
        self.choose(self.name)
        if key:
            for i, row in enumerate(self.rows):
                if row.key == key:
                    self.index, self.start = i, start
                    break

    def choose(self, name):
        self.name = name
        self.options = [""] + self.usage.names
        if name and name not in self.usage.users:
            self.options.append(name)
        group = self.usage.users.get(name) if name else self.usage.total
        self.rows = group.rows if group else []
        self.start = self.index = 0

    def cycle(self, delta):
        self.choose(self.options[(self.options.index(self.name) + delta) % len(self.options)])
        self.motion_at = time.monotonic()

    def move(self, delta):
        self.index = max(0, min(self.index + delta, len(self.rows) - 1))

    def open(self, process, nodes):
        if self.rows:
            row = self.rows[self.index]
            self.inspector_host = next(i for i, node in enumerate(nodes) if node.host == row.host)
            process.inspected = row.proc
            process.inspect_scroll = 0

    def click(self, x, y):
        for left, top, w, h, name in self.targets:
            if left <= x < left + w and top <= y < top + h:
                self.choose(name)
                self.motion_at = time.monotonic()
                return
        offset = y - self.row_y
        if x >= self.split and 0 <= offset < self.capacity and self.start + offset < len(self.rows):
            self.index = self.start + offset
            return self.rows[self.index].key

    def podium(self, c, y):
        leaders = self.usage.leaders[:3]
        tall = c.height >= 32
        h = (14 if c.height >= 36 else 13) if tall else 9
        order = [1, 0, 2] if len(leaders) == 3 else range(len(leaders))
        # Give first place the taller centre panel. Empty slots never invent a player.
        for slot, i in enumerate(order):
            left = c.cols * slot // len(leaders) + 1
            right = c.cols * (slot + 1) // len(leaders) - 1
            w = right - left
            name = leaders[i]
            group = self.usage.users[name]
            selected = self.name == name
            metal = MEDALS[i]
            color, bright = metal + "_face", metal + "_light"
            phase = user_phase(c, self.motion_at)
            top = y + (1 if tall and i else 0)
            bottom = y + h - 1
            self.targets.append((left, y, w, h, name))
            center = left + w // 2
            edge = color if selected else "card_edge"
            c.box(top, left, w, bottom - top + 1, edge)
            badge = f" {i + 1:02d} "
            c.put(top, left + 2, badge, metal + "_badge", True)
            if selected:
                c.put(top, left + 6, " ▸ ", color, True)
            percent = share_label(self.vram.share(name))
            size = group.size
            c.put(top, right - width(percent) - 4, " " + percent + " ", color, True)
            paint_name(c, top + 1, center, w - 4, name, metal, phase)
            podium_memory(c, top + 4, center, w - 2, size, metal)
            if tall:
                stats = f"{group.hosts} 台  ·  {group.cards} GPU  ·  {group.pids} 进程"
                stats = shorten(stats, w - 2)
                c.put(bottom - 1, center - width(stats) // 2, stats, "card_muted")
                samples = self.history.series(name)
                chart_y = top + 8
                plot_trends(c, left + 2, chart_y, w - 4, bottom - chart_y - 1,
                            [(samples, color, bright)], trend_range([samples]), "chart_grid", phase)
            # A thin progress edge shares the same capacity scale as the dial.
            fraction = self.vram.share(name)
            length = round((w - 4) * (fraction or 0))
            if length:
                c.put(bottom, left + 2, "─" * length, color, True)
        return y + h

    def share_ledger(self, c, y, left, room, body, rows, phase):
        """Give every sector a common baseline and its own process count."""
        stride = min(4, (body - 1) // len(rows))
        top = y + 1 + (body - 1 - len(rows) * stride) // 2
        end = left + room
        c.band(top, left, room, "     归属", "panel", True)
        c.put(top, end - 35, "GPU", "card_muted")
        c.put(top, end - 27, "进程", "card_muted")
        c.put(top, end - 13, "显存", "card_muted")
        c.put(top, end - 5, "占比", "card_muted")
        for i, (label, amount, tone, name) in enumerate(rows):
            line = top + 1 + i * stride + int(stride == 4)
            active = bool(name and name == self.name)
            if active:
                c.band(line, left + 4, room - 4, "", "focus")
            rank = self.usage.ranks.get(name)
            mark = f" {rank:02d} " if rank else " ▰  "
            c.put(line, left, mark, tone, True)
            if active:
                c.put(line, left + 4, "▸", "focus_aqua", True)
            c.put(line, left + 5, shorten(label, room - 45), "focus" if active else tone, True)
            group = self.usage.users.get(name)
            # A capacity-wide free or unassigned amount has no owning process.
            dim = "focus_muted" if active else "muted"
            for edge, value in ((end - 32, group.cards if group else None),
                                (end - 23, group.pids if group else None)):
                text = str(value) if value is not None else "—"
                c.put(line, edge - width(text), text, dim)
            size = process_size(amount)
            fraction = self.vram.ratio(amount)
            c.put(line, end - width(size) - 9, size, "focus" if active else "normal", True)
            c.put(line, end - 7, share_label(fraction).rjust(6), "focus_aqua" if active else tone, True)
            span = room - 6
            c.meter(line + 1, left + 5, span, fraction, tone, "rule")
            # A travelling highlight is clipped to the measured length. Even
            # very small and missing allocations never grow a fabricated bar.
            filled = round((fraction or 0) * span * 2) // 2
            if filled >= 2:
                shadow = "ghost" if tone == "muted" else tone + "_trail"
                c.put(line + 1, left + 5, "▰" * (filled // 2), shadow)
                tip = int((filled + 4) * phase) if phase is not None else filled
                if tip < filled:
                    c.put(line + 1, left + 5 + tip, "▰", "normal", True)
            self.targets.append((left, line, room, 2, name))

    def distribution(self, c, y, w, h, full):
        split = self.vram
        title = (" 总容量  " if full else " 显存分布  ") + (process_size(split.total) if split.total else "—")
        if full and w >= 64 and split.total:
            title += f"   {split.cards} GPU   ·   已用 {process_size(split.total - split.free)}"
        hint = "p 收起" if self.pie else "p 放大"
        c.band(y, 1, w, title, "panel", True)
        if width(title) + width(hint) + 2 <= w:
            c.put(y, w - width(hint), hint, "card_aqua", True)
        if not split.total:
            c.put(y + 1, 2, shorten("暂无可计入的显存读数", w - 2), "muted")
            return
        body = h - 1
        ring_h = min(body, (w - (32 if full else 29)) * 10 // 21)
        stacked = ring_h < 3 and body >= 8
        if ring_h < 3:
            ring_h = min(body // 2, (w - 2) // 2) if stacked else 0
        if ring_h >= 14 and ring_h % 2 == 0:
            ring_h -= 1  # Center the three-line number on a whole row.
        ring_w = 2 * round(ring_h * 1.06) if full else round(ring_h * 2.12)
        focus = next((part for part in split.parts if part[3] == self.name), split.parts[0])
        left = 2
        phase = user_phase(c, self.motion_at)
        if ring_h:
            pad_x = max(0, (w - ring_w - 52) // 4) if full else 0
            ring_x = 1 + (w - ring_w) // 2 if stacked else left + pad_x
            ring_y = y + 1 if stacked else y + 1 + (body - ring_h) // 2
            draw_ring(c, ring_x, ring_y, ring_w, ring_h,
                      split, focus[3], phase, self.targets)
            if full and ring_h >= 7:
                dial_readout(c, ring_x + ring_w // 2, ring_y + ring_h // 2, ring_h, split, focus)
            if stacked:
                y += ring_h
                body -= ring_h
            else:
                left += pad_x * 2 + ring_w + 1
        if not full and body >= 3 and w - left >= 26:
            label, amount, tone, _ = focus
            legend = body >= 5 and w - left >= 40
            cy = y + 1 + (body - 1) // 2
            cx = left + 7
            share_digits(c, cx, cy, share_label(split.ratio(amount)), tone, spacious=True)
            left += 16
            if not legend:
                c.put(cy - 1, left, shorten(label, w - left), tone, True)
                c.put(cy, left, shorten(process_size(amount), w - left), "normal", True)
                c.meter(cy + 1, left, w - left, split.ratio(amount), tone, "rule")
                return
            # The legend identifies each share; avoid repeating the focal login.
            label = "所选占比" if focus[3] else "空闲占比"
            c.put(cy + 2, cx - width(label) // 2, label, "muted", True)
        room = w - left
        users = split.parts[1:-1]
        stride = 2 if full and (len(users) + 2) * 2 <= body else 1
        slots = max(0, body // stride - 2)
        pos = self.usage.names.index(self.name) if self.name in self.usage.names else 0
        first = max(0, min(len(users) - slots, pos - slots // 2))
        visible = users[first:first + slots]
        if not full and len(users) > slots and slots:
            first = min(first + int(pos >= first + slots - 1), len(users) - slots + 1)
            shown = users[first:first + slots - 1]
            rest = split.assigned - sum(row[1] or 0 for row in shown)
            visible = shown + [(f"余{len(users) - len(shown)}人", rest, "muted", "")]
        rows = [split.parts[0], *visible, split.parts[-1]]
        if full and len(users) > slots and slots and w >= 70:
            progress = f"用户 {first + 1}–{first + len(visible)}/{len(users)}"
            if width(title) + width(hint) + width(progress) + 5 <= w:
                c.put(y, w - width(hint) - width(progress) - 3, progress, "card_muted")
        if full and room >= 54 and body >= len(rows) * 3 + 1:
            self.share_ledger(c, y, left, room, body, rows, phase)
            return
        offset = (body - len(rows) * stride) // 2
        if full and offset >= 1 and room >= 29:
            c.put(y + offset, left + 2, "归属", "muted")
            c.put(y + offset, w - 11, "显存", "muted")
            c.put(y + offset, w - 4, "占比", "muted")
        for i, (label, amount, tone, name) in enumerate(rows):
            line = y + 1 + offset + stride * i
            selected = bool(name and name == self.name)
            ratio = split.ratio(amount)
            size = process_size(amount)
            if room < 28 and width(size) > 7:
                size = f"{amount / 1024:.1f}G"
            size_w = max(width(size), 7 if room < 28 else 10)
            meter_w = min(28, room - size_w - 28) if room >= 48 and stride == 1 else 0
            label_w = room - size_w - 10 - meter_w
            if not name and label_w < 8:
                label = {"空闲显存": "空闲", "其他占用": "其他"}.get(label, label)
            c.put(line, left, "▸" if selected else "▰", tone, True)
            c.put(line, left + 2, shorten(label, max(1, label_w)), tone, True)
            if meter_w:
                c.meter(line, left + label_w + 3, meter_w - 2, ratio, tone, "rule")
            c.put(line, w - 7 - width(size), size, "normal", selected)
            c.put(line, w - 6, share_label(ratio).rjust(6), tone, True)
            if stride == 2:
                c.meter(line + 1, left + 2, room - 2, ratio, tone, "rule")
            self.targets.append((left, line, room, stride, name))

    def chart(self, c, y, offset=0, height=None):
        names = self.usage.names
        w = c.cols - 2 - offset
        expanded = self.expanded
        h = max(3, c.height // 2 - 2) if expanded else height or min(7, max(3, c.height // 6 - 1))
        count = sum(point is not None for point in self.history.points)
        title = f" 全员显存趋势  {len(names)} 人"
        if count <= 1 and w >= 52:
            title += "  首次采样"
        c.band(y, offset + 1, w, title, "panel", True)
        x = 3 + width(title)
        shown = names
        if self.name in names:
            shown = [self.name] + [n for n in names if n != self.name]
        # The legend may scroll out of space. The plot always includes every measured user.
        for i, name in enumerate(shown):
            room = w - x - 5
            if room < 7:
                c.put(y, offset + x, f"+{len(shown) - i}", "card_muted")
                break
            rank = self.usage.ranks.get(name)
            # The podium is already a full-width legend for the three leaders.
            label = (f"▰ {rank:02d}" if offset and c.height >= 22 and rank and rank <= 3
                     else shorten("▰ " + name, min(19, room)))
            tone = self.usage.tones[name]
            c.put(y, offset + x, label, tone + "_face" if tone in MEDALS else tone, True)
            self.targets.append((offset + x, y, width(label), 1, name))
            x += width(label) + 2
        lines = []
        for name in shown:
            active = name == self.name or not self.name
            tone = self.usage.tones[name] if active else "ghost"
            lines.append((self.history.series(name), tone, "normal" if active else "muted"))
        limits = trend_range([line[0] for line in lines])
        phase = user_phase(c, self.motion_at)
        latest = lines[0][0][-1] if self.name in names and lines[0][0] else None
        label = f" {process_size(latest)} " if latest is not None and w >= 56 else ""
        plot_trends(c, offset + 14, y + 1, w - 13 - width(label), h, lines, limits, "rule", phase)
        if label:
            row = plot_sample_y(latest, h, *limits) // 4
            tone = self.usage.tones[self.name]
            c.put(y + 1 + row, offset + w - width(label) + 1, label,
                  tone + "_badge" if tone in MEDALS else "tag_" + tone, True)
        ticks = 4 if h >= 11 else 2 if h >= 5 else 1
        for tick in range(ticks + 1):
            row = round(tick * (h - 1) / ticks)
            value = limits[1] - row * (limits[1] - limits[0]) / (h - 1)
            c.put(y + row + 1, offset + 1, f"{process_size(value):>11} ┤", "muted")
        if expanded:
            note = f"较早   ·   最近 {count} 次采样" if w >= 52 else "较早"
            c.put(y + h + 1, 2, note, "muted")
            c.put(y + h + 1, w - 7, "现在  ▸", "aqua", True)
        return y + h + 1 + int(expanded)

    def user_card(self, c, x, y, w, h, name):
        u = self.usage
        selected = self.name == name
        group = u.users.get(name) if name else u.total
        tone = u.tones.get(name, "muted")
        bg = "focus" if selected else "card"
        fg = "focus_aqua" if selected else "card"
        size = group.size if group else "—"
        self.targets.append((x, y, w, h, name))
        for line in range(h):
            c.band(y + line, x, w, "", bg)
            c.put(y + line, x, "▌" if selected else "│", tone, selected)
        c.put(y, x + 1, "▸" if selected else " ", fg, True)
        rank = u.ranks.get(name)
        label = f"{rank:02d} " if rank else "— " if name else ""
        rank_ink = "focus_aqua" if selected else tone + "_face" if tone in MEDALS else tone
        c.put(y, x + 2, label, rank_ink, True)
        c.put(y, x + 2 + width(label), shorten(name or "全部用户", w - width(size) - width(label) - 4), bg, True)
        c.put(y, x + w - width(size) - 1, size, fg, True)
        if h < 2 or group is None:
            return
        fraction = self.vram.share(name)
        ratio = share_label(fraction)
        bar_color = rank_ink if selected or name else "card_muted"
        samples = self.history.series(name) if name else []
        mini = min(17, (w - 11) // 2) if sum(v is not None for v in samples) > 1 else 0
        if mini:
            low, high = trend_range([samples])
            line = braille_plot(samples, mini, 1, stretch=True, bottom=low, top=high)[0]
            c.put(y + 1, x + w - 8 - mini, line, bar_color, True)
        c.meter(y + 1, x + 3, w - 11 - mini - int(bool(mini)), fraction, bar_color,
                "focus_muted" if selected else "card_edge")
        c.put(y + 1, x + w - 7, ratio.rjust(6), "focus_muted" if selected else "card_muted")
        if h >= 3:
            stats = f"{group.hosts} 台  ·  {group.cards} GPU  ·  {group.pids} 进程"
            c.put(y + 2, x + 3, shorten(stats, w - 4), "focus_muted" if selected else "card_muted")

    def selector(self, c, y, dense):
        pos = self.options.index(self.name)
        count = len(self.options)
        self.split = min(38, c.cols // 3) if c.cols >= 108 and c.height >= 18 else 0
        if self.split:
            w = self.split - 2
            c.band(y, 1, w, " 显存排行", "panel", True)
            c.put(y, w - 11, "显存 / 占比", "card_muted", True)
            room = c.height - y - 2
            stride = 2 if dense or room < 15 or count * 3 > room else 3
            visible = max(1, (room + 1) // stride)
            first = max(0, min(count - visible, pos - visible // 2))
            for i, name in enumerate(self.options[first:first + visible]):
                self.user_card(c, 1, y + 1 + i * stride, w, min(3, stride, room - i * stride), name)
            return y
        columns = max(1, min(count, c.cols // 27))
        h = 2 if c.height >= 14 and c.height - y >= 9 else 1
        rows = min(math.ceil(count / columns), max(1, min(3, (c.height - y - 8) // h)))
        visible = columns * rows
        first = max(0, min(count - visible, pos - visible // 2))
        for i, name in enumerate(self.options[first:first + visible]):
            row, col = divmod(i, columns)
            left, right = c.cols * col // columns, c.cols * (col + 1) // columns
            self.user_card(c, left, y + row * h, right - left - 1, h, name)
        return y + h * rows

    def table(self, c, y, dense, preview):
        left = self.split + 1
        w = c.cols - left - 1
        self.capacity = max(1, c.height - y - 2 - preview)
        self.start = max(0, min(self.start, len(self.rows) - self.capacity))
        self.start = max(self.index - self.capacity + 1, min(self.start, self.index))
        self.row_y = y + 1
        # Short screens keep PID and memory; the command inspector still has every field.
        user_w = min(17, w // 6) if not self.name and w >= 51 else 0
        host_w = min(18, w // 6) if w >= 40 else 0
        meter_w = min(15, w // 7) if w >= 69 and not dense else 0
        headings = [("用户", user_w), ("主机", host_w), ("GPU", 5), ("PID", 9),
                    ("显存", 11), ("占单卡", meter_w)]
        task_w = w - 2 - sum(size for _, size in headings)
        c.band(y, left, w, "", "panel")
        col = left + 2
        for title, size in headings + [("任务", task_w)]:
            if size:
                c.put(y, col, shorten(title, size), "card_muted", True)
                col += size
        if not self.rows:
            text = "暂无在线节点" if not self.usage.online else "暂无匹配的 GPU 进程"
            c.put(y + 1, left, shorten(text, w), "muted")
            return
        previous = None
        for n, row in enumerate(self.rows[self.start:self.start + self.capacity]):
            i = self.start + n
            proc, gpu = row.proc, row.gpu
            line = self.row_y + n
            active = i == self.index
            same_user = previous and previous.proc.user == proc.user
            same_host = same_user and previous.host == row.host
            same_card = same_host and previous.proc.uuid == proc.uuid
            following = self.rows[i + 1] if i + 1 < len(self.rows) else None
            continues = (following and following.host == row.host and following.proc.user == proc.user
                         and following.proc.uuid == proc.uuid)
            branch = "├" if continues else "└"
            tone = self.usage.tones[proc.user]
            base = "focus" if active else "base"
            dim = "focus_muted" if active else "muted"
            accent = "focus_aqua" if active else tone
            if active:
                c.band(line, left, w, "", base)
            c.put(line, left, "▸" if active else "│" if same_user else "▌", accent, True)
            x = left + 2
            for text, size, color in [
                ("" if same_user else proc.user, user_w, accent),
                ("" if same_host else row.host, host_w, base),
                (branch if same_card else row.device, 5, dim if same_card else accent),
                (str(proc.pid), 9, dim),
                (process_size(proc.memory), 11, base),
            ]:
                if size:
                    c.put(line, x, shorten(text, size - 1), color, color == accent)
                    x += size
            if meter_w:
                ratio = process_usage(proc, gpu)
                if ratio is not None:
                    c.meter(line, x, meter_w - 2, ratio, accent, dim if active else "rule")
                    phase = c.sweep(self.nodes[row.host], process_identity(proc))
                    if phase is not None and ratio > 0:
                        tip = round(phase * max(0, round(min(1, ratio) * (meter_w - 2)) - 1))
                        c.put(line, x + tip, "▰", "flash_base", True)
                else:
                    c.put(line, x, "—", dim)
                x += meter_w
            task = task_command(proc.command)[0]
            c.put(line, x, shorten(task, task_w), base, active)
            previous = row

    def render(self, c, nodes, idle, max_used, dense, demo):
        self.update(nodes, c.now, idle, max_used)
        self.targets.clear()
        u = self.usage
        summary = f"进程显存 {u.total.size}   {len(u.names)} 用户   {u.total.pids} 进程"
        if u.total.pids != len(u.total.rows):
            summary += f"   {len(u.total.rows)} 条占用"
        notice = " · ".join(filter(None, (u.notice(), self.vram.note())))
        room = c.cols - 3
        if notice:
            if width(notice) + 26 > c.cols:
                notice = "数据不全"
            x = c.cols - width(notice) - 2
            c.put(1, x, notice, "warn")
            room = x - 3
        c.put(1, 2, shorten(summary, room), "normal", True)
        if self.vram.total:
            caption = "空闲 " + process_size(self.vram.free)
            x = 5 + width(summary)
            if room - x >= 17 + width(caption):
                capacity_ribbon(c, 1, x, room - x - width(caption), self.vram, self.name)
                c.put(1, room - width(caption) + 2, caption, "vacant", True)
        y = 2
        if self.pie:
            self.split = 0
            h = max(4, min(c.height - 6, round(c.height * .62)))
            self.distribution(c, y, c.cols - 2, h, True)
            y += h
        else:
            if not u.names and self.vram.total and not dense and c.height >= 14:
                h = min(c.height - 6, round(c.height * .62))
                self.distribution(c, y, c.cols - 2, h, True)
                y += h
            if u.leaders and not self.expanded and not dense and c.height >= 22 and c.cols >= 76:
                y = self.podium(c, y)
            if u.names and c.height >= 17 and (self.expanded or not dense):
                if not self.expanded and c.cols >= 76:
                    h = min(9, max(4, c.height // 5 + 1))
                    if c.height - y <= 13:
                        h = min(h, max(4, c.height - y - 8))
                    w = max(36, min(66, math.ceil(c.cols * 5 / 11)))
                    self.distribution(c, y, w, h, False)
                    y = self.chart(c, y, w + 1, h - 1)
                else:
                    y = self.chart(c, y)
            y = self.selector(c, y, dense)
        if c.height - y < 3:
            self.row_y = self.capacity = 0
            Dashboard.footer(c, "p 收起  ←→ 用户  q 返回")
            return 1
        preview = 4 if c.height - y >= 17 and not dense else 2 if c.height - y >= 10 else 0
        self.table(c, y, dense, preview)
        if self.rows and preview:
            row = self.rows[self.index]
            y = c.height - 1 - preview
            left = self.split + 1
            w = c.cols - left - 1
            label = f" {row.proc.user}  /  {row.host}  /  GPU {row.device}  ·  PID {row.proc.pid}"
            c.band(y, left, w, label, "focus_aqua", True)
            parts = command_lines(task_command(row.proc.command)[0] if demo else row.proc.command, w - 3)
            for i, line in enumerate(parts[:preview - 1]):
                command_line(c, y + i + 1, left + 1, line, "normal", "aqua")
        pos = f"{self.index + 1}/{len(self.rows)}" if self.rows else ""
        toggle = "t 收起" if self.expanded else "t 大图"
        pie_key = "p 收起" if self.pie else "p 饼图"
        Dashboard.footer(c, f"{pie_key}  ←→ 用户  1–9 名次  {toggle}  ↑↓ 进程  Enter 命令  0 全部  / 搜索  v 紧凑  q 返回", pos)
        return self.capacity


# The matrix is indexed by each host's own probe attempts. Matching columns
# are equally old in samples, not necessarily simultaneous across SSH hosts.
RADAR_INK = ("good", "teal", "blue", "aqua", "violet", "rose", "bronze", "bad")


def radar_state(node, gpu, now, max_used):
    if not node.fresh_at(now):
        return ("缓存" if node.error else "过期"), "muted"
    if gpu.util is None or gpu.memory_ratio is None:
        return "缺测", "warn"
    return GPU_AVAILABILITY.get(gpu.availability(max_used), ("占用", "violet"))


def radar_samples(node, gpu):
    readings = node.history.get(gpu.uuid)
    return list(readings)[-HISTORY_SIZE:] if readings else [gpu.util]


@lru_cache(maxsize=12)
def radar_grid(rows):
    """Polar coordinates on a 2×4 subcell lattice, shared by all sweep frames."""
    cells = defaultdict(list)
    radius = 2 * rows - .5
    for y in range(4 * rows):
        for x in range(4 * rows):
            u, v = (x - radius) / radius, (y - radius) / radius
            distance = math.hypot(u, v)
            if distance > 1.02:
                continue
            angle = (math.atan2(u, -v) / math.tau) % 1
            ring = abs(distance * 3 - round(distance * 3)) < 1.65 / radius
            if ring or (x + y) % 4 == 0:
                cells[y // 4, x // 2].append((BRAILLE_MASKS[y % 4][x % 2], angle, ring))
    return tuple((y, x, dots) for (y, x), dots in cells.items())


def radar_scope(c, x, y, h, dots, selected, phase):
    # GPU order determines angle. Radius encodes current utilization only.
    for dy, dx, points in radar_grid(h):
        mask = 0
        tone = "chart_grid"
        for bit, angle, ring in points:
            behind = (phase - angle) % 1 if phase is not None else 1
            if ring or behind < .12:
                mask |= bit
                if behind < .025:
                    tone = "rail_aqua_tip"
                elif behind < .12 and tone == "chart_grid":
                    tone = "card_plot_mid" if ring else "card_plot_low"
        if mask:
            c.put(y + dy, x + dx, chr(0x2800 | mask), tone)
    # A dense radar may overlap. Always draw the selected point last.
    picked = None
    for i, (index, util, tone) in enumerate(dots):
        angle = math.tau * i / len(dots)
        radius = .22 + .76 * min(1, max(0, util / 100))
        col = round((h - .5) * (1 + math.sin(angle) * radius))
        row = round((h - 1) / 2 * (1 - math.cos(angle) * radius))
        if index == selected:
            picked = y + row, x + col
        else:
            c.put(y + row, x + col, "●", tone, True)
    if picked:
        c.put(*picked, "◎", "flash_focus", True)


class RadarView:
    def __init__(self, nodes):
        self.nodes = nodes
        self.rows = []
        self.index = self.offset = self.start = 0
        self.targets = {}
        self.spans = {}

    @property
    def selected(self):
        return self.rows[self.index] if self.rows else None

    def update(self, idle, user, max_used, now, host=None):
        previous = self.selected
        self.rows = []
        for i, node in enumerate(self.nodes):
            live = node.fresh_at(now)
            if (idle or user) and not live:
                continue
            cards = sorted(node.current.gpus, key=lambda gpu: gpu.index) if node.current else []
            for gpu in cards:
                if (not idle or gpu.idle(max_used)) and (not user or user in node.current.owners.get(gpu.uuid, {})):
                    self.rows.append((i, gpu))
            # Include an explicit failure row even if other GPUs are healthy.
            if not (idle or user) and (not cards or node.current.gpu_warning):
                self.rows.append((i, None))
        if host is not None:
            self.index = next((k for k, (i, _) in enumerate(self.rows) if i == host), 0)
        else:
            fallback = min(self.index, max(0, len(self.rows) - 1))
            self.index = next((k for k, (i, g) in enumerate(self.rows)
                               if previous and previous[0] == i
                               and (g.uuid if g else None) == (previous[1].uuid if previous[1] else None)), fallback)

    def move(self, delta):
        self.index = max(0, min(len(self.rows) - 1, self.index + delta))

    def seek(self, delta):
        self.offset = min(HISTORY_SIZE - 1, max(0, self.offset + delta))

    def click(self, x, y):
        if y not in self.targets or self.targets[y] >= len(self.rows):
            return None
        self.index = self.targets[y]
        if x in self.spans:
            self.offset = self.spans[x]
        i, gpu = self.selected
        return "radar", i, gpu.uuid if gpu else None

    @staticmethod
    def notice(node):
        if node.error:
            return "连接失败  " + node.error
        if node.current and node.current.gpu_warning:
            return node.current.gpu_warning
        return "未读到 GPU" if node.current else "等待首次采样"

    def summary(self, c, max_used, filters):
        live = [node for node in self.nodes if node.fresh_at(c.now)]
        gpus = [g for n in live for g in n.current.gpus]
        partial = len(live) < len(self.nodes) or any(n.current.gpu_warning for n in live)
        unread = sum(g.util is None or g.memory_ratio is None for g in gpus)
        idle = sum(g.idle(max_used) for g in gpus)
        capacity = memory_totals(gpus)
        c.strip(1, "", "panel")
        if c.cols < 57:
            c.put(1, 1, f"空闲 {idle}/{len(gpus)}  显存 {capacity}", "card_good", True)
        else:
            text = f"可读 {len(gpus)} 卡    空闲 {idle}    负载 {percent(average_load(gpus))}    显存 {capacity}"
            c.put(1, 1, text, "card", True)
            c.put(1, 1 + width(text.split("空闲")[0]), f"空闲 {idle}", "card_good", True)
            warning = " · ".join(filter(None, ("部分节点或卡缺测" if partial else "", f"缺项 {unread}" if unread else "")))
            remaining = c.cols - width(text) - 5
            if remaining >= 4:
                c.put(1, width(text) + 4, shorten(warning, remaining), "card_warn")
            known = [g for g in gpus if g.memory_ratio is not None]
            if known and remaining > width(warning) + 32:
                total = sum(g.total for g in known)
                used = sum(g.used for g in known)
                x = width(text) + width(warning) + 7
                c.meter(1, x, c.cols - x - 15, used / total, "card_violet", "card_edge")
                c.put(1, c.cols - 13, f"余 {(total-used)/1024:.1f}G", "card_violet", True)
        if filters:
            c.strip(2, " " + filters + "   ·   统计为全群", "focus_aqua")
            return 3
        return 2

    def focus(self, c, y, h, max_used):
        i, gpu = self.selected
        node = self.nodes[i]
        x = 0
        if h >= 10 and c.cols >= 100:
            dots = [(k, g.util, "card_good" if g.idle(max_used) else "card_violet" if g.util >= 70 else "card_aqua")
                    for k, (idx, g) in enumerate(self.rows)
                    if g and g.util is not None and self.nodes[idx].fresh_at(c.now)]
            span = 2 * (h - 2)
            c.box(y, 0, span + 6, h, "card_edge")
            c.put(y, 2, " 负载向外 ", "aqua", True)
            phase = None if not c.motion or not dots else (c.now / 6) % 1
            radar_scope(c, 3, y + 1, h - 2, dots, self.index, phase)
            x = span + 7
        room = c.cols - x
        c.box(y, x, room, h, "card_edge")
        if not gpu:
            c.put(y, x + 2, shorten(f" {node.host} ", room - 4), "warn", True)
            c.put(y + h // 2, x + 3, shorten(self.notice(node), room - 6), "card_warn")
            return
        state, tone = radar_state(node, gpu, c.now, max_used)
        live = node.fresh_at(c.now)
        samples = radar_samples(node, gpu)
        values = [None] * (HISTORY_SIZE - len(samples)) + samples
        reading = values[-1 - self.offset]
        measured = [s for s in samples if s is not None]
        position = f"前 {self.offset} 次" if self.offset else ("最新" if live else "历史")
        tag = f" {position} {percent(reading)} "
        c.put(y, x + 2, shorten(f" {node.host}   GPU {gpu.index:02d}   {gpu.name} ", room - width(tag) - 7),
              server_accent(i), True)
        c.put(y, c.cols - width(tag) - 2, tag, "focus_aqua", True)
        side = 27 if h >= 9 and room >= 84 else 0
        chart_w, chart_h = room - 10 - side, h - 3
        color = "muted" if not live else "good" if state == "空闲" else "aqua"
        phase = c.sweep(node, (gpu.uuid, "util")) if live else None
        plot_trends(c, x + 7, y + 1, chart_w, chart_h, [(values, color, "silver_glint")], (0, 100), "chart_grid", phase)
        c.put(y + 1, x + 2, "100%", "card_muted")
        c.put(y + chart_h, x + 2, "  0%", "card_muted")
        if self.offset:
            cursor = round((HISTORY_SIZE - 1 - self.offset) * (2 * (chart_w - 1) - 1) / (HISTORY_SIZE - 1)) // 2
            point = plot_sample_y(reading, chart_h, 0, 100) // 4 if reading is not None else -1
            for k in range(chart_h):
                c.put(y + 1 + k, x + 7 + cursor, "●" if k == point else "┊",
                      "flash_focus" if k == point else "card_violet", True)
        if measured:
            stats = f"均值 {percent(sum(measured)/len(measured))}   峰值 {percent(max(measured))}"
        else:
            stats = "无负载读数"
        stats += f"   有效 {len(measured)}/{len(samples)}"
        c.put(y + h - 2, x + 3, shorten(stats, room - side - 5), "card_muted")
        if side:
            left = c.cols - side
            for k in range(1, h - 1):
                c.put(y + k, left - 1, "│", "card_edge")
            c.put(y + 1, left + 2, f"{state}  {'实时负载' if live else '数据不可用'}", "card_" + tone, True)
            if live and gpu.util is not None:
                n = paint_digits(c, y + 2, left + 2, str(round(min(gpu.util, 100))), "card_aqua")
                c.put(y + 4, left + 3 + n, "%", "card_aqua", True)
            else:
                c.put(y + 3, left + 2, "—", "card_muted")
            c.put(y + 5, left + 2, shorten("显存 " + (memory(gpu) if live else "—"), side - 4), "card_violet")
            owner = node.current.owner_summary(gpu.uuid) if live else ""
            if live and node.current.warning:
                owner = "进程缺测  " + owner
            c.put(y + 6, left + 2, shorten(owner or "—", side - 4), "card_muted")
            if live and h >= 11:
                c.meter(y + 7, left + 2, side - 5, gpu.memory_ratio, "card_violet", "card_edge")
                temp = "—" if gpu.temp is None else f"{gpu.temp:g}°C"
                power = "—" if gpu.power is None else f"{gpu.power:g}W"
                c.put(y + 8, left + 2, shorten(f"{temp}   {power}", side - 4), "card")
                if h >= 13:
                    c.put(y + 10, left + 2, f"CPU {percent(node.current.telemetry.cpu)}", "telemetry_cpu")
                    c.meter(y + 11, left + 2, side - 5, None if node.current.telemetry.cpu is None else
                            node.current.telemetry.cpu / 100, "telemetry_cpu", "card_edge")

    def waterfall(self, c, y, max_used):
        host_w = min(20, max(6, c.cols // 8))
        # Leave enough space for the complete waveform before adding metrics.
        track = host_w + 18
        extras = [("显存", 7, 74), ("温度", 7, 88), ("显存占用", 16, 106), ("进程归属", 22, 138)]
        fields = [(name, n) for name, n, threshold in extras if c.cols >= threshold]
        span = c.cols - track - sum(n for _, n in fields) - 1
        length = min(HISTORY_SIZE, span)
        first = max(0, min(HISTORY_SIZE - length, self.offset - length // 2))
        self.spans = {track + col: first + length - 1 - col * length // span for col in range(span)}
        cursor = next(x for x, value in self.spans.items() if value == self.offset)
        self.targets.clear()
        c.strip(y, "", "panel")
        c.put(y, 2, "节点", "card_muted")
        c.put(y, host_w + 3, "GPU  状态", "card_muted")
        c.put(y, track - 5, "负载", "card_muted")
        title = f"前{self.offset}次" if self.offset else (f"最近 {length} 次  →  最新" if span >= 18 else "最新")
        c.put(y, track, shorten(title, span), "card_aqua", True)
        x = track + span + 1
        for name, n in fields:
            c.put(y, x, name, "card_muted")
            x += n
        capacity = c.height - y - 2
        self.start = max(0, min(self.start, self.index, len(self.rows) - capacity))
        self.start = max(self.start, self.index - capacity + 1)
        for dy, (i, gpu) in enumerate(self.rows[self.start:self.start + capacity], 1):
            row, index = y + dy, self.start + dy - 1
            selected = index == self.index
            self.targets[row] = index
            node = self.nodes[i]
            if selected:
                c.strip(row, "", "focus")
            c.put(row, 0, "▶" if selected else "▎", server_accent(i), True)
            label = shorten(node.host, host_w) if width(node.host) <= host_w else "…" + tail_from(
                node.host, width(node.host) - host_w + 1)
            c.put(row, 2, label, server_accent(i), selected)
            if not gpu:
                c.put(row, host_w + 3, shorten(self.notice(node), c.cols - host_w - 4), "warn")
                continue
            state, tone = radar_state(node, gpu, c.now, max_used)
            live = node.fresh_at(c.now)
            samples = radar_samples(node, gpu)
            c.put(row, host_w + 3, f"{gpu.index:02d}", "focus_aqua" if selected else "normal", True)
            c.put(row, host_w + 8, state, tone, True)
            value = samples[-1 - self.offset] if self.offset < len(samples) and (live or self.offset) else None
            c.put(row, track - 5, percent(value).rjust(4), "focus" if selected else "normal", selected)
            start, run, color = track, "", None
            for col, offset in self.spans.items():
                glyph, ink = "·", "rule"
                if offset < len(samples):
                    v = samples[-1 - offset]
                    if v is None:
                        glyph, ink = "×", "muted"
                    else:
                        band = min(7, max(0, round(v * .07)))
                        glyph = "▁▂▃▄▅▆▇█"[band]
                        ink = RADAR_INK[band] if live else "ghost"
                if col == cursor and self.offset:
                    ink = "flash_focus"
                elif c.motion and not offset and node.pulsing(c.now) and ink not in ("muted", "rule"):
                    ink = "flash_base"
                if ink != color and run:
                    c.put(row, start, run, color, selected)
                    start, run = col, ""
                color, run = ink, run + glyph
            c.put(row, start, run, color, selected)
            x = track + span + 1
            values = {"显存": gpu_vram_percent(gpu), "温度": f"{gpu.temp:g}°" if gpu.temp is not None else "—",
                      "显存占用": memory(gpu), "进程归属": node.current.owner_summary(gpu.uuid) or "—"}
            for field, n in fields:
                c.put(row, x, shorten(values[field] if live else "—", n - 1),
                      temp_tone(gpu.temp) if field == "温度" and live else "violet" if live else "muted")
                x += n
        if not self.rows:
            c.put(y + 1, 1, "没有符合条件的 GPU", "warn")
        return capacity

    def preview(self, c, y, user):
        if not self.selected or c.height - y < 3:
            return
        i, gpu = self.selected
        node = self.nodes[i]
        if not gpu or not node.fresh_at(c.now):
            return
        procs = [p for p in node.current.processes if p.uuid == gpu.uuid and (not user or p.user == user)]
        procs.sort(key=lambda p: (p.user, -(p.memory or 0), p.pid))
        value = "进程数据不完整" if node.current.warning else f"{len(procs)} 个进程"
        c.strip(y, f"  {node.host}  /  GPU {gpu.index:02d}    {value}", "panel")
        for line, proc in enumerate(procs[:c.height - y - 2], y + 1):
            task, _ = task_command(proc.command)
            c.put(line, 2, f"{pad(proc.user, 16)}  {proc.pid:>7}   {process_size(proc.memory):>12}   {task}", "muted")

    def render(self, c, idle, user, max_used, dense):
        self.update(idle, user, max_used, c.now)
        filters = "  ".join(filter(None, ("仅空闲" if idle else "", f"用户 {user}" if user else "")))
        y = self.summary(c, max_used, filters)
        if not dense and self.rows and c.height >= 17 and c.cols >= 52:
            h = min(18, max(7, round(c.height * .42)), max(7, c.height - y - 3 - len(self.rows)))
            if c.height >= 25 and c.cols >= 100:
                h = max(10, h)
            self.focus(c, y, h, max_used)
            y += h
        capacity = self.waterfall(c, y, max_used)
        if not dense and c.cols >= 58:
            self.preview(c, y + 1 + len(self.rows), user)
        progress = f"{self.index + 1}/{len(self.rows)}" if self.rows else ""
        hint = "↑↓ 选卡  ←→ 回看  0 最新  Enter 进程  v 布局  i 空闲  w 返回  × 缺测  · 无样本"
        if c.cols < 74:
            hint = "↑↓卡 ←→历史 q返回  Enter 进程  0 最新"
        Dashboard.footer(c, hint, progress)
        return capacity


def paint_terrain(c, x, y, w, h, traces, selected, offset, angle):
    """Project a GPU-by-sample mesh onto a 2×4 subcell grid. Never span gaps."""
    n = len(traces)
    count = max(2, max(len(t) for t in traces))
    data = [[None] * (count - len(t)) + t for t in traces]
    width_px = (w - 2) * 2
    height_px = (h - 1) * 4
    dots = {}
    cursor = count - 1 - offset
    lean = .22 + .08 * math.sin(angle)
    tilt = .08 + .035 * math.cos(angle)
    lift = .16 + .51 / n
    sweep = c.now * .13 % 1 if c.motion else -1

    def point(i, j, load):
        t = j / (count - 1)
        depth = i / max(1, n - 1) if n > 1 else .5
        u = lean * (1 - depth) + t * (1 - lean)
        v = lift * (1 - load / 100) + (1 - tilt - lift) * depth + tilt * (1 - t)
        return round(2 + u * width_px), round(1 + v * height_px)

    def dot(u, v, shade, owner, weight):
        cell = u // 2, v // 4
        mask, tone, index, rank = dots.get(cell, (0, None, None, -1))
        # Keep the selected trace clean at every grid intersection.
        if rank > weight and rank >= 3:
            return
        if weight > rank and weight >= 3:
            mask = 0
        mask |= BRAILLE_MASKS[v % 4][u % 2]
        if weight >= rank:
            tone, index, rank = shade, owner, weight
        dots[cell] = mask, tone, index, rank

    def line(a, b, shade, owner, weight, stride=1):
        du, dv = b[0] - a[0], b[1] - a[1]
        steps = max(1, abs(du), abs(dv))
        for step in range(0, steps + 1, stride):
            u, v = a[0] + round(step * du / steps), a[1] + round(step * dv / steps)
            dot(u, v, shade, owner, weight)
            if weight >= 3:
                dot(u, v + 1, shade, owner, weight)

    for i in (0, n - 1):
        line(point(i, 0, 0), point(i, count - 1, 0), "city_bus", None, 0)
        for j in (0, count - 1):
            line(point(i, j, 0), point(i, j, 100), "city_bus", None, 0, 2)
    for j in (0, count - 1):
        line(point(0, j, 0), point(n - 1, j, 0), "city_bus", None, 0)
    for j in range(0, count, 3):
        line(point(0, j, 0), point(n - 1, j, 0), "city_wire", None, 0, 3)
    for i, values in enumerate(data):
        line(point(i, 0, 0), point(i, count - 1, 0), "city_wire", i, 0, 4)
        last = None
        for j, value in enumerate(values):
            if value is None:
                last = None
                continue
            p = point(i, j, value)
            hue = RADAR_INK[min(7, max(0, int(value * .08)))]
            if i and data[i - 1][j] is not None and (j % 2 == 0 or j == cursor):
                other = point(i - 1, j, data[i - 1][j])
                line(other, p, "blue" if j == cursor else "city_wire", i, 1, 2)
            if j == cursor:
                line(point(i, j, 0), p, "aqua" if i == selected else "blue", i, 2, 2)
            elif j % 3 == 0:
                line(point(i, j, 0), p, "city_grid", i, 1, 3)
            glow = abs(j / (count - 1) - sweep) < .035
            ink = "city_ray" if i == selected else "aqua" if glow else hue
            line(last or p, p, ink, i, 5 if i == selected else 4 if glow else 3)
            last = p
    hits = {}
    for (col, row), (mask, tone, index, _) in dots.items():
        c.put(y + row, x + col, chr(0x2800 + mask), tone)
        if index is not None:
            hits[x + col, y + row] = index
    if cursor >= 0 and data[selected][cursor] is not None:
        value = data[selected][cursor]
        u, v = point(selected, cursor, value)
        col, row = x + u // 2, y + v // 4
        c.put(row, col, "◉", "city_target", True)
        hits[col, row] = selected
        tag = f" {percent(value)} "
        col = min(x + w - len(tag), max(x, col - len(tag) // 2))
        row += 1 if row == y else -1
        c.put(row, col, tag, "chip_aqua", True)
        for pos in range(col, col + len(tag)):
            hits[pos, row] = selected
    return hits


class CityView:
    METRICS = (("util", "负载"), ("memory", "显存"), ("temp", "温度"))
    PAGE = 12

    def __init__(self, nodes):
        self.nodes = nodes
        self.rows = []
        self.hits = {}
        self.index = self.mode = self.offset = 0
        self.terrain = False
        self.angle = .43
        self.spinning = True
        self.last = None

    @property
    def selected(self):
        return self.rows[self.index] if self.rows else None

    def update(self, idle, user, max_used, now, host=None):
        keep = self.selected
        self.rows = [(i, g) for i, node in enumerate(self.nodes) if node.fresh_at(now)
                     for g in sorted(matching_gpus(node, idle, user, max_used), key=lambda g: g.index)]
        self.move(0)
        for j, (i, gpu) in enumerate(self.rows):
            if ((host is not None and i == host) or
                    (host is None and keep and keep[0] == i and keep[1].uuid == gpu.uuid)):
                self.index = j
                break

    def move(self, step):
        self.index = max(0, min(len(self.rows) - 1, self.index + step))

    def rotate(self, delta):
        self.angle = (self.angle + delta) % math.tau
        self.spinning = False

    def seek(self, delta):
        self.offset = max(0, min(HISTORY_SIZE - 1, self.offset + delta))

    def sample(self, node, gpu):
        values = radar_samples(node, gpu)
        return values[-self.offset - 1] if len(values) > self.offset else None

    @property
    def stamp(self):
        return f"前 {self.offset} 次" if self.offset else "最新"

    def compare_samples(self, c, y, x, w, height):
        """Show the same sample offset for the visible traces, ordered back to front."""
        page = self.index // self.PAGE * self.PAGE
        end = min(page + self.PAGE, len(self.rows))
        visible = min(height, end - page)
        top = max(page, min(end - visible, self.index - visible // 2))
        c.put(y, x, "节点", "card_muted")
        host_w = min(13, w - 15)
        c.put(y, x + host_w, "GPU", "card_muted")
        c.put(y, x + w - width(self.stamp), self.stamp, "card_muted")
        for line in range(visible):
            pos = top + line
            host, gpu = self.rows[pos]
            node = self.nodes[host]
            value = self.sample(node, gpu)
            active = self.index == pos
            ink = "focus_aqua" if active else "card"
            row = y + 1 + line
            if active:
                c.band(row, x, w, "", "focus")
            first = line == 0 or self.rows[pos - 1][0] != host
            caption = shorten(node.host, host_w - 2) if first or active else "  │"
            c.put(row, x, ("▸" if active else " ") + caption, ink if first or active else "card_edge", active)
            c.put(row, x + host_w, f"{gpu.index:02d}", ink, True)
            size = w - host_w - 9
            if value is not None:
                filled = round(size * value / 100)
                c.put(row, x + host_w + 4, "▰" * filled,
                      "focus_aqua" if active else "rail_aqua" if value < 70 else "rail_violet")
            c.put(row, x + w - 4, percent(value).rjust(4), ink, active)
            for col in range(x, x + w):
                self.hits[col, row] = pos
        return y + visible + 2


    def sidebar(self, c, x, w, node, gpu, idle):
        h = c.height
        tone = "good" if idle else "aqua"
        c.box(2, x, w, h - 4, "card_edge")
        left, room = x + 2, w - 4
        device = f"  /  GPU {gpu.index:02d}"
        caption = shorten(node.host, max(1, room - width(device) - 1))
        c.band(3, left, room, f" {caption}{device}", "tag_" + tone, True)
        c.put(4, left + 1, shorten(gpu.name, room - 6), "card_muted")
        if idle:
            c.put(4, left + room - 4, "空闲", "card_good", True)
        y = 6
        if h >= 27:
            metric, label = self.METRICS[self.mode]
            value, unit, ink = {
                "util": (gpu.util, "%", "card_aqua"),
                "memory": (None if gpu.memory_ratio is None else 100*gpu.memory_ratio, "%", "card_violet"),
                "temp": (gpu.temp, "°C", "card_warn"),
            }[metric]
            if self.terrain:
                value, unit, ink, label = self.sample(node, gpu), "%", "card_aqua", self.stamp
            caption = "—" if value is None else f"{value:.0f}"
            if len(caption) <= 4 and caption.isdigit():
                digits = paint_digits(c, y, left, caption, ink)
                c.put(y + 2, left + digits + 1, unit, ink, True)
            else:
                c.put(y + 1, left, caption, ink, True)
            c.put(y, left + room - width(label), label, "card_muted")
            y += 4
        history = node.history.get(gpu.uuid, ())
        if self.terrain and h >= 29:
            y = self.compare_samples(c, y, left, room, h - 25)
        elif h >= 31:
            height = min(8, h - 26)
            c.put(y, left, "负载曲线", "card_muted")
            last = f"{len(history)} 次采样"
            c.put(y, left + room - width(last), last, "card_muted")
            paint_scope(c, left, y + 1, room, height, history)
            y += height + 2
        watts = "—" if gpu.power is None else f"{gpu.power:.0f}W"
        if gpu.limit:
            watts += f" / {gpu.limit:.0f}W"
        readings = (
            ("当前负载", percent(gpu.util), None if gpu.util is None else gpu.util/100, "card_aqua"),
            ("显存", f"{gpu_vram_percent(gpu)}  {memory(gpu)}", gpu.memory_ratio, "card_violet"),
            ("温度", "—" if gpu.temp is None else f"{gpu.temp:.0f}°C",
             None if gpu.temp is None else gpu.temp/100, "card_bad" if (gpu.temp or 0) >= 80 else "card_warn"),
            ("功率", watts, gpu.power/gpu.limit if gpu.limit and gpu.power is not None else None, "telemetry_cpu"),
        )
        for label, value, ratio, ink in readings:
            c.put(y, left, label, "card_muted")
            value = shorten(value, room - 5)
            c.put(y, left + room - width(value), value, ink, True)
            if ratio is not None:
                c.meter(y + 1, left, room, ratio, ink, "card_edge")
            y += 2
        owners = node.current.owners.get(gpu.uuid, {})
        if h - y >= 8:
            c.put(y, left, "─" * room, "card_edge")
            y += 1
        if y < h - 4:
            label = "进程数据不完整" if node.current.warning else "显存归属" if owners else "无计算进程"
            c.put(y, left, label, "card_muted")
            for name, size in sorted(owners.items(), key=lambda item: -(item[1] or 0)):
                y += 1
                if y >= h - 3:
                    break
                amount = "—" if size is None else f"{size/1024:.1f} GiB"
                c.put(y, left, shorten(name, room - width(amount) - 1), "card", True)
                c.put(y, left + room - width(amount), amount, "card_violet", True)
            if gpu.memory_ratio is not None and y + 2 < h - 3:
                c.put(h - 4, left, "可用显存", "card_muted")
                free = f"{gpu.available_mib / 1024:.1f} GiB"
                c.put(h - 4, left + room - width(free), free, "card_good", True)

    def render(self, c, idle, user, max_used, dense):
        self.hits.clear()
        self.update(idle, user, max_used, c.now)
        if self.last is not None and c.motion and self.spinning:
            self.angle = (self.angle + min(.25, max(0, c.now - self.last)) * .135) % math.tau
        self.last = c.now
        metric, label = self.METRICS[self.mode]
        partial = any(not n.fresh_at(c.now) or n.current.gpu_warning for n in self.nodes)
        filt = "  ".join(filter(None, ("仅空闲" if idle else "", f"用户 {user}" if user else "",
                                        "部分节点或卡缺测" if partial else "")))
        if filt:
            c.put(1, 2, shorten(filt, c.cols - 4), "warn")
        if not self.rows:
            c.put(3, 2, "没有符合条件的在线 GPU", "warn")
            Dashboard.footer(c, "i 空闲  u 用户  r 刷新  q 返回")
            return 1

        host, gpu = self.selected
        node = self.nodes[host]
        title = f"{shorten(node.host, min(26, c.cols - 16))}  GPU {gpu.index:02d}"
        desc = f"{title}    负载 {percent(gpu.util)}    显存 {memory(gpu)}"
        if gpu.temp is not None:
            desc += f"    {gpu.temp:.0f}°C"
        if self.terrain:
            desc = f"{title}    {self.stamp}  {percent(self.sample(node, gpu))}    当前负载 {percent(gpu.util)}"
        show = not dense and c.cols >= 56 and c.height >= 19
        page = self.PAGE if show else c.height - 5
        start = self.index // page * page
        rows = self.rows[start:start+page]
        if show:
            side = min(40, c.cols//4) if c.cols >= 116 and c.height >= 21 else (
                29 if c.cols >= 92 and c.height >= 21 else 0)
            cards = [(self.nodes[i].host, g, g.idle(max_used)) for i, g in rows]
            if self.terrain:
                traces = [radar_samples(self.nodes[i], g) for i, g in rows]
                hits = paint_terrain(c, 1, 2, c.cols - side - 3, c.height - 5, traces,
                                     self.index - start, self.offset, self.angle)
            else:
                hits = paint_city(c, 1, 2, c.cols - side - 3, c.height - 5,
                                  cards, self.index - start, self.angle, metric)
            self.hits = {pos: start + i for pos, i in hits.items()}
            if side:
                self.sidebar(c, c.cols - side - 1, side, node, gpu, gpu.idle(max_used))
                if self.terrain:
                    c.put(c.height - 2, 2, "低", "muted")
                    for i, color in enumerate(RADAR_INK):
                        c.put(c.height - 2, 5 + i*2, "▁▂▃▄▅▆▇█"[i] * 2, color, True)
                    c.put(c.height - 2, 22, "高   ·   白线为选中卡", "muted")
                else:
                    x = 2
                    for text, ink in (("▰ 空闲", "good"), ("▰ 低显存", "aqua"), ("▰ 高显存", "violet"),
                                      ("▰ ≥80°C", "warn")):
                        c.put(c.height - 2, x, text, ink, True)
                        x += width(text) + 3
            else:
                c.put(c.height - 2, 1, shorten(desc, c.cols - 2), "aqua", True)
        else:
            c.put(2, 1, " GPU · " + (self.stamp if self.terrain else label), "muted")
            for i, (host, card) in enumerate(rows):
                y = 3 + i
                selected = i + start == self.index
                value = (percent(card.util), gpu_vram_percent(card),
                         "—" if card.temp is None else f"{card.temp:.0f}°C")[self.mode]
                if self.terrain:
                    value = percent(self.sample(self.nodes[host], card))
                caption = shorten(self.nodes[host].host, min(c.cols - 17, 24))
                c.strip(y, f" {caption}  GPU {card.index:02d} {value}",
                        "chip_aqua" if selected else "good" if card.idle(max_used) else "panel")
                for x in range(c.cols):
                    self.hits[x, y] = i + start
            c.put(c.height - 2, 1, shorten(desc, c.cols - 2), "aqua")
        progress = f"{self.index + 1}/{len(self.rows)}"
        modes = "t 机房  ←→ 回看" if self.terrain else "t 地形  Tab 塔高"
        Dashboard.footer(c, f"↑↓ 选卡  {modes}  [] 旋转  空格 定格  Enter 进程  i 空闲  v 布局  0 复位  q 返回", progress)
        return page


class Dashboard:
    TOUR_CUTS = (0, 4, 9, 12, 16, 20, 24, 28, 32)

    def __init__(self, monitor, args):
        self.monitor = monitor
        self.nodes = monitor.nodes
        self.demo = args.demo
        self.mouse = not args.no_mouse
        self.color_enabled = args.color
        self.motion = getattr(args, "motion", True)
        self.dense = args.table
        self.idle = args.idle
        self.user = args.user or ""
        self.max_used = args.max_used
        self.selected = 0
        self.before_users = "overview"
        pie = getattr(args, "pie", False)
        self.view = "users" if pie or getattr(args, "users", False) else "overview"
        self.city = CityView(self.nodes)
        self.card_origin = "radar"
        self.tour_start = time.monotonic() if getattr(args, "tour", False) else None
        self.tour_step = -1
        if getattr(args, "city", False):
            self.view = "city"
        self.radar = RadarView(self.nodes)
        self.card_query = None
        if getattr(args, "radar", False):
            self.view = "radar"
        self.users = UsersView(self.user, UserTrends(getattr(monitor, "interval", 5)))
        self.users.pie = pie
        self.scroll = 0
        self.process = ProcessView()
        self.detail_cards = None
        self.full_gpu_cards = False
        self.gpu_scroll = 0
        self.gpu_stride = 1
        self.gpu_focus = False
        self.edit = None
        self.edit_search = False
        self.help_open = False
        self.focus_into_view = True
        self.host_rows = {}
        self.tabs = []
        self.navigation = []
        self.last_click = None
        self.page_size = 1
        self.cluster_history = deque(maxlen=HISTORY_SIZE)
        self.history_due = 0
        self.chart_source_at = 0
        self.chart_echo_at = -math.inf
        self.header_location = None
        self.nav_at = -math.inf
        if self.demo:
            now = time.monotonic()
            for step in range(HISTORY_SIZE, 0, -1):
                samples = [(node.host, demo_snapshot(node.host, i, now - step) if node.live else None)
                           for i, node in enumerate(self.nodes)]
                self.users.history.record(samples, UserUsage(samples, idle=self.idle, max_used=self.max_used),
                                          now - (step - 1) * self.monitor.interval, ("", self.idle, self.max_used))
            histories = [list(samples) for node in self.nodes if node.live for samples in node.history.values()]
            for point in zip(*histories):
                known = [value for value in point if value is not None]
                self.cluster_history.append(sum(known) / len(known) if known else None)
            self.history_due = time.monotonic() + self.monitor.interval

    @property
    def node_index(self):
        if self.view == "users" and self.process.inspected:
            return self.users.inspector_host
        return self.selected

    @property
    def node(self):
        return self.nodes[self.node_index]

    def overview(self):
        groups = []
        for i, node in enumerate(self.nodes):
            gpus = matching_gpus(node, self.idle, self.user, self.max_used)
            if gpus or not (self.user or self.idle) or (not node.error and not node.current):
                groups.append((i, gpus))
        return groups

    def select(self, index):
        if index != self.selected:
            self.selected = index
            self.process.reset_selection()
            self.gpu_scroll = 0
        self.focus_into_view = True

    def show_detail(self):
        if self.view == "overview" and self.selected in {idx for idx, _ in self.overview()}:
            self.view = "detail"
            self.gpu_focus = False
            self.detail_cards = None
            self.process.reset_selection()
            self.gpu_scroll = 0

    def restore_query(self):
        if self.card_query is not None:
            self.process.query = self.card_query
            self.card_query = None
            self.process.reset_selection()

    def toggle_city(self):
        if self.view == "city":
            if self.city.selected:
                self.select(self.city.selected[0])
            self.view = "overview"
        else:
            returning = self.card_query is not None and self.card_origin == "city"
            self.restore_query()
            self.city.update(self.idle, self.user, self.max_used, time.monotonic(),
                             None if returning else self.selected)
            self.city.last = None
            self.view = "city"
        self.last_click = None
        self.focus_into_view = True

    def city_key(self, key):
        if key in ("q", "Q", "\x1b", "\x08", "\x7f", curses.KEY_BACKSPACE):
            self.toggle_city()
        elif key in ("t", "T"):
            self.city.terrain = not self.city.terrain
            self.city.offset = 0
        elif self.city.terrain and key in (curses.KEY_LEFT, "h", curses.KEY_RIGHT, "l"):
            self.city.seek(1 if key in (curses.KEY_LEFT, "h") else -1)
        elif key in (curses.KEY_UP, "k", curses.KEY_LEFT, "h"):
            self.city.move(-1)
        elif key in (curses.KEY_DOWN, "j", curses.KEY_RIGHT, "l"):
            self.city.move(1)
        elif key in (curses.KEY_HOME, "g"):
            self.city.move(-10**9)
        elif key in (curses.KEY_END, "G"):
            self.city.move(10**9)
        elif key in ("[", "]"):
            self.city.rotate(.20 if key == "]" else -.20)
        elif key == " ":
            self.city.spinning = not self.city.spinning
        elif key in ("\t", curses.KEY_BTAB):
            self.city.terrain = False
            self.city.mode = (self.city.mode + (1 if key == "\t" else -1)) % len(self.city.METRICS)
        elif key == "0":
            self.city.offset = 0
            self.city.spinning = True
            self.city.angle = .43
        elif key in ("\n", "\r", "d", "D", curses.KEY_ENTER):
            self.open_card()

    def advance_tour(self, now):
        if self.tour_start is None:
            return False
        elapsed = (now - self.tour_start) % self.TOUR_CUTS[-1]
        step = bisect_right(self.TOUR_CUTS, elapsed) - 1
        if step == 3:
            self.city.offset = int((self.TOUR_CUTS[4] - elapsed) * 6) if self.motion else 0
        if step == self.tour_step:
            return False
        self.tour_step = step
        self.view = ("overview", "city", "city", "city", "detail", "users", "users", "radar")[step]
        self.users.pie = step == 6
        self.city.terrain = step == 3
        self.users.motion_at = now
        self.city.mode = int(step == 2)
        if step == 1:
            self.city.offset = 0
            self.city.last = None
            self.city.angle = .43
        self.focus_into_view = True
        return True

    def open_card(self):
        selected = self.city.selected if self.view == "city" else self.radar.selected
        if not selected:
            return
        self.card_origin = self.view
        host, gpu = selected
        self.select(host)
        self.card_query = self.process.query
        self.process.query = f"gpu:{gpu.index}" if gpu else ""
        self.process.reset_selection()
        self.gpu_focus = False
        self.detail_cards = False
        self.gpu_scroll = 0
        self.view = "detail"
        self.last_click = None

    def toggle_radar(self):
        if self.view == "radar":
            self.view = "overview"
            self.focus_into_view = True
            if self.radar.selected:
                self.select(self.radar.selected[0])
        else:
            returning = self.card_query is not None and self.card_origin == "radar"
            self.restore_query()
            if not returning and self.view != "users":
                self.radar.update(self.idle, self.user, self.max_used, time.monotonic(), self.selected)
            self.view = "radar"
        self.last_click = None

    def mouse_event(self, report):
        code, x, y = report
        x, y = x - 1, y - 1
        button = code & ~28
        if button == 0 and y == 0:
            for start, end, page in self.navigation:
                if start <= x < end:
                    self.go_to(page)
                    break
            return
        if self.view == "city":
            if button in (64, 65, 66, 67):
                self.city.move(-1 if button in (64, 66) else 1)
            elif button == 0:
                pos = self.city.hits.get((x, y))
                if pos is not None and pos < len(self.city.rows):
                    self.city.index = pos
                    host, gpu = self.city.selected
                    token = ("city", host, gpu.uuid)
                    now = time.monotonic()
                    if self.last_click and self.last_click[0] == token and now - self.last_click[1] < .35:
                        self.open_card()
                    else:
                        self.last_click = token, now
            return
        if self.view == "radar":
            if button in (64, 65, 66, 67):
                step = -1 if button in (64, 66) else 1
                if button >= 66 or code & 4:
                    self.radar.seek(-step)
                else:
                    self.radar.move(step)
            elif button == 0:
                token = self.radar.click(x, y)
                now = time.monotonic()
                if token and self.last_click and self.last_click[0] == token and now - self.last_click[1] < .35:
                    self.open_card()
                else:
                    self.last_click = (token, now) if token else None
            return
        if self.view == "users":
            if button in (64, 65, 66, 67):
                step = -1 if button in (64, 66) else 1
                if button >= 66 or code & 4 or x < self.users.split or y < self.users.row_y - 1:
                    self.users.cycle(step)
                else:
                    self.users.move(3 * step)
            elif button == 0:
                token = self.users.click(x, y)
                now = time.monotonic()
                if token and self.last_click and self.last_click[0] == token and now - self.last_click[1] < .35:
                    self.users.open(self.process, self.nodes)
                    self.last_click = None
                else:
                    self.last_click = (token, now) if token else None
            return
        if button in (64, 65, 66, 67):
            step = -1 if button in (64, 66) else 1
            if code & 4 or button in (66, 67):
                if self.view == "detail" and not self.gpu_focus and not self.process.inspected:
                    self.process.horizontal = max(0, self.process.horizontal + 6 * step)
            else:
                self.move_scroll(3 * step)
        elif button == 0 and self.view == "overview":
            index = self.host_rows.get(y)
            if index is not None:
                now = time.monotonic()
                self.select(index)
                if self.last_click and self.last_click[0] == index and now - self.last_click[1] < .35:
                    self.show_detail()
                    self.last_click = None
                else:
                    self.last_click = index, now
        elif button == 0 and self.view == "detail":
            if y == 3:
                for left, right, index in self.tabs:
                    if left <= x < right:
                        self.select(index)
                        break
            elif x < self.process.list_width and y in self.process.clicked_rows:
                self.process.index = self.process.clicked_rows[y]
                token = (self.selected, process_identity(self.process.selected))
                now = time.monotonic()
                if self.last_click and self.last_click[0] == token and now - self.last_click[1] < .35:
                    self.process.open()
                    self.last_click = None
                else:
                    self.last_click = token, now

    def move_scroll(self, delta):
        if self.view == "overview":
            self.scroll = max(0, self.scroll + delta)
        elif self.process.inspected:
            self.process.inspect_scroll = max(0, self.process.inspect_scroll + delta)
        elif self.view == "users":
            self.users.move(delta)
        elif self.view == "city":
            self.city.move(delta)
        elif self.view == "radar":
            self.radar.move(delta)
        elif self.gpu_focus:
            self.gpu_scroll = max(0, self.gpu_scroll + delta * self.gpu_stride)
        else:
            self.process.move(delta)

    def handle(self, key):
        if key == curses.KEY_RESIZE:
            self.focus_into_view = True
            return True
        if self.tour_start is not None:
            self.tour_start = None
            if key in ("q", "Q", "\x1b"):
                return False
        if key == "\x03":
            return False
        if self.edit is not None:
            if key in ("\n", "\r", curses.KEY_ENTER):
                if self.view == "users":
                    if self.edit_search:
                        self.users.query = self.edit.strip()
                    else:
                        self.users.choose(self.edit.strip())
                elif self.edit_search:
                    self.process.query = self.edit.strip()
                else:
                    self.user = self.edit.strip()
                    self.scroll = 0
                    self.focus_into_view = True
                self.edit = None
                if self.view != "users":
                    self.process.horizontal = 0
            elif key == "\x1b":
                self.edit = None
            elif key in ("\x08", "\x7f", curses.KEY_BACKSPACE):
                self.edit = self.edit[:-1]
            elif key == "\x15":
                self.edit = ""
            elif isinstance(key, str) and len(self.edit) < (256 if self.edit_search else 64) and key.isprintable():
                self.edit += key
            return True
        if self.help_open:
            if key in ("\x1b", "q", "?", curses.KEY_F1):
                self.help_open = False
            return True
        if self.process.inspected:
            self.handle_inspector(key)
            return True
        if self.view == "users":
            self.users.update(self.nodes, time.monotonic(), self.idle, self.max_used)
        if self.view == "radar":
            self.radar.update(self.idle, self.user, self.max_used, time.monotonic())
        elif self.view == "city" and not isinstance(key, tuple):
            self.city.update(self.idle, self.user, self.max_used, time.monotonic())
        if isinstance(key, tuple):
            self.mouse_event(key)
            return True
        if key in ("?", curses.KEY_F1):
            self.help_open = True
        elif key in ("z", "Z"):
            self.toggle_city()
        elif key in ("m", "M"):
            self.motion = not self.motion
        elif self.view == "city" and key == " ":
            self.city_key(key)
        elif key in ("w", "W"):
            self.toggle_radar()
        elif key in ("r", "R"):
            self.monitor.refresh()
        elif key in ("v", "V"):
            self.dense = not self.dense
            self.scroll = self.gpu_scroll = 0
            self.focus_into_view = True
        elif key in ("u", "U"):
            self.edit_search = False
            self.edit = self.users.name if self.view == "users" else self.user
        elif key in ("i", "I"):
            self.idle = not self.idle
            self.scroll = 0
            self.focus_into_view = True
        elif key in (curses.KEY_NPAGE, "f", " "):
            self.move_scroll(self.page_size)
        elif key in (curses.KEY_PPAGE, "b"):
            self.move_scroll(-self.page_size)
        elif (key in ("a", "A") and self.view != "users") or (key == "p" and self.view in ("overview", "radar", "city")):
            self.go_to("pie" if key == "p" else "users")
        elif self.view == "city":
            self.city_key(key)
        elif self.view == "users":
            if key in ("a", "A", "q", "Q", "\x1b", "\x08", "\x7f", curses.KEY_BACKSPACE):
                self.view = self.before_users
                self.last_click = None
            elif key in (curses.KEY_LEFT, curses.KEY_BTAB, "h"):
                self.users.cycle(-1)
            elif key in (curses.KEY_RIGHT, "\t", "l"):
                self.users.cycle(1)
            elif key in (curses.KEY_UP, "k"):
                self.users.move(-1)
            elif key in (curses.KEY_DOWN, "j"):
                self.users.move(1)
            elif key in (curses.KEY_HOME, "g"):
                self.users.move(-10**9)
            elif key in (curses.KEY_END, "G"):
                self.users.move(10**9)
            elif key == "0":
                self.users.choose("")
            elif key in ("p", "P"):
                self.users.pie = not self.users.pie
                self.users.expanded = False
                self.users.motion_at = time.monotonic()
            elif key in ("t", "T"):
                self.users.pie = False
                self.users.expanded = not self.users.expanded
                self.users.motion_at = time.monotonic()
            elif isinstance(key, str) and len(key) == 1 and key in DIGIT_KEYS:
                rank = int(key)
                if rank <= len(self.users.usage.leaders):
                    self.users.choose(self.users.usage.leaders[rank - 1])
                    self.users.motion_at = time.monotonic()
            elif key == "/":
                self.edit_search = True
                self.edit = self.users.query
            elif key in ("\n", "\r", curses.KEY_ENTER):
                self.users.open(self.process, self.nodes)
        elif self.view == "radar":
            if key in ("q", "Q", "\x1b", "\x08", "\x7f", curses.KEY_BACKSPACE):
                self.toggle_radar()
            elif key in (curses.KEY_UP, "k"):
                self.radar.move(-1)
            elif key in (curses.KEY_DOWN, "j"):
                self.radar.move(1)
            elif key in (curses.KEY_LEFT, "h"):
                self.radar.seek(1)
            elif key in (curses.KEY_RIGHT, "l"):
                self.radar.seek(-1)
            elif key in (curses.KEY_HOME, "g"):
                self.radar.move(-10**9)
            elif key in (curses.KEY_END, "G"):
                self.radar.move(10**9)
            elif key == "0":
                self.radar.offset = 0
            elif key in ("\n", "\r", "d", "D", curses.KEY_ENTER):
                self.open_card()
        elif self.view == "overview":
            if key in ("q", "Q"):
                return False
            if key in ("\n", "\r", "d", "D", curses.KEY_ENTER):
                self.show_detail()
            groups = [idx for idx, _ in self.overview()]
            if groups:
                position = groups.index(self.selected) if self.selected in groups else 0
                if key in (curses.KEY_UP, curses.KEY_LEFT, "k", "h", "K", "H"):
                    self.select(groups[max(0, position - 1)])
                elif key in (curses.KEY_DOWN, curses.KEY_RIGHT, "j", "l", "J", "L"):
                    self.select(groups[min(len(groups) - 1, position + 1)])
                elif key in (curses.KEY_HOME, "g"):
                    self.select(groups[0])
                elif key in (curses.KEY_END, "G"):
                    self.select(groups[-1])
                elif isinstance(key, str) and len(key) == 1 and key in DIGIT_KEYS:
                    index = int(key) - 1
                    if index in groups:
                        self.select(index)
        else:
            if key in ("q", "Q", "\x1b", "\x08", "\x7f", curses.KEY_BACKSPACE):
                if self.card_query is not None:
                    if self.card_origin == "city":
                        self.toggle_city()
                    else:
                        self.toggle_radar()
                else:
                    self.view = "overview"
                    self.focus_into_view = True
            elif key in (curses.KEY_LEFT, curses.KEY_BTAB):
                self.select((self.selected - 1) % len(self.nodes))
            elif key in (curses.KEY_RIGHT, "\t"):
                self.select((self.selected + 1) % len(self.nodes))
            elif isinstance(key, str) and len(key) == 1 and key in DIGIT_KEYS:
                index = int(key) - 1
                if index < len(self.nodes):
                    self.select(index)
            elif key in (curses.KEY_UP, "k", "K"):
                self.move_scroll(-1)
            elif key in (curses.KEY_DOWN, "j", "J"):
                self.move_scroll(1)
            elif key == curses.KEY_HOME:
                self.move_scroll(-10**9)
            elif key in (curses.KEY_END, "G"):
                self.move_scroll(10**9)
            elif key in ("h", "H", "<", ",", "["):
                self.process.horizontal = max(0, self.process.horizontal - 6)
            elif key in ("l", "L", ">", ".", "]"):
                self.process.horizontal += 6
            elif key == "0":
                self.process.horizontal = 0
            elif key in ("c", "C"):
                self.process.full = not self.process.full
                self.process.horizontal = 0
            elif key in ("s", "S"):
                self.process.sort = (self.process.sort + 1) % len(PROCESS_SORTS)
            elif key == "g":
                self.gpu_focus = not self.gpu_focus
            elif key == "p":
                if self.gpu_focus:
                    self.gpu_focus = False
                else:
                    self.detail_cards = not self.full_gpu_cards
            elif key == "/" and not self.gpu_focus:
                self.edit_search = True
                self.edit = self.process.query
            elif key in ("\n", "\r", curses.KEY_ENTER) and not self.gpu_focus:
                self.process.update(self.node.current, self.user, self.process.query)
                self.process.open()
        return True

    def handle_inspector(self, key):
        if key in ("q", "Q", "\x1b", "\x08", "\x7f", curses.KEY_BACKSPACE, "\n", "\r", curses.KEY_ENTER):
            self.process.inspected = None
        elif key in (curses.KEY_UP, "k"):
            self.move_scroll(-1)
        elif key in (curses.KEY_DOWN, "j"):
            self.move_scroll(1)
        elif key in (curses.KEY_PPAGE, "b"):
            self.move_scroll(-self.page_size)
        elif key in (curses.KEY_NPAGE, "f", " "):
            self.move_scroll(self.page_size)
        elif key == curses.KEY_HOME:
            self.move_scroll(-10**9)
        elif key in (curses.KEY_END, "G"):
            self.move_scroll(10**9)
        elif isinstance(key, tuple) and (key[0] & ~28) in (64, 65):
            self.move_scroll(-3 if (key[0] & ~28) == 64 else 3)

    def render(self, canvas):
        canvas.screen.erase()
        self.host_rows.clear()
        self.tabs.clear()
        self.navigation.clear()
        self.process.clicked_rows.clear()
        if canvas.cols < 30 or canvas.height < 8:
            canvas.put(0, 0, "gputop · 请放大窗口", "warn")
            canvas.screen.refresh()
            return

        now = canvas.now
        groups = self.overview() if self.view == "overview" else []
        if groups:
            visible = [idx for idx, _ in groups]
            if self.selected not in visible:
                self.select(min(visible, key=lambda idx: abs(idx - self.selected)))
        proc = self.process.inspected
        location = self.node_index, self.view, self.gpu_focus, proc.pid if proc else None
        if canvas.motion and self.header_location is not None and location != self.header_location:
            self.nav_at = now
        self.header_location = location
        if self.process.inspected:
            self.page_size, progress = self.process.render_inspector(canvas, self.node)
            self.footer(canvas, "Esc 返回  ↑↓ 滚动  PgUp/PgDn 翻页", progress)
        elif self.view == "city":
            self.page_size = self.city.render(canvas, self.idle, self.user, self.max_used, self.dense)
        elif self.view == "users":
            self.page_size = self.users.render(canvas, self.nodes, self.idle, self.max_used, self.dense, self.demo)
        elif self.view == "radar":
            self.page_size = self.radar.render(canvas, self.idle, self.user, self.max_used, self.dense)
        elif self.view == "overview":
            self.render_overview(canvas, now, groups)
        else:
            self.render_detail(canvas, now)
        # The view has now synchronized its selection and counts with the sample.
        self.render_header(canvas, now)
        if self.tour_start is not None:
            self.render_tour(canvas, now)
        if self.help_open:
            self.render_help(canvas)
        if self.edit is not None:
            input_text = tail_from(self.edit, max(0, width(self.edit) - max(1, canvas.cols - 30)))
            label = "搜索" if self.edit_search else "用户"
            hint = "Enter 确认  Esc 取消"
            if self.edit_search and not self.edit and canvas.cols >= 76:
                fields = "任务、用户、PID、host:主机 或 gpu:0" if self.view == "users" else "任务、用户、PID 或 gpu:0"
                hint = fields + "  ·  " + hint
            canvas.strip(canvas.height - 1, f"  {label} > {input_text}▏  {hint}", "focus")
        canvas.screen.refresh()

    def go_to(self, page):
        """Handle top-level navigation without leaking a temporary GPU filter."""
        if page == self.view and page != "users":
            if page == "city" and self.city.terrain:
                self.city_key("t")
            return
        if page == "overview":
            if self.view in ("city", "radar"):
                source = self.city if self.view == "city" else self.radar
                if source.selected:
                    self.select(source.selected[0])
            self.restore_query()
            self.view = "overview"
            self.focus_into_view = True
        elif page == "city":
            self.toggle_city()
        elif page == "radar":
            self.toggle_radar()
        elif page in ("users", "pie"):
            if self.view != "users":
                self.before_users = self.view
                self.users = UsersView(self.user, self.users.history)
                self.view = "users"
            self.users.pie = page == "pie"
            self.users.expanded = False
            self.users.motion_at = time.monotonic()
        self.last_click = None

    def render_header(self, c, now):
        proc = self.process.inspected
        page = "pie" if self.view == "users" and self.users.pie else self.view
        terrain = page == "city" and self.city.terrain
        c.strip(0, "", "brand")
        c.put(0, 1, "▂▄", "brand_aqua", True)
        c.put(0, 3, "▆  gputop", "brand", True)

        items = (("overview", "集群总览"), ("city", "负载地形" if terrain else "立体机房"),
                 ("radar", "集群雷达"), ("users", "显存排行榜"), ("pie", "显存分布"))
        title = dict(items).get(page, "节点详情")
        wide = c.cols >= 116 and not proc
        x = 15
        if proc:
            title = f"进程详情  /  PID {proc.pid}"
        if wide:
            for key, label in items:
                w = width(label) + 4
                c.band(0, x, w, f"  {label}", "nav_active" if key == page else "brand_muted", key == page)
                self.navigation.append((x, x + w, key))
                x += w + 1
        else:
            c.put(0, x, clip(title, c.cols - x - 1), "brand_aqua", True)
            x += width(title) + 2

        suffix = "DEMO" if self.demo else time.strftime("%H:%M:%S")
        end = c.cols - 1
        if end - x >= len(suffix) + 3:
            end -= len(suffix)
            c.put(0, end, suffix, "brand_muted")
            end -= 3
        if end <= x:
            return
        if proc or page in ("detail", "overview"):
            node = self.node
            state, _ = node.status
            stamp = f"{age(now - node.successful_at)}前" if node.fresh_at(now) else state
            pulse = c.motion and node.pulsing(now)
            tone = "card_" + node.status[1]
            status = f"{'◉' if pulse else server_status_mark(state)} {stamp}"
            if wide and page == "detail":
                c.put(0, x, "节点详情", "brand", True)
                x += 10
            if end - x >= width(status):
                end -= width(status)
                c.put(0, end, status, tone, True)
                end -= 2
            if end - x > 5:
                label = shorten(node.host, end - x)
                c.put(0, end - width(label), label, "brand", True)
        elif page == "city":
            title = f"负载 · {self.city.stamp}" if terrain else f"塔高 · {self.city.METRICS[self.city.mode][1]}"
            c.put(0, x, clip(title, end - x), "brand_aqua", True)
            mode = "自动旋转" if self.city.spinning and c.motion else "固定视角"
            qty = f"{len(self.city.rows)} GPU"
            if width(mode + title + qty) + 4 <= end - x:
                c.put(0, end - width(qty), qty, "brand", True)
                end -= width(qty) + 2
            if width(mode + title) + 2 <= end - x:
                c.put(0, end - width(mode), mode, "brand_muted")
        else:
            status = f"在线 {sum(n.fresh_at(now) for n in self.nodes)}/{len(self.nodes)}"
            if width(status) + 2 <= end - x:
                end -= width(status)
                c.put(0, end, status, "brand_muted")
                end -= 2
            if page == "radar" and end - x >= 24:
                c.put(0, x, "0%", "brand_muted")
                for k, color in enumerate(RADAR_INK):
                    c.put(0, x + 3 + 2*k, "▁▂▃▄▅▆▇█"[k] * 2, color, True)
                c.put(0, x + 20, "100%", "brand_muted")
            if page in ("users", "pie"):
                scope = ("仅空闲  " if self.idle else "") + (f"/ {self.users.query}" if self.users.query else "")
                c.put(0, x, shorten(scope, end - x), "brand_aqua")

    def render_tour(self, c, now):
        y = c.height - 1
        step = max(0, self.tour_step)
        labels = ("总览", "负载", "显存", "地形", "节点", "排行", "分布", "雷达")
        c.strip(y, "", "panel")
        c.put(y, 1, f" DEMO  {step+1}/{len(labels)} ", "focus_aqua", True)
        hint = "任意键接管   q 退出" if c.cols >= 44 else "q 退出"
        end = c.cols - width(hint) - 2
        c.put(y, end, hint, "brand_muted")
        if end >= 82:
            x = (end + 14 - len(labels) * 8) // 2
            for i, label in enumerate(labels):
                c.put(y, x + 8*i, " " + label + " ", "nav_active" if i == step else "card_muted", i == step)
        elif end > 28:
            c.put(y, 16, labels[step], "brand_aqua", True)
        if c.motion and c.cols >= 136:
            cuts = self.TOUR_CUTS
            elapsed = (now - self.tour_start) % cuts[-1]
            phase = (elapsed - cuts[step]) / (cuts[step + 1] - cuts[step])
            c.meter(y, 15, 7, phase, "card_aqua", "card_edge")

    def track_load(self, now):
        if now >= self.history_due and any(node.current or node.error for node in self.nodes):
            self.users.update(self.nodes, now, self.idle, self.max_used)
            load = average_load(live_gpus(self.nodes))
            self.cluster_history.append(load)
            newest = max((node.successful_at for node in self.nodes if node.fresh_at(now)), default=0)
            if load is not None and newest > self.chart_source_at:
                self.chart_echo_at = now
                self.chart_source_at = newest
            self.history_due = now + self.monitor.interval

    def render_hud(self, c, gpus, online, idle):
        # Three instruments share a five-row canvas, with two rows of breathing room.
        w = c.cols - 6
        lw = w * 39 // 100
        nw = w * 29 // 100
        mw = w - lw - nw
        lx, nx, mx = 1, lw + 3, lw + nw + 5
        for x, columns, title, edge, tone in (
                (lx, lw, "平均负载", "edge_aqua", "card_aqua"),
                (nx, nw, "空闲 GPU", "edge_mint" if idle else "rule", "card_good"),
                (mx, mw, "显存占用", "edge_violet", "card_violet")):
            c.box(1, x, columns, 7, "rule")
            c.put(1, x + 2, "─" * width(title), edge, True)
            c.put(2, x + 2, title, tone, True)

        load = average_load(gpus)
        val = f"{load:.0f}" if load is not None else "—"
        digits = paint_digits(c, 3, lx + 2, val, "card_aqua")
        if load is not None:
            c.put(5, lx + digits + 3, "%", "card_aqua", True)
        x = lx + max(13, digits + 6)
        history = list(self.cluster_history)
        echo = effect_phase(c.now, self.chart_echo_at, ECHO_SECONDS) if c.motion else None
        paint_scope(c, x, 2, lx + lw - x - 2, 4, history or [load], echo)
        n = sum(g.util is not None for g in gpus)
        caption = f"{n} GPU · {len(history)} 次采样"
        c.put(6, lx + 2, shorten(caption, lw - 4), "card_muted")
        power = [g.power for g in gpus if g.power is not None]
        if power:
            watts = f"{sum(power):.0f} W" + ("*" if len(power) < len(gpus) else "")
            if width(caption + watts) + 6 <= lw:
                c.put(6, lx + lw - width(watts) - 2, watts, "card", True)

        valid = any(g.util is not None and g.memory_ratio is not None for g in gpus)
        val = str(idle) if valid else "—"
        digits = paint_digits(c, 3, nx + 2, val, "card_good" if idle else "card_muted")
        denom = f"/{len(gpus)}" if gpus else ""
        c.put(5, nx + 3 + digits, clip(denom, nw - digits - 5), "card_muted", True)
        label = f"节点在线 {online}/{len(self.nodes)}"
        c.put(6, nx + 2, shorten(label, nw - 4), "card_muted")
        x = nx + max(width(label) + 2, 5 + digits + width(denom))
        if nx + nw - x > 10:
            paint_orbit(c, x, 2, nx + nw - x - 1)
        else:
            for i, node in enumerate(self.nodes[:max(0, nx + nw - x - 2)]):
                status, tone = node.status
                c.put(6, x + i + 1, server_status_mark(status), "card_" + tone, True)

        known = [g for g in gpus if g.memory_ratio is not None]
        used, total = sum(g.used for g in known), sum(g.total for g in known)
        val = f"{100*used/total:.0f}" if total else "—"
        digits = paint_digits(c, 3, mx + 2, val, "card_violet")
        if total:
            c.put(5, mx + digits + 3, "%", "card_violet", True)
        x = mx + max(13, digits + 6)
        paint_banks(c, x, 3, mx + mw - x - 1, gpus)
        amount = f"{used/1024:.0f} / {total/1024:.0f} GiB" if total else "—"
        if len(known) < len(gpus):
            amount += "*"
        c.put(6, mx + 2, shorten(amount, mw - 4), "card", True)
        if total and len(known) == len(gpus):
            free = f"余 {sum(g.available_mib for g in known)/1024:.0f}G"
            if width(free + amount) + 6 <= mw:
                c.put(6, mx + mw - width(free) - 2, free, "card_muted")

    def render_overview(self, canvas, now, groups):
        gpus = live_gpus(self.nodes)
        online = sum(node.live for node in self.nodes)
        idle = sum(gpu.idle(self.max_used) for gpu in gpus)
        grid = not self.dense and canvas.cols >= 76 and canvas.height >= 18
        if grid:
            self.render_hud(canvas, gpus, online, idle)
            info_y = 8
            phase = effect_phase(now, self.nav_at, NAV_SECONDS) if canvas.motion else None
            if phase is not None and not (self.user or self.idle):
                paint_navigation_arc(canvas, info_y, 12, server_accent(self.selected), phase)
        else:
            mem = f"  显存 {memory_totals(gpus)}" if canvas.cols >= 62 else ""
            canvas.strip(1, f"  在线 {online}/{len(self.nodes)}  GPU {len(gpus)}  空闲 {idle}{mem}", "panel")
            info_y = 2

        filters = " · ".join(filter(None, ("仅空闲" if self.idle else "", f"用户 {self.user}" if self.user else "")))
        canvas.put(info_y, 2, filters, "aqua", True)

        columns = gpu_columns(canvas.cols - 3)
        if not grid:
            canvas.cells(info_y + 1, ((GPU_FIELDS[key], size, "muted") for key, size in columns))
        start_y = info_y + (1 if grid else 2)

        rows = []
        for index, filtered in groups:
            if index == self.selected:
                selected_start = len(rows)
            rows.append((index, "node", None))
            if grid:
                per_row = 4 if canvas.cols >= 131 else 3 if canvas.cols >= 99 else 2
                for batch_index, batch in enumerate(card_batches(filtered, per_row)):
                    if batch_index:
                        rows.append((index, "gap", None))
                    rows.extend((index, "card", (batch, line)) for line in range(CARD_HEIGHT))
                rows.append((index, "divider", None))
            else:
                rows.extend((index, "gpu", gpu) for gpu in filtered)
            if index == self.selected:
                selected_end = len(rows)
        self.page_size = canvas.height - start_y - 1
        if self.focus_into_view and rows:
            if selected_start < self.scroll or selected_start >= self.scroll + self.page_size:
                self.scroll = selected_start
            elif selected_end - selected_start <= self.page_size and selected_end > self.scroll + self.page_size:
                self.scroll = selected_end - self.page_size
            self.focus_into_view = False
        self.scroll = min(self.scroll, max(0, len(rows) - self.page_size))

        if not rows:
            canvas.put(start_y, 2, "当前没有符合筛选条件的 GPU", "warn")
        page = rows[self.scroll:self.scroll + self.page_size]
        for y, (index, kind, data) in enumerate(page, start_y):
            node = self.nodes[index]
            focused = index == self.selected
            accent = server_accent(index)
            edge = "rule"
            if focused:
                edge = {"aqua": "edge_aqua", "violet": "edge_violet", "good": "edge_mint"}.get(accent, "rule")
            if kind == "divider":
                canvas.put(y, 0, "╰" + "─" * (canvas.cols - 2) + "╯", edge)
                continue
            if kind == "node":
                self.host_strip(canvas, y, index, now)
            elif grid:
                canvas.put(y, 0, "▎" if focused else "│", accent if focused else "rule", focused)
                canvas.put(y, canvas.cols - 1, "│", edge)
                if kind == "gap":
                    continue
                batch, line = data
                self.render_card_line(canvas, y, node, batch, line, inset=2)
            else:
                canvas.put(y, 0, "▌" if focused else "│", accent)
                self.render_gpu(canvas, y, columns, node, data)
            self.host_rows[y] = index

        progress = (f"{self.scroll + 1}–{self.scroll + len(page)}/{len(rows)}"
                    if page and len(page) < len(rows) else "")
        self.footer(canvas, "Enter 详情  z 机房  w 雷达  a 排行  p 分布  i 空闲  u 用户  v 布局  m 动效  ? 帮助  q 退出", progress)

    def render_card_line(self, canvas, y, node, batch, line, *, inset=1):
        cards_per_row = len(batch)
        gap = 2 if canvas.cols >= 140 else 1
        available = canvas.cols - 2 * inset - gap * (cards_per_row - 1)
        for i, gpu in enumerate(batch):
            left = available * i // cards_per_row
            right = available * (i + 1) // cards_per_row
            paint_card_row(canvas, y, inset + left + i * gap, right - left, node, gpu, line, self.max_used)

    def host_strip(self, c, y, index, now):
        node = self.nodes[index]
        status, tone = node.status
        focused = index == self.selected
        accent = server_accent(index)
        name = shorten(node.host, max(7, c.cols // 4 - 3))
        badge = f" {'▸' if focused else '▎'} {name} "
        c.strip(y, "", "panel")
        c.put(y, 0, badge, "chip_" + accent if focused else "tag_" + accent, True)
        x = width(badge) + 2
        state = server_status_mark(status) if status == "在线" else f"{server_status_mark(status)} {status}"
        c.put(y, x, state, "card_" + tone, True)
        x += width(state) + 2
        text = self.node_message(node, now)
        if not node.fresh_at(now):
            c.put(y, x, shorten(text, max(0, c.cols - x - 1)), "card_muted")
            return
        snap = node.current
        telemetry = snap.telemetry
        if c.cols >= 110:
            text += f"  ·  {age(now - node.successful_at)}前"
        ink = "card_warn" if snap.gpu_warning or snap.warning else "brand_muted"
        c.put(y, x, shorten(text, max(0, c.cols - x - 1)), ink)
        x += width(text) + 2
        end = c.cols - 2
        idle = sum(g.idle(self.max_used) for g in snap.gpus)
        for label, value, channel in (
                ("空闲", f"{idle}/{len(snap.gpus)}", "card_good" if idle else "card_muted"),
                ("GPU", percent(average_load(snap.gpus)), "card_aqua"),
                ("CPU", percent(telemetry.cpu), "card"),
                ("RAM", ram_percent(telemetry), "card")):
            n = width(label) + max(4, width(value)) + 1
            if end - n < x:
                break
            end -= n
            c.put(y, end, label, "card_muted")
            c.put(y, end + n - width(value), value, channel, True)
            end -= 3

    def node_message(self, node, now):
        if node.error:
            prefix = f"{age(now - node.successful_at)}前 · " if node.current else ""
            if node.busy:
                retry = "重试中"
            else:
                retry = f"{max(0, math.ceil(node.due - now))}s 后重试"
            return f"{prefix}{retry} · {node.error}"
        if not node.current:
            return ""
        if not node.fresh_at(now):
            return f"{age(now - node.successful_at)}前"
        parts = [f"{len(node.current.gpus)} GPU", f"{node.latency:.0f}ms"]
        if node.current.gpu_warning:
            parts.insert(0, node.current.gpu_warning)
        details = "  ·  ".join(parts)
        return details + (f"  ·  进程数据不完整" if node.current.warning else "")

    def render_gpu(self, canvas, y, columns, node, gpu):
        x = 2
        for key, size in columns:
            if size <= 0:
                continue
            if key == "device":
                state = gpu.availability(self.max_used) if node.fresh_at(canvas.now) else None
                text = f"{gpu.index:02d} {gpu.name}"
                tone = f"{state}_title" if state else "normal"
                if state == "idle":
                    canvas.put(y, x - 1, IDLE_GPU_EDGE, "idle_edge")
            elif key == "users":
                text, tone = node.current.owner_summary(gpu.uuid) or "—", "normal"
            else:
                text, tone = gpu_cell(node, gpu, key, size, self.max_used)
            display = pad(text, size - 1)
            canvas.put(y, x, display, tone if node.live else "muted", key == "device")
            if canvas.motion and node.pulsing(canvas.now) and key in {"util", "memory"}:
                field, value = ("util", percent(gpu.util)) if key == "util" else ("capacity", memory(gpu))
                offset = display.rfind(value)
                if offset >= 0 and (gpu.uuid, field) in node.changed:
                    canvas.put(y, x + width(display[:offset]), value, "flash_base", True)
            x += size

    def render_tabs(self, canvas, *, underline):
        room = canvas.cols - 4
        labels = [f" {shorten(node.host, min(18, room - 6))}  " for node in self.nodes]
        sizes = [width(label) + 3 for label in labels]
        start = self.selected
        occupied = sizes[start]
        while start > 0 and occupied + sizes[start - 1] <= room:
            if occupied + sizes[start - 1] > room * .65 and self.selected + 1 < len(labels):
                break
            start -= 1
            occupied += sizes[start]
        canvas.strip(3, "", "tab_bar")
        if underline:
            canvas.rule(4)
        col = 2
        end_index = start
        for i in range(start, len(labels)):
            end = col + sizes[i] - 1
            if end > canvas.cols - 2:
                break
            node = self.nodes[i]
            selected = i == self.selected
            state, tone = node.status
            body = "chip_aqua" if selected else "tab_bar"
            marker = "▸" if selected else server_status_mark(state)
            canvas.band(3, col, end - col, " " + marker + labels[i], body, selected)
            if selected and underline:
                canvas.put(4, col, "─" * (end - col), "aqua", True)
            if not selected:
                canvas.put(3, col + 1, marker, "tab_" + tone)
            self.tabs.append((col, end, i))
            col = end + 1
            end_index = i + 1
        if start > 0:
            canvas.put(3, 0, "‹", "brand_aqua", True)
            self.tabs.append((0, 2, start - 1))
        if end_index < len(labels):
            canvas.put(3, canvas.cols - 1, "›", "brand_aqua", True)
            self.tabs.append((canvas.cols - 2, canvas.cols, end_index))
        return 5 if underline else 4

    def render_node_telemetry(self, canvas, node, y=4):
        if canvas.height < 10:
            return y
        sample = node.current
        telemetry = sample.telemetry if sample else Telemetry()
        gpus = sample.gpus if sample else []
        gpu_load = average_load(gpus)
        utilization = [gpu.util for gpu in gpus if gpu.util is not None]
        cpu_text = percent(telemetry.cpu)
        ram_text = ram_percent(telemetry)
        gpu_text = percent(gpu_load)
        if canvas.height < 14 or canvas.cols < 54:
            canvas.strip(y, "", "panel")
            x = 1
            for label, key, value in (("CPU", "cpu", cpu_text), ("RAM", "ram", ram_text),
                                      ("GPU", "gpu_mean", gpu_text)):
                canvas.put(y, x, label, "panel")
                tone = canvas.metric_tone(node, key, "panel", pulse="flash_base", stale="muted")
                canvas.put(y, x + 4, value, tone, True)
                x += 6 + width(value)
            return y + 1

        full = canvas.height >= 28 and canvas.cols >= 105
        known = f"{sum(value > 0 for value in utilization)}/{len(utilization)} 有负载" if utilization else "—"
        cpu_detail = "  ".join(part for part in (
            f"{telemetry.logical_cpus} 核" if telemetry.logical_cpus else "",
            f"1m {telemetry.load_1m:.1f}" if telemetry.load_1m is not None else "",
        ) if part)
        ram_total = system_memory(telemetry)
        metrics = (
            ("CPU", "cpu", cpu_text, cpu_detail, telemetry.cpu, "card_aqua"),
            ("RAM", "ram", ram_text, ram_total, None if telemetry.ram_ratio is None else telemetry.ram_ratio * 100,
             "card_violet"),
            ("GPU 平均", "gpu_mean", gpu_text, known, gpu_load, "card_aqua"),
        )
        valid = [g for g in gpus if g.memory_ratio is not None]
        if full and canvas.cols >= 137 and valid and len(valid) == len(gpus):
            used, total = sum(g.used for g in valid), sum(g.total for g in valid)
            load = 100 * used / total
            metrics += (("VRAM", "vram", percent(load), f"{used / 1024:.1f}/{total / 1024:.1f}G",
                         load, "card_violet"),)

        for i, (name, key, value, detail, measure, tone) in enumerate(metrics):
            left = 1 + (canvas.cols - 2) * i // len(metrics)
            end = 1 + (canvas.cols - 2) * (i + 1) // len(metrics) - 1
            room = end - left
            ratio = None if measure is None else measure / 100
            label_tone = tone if node.live else "card_muted"
            value_tone = canvas.metric_tone(node, key, tone)
            peak = recent_peak(node.cpu_history) if key == "cpu" and node.live else None
            sweep = canvas.sweep(node, key)
            detail_tone = (canvas.metric_tone(node, "ram_capacity", "card") if key == "ram"
                           else "card" if node.live else "card_muted")
            if full:
                for dy in range(3):
                    canvas.band(y + dy, left, room, "", "card")
                    canvas.put(y + dy, left, "▏", "card_edge")
                # A fixed numeric gutter keeps the meters steady when crossing 10% or 100%.
                digits = value.rstrip("%")
                start = left + (3 - len(digits)) * 2 + 1
                paint_digits(canvas, y, start, digits, value_tone)
                if value.endswith("%"):
                    canvas.put(y + 2, start + len(digits) * 4, "%", label_tone, True)
                anchor = left + 15
                inner = room - 16
                canvas.put(y, anchor, name, label_tone, True)
                if key == "cpu" and inner >= 16 and node.cpu_history:
                    trace = braille_plot(node.cpu_history, inner - 5, 1, stretch=True)[0]
                    canvas.put(y, anchor + 5, trace, label_tone)
                canvas.put(y + 1, anchor, shorten(detail.replace(" GiB", "G"), inner), detail_tone)
                canvas.meter(y + 2, anchor, inner, ratio, label_tone, "card_edge", peak=peak, sweep=sweep)
            else:
                canvas.band(y, left, room, "", "card")
                canvas.band(y + 1, left, room, "", "card")
                if room < 21:
                    name = name.split()[0]
                name_width = width(name)
                canvas.put(y, left + 1, name, label_tone, True)
                canvas.put(y, left + 2 + name_width, value, value_tone, True)
                heading_width = name_width + 1 + width(value)
                remaining = room - heading_width - 3
                if remaining > 6:
                    if key == "ram":
                        detail = detail.replace(" GiB", "G")
                    canvas.put(y, left + heading_width + 2, shorten(detail, remaining), detail_tone)
                canvas.meter(y + 1, left + 1, room - 2, ratio, label_tone, "card_edge",
                             peak=peak, sweep=sweep)
        return y + (3 if full else 2)

    def render_quick_gpus(self, canvas, node, cards, y):
        if canvas.height < 16:
            return y
        expanded = canvas.height >= 28 and canvas.cols >= 105
        columns = (3 if expanded and canvas.cols >= 114 and len(cards) > 4 else
                   2 if canvas.cols >= 74 and len(cards) > 1 else 1)
        lines_per_row = 2 if expanded else 1
        height_budget = max(1, canvas.height - y - (14 if expanded else 9))
        batches = max(1, min(5, height_budget // lines_per_row))
        visible = cards[:batches * columns]
        count = f"{len(visible)}/{len(cards)}" if cards else "0"
        self.device_header(canvas, y, count)
        for offset, gpu in enumerate(visible):
            row, col = divmod(offset, columns)
            left = 1 + (canvas.cols - 2) * col // columns
            end = 1 + (canvas.cols - 2) * (col + 1) // columns - 1
            self.render_quick_gpu(canvas, y + 1 + row * lines_per_row,
                                  left, end - left, node, gpu, expanded)
        return y + 1 + math.ceil(len(visible) / columns) * lines_per_row

    def render_quick_gpu(self, canvas, y, x, room, node, gpu, expanded):
        live = node.fresh_at(canvas.now)
        state = gpu.availability(self.max_used) if live else None
        if expanded:
            paint_gpu_title(canvas, y, x, room, node, gpu, state)
        canvas = canvas.for_gpu_state(state)
        edge_x = x
        if expanded:
            y += 1
            canvas.band(y, x, room, "", "card")
            x += 1
            room -= 2
        else:
            canvas.band(y, x, room, "", "card")
            badge = f"{state}_title" if state else "card_muted" if not live else "card"
            heading = f" GPU {gpu.index:02d}" if room >= 39 else f" {gpu.index:02d}"
            badge_width = width(heading) + 1
            canvas.band(y, x, badge_width, heading, badge, True)
            x += badge_width + 1
            room -= badge_width + 2
        if state == "idle":
            canvas.put(y, edge_x, IDLE_GPU_EDGE, "idle_edge")

        midpoint = room // 2
        compute = None if gpu.util is None else gpu.util / 100
        for start, columns, label, key, ratio, tone in (
            (x, midpoint, "GPU", "util", compute, "card_aqua"),
            (x + midpoint, room - midpoint, "VRAM", "vram", gpu.memory_ratio, "card_violet"),
        ):
            value = percent(gpu.util) if key == "util" else gpu_vram_percent(gpu)
            label_width = len(label) + 1
            tone = tone if live else "card_muted"
            canvas.put(y, start, label, tone, True)
            numeric = shorten(value.rjust(4), max(0, columns - label_width - 1))
            canvas.put(y, start + label_width, numeric, canvas.metric_tone(node, (gpu.uuid, key), tone), True)
            peak = recent_peak(node.history.get(gpu.uuid, ())) if key == "util" and live else None
            canvas.meter(y, start + label_width + 5, columns - label_width - 6, ratio, tone, "card_edge",
                         peak=peak, sweep=canvas.sweep(node, (gpu.uuid, key)))

    def render_detail(self, canvas, now):
        node = self.node
        status, tone = node.status
        canvas.put(1, 2, self.node_message(node, now), "muted" if status == "在线" else tone)
        if status != "在线":
            state = f"{server_status_mark(status)} {status}"
            canvas.put(2, 2, state, tone, True)
        cards = node.current.gpus if node.current else []
        underline = canvas.cols >= 74 and (canvas.height >= 32 or (canvas.height >= 24 and len(cards) <= 4))
        telemetry_y = self.render_tabs(canvas, underline=underline)
        if status == "在线" and canvas.cols >= 89 and canvas.height >= 18 and canvas.motion:
            phase = effect_phase(now, self.nav_at, NAV_SECONDS)
            if phase is not None:
                left, right, _ = next(tab for tab in self.tabs if tab[2] == self.selected)
                paint_navigation_arc(canvas, 2, (left + right) // 2, "aqua", phase)
        panel_y = self.render_node_telemetry(canvas, node, telemetry_y)
        if self.gpu_focus and canvas.height < 12:
            canvas.put(panel_y, 2, "请放大窗口查看全部 GPU", "muted")
            self.footer(canvas, "q 返回  g 进程  ←/→ 切机")
            return

        columns = detail_card_columns(canvas.cols, len(cards))
        card_rows = math.ceil(len(cards) / columns)
        roomy = (not self.dense and canvas.cols >= 89 and cards
                 and card_rows * DETAIL_CARD_STRIDE <= canvas.height - panel_y - 8)
        self.full_gpu_cards = canvas.height >= 22 and (bool(roomy) if self.detail_cards is None else self.detail_cards)
        if self.gpu_focus or self.full_gpu_cards:
            next_y = self.render_device_panel(canvas, cards, panel_y)
        else:
            next_y = self.render_quick_gpus(canvas, node, cards, panel_y)
        if self.gpu_focus:
            self.footer(canvas, "↑↓ 滚动  g 进程  v 布局  ←/→ 切机  q 返回")
            return

        query = self.edit if self.edit is not None and self.edit_search else self.process.query
        self.page_size, progress = self.process.render(canvas, next_y, node, self.user, query)
        toggle = ("p 紧凑遥测  " if self.full_gpu_cards else "p GPU 卡片  ") if canvas.height >= 22 else ""
        self.footer(canvas, f"↑↓ 选中  Enter 展开  a 用户视图  / 搜索  s 排序  {toggle}q 返回", progress)

    def device_header(self, canvas, y, count):
        canvas.rule(y)
        canvas.put(y, 1, f" GPU 遥测  {count} ", "aqua", True)
        action = " g 返回进程 " if self.gpu_focus else " g 全部 GPU "
        if canvas.cols >= 40:
            canvas.put(y, canvas.cols - width(action) - 1, action, "muted")

    def device_card(self, canvas, y, x, room, node, gpu):
        live = node.fresh_at(canvas.now)
        state = gpu.availability(self.max_used) if live else None
        paint_gpu_title(canvas, y, x, room, node, gpu, state)
        c = canvas.for_gpu_state(state)
        for row in range(1, DETAIL_CARD_HEIGHT):
            c.band(y + row, x, room, "", "card")
            edge = "lane_warn" if state == "low" else "gpu_frame" if live else "rule"
            c.put(y + row, x, "╰" if row == 4 else "│", edge)
            c.put(y + row, x + room - 1, "╯" if row == 4 else "│", edge)
        if state == "idle":
            c.put(y + 1, x, IDLE_GPU_EDGE, "idle_edge")
        left, right = x + 2, x + room - 2
        history = node.history.get(gpu.uuid, ())
        load = None if gpu.util is None else gpu.util / 100
        # Leave enough room for the capacity label and meters alongside the trace.
        wave_w = min(32, (room - 4) // 3) if room >= 48 else 0
        boundary = right - wave_w - 2 if wave_w else right
        aqua = "card_aqua" if live else "card_muted"
        violet = "card_violet" if live else "card_muted"
        for dy, label, key, value, ratio, hue in (
            (1, "负载", "util", percent(gpu.util), load, aqua),
            (2, "显存", "vram", gpu_vram_percent(gpu), gpu.memory_ratio, violet),
        ):
            metric = (gpu.uuid, key)
            c.put(y + dy, left, label, "card_muted")
            c.put(y + dy, left + 5, value.rjust(4), c.metric_tone(node, metric, hue), True)
            c.meter(y + dy, left + 11, boundary - left - 11, ratio, hue, "card_edge",
                    peak=recent_peak(history) if dy == 1 and live else None, sweep=c.sweep(node, metric))
        if wave_w:
            trace = braille_plot(history, wave_w, 3, stretch=True, thick=True)
            for row, wave in enumerate(trace):
                hue = ("rail_aqua_tip", "card_aqua", "rail_aqua")[row] if live else "card_muted"
                c.put(y + 1 + row, right - wave_w, wave, hue)
        capacity = memory(gpu).rstrip("G").replace("/", " / ") + " GiB"
        c.put(y + 3, left, "用量", "card_muted")
        c.put(y + 3, left + 6, shorten(capacity, boundary - left - 6),
              c.metric_tone(node, (gpu.uuid, "capacity"), violet), True)
        owner = node.current.owner_summary(gpu.uuid) or "—"
        if wave_w and gpu.memory_ratio is not None:
            free = f"可用 {gpu.available_mib / 1024:.1f} GiB"
            right -= width(free)
            c.put(y + 4, right, free, "card" if state == "idle" else "card_muted")
            right -= 2
        elif gpu.memory_ratio is not None and width(capacity) + 16 <= right - left:
            free = gpu.free_memory_label()
            c.put(y + 3, right - width(free), free, "card_muted")
        if not wave_w:
            trace = braille_plot(history, 11, 1, stretch=True)[0]
            c.put(y + 4, right - 11, trace, aqua)
            right -= 12
        c.put(y + 4, left, "用户", "card_muted")
        c.put(y + 4, left + 6, shorten(owner, right - left - 6), "card" if live else "card_muted", True)

    def render_device_panel(self, canvas, cards, y):
        node = self.node
        grid = not self.dense and canvas.cols >= 89 and canvas.height >= 22
        self.gpu_stride = detail_card_columns(canvas.cols, len(cards)) if grid else 1
        height_budget = max(2, canvas.height - y - (2 if self.gpu_focus else 8))
        if grid and height_budget >= DETAIL_CARD_STRIDE:
            rows = height_budget // DETAIL_CARD_STRIDE
            card_capacity = rows * self.gpu_stride
            total_rows = math.ceil(len(cards) / self.gpu_stride)
            scroll_end = max(0, total_rows * self.gpu_stride - card_capacity)
        else:
            grid = False
            self.gpu_stride = 1
            card_capacity = max(1, height_budget - 1)
            scroll_end = max(0, len(cards) - card_capacity)
        self.gpu_scroll = min(self.gpu_scroll // self.gpu_stride * self.gpu_stride, scroll_end)
        visible = cards[self.gpu_scroll:self.gpu_scroll + card_capacity]
        card_info = f"{len(visible)}/{len(cards)}" if cards else "0"
        if self.gpu_scroll:
            card_info = f"{self.gpu_scroll + 1}–{self.gpu_scroll + len(visible)}/{len(cards)}"
        self.device_header(canvas, y, card_info)
        if grid:
            next_y = y + 1
            for index, batch in enumerate(card_batches(visible, self.gpu_stride)):
                if index:
                    next_y += 1
                for col, gpu in enumerate(batch):
                    left = 1 + canvas.cols * col // len(batch)
                    end = canvas.cols * (col + 1) // len(batch) - 1
                    self.device_card(canvas, next_y, left, end - left, node, gpu)
                next_y += DETAIL_CARD_HEIGHT
        else:
            columns = gpu_columns(canvas.cols - 3, detail=True)
            canvas.cells(y + 1, ((GPU_FIELDS[key], size, "muted") for key, size in columns))
            for row, gpu in enumerate(visible, y + 2):
                self.render_gpu(canvas, row, columns, node, gpu)
            next_y = y + 2 + len(visible)
        if self.gpu_focus:
            self.page_size = max(1, card_capacity // self.gpu_stride)
        return next_y

    def render_help(self, canvas):
        canvas.screen.erase()
        canvas.strip(0, "  gputop  /  快捷键", "brand")
        lines = [
            "总览    ↑↓ 选节点 · Enter / 双击进入 · 宽屏点击顶栏切换视图",
            "机房    z 开关 · ↑↓ 选卡 · Tab 切换塔高指标 · Enter 该卡进程 · PgUp/PgDn 翻页",
            "地形    机房按 t 切换负载历史 · ←→ 逐次回看 · 白线是当前卡 · 0 回到最新",
            "视角    [ ] 旋转 · 空格 定格/继续 · 0 复位 · m 开关全局动效",
            "雷达    w 进入或退出 · ↑↓ 选卡 · ←→ 回看负载 · 0 最新 · Enter 该卡进程",
            "历史    按各节点最近 36 次采样对齐 · × 缺测 · · 尚无样本 · 显存和状态始终为当前值",
            "详情    ←→ / Tab 换节点 · q / Esc 返回",
            "用户    a 进入或返回 · ←→ 切换用户 · 0 全部 · / 搜索支持 host:主机",
            "排行    1–9 选择名次 · t 放大全员显存曲线 · v 紧凑布局",
            "饼图    总览或用户页按 p · 绿色为空闲显存 · 灰色含未归属和筛掉的占用",
            "占比    用户占可读总容量 · + 表示部分未知 · — 表示无读数",
            "布局    v 切换卡片和紧凑列表",
            "进程    ↑↓ 选中 · Enter / 双击看完整命令 · p 切换 GPU 概况",
            "搜索    / 按命令、用户或 PID · 支持 gpu:0 和 user:用户名",
            "命令    c 切换完整路径 · h/l 横滚 · 0 回到开头",
            "详情    g 浏览 GPU · s 排序 · PgUp / PgDn 翻页",
            "筛选    i 仅空闲 · u 输入用户名（留空清除）",
            "仪表    白线标出近期峰值 · 点击服务器标题选节点",
            "刷新    r 立即采集 · 1–9 跳到指定节点",
            f"空闲    显存占用率 + GPU 负载率 < {IDLE_TOTAL_PERCENT}%",
            f"低载    显存占用 ≤ {LOW_VRAM_RATIO:.0%}，未达到空闲条件",
        ]
        for y, line in enumerate(lines[:max(1, canvas.height - 3)], 2):
            canvas.put(y, 2, line)
        self.footer(canvas, "? / Esc 关闭")

    @staticmethod
    def footer(canvas, text, progress=""):
        y = canvas.height - 1
        right = f" {progress} " if progress else ""
        canvas.strip(y, "", "panel")
        end = canvas.cols - width(right)
        canvas.put(y, end, right, "card_muted")
        items = [entry for entry in text.split("  ") if entry]
        # Keep the back key visible when secondary hints no longer fit.
        back = next((item for item in items if item.startswith(("q ", "Esc "))), None)
        if back and width(back) + 4 < end:
            items.remove(back)
            end -= width(back) + 3
            canvas.put(y, end, " " + back, "brand_muted")
        x = 1
        for item in items:
            key, _, desc = item.partition(" ")
            room = width(item) + 2
            if x + room > end:
                break
            canvas.put(y, x, f" {key} ", "focus_aqua" if x == 1 else "focus", True)
            canvas.put(y, x + width(key) + 3, desc, "brand_muted")
            x += room + 1


    async def run(self, screen):
        palette = Palette(enabled=self.color_enabled)
        screen.bkgd(" ", palette("base"))
        screen.keypad(True)
        screen.nodelay(True)
        if hasattr(curses, "set_escdelay"):
            curses.set_escdelay(35)
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        terminal = TerminalInput(screen)
        mouse = self.mouse and curses.tigetstr("kmous")
        if mouse:
            sys.stdout.write("\x1b[?1000h\x1b[?1006h")
            sys.stdout.flush()
        stamp = None
        dirty = True
        self.monitor.start()
        try:
            while True:
                self.monitor.check()
                for key in terminal.events():
                    if not self.handle(key):
                        return
                    dirty = True
                now = time.monotonic()
                self.track_load(now)
                dirty = self.advance_tour(now) or dirty
                effects = ()
                size = screen.getmaxyx()
                if self.motion:
                    relevant = self.nodes if self.view != "detail" else (self.node,)
                    effects = tuple(node.effect_tick(now) for node in relevant)
                    effects += (effect_tick(now, self.nav_at, NAV_SECONDS),)
                    if self.view == "radar" and not self.dense and size[0] >= 24 and size[1] >= 101:
                        effects += (int(now * 8),)
                    if self.view == "users" or (self.view == "city" and not self.dense):
                        effects += (int(now * 12),)
                    if self.view == "overview" and not self.dense and size[0] >= 18 and size[1] >= 77:
                        effects += (int(now * 10),)
                freshness = tuple(node.fresh_at(now) for node in self.nodes)
                current = (int(now), effects, freshness, self.monitor.revision, size)
                if dirty or stamp != current:
                    self.render(Canvas(screen, palette, now, self.motion))
                    stamp, dirty = current, False
                await asyncio.sleep(.035)
        finally:
            if mouse:
                sys.stdout.write("\x1b[?1006l\x1b[?1000l")
                sys.stdout.flush()
            await self.monitor.close()


ANSI = {"aqua": 36, "violet": 35, "good": 32, "warn": 33, "bad": 31, "muted": 90}


def paint(text, tone, enabled=True):
    if (enabled and sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
            and tone in ANSI):
        return f"\x1b[{ANSI[tone]}m{text}\x1b[0m"
    return text


def print_radar(monitor, args):
    """One readable snapshot for pipes. Never invent earlier measurements."""
    now = time.monotonic()
    view = RadarView(monitor.nodes)
    view.update(args.idle, args.user, args.max_used, now)
    fresh = [g for n in monitor.nodes if n.fresh_at(now) for g in n.current.gpus]
    demo = " DEMO" if args.demo else ""
    print(f"gputop{demo} · 集群雷达   空闲 {sum(g.idle(args.max_used) for g in fresh)}/{len(fresh)}"
          f"   显存 {memory_totals(fresh)}   最近 {HISTORY_SIZE} 次采样  × 缺测")
    for i, gpu in view.rows:
        node = monitor.nodes[i]
        if not gpu:
            print(node.host, view.notice(node))
            continue
        state, _ = radar_state(node, gpu, now, args.max_used)
        util = percent(gpu.util if node.fresh_at(now) else None)
        line = spark(radar_samples(node, gpu), HISTORY_SIZE).replace("·", "×")
        print(f"{node.host}   GPU {gpu.index:02d}   {state}  {util:>4}  {line}")
    if not view.rows:
        print("没有符合条件的 GPU")


def print_nodes(monitor, args):
    if getattr(args, "radar", False):
        return print_radar(monitor, args)
    if getattr(args, "users", False) or getattr(args, "pie", False):
        return print_users(monitor, args)
    nodes = monitor.nodes
    gpus = live_gpus(nodes)
    idle_count = sum(gpu.idle(args.max_used) for gpu in gpus)
    demo = "  DEMO" if args.demo else ""
    print(paint(f"gputop{demo}   在线 {sum(node.live for node in nodes)}/{len(nodes)}"
                f"   GPU {len(gpus)}   空闲 {idle_count}   显存 {memory_totals(gpus)}", "aqua", args.color))
    if args.user:
        print(f"用户 {args.user}")
    columns = gpu_columns(max(27, shutil.get_terminal_size((112, 24)).columns - 3))
    visible = 0
    for node in nodes:
        filtered = matching_gpus(node, args.idle, args.user, args.max_used)
        if not filtered and (args.idle or args.user) and not (args.debug and node.error):
            continue
        visible += len(filtered)
        status, tone = node.status
        error = f" · {node.error}" if node.error else ""
        print(f"\n{node.host}   {paint(status, tone, args.color)}  {node.latency:.0f}ms{error}")
        if node.current:
            if node.current.gpu_warning:
                print(paint(f"  {node.current.gpu_warning}", "warn", args.color))
            telemetry = node.current.telemetry
            if telemetry.cpu is not None or telemetry.ram_total or telemetry.load_1m is not None:
                load = f"  负载(1m) {telemetry.load_1m:.2f}" if telemetry.load_1m is not None else ""
                print(f"  CPU {percent(telemetry.cpu)}  RAM {system_memory(telemetry)}{load}")
        if filtered:
            print("  " + "".join(pad(GPU_FIELDS[key], size - 1) + " " for key, size in columns).rstrip())
            for gpu in filtered:
                fields = [gpu_cell(node, gpu, key, size, args.max_used) for key, size in columns]
                print("  " + "".join(paint(pad(value, size - 1), color, args.color) + " "
                                     for (value, color), (_, size) in zip(fields, columns)).rstrip())
        if node.current and node.current.warning:
            print(f"  进程数据不完整 · {node.current.warning}")
        if node.current and args.debug:
            indices = {gpu.uuid: gpu.index for gpu in filtered}
            gpu_map = {gpu.uuid: gpu for gpu in node.current.gpus}
            for proc in sorted(node.current.processes, key=lambda item: process_gpu_order(item, gpu_map)):
                if ((args.user and proc.user != args.user) or (args.idle and proc.uuid not in indices)):
                    continue
                index = indices.get(proc.uuid, "?")
                print(f"  GPU {index} · PID {proc.pid} · {proc.user} · {process_memory(proc)} · {proc.command}")
    if (args.idle or args.user) and visible == 0:
        print("当前没有符合筛选条件的 GPU")


def valid_number(text, allow_zero=False):
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("需要数字") from exc
    if not math.isfinite(value) or value < 0 or (not allow_zero and not value):
        raise argparse.ArgumentTypeError("需要有限的正数" if not allow_zero else "需要有限的非负数")
    return value


def job_count(text):
    try:
        count = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("需要正整数") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gputop", description="多节点 NVIDIA GPU 实时终端仪表盘")
    parser.add_argument("patterns", nargs="*", help="SSH 别名、主机名或通配符，例如 'gpu-*'")
    parser.add_argument("-1", "--once", action="store_true", help="查询一次并打印")
    parser.add_argument("-i", "--idle", action="store_true", help="仅显示空闲 GPU")
    parser.add_argument("-w", "--interval", type=valid_number, default=5.0, help="刷新间隔（秒，默认 5）")
    parser.add_argument("-t", "--timeout", type=valid_number, default=6.0, help="单次 SSH/GPU 探测超时（秒，默认 6）")
    parser.add_argument("-j", "--jobs", type=job_count, default=8, help="最大并发 SSH 探测数（默认 8）")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--city", action="store_true", help="打开纯字符 3D 机房")
    modes.add_argument("--tour", action="store_true", help="循环演示终端视图，使用本地模拟数据，按任意键接管")
    modes.add_argument("--radar", action="store_true", help="打开集群雷达和最近 36 次负载瀑布图")
    modes.add_argument("--studio", action="store_true", help="启动本机图形化集群面板")
    parser.add_argument("--pie", action="store_true", help="显示用户、空闲显存和其他占用的容量分布")
    parser.add_argument("-U", "--users", action="store_true", help="按用户汇总跨主机显存和 GPU 进程")
    parser.add_argument("-u", "--user", help="按 Linux 用户名筛选")
    parser.add_argument("-m", "--max-used", type=lambda value: valid_number(value, True),
                        help="为空闲筛选额外指定已用显存上限（GiB）")
    parser.add_argument("-l", "--list", action="store_true", help="只列出所选主机，不连接")
    parser.add_argument("-a", "--all", action="store_true", help="监控 SSH 配置中的全部候选主机")
    parser.add_argument("--debug", action="store_true", help="查询一次并显示错误原因和计算进程命令")
    parser.add_argument("--demo", action="store_true", help="使用本地示例数据，无需 SSH")
    color = parser.add_mutually_exclusive_group()
    color.add_argument("--color", dest="color", action="store_true", default=True, help="启用彩色主题（默认）")
    color.add_argument("--no-color", dest="color", action="store_false", help="使用单色显示")
    parser.add_argument("--no-motion", dest="motion", action="store_false", help="关闭旋转、扫光、波纹与切换动效")
    parser.add_argument("--table", action="store_true", help="优先以紧凑列表显示 GPU")
    parser.add_argument("--no-mouse", action="store_true", help="禁用鼠标捕获")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    args = parser.parse_args(argv)
    if args.tour:
        args.demo = True
    if (args.studio or args.radar or args.city or args.tour) and (args.once or args.list or args.debug or args.users or args.pie):
        parser.error("--studio、--radar、--city 或 --tour 不能与 --once、--list、--debug、--users、--pie 同用")
    if args.user:
        args.user = clean(args.user)

    aliases = dict.fromkeys(demo_hosts(), "") if args.demo else ssh_targets()
    if args.demo and not args.patterns:
        targets = aliases
    else:
        targets = select_targets(aliases, args.patterns, args.all)
        if args.demo:
            targets = {host: reason for host, reason in targets.items() if host in aliases}
    if any(not host or host.startswith("-") or any(ch.isspace() or not ch.isprintable() for ch in host)
           for host in targets):
        parser.error("无效的 SSH 主机名")
    if not targets:
        print("未匹配到主机。用 gputop -a -l 查看 SSH 别名。", file=sys.stderr)
        return 0

    if args.list:
        print(f"已匹配 {len(targets)} 台主机")
        for host, reason in targets.items():
            print(f"  {host}" + (f"  ·  {reason}" if reason else ""))
        return 0

    async def run(screen=None):
        monitor = Monitor(targets, args, demo_probe if args.demo else probe)
        if args.demo:
            seed_demo(monitor.nodes, args.interval)
        if args.studio:
            from studio import serve
            await serve(monitor, args)
            return
        if screen is None:
            await monitor.once()
            print_nodes(monitor, args)
        else:
            await Dashboard(monitor, args).run(screen)

    if args.studio:
        try:
            asyncio.run(run())
        except (ImportError, OSError):
            print("无法启动 Studio。请检查安装文件是否完整，以及本机回环地址是否可监听。", file=sys.stderr)
            return 1
        return 0

    interactive = (not (args.once or args.debug) and sys.stdin.isatty() and sys.stdout.isatty()
                   and os.environ.get("TERM") not in {None, "", "dumb"})
    if interactive:
        try:
            curses.setupterm()
        except curses.error:
            interactive = False
    if interactive:
        curses.wrapper(lambda screen: asyncio.run(run(screen)))
    else:
        asyncio.run(run())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
