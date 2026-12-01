"""Read another process's CPU time from outside it, standard library only.

The saturation mode reads the gateway's CPU this way so the product
needs no route, flag or hook for the benchmark.

- Linux: `utime + stime` from `/proc/<pid>/stat`, in clock ticks
  (`SC_CLK_TCK`, usually 100 per second, so 10 ms resolution).
- macOS: `ps -o time= -p <pid>`, user plus system time in centiseconds.

Both count every thread of the process, running or already exited, in
user and kernel mode. Neither counts the process's own child
processes: a gateway started with `--workers N` runs its requests in
children, and this reads only the parent. The harness's gateway is one
process with no workers.
"""

import os
import subprocess
import sys


class CpuUnavailable(RuntimeError):
    """This platform has no supported way to read another process's CPU time."""


def method() -> str | None:
    """How `process_cpu_seconds` reads CPU on this platform, or None if it cannot."""
    if sys.platform.startswith("linux"):
        return "/proc/<pid>/stat utime+stime (clock ticks)"
    if sys.platform == "darwin":
        return "ps -o time= (user+system, 10 ms resolution)"
    return None


def parse_proc_stat(text: str, ticks_per_second: int) -> float:
    """CPU seconds (user + system) from the text of `/proc/<pid>/stat`.

    The command name (field 2) is in parentheses and may itself hold
    spaces or parentheses, so fields are counted after the last `)`.
    """
    fields = text[text.rindex(")") + 2 :].split()
    # fields[0] is field 3 (state); utime and stime are fields 14 and 15.
    return (int(fields[11]) + int(fields[12])) / ticks_per_second


def parse_ps_time(text: str) -> float:
    """CPU seconds from a `ps` time column: `[[D-]H:]M:SS[.cc]`; minutes may exceed 59."""
    text = text.strip()
    days = 0
    if "-" in text:
        head, text = text.split("-", 1)
        days = int(head)
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return days * 86400 + seconds


def process_cpu_seconds(pid: int) -> float:
    """User plus system CPU seconds the process `pid` has used so far, all threads."""
    if sys.platform.startswith("linux"):
        with open(f"/proc/{pid}/stat") as handle:
            return parse_proc_stat(handle.read(), os.sysconf("SC_CLK_TCK"))
    if sys.platform == "darwin":
        out = subprocess.run(
            ["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True, check=True
        ).stdout
        return parse_ps_time(out)
    raise CpuUnavailable(f"no way to read another process's CPU time on {sys.platform}")
