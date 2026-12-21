"""Lightweight stdlib-only Linux host health guard for Dell i7-7600U pre-render checks.

Checks:
  1. Free disk space on output_dir (default min 10.0 GB).
  2. Available RAM via /proc/meminfo (default min 2.0 GB).
  3. CPU temperature via /sys/class/thermal/thermal_zone*/temp
     (default warn >= 80.0 C, block >= 90.0 C; gracefully 'unavailable' on WSL/VMs).
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

HealthStatus = Literal["ok", "warn", "blocked"]
TempStatus = Literal["ok", "warn", "blocked", "unavailable"]

_BYTES_PER_GB = 1024.0 ** 3
_KB_PER_GB = 1024.0 ** 2


@dataclass
class HostHealthReport:
    status: HealthStatus
    can_render: bool
    output_dir: str
    disk_free_gb: float
    disk_total_gb: float
    min_disk_gb: float
    disk_ok: bool
    ram_available_gb: float | None
    ram_total_gb: float | None
    min_ram_gb: float
    ram_ok: bool
    cpu_temp_c: float | None
    cpu_temp_status: TempStatus
    warn_temp_c: float
    block_temp_c: float
    warnings: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_meminfo_gb(meminfo_path: Path) -> tuple[float | None, float | None]:
    """Parse MemAvailable (or MemFree fallback) and MemTotal in GB from /proc/meminfo."""
    if not meminfo_path.is_file():
        return None, None
    try:
        text = meminfo_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, None

    vals_kb: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            key = parts[0][:-1]
            try:
                vals_kb[key] = int(parts[1])
            except ValueError:
                continue

    total_kb = vals_kb.get("MemTotal")
    avail_kb = vals_kb.get("MemAvailable", vals_kb.get("MemFree"))
    avail_gb = round(avail_kb / _KB_PER_GB, 2) if avail_kb is not None else None
    total_gb = round(total_kb / _KB_PER_GB, 2) if total_kb is not None else None
    return avail_gb, total_gb


def _read_cpu_temp_c(thermal_root: Path) -> float | None:
    """Read maximum plausible CPU thermal zone temperature in Celsius, or None if unavailable."""
    if not thermal_root.is_dir():
        return None
    readings: list[float] = []
    preferred: list[float] = []
    try:
        zones = sorted(thermal_root.glob("thermal_zone*"))
    except OSError:
        return None

    for zone in zones:
        temp_file = zone / "temp"
        if not temp_file.is_file():
            continue
        try:
            raw_val = temp_file.read_text(encoding="utf-8", errors="replace").strip()
            val = float(raw_val)
        except (OSError, ValueError):
            continue
        # Linux thermal sysfs reports millidegrees Celsius (e.g. 54000 -> 54.0 C)
        temp_c = val / 1000.0 if val > 200.0 else val
        if not (-20.0 <= temp_c <= 130.0):
            continue
        readings.append(temp_c)

        type_file = zone / "type"
        try:
            ztype = type_file.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            ztype = ""
        if any(tok in ztype for tok in ("x86_pkg_temp", "coretemp", "cpu", "tctl", "k10temp", "acpitz")):
            preferred.append(temp_c)

    if preferred:
        return round(max(preferred), 1)
    if readings:
        return round(max(readings), 1)
    return None


def check_host_health(
    *,
    output_dir: Path | str = Path("output"),
    min_disk_gb: float = 10.0,
    min_ram_gb: float = 2.0,
    warn_temp_c: float = 80.0,
    block_temp_c: float = 90.0,
    meminfo_path: Path = Path("/proc/meminfo"),
    thermal_root: Path = Path("/sys/class/thermal"),
) -> HostHealthReport:
    """Inspect disk space, available RAM, and CPU temperature for safe rendering."""
    target = Path(output_dir)
    probe_path = target
    while not probe_path.exists() and probe_path.parent != probe_path:
        probe_path = probe_path.parent

    usage = shutil.disk_usage(probe_path)
    disk_free_gb = round(usage.free / _BYTES_PER_GB, 2)
    disk_total_gb = round(usage.total / _BYTES_PER_GB, 2)
    disk_ok = disk_free_gb >= min_disk_gb

    ram_avail_gb, ram_total_gb = _read_meminfo_gb(meminfo_path)
    ram_ok = True if ram_avail_gb is None else (ram_avail_gb >= min_ram_gb)

    cpu_temp_c = _read_cpu_temp_c(thermal_root)
    warnings: list[str] = []
    blockers: list[str] = []

    if not disk_ok:
        blockers.append(
            f"Low disk space on {probe_path}: {disk_free_gb:.2f} GB free (min {min_disk_gb:.1f} GB)."
        )
    elif disk_free_gb < min_disk_gb * 1.5:
        warnings.append(
            f"Disk space getting tight on {probe_path}: {disk_free_gb:.2f} GB free."
        )

    if ram_avail_gb is None:
        warnings.append("Available RAM sensor unavailable (/proc/meminfo not readable).")
    elif not ram_ok:
        blockers.append(
            f"Low available RAM: {ram_avail_gb:.2f} GB free (min {min_ram_gb:.1f} GB)."
        )

    if cpu_temp_c is None:
        cpu_temp_status: TempStatus = "unavailable"
    elif cpu_temp_c >= block_temp_c:
        cpu_temp_status = "blocked"
        blockers.append(
            f"CPU temperature too high: {cpu_temp_c:.1f}°C (render block threshold {block_temp_c:.1f}°C)."
        )
    elif cpu_temp_c >= warn_temp_c:
        cpu_temp_status = "warn"
        warnings.append(
            f"CPU temperature elevated: {cpu_temp_c:.1f}°C (warn threshold {warn_temp_c:.1f}°C)."
        )
    else:
        cpu_temp_status = "ok"

    if blockers:
        status: HealthStatus = "blocked"
        can_render = False
    elif warnings:
        status = "warn"
        can_render = True
    else:
        status = "ok"
        can_render = True

    return HostHealthReport(
        status=status,
        can_render=can_render,
        output_dir=str(target),
        disk_free_gb=disk_free_gb,
        disk_total_gb=disk_total_gb,
        min_disk_gb=min_disk_gb,
        disk_ok=disk_ok,
        ram_available_gb=ram_avail_gb,
        ram_total_gb=ram_total_gb,
        min_ram_gb=min_ram_gb,
        ram_ok=ram_ok,
        cpu_temp_c=cpu_temp_c,
        cpu_temp_status=cpu_temp_status,
        warn_temp_c=warn_temp_c,
        block_temp_c=block_temp_c,
        warnings=warnings,
        blockers=blockers,
    )
