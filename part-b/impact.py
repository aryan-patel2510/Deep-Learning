"""Record activity, timing and estimated operational emissions for individual runs."""

import csv
import json
import os
import platform
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import psutil

GRID_FACTOR = 130.96
GRID_SOURCE = (
    "UK DESNZ 2026 conversion factors, UK electricity generated, annual factor "
    "(2025 grid data). https://www.gov.uk/government/publications/"
    "greenhouse-gas-reporting-conversion-factors-2026"
)


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        yield Path(temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, data):
    with atomic_path(path) as temporary:
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def write_csv(path, rows):
    if rows:
        with atomic_path(path) as temporary, temporary.open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def cpu_name():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0]
    return platform.processor() or platform.machine()


def add_energy_arguments(parser):
    # 35 W CPU and 5 W memory match the central Apple-laptop ratings in environmental/assumptions.json,
    # so Part B estimates use the same power inputs as Parts A and C2.
    parser.add_argument("--cpu-w", type=float, default=35)
    parser.add_argument("--gpu-w", type=float, default=60)
    parser.add_argument("--ram-w", type=float, default=5)
    parser.add_argument("--pue", type=float, default=1.0)
    parser.add_argument(
        "--grid-intensity", type=float, default=GRID_FACTOR, help="g CO2e per kWh"
    )
    parser.add_argument("--grid-source", default=GRID_SOURCE)
    parser.add_argument("--gpu-util-fallback", type=float, default=0.5)
    parser.add_argument(
        "--energy-uncertainty",
        type=float,
        default=0.30,
        help="Fractional engineering sensitivity around the energy estimate.",
    )
    parser.add_argument(
        "--grid-uncertainty",
        type=float,
        default=0.25,
        help="Fractional sensitivity around the electricity carbon factor.",
    )


class GpuSampler:
    def __init__(self, gpu_index):
        self.index = gpu_index
        self.stop_event = threading.Event()
        self.samples = []
        self.thread = None

    def start(self):
        if self.index is not None:
            self.thread = threading.Thread(target=self._sample, daemon=True)
            self.thread.start()

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                value = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        str(self.index),
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=2,
                    text=True,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self.samples.append(float(value.strip()) / 100)
            except (OSError, ValueError, subprocess.SubprocessError):
                break
            if self.stop_event.wait(2):
                break

    def finish(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()


class Run:
    def __init__(self, args, name, part, phase, seed, **metadata):
        self.args = args
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:10]
        self.path = args.output / "run_log" / f"{self.id}.json"
        self.process = psutil.Process()
        self.sampler = GpuSampler(args.gpu_index)
        self.work_started = None
        self.record = {
            "id": self.id,
            "part": part,
            "task": "five_class",
            "experiment": name,
            "phase": phase,
            "seed": seed,
            "requested_run_type": args.run_type,
            "run_type": args.run_type,
            "purpose": args.purpose or f"{phase}: {name}",
            "rerun_reason": args.rerun_reason,
            "status": "running",
            "completed_epochs": 0,
            "stopped_epoch": None,
            "validation_macro_f1": None,
            "test_macro_f1": None,
            "batch_size": args.batch_size,
            "cache_reused": False,
            "checkpoint_reused": False,
            "hardware": args.hardware,
            "energy_method": "engineering_estimate_v1",
            "cpu_w_assumed": args.cpu_w,
            "gpu_w_assumed": args.gpu_w,
            "ram_w_assumed": args.ram_w,
            "pue_assumed": args.pue,
            "carbon_intensity_gco2e_per_kwh": args.grid_intensity,
            "carbon_intensity_source": args.grid_source,
            "energy_sensitivity": args.energy_uncertainty,
            "grid_sensitivity": args.grid_uncertainty,
            **metadata,
        }

    def __enter__(self):
        self.record["started_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(self.path, self.record)
        self.started = time.perf_counter()
        self.start_cpu = self.process.cpu_times()
        self.sampler.start()
        return self

    def begin_work(self):
        self.work_started = time.perf_counter()

    def __exit__(self, exc_type, error, traceback):
        elapsed = time.perf_counter() - self.started
        cpu = self.process.cpu_times()
        self.sampler.finish()
        args = self.args
        cpu_seconds = cpu.user + cpu.system - self.start_cpu.user - self.start_cpu.system
        cpu_util = min(1.0, max(0.0, cpu_seconds) / max(elapsed * args.logical_cpus, 1e-9))
        if args.gpu_index is None:
            gpu_util = 0.0
            gpu_source = "cpu_run"
        elif self.sampler.samples:
            gpu_util = sum(self.sampler.samples) / len(self.sampler.samples)
            gpu_source = "nvidia_smi_device_utilization"
        else:
            gpu_util = args.gpu_util_fallback
            gpu_source = "assumed_utilization"
        kwh = (
            elapsed
            * (args.cpu_w * cpu_util + args.gpu_w * gpu_util + args.ram_w)
            * args.pue
            / 3_600_000
        )
        emissions = kwh * args.grid_intensity / 1000
        self.record.update(
            ended_utc=datetime.now(timezone.utc).isoformat(),
            runtime_s=elapsed,
            fixed_runtime_s=(
                min(elapsed, self.work_started - self.started) if self.work_started else elapsed
            ),
            cpu_utilization=cpu_util,
            gpu_utilization=gpu_util,
            gpu_utilization_source=gpu_source,
            gpu_samples=len(self.sampler.samples),
            energy_kwh=kwh,
            energy_low_kwh=kwh * (1 - args.energy_uncertainty),
            energy_high_kwh=kwh * (1 + args.energy_uncertainty),
            emissions_kgco2e=emissions,
            emissions_low_kgco2e=emissions
            * (1 - args.energy_uncertainty)
            * (1 - args.grid_uncertainty),
            emissions_high_kgco2e=emissions
            * (1 + args.energy_uncertainty)
            * (1 + args.grid_uncertainty),
        )
        if exc_type is not None:
            self.record.update(
                run_type="failed",
                status="interrupted" if issubclass(exc_type, KeyboardInterrupt) else "failed",
                error=repr(error),
            )
        elif self.record["status"] == "running":
            self.record["status"] = "completed"
        write_json(self.path, self.record)


def read_logs(output, include_smoke=False):
    directories = [output / "run_log"]
    if include_smoke:
        directories.append(output / "smoke" / "run_log")
    return sorted(
        (
            json.loads(path.read_text(encoding="utf-8"))
            for directory in directories
            for path in directory.glob("*.json")
        ),
        key=lambda record: record["started_utc"],
    )
