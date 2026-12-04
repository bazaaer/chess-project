"""Resource measurements for training and benchmark phases."""

from threading import Event, Thread
from time import perf_counter, process_time

import torch

try:
    import psutil
except ModuleNotFoundError:  # The legacy CSV trainer only requires PyTorch.
    psutil = None

try:
    from pynvml import NVMLError
except ImportError:
    NVML_ERRORS = ()
else:
    NVML_ERRORS = (NVMLError,)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Measurements:
    """Sample process-tree RSS/CPU and optional NVML GPU utilization."""

    def __init__(self, device=None):
        self.device = device or torch.device("cpu")
        self.gpu = self.device.type == "cuda"
        self.process = psutil.Process() if psutil else None
        self.stop = Event()
        self.peak_rss = None
        self.cpu_initial = {}
        self.cpu_last = {}
        self.gpu_samples = []
        self.gpu_sampling = self.gpu
        self.report = {}

    def sample(self, initial=False):
        if self.process is not None:
            rss = 0
            for proc in (self.process, *self.process.children(recursive=True)):
                try:
                    rss += proc.memory_info().rss
                    if proc.pid != self.process.pid:
                        key = (proc.pid, proc.create_time())
                        times = proc.cpu_times()
                        cpu = times.user + times.system
                        self.cpu_initial.setdefault(key, cpu if initial else 0)
                        self.cpu_last[key] = cpu
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.peak_rss = max(self.peak_rss or 0, rss)
        if self.gpu_sampling and not initial:
            try:
                self.gpu_samples.append(torch.cuda.utilization(self.device))
            except (AttributeError, RuntimeError, ImportError, OSError) + NVML_ERRORS:
                self.gpu_sampling = False

    def poll(self):
        while not self.stop.wait(0.1):
            self.sample()

    def __enter__(self):
        synchronize(self.device)
        if self.gpu:
            torch.cuda.reset_peak_memory_stats(self.device)
        self.sample(initial=True)
        self.cpu_start = process_time()
        self.start = perf_counter()
        self.thread = Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        try:
            synchronize(self.device)
            duration = perf_counter() - self.start
            cpu = process_time() - self.cpu_start
        finally:
            self.stop.set()
            self.thread.join()
        self.sample()
        cpu += sum(value - self.cpu_initial[key] for key, value in self.cpu_last.items())
        self.report = {
            "seconds": duration,
            "cpu_percent_one_core": 100 * cpu / duration if duration else None,
            "peak_rss_bytes": self.peak_rss,
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.gpu else None,
            "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if self.gpu else None,
            "gpu_utilization_pct": (sum(self.gpu_samples) / len(self.gpu_samples)
                                    if self.gpu_samples else None),
            "gpu_utilization_samples": len(self.gpu_samples),
        }
