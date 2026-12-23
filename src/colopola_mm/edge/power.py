"""
Hardware Power Monitor for AMD Xilinx Kria KV260 (INA260 via Linux hwmon).

Gracefully degrades to None fields when executed on a non-KV260 host (e.g., Windows PC).
"""

import glob
import os
import threading
import time
from typing import Dict, List, Optional


def find_ina260_hwmon() -> Optional[str]:
    for hwmon_dir in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        name_path = os.path.join(hwmon_dir, "name")
        try:
            with open(name_path, "r", encoding="utf-8") as f:
                if "ina260" in f.read().strip().lower():
                    return hwmon_dir
        except OSError:
            continue
    return None


def _read_int(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except OSError:
        return None


class INA260PowerMonitor:
    """Context manager sampling KV260 board power (W), voltage (V), and current (A) at 50 Hz."""

    def __init__(self, interval_s: float = 0.02):
        self.interval_s = interval_s
        self.hwmon_dir = find_ina260_hwmon()
        self.available = self.hwmon_dir is not None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._power_w: List[float] = []
        self._volt_v: List[float] = []
        self._curr_a: List[float] = []
        self._t0: float = 0.0
        self._t1: float = 0.0
        self.stats: Dict[str, Optional[float]] = {}

    def _poll_loop(self) -> None:
        p_path = os.path.join(self.hwmon_dir, "power1_input")
        v_path = os.path.join(self.hwmon_dir, "in1_input")
        c_path = os.path.join(self.hwmon_dir, "curr1_input")
        while not self._stop_event.is_set():
            p_uw = _read_int(p_path)
            if p_uw is not None:
                self._power_w.append(p_uw / 1e6)
            v_mv = _read_int(v_path)
            if v_mv is not None:
                self._volt_v.append(v_mv / 1e3)
            c_ma = _read_int(c_path)
            if c_ma is not None:
                self._curr_a.append(c_ma / 1e3)
            self._stop_event.wait(self.interval_s)

    def __enter__(self) -> "INA260PowerMonitor":
        self._power_w.clear()
        self._volt_v.clear()
        self._curr_a.clear()
        self._stop_event.clear()
        self._t0 = time.perf_counter()
        if self.available:
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._t1 = time.perf_counter()
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=1.0)
        elapsed_s = max(self._t1 - self._t0, 1e-9)
        if self.available and self._power_w:
            n = len(self._power_w)
            mean_w = sum(self._power_w) / n
            peak_w = max(self._power_w)
            min_w = min(self._power_w)
            var_w = sum((w - mean_w) ** 2 for w in self._power_w) / max(n, 1)
            std_w = var_w ** 0.5
            mean_v = sum(self._volt_v) / len(self._volt_v) if self._volt_v else None
            mean_a = sum(self._curr_a) / len(self._curr_a) if self._curr_a else None
            self.stats = {
                "available": True,
                "elapsed_s": round(elapsed_s, 4),
                "n_samples": n,
                "mean_w": round(mean_w, 4),
                "peak_w": round(peak_w, 4),
                "min_w": round(min_w, 4),
                "std_w": round(std_w, 4),
                "mean_v": round(mean_v, 4) if mean_v is not None else None,
                "mean_a": round(mean_a, 4) if mean_a is not None else None,
                "total_energy_j": round(mean_w * elapsed_s, 4),
            }
        else:
            self.stats = {
                "available": False,
                "elapsed_s": round(elapsed_s, 4),
                "n_samples": 0,
                "mean_w": None,
                "peak_w": None,
                "min_w": None,
                "std_w": None,
                "mean_v": None,
                "mean_a": None,
                "total_energy_j": None,
            }
