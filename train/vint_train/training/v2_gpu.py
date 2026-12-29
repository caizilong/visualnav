"""GPU monitoring and audit of active stage 1 training intervals."""
import csv
import subprocess
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np


@contextmanager
def gpu_monitor(path, *, append=False):
    """Append samples without a second CSV header when continuing a run."""
    fields = "timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw"
    output_format = "csv,noheader,nounits" if append else "csv,nounits"
    with open(path, "a" if append else "x") as stream:
        proc = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=" + fields,
             "--format=" + output_format, "-lms", "500"], stdout=stream)
        try:
            yield
        finally:
            proc.terminate()
            proc.wait()


def board(path, train):
    """Align the original v2 board timestamps with the recorded training intervals."""
    with path.open() as stream:
        _, *rows = csv.reader(stream)
    active = []
    timezone = ZoneInfo("Asia/Shanghai")
    for row in rows:
        local = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
        timestamp = local.replace(tzinfo=timezone).timestamp()
        if any(m["wall_start"] <= timestamp <= m["wall_end"] for m in train):
            active.append(row[1:])
    if not active:
        raise ValueError("No aligned GPU telemetry for " + str(path))
    values = np.array(active, float)
    return dict(process_lifetime_board_MiB=max(float(row[1]) for row in rows),
                board_MiB=float(values[:, 0].max()), utilization_pct=float(np.median(values[:, 1])),
                peak_C=float(values[:, 2].max()), mean_W=float(values[:, 3].mean()), reads=len(active))
