"""Print current processes and the last useful status line for each tmux job."""

import json
from datetime import datetime, timezone
from pathlib import Path

print(datetime.now(timezone.utc).isoformat(timespec="seconds"))
for f in sorted(Path("logs").glob("*.exit")):
    name = f.stem
    status = f.read_text().strip()
    log = f.with_suffix(".log")
    last = (
        log.read_text(errors="replace").strip().splitlines()[-1]
        if log.is_file() and log.stat().st_size
        else ""
    )
    if last.startswith("{"):
        try:
            row = json.loads(last)
            if "step" in row:
                last = f"{row['step']} / {row['steps']}   loss {row['loss']:.5f}"
            elif "epoch" in row:
                last = f"epoch {row['epoch']}"
        except ValueError:
            pass
    if status == "running" and last.startswith("20") and " GPU=" in last:
        last = "waiting for inputs"
    print(f"{name:26s} {status:8s} {last[:90]}")
