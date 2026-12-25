"""Repack release examples on the original entropy coding host."""

from pathlib import Path

from hpe.codec import Codec

for k in (16, 10, 32):
    codec = Codec(f"runs/mix{k}/model.pt", "cpu")
    for run, task, pattern in [
        (f"guided{k}", "suim", "*.hpe"),
        (f"mix{k}", "usod", "00002.hpe"),
        (f"mix{k}", "ruod", "000001.hpe"),
    ]:
        dst = Path("examples") / run / task
        dst.mkdir(parents=True, exist_ok=True)
        for src in sorted((Path("runs") / run / task).glob(pattern)):
            (dst / src.name).write_bytes(codec.portable(src.read_bytes()))
        print(run, task)
