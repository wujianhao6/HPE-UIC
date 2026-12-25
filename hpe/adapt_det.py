"""Additional training-only codec adaptation for the RUOD detector."""

import argparse
import time

import torch
from torch.nn import functional as F

from .data import save, setup
from .det import detection_loader, detector
from .net import load
from .refine import degrade


def train(seed):
    setup(990 + seed)
    model = detector(False)
    checkpoint = torch.load(
        f"runs/ruod{seed}/model.pt", weights_only=True, map_location="cpu"
    )
    assert checkpoint["epoch"] == 12
    model.load_state_dict(checkpoint["model"])
    model.transform.min_size = (448, 512, 576) if seed == 1 else (512, 576, 640)
    model.transform.max_size = 896
    codecs = [load(f"runs/mix{k}/model.pt") for k in (10, 16, 32)]
    loader = detection_loader("train", "original", 10, True)
    opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.0008,
        weight_decay=1e-4,
        momentum=0.9,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(loader) * 3, eta_min=0.00004
    )
    for epoch in range(3):
        t = time.time()
        model.train()
        for i, (images, labels, _) in enumerate(loader):
            xs = [im.cuda(non_blocking=True).float() / 255 for im in images]
            gt = [{k: v.cuda(non_blocking=True) for k, v in l.items()} for l in labels]
            if i % 3 != 2:
                x = torch.cat(
                    [
                        F.interpolate(
                            u[None], (384, 576), mode="bilinear", antialias=True
                        )
                        for u in xs
                    ]
                )
                ys = degrade(
                    codecs[(i // 3 + epoch) % 3],
                    x,
                    [(320, 448), (384, 576), (448, 640)][(i + epoch) % 3],
                )
                xs = [
                    F.interpolate(y[None], size=u.shape[-2:], mode="bilinear")[0]
                    for u, y in zip(xs, ys)
                ]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss = sum(model(xs, gt).values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10, error_if_nonfinite=True
            )
            opt.step()
            sched.step()
            if i % 100 == 0:
                print(epoch + 1, i, len(loader), loss.item(), round(time.time() - t, 2))
        save(
            dict(model=model.state_dict(), epoch=epoch + 13),
            f"runs/ruod{seed}/adapted.pt",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=[1, 2])
    train(parser.parse_args().seed)
