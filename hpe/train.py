"""Multi-dataset training and the original SUIM-only schedule, with independent rate models."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import augment, cache, save, setup
from .net import Hybrid
from .prior import Perceptual


@torch.no_grad()
def validation(net, v):
    net.eval()
    scores = []
    for sub in v.split(8):
        x = sub[:, :3].cuda().float() / 255
        x = F.interpolate(x, (192, 256), mode="bilinear", antialias=True)
        y, r, _ = net(x)
        scores.append(torch.stack((r, -10 * (y - x).square().mean().log10())))
    return torch.stack(scores).mean(0).tolist()


def batch(datasets, mixed, step=0, seed=0):
    if mixed:
        x = torch.cat(
            [d[torch.randint(len(d), (n,))] for d, n in zip(datasets, [6, 5, 5])]
        ).cuda()
    else:
        # Shuffle once per epoch and drop only the incomplete tail.
        data = datasets[0]
        epoch, j = divmod(step, len(data) // 16)
        order = torch.randperm(
            len(data), generator=torch.Generator().manual_seed(seed + epoch)
        )
        x = data[order[j * 16 : (j + 1) * 16]].cuda()
    x, gt = augment(
        x, (128, 192), colour=0.04 if mixed else 0, crop=0.42 if mixed else 0
    )
    weights = torch.ones_like(gt, dtype=torch.float)
    if mixed:
        weights[:6] += (gt[:6] != 0) & (gt[:6] != 2) & (gt[:6] != 7)
        weights[6:] += gt[6:].float()
        weights = weights / weights.mean()
    return x, weights[:, None]


def train(a):
    setup(441 + a.lam)
    path = Path("runs") / a.name
    path.mkdir(parents=True, exist_ok=True)
    if (path / "last.pt").exists() and not a.resume:
        raise FileExistsError("resume or use another run name")
    datasets = [cache(t) for t in (["suim", "ruod", "usod"] if a.mixed else ["suim"])]
    val = torch.load("data/suim.pt", mmap=True, map_location="cpu", weights_only=True)[
        "batch"
    ][:96].permute(0, 3, 1, 2)
    net = Hybrid().cuda()
    cp = torch.load("runs/prior.pt", map_location="cpu", weights_only=True)
    print("prior", cp["step"])
    net.prior.load_state_dict(cp["prior"])
    perceptual = Perceptual().cuda()
    opt = torch.optim.Adam(
        [
            dict(
                params=[
                    p
                    for n, p in net.named_parameters()
                    if n.startswith("core.") and p.requires_grad
                ],
                lr=2e-5 if a.mixed else 1e-4,
            ),
            dict(
                params=[
                    p
                    for n, p in net.named_parameters()
                    if not n.startswith("core.") and p.requires_grad
                ],
                lr=0.0001,
            ),
        ],
        fused=True,
    )
    steps = a.steps or 2000 * (len(datasets[0]) // 16)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        opt, [int(steps * 0.65), int(steps * 0.9)], gamma=0.3
    )
    start = 0
    if a.resume:
        ck = torch.load(path / "last.pt", weights_only=True, map_location="cpu")
        if (ck["steps"], ck["lam"], ck["mixed"]) != (steps, a.lam, a.mixed):
            raise ValueError("different schedule")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["scheduler"])
        start = ck["step"]
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck
    interval = 500 if a.mixed else (len(datasets[0]) // 16) * 20
    print(a, steps)
    t = time.time()
    for i in range(start + 1, steps + 1):
        net.train()
        net.prior.eval()
        x, w = batch(datasets, a.mixed, i - 1, 441 + a.lam)
        opt.zero_grad(set_to_none=True)
        y, r, ali = net(x)
        pix = (w * (x - y).square()).mean() * 255**2
        with torch.autocast("cuda", torch.bfloat16):
            feat = perceptual(x, y)
            per = (feat * F.avg_pool2d(w, 4)).mean()
        loss = r + a.lam * 1e-4 * (pix + ali + per)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if i % 100 == 0 or i in [start + 1, steps] or i % interval == 0:
            row = dict(
                step=i,
                steps=steps,
                sec=round(time.time() - t, 2),
                rate=float(r.detach()),
                pix=float(pix.detach()),
                align=float(ali.detach()),
                vgg=float(per.detach()),
                loss=float(loss.detach()),
            )
            if i % interval == 0 or i == steps:
                row["val_bpp_est"], row["val_psnr"] = validation(net, val)
            print(json.dumps(row))
        if i % interval == 0 or i == steps:
            data = dict(
                step=i, steps=steps, model=net.state_dict(), lam=a.lam, mixed=a.mixed
            )
            save(
                dict(
                    **data,
                    opt=opt.state_dict(),
                    scheduler=scheduler.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
                path / "last.pt",
            )
            save(data, path / ("model.pt" if i == steps else "interim.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("lam", type=int, choices=[10, 16, 32, 75, 150])
    p.add_argument("--steps", type=int)
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
