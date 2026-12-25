"""Single-pass RGB codec fine-tuning with frozen training-only downstream losses."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import augment, cache, save, setup
from .dense import resize
from .det import detector
from .eval_dense import models
from .net import Hybrid
from .prior import Perceptual
from .protocol import RATES, TASKS
from .train import validation


class Criteria:
    def __init__(self):
        self.dense = {
            k: models(k, [f"runs/{k}1/model.pt"])[0] for k in ("suim", "usod")
        }
        self.net = detector(False)
        cp = torch.load("runs/ruod1/model.pt", map_location="cpu", weights_only=True)
        self.net.load_state_dict(cp["model"])
        self.net.requires_grad_(False).eval()
        self.vgg = Perceptual().cuda()
        self.mean = torch.tensor(self.net.transform.image_mean, device="cuda")[
            None, :, None, None
        ]
        self.std = torch.tensor(self.net.transform.image_std, device="cuda")[
            None, :, None, None
        ]

    def boxes(self, x):
        z = (resize(x, (320, 448)) - self.mean) / self.std
        pyramid = list(self.net.backbone(z).values())
        obj = self.net.rpn.head(pyramid)[0]
        return [
            (F.normalize(f.float(), dim=1), o.float().sigmoid())
            for f, o in zip(pyramid[:4], obj[:4])
        ]

    def task_loss(self, x, y, gt, task):
        if task == "ruod":
            with torch.no_grad():
                targets = self.boxes(x)
            actual = self.boxes(y)
            loss = 0
            for (a, o), (b, p) in zip(targets, actual):
                roi = resize(gt[:, None].float(), o.shape[-2:])[:, 0]
                weight = 1 + 2 * roi + 6 * o.amax(1)
                loss += (
                    (1 - (a * b).sum(1) + 2 * (o - p).square().mean(1)) * weight
                ).mean()
            return loss / 4
        net = self.dense[task]
        with torch.no_grad():
            truth = net(resize(x, (252, 336)))
        z = net(resize(y, (252, 336)))
        kl = (
            F.kl_div(
                (z / 1.8).log_softmax(1), (truth / 1.8).softmax(1), reduction="none"
            )
            .sum(1)
            .mean()
        )
        ce = F.cross_entropy(resize(z, gt.shape[-2:]), gt)
        return kl + 0.2 * ce


def forward(net, x, gain):
    m = net.core
    y = net.analysis(x)
    z = m.h_a(y)
    zh = m.entropy_bottleneck(z, training=False)[0]
    zp = m.entropy_bottleneck(z, training=True)[1]
    sigma, mu = m.h_s(zh + (z - z.detach())).chunk(2, 1)
    v = (y - mu) * gain
    hard = v.round()
    res = (v + (hard - v).detach()) / gain
    sigma = net.conditional(sigma, res.detach()) * gain
    yp = m.gaussian_conditional(v, sigma, training=True)[1]
    rate = -(yp.log2().sum() + zp.log2().sum()) / (x.numel() / 3)
    with torch.autocast("cuda", torch.bfloat16):
        out, align = net.synthesis(mu + res)
    return out, rate, align


def train(args):
    rate = args.rate
    out = Path(f"runs/joint{rate}")
    setup(1707 + rate)
    net = Hybrid().cuda()
    net.load_state_dict(
        torch.load(f"runs/mix{rate}/model.pt", map_location="cpu", weights_only=True)[
            "model"
        ]
    )
    net.train()
    net.prior.eval()
    losses = Criteria()
    datasets = {task: cache(task) for task in TASKS}
    val = torch.load("data/suim.pt", map_location="cpu", mmap=True, weights_only=True)[
        "batch"
    ][:96].permute(0, 3, 1, 2)
    groups = [
        dict(
            params=[
                p
                for n, p in net.named_parameters()
                if n.startswith("core.") == core and p.requires_grad
            ],
            lr=lr,
        )
        for core, lr in [(True, 1e-5), (False, 6e-5)]
    ]
    opt = torch.optim.Adam(groups, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-6)
    step = 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        assert ck["steps"] == args.steps
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda"])
        step = ck["step"]
    start = time.time()
    print(args)
    for i in range(step + 1, args.steps + 1):
        task = TASKS[(i - 1) % 3]
        corpus = datasets[task]
        batch = corpus[torch.randint(len(corpus), (8,))].cuda()
        x, gt = augment(batch, (192, 256), colour=0.05, crop=0.3)
        fg = (gt != 0) & (gt != 2) & (gt != 7) if task == "suim" else (gt != 0)
        w = 1 + 1.5 * fg[:, None].float()
        w = w / w.mean()
        opt.zero_grad(set_to_none=True)
        gain = torch.empty((len(x), 1, 1, 1), device=x.device).uniform_(0.67, 1.86)
        y, bpp, align = forward(net, x, gain)
        pix = (((x - y) ** 2) * w).mean() * 255**2
        with torch.autocast("cuda", torch.bfloat16):
            per = losses.vgg(x, y).mean()
            task_loss = losses.task_loss(x, y, gt, task)
        loss = bpp + rate * 1e-4 * (pix + align + 6 * per) + 0.18 * task_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i <= 3 or i % 100 == 0 or i == args.steps:
            row = dict(
                step=i,
                steps=args.steps,
                sec=time.time() - start,
                task=task,
                rate=bpp.item(),
                pix=pix.item(),
                loss=loss.item(),
                downstream=task_loss.item(),
            )
            if i % 1000 == 0 or i == args.steps:
                row["val_bpp_est"], row["val_psnr"] = validation(net, val)
                net.train()
                net.prior.eval()
                d = dict(lam=rate, step=i, steps=args.steps, model=net.state_dict())
                save(
                    dict(
                        **d,
                        opt=opt.state_dict(),
                        sched=sched.state_dict(),
                        rng=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(),
                    ),
                    out / "last.pt",
                )
                if i == args.steps:
                    save(d, out / "model.pt")
            print(json.dumps(row))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rate", type=int, choices=RATES)
    p.add_argument("--steps", type=int, default=12000)
    train(p.parse_args())
