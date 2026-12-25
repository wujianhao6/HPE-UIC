"""Optional encoder-only semantic distortion optimization. No label or teacher side channel."""

import argparse
import time
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F

from .codec import Codec, parse, read_image, to_bgr
from .data import setup
from .eval_dense import models, predict
from .protocol import RATES, ROOTS, images, target


def resize(x, hw):
    return F.interpolate(x, hw, mode="bilinear", align_corners=False)


def guide(nets, x):
    x = resize(x, (480, 640))
    return predict(nets, x).clone()


@torch.no_grad()
def initialize(c, x, cap):
    hw = x.shape[-2:]
    raw = c.encode(x, cap * 0.915)
    _, _, shape, g, _ = parse(raw)
    side, sigma, res = c.analyze(x, shape)
    z = c.net.core.h_a(
        c.net.analysis(
            F.interpolate(x, shape, mode="bicubic", antialias=True).clamp(0, 1)
        )
    ).cpu()
    mean = c.hyper((z - c.medians).round() + c.medians).chunk(2, 1)[1]
    return raw, hw, shape, g, mean.to(x.device), side, sigma, res.to(x.device)


def optimize(c, nets, x, cap, steps):
    # Targets and the hyperprior are determined solely from the input RGB image.
    raw, hw, shape, g, mu, side, sigma, res = initialize(c, x, cap)
    gain = g / 4096
    original = res * gain
    best = raw
    limit = int(hw[0] * hw[1] * cap / 8)
    teacher = guide(nets, x)
    mask = (sigma.to(x.device) * gain > 0.09) | (original.abs() > 0.38)
    delta = torch.zeros_like(original, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.085)
    min_dist = float("inf")
    sigma_cpu = sigma
    sigma = (sigma.float().to(x.device) * gain).clamp_min(0.11)

    def bits(v):
        a = (v + 0.5) / (1.41421356 * sigma)
        b = (v - 0.5) / (1.41421356 * sigma)
        return -((a.erf() - b.erf()) * 0.5).clamp_min(1e-7).log2().sum()

    base_bits = bits(original.round())
    slack = max(0, (limit - len(raw) - 4) * 8)
    for i in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        u = original + delta * mask
        quant = u + (u.round() - u).detach()
        latent = quant / gain + mu
        out = c.net.synthesis(latent)[0]
        hw_net = [(294, 392), (378, 504)][i % 2]
        clean = resize(teacher, hw_net)
        inputs = resize(out, hw_net)
        with torch.autocast("cuda", torch.bfloat16):
            logit = nets[i % len(nets)](inputs)
        target_probs = (clean / 1.6).softmax(1)
        kl = (
            F.kl_div((logit / 1.6).log_softmax(1), target_probs, reduction="none")
            .sum(1)
            .mean()
        )
        diff = F.mse_loss(out, resize(x, shape))
        cost = bits(quant)
        distortion = kl + 5 * diff
        loss = distortion + 0.9 * F.relu(
            cost - base_bits - slack
        ) / base_bits.clamp_min(100)
        if i == steps or i % 3 == 0:
            with torch.no_grad():
                # Score each feasible candidate on the same teacher and spatial grid.
                candidate = c.pack(
                    hw, shape, (side, sigma_cpu, quant.detach().cpu() / gain), g
                )
                if len(candidate) <= limit:
                    v = resize(out, (378, 504))
                    with torch.autocast("cuda", torch.bfloat16):
                        z = sum(m(v) for m in nets) / len(nets)
                    t = resize(teacher, (378, 504))
                    score = (
                        F.kl_div(
                            (z / 1.6).log_softmax(1),
                            (t / 1.6).softmax(1),
                            reduction="none",
                        )
                        .sum(1)
                        .mean()
                        + 5 * diff
                    )
                    if float(score) < min_dist:
                        min_dist = float(score)
                        best = candidate
        if i < steps:
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-1.4, 1.4)
    return best


def main(a):
    setup(2026)
    torch.backends.cudnn.allow_tf32 = False
    nets = models(a.task)
    codec = Codec(f"runs/mix{a.rate}/model.pt")
    dst = Path(f"runs/guided{a.rate}/{a.task}")
    dst.mkdir(exist_ok=True, parents=True)
    cap = target(a.task, a.rate)["bpp"]
    t = time.time()
    names = images(a.task)
    for i, n in enumerate(names):
        p = ROOTS[a.task] / n
        stream = dst / (p.stem + ".hpe")
        png = dst / (p.stem + ".png")
        if stream.exists() and png.exists():
            continue
        x = read_image(p, "cuda")
        stream.write_bytes(optimize(codec, nets, x, cap, a.steps))
        out = codec.decode(stream.read_bytes())
        if not cv2.imwrite(str(png), to_bgr(out)):
            raise IOError(png)
        if i % 10 == 0 or i + 1 == len(names):
            print(
                i + 1,
                len(names),
                round(time.time() - t, 2),
                stream.stat().st_size * 24 / x.numel(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rate", type=int, choices=RATES)
    p.add_argument("--steps", type=int, default=18)
    p.add_argument("--task", choices=["suim", "usod"], default="suim")
    main(p.parse_args())
