"""Second encoder pass using native-resolution teacher agreement and soft foreground IoU.

Requires RGB input, a valid first-pass bitstream, and frozen RGB networks.
Only the selected, self-contained bitstream is delivered to the decoder.
"""

import argparse
import time
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F

from .codec import Codec, read_image, to_bgr
from .data import setup
from .eval_dense import models
from .guided import guide, resize
from .protocol import ROOTS, images, target


def semantic(z, ref):
    q = (ref / 1.35).softmax(1)
    log = (z / 1.35).log_softmax(1)
    kl = F.kl_div(log, q, reduction="none").sum(1).mean()
    active = [1] if z.shape[1] == 2 else [5, 6, 3, 4, 1]
    p = log.exp()[:, active]
    q = q[:, active]
    # Weight small objects equally when the teacher is sufficiently confident.
    mass = q.sum((2, 3))
    w = (mass / (mass + 100)) * q.amax((2, 3))
    dist = (p - q).square().sum((2, 3)) / (
        p.square().sum((2, 3)) + q.square().sum((2, 3)) + 1
    )
    return kl + 0.19 * (dist * w).sum() / w.sum().clamp_min(0.2)


def resize_logits(nets, y, hw, flip):
    v = resize(y, hw)
    if flip:
        v = v.flip(3)
    with torch.autocast("cuda", torch.bfloat16):
        pred = sum(n(v) for n in nets) / len(nets)
    return pred.flip(3) if flip else pred


def refine(codec, nets, x, cap, raw, steps):
    limit = int(x.shape[-1] * x.shape[-2] * cap / 8)
    assert len(raw) <= limit
    y, (hw, shape, g, zh, side, res) = codec.unpack(raw)
    assert tuple(x.shape[-2:]) == hw
    mu = (y - res).cuda()
    gain = g / 4096.0
    sigma = codec.stable_hyper(zh.double()).chunk(2, 1)[0]
    scale = (sigma.cuda().float() * gain).clamp_min(0.11)
    start = (res.cuda() * gain).round()
    mask = (scale > 0.115) | (start.abs() > 0)
    ref = guide(nets, x)
    rgb = resize(x, shape)

    # Optimize only transmitted integer residuals. Keep the shared hyperprior fixed.
    def bits(v):
        a = (v + 0.5) / (1.41421356 * scale)
        b = (v - 0.5) / (1.41421356 * scale)
        return -((a.erf() - b.erf()) * 0.5).clamp_min(1e-7).log2().sum()

    rate0 = bits(start)
    slack = 8 * max(0, limit - len(raw) - 6)
    off = torch.zeros_like(start, requires_grad=True)
    opt = torch.optim.Adam([off], lr=0.118)
    score = float("inf")
    best = raw
    for i in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        u = start + off * mask
        hard = u.round()
        # Decay the relaxation during the final third of the search.
        alpha = min(1.0, i / (0.67 * steps))
        quant = u + alpha * (hard - u).detach()
        out = codec.net.synthesis(mu + quant / gain)[0]
        grid = ((378, 504), (462, 616), (294, 392))[i % 3]
        z = resize_logits([nets[i % len(nets)]], out, grid, i % 4 >= 2)
        err = semantic(z, resize(ref, grid))
        rate = bits(quant)
        loss = (
            err
            + 4.5 * F.mse_loss(out, rgb)
            + 0.6 * F.relu(rate - rate0 - slack) / rate0.clamp_min(100)
        )
        if i == 0 or (i >= 5 and i % 4 == 0) or i == steps:
            with torch.no_grad():
                v = hard.detach()
                # Backtrack the least reliable symbol changes when the cap is exceeded.
                for radius in (0.5, 0.72, 0.95):
                    if radius > 0.5:
                        v = torch.where(off.abs() > radius, hard, start)
                    if i and torch.equal(v, start):
                        break
                    test = (
                        raw
                        if i == 0
                        else codec.pack(hw, shape, (side, sigma, v.cpu() / gain), g)
                    )
                    if len(test) > limit:
                        continue
                    img = codec.net.synthesis(mu + v / gain)[0]
                    val = 5 * F.mse_loss(img, rgb)
                    for size in [(378, 504), (462, 616)]:
                        val += 0.5 * semantic(
                            resize_logits(nets, img, size, False), resize(ref, size)
                        )
                    if float(val) < score:
                        score, best = float(val), test
                    break
        if i < steps:
            loss.backward()
            opt.step()
            with torch.no_grad():
                off.clamp_(-1.55, 1.55)
    return best


def main(a):
    setup(26)
    torch.backends.cudnn.allow_tf32 = False
    cap = target(a.task, a.rate)["bpp"]
    nets = models(a.task, [f"runs/native_{a.task}{k}/model.pt" for k in (1, 2)])
    codec = Codec(f"runs/mix{a.rate}/model.pt")
    dst = Path(f"runs/balanced{a.rate}/{a.task}")
    dst.mkdir(exist_ok=True, parents=True)
    changed = 0
    t = time.time()
    for i, name in enumerate(images(a.task)):
        file = Path(name).stem + ".hpe"
        src = Path(f"portable/guided{a.rate}/{a.task}") / file
        if not src.exists():
            src = Path(f"runs/guided{a.rate}/{a.task}") / file
        out = dst / file
        png = out.with_suffix(".png")
        if not (out.exists() and png.exists()):
            x = read_image(ROOTS[a.task] / name, "cuda")
            raw = src.read_bytes()
            assert raw[:4] == b"HPE2"
            best = refine(codec, nets, x, cap, raw, a.steps)
            out.write_bytes(best)
            recon = codec.decode(out.read_bytes())
            if not cv2.imwrite(
                str(png), to_bgr(recon), [cv2.IMWRITE_PNG_COMPRESSION, 1]
            ):
                raise IOError(png)
        changed += int(out.read_bytes() != src.read_bytes())
        if i % 20 == 0:
            print(a.task, i + 1, changed, round(time.time() - t, 2))
    print("changed", changed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["suim", "usod"])
    p.add_argument("rate", type=int, choices=[10, 16, 32])
    p.add_argument("--steps", type=int, default=20)
    main(p.parse_args())
