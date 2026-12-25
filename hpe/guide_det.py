"""Detection-oriented latent optimization. Only the input RGB and a fixed teacher are used."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F

from .codec import Codec, read_image, to_bgr
from .data import setup
from .det import detector
from .protocol import RATES, ROOTS, images, target, within_budget


class Teacher:
    def __init__(self):
        model = detector(False)
        model.load_state_dict(
            torch.load("runs/ruod1/model.pt", map_location="cpu", weights_only=True)[
                "model"
            ]
        )
        self.net = model.eval().requires_grad_(False)
        model.transform.min_size = (544,)
        model.transform.max_size = 832

    def features(self, x, boxes=None):
        m = self.net
        batch, _ = m.transform(list(x))
        with torch.autocast("cuda", torch.bfloat16):
            pyramid = m.backbone(batch.tensors)
            maps = list(pyramid.values())
            rpn, _ = m.rpn.head(maps)
            if boxes is None:
                proposals, _ = m.rpn(batch, pyramid)
                out, _ = m.roi_heads(pyramid, proposals, batch.image_sizes)
                boxes = [out[0]["boxes"][:24].float()]
            if boxes[0].numel():
                roi = m.roi_heads
                f = roi.box_head(roi.box_roi_pool(pyramid, boxes, batch.image_sizes))
                cls, reg = roi.box_predictor(f)
                extra = (F.normalize(f.float(), dim=1), cls.float(), reg.float())
            else:
                extra = None
        return (
            boxes,
            [F.normalize(u.float(), dim=1) for u in maps[:4]],
            [v.float() for v in rpn[:4]],
            extra,
        )

    def distance(self, x, ref):
        boxes, feats, rpns, extra = ref
        _, out, heads, tasks = self.features(x, boxes)
        loss = x.new_zeros(())
        for a, b, c, d in zip(feats, out, rpns, heads):
            heat = 1 + 8 * c.amax(1).sigmoid()
            loss = loss + 0.18 * ((1 - (a * b).sum(1)) * heat).mean()
            loss = (
                loss
                + 0.5 * ((c.sigmoid() - d.sigmoid()).square().mean(1) * heat).mean()
            )
        if extra is not None:
            emb, cls, reg = extra
            labels = cls[:, 1:].argmax(1) + 1
            ids = torch.arange(len(cls), device=cls.device)
            l = F.kl_div(
                (tasks[1] / 1.5).log_softmax(1),
                (cls / 1.5).softmax(1),
                reduction="batchmean",
            )
            b = F.smooth_l1_loss(
                tasks[2].view(len(cls), -1, 4)[ids, labels],
                reg.view(len(cls), -1, 4)[ids, labels],
            )
            loss = loss + 0.1 * l + 0.2 * b + 0.4 * (1 - (emb * tasks[0]).sum(1)).mean()
        return loss


@torch.no_grad()
def guided(c, teacher, x, cap, steps):
    hw = x.shape[-2:]
    # Avoid wasting compute at resolutions much larger than the detector's grid.
    scale = min(896 / max(hw), 1.0, (cap / 0.08) ** 0.5)
    shape = tuple(max(64, 64 * round(v * scale / 64)) for v in hw)
    limit = int(cap * hw[0] * hw[1] / 8)
    ref_shape = tuple(max(1, round(v * min(896 / max(hw), 1.0))) for v in hw)
    ref = teacher.features(F.interpolate(x, ref_shape, mode="bilinear", antialias=True))
    best = None
    while best is None:
        side, sigma, res = c.analyze(x, shape)
        idx = c.zidx(shape)
        from . import _arithmetic as ar

        zh = torch.from_numpy(ar.decode(side, idx, *c.zt)).view(idx.shape) + c.medians
        mean = c.hyper(zh).chunk(2, 1)[1].cuda()
        g = 4096
        lo, hi = 0, 14336
        best_g = 0
        for _ in range(5):
            raw = c.pack(hw, shape, (side, sigma, res), g)
            if len(raw) <= limit * 0.94:
                best_g = lo = g
                best = raw
            else:
                hi = g
            if lo >= 13000 or hi - lo <= 25:
                break
            proposal = round(g * (limit * 0.92 / len(raw)) ** 0.80)
            g = proposal if lo < proposal < hi else (lo + hi) // 2
        if best is None:
            if shape == (64, 64):
                return c.encode(x, cap)
            shape = tuple(max(64, (v // 128) * 64) for v in shape)
    gain = best_g / 4096
    original = res.cuda() * gain
    scale = (sigma.float().cuda() * gain).clamp_min(0.11)
    mask = (scale > 0.115) | (original.abs() > 0.35)
    delta = torch.zeros_like(original, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.115)

    def bits(v):
        a = (v + 0.5) / (1.41421356 * scale)
        b = (v - 0.5) / (1.41421356 * scale)
        return -((a.erf() - b.erf()) * 0.5).clamp_min(1e-7).log2().sum()

    cost = bits(original.round())
    free = 8 * max(0, limit - len(best) - 3)
    best_score = float("inf")
    ref_image = F.interpolate(x, shape, mode="bicubic", antialias=True).clamp(0, 1)
    # Compute teacher loss after compensating for the slight coded-grid aspect change.
    for i in range(steps + 1):
        with torch.enable_grad():
            opt.zero_grad(set_to_none=True)
            u = original + delta * mask
            quant = u + (u.round() - u).detach()
            out = c.net.synthesis(mean + quant / gain)[0]
            approx = F.interpolate(out, ref_shape, mode="bilinear", align_corners=False)
            dist = teacher.distance(approx, ref) + 6 * F.mse_loss(ref_image, out)
            loss = dist + 0.75 * F.relu(bits(quant) - cost - free) / cost.clamp_min(100)
            if i < steps:
                loss.backward()
                opt.step()
        if i % 2 == 0 and float(dist) < best_score:
            candidate = c.pack(hw, shape, (side, sigma, quant.cpu() / gain), best_g)
            if len(candidate) <= limit:
                best, best_score = candidate, float(dist)
        delta.clamp_(-1.5, 1.5)
    return best


def main(a):
    setup(42)
    torch.backends.cudnn.allow_tf32 = False
    model = Codec(f"runs/mix{a.rate}/model.pt")
    teacher = Teacher()
    t = time.time()
    dst = Path(f"runs/guided{a.rate}/ruod")
    dst.mkdir(exist_ok=True, parents=True)
    cap = target("ruod", a.rate)["bpp"]
    names = images("ruod")
    if a.reverse:
        names.reverse()
    for i, name in enumerate(names):
        # The forward pass is the sole owner of the final audit. The optional
        # worker stops before the two searches meet and publishes PNG last.
        if a.reverse and (
            i + 6 >= len(names)
            or (dst / Path(names[i + 6]).with_suffix(".png")).exists()
        ):
            break
        src = ROOTS["ruod"] / name
        stream = dst / (src.stem + ".hpe")
        path = dst / (src.stem + ".png")
        if stream.exists() and path.exists():
            continue
        x = read_image(src, "cuda")
        raw = guided(model, teacher, x, cap, a.steps)
        assert within_budget(len(raw), x.numel() // 3, cap)
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            data = Path(tmp) / stream.name
            preview = Path(tmp) / path.name
            data.write_bytes(raw)
            y = model.decode(data.read_bytes())
            if not cv2.imwrite(
                str(preview), to_bgr(y), [cv2.IMWRITE_PNG_COMPRESSION, 1]
            ):
                raise IOError(path)
            os.replace(data, stream)
            os.replace(preview, path)
        if i % 50 == 0:
            print(i + 1, time.time() - t, len(raw) * 24 / x.numel())
        del x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rate", type=int, choices=RATES)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument(
        "--reverse", action="store_true", help="Optional second worker in reverse order"
    )
    main(parser.parse_args())
