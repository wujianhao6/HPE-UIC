"""Compare each preset to its paper reference and its matching original RGB control."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpe.protocol import RATES, target  # noqa: E402

root = Path("results")


def build():
    metrics = json.loads((root / "summary.json").read_text())["full"]
    primary = {
        "suim": (
            ["native", "large", "contour"],
            ["mIoU", "dice", "boundary_F", "global_mIoU"],
        ),
        "ruod": (["fixed", "adapted"], ["mAP", "RA_proxy"]),
        "usod": (["native", "large", "contour"], ["S_alpha", "F_beta_mean"]),
    }
    rows = []
    for task, (groups, keys) in primary.items():
        for group in groups:
            original = metrics[task].get("original_" + group)
            if not original:
                continue
            for prefix in ("mix", "guided", "balanced", "joint", "search", "paper"):
                for k in RATES:
                    key = f"{prefix}{k}_{group}"
                    if key not in metrics[task]:
                        continue
                    row = metrics[task][key]
                    t = target(task, k)
                    rows.append(
                        dict(
                            task=task,
                            run=key,
                            n=row["n"],
                            bpp=row["bpp"],
                            budget=t["bpp"],
                            scores={name: row[name] for name in keys},
                            gaps={
                                name: row[name] - t[name]
                                for name in keys
                                if name in t and name != "RA_proxy"
                            },
                            delta_to_rgb={
                                name: row[name] - original[name] for name in keys
                            },
                        )
                    )
    for r in rows:
        print(
            r["task"],
            r["run"],
            round(r["bpp"], 5),
            " ".join(f"{k}={v:.2f}" for k, v in r["scores"].items()),
        )
    return rows


def write_comparison():
    full = json.loads((root / "summary.json").read_text())["full"]
    output = [
        "# 三项下游任务与论文表 1 的差值",
        "",
        "完整官方测试集，实际码流计入全部头部开销。分数按低、中、高三档排列，括号内为相对论文的百分点差值。只列同一方法、同一评测器均已完成的三档结果。",
        "",
        "论文未提供选图名单、下游权重和 RA 计算方法。下面的差值用于定位复现差距，无法证明严格同协议超越。SUIM 按文中说明计算 Dice，同时给出全局 mIoU 供核对。RUOD 仅比较 COCO AP，召回率代理不计为 RA 达标。USOD10K 的平均 Fβ 使用全部 256 个阈值。",
        "",
    ]
    methods = {
        "mix": "联合直接编码",
        "guided": "语义优化",
        "balanced": "二次优化",
        "joint": "下游联合微调直接编码",
        "search": "联合微调及语义优化",
        "paper": "SUIM 长训直接编码",
    }
    groups = {
        "fixed": "固定",
        "native": "高分辨率",
        "adapted": "重建适配",
        "large": "大模型",
        "contour": "轮廓细化",
    }
    for task, label, fields, columns in [
        (
            "suim",
            "SUIM 语义分割",
            ["mIoU", "dice", "global_mIoU"],
            ["mIoU", "Dice", "全局 mIoU"],
        ),
        ("ruod", "RUOD 目标检测", ["mAP", "RA_proxy"], ["COCO AP", "同类召回率代理"]),
        ("usod", "USOD10K 显著性检测", ["S_alpha", "F_beta_mean"], ["Sα", "平均 Fβ"]),
    ]:
        base = full[task].get("original_fixed")
        if not base:
            continue
        output += [
            f"## {label} · {base['n']} 张",
            "",
            "| 编码 · 评测器 | 实际 bpp | " + " | ".join(columns) + " |",
            "| --- | ---: |" + " ---: |" * len(fields),
        ]

        def scores(line, key, compare=False):
            def cell(r):
                if key not in r:
                    return "—"
                val = r[key]
                if key == "bpp":
                    return f"{val:.5f}"
                suffix = ""
                if compare and key in r["difference"] and key != "RA_proxy":
                    suffix = f" ({r['difference'][key]:+.2f})"
                return f"{val:.2f}" + suffix

            return " / ".join(cell(r) for r in line)

        cols = ["bpp"] + fields
        t = [target(task, k) for k in RATES]
        output.append(
            "| 论文 | "
            + " | ".join(scores(t, k) if k != "RA_proxy" else "—" for k in cols)
            + " |"
        )
        for g, gn in groups.items():
            orig = full[task].get("original_" + g)
            if not orig or task != "ruod" and g == "fixed":
                continue
            output.append(
                "| 原图 · "
                + gn
                + " | "
                + " | ".join(scores([orig], k) for k in cols)
                + " |"
            )
            for m, mn in methods.items():
                line = [full[task].get(f"{m}{k}_{g}") for k in RATES]
                if not all(line):
                    continue
                output.append(
                    "| "
                    + mn
                    + " · "
                    + gn
                    + " | "
                    + " | ".join(scores(line, k, True) for k in cols)
                    + " |"
                )
        output.append("")
    output += [
        "[全量与论文同规模子集、逐类别对照和辅助指标](scores.md) · [精确数值](summary.json) · [训练与评测说明](../README.md)",
        "",
    ]
    (root / "comparison.md").write_text("\n".join(output))


if __name__ == "__main__":
    rows = build()
    (root / "overview.json").write_text(json.dumps(rows, indent=2))
    write_comparison()
