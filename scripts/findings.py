"""Compact comparison for a completed run. No selection by test score."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpe.protocol import RATES, SIZES, target  # noqa: E402

root = Path("results")
logdir = Path("logs") if Path("logs").is_dir() else root / "logs"
presets = {
    "suim": (
        "search",
        "contour",
        {
            "mIoU": "逐图 mIoU",
            "dice": "Dice",
            "boundary_F": "边界 F",
            "global_mIoU": "全局 mIoU",
            "RI": "RI",
            "FV": "FV",
            "WR": "WR",
            "RO": "RO",
            "HD": "HD",
        },
    ),
    "ruod": ("guided", "adapted", {"mAP": "COCO AP", "RA_proxy": "同类召回率代理"}),
    "usod": ("search", "large", {"S_alpha": "Sα", "F_beta_mean": "平均 Fβ"}),
}
titles = {"suim": "SUIM", "ruod": "RUOD", "usod": "USOD10K"}


def read(path):
    return json.loads(path.read_text())


def cells(values, precision=2, signed=False):
    fmt = ("+" if signed else "") + "." + str(precision) + "f"
    return " / ".join(format(v, fmt) for v in values)


def summary(data):
    text = [
        "# HPE-UIC 下游测试结论",
        "",
        "本页根据当前实验目录中的测试结果生成。论文的 RA 无法按原定义核验。",
        "",
        "所有数字按低、中、高档排列。分数单位为百分比，差值单位为百分点。论文没有公布完整选图名单、下游权重及 RA 计算代码，结果只作数值对照。主结果采用官方完整测试集。另列固定种子抽取的 100、500、300 张子集，规模与论文相同。",
        "",
        "下表展示增加语义优化后的配置。每个任务使用同一组评测器跨档位测量，原图也使用这一组评测器。SUIM 使用 joint 模型、大模型指导编码和验证集选定的轮廓细化，RUOD 使用 mix 模型、检测引导编码和训练集重建适配后的检测器，USOD 使用 joint 模型与大模型指导编码。使用教师网络的方案额外消耗编码算力，教师与评测器有重合。只统计真实码流，不传输原图、预测图、检测框或测试标注。",
        "",
    ]
    for task, (prefix, group, metrics) in presets.items():
        n, full = SIZES[task]
        orig = data["full"][task]["original_" + group]

        def records(split, task=task, prefix=prefix, group=group):
            return [data[split][task][f"{prefix}{k}_{group}"] for k in RATES]

        whole, small = records("full"), records("subset")
        text.extend(
            [
                f"## {titles[task]}",
                "",
                f"| 指标 | 原图 {full} 张 | 重建 {full} 张 | 重建 {n} 张 | 表 1 | 完整集减论文 |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for k, title in {"bpp": "bpp", **metrics}.items():
            ref = [target(task, r).get(k) for r in RATES]
            precision = 5 if k == "bpp" else 2
            measured = [r[k] for r in whole]
            aux = [r[k] for r in small]
            compare = ref[0] is not None and k != "RA_proxy"
            entry = [
                title,
                f"{orig[k]:.2f}" if k in orig else "—",
                cells(measured, precision),
                cells(aux, precision),
                cells(ref, precision) if compare else "—",
                cells([v - t for v, t in zip(measured, ref)], precision, True)
                if compare
                else "—",
            ]
            text.append("| " + " | ".join(entry) + " |")
        text.append("")
        if task == "suim":
            text += [
                "逐图 mIoU 先在每个类别的真值出现图上求均值，再对五类取平均。全局 mIoU 先汇总像素混淆矩阵。两种口径不能混合。论文正文将 mF 描述为 Dice，表中有 mF 小于 mIoU 的情况，所以额外列出边界 F。",
                "",
            ]
        if task == "ruod":
            text += [
                "论文给出的 RA 是 57.70 / 60.38 / 64.47。这里的代理只衡量置信度及 IoU 均至少 0.5 时同类别框一对一匹配的召回率。COCO AP 则按 IoU 0.50 至 0.95 计算。",
                "",
            ]
        if task == "usod":
            text += [
                "平均 Fβ 取 β² = 0.3，在 256 个阈值上平均。",
                "",
            ]
    text += [
        "重复运行多步语义优化可能生成不同码流。",
        "",
        "## 直接编码",
        "",
        "这一组只使用压缩模型，在编码端不运行任务网络。SUIM 与 USOD 采用高分辨率组，RUOD 采用固定检测器。不同组的原图基线和其他结果均保留在完整表中。",
        "",
        "| 模型 | SUIM 逐图 mIoU | RUOD COCO AP | USOD Sα | USOD 平均 Fβ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, prefix in [
        ("SUIM 2,000 轮", "paper"),
        ("三数据集联合训练", "mix"),
        ("增加下游损失微调", "joint"),
    ]:
        row = [name]
        for task, k in [
            ("suim", "mIoU"),
            ("ruod", "mAP"),
            ("usod", "S_alpha"),
            ("usod", "F_beta_mean"),
        ]:
            group = "fixed" if task == "ruod" else "native"
            row.append(
                cells([data["full"][task][f"{prefix}{r}_{group}"][k] for r in RATES])
            )
        text.append("| " + " | ".join(row) + " |")
    text += [
        "",
        "[完整指标](scores.md) · [直接编码与增强方案差值](comparison.md) · [逐图字节数](bytes/) · [原始数值](summary.json) · [实现与复测说明](../README.md)",
        "",
    ]
    (root / "findings.md").write_text("\n".join(text))


def check_training():
    stages = {}
    for k in [10, 16, 32, 75, 150]:
        name = f"paper{k}"
        rows = [
            json.loads(line)
            for line in (logdir / f"{name}.log").read_text().splitlines()
            if line.startswith('{"step"')
        ]
        assert rows[-1]["step"] == rows[-1]["steps"] == 176000
        assert (logdir / f"{name}.exit").read_text().strip() == "0"
        assert len([r for r in rows if "val_bpp_est" in r]) == 100
        stages[name] = {"epochs": 2000, "steps": 176000, "last_validation": rows[-1]}
    (root / "training.json").write_text(json.dumps(stages, indent=2))


if __name__ == "__main__":
    summary(read(root / "summary.json"))
    if all(
        (logdir / f"paper{k}.exit").read_text().strip() == "0"
        for k in (10, 16, 32, 75, 150)
    ):
        check_training()
