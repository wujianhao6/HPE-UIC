"""Rebuild a transparent side-by-side scorecard from complete audited results."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpe.protocol import RATES, SIZES, TASKS, target  # noqa: E402

root = Path("results")
titles = {
    "suim": "SUIM 语义分割",
    "ruod": "RUOD 目标检测",
    "usod": "USOD10K 显著性检测",
}
cols = dict(
    suim=["mIoU", "dice", "boundary_F", "global_mIoU", "RI", "FV", "WR", "RO", "HD"],
    ruod=["mAP", "RA_proxy", "AP50", "AP75", "AR100"],
    usod=["S_alpha", "F_beta_mean", "F_beta_max", "F_beta_adaptive"],
)
labels = dict(
    dice="Dice",
    boundary_F="边界 F",
    global_mIoU="全局 mIoU",
    RA_proxy="RA 代理",
    S_alpha="Sα",
    F_beta_mean="平均 Fβ",
    F_beta_max="最大 Fβ",
    F_beta_adaptive="自适应 Fβ",
    mAP="mAP",
)


def get(p, split, n):
    if not p.is_file():
        return None
    d = json.loads(p.read_text())[split]
    if d["n"] != n:
        raise ValueError(p)
    return d


def line(label, data, keys):
    def fmt(k):
        if k not in data:
            return "—"
        return format(data[k], ".5f" if k == "bpp" else ".2f")

    return "| " + " | ".join([label] + [fmt(k) for k in keys]) + " |"


def main():
    output = [
        "# HPE-UIC 公开数据复现结果",
        "",
        "参考值来自 PR 论文表 1 的 Ours 行。数值单位为百分比，bpp 按逐图文件总位数除以原始像素数后取平均。测试标签只参与计分。原图和三档重建图使用相同下游模型。表中的横线表示没有对应参考值。",
        "",
        "每项先列完整官方测试集，再列与论文张数相同的固定种子子集。原始名单与下游模型未知，不能作严格同协议优越性判定。分割以各类真值出现图上的平均 IoU 再做五类平均，同时报告全局混淆矩阵结果。论文将 mF 写为 Dice，部分数字低于 mIoU，故额外报告边界 F。检测用 COCO AP，RA 定义缺失，列中论文行是原 RA，实验行是置信度和 IoU 均至少 0.5 的同类一对一召回率。显著性取 β² 为 0.3 的完整阈值曲线均值。",
        "",
        "固定组采用双模型集成。高分辨率组另外用训练集微调分割和显著性网络，其中一支见过重建训练图。两组各自固定下游网络和推理设置，不按档位挑选模型。语义优化行以原图的固定组模型指导编码，需要额外算力，既不读取真值也不传输分割图。验证集校准组融合四个分割模型，在 100 张 SUIM 验证图及其重建图上拟合类别偏置。检测重建适配组额外使用 RUOD 训练图的模拟重建视图训练三轮。二次优化采用高分辨率组作为编码教师，以软掩码重叠度和预测分布优化第一轮码流。大模型组联合 DINOv2-L 和两个高分辨率 DINOv2-B 分割器。轮廓细化组先在验证集确定 SAM 2.1 的融合权重，若权重为零则不运行该组测试。下游联合微调从三档联合模型出发，训练时增加任务损失，测试时直接编码。联合微调及语义优化组同时使用下游训练损失与大模型组编码指导。长训行仅在对应评测完成后列出。",
        "",
    ]
    summary = {}
    for split, ix, title in [("full", 1, "完整测试集"), ("subset", 0, "固定子集")]:
        output += ["## " + title, ""]
        summary[split] = {}
        for task in TASKS:
            n = SIZES[task][ix]
            keys = ["bpp"] + cols[task]
            output += [
                "### " + titles[task] + f" · {n} 张",
                "",
                "| 模型 | " + " | ".join(labels.get(k, k) for k in keys) + " |",
                "| --- |" + " ---: |" * len(keys),
            ]
            rows = {}
            groups = ["fixed", "native"] if task != "ruod" else ["fixed", "adapted"]
            if task == "suim":
                groups.append("calibrated")
            if task != "ruod":
                groups.extend(["large", "contour"])
            for rate in [None] + RATES:
                run = f"mix{rate}" if rate else "original"
                if rate:
                    ref = target(task, rate)
                    rows[f"target{rate}"] = ref
                    output.append(line("论文", ref, keys))
                    byte = get(root / "bytes" / f"{run}_{task}.json", split, n)
                    if byte and (byte["n_exceeded"] or byte["max_bpp"] > ref["bpp"]):
                        raise ValueError(run)
                candidates = [(run, "")]
                if rate:
                    candidates.append((f"guided{rate}", "语义优化 · "))
                if rate and task != "ruod":
                    candidates.append((f"balanced{rate}", "二次优化 · "))
                if rate:
                    candidates.append((f"joint{rate}", "下游联合微调 · "))
                    if task != "ruod":
                        candidates.append((f"search{rate}", "联合微调及语义优化 · "))
                    candidates.append((f"paper{rate}", "长训 · "))
                for key, prefix in candidates:
                    if rate:
                        byte = get(root / "bytes" / f"{key}_{task}.json", split, n)
                        if not byte:
                            continue
                        if byte["n_exceeded"] or byte["max_bpp"] > ref["bpp"]:
                            raise ValueError(key)
                    for group in groups:
                        row = get(root / group / f"{key}_{task}.json", split, n)
                        if row is None:
                            continue
                        if rate:
                            row.update(byte)
                            row["difference"] = {
                                k: row[k] - v for k, v in ref.items() if k != "RA_proxy"
                            }
                        rows[f"{key}_{group}"] = row
                        name = {
                            "fixed": "固定组",
                            "native": "高分辨率组",
                            "calibrated": "验证集校准组",
                            "adapted": "重建适配组",
                            "large": "大模型组",
                            "contour": "轮廓细化组",
                        }[group]
                        output.append(
                            line(
                                prefix
                                + (name + f" λ{rate}" if rate else "原图 · " + name),
                                row,
                                keys,
                            )
                        )
            summary[split][task] = rows
            output += [""]
    output += [
        "[逐张测试名单](test_lists.json) · [字节审计](bytes/) · [训练及评测日志](logs/) · [指标差值与原始精度](summary.json)",
        "",
    ]
    (root / "scores.md").write_text("\n".join(output))
    (root / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
