"""Render the primary results as a portable thesis figure."""
import argparse
import csv
import json
from pathlib import Path

from ai_cluster_agent.release_budget import BUDGETS, CAPACITIES
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import sha

COLORS = {"plain": "#b25017", "rscs": "#164f92", "skip": "#087863"}
LABELS = {"plain": "普通搜索", "rscs": "RSCS", "skip": "RSCS 跳过同动作评分"}
INK = "#172840"


def render(data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="710" '
           'viewBox="0 0 1200 710" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
           '<title>三种模拟 GPU 规模下的搜索预算与调度开销</title>',
           '<rect width="1200" height="710" fill="#f7f9fc"/>']
    def label(x, y, text, size=14, color=INK, anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')

    def line(x, y, w, color, dash="none", width=1):
        svg.append(f'<path d="M{x} {y}h{w}" stroke="{color}" stroke-width="{width}" '
                   f'stroke-dasharray="{dash}"/>')

    label(32, 40, "搜索预算对作业完成时间与调度开销的影响", 25, weight=700)
    label(32, 69, "相同 960 个开发作业，20 组各 48 个。每种规模均以本规模的普通搜索上限 13 为参照。", 15)
    for x, mode in zip((35, 200, 340), COLORS):
        line(x, 96, 32, COLORS[mode], "5 3" if mode == "skip" else "none", 3)
        label(x+42, 101, LABELS[mode], 15)
    label(630, 101, "两版 RSCS 的模拟完成时间完全重合。下排纵轴范围随规模变化。", 14)
    for idx, cap in enumerate(CAPACITIES):
        x = 18 + idx*390
        svg.append(f'<rect x="{x}" y="119" width="382" height="525" rx="10" fill="white"/>')
        label(x+21, 153, f"{cap} 张模拟 GPU", 21, weight=700)
        label(x+21, 184, "平均作业完成时间变化（%）", 15)
        label(x+21, 412, "每组累计调度耗时（毫秒）", 15)
        timescale = (6, 21, 51)[idx]
        reference = float(data[cap, "plain_13"]["mean_jct_us"])
        for top, ticks in [(True, (-0.5, 0, 0.5, 1, 1.5, 2)), (False, range(0, timescale+1, timescale//3))]:
            def y(value):
                return 366 - (value+.5)*64 if top else 590 - value/timescale*155
            for tick in ticks:
                threshold = top and tick == 1
                color = "#b43240" if threshold else "#63728b"
                label(x+49, y(tick)+5, str(tick), 13, color, "end")
                line(x+57, y(tick), 306, color if threshold else "#dce3ee",
                     "5 5" if threshold else "none", 2 if tick == 0 else 1)
            for mode in (("plain", "rscs") if top else COLORS):
                points = []
                for k, budget in enumerate(BUDGETS):
                    row = data[cap, f"{mode}_{budget}"]
                    value = (100*(float(row["mean_jct_us"])/reference-1)
                             if top else float(row["wall_ms_per_window"]))
                    points.append((x+61+49.5*k, y(value), budget, value))
                line_points = " ".join(f"{a},{b:.2f}" for a,b,_,_ in points)
                dash = 'stroke-dasharray="5 3"' if mode == "skip" else ""
                svg.append(f'<polyline fill="none" stroke="{COLORS[mode]}" stroke-width="2.5" '
                           f'points="{line_points}" {dash}/>')
                for a,b,budget,value in points:
                    svg.append(f'<circle cx="{a}" cy="{b:.2f}" r="4" fill="{COLORS[mode]}">'
                               f'<title>{LABELS[mode]} · 上限 {budget} · {value:.3f}'
                               f'{"%" if top else " ms"}</title></circle>')
                    if mode == "plain":
                        label(a, 385 if top else 613, budget, 13, anchor="middle")
        label(x+209, 634, "每次最多检查的候选数", 14, anchor="middle")
    label(32, 672, "红虚线表示平均完成时间增加 1% 的参考线。上排低于 0 表示更快，下排越低表示调度计算越省时。", 14)
    label(32, 696, "作业完成时间来自合成模拟。调度耗时为本机实测，每组取五轮中位数后再求平均，未加入模拟时钟。", 14)
    return "\n".join(svg + ["</svg>"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    table = args.input/"summary.csv"
    meta = json.loads((args.input/"analysis.json").read_text())
    check(sha(table) == meta["files"][table.name], "summary changed")
    with table.open() as f:
        data = {(int(r["gpu"]), r["variant"]): r for r in csv.DictReader(f)}
    with (args.input/"budget.svg").open("x") as output:
        output.write(render(data))
