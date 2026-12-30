"""Create paper-style SVG figures for the frozen Step 34 experiment.

The script reads only the checked CSV summaries under the supplied run root.
It does not rerun simulations and does not rewrite any experiment result.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape


INK = "#122d45"
TEXT = "#364d63"
GRID = "#d8e1eb"
BG = "#f3f7fb"
PANEL = "#ffffff"
RSCS = "#007769"
SEARCH = "#2f5d8a"
NEGATIVE = "#007769"
POSITIVE = "#b43240"
NEUTRAL = "#f5f7fa"
BASELINE = "#7c93aa"
COLORS = {
    "fifo": "#aab8c7",
    "shortest": "#c39b5a",
    "gpu_release": "#d37a4d",
    "inherit": "#7c93aa",
    "search_all": SEARCH,
    "release_set": RSCS,
}
POLICY_LABELS = {
    "fifo": "FIFO",
    "shortest": "Shortest",
    "gpu_release": "GPU-release",
    "inherit": "Inherit",
    "search_all": "search_all",
    "release_set": "RSCS",
}
SERVICE_LABELS = {"symmetric": "对称", "asymmetric": "非对称"}
PRESSURE_LABELS = {"focused": "集中", "distributed": "分散"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class SVG:
    def __init__(self, width, height, title, description=""):
        self.width = width
        self.height = height
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">',
            f"<title>{escape(title)}</title>",
            f"<desc>{escape(description)}</desc>",
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            '<g font-family="Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif">',
        ]

    def text(self, x, y, value, size=15, color=TEXT, anchor="start", weight=400,
             italic=False):
        style = "font-style:italic;" if italic else ""
        self.items.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}" style="{style}">{escape(str(value))}</text>'
        )

    def rect(self, x, y, width, height, fill, stroke=None, stroke_width=1, radius=0,
             opacity=None):
        attrs = [
            f'x="{x:.2f}"', f'y="{y:.2f}"', f'width="{width:.2f}"',
            f'height="{height:.2f}"', f'fill="{fill}"', f'rx="{radius}"',
        ]
        if stroke:
            attrs.extend([f'stroke="{stroke}"', f'stroke-width="{stroke_width}"'])
        if opacity is not None:
            attrs.append(f'opacity="{opacity}"')
        self.items.append(f'<rect {" ".join(attrs)}/>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=None):
        attrs = [
            f'x1="{x1:.2f}"', f'y1="{y1:.2f}"', f'x2="{x2:.2f}"',
            f'y2="{y2:.2f}"', f'stroke="{color}"', f'stroke-width="{width}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.items.append(f'<line {" ".join(attrs)}/>')

    def circle(self, x, y, radius, fill, stroke=None, stroke_width=1):
        attrs = [f'cx="{x:.2f}"', f'cy="{y:.2f}"', f'r="{radius:.2f}"', f'fill="{fill}"']
        if stroke:
            attrs.extend([f'stroke="{stroke}"', f'stroke-width="{stroke_width}"'])
        self.items.append(f'<circle {" ".join(attrs)}/>')

    def finish(self):
        self.items.extend(["</g>", "</svg>"])
        return "\n".join(self.items) + "\n"


def best_cell(summary_rows, contrast_rows):
    eligible = [
        row for row in contrast_rows
        if row["reference"] == "search_all" and row["metric"] == "mean_jct_us"
    ]
    best = max(eligible, key=lambda row: float(row["reduction_percent"]))
    key = (best["owner_count"], best["service"], best["pressure"])
    selected = {
        row["policy"]: row for row in summary_rows
        if (row["owner_count"], row["service"], row["pressure"]) == key
    }
    return key, selected, best


def draw_best_cell(out: Path, selected, key, best_contrast):
    width, height = 1200, 770
    owner, service, pressure = key
    owner_word = {"1": "一", "2": "二", "3": "三"}.get(owner, owner)
    svg = SVG(
        width, height,
        "Step 34 best cell: six communication scheduling strategies",
        "Mean JCT, P95 JCT, and makespan for the post hoc best cell; values are synthetic microseconds.",
    )
    svg.rect(0, 0, width, height, BG)
    svg.text(34, 42, "最佳条件下的六种通信调度策略", 28, INK, weight=700)
    svg.text(
        34, 72,
        f"{owner_word} owner · {SERVICE_LABELS[service]}通信服务 · {PRESSURE_LABELS[pressure]}队列；最佳格在完整12格后按平均JCT降幅识别",
        16, TEXT,
    )
    svg.line(34, 93, 1166, 93, GRID, 1.2)

    metrics = [
        ("mean_jct_us", "平均 JCT（μs）"),
        ("p95_jct_us", "P95 JCT（μs）"),
        ("makespan_us", "Makespan（μs）"),
    ]
    panel_x = [30, 410, 790]
    policy_order = ["fifo", "shortest", "gpu_release", "inherit", "search_all", "release_set"]
    max_values = []
    for metric, _ in metrics:
        max_values.append(max(float(selected[p][metric]) for p in policy_order))

    for index, (metric, title) in enumerate(metrics):
        x0 = panel_x[index]
        panel_w = 350
        svg.rect(x0, 112, panel_w, 530, PANEL, stroke=GRID, stroke_width=1.1, radius=10)
        svg.text(x0 + 18, 146, title, 20, INK, weight=700)
        plot_left, plot_right = x0 + 50, x0 + 328
        plot_top, baseline = 195, 570
        axis_max = max_values[index] * 1.18
        for tick in (0, axis_max / 4, axis_max / 2, axis_max * 3 / 4, axis_max):
            y = baseline - (tick / axis_max) * (baseline - plot_top)
            svg.line(plot_left, y, plot_right, y, GRID if tick else INK, 1.1 if tick else 1.4)
            svg.text(plot_left - 8, y + 5, f"{tick:.0f}", 11, TEXT, anchor="end")
        svg.line(plot_left, plot_top, plot_left, baseline, INK, 1.2)
        bar_w, gap = 31, 13
        start = plot_left + 8
        for j, policy in enumerate(policy_order):
            value = float(selected[policy][metric])
            bar_h = value / axis_max * (baseline - plot_top)
            x = start + j * (bar_w + gap)
            y = baseline - bar_h
            svg.rect(x, y, bar_w, bar_h, COLORS[policy], radius=3)
            svg.text(x + bar_w / 2, max(y - 7, plot_top - 3), f"{value:.1f}", 10, COLORS[policy], anchor="middle", weight=700)
            svg.text(x + bar_w / 2, baseline + 20, POLICY_LABELS[policy], 10, TEXT, anchor="middle")

    legend_y = 680
    svg.text(34, legend_y, "图例", 14, INK, weight=700)
    lx = 80
    for policy in policy_order:
        svg.rect(lx, legend_y - 12, 13, 13, COLORS[policy], radius=2)
        svg.text(lx + 19, legend_y, POLICY_LABELS[policy], 13, TEXT)
        lx += 112 if policy != "gpu_release" else 130
    svg.text(34, 714, f"RSCS相对同预算 search_all 的平均JCT降幅：{float(best_contrast['reduction_percent']):.2f}%（20个配对seed，胜/平/负 {best_contrast['wins']}/{best_contrast['ties']}/{best_contrast['losses']}）", 14, TEXT)
    svg.text(34, 740, "CPU/synthetic mechanism-stress model；单位为合成 μs。RSCS 的 makespan 仍高于 Inherit，不能据此宣称全面优于所有基线。", 13, TEXT, italic=True)
    (out / "best-cell-baselines.svg").write_text(svg.finish(), encoding="utf-8")


def improvement_color(value, max_abs=15.0):
    # Green = improvement, red = regression, white = zero.
    value = max(-max_abs, min(max_abs, value))
    if value >= 0:
        t = value / max_abs
        r = int(245 * (1 - t) + 0 * t)
        g = int(247 * (1 - t) + 119 * t)
        b = int(250 * (1 - t) + 105 * t)
    else:
        t = -value / max_abs
        r = int(245 * (1 - t) + 180 * t)
        g = int(247 * (1 - t) + 50 * t)
        b = int(250 * (1 - t) + 64 * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def draw_heatmap(out: Path, contrast_rows):
    width, height = 1200, 720
    svg = SVG(width, height, "Step 34 JCT improvement heatmap", "All 12 cells, RSCS relative to same-budget search_all.")
    svg.rect(0, 0, width, height, BG)
    svg.text(34, 42, "RSCS 相对同预算 search_all 的平均 JCT 改善", 28, INK, weight=700)
    svg.text(34, 72, "正值表示 RSCS 更快；负值表示退化。12 个实验格全部保留，单位为百分比。", 16, TEXT)
    svg.line(34, 93, 1166, 93, GRID, 1.2)

    rows = []
    for owner in ("1", "2", "3"):
        for service in ("asymmetric", "symmetric"):
            row = {}
            for item in contrast_rows:
                if (item["reference"] == "search_all" and item["metric"] == "mean_jct_us" and
                        item["owner_count"] == owner and item["service"] == service):
                    row[item["pressure"]] = item
            rows.append((owner, service, row))

    left, top = 210, 140
    cell_w, cell_h = 390, 68
    svg.text(left + cell_w / 2, top - 25, "集中队列", 16, INK, anchor="middle", weight=700)
    svg.text(left + cell_w + cell_w / 2, top - 25, "分散队列", 16, INK, anchor="middle", weight=700)
    for index, (owner, service, row) in enumerate(rows):
        y = top + index * (cell_h + 8)
        svg.text(left - 20, y + cell_h / 2 + 6, f"{owner} owner · {SERVICE_LABELS[service]}", 15, INK, anchor="end", weight=600)
        for col, pressure in enumerate(("focused", "distributed")):
            item = row[pressure]
            value = float(item["reduction_percent"])
            x = left + col * cell_w
            svg.rect(x, y, cell_w - 10, cell_h, improvement_color(value), stroke="#ffffff", stroke_width=2, radius=7)
            label_color = "#ffffff" if abs(value) > 8 else INK
            svg.text(x + (cell_w - 10) / 2, y + 29, f"{value:+.2f}%", 21, label_color, anchor="middle", weight=700)
            svg.text(x + (cell_w - 10) / 2, y + 51, f"Δ = {float(item['delta_rscs_minus_reference']):+.3f} μs", 12, label_color, anchor="middle")

    legend_y = 595
    svg.text(210, legend_y, "改善率", 14, INK, weight=700)
    legend_x = 280
    for value in (-2, 0, 5, 10, 15):
        svg.rect(legend_x, legend_y - 14, 42, 16, improvement_color(value), radius=2)
        svg.text(legend_x + 21, legend_y + 23, f"{value:+g}%", 11, TEXT, anchor="middle")
        legend_x += 59
    svg.text(34, 662, "最高改善出现在三 owner、对称通信、集中队列（+14.87%）；分散队列保留了 1.08%–1.80% 的退化格。", 14, TEXT)
    svg.text(34, 688, "这是 CPU/synthetic 机制压力模型；最佳格为事后识别，search_all 不是全局最优 oracle。", 13, TEXT, italic=True)
    (out / "grid-improvement-heatmap.svg").write_text(svg.finish(), encoding="utf-8")


def draw_forest(out: Path, contrast_rows):
    width, height = 1200, 850
    svg = SVG(width, height, "Step 34 paired JCT contrasts", "Paired bootstrap intervals for RSCS minus same-budget search_all across all 12 cells.")
    svg.rect(0, 0, width, height, BG)
    svg.text(34, 42, "全实验格的配对 JCT 差异：RSCS − search_all", 28, INK, weight=700)
    svg.text(34, 72, "点为 20 个配对 seed 的平均差；横线为 95% 配对 bootstrap 描述区间。负值表示 RSCS 更快。", 16, TEXT)
    svg.line(34, 93, 1166, 93, GRID, 1.2)

    rows = [
        row for row in contrast_rows
        if row["reference"] == "search_all" and row["metric"] == "mean_jct_us"
    ]
    service_order = {"asymmetric": 0, "symmetric": 1}
    pressure_order = {"focused": 0, "distributed": 1}
    rows.sort(key=lambda row: (int(row["owner_count"]), service_order[row["service"]], pressure_order[row["pressure"]]))

    left, right = 310, 925
    top, row_h = 145, 47
    xmin, xmax = -46.0, 10.0

    def x(value):
        return left + (value - xmin) / (xmax - xmin) * (right - left)

    for tick in (-40, -30, -20, -10, 0, 10):
        px = x(tick)
        svg.line(px, top - 28, px, top + row_h * len(rows) - 11, INK if tick == 0 else GRID, 1.5 if tick == 0 else 1)
        svg.text(px, top - 42, f"{tick:g}", 12, TEXT, anchor="middle")
    svg.text((left + right) / 2, 114, "平均 JCT 差（合成 μs）", 15, INK, anchor="middle", weight=700)
    svg.text(32, 114, "实验格", 15, INK, weight=700)
    svg.text(948, 114, "配对结果", 15, INK, weight=700)

    for index, row in enumerate(rows):
        y = top + index * row_h
        if index % 2 == 0:
            svg.rect(24, y - 25, 1132, row_h, "#ffffff", radius=3)
        label = f"{row['owner_count']} owner · {SERVICE_LABELS[row['service']]} · {PRESSURE_LABELS[row['pressure']]}"
        svg.text(38, y + 5, label, 14, INK, weight=600 if row["pressure"] == "focused" else 400)
        low = float(row["paired_bootstrap_ci95_low"])
        high = float(row["paired_bootstrap_ci95_high"])
        delta = float(row["delta_rscs_minus_reference"])
        color = NEGATIVE if delta <= 0 else POSITIVE
        svg.line(x(low), y, x(high), y, color, 3)
        svg.line(x(low), y - 6, x(low), y + 6, color, 1.7)
        svg.line(x(high), y - 6, x(high), y + 6, color, 1.7)
        svg.circle(x(delta), y, 6, color, stroke="#ffffff", stroke_width=1.5)
        svg.text(948, y + 5, f"{delta:+.3f} μs  {row['wins']}/{row['ties']}/{row['losses']}", 13, color, weight=600)

    footer_y = top + row_h * len(rows) + 25
    svg.text(34, footer_y, "胜/平/负按每个 seed 的平均 JCT 配对差计数；区间未校正 12 格事后选格的多重比较。", 14, TEXT)
    svg.text(34, footer_y + 26, "目标 owner 的 ID 在普通候选枚举中靠后，结果对 search_all 的 ID 顺序设置敏感；应作为条件性机制结果解读。", 13, TEXT, italic=True)
    (out / "grid-contrast-search-all.svg").write_text(svg.finish(), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="runs/release-owner-count-step34")
    args = parser.parse_args()
    root = args.root
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    summary_path = root / "cell-summary.csv"
    contrast_path = root / "paired-contrasts.csv"
    summary_rows = read_csv(summary_path)
    contrast_rows = read_csv(contrast_path)
    key, selected, best = best_cell(summary_rows, contrast_rows)
    draw_best_cell(out, selected, key, best)
    draw_heatmap(out, contrast_rows)
    draw_forest(out, contrast_rows)
    manifest = {
        "script_sha256": sha256(Path(__file__)),
        "inputs": {
            "cell_summary": sha256(summary_path),
            "paired_contrasts": sha256(contrast_path),
        },
        "outputs": {name: sha256(out / name) for name in (
            "best-cell-baselines.svg", "grid-improvement-heatmap.svg", "grid-contrast-search-all.svg"
        )},
        "best_cell": {
            "owner_count": int(key[0]),
            "service": key[1],
            "pressure": key[2],
            "reduction_percent": float(best["reduction_percent"]),
        },
    }
    (out / "figures.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
