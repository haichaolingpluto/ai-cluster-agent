"""Render paired wall and JCT changes from step-31 summaries."""
import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

from ai_cluster_agent.release_scale import sha, write_json

INK, GRAY, GRID = "#122c42", "#496179", "#d8e1eb"
WALL, JCT = "#04766f", "#b24b23"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    out = p.parse_args().root/"analysis"
    path = out/"contrasts.csv"
    with path.open() as f:
        rows = {(r["variant"],int(r["gpu"])):r for r in csv.DictReader(f)
                if r["reference"]=="rscs_adaptive"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="710" viewBox="0 0 1200 710">',
           '<rect width="1200" height="710" fill="#ffffff"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def label(x,y,txt,size=16,color=INK,anchor="start",bold=False):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(txt)}</text>')

    def line(x,y,x2,y2,color=GRID,w=1):
        svg.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>')

    label(36,48,"联合预算节省了调度时间，三档平均作业完成时间均略有增加",30,bold=True)
    label(36,82,"各方案均与同批次的上轮自适应 RSCS 比较。负值表示缩短，点为均值变化，横线为窗口配对重采样的 95% 区间。",17,GRAY)
    line(36,101,1164,101)
    label(36,139,"规模",17,bold=True)
    label(120,139,"本次方案",17,bold=True)
    label(420,139,"每组调度耗时变化",18,WALL,"middle",True)
    label(850,139,"平均作业完成时间变化",18,JCT,"middle",True)
    label(1117,139,"双降组数",17,INK,"middle",True)
    for g in (0,2):
        svg.append(f'<rect x="26" y="{181+g*145}" width="1148" height="141" rx="8" fill="#f3f7fb"/>')
    axes = (("wall",278,572,-50,0,[-50,-40,-30,-20,-10,0],WALL,662),
            ("jct",701,971,-.5,1.5,[-.5,0,.5,1,1.5],JCT,1060))
    for key,left,right,a,b,ticks,color,col in axes:
        def x(value):
            return left+(right-left)*(float(value)-a)/(b-a)
        for tick in ticks:
            pos = x(tick)
            line(pos,182,pos,611,"#879eb4" if tick==0 else GRID,1.5 if tick==0 else 1)
            label(pos,167,f"{tick:g}%",14,GRAY,"middle")
        for g,c in enumerate((8,16,32)):
            if key=="wall":
                label(65,260+145*g,f"{c} 卡",19,INK,"middle",True)
            for j,(variant,txt) in enumerate((("rscs_joint","联合预算"),("rscs_carry","仅多发一块"),
                                              ("rscs_guard","保守版 *"))):
                row = rows[variant,c]
                y = 210+145*g+43*j
                if key=="wall":
                    label(120,y+6,txt,17,bold=j==0)
                    label(1117,y+6,row["both_better"]+" / 20",16,INK,"middle")
                low,high,mid = [x(row[key+s]) for s in ("_lo","_hi","_pct")]
                line(low,y,high,y,color,2.5)
                for px in (low,high):
                    line(px,y-5,px,y+5,color,1.6)
                svg.append(f'<circle cx="{mid}" cy="{y}" r="5.8" fill="{color}" stroke="#fff" stroke-width="1.3"/>')
                diff = float(row[key+"_pct"])
                text = f"{diff:+.2f}%" if key=="wall" else f"{diff:+.3f}%"
                label(col,y+6,text,16,color,"end",j==0)
    line(36,627,1164,627)
    label(36,655,"* 保守版为事后补测，零收益时仍检查前三个候选。双降要求同一组的调度耗时和平均作业完成时间均严格下降。",16,GRAY)
    label(36,684,"960 个开发作业，每档 20 组，每组 48 个作业。调度耗时取 9 轮中位数，CPU 合成模拟的作业时间独立计算。",16,GRAY)
    svg.append("</g></svg>")
    with (out/"benefit.svg").open("x") as f:
        f.write("\n".join(svg))
    write_json(out/"figure.json",dict(script=sha(Path(__file__)),contrasts=sha(path),svg=sha(out/"benefit.svg")))


if __name__=="__main__":
    main()
