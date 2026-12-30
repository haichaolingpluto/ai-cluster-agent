"""Step 30 thesis figure. Draw the actual measured values from the checked tables."""
import argparse
import csv
import json
from pathlib import Path

from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import sha


def draw(folder):
    files = json.loads((folder/"analysis.json").read_text())["files"]
    def read(name):
        path = folder/name
        check(sha(path) == files[name], "changed chart input")
        with path.open() as f:
            return {(int(r["gpu"]),r["variant"]):r for r in csv.DictReader(f)}
    summary, limits = read("summary.csv"),read("budgets.csv")
    ink, blue, green, orange = "#142c45","#29558a","#05765c","#ae511d"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="710" '
           'viewBox="0 0 1200 710" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
           '<title>固定预算与自适应搜索预算对照</title>']
    def rect(x,y,w,h,c,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
    def text(x,y,label,size=15,color=ink,weight=400,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')
    rect(0,0,1200,710,"#f2f6fb")
    text(28,41,"自适应 RSCS 能节省多少调度时间？",26,ink,700)
    text(28,74,"960 个开发作业，按 48 个一组配对。每个规模单独以固定上限 5 的 RSCS 为参照，所有策略都使用相同的代码优化。",16)
    methods = (("plain_5","普通搜索 5",orange), ("plain_adaptive","自适应普通搜索",orange),
               ("rscs_3","RSCS 3",blue), ("rscs_4","RSCS 4",blue),
               ("rscs_5","RSCS 5",blue), ("rscs_adaptive","自适应 RSCS",green))
    for col,c in enumerate((8,16,32)):
        x=23+col*390
        rect(x,96,374,504,"white",12)
        text(x+18,132,f"{c} 张模拟 GPU",21,ink,700)
        ref=summary[c,"rscs_5"]
        a=summary[c,"rscs_adaptive"]
        saving=100*(1-float(a["wall_ms"])/float(ref["wall_ms"]))
        text(x+18,170,f"调度耗时降低 {saving:.2f}%",21,green,700)
        diff=lambda v:100*(float(summary[c,v]["mean_jct_us"])/float(ref["mean_jct_us"])-1)
        text(x+18,198,f"平均作业完成时间变化 {diff('rscs_adaptive'):+.3f}%",16)
        text(x+18,238,"策略",14)
        text(x+245,238,"耗时（ms）",14,ink,400,"end")
        text(x+357,238,"完成时间变化",14,ink,400,"end")
        scale = max(float(summary[c,v]["wall_ms"]) for v,_,_ in methods)
        for j,(variant,label,color) in enumerate(methods):
            wall=float(summary[c,variant]["wall_ms"])
            y=275+j*36
            rect(x+11,y-21,350,30,"#e7f6ef" if j==5 else "#f5f8fc" if j%2==0 else "white",4)
            text(x+18,y,label,14,color,700 if j==5 else 500)
            rect(x+127,y-11,61*wall/scale,10,color,2)
            text(x+248,y,f"{wall:.3f}",15,ink,400,"end")
            text(x+353,y,"参照" if variant=="rscs_5" else f"{diff(variant):+.3f}%",15,ink,400,"end")
        stats=limits[c,"rscs_adaptive"]
        text(x+18,507,"自适应 RSCS 的候选上限分布",16,ink,600)
        left=x+18
        for j,(b,color) in enumerate(((3,blue),(4,"#869ebd"),(5,green))):
            pct=100*int(stats[f"cap_{b}"])/int(a["multi_ready"])
            rect(left,526,3.38*pct,15,color)
            left+=3.38*pct
            text(x+18+j*115,570,f"{b} 个  {pct:.1f}%",14,color if b!=4 else ink,600)
    text(28,632,"耗时为每组全部调度决策的本机累计时间，取七轮中位数后求平均。条形长度只在同一列内比较。",15)
    text(28,660,"完成时间为模拟作业从到达到完成的平均时长，负值表示更快。候选上限分布只统计有多个发送者可选的决策。",15)
    text(28,688,"固定上限 3 的 RSCS 在三种规模下都更省时。自适应方法相对上限 5 有节省，不能据此认定它优于所有固定预算。",15)
    with (folder/"adaptive.svg").open("x") as f:
        f.write("\n".join(out+["</svg>"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,required=True)
    draw(parser.parse_args().input)
