"""Compact, data-driven step 29 figure, with pixel preview via step 28 render.c."""
import argparse
import csv
import json
from pathlib import Path

from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha


def plot(root):
    explanation = json.loads((root/"explanation.json").read_text())
    meta = checked_json(root/"analysis.json", explanation["analysis"])
    check(sha(root/"summary.csv") == meta["files"]["summary.csv"] and
          sha(root/"load.csv") == explanation["files"]["load.csv"], "figure inputs changed")
    with (root/"summary.csv").open() as f:
        rows = {(r["experiment"],r["method"],r["policy"]):r for r in csv.DictReader(f)
                if r["gpu"] == "32" and r["budget"] == "5" and r["policy"] == r["driver"]}
    with (root/"load.csv").open() as f:
        load = [r for r in csv.DictReader(f) if r["driver"] == r["policy"]]
    blue, red, green, ink = "#164e8a", "#bd481a", "#04765b", "#172c42"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="710" '
           'font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
           '<title>32 张模拟 GPU，每次最多 5 个候选时的 RSCS 开销</title>']

    def rect(x,y,w,h,fill,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')

    def text(x,y,t,size=16,color=ink,bold=400,align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{bold}" text-anchor="{align}">{t}</text>')

    rect(0,0,1200,710,"#f3f6fa")
    text(30,42,"为什么 RSCS 少评了候选，调度却更慢？",28,ink,700)
    text(30,73,"32 张模拟 GPU    /    每次最多 5 个候选    /    20 组共 960 个开发作业    /    两种方法都跳过不影响下一块的评分",16)
    rect(25,95,561,295,"white",12)
    rect(602,95,573,295,"white",12)
    text(45,129,"① 减少的评分集中在作业较少时",20,ink,700)
    text(45,158,"按当前未完成作业数分组，包含排队作业",15)
    for x, t in zip((45,208,338,448), ("未完成作业","普通搜索","RSCS","次数差额")):
        text(x,195,t,15,blue,700)
    for y, lo in ((239,25),(287,1)):
        a,b = [[r for r in load if r["policy"] == p and int(r["low"]) == lo] for p in ("plain","rscs")]
        x,z = (sum(int(r["scores"]) for r in g) for g in (a,b))
        text(45,y,"25–48 个" if lo == 25 else "1–24 个",17)
        text(208,y,f"{x:,}",19)
        text(338,y,f"{z:,}",19)
        text(448,y,f"{z-x:+,}",19,red if z>x else green,700)
    costs = [1000*sum(float(r["predict_ms"]) for r in load if r["low"] == lo and r["policy"] == "rscs") /
             sum(int(r["scores"]) for r in load if r["low"] == lo and r["policy"] == "rscs")
             for lo in ("25","1")]
    text(45,331,f"RSCS 单次预测平均耗时分别为 {costs[0]:.1f} 和 {costs[1]:.1f} 微秒。",16)
    text(45,362,"作业多时，预测要推演更多计算和通信。",16)
    text(622,129,"② 构造候选的额外时间抵消了评分节省",20,ink,700)
    text(622,158,"优化前每组 RSCS 减普通搜索，单位为本机毫秒",15)
    plain, rscs = (rows["diagnosis","profile",p] for p in ("plain","rscs"))
    rect(876,178,1,161,"#aab7c7")
    for j,(t,k) in enumerate((("构造候选","orders"),("复制状态","snapshot"),
                              ("准备评分数据","pack"),("执行预测","predict"))):
        delta = float(rscs[k+"_ms"])-float(plain[k+"_ms"])
        y = 203+j*39
        color = red if delta > 0 else green
        text(622,y,t)
        rect(876+min(0,delta*355),y-14,abs(delta*355),14,color,2)
        text(1148,y,f"{delta:+.3f}",17,color,700,"end")
    text(622,362,"图中列出差额较大的四个环节，完整分项见报告。",15)
    rect(25,406,1150,232,"white",12)
    text(45,440,"③ 优化后，RSCS 每组调度耗时减少约四分之一",20,ink,700)
    text(1128,440,"每组累计耗时（本机毫秒）",15,ink,400,"end")
    for j,(method, label) in enumerate((("old","旧版"),("packed","优化版"))):
        for k,(p,name,color) in enumerate((("plain","普通搜索",blue),("rscs","RSCS",green))):
            y=483+78*j+32*k
            t=float(rows["optimization",method,p]["wall_ms"])
            text(48,y,label+" · "+name)
            rect(220,y-16,t*44,18,color,3)
            text(231+t*44,y,f"{t:.3f}",17,color,700)
    text(30,666,"上排来自分段计时，下排来自未插入分段计时的独立对照。模拟作业完成时间没有加入本机计时。",15)
    text(30,692,"相同策略优化前后的评分、发送和完成记录一致。两种方法优化后的均值差很小，不能据此断言 RSCS 稳定更快。",15)
    with (root/"cost.svg").open("x") as f:
        f.write("\n".join(svg+["</svg>"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    plot(parser.parse_args().input)
