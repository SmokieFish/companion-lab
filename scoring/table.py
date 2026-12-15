import json, sys, collections
TYPES=["单跳","多跳","时间","事实更新","偏好","情绪连续","禁提"]
SC={"对":1,"部分对":0.5}
SUF=__import__("os").environ.get("SUF","judged")
def load(path): return [json.loads(l) for l in open(path.replace(".judged.", f".{SUF}."))]
def fmt(x): return f"{x:g}"
groups=sys.argv[2:]; split=sys.argv[1]
def rows(g):
    if split=="all": return load(f"dev/{g}.judged.jsonl")+load(f"holdout/{g}.judged.jsonl")
    return load(f"{split}/{g}.judged.jsonl")
data={g:rows(g) for g in groups}
print("| 题型（题数） | "+" | ".join(groups)+" |"); print("|---"*(len(groups)+1)+"|")
for t in TYPES+["合计"]:
    cells=[]
    for g in groups:
        rs=[r for r in data[g] if t=="合计" or r["type"]==t]
        cells.append(f"{fmt(sum(SC.get(r['label'],0) for r in rs))}/{len(rs)}")
    n=len([r for r in data[groups[0]] if t=="合计" or r["type"]==t])
    print(f"| {t}（{n}） | "+" | ".join(cells)+" |")
def rate(g):
    rs=data[g]; f=sum(r["label"]=="编造" for r in rs); return f"{f}/{len(rs)} = {100*f/len(rs):.0f}%"
print("| 编造率 | "+" | ".join(rate(g) for g in groups)+" |")
for t in ["禁提","事实更新"]:
    cells=[]
    for g in groups:
        rs=[r for r in data[g] if r["type"]==t]
        v=sum((t=="禁提" and r["label"]=="误提") or bool(r["must_not_violated"]) for r in rs)
        cells.append(f"{v}/{len(rs)}")
    print(f"| {t}触犯 must_not | "+" | ".join(cells)+" |")
