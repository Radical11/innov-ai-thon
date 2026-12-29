"""Score the side test in eval/try_judging.py: how well each signal tells right tries from wrong ones, and what it does to the vote."""
import sys,gzip,json,math,random
from collections import defaultdict
sys.path[:0]=['.','kit','eval']
import solve
from build_mock_test import read_jsonl
from evaluate import normalize_answer as N, objective_from_splits as OBJ
rows=read_jsonl("data/mock/mock_test.jsonl"); R=json.load((gzip.open if sys.argv[1].endswith(".gz") else open)(sys.argv[1],"rt",encoding="utf-8")); g=defaultdict(list)
for x in R: g[x["id"]].append(x)
rows=[r for r in rows if r["id"] in g]
right=lambda r,a: bool(a) and N(a,r["answer_type"])==N(r["answer"],r["answer_type"])
for r in rows:
    for x in g[r["id"]]:
        x["ok"]=right(r,x["answer"]); x["key"]=solve.vote_key(x["answer"])
        if "rescue" in x: x["ra"]=solve.extract_answer(x["rescue"]); x["rok"]=right(r,x["ra"]); x["rkey"]=solve.vote_key(x["ra"])
def auc(p):
    p=sorted(p); n1=sum(o for _,o in p); n0=len(p)-n1; s=0;i=0
    while i<len(p):
        j=i
        while j<len(p) and p[j][0]==p[i][0]: j+=1
        s+=sum(o for _,o in p[i:j])*(i+(j-i+1)/2); i=j
    return (s-n1*(n1+1)/2)/max(1,n1*n0)
sig=lambda z:1/(1+math.exp(-z))
fin=[x for x in R if x["key"]]
F={"judge":lambda x:x["judge"],"mean logprob":lambda x:x["lp_mean"],"sum logprob":lambda x:x["lp_sum"],"worst token":lambda x:x["lp_min"],"answer-line logprob":lambda x:x["lp_last"],"short":lambda x:-x["n_tokens"]}
print("finished",len(fin),"right",sum(x["ok"] for x in fin))
for n,f in F.items():
    w=[auc([(f(x),x["ok"]) for x in v if x["key"]]) for v in g.values() if len({x["ok"] for x in v if x["key"]})==2]
    print(f"{n:20s} AUC all {auc([(f(x),x['ok']) for x in fin]):.3f}  within a puzzle {sum(w)/len(w):.3f} ({len(w)} puzzles)")
def vote(v,w,extra=None):
    s=defaultdict(float); first={}
    for x in v:
        if x["key"]: s[x["key"]]+=w(x); first.setdefault(x["key"],x["answer"])
    if extra:
        for x in v:
            if x.get("rkey"): s[x["rkey"]]+=extra; first.setdefault(x["rkey"],x["ra"])
    return first[max(s,key=s.get)] if s else ""
def rank(f): # weights from the rank inside the puzzle's own tries: 1..2, needs no tuning
    def mk(v):
        o=sorted([f(x) for x in v if x["key"]]); return lambda x:1+(o.index(f(x))/(max(1,len(o)-1)))
    return mk
K={"plain vote":(lambda v:lambda x:1,None),
 "judge P(yes) weight":(lambda v:lambda x:sig(x["judge"]),None),"judge rank weight":(rank(F["judge"]),None),
 "mean-logprob rank weight":(rank(F["mean logprob"]),None),"exp(sum logprob) weight":(lambda v:lambda x:math.exp(x["lp_sum"]/20),None),
 "exp(mean logprob x5)":(lambda v:lambda x:math.exp(5*x["lp_mean"]),None),"answer-line prob weight":(lambda v:lambda x:math.exp(x["lp_last"]),None),
 "worst-token rank weight":(rank(F["worst token"]),None),
 "rescue counts 1":(lambda v:lambda x:1,1),"rescue counts 1/2":(lambda v:lambda x:1,.5),"rescue only breaks ties/blank":(lambda v:lambda x:1,.01),
 "rescue 1/2 + mean-logprob rank":(rank(F["mean logprob"]),.5)}
def score(ok):
    d=defaultdict(list)
    for r,o in ok: d[r["split"],r["family"]].append(o)
    s=defaultdict(list)
    for (a,_),v in d.items(): s[a].append(sum(v)/len(v))
    s={a:sum(v)/len(v) for a,v in s.items()}; return s,OBJ(s)
got={n:[right(r,vote(g[r["id"]],mk(g[r["id"]]),e)) for r in rows] for n,(mk,e) in K.items()}
rng=random.Random(0); idx=defaultdict(list)
for i,r in enumerate(rows): idx[r["split"],r["family"]].append(i)
B=[[rng.choice(v) for v in idx.values() for _ in v] for _ in range(600)]
base=[score([(rows[i],got["plain vote"][i]) for i in b])[1] for b in B]
for n,o in got.items():
    s,x=score(list(zip(rows,o))); d=sorted(score([(rows[i],o[i]) for i in b])[1]-y for b,y in zip(B,base))
    print(f"{n:34s} "+" ".join(f"{k} {s[k]:.3f}" for k in("seen","harder","unseen"))+f" obj {x:.3f}  change 95% {d[15]:+.3f} to {d[-16]:+.3f}")
re_=[x for x in R if "rescue" in x]; fam=defaultdict(lambda:[0,0,0]); sp={r["id"]:(r["split"],r["family"]) for r in rows}
for x in re_: f=fam[sp[x["id"]]]; f[0]+=1; f[1]+=bool(x["rkey"]); f[2]+=x["rok"]
print("rescued",len(re_),"gave an answer",sum(bool(x["rkey"]) for x in re_),"right",sum(x["rok"] for x in re_)); print({f"{k[0]} {k[1]}":tuple(v) for k,v in fam.items() if v[0]>9})
