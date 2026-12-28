"""Side test: vote over tries that come from several of our versions, with the same number of tries per puzzle.

  python eval/mix_versions.py 4        # no GPU; run from the repo folder. Results: report/training_rounds.md
"""
import sys,json,gzip,random
from collections import defaultdict
sys.path[:0]=['.','kit','eval']
import solve
from evaluate import normalize_answer as N, objective_from_splits as O
T=int(sys.argv[1]); D=24
P={"T":"logs/mock600_round2_taught.generations.jsonl.gz","M":"logs/mock600_round2_taught_merged.generations.jsonl.gz","S4":"logs/mock600_round3_short400.generations.jsonl.gz","S12":"logs/mock600_round3_short1200.generations.jsonl.gz","TT":"logs/mock600_round4_taught_think.generations.jsonl.gz","ST":"logs/mock600_round4_short_think.generations.jsonl.gz"}
rows=[json.loads(l) for l in open("data/mock/mock_test.jsonl",encoding="utf8")]
A={}
for n,p in P.items():
    g=defaultdict(list)
    for l in (gzip.open if p.endswith("gz") else open)(p,"rt",encoding="utf8"):
        x=json.loads(l); g[x["id"]].append((solve.extract_answer(x["text"]),x["n_tokens"]))
    A[n]=g
A["R2"]={i:A["T"][i]+A["M"][i] for i in A["T"]}   # same model, 16 tries
def run(mix):
    m={};tok=0
    for r in rows:
        rng=random.Random(r["id"]+str(T)); s=0; gold=N(r["answer"],r["answer_type"])
        for d in range(D):
            t=[]
            for j,n in enumerate(mix): 
                k=T//len(mix)+(((j+d)%len(mix))<T%len(mix)); t+=rng.sample(A[n][r["id"]],k)
            rng.shuffle(t); tok+=sum(x[1] for x in t); a=N(solve.pick_answer([x[0] for x in t]),r["answer_type"]); s+=bool(a) and a==gold
        m[r["id"]]=s/D
    return m,tok/D/len(rows)
def ob(m,ch=rows):
    f=defaultdict(list)
    for r in ch: f[r["split"],r["family"]].append(m[r["id"]])
    s=defaultdict(list)
    for (a,_),v in f.items(): s[a].append(sum(v)/len(v))
    s={a:sum(v)/len(v) for a,v in s.items()}; return s,O(s)
G=defaultdict(list)
for r in rows: G[r["split"],r["family"]].append(r)
rng=random.Random(0); reps=[[r for g in G.values() for r in rng.choices(g,k=len(g))] for _ in range(400)]
base=None
for mix in (["R2"],["TT"],["S12"],["R2","TT"],["R2","S12"],["TT","S12"],["R2","TT","S12"],["R2","TT","S12","S4"],["R2","TT","S12","S4","ST"]):
    m,tok=run(mix); s,o=ob(m); base=base or m
    d=sorted(ob(m,c)[1]-ob(base,c)[1] for c in reps)
    print(f"{T} tries {'+'.join(mix):18s} {s['seen']:.3f} {s['harder']:.3f} {s['unseen']:.3f} = {o:.3f}  tokens {tok:.0f}  vs R2 {o-ob(base)[1]:+.3f} ({d[10]:+.3f} to {d[389]:+.3f})",flush=True)
