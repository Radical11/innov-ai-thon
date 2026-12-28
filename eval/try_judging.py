"""Side test: can the model judge its own tries, and does a short follow-up call rescue tries that ran out of space?

  python eval/try_judging.py merged/base judged.json      # run from the repo folder; needs a GPU with 8 GB
  python eval/score_judging.py judged.json                # no GPU

Uses the saved answers in logs/mock600_round2_taught_merged.generations.jsonl.gz. Results: report/judging_test.md. Not part of our entry.
"""
import sys,json,gzip,time,torch
sys.path[:0]=['.','kit','eval']
import solve
from build_mock_test import read_jsonl
from transformers import AutoTokenizer,AutoModelForCausalLM
M,OUT=sys.argv[1:3]; LIM=int(sys.argv[3]) if len(sys.argv)>3 else 10**9
tok=AutoTokenizer.from_pretrained(M); model=AutoModelForCausalLM.from_pretrained(M,dtype=torch.float16,attn_implementation="sdpa").cuda().eval()
rows={r["id"]:r for r in read_jsonl("data/mock/mock_test.jsonl")}
gens=[json.loads(l) for l in gzip.open("logs/mock600_round2_taught_merged.generations.jsonl.gz","rt",encoding="utf-8")][:LIM]
def chat(msgs): return tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
def solve_prompt(q): return chat([{"role":"system","content":solve.SYSTEM},{"role":"user","content":q}])
JS="You check solutions to logic and aptitude puzzles."
def judge_prompt(q,t): return chat([{"role":"system","content":JS},{"role":"user","content":f"Puzzle:\n{q}\n\nProposed solution:\n{t}\n\nIs the final answer correct? Reply with one word: Yes or No."}])
YES,NO=[tok.encode(w,add_special_tokens=False)[0] for w in ("Yes","No")]
LAST="You have run out of space. Using your work so far, reply with only the final line, in the form 'ANSWER: <answer>'."
def batches(items,cap):
    items=sorted(items,key=lambda x:-len(x["ids"])); i=0
    while i<len(items):
        n=max(1,cap//len(items[i]["ids"])); yield items[i:i+n]; i+=n
def pad(b,left):
    L=max(len(x["ids"]) for x in b); P=tok.pad_token_id
    f=(lambda x:[P]*(L-len(x))+x) if left else (lambda x:x+[P]*(L-len(x)))
    m=(lambda x:[0]*(L-len(x))+[1]*len(x)) if left else (lambda x:[1]*len(x)+[0]*(L-len(x)))
    return torch.tensor([f(x["ids"]) for x in b]).cuda(),torch.tensor([m(x["ids"]) for x in b]).cuda()
res=[{"id":g["id"],"sample":g["sample"],"n_tokens":g["n_tokens"],"answer":solve.extract_answer(g["text"])} for g in gens]
t0=time.time()
with torch.inference_mode():
    todo=[{"i":i,"ids":tok(judge_prompt(rows[g["id"]]["question"],g["text"].strip()),add_special_tokens=False)["input_ids"]} for i,g in enumerate(gens) if solve.vote_key(res[i]["answer"])]
    done=0
    for b in batches(todo,6000):
        done+=len(b); 
        if done%200<len(b): print(done,f"{time.time()-t0:.0f}s",flush=True)
        x,m=pad(b,False); h=model.model(input_ids=x,attention_mask=m).last_hidden_state
        h=h[torch.arange(len(b)),m.sum(1)-1]; lg=model.lm_head(h).float()
        for k,z in zip(b,(lg[:,YES]-lg[:,NO]).tolist()): res[k["i"]]["judge"]=z
    print(f"judge {len(todo)} in {time.time()-t0:.0f}s",flush=True); t0=time.time(); json.dump(res,open(OUT,"w",encoding="utf-8"),ensure_ascii=False)
    todo=[]
    for i,g in enumerate(gens):
        if solve.vote_key(res[i]["answer"]):
            p=tok(solve_prompt(rows[g["id"]]["question"]),add_special_tokens=False)["input_ids"]; a=tok(g["text"],add_special_tokens=False)["input_ids"]; todo.append({"i":i,"ids":p+a,"p":len(p)})
    for b in batches(todo,5000):
        x,m=pad(b,False); h=model.model(input_ids=x,attention_mask=m).last_hidden_state
        for j,k in enumerate(b):
            s,e=k["p"],len(k["ids"]); lp=torch.log_softmax(model.lm_head(h[j,s-1:e-1]).float(),-1).gather(1,x[j,s:e,None])[:,0]
            res[k["i"]].update(lp_mean=lp.mean().item(),lp_min=lp.min().item(),lp_sum=lp.sum().item(),lp_last=lp[-8:].sum().item())
    print(f"logprobs {len(todo)} in {time.time()-t0:.0f}s",flush=True); t0=time.time()
    todo=[{"i":i,"ids":tok(solve_prompt(rows[g["id"]]["question"])+g["text"]+"<|im_end|>\n<|im_start|>user\n"+LAST+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",add_special_tokens=False)["input_ids"]} for i,g in enumerate(gens) if not solve.vote_key(res[i]["answer"])]
    for b in batches(todo,5000):
        x,m=pad(b,True); o=model.generate(input_ids=x,attention_mask=m,max_new_tokens=32,do_sample=False,temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id)
        for k,t in zip(b,tok.batch_decode(o[:,x.shape[1]:],skip_special_tokens=True)): res[k["i"]]["rescue"]=t
    print(f"rescue {len(todo)} in {time.time()-t0:.0f}s",flush=True)
json.dump(res,open(OUT,"w",encoding="utf-8"),ensure_ascii=False)
