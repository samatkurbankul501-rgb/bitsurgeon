"""Budget-neutral v2 replay using cached failed-only scores (no fdiag rerun)."""
import json, subprocess, sys
from pathlib import Path
import yaml
from _paths import BS
sys.path.insert(0,str(BS))
import bfcl_runner as br
br.PORT=8093
from passport import bump_recipe, BPW, ORDER
from transformers import AutoTokenizer
w=BS/"work/Qwen3-8B"; tasks=br.load_tasks(include_simple=False); cut=int(len(tasks)*.6); eval_tasks=tasks[cut:]
replay=json.loads((w/"bfcl-replay-pairs.json").read_text()); base=[p["base"] for p in replay]
cur=yaml.safe_load((w/"recipe-quality.yaml").read_text())["tensors"]
v2=yaml.safe_load((w/"recipe-bumped.yaml").read_text())["tensors"]
forced=[n for n in v2 if v2[n]!=cur[n]]
if len(forced)!=5: raise SystemExit(f"expected five original v2 targets, got {forced}")
rec=bump_recipe(w,w/"fdiag-failed-v2/scores.json",forced=forced,global_scores_file=w/"fdiag/scores.json",neutral=True)
nm=w/"bs-surg-v2-neutral.gguf"
if not nm.exists():
 r=subprocess.run([str(BS/"bs-src/target/release/bitsurgeon"),"export",str(w/"model-f16.gguf"),"--recipe",str(rec),"--llama-quantize",str(BS/"llama.cpp/build/bin/llama-quantize"),"--out",str(nm),"--imatrix",str(w/"imatrix.dat"),"--threads","16"],capture_output=True,text=True)
 if "OK: all" not in r.stdout: raise SystemExit(r.stdout[-400:]+r.stderr[-400:])
tok=AutoTokenizer.from_pretrained(str(BS/"models/Qwen3-8B")); trigger=tok.convert_tokens_to_ids("<tool_"+"call>")
q=br.run_side(nm,eval_tasks,False,tok,trigger); pairs=br.pairs_of(eval_tasks,base,q)
(w/"bfcl-v2-neutral-pairs.json").write_text(json.dumps(pairs))
subprocess.run([str(BS/"bs-src/target/release/bitsurgeon"),"certify","--pairs",str(w/"bfcl-v2-neutral-pairs.json"),"--margin-pp","2.0","--out",str(w/"bfcl-v2-neutral-passport.json")],check=True)
print("=== SURGICAL-V2-NEUTRAL COMPLETE ===")