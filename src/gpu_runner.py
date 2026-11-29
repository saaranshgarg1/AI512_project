"""Run the experiment queue on Kaggle T4 x2: two independent single-GPU lanes (no DDP), priority order,
hard deadline, every job's output kept even if a later one fails.

python src/gpu_runner.py --manifest /tmp/agri/manifest_train.jsonl --out /kaggle/working
SMOKE=1 -> tiny CPU dry run (catches bugs before spending GPU time).
"""
import argparse, json, os, subprocess, sys, threading, time, glob, queue

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--out", default="/kaggle/working")
ap.add_argument("--hours", type=float, default=10.5, help="stop launching new jobs after this")
ap.add_argument("--phases", default="zs,main,caption,cv,ablate")
ap.add_argument("--adapters", default=None, help="dir with trained runs/* (reeval phase); default OUT/runs")
a = ap.parse_args()
SMOKE = os.environ.get("SMOKE") == "1"
SRC = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
T0 = time.time()

if SMOKE:
    STEPS, CAP_STEPS, BS, NVQA, NCAP, LANES = 2, 2, 2, 24, 4, ["", ""]
    TR = ["--mp", "no", "--workers", "0", "--max_train", "64"]
else:
    STEPS, CAP_STEPS, BS, NVQA, NCAP, LANES = 4000, 3000, 16, 8000, 600, ["0", "1"]
    TR = ["--half_base", "--mp", "fp16", "--workers", "3"]
M, R = a.manifest, a.out


def train(name, task, fold=0, extra=(), env=None, steps=None):
    return dict(name=name, env=env or {}, cmd=[PY, f"{SRC}/train_lora.py", "--task", task, "--manifest", M,
                "--fold", str(fold), "--bs", str(BS), "--max_steps", str(steps or STEPS),
                "--out", f"{R}/runs/{name}", *TR, *extra])


def ev(name, task, fold=0, adapter=None, extra=(), env=None, n=None):
    cmd = [PY, f"{SRC}/evaluate.py", "--task", task, "--manifest", M, "--fold", str(fold),
           "--n", str(n or (NVQA if task == "vqa" else NCAP)), "--bs", "64" if task == "vqa" else "24",
           "--out", f"{R}/results/{name}", *extra]
    if adapter: cmd += ["--adapter", f"{a.adapters or R + '/runs'}/{adapter}"]
    if task == "vqa": cmd += ["--score"]
    return dict(name=f"eval:{name}:{' '.join(extra) or 'clean'}", env=env or {}, cmd=cmd)


AMB = ["--amb_weight", "4"]
ROB = [(), ("--paraphrase",), ("--perturb", "noise"), ("--perturb", "blur")]
# Each chain runs sequentially on one lane; chains are distributed over the two lanes in order.
chains = {"zs": [], "main": [], "caption": [], "cv": [], "ablate": [], "reeval": []}
# caption phase = two chains so both GPUs are busy: (zero-shot + LoRA text+vision) | (LoRA text-only ablation)
chains["zs"] += [[ev("zs_f0", "vqa", 0, None, r) for r in ROB]]
for mode in ("keep", "collapse"):          # THE novelty comparison: identical data, hedge vs hard targets
    n = f"vqa_{mode}_f0"
    chains["main"].append([train(n, "vqa", 0, [*AMB, "--hedge_mode", mode])] + [ev(n, "vqa", 0, n, r) for r in ROB])
chains["caption"] += [[ev("cap_zs_f0", "cap", 0), train("cap_f0", "cap", 0, steps=CAP_STEPS), ev("cap_f0", "cap", 0, "cap_f0")],
                      [train("cap_textonly_f0", "cap", 0, ["--targets", "text"], steps=CAP_STEPS),
                       ev("cap_textonly_f0", "cap", 0, "cap_textonly_f0")]]
for f in (1, 2, 3, 4):                     # 5-fold spatial CV (fold 0 already above)
    for mode in ("keep", "collapse"):
        n = f"vqa_{mode}_f{f}"
        chains["cv"].append([train(n, "vqa", f, [*AMB, "--hedge_mode", mode]), ev(n, "vqa", f, n)])
for n, extra, env in [("abl_text_only", ["--targets", "text"], None), ("abl_r4", ["--rank", "4", "--alpha", "8"], None),
                      ("abl_r64", ["--rank", "64", "--alpha", "128"], None), ("abl_lr5e-5", ["--lr", "5e-5"], None),
                      ("abl_ndvi_input", [], {"IMG_COL": "img_ndvi"}), ("abl_no_oversample", [], None)]:
    amb = [] if n == "abl_no_oversample" else AMB
    chains["ablate"].append([train(n, "vqa", 0, [*amb, *extra], env), ev(n, "vqa", 0, n, env=env)])

# reeval: re-score already-trained VQA adapters (evaluation-only fix); one eval per chain so both lanes stay balanced
chains["reeval"] += [[ev("zs_f0", "vqa", 0, None, r)] for r in ROB]
for mode in ("keep", "collapse"):
    chains["reeval"] += [[ev(f"vqa_{mode}_f0", "vqa", 0, f"vqa_{mode}_f0", r)] for r in ROB]
    chains["reeval"] += [[ev(f"vqa_{mode}_f{f}", "vqa", f, f"vqa_{mode}_f{f}")] for f in (1, 2, 3, 4)]
for n in ("abl_text_only", "abl_r4", "abl_r64", "abl_lr5e-5", "abl_ndvi_input", "abl_no_oversample"):
    chains["reeval"] += [[ev(n, "vqa", 0, n, env={"IMG_COL": "img_ndvi"} if n == "abl_ndvi_input" else None)]]

Q = queue.Queue()
for ph in a.phases.split(","):
    for c in chains[ph]: Q.put(c)
os.makedirs(f"{R}/logs", exist_ok=True)
status = []


def lane(gpu):
    while True:
        try: chain = Q.get_nowait()
        except queue.Empty: return
        for job in chain:
            if (time.time() - T0) / 3600 > a.hours:
                status.append(dict(job=job["name"], rc="skipped-deadline")); continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false", **job["env"])
            log = f"{R}/logs/{job['name'].replace(':', '_').replace(' ', '_')}.log"
            t = time.time()
            with open(log, "w") as fh:
                rc = subprocess.call(job["cmd"], env=env, stdout=fh, stderr=subprocess.STDOUT)
            rec = dict(job=job["name"], gpu=gpu, rc=rc, min=round((time.time() - t) / 60, 1),
                       at_h=round((time.time() - T0) / 3600, 2))
            status.append(rec); print(rec, flush=True)
            json.dump(status, open(f"{R}/status.json", "w"), indent=1)
            if rc != 0:
                print("".join(open(log).readlines()[-15:]), flush=True)
                if not job["name"].startswith("eval"):
                    break  # training failed -> skip this chain's evals


th = [threading.Thread(target=lane, args=(g,)) for g in LANES]
[t.start() for t in th]; [t.join() for t in th]

# aggregate every result json into one table
rows = []
for f in glob.glob(f"{R}/results/*/*.json"):
    r = json.load(open(f)); r["run"] = f.split("/")[-2]; r["file"] = os.path.basename(f)
    rows.append({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})
import pandas as pd
pd.DataFrame(rows).sort_values(["run", "file"]).to_csv(f"{R}/summary.csv", index=False)
print(f"done in {(time.time()-T0)/3600:.2f} h; {len(rows)} result files")
for f in glob.glob(f"{R}/runs/*/checkpoint*"): subprocess.call(["rm", "-rf", f])
