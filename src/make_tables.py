"""Turn Kaggle results (summary.csv + runs/*/train_log.jsonl) into LaTeX tables + figures for the report.

python src/make_tables.py --res results_kaggle --out report/gen
"""
import argparse, json, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--res", required=True); ap.add_argument("--out", default="report/gen")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = pd.read_csv(f"{a.res}/summary.csv")
S["variant"] = np.select([S.paraphrase.astype(str) == "True", S.perturb.astype(str) == "noise",
                          S.perturb.astype(str) == "blur"], ["para", "noise", "blur"], "clean")
pc = lambda x: "--" if pd.isna(x) else f"{100 * x:.1f}"
f3 = lambda x: "--" if pd.isna(x) else f"{x:.3f}"
V = S[S.task == "vqa"]


def get(run, variant="clean"):
    r = V[(V.run == run) & (V.variant == variant)]
    return r.iloc[0] if len(r) else None


WIDE = {"main", "cv", "selective", "robust", "ablate", "caption"}  # too wide for one column of the two-column report


def tex(name, header, rows, cap):
    env = "table*" if name in WIDE else "table"
    body = "\n".join(" & ".join(map(str, r)) + r" \\" for r in rows)
    open(f"{a.out}/{name}.tex", "w").write(
        "\\begin{%s}[t]\\centering\\small\n\\caption{%s}\\label{tab:%s}\n\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}{l%s}\n\\toprule\n%s \\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{%s}\n"
        % (env, cap, name, "c" * (len(header) - 1), " & ".join(header), body, env))
    open(f"{a.out}/{name}_body.tex", "w").write(  # bare tabular for the Beamer slides
        "\\begin{tabular}{l%s}\n\\toprule\n%s \\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n"
        % ("c" * (len(header) - 1), " & ".join(header), body))
    print(f"== {name}\n" + pd.DataFrame(rows, columns=header).to_string(index=False))


# T1: main comparison on fold 0
models = [("Zero-shot BLIP", "zs_f0"), ("LoRA, hard targets", "vqa_collapse_f0"), ("LoRA, hedge targets (ours)", "vqa_keep_f0")]
rows = []
for lab, run in models:
    r = get(run)
    if r is None: continue
    rows.append([lab, pc(r.acc_all_hard), pc(r.acc_clear), pc(r.acc_amb), pc(r.hedge_rate_amb), pc(r.hedge_rate_clear),
                 f3(r.hedge_f1), pc(r.selective_acc), pc(r.coverage), f3(r.auroc_amb_posthoc_margin), f3(r.auroc_amb_p_uncertain)])
tex("main", ["Model", "Acc", "Acc$_{clear}$", "Acc$_{amb}$", "Hedge$_{amb}$", "Hedge$_{clear}$", "Hedge F1",
             "Sel.\\ acc", "Cov.", "AUROC$_{margin}$", "AUROC$_{unc}$"], rows,
    "Grounded VQA on held-out spatial fold 0. Acc uses the polarity of the answer (hedged answers count by their lean). "
    "Hedge$_{amb}$/Hedge$_{clear}$: how often the model hedges on ambiguous/clear items. AUROC: ranking ambiguous above clear items "
    "by the post-hoc yes/no margin vs.\\ by P(\\texttt{uncertain}).")

# T1b: matched-coverage selective answering, all 5 folds, recomputed from the per-item predictions.
# Coverage is fixed to the hedge model's own answer rate on that fold, so all three rules abstain equally often.
def preds(run, f):
    p = glob.glob(f"{a.res}/results/{run}/vqa_f{f}_lora_preds.jsonl")
    return pd.read_json(p[0], lines=True) if p else None


def margin_select(P, cov):
    p = P.p_yes / (P.p_yes + P.p_no + 1e-9)
    corr = np.where(p >= 0.5, "yes", "no") == P.hard_answer
    amb = P.ambiguous.astype(bool).values
    keep = np.argsort(-np.abs(2 * p.values - 1))[:int(round(cov * len(P)))]
    flag = np.ones(len(P), bool); flag[keep] = False  # abstained items
    tp = (flag & amb).sum(); f1 = 2 * tp / (flag.sum() + amb.sum())
    return corr.values[keep].mean(), f1, corr.values[flag].mean()


acc = {k: [] for k in ("cov", "learned", "learned_f1", "learned_abst", "hard", "hard_f1", "hard_abst", "own", "own_f1", "own_abst")}
for f in range(5):
    K, Cp = preds(f"vqa_keep_f{f}", f), preds(f"vqa_collapse_f{f}", f)
    if K is None or Cp is None: continue
    hedged = K.pn.str.startswith("hedge").values
    cov = 1 - hedged.mean(); amb = K.ambiguous.astype(bool).values
    lean = K.pn.str.replace("hedge-", "", regex=False).values == K.hard_answer.values
    acc["cov"].append(cov); acc["learned"].append(lean[~hedged].mean()); acc["learned_abst"].append(lean[hedged].mean())
    acc["learned_f1"].append(2 * (hedged & amb).sum() / (hedged.sum() + amb.sum()))
    for key, P in (("hard", Cp), ("own", K)):
        s, f1_, ab = margin_select(P, cov); acc[key].append(s); acc[key + "_f1"].append(f1_); acc[key + "_abst"].append(ab)
if acc["cov"]:
    ms = lambda v, s=100: f"{s*np.mean(v):.{1 if s == 100 else 3}f} $\\pm$ {s*np.std(v, ddof=1):.{1 if s == 100 else 3}f}"
    rows = [["Verbal hedge of hedge-trained model (ours)", ms(acc["cov"]), ms(acc["learned"]), ms(acc["learned_f1"], 1), ms(acc["learned_abst"])],
            ["Post-hoc margin, hard-label model", ms(acc["cov"]), ms(acc["hard"]), ms(acc["hard_f1"], 1), ms(acc["hard_abst"])],
            ["Post-hoc margin, hedge-trained model", ms(acc["cov"]), ms(acc["own"]), ms(acc["own_f1"], 1), ms(acc["own_abst"])]]
    tex("selective", ["Abstention rule", "Coverage", "Selective acc", "Hedge F1", "Acc.\\ on abstained"], rows,
        "Selective answering at matched coverage (mean $\\pm$ std over 5 spatial folds). Each rule abstains on the same fraction of "
        "items: the fraction the hedge-trained model verbally hedges. Hedge F1 scores the abstained set against the measurement-ambiguous items. "
        "Low accuracy on abstained items means the rule abstains where the model would have been wrong.")
    json.dump({k: float(np.mean(v)) for k, v in acc.items()}, open(f"{a.out}/selective.json", "w"), indent=1)

# T2: robustness
rows = []
for lab, run in models:
    vals = [get(run, v) for v in ("clean", "para", "noise", "blur")]
    if vals[0] is None: continue
    rows.append([lab] + [pc(v.acc_all_hard) if v is not None else "--" for v in vals] +
                [pc(vals[1].hedge_rate_amb) if vals[1] is not None else "--"])
tex("robust", ["Model", "Clean", "Paraphrased Q", "Gaussian noise", "Blur", "Hedge$_{amb}$ (para)"], rows,
    "Robustness on fold 0 (accuracy, \\%).")

# T3: 5-fold spatial CV
rows = []
for lab, mode in (("Hard targets", "collapse"), ("Hedge targets (ours)", "keep")):
    R = pd.DataFrame([get(f"vqa_{mode}_f{f}") for f in range(5) if get(f"vqa_{mode}_f{f}") is not None])
    if R.empty: continue
    ms = lambda col: f"{100*R[col].mean():.1f} $\\pm$ {100*R[col].std():.1f}" if col in R and R[col].notna().any() else "--"
    m3 = lambda col: f"{R[col].mean():.3f} $\\pm$ {R[col].std():.3f}" if col in R and R[col].notna().any() else "--"
    rows.append([lab, len(R), ms("acc_all_hard"), ms("acc_amb"), ms("hedge_rate_amb"), m3("hedge_f1"),
                 ms("selective_acc"), m3("auroc_amb_posthoc_margin"), m3("auroc_amb_p_uncertain")])
tex("cv", ["Targets", "Folds", "Acc", "Acc$_{amb}$", "Hedge$_{amb}$", "Hedge F1", "Sel.\\ acc", "AUROC$_{margin}$", "AUROC$_{unc}$"],
    rows, "Spatial-block cross-validation (mean $\\pm$ std over folds; 1$^\\circ$ blocks, re-drawn each run).")

# T4: LoRA configuration ablations (fold 0)
rows = []
for lab, run in [("r16, text+vision, lr 2e-4, x4 oversample (default)", "vqa_keep_f0"), ("text-only targets", "abl_text_only"),
                 ("rank 4", "abl_r4"), ("rank 64", "abl_r64"), ("lr 5e-5", "abl_lr5e-5"),
                 ("no oversampling of ambiguous", "abl_no_oversample"), ("(NDVI,R,G) false-colour input", "abl_ndvi_input")]:
    r = get(run)
    if r is None: continue
    rows.append([lab, pc(r.acc_all_hard), pc(r.acc_amb), pc(r.hedge_rate_amb), f3(r.hedge_f1), f3(r.auroc_amb_p_uncertain)])
tex("ablate", ["Configuration", "Acc", "Acc$_{amb}$", "Hedge$_{amb}$", "Hedge F1", "AUROC$_{unc}$"], rows,
    "LoRA configuration ablations (fold 0, hedge targets).")

# T5: captioning
C = S[S.task == "cap"]
rows = []
for lab, run in (("Zero-shot BLIP", "cap_zs_f0"), ("LoRA, text+vision", "cap_f0"), ("LoRA, text only", "cap_textonly_f0")):
    r = C[C.run == run]
    if r.empty: continue
    r = r.iloc[0]
    rows.append([lab, f3(r.BLEU4), f3(r.ROUGE_L), f3(r.CIDEr), f"{r.mean_len:.1f}", pc(r.model_green_claims),
                 pc(r.model_green_contradicted), pc(r.model_dry_contradicted)])
    teacher = r
if rows:
    rows.append(["Teacher (Llama3-LLaVA) captions", "--", "--", "--", "--", pc(teacher.teacher_green_claims),
                 pc(teacher.teacher_green_contradicted), pc(teacher.teacher_dry_contradicted)])
tex("caption", ["Captioner", "BLEU-4", "ROUGE-L", "CIDEr", "Len", "Green claims", "Green contra.", "Dry contra."], rows,
    "Captioning vs.\\ Llama3 reference captions (fold 0) and NDVI consistency of greenness claims. "
    "Green contradicted: claim of green/lush vegetation with median field NDVI $<0.35$; dry contradicted: claim of dry/brown/bare with NDVI $>0.6$.")

# F1: confident-error rate vs distance to the decision threshold
fig, ax = plt.subplots(figsize=(4.2, 2.8))
bins = ["<1", "1-2", "2-4", ">=4"]
for i, (lab, run) in enumerate(models):
    r = get(run)
    if r is None or pd.isna(r.confident_error_rate_by_margin): continue
    d = json.loads(r.confident_error_rate_by_margin)
    ax.bar(np.arange(4) + (i - 1) * 0.27, [100 * d.get(b, np.nan) for b in bins], 0.27, label=lab)
ax.set_xticks(range(4)); ax.set_xticklabels(["<1", "1–2", "2–4", "≥4"])
ax.set_xlabel("|measurement − threshold| / hedge margin"); ax.set_ylabel("confident errors (%)")
ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(f"{a.out}/margin_errors.pdf")

# F2: training curves
fig, ax = plt.subplots(figsize=(4.2, 2.8))
for run in ("vqa_keep_f0", "vqa_collapse_f0", "cap_f0"):
    p = f"{a.res}/runs/{run}/train_log.jsonl"
    if not os.path.exists(p): continue
    L = pd.read_json(p, lines=True)
    if L.empty: continue
    ax.plot(L.step, L.loss.rolling(10, min_periods=1).mean(), label=run)
ax.set_xlabel("step"); ax.set_ylabel("train loss (smoothed)"); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(f"{a.out}/train_curves.pdf")
print("figures + tables in", a.out)
