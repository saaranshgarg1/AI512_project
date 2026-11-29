"""Build self-contained Kaggle script kernels (src/*.py embedded) and their kernel-metadata.json.

python kaggle/build.py            -> kaggle/k_prep/, kaggle/k_gpu/
kaggle kernels push -p kaggle/k_prep
"""
import json, os, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER = "saaranshgarg"
SRC = {os.path.basename(p): open(p).read() for p in sorted(glob.glob(f"{ROOT}/src/*.py"))}

HEADER = f'''import os, subprocess, sys, time, glob
SRC_FILES = {SRC!r}
os.makedirs("/kaggle/working/src", exist_ok=True)
for k, v in SRC_FILES.items():
    open(f"/kaggle/working/src/{{k}}", "w").write(v)
def sh(c):
    print("+", c, flush=True); t = time.time()
    r = subprocess.call(c, shell=True); print(f"  rc={{r}} {{time.time()-t:.0f}}s", flush=True); return r
'''

PREP = HEADER + '''
sh('pip install -q "zarr<3" "xarray<2024.11" numcodecs')
sh("nproc; free -g; df -h /tmp /kaggle/working")
rc = sh("cd /kaggle/working && python src/stream_prep.py --shards 1-60 --out /tmp/agri --raw /tmp/raw --workers 4")
if rc == 0:
    sh("cd /tmp/agri && tar cf /kaggle/working/agri_img.tar img && cp manifest_train.jsonl /kaggle/working/")
    sh("ls -la /kaggle/working")
'''

GPU = HEADER + '''
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -g")
sh('pip install -q "transformers==4.57.6" "peft==0.21.2" rouge_score pycocoevalcap 2>&1 | tail -2')
sh('pip uninstall -y -q torchao')  # Kaggle ships torchao 0.10; peft>=0.18 rejects <0.16 and we do not use it
sh('python -c "import peft, transformers, torch; print(peft.__version__, transformers.__version__, torch.__version__)"')
inp = glob.glob("/kaggle/input/**/manifest_train.jsonl", recursive=True)[0]
d = os.path.dirname(inp)
sh(f"mkdir -p /tmp/agri && tar xf {d}/agri_img.tar -C /tmp/agri && cp {inp} /tmp/agri/")
os.environ["IMG_ROOT"] = "/tmp/agri"
ad = glob.glob("/kaggle/input/**/runs/vqa_keep_f0/adapter_config.json", recursive=True)  # reeval: adapters from the training kernel
ADAPTERS = f" --adapters {os.path.dirname(os.path.dirname(ad[0]))}" if ad else ""
print("adapters:", ADAPTERS, flush=True)
import pandas as pd  # slim manifest once (parquet loads in 0.1 s vs ~8 s JSON per job)
fixed = glob.glob("/kaggle/input/**/manifest.parquet", recursive=True)
if fixed:  # caption-corrected manifest (see README: duplicate-key bug)
    sh(f"cp {fixed[0]} /tmp/agri/manifest.parquet")
else:
    m = pd.read_json("/tmp/agri/manifest_train.jsonl", lines=True)
    m[m.task.isin(["vqa", "cap"])].drop(columns=["overture"]).reset_index(drop=True).to_parquet("/tmp/agri/manifest.parquet")
    del m
sh(f"cd /kaggle/working && python src/gpu_runner.py --manifest /tmp/agri/manifest.parquet --out /kaggle/working "
   f"--hours {os.environ.get('HOURS', '10.5')} --phases {os.environ.get('PHASES', 'main,cv,ablate')}" + ADAPTERS)
sh("cd /kaggle/working && rm -rf src && du -sh runs results")
'''


def write(name, code, gpu, sources=()):
    d = f"{ROOT}/kaggle/{name}"; os.makedirs(d, exist_ok=True)
    open(f"{d}/run.py", "w").write(code)
    meta = dict(id=f"{USER}/{name.replace('k_', 'agri-ssl4eo-')}", title=name.replace("k_", "agri-ssl4eo-"),
                code_file="run.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=gpu, enable_internet=True, dataset_sources=[], competition_sources=[],
                kernel_sources=list(sources), model_sources=[])
    if gpu: meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("built", d, meta["id"])


write("k_prep", PREP, gpu=False)
write("k_gpu", GPU, gpu=True, sources=[f"{USER}/agri-ssl4eo-prep"])
write("k_cap", GPU.replace("os.environ.get('PHASES', 'main,cv,ablate')", "'caption'"), gpu=True,
      sources=[f"{USER}/agri-ssl4eo-prep"])
write("k_eval", GPU.replace("os.environ.get('PHASES', 'main,cv,ablate')", "'reeval'").replace("'10.5'", "'3'"), gpu=True,
      sources=[f"{USER}/agri-ssl4eo-prep", f"{USER}/agri-ssl4eo-gpu"])
for k in ("k_gpu", "k_cap", "k_eval"):  # caption-corrected manifest dataset
    m = json.load(open(f"{ROOT}/kaggle/{k}/kernel-metadata.json")); m["dataset_sources"] = [f"{USER}/agri-ssl4eo-manifest"]
    json.dump(m, open(f"{ROOT}/kaggle/{k}/kernel-metadata.json", "w"), indent=1)
