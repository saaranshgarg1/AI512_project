"""Local demo for the LoRA-BLIP agri VQA model. Stdlib HTTP server, no new dependencies.

    python demo/server.py              # http://127.0.0.1:8000
    python demo/server.py --no-model   # UI only; model calls return 503
    python demo/server.py --cpu        # force CPU (default: CUDA if available)

Model weights download from HF on first run (~1 GB per BLIP-base).
"""
import argparse, json, os, random, re, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, unquote

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_ROOT = os.path.join(ROOT, "data", "agri")
MANIFEST = os.path.join(IMG_ROOT, "manifest_val.jsonl")
VQA_ADAPTER = os.path.join(ROOT, "results_kaggle", "adapters", "runs", "vqa_keep_f0")
CAP_ADAPTER = os.path.join(ROOT, "results_kaggle", "adapters", "runs", "cap_f0")
VQA_BASE = "Salesforce/blip-vqa-base"
CAP_BASE = "Salesforce/blip-image-captioning-base"

# (threshold, hedge margin) per qtype, mirrored from src/prep_ssl4eo.py:QA
QA = {
    "crop_major": (0.50, 0.10),
    "grass": (0.10, 0.05),
    "water": (0.02, 0.01),
    "green": (0.50, 0.07),
    "bare": (0.50, 0.10),
    "drydown": (0.30, 0.08),
}
ORDER = ["crop_major", "grass", "water", "green", "bare", "drydown"]

HEDGE = re.compile(r"\b(probably|likely|possibly|maybe|uncertain|unclear|perhaps|partly|some)\b")
YES = {"yes", "yeah", "true", "definitely", "certainly"}
NO = {"no", "none", "false", "not"}


def norm_answer(a):
    """Free text -> yes | no | hedge-yes | hedge-no | hedge | other."""
    a = (a or "").lower().strip()
    toks = set(re.findall(r"[a-z]+", a))
    pol = "yes" if toks & YES else "no" if toks & NO else None
    if HEDGE.search(a):
        return f"hedge-{pol}" if pol else "hedge"
    return pol or "other"


def polarity(s):
    return "yes" if s.endswith("yes") else "no" if s.endswith("no") else None


# ---------------------------------------------------------------- data

def load_data():
    df = pd.read_json(MANIFEST, lines=True)
    vqa = df[df.task == "vqa"]
    by_img = {}
    for img, g in vqa.groupby("img"):
        rows = {}
        for _, r in g.iterrows():
            thr, mar = QA.get(r.qtype, (None, None))
            rows[r.qtype] = dict(
                qtype=r.qtype, question=r.question, answer=r.answer,
                hard_answer=r.hard_answer, ambiguous=bool(r.ambiguous),
                measure=None if pd.isna(r.measure) else float(r.measure),
                threshold=thr, margin=mar,
            )
        if len(rows) == 6:  # only images with the full question set
            base = g.iloc[0]
            by_img[img] = dict(
                img=img,
                lat=float(base.lat), lon=float(base.lon),
                ndvi_med=float(base.ndvi_med), ndvi_peak=float(base.ndvi_peak),
                crop_frac=float(base.crop_frac), range_frac=float(base.range_frac),
                water_frac=float(base.water_frac),
                qtypes=[rows[q] for q in ORDER if q in rows],
            )
    caps = df[df.task == "cap"].set_index("img").answer.to_dict()
    llava = {}
    for img, g in df[df.task == "llava_qa"].groupby("img"):
        llava[img] = [dict(q=r.question, a=r.answer) for _, r in g.iterrows()]
    for img, rec in by_img.items():
        rec["caption"] = caps.get(img, "")
        rec["llava"] = llava.get(img, [])
    return by_img


# ---------------------------------------------------------------- model

class Model:
    def __init__(self, use_cuda=True, load=True):
        self.state, self.device, self.err = "loading", "cpu", None
        self.lock = threading.Lock()
        self.vqa = self.cap = self.proc_vqa = self.proc_cap = None
        self.use_cuda = use_cuda
        if not load:
            self.state, self.err = "off", "started with --no-model"
            return
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            import torch
            from transformers import BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering
            from peft import PeftModel

            self.device = "cuda" if (self.use_cuda and torch.cuda.is_available()) else "cpu"
            self.proc_vqa = BlipProcessor.from_pretrained(VQA_BASE)
            m = BlipForQuestionAnswering.from_pretrained(VQA_BASE)
            m = PeftModel.from_pretrained(m, VQA_ADAPTER).merge_and_unload()
            self.vqa = m.to(self.device).eval()
            if self.device == "cuda":
                self.vqa = self.vqa.half()
            self.proc_cap = BlipProcessor.from_pretrained(CAP_BASE)
            c = BlipForConditionalGeneration.from_pretrained(CAP_BASE)
            c = PeftModel.from_pretrained(c, CAP_ADAPTER).merge_and_unload()
            self.cap = c.to(self.device).eval()
            if self.device == "cuda":
                self.cap = self.cap.half()
            self.state = "ready"
        except Exception as e:  # surfaced in the UI, not swallowed
            self.state, self.err = "error", f"{type(e).__name__}: {e}"

    def ask(self, img_path, question):
        import torch
        from PIL import Image
        with self.lock:
            im = Image.open(img_path).convert("RGB")
            # pad to 32 exactly as in training (see src/evaluate.py)
            enc = self.proc_vqa(images=im, text=question, return_tensors="pt",
                                padding="max_length", truncation=True, max_length=32).to(self.device)
            if self.device == "cuda":
                enc["pixel_values"] = enc.pixel_values.half()
            with torch.no_grad():
                out = self.vqa.generate(**enc, max_new_tokens=8)
            return self.proc_vqa.batch_decode(out, skip_special_tokens=True)[0].strip()

    def caption(self, img_path):
        import torch
        from PIL import Image
        with self.lock:
            im = Image.open(img_path).convert("RGB")
            enc = self.proc_cap(images=im, return_tensors="pt").to(self.device)
            if self.device == "cuda":
                enc["pixel_values"] = enc.pixel_values.half()
            with torch.no_grad():
                out = self.cap.generate(**enc, max_new_tokens=70, num_beams=3, repetition_penalty=1.3)
            return self.proc_cap.batch_decode(out, skip_special_tokens=True)[0].strip()


# ---------------------------------------------------------------- http

DATA, MODEL, ARGS = {}, None, None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        p = urlparse(self.path).path
        if p in ("/", "/index.html"):
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if p == "/api/status":
            return self._send(200, dict(state=MODEL.state, device=MODEL.device, error=MODEL.err))
        if p == "/api/image":
            img = random.choice(list(DATA))
            rec = dict(DATA[img])
            rec["url"] = "/img/" + img
            return self._send(200, rec)
        if p.startswith("/img/"):
            rel = unquote(p[5:])
            full = os.path.realpath(os.path.join(IMG_ROOT, rel))
            if not full.startswith(os.path.realpath(IMG_ROOT) + os.sep) or not os.path.isfile(full):
                return self._send(404, {"error": "not found"})
            with open(full, "rb") as f:
                return self._send(200, f.read(), "image/jpeg")
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        p = urlparse(self.path).path
        try:
            body = self._json_body()
        except Exception:
            return self._send(400, {"error": "bad json"})
        img = body.get("img", "")
        if img not in DATA:
            return self._send(400, {"error": "unknown image"})
        path = os.path.join(IMG_ROOT, img)
        if MODEL.state != "ready":
            return self._send(503, {"error": f"model {MODEL.state}", "detail": MODEL.err})
        try:
            t = time.time()
            if p == "/api/ask":
                q = (body.get("question") or "").strip()
                if not q:
                    return self._send(400, {"error": "empty question"})
                ans = MODEL.ask(path, q)
                return self._send(200, dict(answer=ans, norm=norm_answer(ans), ms=int((time.time() - t) * 1000)))
            if p == "/api/caption":
                cap = MODEL.caption(path)
                return self._send(200, dict(caption=cap, ms=int((time.time() - t) * 1000)))
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        return self._send(404, {"error": "not found"})


def main():
    global DATA, MODEL, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-model", action="store_true", help="skip loading BLIP (UI only)")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ARGS = ap.parse_args()

    print(f"loading manifest {MANIFEST} ...", flush=True)
    DATA = load_data()
    print(f"  {len(DATA)} images with all 6 question types", flush=True)

    MODEL = Model(use_cuda=not ARGS.cpu, load=not ARGS.no_model)
    if not ARGS.no_model:
        print("loading BLIP (downloads ~1 GB on first run) ...", flush=True)

    srv = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
    print(f"\n  demo -> http://127.0.0.1:{ARGS.port}\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
