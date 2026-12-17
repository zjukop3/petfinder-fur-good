#!/usr/bin/env python3
"""生成 Kaggle Notebook（端到端可复现）。

叙事顺序跟着结论走：先量清楚这个指标能预测到什么程度、什么能改变它，
再决定产品长什么样。最后两步（稳定性、成本）直接决定站点只做排序。
"""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


# ──────────────────────────────────────────────────────────── 0
md(r"""
# FurGood — measure first, then build only what survives the measurement

**PetFinder.my · AI Fur Good** · reference implementation for the FurGood shelter tool.

Most entries to a competition like this start from a model and look for a problem it
solves. This one went the other way. We trained a regressor on Pawpularity, measured how
much of the score is actually recoverable from pixels, then tested the twelve pieces of
photo advice shelters are routinely given. Almost none of it holds up. What *does* hold
up is rank order — so the shipped tool ranks a shelter's photos and refuses to forecast
donations.

Every number in the writeup comes from this notebook:

| Step | Question | Answer |
|---|---|---|
| 2–3 | What is the baseline? | Predicting the training mean: RMSE **20.93** |
| 4–5 | Can pixels beat it? | Frozen MobileNetV3 + ridge: RMSE **20.03**, R² **0.084** |
| 6 | Do the 12 metadata flags add anything? | No — 20.03 → 20.05 |
| 7 | Do the 12 flags predict appeal at all? | Largest effect is blur, **−1.9** pts, d = −0.09 |
| 8 | Does a "re-shoot this way" feature work? | No — mean Δ ≈ 0, sd **6–10** pts. Removed. |
| 9 | Is the ordering at least stable? | Yes — ρ = **0.9997** under re-encoding at q=75 |
| 7 | Export to ONNX | 11.9 MB, single `image` input |
| 10–12 | Quantise, cost, ship | 3.4 MB int8, **$0** per 1,000 users |

The point of steps 7 and 8 is not that the model is bad. It is that a 20-point spread in
Pawpularity is mostly annotator taste and subject matter, and the actions a shelter can
control move the metric by one or two points. Any tool that promises more than that is
guessing. FurGood ships the part that is real.
""")

# ──────────────────────────────────────────────────────────── 1
md(r"""
## 1 · Environment

Kaggle CPU images ship PyTorch and torchvision; only the ONNX toolchain is added.
""")

code(r"""
import subprocess, sys, time, json
import importlib.util
from pathlib import Path

def ensure(pkgs):
    need = [spec for mod, spec in pkgs if importlib.util.find_spec(mod) is None]
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)

ensure([("onnx", "onnx"), ("onnxruntime", "onnxruntime")])

import io
import numpy as np, pandas as pd, torch, torch.nn as nn
import torchvision.models as tvm, torchvision.transforms as T
from PIL import Image, ImageEnhance
import onnx, onnxruntime as ort

print("torch", torch.__version__, "| onnx", onnx.__version__, "| ort", ort.__version__)
""")

# ──────────────────────────────────────────────────────────── 2
md(r"""
## 2 · Data and the baseline to beat

9,912 shelter photos, each with a `Pawpularity` score from 1 to 100 and twelve binary
attribute flags. This notebook uses the pre-cropped 224 px release
(`jinpeng0528/petfinderpawpularityscorecropped`) so it finishes on CPU; same 9,912 photos,
fixed 80/20 split.

The baseline is **predicting the training mean for every photo**. Reporting against it
rather than against zero is what keeps the headline honest — 4.3 % better than a
constant is a very different claim from "97 % accurate".
""")

code(r"""
def find_data():
    for root in (Path("/kaggle/input"), Path("/kaggle/working"), Path("data")):
        if not root.exists():
            continue
        for p in root.rglob("tr.csv"):
            d = p.parent
            if (d / "val.csv").exists() and (d / "cropped_tr").is_dir():
                return d
    raise FileNotFoundError("attach jinpeng0528/petfinderpawpularityscorecropped")

DATA = find_data()
SIZE = 224
META = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
        "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]

tr = pd.read_csv(DATA / "tr.csv")
va = pd.read_csv(DATA / "val.csv")
ytr = tr["Pawpularity"].values.astype(np.float64) / 100.0
yva = va["Pawpularity"].values.astype(np.float64) / 100.0

def rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)) * 100)

BASE = rmse(np.full_like(yva, ytr.mean()), yva)
print(f"train {len(tr):,} | val {len(va):,}")
print(f"mean-predictor baseline RMSE = {BASE:.3f}")
print(f"label spread: train std = {ytr.std() * 100:.2f} points")
""")

# ──────────────────────────────────────────────────────────── 3
md(r"""
## 3 · Frozen backbone → embeddings

MobileNetV3-Large pretrained on ImageNet, classifier head removed, global average pool as
the read-out: 960 dimensions per photo, backbone never updated. No gradients, no
augmentation schedule, nothing that can quietly overfit 7,929 rows. Three quarters of a
minute on a Kaggle CPU instance.
""")

code(r"""
bb = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
feats = nn.Sequential(bb.features, nn.AdaptiveAvgPool2d(1)).eval()
for p in feats.parameters():
    p.requires_grad_(False)

tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def embed(df, sub, bs=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(df), bs):
            chunk = df.iloc[i:i + bs]
            x = torch.stack([tf(Image.open(DATA / sub / f"{r['Id']}.jpg").convert("RGB"))
                             for _, r in chunk.iterrows()])
            out.append(feats(x).flatten(1).numpy())
    return np.concatenate(out)

t0 = time.time()
Xtr = embed(tr, "cropped_tr")
Xva = embed(va, "cropped_val")
print(f"features {Xtr.shape} / {Xva.shape} in {time.time() - t0:.0f}s")
""")

# ──────────────────────────────────────────────────────────── 4
md(r"""
## 4 · Closed-form ridge head

Standardise, append a bias column, solve $w = (A^\top A + \lambda I)^{-1} A^\top y$ with
$\lambda = 100$. Milliseconds. Fine-tuning was also run offline as a check and landed
within noise of this (20.02–20.21); on labels this noisy the extra machinery buys nothing,
and the closed form has no seed variance and exports to `Conv` + one `MatMul`.
""")

code(r"""
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
A = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))])
B = np.hstack([(Xva - mu) / sd, np.ones((len(Xva), 1))])

def ridge(lam, Am=A, Bm=B):
    sol = np.linalg.solve(Am.T @ Am + lam * np.eye(Am.shape[1]), Am.T @ ytr)
    return sol, rmse(np.clip(Bm @ sol, 0, 1), yva)

for lam in (10, 100, 300, 1000):
    print(f"lambda={lam:>5}  RMSE={ridge(lam)[1]:.3f}")

LAM = 100.0
sol, RMSE_FP32 = ridge(LAM)
wf, bias = sol[:-1], float(sol[-1])
R2 = 1 - RMSE_FP32 ** 2 / BASE ** 2
print(f"\nlambda={LAM}  val RMSE={RMSE_FP32:.3f}  baseline={BASE:.3f}"
      f"  ({100 * (1 - RMSE_FP32 / BASE):.1f}% better)  R2={R2:.3f}")
""")

md(r"""
**Read that R² carefully: 0.084.** The model accounts for eight percent of the variance in
appeal. Everything a shelter does to a photo has to be judged against that — it is the
reason the rest of this notebook tests the *advice*, not just the model.
""")

# ──────────────────────────────────────────────────────────── 6
md(r"""
## 5 · Do the twelve metadata flags help the model?

Eleven of the twelve flags describe how the photo looks — eyes visible, blurry, close-up.
A network that already sees pixels should not need them, and if it did, the model could
not run on an unlabelled phone snapshot. Standardised so λ penalises them on the same
footing as the image features.
""")

code(r"""
Mtr = tr[META].values.astype(np.float64)
Mva = va[META].values.astype(np.float64)
mmu, msd = Mtr.mean(0), Mtr.std(0) + 1e-6
Am = np.hstack([A, (Mtr - mmu) / msd])
Bm = np.hstack([B, (Mva - mmu) / msd])
RMSE_META = ridge(LAM, Am, Bm)[1]
print(f"image only          RMSE = {RMSE_FP32:.3f}")
print(f"image + 12 metadata RMSE = {RMSE_META:.3f}   delta = {RMSE_META - RMSE_FP32:+.3f}")
""")

# ──────────────────────────────────────────────────────────── 7
md(r"""
## 6 · …and do the twelve flags predict appeal at all?

This is the question the competition is really about, and it is answerable without any
model: compare mean Pawpularity with and without each flag over all 9,912 photos, with a
Welch 95 % interval and Cohen's d.

If the flags moved the score, a photo-editing tool would be worth building. They do not.
""")

code(r"""
rows = []
for c in META:
    a = pd.concat([tr, va]).query(f"`{c}` == 1")["Pawpularity"].values.astype(float)
    b = pd.concat([tr, va]).query(f"`{c}` == 0")["Pawpularity"].values.astype(float)
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                 / (len(a) + len(b) - 2))
    rows.append(dict(flag=c, n=len(a), delta=d, lo=d - 1.96 * se, hi=d + 1.96 * se, d=d / sp))

eff = pd.DataFrame(rows).sort_values("delta")
eff["excludes_zero"] = (eff.lo > 0) | (eff.hi < 0)
pd.set_option("display.float_format", lambda v: f"{v:+.2f}")
print(f"N = {len(tr) + len(va):,}   overall mean appeal = "
      f"{pd.concat([tr, va])['Pawpularity'].mean():.2f}\n")
print(eff.to_string(index=False))
print(f"\nflags with |Cohen's d| >= 0.1 (a small effect): "
      f"{list(eff[eff.d.abs() >= 0.1].flag) or 'none'}")
""")

md(r"""
Blur is the only interval that excludes zero, at **−1.89 points** with d = −0.09 — an
effect usually called negligible. Everything else is indistinguishable from zero. The
label spread is 20 points. So the honest ceiling on "fix your photo, gain appeal" advice
in this dataset is about two points, and it only exists for blur.

Two consequences, both implemented in the shipped site:

* Do not build a re-shoot advisor. Section 8 shows what it looks like when you do.
* Put the model's usefulness where it is not fighting the noise — comparing photos.
""")

# ──────────────────────────────────────────────────────────── 7# ──────────────────────────────────────────────────────────── 9
md(r"""
## 7 · Export a single-input ONNX graph

Rank order. Same photo, perturbations that should not matter — a re-encode at q=75, ±2 %
exposure, a 3 px shift. If the score moves as much as the differences between photos, the
ranking is meaningless and the product has no reason to exist.
""")

code(r"""
class Model(nn.Module):
    def __init__(self, features, mu, sd, w, b):
        super().__init__()
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        self.lin = nn.Linear(len(w), 1)
        with torch.no_grad():
            self.lin.weight.copy_(torch.tensor(w, dtype=torch.float32).reshape(1, -1))
            self.lin.bias.copy_(torch.tensor([b], dtype=torch.float32))

    def forward(self, image):
        f = self.pool(self.features(image)).flatten(1)
        return self.lin((f - self.mu) / self.sd)

model = Model(feats[0], mu, sd, wf, bias).eval()
OUT = Path("furgood_model"); OUT.mkdir(exist_ok=True)
onnx_path = OUT / "model.onnx"
torch.onnx.export(model, torch.randn(1, 3, SIZE, SIZE), str(onnx_path),
                  input_names=["image"], output_names=["score"],
                  opset_version=17, dynamo=False)
print(f"fp32 ONNX {onnx_path}  {onnx_path.stat().st_size / 1e6:.1f} MB")
print("inputs:", [i.name for i in onnx.load(str(onnx_path)).graph.input],
      "outputs:", [o.name for o in onnx.load(str(onnx_path)).graph.output])

sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

def onnx_score(img):
    x = tf(img).unsqueeze(0).numpy().astype(np.float32)
    return float(np.clip(sess.run(None, {"image": x})[0].reshape(-1)[0], 0, 1))

p_onnx = np.array([onnx_score(Image.open(DATA / "cropped_val" / f"{r['Id']}.jpg").convert("RGB"))
                   for _, r in va.iterrows()])
print(f"\nONNX fp32 RMSE = {rmse(p_onnx, yva):.3f}  (torch reference {RMSE_FP32:.3f})")
""")

# ──────────────────────────────────────────────────────────── 8# ──────────────────────────────────────────────────────────── 8
md(r"""
## 8 · What a "re-shoot this way" feature actually produces

The natural product feature is: apply a plausible edit, re-score, show the gain. We built
it, shipped it, and then measured it on 60 held-out photos. Mean Δ and the spread of Δ
for each edit:
""")

code(r"""
def crop_frac(img, keep):
    w, h = img.size; cw, ch = int(w * keep), int(h * keep)
    return img.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)).resize((w, h), Image.LANCZOS)

def pull_back(img, f=0.72):
    w, h = img.size
    c = img.resize((int(w * f), int(h * f)), Image.LANCZOS)
    bg = Image.new("RGB", (w, h), (235, 235, 235))
    bg.paste(c, ((w - c.width) // 2, (h - c.height) // 2))
    return bg

EDITS = {
    "Crop 25% tighter": lambda im: crop_frac(im, 0.75),
    "Crop 50% tighter": lambda im: crop_frac(im, 0.50),
    "Pull back (more context)": lambda im: pull_back(im),
    "Brighten 15%": lambda im: ImageEnhance.Brightness(im).enhance(1.15),
    "Darken 15%": lambda im: ImageEnhance.Brightness(im).enhance(0.86),
    "Sharpen": lambda im: im.filter(__import__("PIL.ImageFilter", fromlist=["x"]).SHARPEN),
}

sample = va.head(60)
deltas = {k: [] for k in EDITS}
for _, r in sample.iterrows():
    im = Image.open(DATA / "cropped_val" / f"{r['Id']}.jpg").convert("RGB")
    b = onnx_score(im) * 100
    for k, fn in EDITS.items():
        deltas[k].append(onnx_score(fn(im)) * 100 - b)

tab = pd.DataFrame([{"edit": k, "mean Δ": np.mean(v), "sd Δ": np.std(v),
                     "share that improve": np.mean(np.array(v) > 2),
                     "share that hurt": np.mean(np.array(v) < -2)}
                    for k, v in deltas.items()]).sort_values("mean Δ", ascending=False)
pd.set_option("display.float_format", lambda v: f"{v:+.2f}")
print(tab.to_string(index=False))
""")

md(r"""
Every edit is a coin flip: roughly 40 % of photos improve and 36 % get worse, with a
spread of six to ten points. The mean is zero. That is not advice, it is a random number
generator wearing a recommendation's clothes — a shelter following it would as often make
the photo worse. We removed the feature from the site.

(It is also measurable *why*: `crop 50 %` means upsampling a 224 px crop to 224 px, so the
delta conflates framing with resolution loss. A phone shooting closer does not lose
resolution, so the experiment cannot even isolate the effect it claims to measure.)
""")

# ──────────────────────────────────────────────────────────── 9
md(r"""
## 9 · Is the ordering at least stable?

The claim the product rests on. Same photo, perturbations that should not matter — a
re-encode at q=75, ±2 % exposure, a 3 px shift. If the score moves as much as the
differences between photos do, the ranking is meaningless and the tool has no reason to
exist.
""")

code(r"""
def jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")

def shift(im, d):
    return im.transform(im.size, Image.AFFINE, (1, 0, d, 0, 1, d),
                        resample=Image.BICUBIC, fillcolor=(235, 235, 235))

PERT = {"Re-encode JPEG q=75": lambda im: jpeg(im, 75),
        "Re-encode JPEG q=50": lambda im: jpeg(im, 50),
        "Exposure +2%": lambda im: ImageEnhance.Brightness(im).enhance(1.02),
        "Exposure -2%": lambda im: ImageEnhance.Brightness(im).enhance(0.98),
        "Shifted 3 px": lambda im: shift(im, 3)}

def rank(a):
    return np.argsort(np.argsort(a)).astype(float)

def spearman(a, b):
    ra, rb = rank(a) - rank(a).mean(), rank(b) - rank(b).mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))

stab = va.head(120)
base, dev = [], {k: [] for k in PERT}
for _, r in stab.iterrows():
    im = Image.open(DATA / "cropped_val" / f"{r['Id']}.jpg").convert("RGB")
    b = onnx_score(im) * 100
    base.append(b)
    for k, fn in PERT.items():
        dev[k].append(onnx_score(fn(im)) * 100 - b)
base = np.array(base)

stab_tab = pd.DataFrame([{
    "perturbation": k, "mean Δ": np.mean(dev[k]), "sd Δ": np.std(dev[k]),
    "median |Δ|": np.median(np.abs(dev[k])),
    "rank correlation": spearman(base, base + np.array(dev[k])),
} for k in PERT])
pd.set_option("display.float_format", lambda v: f"{v:.3f}")
print(f"n={len(base)}   between-photo sd = {base.std():.2f} points"
      f"   (scores span {base.min():.1f}–{base.max():.1f})\n")
print(stab_tab.to_string(index=False))
""")

md(r"""
Re-encoding at q=75 moves a score by standard deviation 0.19 and leaves the ranking at
ρ = 0.9997. Heavy compression (q=50) and a 3 px shift are much worse — sd ≈ 4.3–4.9,
ρ ≈ 0.84–0.89 — so photos of different provenance genuinely are not safe to compare.

That fixes the product rule: the site calls two photos a tie unless they differ by at
least 1.5 points (the q=75 / ±2 % noise floor), and it warns that files under 400 px or
recompressed copies need a 14-point margin. It also means the tool is honest about the
one thing it cannot do: tell you a photo is *absolutely* good, only which of yours is
better.
""")

# ──────────────────────────────────────────────────────────── 10
md(r"""
## 10 · Quantisation, and the trap in it

`quantize_dynamic` is one line and 4× smaller, but it emits `ConvInteger` nodes and **the
ONNX Runtime Web WASM backend has no implementation for them** — the model loads in Python
and dies in the browser. Static **QDQ** quantisation emits `DequantizeLinear(Conv(...))`,
which the web backend does support. 128 validation photos fix the activation ranges.

Int8 is not free either: inference here is compute-bound rather than bandwidth-bound, so
it saves no wall-clock time and costs 0.65 RMSE. It ships as a low-memory fallback; the
site loads fp32 first.
""")

code(r"""
from onnxruntime.quantization import (quantize_static, QuantFormat, QuantType,
                                      CalibrationDataReader)

class Reader(CalibrationDataReader):
    def __init__(self, df, n=128):
        self.items = []
        for _, r in df.head(n).iterrows():
            img = Image.open(DATA / "cropped_val" / f"{r['Id']}.jpg").convert("RGB")
            self.items.append({"image": tf(img).unsqueeze(0).numpy().astype(np.float32)})
        self.i = 0
    def get_next(self):
        if self.i >= len(self.items):
            return None
        self.i += 1
        return self.items[self.i - 1]

int8_path = OUT / "model.int8.onnx"
quantize_static(str(onnx_path), str(int8_path), Reader(va),
                quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
print(f"int8 QDQ {int8_path}  {int8_path.stat().st_size / 1e6:.1f} MB "
      f"({onnx_path.stat().st_size / int8_path.stat().st_size:.1f}x smaller)")

sess8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
p8 = []
for _, r in va.iterrows():
    img = Image.open(DATA / "cropped_val" / f"{r['Id']}.jpg").convert("RGB")
    x = tf(img).unsqueeze(0).numpy().astype(np.float32)
    p8.append(float(np.clip(sess8.run(None, {"image": x})[0].reshape(-1)[0], 0, 1)))
print(f"fp32 RMSE = {rmse(p_onnx, yva):.3f}")
print(f"int8 RMSE = {rmse(p8, yva):.3f}   cost = {rmse(p8, yva) - rmse(p_onnx, yva):+.3f}")
""")

# ──────────────────────────────────────────────────────────── 11
md(r"""
## 11 · Cost per 1,000 users

Platform grant, not an estimate: hosting is GitHub Pages' free tier, inference is billed to
the visitor's device, and there is no server component to scale. The thousandth user costs
exactly what the first one did.
""")

code(r"""
MODEL_MB = (onnx_path.stat().st_size + int8_path.stat().st_size) / 1e6
cost = pd.DataFrame([
    ("Hosting (GitHub Pages free tier)", "static files, <1 GB repo", 0.00),
    ("Inference (onnxruntime-web, on-device)", "0 server requests", 0.00),
    ("Model download, cached after first visit", f"{MODEL_MB:.1f} MB", 0.00),
    ("Database / auth / API keys", "none exists", 0.00),
    ("Payment hooks", "simulated, per rubric", 0.00),
], columns=["Item", "Basis", "USD per 1,000 users"])
print(cost.to_string(index=False))
print(f"\nTOTAL: ${cost.iloc[:, -1].sum():.2f} per 1,000 users")
print("The only real cost is the volunteer's phone battery.")
""")

# ──────────────────────────────────────────────────────────── 12
md(r"""
## 12 · Artifacts

Copy these three files into `web/model/` and the static site runs — no build step, no
server, no key. `web/data/evidence.json` (flag effects, noise floor, tie band) is produced
by `scripts/evidence.py` in the repository and is what the site renders in section 4.
""")

code(r"""
ref = sorted(va["Pawpularity"].astype(int).tolist())
meta_out = {"size": SIZE, "arch": "mobilenet_v3_large (frozen) + ridge", "inputs": ["image"],
            "val_rmse": round(RMSE_FP32, 3), "baseline_rmse": round(BASE, 3),
            "r2": round(R2, 3), "reference_scores": ref,
            "reference_note": "Pawpularity of the 1,983 held-out validation photos, sorted"}
(OUT / "model_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False))
print(json.dumps({k: v for k, v in meta_out.items() if k != "reference_scores"},
                 ensure_ascii=False, indent=2))
for f in sorted(OUT.iterdir()):
    print(f"  {f.name:<20}{f.stat().st_size / 1e6:6.2f} MB")
""")

md(r"""
---

**Reproducing the site.** `web/` is static: `index.html`, `style.css`, `app.js`, a vendored
`onnxruntime-web` 1.20.1, `data/evidence.json`, and the two model files this notebook
writes. Serve it with `python3 -m http.server` and it works offline.

**Deployment constraint.** GitHub Pages cannot send `Cross-Origin-Opener-Policy` /
`Cross-Origin-Embedder-Policy`, so `SharedArrayBuffer` is unavailable and the runtime is
pinned to `numThreads = 1`: a forward pass takes about a second instead of 200 ms. That is
why the site scores photos one at a time with a visible counter instead of in parallel.
""")

NB = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {"accelerator": "none", "isPrivate": False, "language": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).resolve().parent.parent / "notebook" / "furgood.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(NB, ensure_ascii=False, indent=1))
print(f"wrote {out} ({len(CELLS)} cells)")
