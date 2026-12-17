#!/usr/bin/env python3
"""产出 web/data/evidence.json —— 站点上每一个数字都出自这里。

三组测量：
  1. flags  12 个元数据标记对 Pawpularity 的效应量（n、Δ、95% CI、Cohen's d）
  2. stability  同一张照片在"不该改变分数"的扰动下抖动多少（绝对噪声）
  3. ranks  同样扰动下整体排序还保不保（Spearman ρ）

结论决定了产品形态：绝对分不可靠（RMSE ≈ 20 分，R² ≈ 0.08），
但排序在干净输入上高度稳定（ρ ≈ 0.9997），所以工具做排序、不做涨幅预测。
"""
import io, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort
import torchvision.transforms as T
from PIL import Image, ImageEnhance

DATA = Path("data/cropped/petfinder-pawpularity-score-cropped")
MODEL = Path("web/model/model.onnx")
OUT = Path("web/data/evidence.json")
S = 224
META = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
        "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]

tf = T.Compose([T.Resize((S, S)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def score(im):
    x = tf(im).unsqueeze(0).numpy().astype(np.float32)
    return float(np.clip(sess.run(None, {"image": x})[0].reshape(-1)[0] * 100, 0, 100))


# ── 1. flag 效应量（全量 9,912）
def flag_effects():
    df = pd.concat([pd.read_csv(DATA / "tr.csv"), pd.read_csv(DATA / "val.csv")],
                   ignore_index=True)
    rows = []
    for c in META:
        a = df.loc[df[c] == 1, "Pawpularity"].values.astype(float)
        b = df.loc[df[c] == 0, "Pawpularity"].values.astype(float)
        d = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                     / (len(a) + len(b) - 2))
        rows.append({"flag": c, "n": int(len(a)), "mean1": round(a.mean(), 2),
                     "mean0": round(b.mean(), 2), "delta": round(d, 2),
                     "lo": round(d - 1.96 * se, 2), "hi": round(d + 1.96 * se, 2),
                     "d": round(d / sp, 3),
                     "excludes_zero": bool(d - 1.96 * se > 0 or d + 1.96 * se < 0)})
    rows.sort(key=lambda r: r["delta"])
    return {"n_total": int(len(df)), "mean": round(float(df.Pawpularity.mean()), 2),
            "rows": rows}


# ── 2/3. 稳定性
def jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")


def shift(im, d):
    return im.transform(im.size, Image.AFFINE, (1, 0, d, 0, 1, d),
                        resample=Image.BICUBIC, fillcolor=(235, 235, 235))


def rank(a):
    return np.argsort(np.argsort(a)).astype(float)


def spearman(a, b):
    ra, rb = rank(a) - rank(a).mean(), rank(b) - rank(b).mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))


PERT = [("Re-encode at JPEG q=75", lambda im: jpeg(im, 75)),
        ("Re-encode at JPEG q=50", lambda im: jpeg(im, 50)),
        ("Exposure +2%", lambda im: ImageEnhance.Brightness(im).enhance(1.02)),
        ("Exposure −2%", lambda im: ImageEnhance.Brightness(im).enhance(0.98)),
        ("Shifted 3 px", lambda im: shift(im, 3))]


def stability(n=120):
    va = pd.read_csv(DATA / "val.csv").head(n)
    base, dev = [], {k: [] for k, _ in PERT}
    for _, r in va.iterrows():
        im = Image.open(DATA / "cropped_val" / f"{r['Id']}.jpg").convert("RGB")
        b = score(im); base.append(b)
        for k, fn in PERT:
            dev[k].append(score(fn(im)) - b)
    base = np.array(base)
    rows = []
    for k, _ in PERT:
        v = np.array(dev[k])
        rows.append({"perturbation": k, "mean": round(float(v.mean()), 2),
                     "sd": round(float(v.std()), 2),
                     "median_abs": round(float(np.median(np.abs(v))), 2),
                     "p90_abs": round(float(np.percentile(np.abs(v), 90)), 2),
                     "spearman": round(spearman(base, base + v), 4)})
    # 两两比较的判别阈值：95% 置信；两张照片各自带噪声，差值噪声 = sqrt(2)·sd
    def band(sd):
        return round(np.ceil(1.96 * np.sqrt(2) * sd * 2) / 2, 1)
    same = [r for r in rows if r["perturbation"] in
            ("Re-encode at JPEG q=75", "Exposure +2%", "Exposure −2%")]
    mixed = [r for r in rows if r["perturbation"] in
             ("Re-encode at JPEG q=50", "Shifted 3 px")]
    return {"n": len(base), "between_sd": round(float(base.std()), 2),
            "lo": round(float(base.min()), 1), "hi": round(float(base.max()), 1),
            "rows": rows,
            # 同一台设备/同一批次上传 → 轻噪声；跨来源、被压过 → 重噪声
            "tie_band_same_source": band(max(r["sd"] for r in same)),
            "tie_band_mixed_source": band(max(r["sd"] for r in mixed))}


def main():
    ev = {
        "model": {"val_rmse": 20.034, "baseline_rmse": 20.932,
                  "r2": round(1 - (20.034 / 20.932) ** 2, 3),
                  "gain_pct": round((1 - 20.034 / 20.932) * 100, 1),
                  "n_train": 7929, "n_val": 1983, "n_total": 9912},
        "flags": flag_effects(),
    }
    print("flag effects done", file=sys.stderr, flush=True)
    ev["stability"] = stability()
    print("stability done", file=sys.stderr, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ev, ensure_ascii=False, indent=1))
    print(json.dumps(ev, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
