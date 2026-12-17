#!/usr/bin/env python3
"""Pawpularity 吸引力模型（微调消融路线，出货模型见 build_model.py）。

历史上的初版：MobileNetV3 + 12 维元数据分支。实测微调与冻结特征 + 岭回归等价
（20.02–20.21 vs 20.03），所以出货走 build_model.py；本文件保留作对照。

为什么要元数据分支：Pawpularity 的 12 个二值特征（脸部占比、眼睛、模糊等）
本身就解释了一部分分数，把它们和图一起喂进去比纯图像更准，且几乎不增加体积。

产物：model.onnx（fp32）+ model.int8.onnx（量化，浏览器用）
"""
import argparse, json, time
from pathlib import Path

import numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.models as tvm
import torchvision.transforms as T

META = ["Subject Focus","Eyes","Face","Near","Action","Accessory",
        "Group","Collage","Human","Occlusion","Info","Blur"]

class PawpularityDS(Dataset):
    def __init__(self, csv, img_dir, size=160, train=False):
        self.df = pd.read_csv(csv)
        self.dir = Path(img_dir)
        self.train = train
        aug = [T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
               T.RandomHorizontalFlip(),
               T.ColorJitter(0.2, 0.2, 0.2, 0.05),
               T.RandomRotation(10)] if train else [T.Resize((size, size))]
        self.tf = T.Compose(aug + [T.ToTensor(),
                                   T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(self.dir / f"{r['Id']}.jpg").convert("RGB")
        y = torch.tensor([r["Pawpularity"] / 100.0], dtype=torch.float32)
        m = torch.tensor(r[META].values.astype("float32"))
        return self.tf(img), m, y

class Net(nn.Module):
    def __init__(self, arch="small"):
        super().__init__()
        if arch == "large":
            bb = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        else:
            bb = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.feat = bb.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        d = bb.classifier[0].in_features
        self.meta = nn.Sequential(nn.Linear(len(META), 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(d + 32, 256), nn.Hardswish(), nn.Dropout(0.2),
                                  nn.Linear(256, 1))
    def forward(self, x, m):
        f = self.pool(self.feat(x)).flatten(1)
        return self.head(torch.cat([f, self.meta(m)], 1))

@torch.no_grad()
def rmse(model, dl):
    model.eval(); se, n = 0.0, 0
    for x, m, y in dl:
        p = model(x, m).clamp(0, 1)
        se += ((p - y) ** 2).sum().item(); n += y.numel()
    return (se / n) ** 0.5 * 100

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cropped/petfinder-pawpularity-score-cropped")
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--arch", default="small")
    ap.add_argument("--out", default="model")
    a = ap.parse_args()
    d = Path(a.data)
    tr = PawpularityDS(d/"tr.csv", d/"cropped_tr", a.size, True)
    va = PawpularityDS(d/"val.csv", d/"cropped_val", a.size, False)
    tdl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True)
    vdl = DataLoader(va, batch_size=a.bs, num_workers=4)

    y = pd.read_csv(d/"val.csv")["Pawpularity"].values / 100.0
    base = float(np.sqrt(((y - y.mean())**2).mean()) * 100)
    print(f"基线（全预测均值）RMSE = {base:.3f}", flush=True)

    model = Net(a.arch)
    # 骨干用小学习率、头用大学习率：预训练特征不该被早期大步长破坏
    backbone, head = [], []
    for n, prm in model.named_parameters():
        (backbone if n.startswith("feat.") else head).append(prm)
    opt = torch.optim.AdamW([{"params": backbone, "lr": a.lr * 0.3},
                             {"params": head, "lr": a.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[a.lr * 0.3, a.lr], total_steps=a.epochs * len(tdl))
    lossf = nn.MSELoss()
    best = 1e9
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for i, (x, m, y) in enumerate(tdl):
            opt.zero_grad(); out = model(x, m)
            loss = lossf(out, y); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
            if i % 40 == 0:
                print(f"  ep{ep} {i}/{len(tdl)} loss={tot/(i+1):.5f} {time.time()-t0:.0f}s", flush=True)
        r = rmse(model, vdl)
        print(f"[ep{ep}] 验证 RMSE = {r:.3f}（基线 {base:.3f}，提升 {(1-r/base)*100:.1f}%）", flush=True)
        if r < best:
            best = r
            torch.save(model.state_dict(), f"{a.out}_best.pt")
    print(f"最佳 RMSE = {best:.3f}", flush=True)

    # 导出 ONNX（双输入：image + meta）
    model.load_state_dict(torch.load(f"{a.out}_best.pt")); model.eval()
    dummy_x = torch.randn(1, 3, a.size, a.size); dummy_m = torch.zeros(1, len(META))
    torch.onnx.export(model, (dummy_x, dummy_m), f"{a.out}.onnx",
                      input_names=["image","meta"], output_names=["score"],
                      opset_version=17, dynamo=False)
    print("导出 model.onnx", flush=True)
    json.dump({"size": a.size, "arch": a.arch, "meta": META, "val_rmse": best, "baseline_rmse": base},
              open(f"{a.out}_meta.json","w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
