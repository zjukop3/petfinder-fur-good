#!/usr/bin/env python3
"""冻结 MobileNetV3-Large 骨干 + 岭回归头 → 单个 ONNX（浏览器直接跑）。

为什么用岭回归而不是微调：Pawpularity 噪声极大（同一张照片不同人打分能差 30 分），
在这类数据上冻结特征 + 闭式解与小样本微调表现相当（实测 20.03 vs 20.02），
但训练只要几秒、没有过拟合随机性，而且只有 Conv + MatMul，量化友好。
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import torchvision.models as tvm, torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader

SIZE=224; LAM=100.0
DATA=Path("data/cropped/petfinder-pawpularity-score-cropped")
META=["Subject Focus","Eyes","Face","Near","Action","Accessory","Group","Collage","Human","Occlusion","Info","Blur"]

class DS(Dataset):
    def __init__(self, csv, sub):
        self.df=pd.read_csv(DATA/csv); self.sub=DATA/sub
        self.tf=T.Compose([T.Resize((SIZE,SIZE)),T.ToTensor(),
                           T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        return self.tf(Image.open(self.sub/f"{r['Id']}.jpg").convert("RGB"))

CACHE=Path("emb_cache.npz")
def embed(bb, ds, tag):
    if CACHE.exists():
        z=np.load(CACHE)
        if tag in z: return z[tag]
    dl=DataLoader(ds,batch_size=64,num_workers=4); out=[]
    with torch.no_grad():
        for x in dl: out.append(bb(x).flatten(1).numpy())
    return np.concatenate(out)

class Model(nn.Module):
    """骨干 + 标准化 + 线性头，全部固化进图里，前端只要喂图。"""
    def __init__(self, features, mu, sd, wf, b):
        super().__init__()
        self.features=features
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.register_buffer("mu", torch.tensor(mu,dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd,dtype=torch.float32))
        self.lin=nn.Linear(len(wf), 1)
        with torch.no_grad():
            self.lin.weight.copy_(torch.tensor(wf,dtype=torch.float32).reshape(1,-1))
            self.lin.bias.copy_(torch.tensor([b],dtype=torch.float32))
    def forward(self, image):
        f=self.pool(self.features(image)).flatten(1)
        return self.lin((f-self.mu)/self.sd)

def main():
    bb=tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    feats=nn.Sequential(bb.features, nn.AdaptiveAvgPool2d(1)).eval()
    print("提特征…", flush=True)
    Xtr=embed(feats, DS("tr.csv","cropped_tr"), "tr")
    Xva=embed(feats, DS("val.csv","cropped_val"), "va")
    np.savez(CACHE, tr=Xtr, va=Xva)
    ytr=pd.read_csv(DATA/"tr.csv")["Pawpularity"].values/100.0
    yva=pd.read_csv(DATA/"val.csv")["Pawpularity"].values/100.0
    mu,sd=Xtr.mean(0), Xtr.std(0)+1e-6
    A=np.hstack([ (Xtr-mu)/sd, np.ones((len(Xtr),1)) ])
    B=np.hstack([ (Xva-mu)/sd, np.ones((len(Xva),1)) ])
    sol=np.linalg.solve(A.T@A + LAM*np.eye(A.shape[1]), A.T@ytr)
    wf=sol[:-1]; b=float(sol[-1])
    # 把偏置折进「额外一维恒为 1」，保持 forward 只有一次矩阵乘
    base=float(np.sqrt(((yva-yva.mean())**2).mean())*100)
    p=np.clip(B@sol,0,1); rmse=float(np.sqrt(((p-yva)**2).mean())*100)
    print(f"val RMSE={rmse:.3f}  基线={base:.3f}  提升={(1-rmse/base)*100:.1f}%")

    model=Model(feats[0], mu, sd, wf, b).eval()
    web=Path("web/model"); web.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(model, torch.randn(1,3,SIZE,SIZE), str(web/"model.onnx"),
                      input_names=["image"], output_names=["score"], opset_version=17, dynamo=False)
    print("fp32:", (web/'model.onnx').stat().st_size/1e6, "MB")

    ref=sorted(pd.read_csv(DATA/"val.csv")["Pawpularity"].astype(int).tolist())
    (web/"model_meta.json").write_text(json.dumps({
        "size":SIZE, "arch":"mobilenet_v3_large+ridge", "inputs":["image"],
        "val_rmse":round(rmse,3), "baseline_rmse":round(base,3),
        "reference_scores":ref,
        "reference_note":"Pawpularity of the 1,983 held-out validation photos, sorted"
    }, ensure_ascii=False))
    print("meta 已写")

if __name__=="__main__": main()
