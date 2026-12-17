#!/usr/bin/env python3
"""冻结骨干 + 岭回归：Pawpularity 这类高噪声小数据上，比微调更稳且快得多。

产出 embedding 后做闭式解，几秒完成；浏览器端只需要跑同一个骨干的前向。
"""
import numpy as np, pandas as pd, torch, torchvision.models as tvm, torchvision.transforms as T
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader

SIZE=224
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
        img=Image.open(self.sub/f"{r['Id']}.jpg").convert("RGB")
        return self.tf(img), torch.tensor(r[META].values.astype("float32"))

def embed(backbone, ds):
    dl=DataLoader(ds,batch_size=64,num_workers=4)
    F,M=[],[]
    with torch.no_grad():
        for x,m in dl:
            f=backbone(x).flatten(1).numpy()
            F.append(f); M.append(m.numpy())
    return np.concatenate(F), np.concatenate(M)

def main():
    bb=tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    backbone=torch.nn.Sequential(bb.features, torch.nn.AdaptiveAvgPool2d(1)).eval()
    print("骨干就绪，开始提特征…", flush=True)
    Ftr,Mtr=embed(backbone, DS("tr.csv","cropped_tr")); print("train:",Ftr.shape, flush=True)
    Fva,Mva=embed(backbone, DS("val.csv","cropped_val")); print("val:",Fva.shape, flush=True)
    ytr=pd.read_csv(DATA/"tr.csv")["Pawpularity"].values/100.0
    yva=pd.read_csv(DATA/"val.csv")["Pawpularity"].values/100.0
    base=float(np.sqrt(((yva-yva.mean())**2).mean())*100)

    for use_meta in (False, True):
        Xtr=np.hstack([Ftr,Mtr]) if use_meta else Ftr
        Xva=np.hstack([Fva,Mva]) if use_meta else Fva
        mu,sd=Xtr.mean(0),Xtr.std(0)+1e-6
        A=np.hstack([(Xtr-mu)/sd, np.ones((len(Xtr),1))])
        B=np.hstack([(Xva-mu)/sd, np.ones((len(Xva),1))])
        for lam in (1.0,10.0,100.0):
            w=np.linalg.solve(A.T@A + lam*np.eye(A.shape[1]), A.T@ytr)
            p=np.clip(B@w,0,1)
            r=float(np.sqrt(((p-yva)**2).mean())*100)
            print(f"meta={use_meta} lam={lam:6.1f}  RMSE={r:.3f}  (基线 {base:.3f}, 提升 {(1-r/base)*100:.1f}%)")
    np.save("emb_stats.npy", np.array([0]))

if __name__=="__main__": main()
