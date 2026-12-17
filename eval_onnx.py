#!/usr/bin/env python3
"""对比 fp32 / int8 在验证集上的 RMSE，确认量化代价。"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
import onnxruntime as ort

SIZE=224
DATA=Path("data/cropped/petfinder-pawpularity-score-cropped")
META=["Subject Focus","Eyes","Face","Near","Action","Accessory","Group","Collage","Human","Occlusion","Info","Blur"]
tf=T.Compose([T.Resize((SIZE,SIZE)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

def run(path, n=1983):
    s=ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    df=pd.read_csv(DATA/"val.csv").head(n)
    se=0.0
    for _,r in df.iterrows():
        img=Image.open(DATA/"cropped_val"/f"{r['Id']}.jpg").convert("RGB")
        x=tf(img).unsqueeze(0).numpy().astype(np.float32)
        p=float(s.run(None,{"image":x})[0].reshape(-1)[0])*100
        p=max(0,min(100,p))
        se+=(p-r["Pawpularity"])**2
    return (se/len(df))**0.5

if __name__=="__main__":
    for f in ("web/model/model.onnx","web/model/model.int8.onnx"):
        try: print(f"{f}: RMSE={run(f):.3f}")
        except Exception as e: print(f"{f}: 失败 {e}")
