#!/usr/bin/env python3
"""QDQ 静态量化：产出 ONNX Runtime Web 可用的 int8 模型。

为什么不用 quantize_dynamic：动态量化会把 Conv 变成 ConvInteger，
而 ORT Web 的 wasm 后端没有 ConvInteger 实现（实测直接报
"Could not find an implementation for ConvInteger"）。QDQ 把权重表达成
DequantizeLinear(Conv(...)) ，web 端完整支持。

校准数据用验证集 128 张图，足够定住激活值范围。
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
import torchvision.transforms as T
from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationDataReader

SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 224
SRC = sys.argv[1] if len(sys.argv) > 1 else "web/model/model.onnx"
DST = "web/model/model.int8.onnx"
DATA = Path("data/cropped/petfinder-pawpularity-score-cropped")

META = ["Subject Focus","Eyes","Face","Near","Action","Accessory",
        "Group","Collage","Human","Occlusion","Info","Blur"]

tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(),
                T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

class Reader(CalibrationDataReader):
    def __init__(self, n=128):
        df = pd.read_csv(DATA/"val.csv").head(n)
        self.items = []
        for _, r in df.iterrows():
            img = Image.open(DATA/"cropped_val"/f"{r['Id']}.jpg").convert("RGB")
            x = tf(img).unsqueeze(0).numpy().astype(np.float32)
            self.items.append({"image": x})
        self.i = 0
    def get_next(self):
        if self.i >= len(self.items): return None
        self.i += 1
        return self.items[self.i-1]

quantize_static(
    SRC, DST, Reader(),
    quant_format=QuantFormat.QDQ,
    per_channel=True,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
)
p = Path(DST)
print(f"QDQ int8: {p} {p.stat().st_size/1e6:.1f}MB")

# 用 onnxruntime 跑一遍，确认能加载且输出合理
import onnxruntime as ort
s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
r = Reader(4)
outs = []
while True:
    it = r.get_next()
    if it is None: break
    outs.append(float(s.run(None, {"image": it["image"]})[0].reshape(-1)[0]) * 100)
print("前 4 张的预测分数:", [round(x,1) for x in outs])
