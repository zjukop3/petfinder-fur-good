#!/usr/bin/env python3
"""导出浏览器模型：fp32 ONNX → int8 动态量化 + 生成 web/model/model_meta.json

model_meta.json 里带 reference_scores（验证集真实分数排序表），
前端用它算分位，告诉收容所"这张照片比多少同行好"。
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from onnxruntime.quantization import quantize_dynamic, QuantType

sys.path.insert(0, str(Path(__file__).parent))
from train import Net, META

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "model_best.pt"
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 224
    arch = sys.argv[3] if len(sys.argv) > 3 else "large"
    data = Path("data/cropped/petfinder-pawpularity-score-cropped")
    web = Path("web/model"); web.mkdir(parents=True, exist_ok=True)

    model = Net(arch); model.load_state_dict(torch.load(ckpt, map_location="cpu")); model.eval()
    onnx_fp32 = web / "model.onnx"
    torch.onnx.export(model, (torch.randn(1,3,size,size), torch.zeros(1,len(META))),
                      str(onnx_fp32), input_names=["image","meta"], output_names=["score"],
                      opset_version=17, dynamo=False)
    print(f"fp32: {onnx_fp32} {onnx_fp32.stat().st_size/1e6:.1f}MB")

    onnx_i8 = web / "model.int8.onnx"
    quantize_dynamic(str(onnx_fp32), str(onnx_i8), weight_type=QuantType.QInt8)
    print(f"int8: {onnx_i8} {onnx_i8.stat().st_size/1e6:.1f}MB")

    # 参考分布：验证集真实 Pawpularity（排序后供前端二分查分位）
    ref = sorted(pd.read_csv(data/"val.csv")["Pawpularity"].astype(int).tolist())
    meta = {"size": size, "meta": META, "reference_scores": ref,
            "reference_note": "Pawpularity scores of the 1,984 held-out validation photos, sorted"}
    (web/"model_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    print(f"model_meta.json: {len(ref)} 条参考分数")

if __name__ == "__main__":
    main()
