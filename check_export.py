import sys, numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
sys.path.insert(0,'.')
from train import Net, META
SIZE=224; DATA=Path("data/cropped/petfinder-pawpularity-score-cropped")
tf=T.Compose([T.Resize((SIZE,SIZE)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
df=pd.read_csv(DATA/"val.csv").head(200)
X=[];M=[];Y=[]
for _,r in df.iterrows():
    img=Image.open(DATA/"cropped_val"/f"{r['Id']}.jpg").convert("RGB")
    X.append(tf(img).numpy()); M.append(r[META].values.astype("float32")); Y.append(r["Pawpularity"])
X=torch.tensor(np.stack(X)); M=torch.tensor(np.stack(M)); Y=np.array(Y)
m=Net("large"); m.load_state_dict(torch.load("model_best.pt", map_location="cpu")); m.eval()
with torch.no_grad():
    p=(m(X,M).clamp(0,1).numpy().ravel())*100
print("torch  RMSE:", round(float(np.sqrt(((p-Y)**2).mean())),3))
print("前5 torch:", np.round(p[:5],1), " 真值:", Y[:5])
