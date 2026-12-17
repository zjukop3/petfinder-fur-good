# STATUS — PetFinder.my · AI Fur Good

更新时间 2026-12-17 11:30 · 截止 2027-02-28 · 评审公布 2027-04-30

## 一句话

模型能力测出来比预期弱得多（R² 0.084），所以产品从「重拍建议」改成「同一只动物的照片排序」，
并把测量结果本身做成站点的一个面板。**写稿里的每个数字都来自 notebook 的真实运行。**

## 关键转折（2026-12-17）

原方案的核心功能是反事实「这样重拍能涨 X 分」。对它做了测量后被否掉：

| 编辑 | 平均 Δ | Δ 标准差 | Δ>+2 比例 | Δ<−2 比例 |
|---|---|---|---|---|
| 裁紧 25% | +0.21 | 6.31 | 39% | 36% |
| 裁紧 50% | +2.45 | 9.75 | 51% | 36% |
| 拉远 | +1.19 | 7.73 | 40% | 37% |
| 提亮 15% | +0.04 | 1.92 | 13% | 12% |
| 压暗 15% | −0.00 | 1.09 | 3% | 4% |
| 锐化 | −0.13 | 4.72 | 26% | 30% |

均值≈0、方向五五开 = 给收容所的建议有一半是错的。同时 12 个元数据标记在全量 9,912 张上的
效应量全部 |Cohen's d| < 0.1（最大是 Blur −1.89 分，CI [−3.48,−0.31]）。

于是：**删掉重拍建议，改做排序**。理由是排序可测：

| 扰动 | Δ 均值 | Δ 标准差 | 排序 Spearman ρ |
|---|---|---|---|
| JPEG q=75 重编码 | +0.03 | 0.19 | **0.9997** |
| 曝光 ±2% | ±0.06 | 0.30–0.40 | 0.998–0.999 |
| JPEG q=50 | −0.21 | 4.92 | 0.842 |
| 平移 3px | +1.61 | 4.27 | 0.890 |

→ 同来源照片的并列阈值 1.5 分；跨来源/重压缩 14 分（已写进界面并给出理由）。

## 已完成

- `web/` 静态站点（4 个面板）：多图上传 → 排序 → 选封面 → 证据表 → 建议捐赠（模拟）。
- `web/data/evidence.json`：页面显示的每个数字的唯一来源，由 `scripts/evidence.py` 生成。
- `notebook/furgood.ipynb`：30 个 cell，本地端到端跑通（约 9 分钟 CPU），输出与写稿一致。
- `docs/writeup.md`：**1,498 词**（含表格），限 1,500。
- `assets/cover.png`（2400×1260）、`assets/screens/`（桌面/证据表/移动端）。
- `assets/video/furgood-demo.mp4`：**105 秒**，1280×800，h264+aac，真人旁白（macOS `say` 合成）+ 烧入字幕。

## 实测数字（全量 1,983 张验证集）

| 模型 | RMSE | vs 均值基线 20.932 |
|---|---|---|
| 均值预测 | 20.932 | — |
| 冻结骨干 + 岭回归（**出货**） | **20.034** | **+4.3%**，R²=0.084 |
| 同上 + 12 个标记（标准化后） | 20.039 | +4.3% |
| 微调 MobileNetV3-Large | 20.02–20.21 | +4.4% |
| int8 QDQ（回退用） | 20.682 | +1.2% |

## 浏览器实测（Playwright + 真实 Chromium）

模型 fp32 加载成功；5 张照片排序 49.1/40.9/32.9/32.6/6.9；结论条「Lead with #1，8.2 分领先」；
证据表 12 行；JS 错误 0；390/768/1440 三档横向溢出均为 **0**。

## 已发布

- **Kaggle Notebook（公开）**：https://www.kaggle.com/code/zjukop1/furgood-measure-first-then-build-what-survives
  — 已挂数据集 `jinpeng0528/petfinderpawpularityscorecropped`，开启 internet（要下 ImageNet 权重 + pip 装 onnx）。
  Kaggle 侧排队执行状态无法通过 v1 API 确认（`kernels/output`、`kernels/history`、`kernels/status` 均 404/400），
  本地同一份 notebook 端到端跑通、输出与写稿一致。

## 待办

1. **GitHub Pages 部署** — 一条命令：`./scripts/deploy_pages.sh petfinder-fur-good`（见 `DEPLOY.md`）。
   子路径部署已验证通过（模型加载、排序、证据面板、0 个 4xx、0 JS 错误），只差 push（按规矩不擅自 push）。
2. 部署后把站点 URL 填进 Kaggle 提交表单，仓库 URL 也填进去。
3. 可选：旁白换真人声；补 A/B 验证计划进 Writeup 附录（评审期可更新）。

## 复现

```bash
cd web && python3 -m http.server 8080
.venv/bin/python scripts/evidence.py        # → web/data/evidence.json
.venv/bin/python build_model.py             # → web/model/model.onnx
.venv/bin/python quantize_qdq.py            # → web/model/model.int8.onnx
/tmp/pwv/bin/python scripts/record_demo.py  # 重录演示视频
```
