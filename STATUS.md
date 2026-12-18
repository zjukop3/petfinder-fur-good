# STATUS — PetFinder.my · AI Fur Good

更新时间 2026-12-18 14:20 · 截止 2027-02-28 · 评审公布 2027-04-30

## 一句话

模型能力测出来比预期弱得多（R² 0.084），所以产品从「重拍建议」改成「同一只动物的照片排序」，
并把测量结果本身做成站点的一个面板。**写稿里的每个数字都来自 notebook 的真实运行。**

## 2026-12-18 · 批量模式（站点已上线，Kaggle 正文待补）

收容所不会只有一只动物：真实入库 20–200 只 × 3–8 张。原来一次只能处理一只，等于要开会话 200 次。
新增 `petID_1.jpg` 命名约定 → 自动分组、逐只取最佳、导出 CSV。

关键取舍：**不做跨宠物排行榜**。RMSE 20.03 比任何两只动物之间的真实差异都大一个量级，
排行榜就是「带名次的噪声」，而收容所真的会照着它行动。批量模式因此只报**同一只自己的照片之间差多少**：

| spread | 判定 | 该做什么 |
|---|---|---|
| > 3.0 | lead with the pick | 换封面，差距是真的 |
| 1.5–3.0 | pick is safe | 换，但不用纠结 |
| < 1.5 | interchangeable | 重排没用，只能换个角度重拍 |
| 单张 | only one shot | 暂时没得选 |

百分位一律写成区间 `69% (19–88)`（±20 点误差），不给点估计。
不符合约定的文件名（`IMG_4821.jpg` 手机连拍）不猜，留在单只视图 —— 也就是视频里演示的那条流程。

实测（站点内置 `samples/`，点一下就跑）：三张不同抓拍 spread 22.3 → lead；三张亮度 ±4% 的近似帧
spread 1.0 → interchangeable（正好落回 1.5 噪声带，等于在 UI 里复现了稳定性实验）；单张 → only one shot。

验证：本地 Playwright + 线上字节镜像（Pages 返回的 index/app/style 与本地逐字节相同）全过；
无 pageerror、无 4xx/5xx；1280 与 390 两个宽度无横向溢出。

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

## 已上线（2026-12-17 14:20 实测）

- **在线系统**：https://zjukop3.github.io/petfinder-fur-good/
  GitHub Pages 实测：模型 fp32 加载 3.8s、5 张照片排序 49.1/40.9/32.9/32.6/6.9、
  结论条「Lead with #1，8.2 分领先」、证据表 12 行、建议 $16 typical ≈ $50/100 访客、
  **0 个 4xx、0 JS 错误、移动端横向溢出 0**。
- **仓库**：https://github.com/zjukop3/petfinder-fur-good（main 存全部代码，gh-pages 只放 web/）
- **演示视频（直链）**：https://zjukop3.github.io/petfinder-fur-good/video/furgood-demo.mp4
- **Kaggle Writeup 草稿**：https://www.kaggle.com/competitions/petfinder-ai-fur-good/writeups/furgood-pick-the-cover-photo-that-gets-clicked
  已填：标题 / 副标题 / 描述 1399 词（含站点+仓库+notebook 三个 URL 开头）/ 封面 1120×560 /
  3 张截图 / 3 条 Project Links。**checklist 6/7，缺 Video**。

## Video 这一项的经过（已解决）

`youtu.be/短链` 会被 Kaggle 判 `Invalid URL`，**必须用 `https://www.youtube.com/watch?v=...` 全链**。
另外媒体区已有内容后按钮从「Add videos or photos」变成「Add more」，
必须点那个 P 元素才能打开对话框；Add Video 后的输入框填完用 Tab 失焦即被接受（回车也行）。
下面留档的是当时卡住的原始记录。

## Video 这一项当时卡住的原因

表单里 Video 的输入框 placeholder 是 **"Paste a YouTube URL"**，填非 YouTube 链接会报
`Videos must be hosted on YouTube / Invalid URL`，不填则 checklist 停在 6/7、Submit 置灰。

- 服务器 101.96.248.229 上的 youtube-pilot 凭证**已失效**：OAuth client 被禁用
  （`{"error":"disabled_client"}`），且该机连不上 oauth2.googleapis.com。
- 所以只能由本人把这个 mp4 传到自己的 YouTube（unlisted 即可）：
  `competitions/petfinder-ai-fur-good/assets/video/furgood-demo.mp4`（105 秒，5.3MB）
- 传完把链接给我，我贴进 Video 并点 Submit（约 1 分钟）；或者自己在草稿页
  点 Edit → Video → 粘链接 → Save Draft → Submit。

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
