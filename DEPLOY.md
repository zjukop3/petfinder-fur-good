# 部署到 GitHub Pages（需本人执行，一次就行）

`gh` 已登录（`zjukop3`）。在 `competitions/petfinder-ai-fur-good/` 下跑：

```bash
./scripts/deploy_pages.sh petfinder-fur-good
```

它做四件事：初始化仓库 → 建公开仓库并推 main → 用 `git subtree` 只把 `web/`
推到 `gh-pages` 分支 → 把 Pages 来源指到 `gh-pages`。

完成后站点在 `https://<账号>.github.io/petfinder-fur-good/`，仓库在
`https://github.com/<账号>/petfinder-fur-good`。

## 为什么用 gh-pages 分支而不是 main 的 /web

GitHub Pages 的「文件夹」来源只支持 `/` 和 `/docs`，`web/` 不在其中。用
`git subtree push --prefix web origin gh-pages` 可以把 `web/` 的**内容**变成
`gh-pages` 分支的根目录，这样 Pages 来源选 `gh-pages` + `/` 即可，写稿、notebook、
脚本都留在 main，不用混进站点。

## 已验证

站点在子路径下（`/petfinder-fur-good/`）实测通过：
模型 fp32 加载成功、5 张照片排序正确、证据面板从 `data/evidence.json` 正常渲染、
无 4xx/5xx、无 JS 错误。所有资源路径都是相对路径，因此 `user.github.io/repo/`
这种项目站点可以直接跑。

## 已执行结果（2026-12-17）

- 站点：https://zjukop3.github.io/petfinder-fur-good/ （HTTP 200，实测可用）
- 仓库：https://github.com/zjukop3/petfinder-fur-good
- 首次部署踩到一个坑：`.gitignore` 里的 `data/` 会连带忽略 `web/data/`，导致
  `evidence.json` 没进仓库、线上 404。已改成 `/data/` 锚定根目录，重新推 gh-pages 后正常。

## 部署后需人工确认

1. `https://<账号>.github.io/petfinder-fur-good/` 能打开、能丢图、能出排名。
2. 手机浏览器打开一次（评审会用手机试）。
3. 把该 URL 填进 Kaggle 提交表单的「system link」，并把
   `https://github.com/<账号>/petfinder-fur-good` 填进「repository」。
