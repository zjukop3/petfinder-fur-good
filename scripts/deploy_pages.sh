#!/usr/bin/env bash
# 一键把 web/ 部署到 GitHub Pages（用 gh-pages 分支，避开 Pages 只能选 / 或 /docs 的限制）。
#
#   ./scripts/deploy_pages.sh [仓库名] [账号]
#
# 前置：gh auth status 已登录，且账号有建仓库权限。脚本不会碰 main 分支以外的历史。
set -euo pipefail

REPO="${1:-petfinder-fur-good}"
OWNER="${2:-$(gh api user -q .login)}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ ! -d .git ]; then
  git init -q
  git branch -M main
fi

git add -A
git commit -q -m "FurGood: static on-device photo ranking for shelters" || echo "（无改动可提交）"

if ! git remote get-url origin >/dev/null 2>&1; then
  gh repo create "$OWNER/$REPO" --public --source=. --remote=origin --push
else
  git push -u origin main
fi

# 只把 web/ 推到 gh-pages
git subtree push --prefix web origin gh-pages

# 开启 Pages（幂等：已存在则只更新来源）
gh api -X POST "repos/$OWNER/$REPO/pages" \
   -f 'source[branch]=gh-pages' -f 'source[path]=/' 2>/dev/null \
|| gh api -X PUT "repos/$OWNER/$REPO/pages" \
   -f 'source[branch]=gh-pages' -f 'source[path]=/'

echo
echo "站点： https://$OWNER.github.io/$REPO/"
echo "仓库： https://github.com/$OWNER/$REPO"
