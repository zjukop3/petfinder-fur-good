#!/bin/bash
# 拉取公开数据集（不需要账号密码之外的任何东西；零成本）
set -e
cd "$(dirname "$0")/.."
mkdir -p data
kaggle datasets download -d jinpeng0528/petfinderpawpularityscorecropped -p data --unzip
echo "数据已就绪: data/cropped/petfinder-pawpularity-score-cropped"
