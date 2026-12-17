#!/usr/bin/env bash
# 打包训练好的模型与训练曲线，供 GitHub Release 分发。
#
# 这两类文件体积大（模型 184 MB、训练曲线 52 MB）且不需要版本控制，因此被 .gitignore 排除，
# 改由 Release 附件提供。解包到仓库根目录即可恢复完整产物：
#
#   tar -xzf romkin-models.tar.gz     # 恢复 runs/**/model.npz
#   tar -xzf romkin-traincsv.tar.gz   # 恢复 runs/**/train.csv
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/release_assets}"
mkdir -p "$OUT"
cd "$ROOT"

find runs -name model.npz -print0 | tar --null -czf "$OUT/romkin-models.tar.gz" --files-from=-
find runs -name train.csv -print0 | tar --null -czf "$OUT/romkin-traincsv.tar.gz" --files-from=-

ls -la "$OUT"
