#!/usr/bin/env bash
# 一键把本仓库发布到 GitHub（公开仓库 + 一个带模型附件的 Release）。
#
# 用法（三个值用环境变量传，不用改文件）：
#
#   GITHUB_USER=你的用户名 GIT_NAME="你的名字" GIT_EMAIL="你的邮箱" bash push_to_github.sh
#
# 也可以直接改下面三行的默认值。
set -euo pipefail

GITHUB_USER="${GITHUB_USER:-填你的GitHub用户名}"
GIT_NAME="${GIT_NAME:-填你的名字}"
GIT_EMAIL="${GIT_EMAIL:-填你的邮箱}"
REPO_NAME="${REPO_NAME:-data-free-rom-spectral-theory}"

# ---------------------------------------------------------------- 前置检查
[ "$GITHUB_USER" = "填你的GitHub用户名" ] && { echo "请设置 GITHUB_USER"; exit 1; }
[ "$GIT_NAME" = "填你的名字" ] && { echo "请设置 GIT_NAME"; exit 1; }
[ "$GIT_EMAIL" = "填你的邮箱" ] && { echo "请设置 GIT_EMAIL"; exit 1; }
command -v git >/dev/null || { echo "缺少 git"; exit 1; }
[ -d .git ] || { echo "请在仓库根目录执行"; exit 1; }
[ -f release_assets/romkin-models.tar.gz ] || { echo "缺少 release_assets/，先跑 bash scripts/pack_release.sh"; exit 1; }

# ---------------------------------------------------------------- 1. 提交身份
# 仓库里的提交目前挂在占位身份下，先改成本人的。
git config user.name  "$GIT_NAME"
git config user.email "$GIT_EMAIL"
if git log --format='%an' | grep -q '^TODO-your-name$'; then
    echo "== 改写提交作者 =="
    GIT_SEQUENCE_EDITOR=true git rebase -i --root \
        --exec 'git commit --amend --no-edit --reset-author'
fi

# ---------------------------------------------------------------- 2. 建仓库并推送
echo "== 创建公开仓库并推送 =="
if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
    gh repo create "$REPO_NAME" --public --source=. --remote=origin --push
else
    echo "未检测到已登录的 gh，改用手动方式。"
    echo "请先在浏览器打开 https://github.com/new ，仓库名填 $REPO_NAME，选 Public，"
    echo "不要勾选 README/.gitignore/LICENSE（仓库里已经有了），然后回到这里按回车。"
    read -r
    git remote remove origin 2>/dev/null || true
    git remote add origin "https://github.com/$GITHUB_USER/$REPO_NAME.git"
    git push -u origin "$(git branch --show-current)"
fi

# ---------------------------------------------------------------- 3. Release 附件
echo "== 创建 Release 并上传模型与训练曲线 =="
if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
    gh release create v1.0 \
        release_assets/romkin-models.tar.gz \
        release_assets/romkin-traincsv.tar.gz \
        --title "训练好的模型与训练曲线" \
        --notes "解包到仓库根目录即可恢复 runs/ 下的完整产物：
tar -xzf romkin-models.tar.gz
tar -xzf romkin-traincsv.tar.gz
说明见 README「获取训练好的模型」。"
else
    echo "请手动创建 Release：https://github.com/$GITHUB_USER/$REPO_NAME/releases/new"
    echo "Tag 填 v1.0，把 release_assets/ 下两个 tar.gz 拖进去。"
fi

echo
echo "完成：https://github.com/$GITHUB_USER/$REPO_NAME"
