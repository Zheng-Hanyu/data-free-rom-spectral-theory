# 公式校验（Typora / MathJax v3）

`check_math.mjs` 用 MathJax v3 校验 Markdown 里的每个 `$...$` 与 `$$...$$`，
配置与 Typora 一致（默认宏包 + autoload 的严格子集），并额外检查两件 Typora 不会报错
但会影响观感的事：未定义的宏、中文出现在数学环境里（会渲染成方块）。

```bash
mkdir -p /tmp/mjcheck && cd /tmp/mjcheck && npm install mathjax-full
node /path/to/scripts/check_math.mjs /path/to/docs/TECHNICAL_REPORT.md
```

退出码 0 表示全部通过。当前 `docs/TECHNICAL_REPORT.md`：1030 个公式块，0 个问题。
