# 无数据降阶运动学的谱理论

复现并分析 SIGGRAPH 2023 论文 **Data-Free Learning of Reduced-Order Kinematics**
（Sharp et al., arXiv:2305.03846），在其基础上建立**有效维度的谱理论**并提出
**DNI（维度归一化等距）**。核心算法、FEM/布料物理、积分器、可视化全部独立实现，
官方仓库只作为数值参考（`reference_upstream/`，不随提交打包）。

## 研究内容

1. **观察**：名义隐空间维度 $d$ 增大，学到的子空间的有效维度（pull-back 度量
   $G=J^\top MJ$ 的熵有效秩）**先升后降**，同时势能上升、等距 stretch 恶化。
2. **理论**：在线性 decoder + 二次势能 + 各向同性高斯隐变量下，原来的 $N\times d$ 矩阵优化
   **精确约化**为 $d$ 维谱优化；最优 decoder 的像空间是最软的 $m$ 个物理模态（ $m<d$）。
3. **机制分解**：物理谱选择 + 维度尺度效应（ $z\sim\mathcal N(0,I_d)$ 使等距目标距离
   $\mathbb E\|\Delta q\|_M^2\approx 4\rho\sigma d$ 随 $d$ 线性增长）。
4. **方法**：DNI， $\sigma(d)=\sigma_0d_0/d$，消除维度尺度效应——有效秩与势能自 $d\ge 4$
   起**随 $d$ 近似不变**（ $d=32$： $1.99\to3.34$、 $4.71\to2.82$）。
   **这是可调的精度—形变范围权衡**： $C=\sigma_0d_0$ 越小有效秩越高、势能越低，但过小会
   压缩大幅度形变的可达范围（上支屈曲态投影误差 $2.2\%\to16.9\%$， $C=0.008$ 为甜点）。

## 交付物

| 交付物 | 位置 | 说明 |
|---|---|---|
| **3 页论文式报告** | `report/main.pdf`（源文件 `report/main.tex`） | 讲故事 + 图表，只保留两个核心公式 |
| **交接级技术报告** | `docs/TECHNICAL_REPORT.md`（约 2000 行） | 从零读懂并接手：完整推导、实现总览、改功能动哪个文件、复现指南、文档与数据不一致清单。Typora 可直接渲染（1030 个公式块已用 MathJax v3 校验） |
| **交互界面** | `scripts/studio.py` | 全阶 / 原方法 / DNI 并排；截图见 `figures/gui_bistable.png`、`figures/gui_cloth.png` |
| **补充材料** | `results/supplementary.md` | 全部实验汇总表（由 `scripts/final_tables.py` 生成） |

其余文档：`docs/THEORY.md`（理论）、`docs/findings.md`（38 节实验记录）、
`docs/novelty_check.md`（原创性查重）、`docs/reference_notes.md`（对照官方实现）。

## 目录

```
src/romkin/
  config.py            # 全局精度（ROMKIN_X64=1 打开双精度）
  physics/             # mesh / fem / cloth / analytic
  learning/            # decoder / losses / schedule / paas / trainer
  simulation/          # lbfgs(+newton) / integrator / modal
  evaluation/          # metrics（有效秩、模态重合度、投影误差、轨迹误差）
  ui/studio.py         # Polyscope 交互界面
scripts/
  verify_physics.py    # 能量与梯度的有限差分校验
  verify_analytic.py   # Prop 3.1 退化、pull-back 度量判别
  verify_theory.py     # 谱理论的六条数值验证
  e4_analytic_spectrum.py / e4_full_spectrum.py / e4_postprocess.py
  e1_theory_prediction.py    # 用完整谱理论无拟合预测 E1 曲线
  train.py / sweep.py / evaluate.py / eval_all.py
  make_modal_baseline.py     # 线性模态基线
  check_bistable_branches.py # 两个屈曲平衡态的投影误差
  benchmark.py               # 全阶/降阶的公平计时基准
  final_tables.py            # 汇总表与 Pareto 曲线
  studio.py                  # 启动交互界面
docs/  runs/  figures/  results/  report/
```

## 获取训练好的模型

`runs/` 下的三类产物不在版本库内，通过 GitHub Release 分发。下载后解包到仓库根目录即可恢复：

```bash
tar -xzf romkin-models.tar.gz         # 恢复 runs/**/model.npz（310 个，184 MB）
tar -xzf romkin-traincsv.tar.gz       # 恢复 runs/**/train.csv（306 个，52 MB）
tar -xzf romkin-runs-evidence.tar.gz  # 恢复 runs/ 下的 config/eval/args/branches 等（1581 个，7.5 MB）
```

`results/*.md` 的全部汇总表已经在版本库里，不解包也能看到所有数字。

没有模型时，`scripts/train.py` / `scripts/sweep.py` 可以从头训练（见"复现流程"），
`scripts/evaluate.py` 与 `scripts/studio.py` 则需要模型。

## 环境

```bash
bash setup_env.sh          # 建 <ROMKIN_HOME>/env_local，并把 ./env 软链接指向它
source ./env_gpu.sh        # 必须：设置 LD_LIBRARY_PATH（CuDNN 9.29 优先）与 ROMKIN_PYTHON
```

主目录有 10 GB 配额，而 CUDA 轮子约 3 GB，因此环境默认放在 `/tmp`；用 `ROMKIN_HOME` 可改。
依赖：`jax[cuda12]==0.10.2`、`nvidia-cudnn-cu12==9.29.0.40`、numpy、scipy、matplotlib、
pyyaml、pandas、optax、pytest、polyscope。
`env_gpu.sh` 不可省略：jaxlib 0.10.2 编译时要求 CuDNN $\ge$ 9.8，而机器自带的 CUDA 栈是 9.1。

> `report/main.pdf` 是已编译好的 3 页报告。重新编译：在 `report/` 下执行
> `xelatex main.tex`（`ctexart`，只需中文宏包 `ctex`；图片通过 `\graphicspath{{../figures/}}` 引用）。
> 全部实验结果汇总在 `results/supplementary.md`（由 `scripts/final_tables.py` 自动生成）。

## 复现流程

```bash
source ./env_gpu.sh
PY=$ROMKIN_PYTHON          # 或 ./env/bin/python（同一环境）

# 0. 数值验证
ROMKIN_X64=1 $PY scripts/verify_physics.py
ROMKIN_X64=1 $PY scripts/verify_analytic.py
$PY scripts/verify_theory.py

# 1. 解析系统：理论预测 vs 实测
$PY scripts/e4_analytic_spectrum.py --out runs/e4
$PY scripts/e4_postprocess.py
$PY scripts/plot_e4.py figures && $PY scripts/plot_spectrum.py figures

# 2. 多卡实验（GPU 1-5，每卡一进程，无 DDP）
./run_gpu_sweep.sh --space rank_d   --gpus 1,2,3,4,5
./run_gpu_sweep.sh --space lambda   --gpus 1,2,3,4,5
./run_gpu_sweep.sh --space sigma    --gpus 1,2,3,4,5
./run_gpu_sweep.sh --jobs-file runs/jobs_e9.json        --gpus 1,2,3,4,5
./run_gpu_sweep.sh --jobs-file runs/jobs_alpha.json     --gpus 1,2,3,4,5
./run_gpu_sweep.sh --jobs-file runs/jobs_lamdnorm.json  --gpus 1,2,3,4,5
./run_gpu_sweep.sh --jobs-file runs/jobs_Csens.json     --gpus 1,2,3,4,5

# 3. 理论预测（不需要训练）
$PY scripts/e1_theory_prediction.py

# 4. 评测与汇总
$PY scripts/eval_all.py --runs runs --pattern "rank_d/*/model.npz" --gpus 1,2,3,4,5
$PY scripts/check_bistable_branches.py --models runs/rank_d/bistable_*
$PY scripts/benchmark.py --models runs/rank_d/*_d32_s11_*
$PY scripts/final_tables.py

# 5. 交互界面（全阶 / Original / DNI 并排）
$PY scripts/studio.py --system bistable \
  --models runs/rank_d/bistable_fixed_d32_s11_iters1000000 \
           runs/jobs_e9/bistable_fixed_d32_s11_iters1000000_sigma_dnorm4.0
#    --shot out.png --warmup 200   预热后停在稳态（配合外部抓屏可得带 UI 的截图）
```

界面截图见 `figures/gui_bistable.png`（双稳态杆）与 `figures/gui_cloth.png`（布料+小球）。
Polyscope 的 `screenshot(include_UI=True)` 在 `show()` 内不可用，因此带 UI 的截图是
用 `ffmpeg -f x11grab` 从 Xvfb 抓的（`--shot` 只负责预热并打印 `READY`）。
界面文字用英文：Polyscope 的 ImGui 字体图集没有 CJK 字形，Python 绑定加字体时会崩。

## 实现中必须注意的四个约定

1. **等距尺度**。训练损失用平方距离之比，且动能带 ½ 因子，因此代码里实际生效的等距尺度是
   `sqrt(2ρσ)`，不是 `ρσ`。论文 Table 1 的 σ 直接当作 `sigma_scale` 传入（官方 README 的用法），
   但两者相差一个平方根。所有调参以无量纲的 `stretch_median`（目标 1）为准。
2. **λ 的归一化**。成对项对 batch 内全部样本求和后只除以 batch size，所以相对于"逐对平均"
   的写法，有效权重是 `(B−1)λ`。代码里的 `lam` 即官方实现的 `weight_expand`。
3. **种子构型**。论文式 (8) 写 `ρ·MLP + (1−ρ)·q_seed`，官方代码是 `base + ρ·MLP` 且
   `base` 可训练。我们跟随代码实现。
4. **σ 的量纲**。我们的 σ 线性进入平方距离（`‖Δq‖_M/‖Δz‖ = √(2ρσ)`），故 DNI 取 `σ ∝ 1/d`；
   若采用长度尺度约定（`‖Δq‖_M ≈ σ‖Δz‖`）则应取 `σ ∝ 1/√d`。

## 参考与许可

- 论文：N. Sharp, C. Romero, A. Jacobson, E. Vouga, P. Kry, D. I. W. Levin, J. Solomon.
  *Data-Free Learning of Reduced-Order Kinematics*. ACM SIGGRAPH 2023 Conference Proceedings,
  pp. 1–9, 2023. doi:10.1145/3588432.3591521
- 官方实现：https://github.com/nmwsharp/neural-physics-subspaces （MIT），仅用于核对公式与
  超参数，见 `docs/reference_notes.md`。
- 后续工作：
  - J. Wang, Y. Du, S. Coros, B. Thomaszewski. *Neural Modes: Self-supervised Learning of
    Nonlinear Modal Subspaces*. IEEE/CVF CVPR 2024, pp. 23158–23167.
    doi:10.1109/CVPR52733.2024.02185
  - A. Lyu, S. Zhao, C. Xian, Z. Cen, H. Cai, G. Fang. *Accelerate Neural Subspace-Based
    Reduced-Order Solver of Deformable Simulation by Lipschitz Optimization*.
    ACM Trans. Graph. 43(6), pp. 1–10, 2024. doi:10.1145/3687961
  - O. Benchekroun, E. Grinspun, M. Chiaramonte, P. A. Etter. *Force-Dual Modes: Subspace
    Design from Stochastic Forces*. ACM Trans. Graph. 44(6), pp. 1–14, 2025.
    doi:10.1145/3763310
- 原创性定位见 `docs/novelty_check.md`：谱约化与有效秩塌缩为**部分新颖**（原论文与 Neural Modes
  已有相关结论），DNI 在本次检索范围内**未发现同类工作**。
