# 无数据降阶运动学：复现、模式塌缩的定量刻画与物理感知主动采样

> 草稿：方法与实现部分已定稿，实验结果待填。

## 1. 选题与动机

SIGGRAPH 2023 的 *Data-Free Learning of Reduced-Order Kinematics*（Sharp et al.）提出：只给定一个可微势能函数和一个种子构型，
不采集任何仿真数据、不前向积分动力学，就能学出一个极低维的非线性子空间 `f_θ: R^d → R^n`（d 常取 1~8，n 可上万），
用于降阶仿真、隐空间关键帧动画和自动采样。

训练目标是两项之和：

```
L(θ) = E_z[ E_pot(f_θ(z)) ]  +  λ · E_{z,z'}[ ( ½ log( ρσ|z−z'|² / KE(Δq) ) )² ]
```

第一项让像集低能，第二项（质量度量下的对数距离比）防止坍缩成单点。ρ 从 0 线性增长到 1（seeded exploration）。

我们复现了这套方法，并研究它的一个已知缺陷：Neural Modes（CVPR 2024）公开指出该方法存在 **mode collapse**——
名义 d 维的子空间实际有效维更小。原论文自己也承认"d > 10 时不一定能捕获更多效应"，但没有给出解释。

## 2. 我们的工作

**(a) 独立复现**。FEM（2D/3D 稳定 neo-Hookean）、布料（StVK 膜 + 离散壳弯曲 + 球体罚函数接触）、
解码网络、训练循环、proximal 隐式欧拉 + 自研 L-BFGS、线性模态基线、Polyscope 交互界面全部自己实现；
官方仓库只用于核对公式与超参数。

**(b) 数值验证**（`scripts/verify_physics.py`、`scripts/verify_analytic.py`）
- 四个系统的能量梯度/Hessian 与中心差分一致，相对误差 < 1e-8；
- 解析二次能量系统上验证了论文 Proposition 3.1：训练得到的子空间方向与 (M,H) 的最低阶广义模态夹角 0.0007 rad，
  尺度 `AᵀMA = 0.1005`（目标 0.1000），`stretch` 稳定在 1.00；
- pull-back 度量 `G = JᵀMJ` 能区分满秩与退化解码器（有效秩 2.00 vs 1.00）。

**(c) 模式塌缩的定量刻画**（主贡献）。用 `G(z)` 的特征值谱与有效秩
`r_eff = exp(−Σ pᵢ log pᵢ)`，系统测量 (σ, λ, d) 如何决定有效秩、势能与投影误差，
给出一个可操作的"超参数使用指南"，并解释原论文"d>10 无益"的现象。

**(d) 物理感知主动采样 PAAS**（改进尝试）。把均匀高斯采样换成
`p_train = (1−η)p₀ + η·p_hard`，`p_hard ∝ exp(S/τ)`，其中 S 由三个物理指标组成：
局部等距失真 D(z)、势能 P(z)、局部退化 C(z)=1−r_eff/d；候选池按 χ² 分位数截断尾部，η 带预热与收尾打磨。

## 3. 实现中必须注意的三个约定

1. **等距尺度**。损失用平方距离之比、动能带 ½ 因子，因此代码里实际生效的等距尺度是 `sqrt(2ρσ)` 而不是 `ρσ`；
   论文 Table 1 的 σ 直接当作 `sigma_scale` 传入（官方 README 的用法），但两者差一个平方根。
   调参以无量纲的 `stretch_median`（目标 1）为准。
2. **λ 的归一化**。成对项对 batch 内全部样本求和后只除以 batch size，相对"逐对平均"的有效权重是 `(B−1)λ`。
3. **种子构型**。论文式 (8) 写 `ρ·MLP + (1−ρ)q_seed`，官方代码是 `base + ρ·MLP` 且 `base` 可训练；我们跟随代码。

## 4. 公平性协议

所有方法在同一步到达 ρ=1 且满尺度步数相同；评估统一用 `s(1)`。
PAAS 额外计算候选池，因此同时报告"相同步数"与"相同 GPU 时间"（`train_seconds`）两种口径。
预实验种子 `[0,1]`、正式种子 `[11,22,33,44,55]`、评测种子 `2027`，不按正式结果反选超参。

## 5. 结果

（待填）

## 6. 局限

- 布料-球体接触用顶点罚函数，不保证严格无穿透，也不处理布料自碰撞。
- 降阶积分仍需在完整网格上求值能量，论文自承"不加速能量函数求值"，我们的实测也显示降阶单步耗时与全阶同量级。
- 自由刚体（球）使势能无下界，因此种子构型必须用 proximal 积分沉降得到，不能直接最小化能量。

## 参考文献

1. Sharp et al. *Data-Free Learning of Reduced-Order Kinematics*. SIGGRAPH 2023. arXiv:2305.03846.
2. Wang et al. *Neural Modes: Self-supervised Learning of Nonlinear Modal Subspaces*. CVPR 2024. arXiv:2404.17620.
3. *Accelerate Neural Subspace-Based Reduced-Order Solver by Lipschitz Optimization*. arXiv:2409.03807.
