# 无数据降阶运动学的谱理论 —— 交接级技术报告

> 项目根目录：`<PROJECT>/`
> 本文所有路径均相对于该根目录。
> 撰写时间：2026-12-16。撰写过程只读文件、只运行公式校验器，未训练、未重跑评测、未修改本文件以外的任何文件。

---

## 0. 关于本报告

### 0.1 读者假设与目标

本报告写给**完全不了解这个项目**的同专业研究生。默认你熟悉线性代数、凸优化、有限元与降阶建模，但不知道本项目的任何背景、代码或实验。

目标是三件事：

1. 让你在 30 分钟内搞清"这个项目做了什么、结论是什么、证据有多强"；
2. 让你能照着第 9 节把实验重跑出来；
3. 让你知道**要改某个功能该动哪个文件**（第 5.8 节）、**哪些说法已经被数据取代**（第 14 节）。

### 0.2 陈述状态标记（全文最重要的约定）

本项目在理论上有严格的定理，也有只在受限模型内成立的结论，还有大量实验观察。为避免把观察写成定理，全文使用与 `docs/THEORY.md` 相同的六级标记：

| 标记 | 含义 |
|---|---|
| 【严格】 | 在明确列出的假设下可完整证明，不含近似 |
| 【限制模型内严格】 | 在一个明确受限的函数族（如等尺度族）内是全局最优，族外可能更优 |
| 【近似】 | 需要额外近似假设（等尺度、平衡点线性化），误差无先验估计 |
| 【必要条件】 | 变分/KKT 条件，只排除一部分解 |
| 【实验观察】 | 来自 `runs/` 的实测数据，理论只提供解释框架 |
| 【未验证的推广假设】 | 从线性二次模型外推到非线性 decoder / 真实 FEM，未证明也未系统验证 |

### 0.3 数字口径

本文出现的所有实验数字只来自三个来源：`runs/` 下的真实实验产物、`results/*.md`（由 `scripts/final_tables.py` 自动生成）、以及 `docs/findings.md`。凡是找不到落盘数据的数字，本文**不写**，或明确标注"未落盘/无法复算"。

几个容易混淆的口径，先说清楚：

- **有效秩**在训练期（`config.json` 的 `final.eff_rank`）与评测期（`eval.json` 的 `effective_rank` / `effective_rank_of_mean`）是**不同的量**：前者是 16 个隐样本上逐点有效秩的平均，后者是 256 个样本上逐点平均，`effective_rank_of_mean` 则是"平均度量矩阵"的有效秩。`results/*.md` 的"有效秩"列取自**训练期**的 `final.eff_rank`。
- **势能**在训练期是 64 个验证样本的均值（`val_size=64`），评测期是 256 个样本的均值（`--n-eval 256`）。表格用训练期。
- **投影误差**在 `results/*.md` 中一律是**中位数**（`proj_rel_median`）。均值（`proj_rel`）与中位数来自**两套不同的拟合设置**，不可混用，详见第 7.3 节与第 14 节。

---

## 1. 一句话结论与贡献清单

### 1.1 一句话结论

复现 Sharp 等人发表于 ACM SIGGRAPH 2023 的 *Data-Free Learning of Reduced-Order Kinematics*（见第 15 节参考文献）时我们发现：**名义隐空间维度 $d$ 增大，学到的子空间的有效维度反而先升后降**；我们证明这在"线性 decoder + 二次势能 + 各向同性高斯隐变量"下可以**精确约化**为一个 $d$ 维谱优化问题（最优 decoder 的像空间恰是最软的 $m$ 个物理模态），并据此把塌缩分解为"物理谱选择"与"维度尺度效应"两个机制；针对后者提出 **DNI**（维度归一化等距， $\sigma(d)=C/d$），把 $d=32$ 的有效秩从 1.99 提到 3.34、势能从 4.71 降到 2.82，但它是一个**由 $C$ 连续调节的"精度—形变范围"权衡**，不是免费的午餐。

### 1.2 贡献清单

| # | 贡献 | 状态 | 关键证据 |
|---|---|---|---|
| 1 | 独立复现：2D/3D 稳定 neo-Hookean FEM、布料（StVK 膜 + 离散壳弯曲 + 球接触 + 两条有界性约束）、decoder、训练循环、自研 L-BFGS、proximal 隐式欧拉、线性模态基线、评测指标、Polyscope 界面 | 实现 | `src/romkin/`、`scripts/`；官方仓库只作数值参考 |
| 2 | **精确谱约化**：把原 $N\times d$ 矩阵优化精确化为 $d$ 维谱优化 | 【严格】 | 第 3 节；`docs/THEORY.md` §3–§4 |
| 3 | **定理 1（软模态对齐）**：最优 decoder 的像空间 = 最软的 $m$ 个物理模态 | 【严格】（线性 decoder + 二次势能） | 30 组线性配置最小主角余弦 0.999430 |
| 4 | **定理 2**：均匀刚度谱下最优解满秩等尺度 | 【严格】 | E4 `uniform` 全部 10 组 $r_{\rm eff}=8.00$ |
| 5 | 等尺度近似的闭式：Beta–Gamma 关系、digamma/trigamma 矩、Lambert $W$ 最优尺度、闭式维度预测 | 【限制模型内严格】 | 预测 $a^2$ 中位相对误差 0.63% |
| 6 | 无量纲标度律 $\chi_i=s^2k_i/\lambda_{\rm eff}$ | 【严格】推导 + 【实验观察】 | $\sigma/\lambda$ 恒为 0.02 跨 16 倍， $r_{\rm eff}$ 保持 1.88–2.09 |
| 7 | 完整谱变分模型（去掉等尺度假设） | 【严格】目标 + 【必要条件】KKT | 30 组线性配置训练目标中位误差 0.64%， $r_{\rm eff}$ 最大误差 0.88% |
| 8 | **维度尺度效应**的机制定位： $z\sim\mathcal N(0,I_d)$ 使等距目标距离随 $d$ 线性增长 | 【严格】推导 + 【实验观察】 | 第 4 节；E9 |
| 9 | **DNI**： $\sigma(d)=\sigma_0d_0/d$ | 方法 | $d=32$： $r_{\rm eff}$ 1.99→3.34、势能 4.71→2.82、投影误差中位 0.041→0.031 |
| 10 | $C=\sigma_0d_0$ 的 Pareto 前沿与参数选择规律 | 【实验观察】 | `results/pareto_C.md` |
| 11 | $\lambda(d)$ 对照：DNI 的收益不能靠缩放 $\lambda$ 复现 | 【实验观察】 | `results/lam_vs_dni.md` |
| 12 | 完整谱理论**无拟合**预测真实 FEM 的有效秩曲线 | 【实验观察】 | `runs/e1_theory/prediction.json` |

### 1.3 原创性定位（必须如实表述）

依据 `docs/novelty_check.md`（arXiv + OpenAlex 检索，2026-12-16）：

| 贡献 | 判定 | 允许的表述 |
|---|---|---|
| 精确谱约化 | **部分新颖** | 原论文 Prop. 3.1 + 附录 A 已在 $\lambda\to\infty,\sigma\to0$ 极限下给出同一结论，数学内核是 von Neumann 迹不等式；Force-Dual Modes（ACM TOG 2025）已发表同类推导。**新意在于有限 $(\lambda,\sigma)$ 的精确性、 $N\times d\to d$ 的约化形式、以及各向异性 $G$（活跃模态数 $m<d$）** |
| 有效秩塌缩 | **部分新颖** | Neural Modes（CVPR 2024）已报告 mode collapse（ $d=5$ 时特征值 $(2.3,1.6,1.1,0,0)$）；原论文 Limitations 已猜到机制。**未发现的是 $d$ 扫描的非单调曲线与两机制分解**；且非单调本身是初等事实 |
| DNI | **检索范围内未发现同类工作** | 只能写"据我们检索未发现"，不能写"首次" |

---

## 2. 问题背景

### 2.1 原论文在做什么

给定一个可微的势能函数 $E:\mathbb R^N\to\mathbb R$（ $N$ 是去掉 Dirichlet 约束后的自由度数）和一个种子构型 $q_{\rm seed}$，**不采集任何仿真轨迹、不前向积分动力学**，训练一个 decoder

$$
f_\theta:\mathbb R^d\to\mathbb R^N,\qquad d\ll N,
$$

使得像集 $f_\theta(\mathbb R^d)$ 是一个低维、非线性、低势能的子流形，可用于降阶仿真、隐空间关键帧动画与自动采样。隐变量服从标准各向同性高斯 $z\sim\mathcal N(0,I_d)$。

### 2.2 原始目标函数

$$
\mathcal L(\theta)
=\mathbb E_z\big[E(f_\theta(z))\big]
+\lambda\,\mathbb E_{z,z'}\!\left[
\left(\frac12\log\frac{\rho\sigma\lVert z-z'\rVert^2}{\operatorname{KE}\big(f_\theta(z)-f_\theta(z')\big)}\right)^2
\right],
\tag{1}
$$

其中

$$
\operatorname{KE}(\Delta q)=\tfrac12\Delta q^\top M\Delta q=\tfrac12\lVert\Delta q\rVert_M^2 ,
$$

$M$ 是集总质量矩阵， $\rho\in[0,1]$ 是训练中从 0 线性增长到 1 的探索尺度， $\sigma$ 是等距尺度参数， $\lambda$ 是等距项权重。

两项的直觉：

- 第一项让像集**低能**；
- 第二项要求"物理空间中的质量加权距离"与"隐空间中的欧氏距离"**成比例**，否则 decoder 可以把整个隐空间塌到一点（第一项最省，但流形退化）。

因为 $\operatorname{KE}$ 带 $\tfrac12$ 因子、且隐距离以**平方**进入对数，式 (1) 的等距项为零当且仅当

$$
\lVert f_\theta(z)-f_\theta(z')\rVert_M=\sqrt{2\rho\sigma}\,\lVert z-z'\rVert .
$$

因此**代码里实际生效的等距尺度是 $s:=\sqrt{2\rho\sigma}$，不是 $\rho\sigma$**。这是本项目最容易搞错的一处（详见第 10 节）。

### 2.3 为什么它重要

- 它把"降阶建模需要仿真数据"这一前提去掉了：只需要势能函数。这对图形学里"给一个可微能量就能自动得到低维运动学子空间"很有吸引力。
- 它是**自监督**的：没有真值轨迹，因此没有"重构误差"这个自然指标，必须自己定义评测指标（本项目定义了投影误差、轨迹误差、模态重合度、有效秩）。
- 它的失败模式（有效维度塌缩）被后续工作（Neural Modes, CVPR 2024）公开指出，但此前只有单点观察，没有机制解释。

### 2.4 复现时观察到的反常现象

在两个独立 FEM 系统上把 $d$ 从 2 扫到 32（ $10^6$ 步、3 种子、`fixed` 调度、 $\lambda=0.5$）：

| 系统 | $d=2$ | $d=4$ | $d=8$ | $d=16$ | $d=32$ |
|---|---:|---:|---:|---:|---:|
| 双稳态杆 有效秩 | 1.99 | **3.60** | 2.84 | 2.25 | 1.99 |
| 双稳态杆 平均势能 | 1.751 | 2.544 | 3.161 | 3.833 | 4.708 |
| 双稳态杆 stretch | 0.985 | 0.951 | 0.946 | 0.871 | 0.774 |
| 悬臂梁 有效秩 | 1.97 | **3.39** | 2.78 | 2.43 | 2.19 |
| 悬臂梁 平均势能 | 0.059 | 0.737 | 1.302 | 2.567 | 4.125 |

（数据：`results/e1_table.md`。）

**有效秩在 $d=4$ 达峰后单调下降**，同时势能涨 2.7 倍（双稳态）/ 70 倍（悬臂梁）、等距 stretch 从 0.99 恶化到 0.60–0.77。这不能只用"饱和"解释——**增加可用维度反而降低有效表达维度**。

排除了两个平凡解释：

- 不是欠收敛：训练 200k / 500k / 1M / 2M 步， $r_{\rm eff}$ 分别为 2.89 / 2.86 / 2.83 / 2.86（`runs/length/`）。
- 不是容量不足：网络宽度 64 / 128 / 256， $r_{\rm eff}$ 分别为 2.91 / 2.84 / 2.95（`runs/capacity/`）。

---

## 3. 理论：精确谱约化

本节给出完整可复算的推导。所有公式编号与 `docs/THEORY.md` 一致。

### 3.1 记号

| 记号 | 含义 | 维度 |
|---|---|---|
| $N$ | 物理自由度 | 标量 |
| $d$ | 隐空间维度（名义维度） | 标量， $d\ll N$ |
| $z,z'$ | 隐变量， $z\sim\mathcal N(0,I_d)$ | $\mathbb R^d$ |
| $f_\theta$ | decoder | $\mathbb R^d\to\mathbb R^N$ |
| $M$ | 质量矩阵 | $\mathbb R^{N\times N}$， $M\succ0$ |
| $K$ | 平衡点处切线刚度 $\nabla^2E(q_0)$ | $\mathbb R^{N\times N}$， $K\succeq0$ |
| $\lambda$ | 代码中的等距项权重 | 正标量 |
| $\lambda_{\rm eff}$ | 期望目标中的等距项权重 | 正标量 |
| $\sigma$ | 等距尺度参数（**不是**高斯标准差） | 正标量 |
| $\rho$ | 尺度调度参数 | $[0,1]$ |
| $s^2$ | 目标等距尺度 $2\rho\sigma$ | 正标量 |
| $A$ | 线性 decoder 的矩阵 | $\mathbb R^{N\times d}$ |
| $G$ | 隐空间拉回度量 $G=A^\top MA$ | $\mathbb R^{d\times d}$，半正定 |
| $g_i$ | $G$ 的特征值（降序） | 标量 |
| $k_i$ | 广义特征值 $K\phi_i=k_iM\phi_i$（升序） | 标量 |
| $\phi_i$ | $M$-正交归一的物理模态 | $\mathbb R^N$ |
| $\psi,\psi_1$ | Digamma、Trigamma 函数 | — |
| $W_0$ | Lambert $W$ 主分支 | — |

### 3.2 从原目标到精确目标

**第一步： $s^2=2\rho\sigma$。** 由 $\operatorname{KE}=\tfrac12\lVert\Delta q\rVert_M^2$，

$$
\frac12\log\frac{\rho\sigma\lVert\Delta z\rVert^2}{\tfrac12\lVert\Delta q\rVert_M^2}
=\frac12\log\frac{2\rho\sigma\,\lVert\Delta z\rVert^2}{\lVert\Delta q\rVert_M^2}.
$$

定义 $s^2:=2\rho\sigma$，式 (1) 改写为

$$
\mathcal L(\theta)=\mathbb E_z\big[E(f_\theta(z))\big]
+\frac{\lambda_{\rm eff}}4\,\mathbb E_{z,z'}\!\left[
\log^2\frac{s^2\lVert\Delta z\rVert^2}{\lVert f_\theta(z)-f_\theta(z')\rVert_M^2}
\right].
\tag{2}
$$

【严格】纯代数恒等变换。注意 $s$ 是"目标等距尺度"，与隐变量的高斯标准差（恒为 1）无关。

**第二步： $\lambda_{\rm eff}=(B-1)\lambda$（实现约定，不是普适常数）。** `src/romkin/learning/losses.py` 的实现是

```python
loss = jnp.mean(energy) + lam * jnp.sum(repel) / B
```

`repel` 是 $B\times B$ 的**有序样本对**矩阵上的逐对项，对角元恒为 0。于是

$$
\lambda\sum_{i\ne j}\mathrm{repel}_{ij}\Big/B
=(B-1)\lambda\cdot\frac1{B(B-1)}\sum_{i\ne j}\mathrm{repel}_{ij},
$$

即在期望意义下

$$
\boxed{\ \lambda_{\rm eff}=(B-1)\lambda\ }
$$

【严格（对本仓库实现）】。本项目所有实验 $B=32$，故 $\lambda_{\rm eff}=31\lambda$。**换一种 batch reduction（例如先对 $B^2$ 取平均或只取上三角），系数就会变成 $1$ 或 $(B-1)/2$**；理论中所有无量纲量只依赖 $\lambda_{\rm eff}$，把它误当常数会让绝对尺度的预测整体偏移。

**第三步：二次势能。** 在平衡点 $q_0$ 附近

$$
E(q_0+x)=E(q_0)+\nabla E(q_0)^\top x+\tfrac12x^\top Kx+O(\lVert x\rVert^3).
$$

平衡点处 $\nabla E(q_0)=0$，丢掉常数：

$$
E(q_0+x)\approx\tfrac12x^\top Kx .
\tag{3}
$$

对 E4 的人工二次系统 `QuadraticSystem`（ $E=\tfrac12q^\top Kq$， $K$ 对角），这是**等式**；对真实 FEM 系统是**近似**，误差 $O(\lVert x\rVert^3)$。

**第四步：线性 decoder。** 取仿射 decoder

$$
f(z)=q_0+Az,\qquad A\in\mathbb R^{N\times d},
$$

Jacobian 为常数 $J_f\equiv A$。定义**隐空间拉回度量**

$$
\boxed{\ G=A^\top MA\ }
\tag{4}
$$

对 E4 的 `n_layers=1` decoder（单层时不施加 ELU， $f(z)=\bar q+\rho(Wz+b)$）这是**精确**的仿射映射；对 MLP 是局部线性化。

**第五步：势能期望。** 由 $\mathbb E[zz^\top]=I_d$，

$$
\mathbb E[E(f(z))]
=\tfrac12\mathbb E\big[z^\top A^\top KAz\big]
=\tfrac12\operatorname{tr}\!\big(A^\top KA\,\mathbb E[zz^\top]\big)
=\tfrac12\operatorname{tr}(A^\top KA).
\tag{5}
$$

**第六步：等距损失。** $\Delta q=A\Delta z$，故 $\Delta q^\top M\Delta q=\Delta z^\top G\Delta z$。又 $z,z'$ 独立同分布标准高斯，故 $\Delta z\sim\mathcal N(0,2I_d)$。令 $u=\Delta z/\sqrt2\sim\mathcal N(0,I_d)$，分子分母的因子 2 抵消：

$$
\mathcal L_{\rm iso}(A)=\frac14\,\mathbb E_u\!\left[\log^2\frac{s^2\,u^\top u}{u^\top Gu}\right].
\tag{6}
$$

**合并。** 到此为止**未使用任何平均场假设**：

$$
\boxed{
\mathcal L(A)
=\tfrac12\operatorname{tr}(A^\top KA)
+\frac{\lambda_{\rm eff}}4\,\mathbb E_u\!\left[
\log^2\frac{s^2\,u^\top u}{u^\top A^\top MA\,u}
\right]}
\tag{7}
$$

| 步骤 | 状态 |
|---|---|
| (1)→(2)， $s^2=2\rho\sigma$ | 严格 |
| $\lambda_{\rm eff}=(B-1)\lambda$ | 严格（依赖实现归一化） |
| (3) 二次势能 | 二次系统严格 / 真实 FEM 近似 |
| (4) 线性 decoder | 仿射严格 / MLP 近似 |
| (5)(6)(7) | 严格（在其前提之下） |

### 3.3 定理 1：软模态对齐

**质量归一化。** 令

$$
C=M^{1/2}A,\qquad H=M^{-1/2}KM^{-1/2}.
$$

则 $G=A^\top MA=C^\top C$， $\operatorname{tr}(A^\top KA)=\operatorname{tr}(C^\top HC)$，问题 (7) 等价为

$$
\min_{C}\ \tfrac12\operatorname{tr}(C^\top HC)
+\frac{\lambda_{\rm eff}}4\mathbb E_u\!\left[\log^2\frac{s^2u^\top u}{u^\top C^\top Cu}\right].
\tag{8}
$$

**物理模态分解。** $H$ 实对称半正定，作谱分解

$$
H=U\Lambda U^\top,\qquad
\Lambda=\operatorname{diag}(k_1,\dots,k_N),\qquad
0\le k_1\le k_2\le\cdots\le k_N .
$$

定义 $\phi_i=M^{-1/2}U_i$，则 $K\phi_i=k_iM\phi_i$， $\phi_i^\top M\phi_j=\delta_{ij}$——这就是结构力学中的广义特征值问题。 $k_i$ 越小，单位质量度量形变所需势能越少（越"软"）。

**Decoder 的 SVD：等距项只依赖 $G$ 的特征值。** 对 $C$ 作薄 SVD（ $d\le N$）：

$$
C=P\Sigma V^\top,\qquad
P^\top P=I_d,\quad V^\top V=I_d,\quad
\Sigma=\operatorname{diag}(\sqrt{g_1},\dots,\sqrt{g_d}),
$$

$g_1\ge\cdots\ge g_d\ge0$。于是 $G=C^\top C=V\operatorname{diag}(g_1,\dots,g_d)V^\top$。势能项：

$$
\operatorname{tr}(C^\top HC)
=\operatorname{tr}(\Sigma P^\top HP\Sigma)
=\sum_{i=1}^d g_i\,p_i^\top Hp_i .
\tag{9}
$$

等距项：标准高斯旋转不变（ $V^\top u\overset{\mathcal D}=u$），故

$$
\mathcal L_{\rm iso}
=\frac14\mathbb E_u\!\left[\log^2\frac{s^2\sum_i u_i^2}{\sum_i g_i u_i^2}\right].
\tag{10}
$$

> **关键结构**：等距项**只依赖度量特征值 $(g_1,\dots,g_d)$，完全不依赖 decoder 在物理空间中的方向 $P$**。因此一旦固定度量谱，就可以**单独**优化物理方向。
> 这是"各向同性高斯隐变量"这一假设的全部用处——若隐变量分布各向异性， $V$ 会进入等距项，定理失效。

**迹重排不等式。** 固定 $g_1\ge\cdots\ge g_d\ge0$，问题化为

$$
\min_{P^\top P=I_d}\sum_{i=1}^d g_i\,p_i^\top Hp_i .
$$

把 $CC^\top$ 的特征值补零为 $(g_1,\dots,g_d,0,\dots,0)$。由对称矩阵的 von Neumann 迹重排不等式，

$$
\boxed{\ \operatorname{tr}(HCC^\top)\ \ge\ \sum_{i=1}^d k_i g_i\ }
\tag{11}
$$

（较大的 $g_i$ 与较小的 $k_i$ 配对时取等），等号在 $P=(U_1,\dots,U_d)$ 时取得。

**最优 decoder 的形式。**

$$
C^\star=(U_1,\dots,U_d)\,\Sigma V^\top
\quad\Longrightarrow\quad
\boxed{\ A^\star=(\phi_1,\dots,\phi_d)\,\operatorname{diag}(\sqrt{g_1},\dots,\sqrt{g_d})\,V^\top\ }
\tag{12}
$$

> **附注（隐空间方向的不可辨识性）**： $V\in O(d)$ 在目标 (7) 中完全不出现（势能项只含 $A^\top KA$，等距项只含 $G$ 的谱）。因此**隐空间坐标系的旋转是目标函数的严格规范自由度**，只有 $G$ 的谱（或 $A$ 的列空间与奇异值）才有物理意义。定理 1 讲的是列空间，不是隐空间坐标。

**定理 1（线性二次无数据降阶学习的物理谱对齐）**

> **假设**：(i) $M\succ0$；(ii) $K\succeq0$ 来自平衡点处的二次势能 (3)；(iii) 隐变量 $z\sim\mathcal N(0,I_d)$（**各向同性**）；(iv) decoder 为线性/仿射映射 $f(z)=q_0+Az$；(v) 训练目标为式 (7)（期望目标，非有限 batch 目标）；(vi) $d\le N$。
>
> **结论**：对任意固定的非零度量谱 $g_1\ge\cdots\ge g_m>0$（ $g_{m+1}=\cdots=g_d=0$），存在一个使 (7) 最小的 decoder，其像空间满足
>
> $$
> \boxed{\ \operatorname{Im}(A^\star)=\operatorname{span}\{\phi_1,\dots,\phi_m\}\ }
> \tag{13}
> $$
>
> 即**活跃子空间恰好由最软的 $m$ 个物理模态张成**。
>
> **唯一性**：若存在严格谱间隙 $k_m<k_{m+1}$，则最优的 $m$ 维物理子空间唯一；若存在重根，最优子空间可能不唯一，但总可以在相应的低刚度特征空间中选取。

【严格】。证明即上面 3.3 的全部步骤。

**定理 1 不覆盖什么**：MLP decoder（结论退化为实验观察）；真实非线性 FEM（只构成平衡点附近的局部预测）；有限 batch / 有限迭代 / 对数中的 $\epsilon$ 正则（定理关于期望目标）。

**与原论文的关系**：Sharp et al. 的 Prop. 3.1 在 $\lambda\to\infty$（硬等距约束 $A^\top MA=\sigma^2I$）、 $\sigma\to0$（微扰极限）下证明了同一结论。定理 1 是它在**有限 $(\lambda,\sigma)$、软约束、 $G$ 各向异性**情形下的精确推广，数学内核仍是经典的 von Neumann 迹不等式 / Eckart–Young 低秩最优性。

### 3.4 精确谱约化

把 (11) 代入 (7)， $A\in\mathbb R^{N\times d}$ 的矩阵优化**精确地**约化为 $d$ 维谱优化：

$$
\boxed{
\begin{aligned}
\min_{\boldsymbol g\ge0,\ \boldsymbol g\ne0}\ \mathcal F(\boldsymbol g)
={}&\tfrac12\sum_{i=1}^d k_i g_i\\
&+\frac{\lambda_{\rm eff}}4\,\mathbb E_u\!\left[
\log^2\frac{s^2\sum_{i=1}^d u_i^2}{\sum_{i=1}^d g_i u_i^2}
\right].
\end{aligned}}
\tag{14}
$$

其中最优谱按**降序** $g_1\ge\cdots\ge g_d$ 与**升序**刚度 $k_1\le\cdots\le k_d$ 配对。

【严格】。这是**精确约化**，不是平均场近似。规模对比： $N=30000$、 $d=8$ 时，优化变量从 240000 个降到 8 个（这**不等同于**实际训练加速比，只说明理论问题的自由度）。

### 3.5 定理 2：均匀刚度谱的最优解是满秩等尺度

> **定理 2**：在 (14) 的设定下，若 $k_1=\cdots=k_d=k>0$，则全局最优谱满足 $g_1^\star=\cdots=g_d^\star>0$，从而 $\operatorname{rank}(G^\star)=d$、 $r_{\rm eff}=d$。

【严格】。证明要点：令 $T=\sum_i g_i$、 $p_i=g_i/T$、 $r_i=u_i^2/\sum_j u_j^2$、 $Q=\sum_i p_ir_i$、 $c(p)=-\mathbb E[\log Q]$、 $v(p)=\operatorname{Var}(\log Q)$。均匀刚度下势能项只依赖 $T$。由第 3.9 节的尺度–形状分离，固定形状 $p$ 后对 $T$ 的最优值为 $\tfrac{\ell}{4}(w(p)^2+2w(p)+v(p))$，其中 $w(p)=W_0(ks^2e^{c(p)}/\ell)$。而

- 由 Jensen： $c(p)\ge-\log\mathbb E[Q]=-\log(1/d)=\log d$，等号当且仅当 $Q$ 几乎必然为常数；
- $v(p)\ge0$，等号当且仅当 $Q$ 几乎必然为常数；
- $r\sim\operatorname{Dirichlet}(\tfrac12,\dots,\tfrac12)$ 在单纯形内部有全支撑，故 $Q=p^\top r$ 几乎必然为常数 $\iff p_i\equiv1/d$。

由于 $h(w)=w^2+2w$ 在 $w>0$ 上严格递增、 $w$ 关于 $c$ 递增，目标关于 $c$ 和 $v$ 分别单调递增，而 $p_i=1/d$ **同时**达到两者的下界。故 $p^\star=(1/d,\dots,1/d)$。

这是本项目中少数"实验结果由定理完全保证"的例子：E4 的 `uniform` 系统在全部 10 组 $(\lambda,\sigma)$ 上实测 $r_{\rm eff}=8.00$。

### 3.6 等尺度活跃模态近似

**假设。** 在 (14) 上再加一个限制：最优度量谱取**等尺度活跃模态**形式

$$
g_i=\begin{cases}a^2,&i\le m,\\ 0,&i>m.\end{cases}
\tag{15}
$$

这**不是**统计物理意义下的平均场理论，更准确的名称是**等尺度活跃模态近似**。它在"活跃模态刚度相同"的系统（如 E4 的 `three_soft`）中非常合理；对连续刚度谱一般不成立。

**势能项。** 记 $S_m=\sum_{i=1}^m k_i$，则 $\mathcal F_{\rm energy}(m,a)=\tfrac12a^2S_m$。

**等距项中的随机变量。** 令

$$
X=\sum_{i=1}^m u_i^2\sim\chi_m^2,\qquad
Y=\sum_{i=m+1}^d u_i^2\sim\chi_{d-m}^2,\qquad X\perp Y,
\qquad
R:=\frac{X}{X+Y}.
$$

则

$$
\mathcal F_{\rm iso}(m,a)=\frac14\mathbb E\!\left[\left(\log\frac{s^2}{a^2}-\log R\right)^2\right].
\tag{16}
$$

$R$ 的几何意义：随机隐空间方向的平方长度中落在活跃子空间内的比例。

**Beta–Gamma 关系。** $X\sim\operatorname{Gamma}(m/2,2)$、 $Y\sim\operatorname{Gamma}((d-m)/2,2)$ 是尺度参数相同的独立 Gamma 变量，故

$$
\boxed{\ R\sim\operatorname{Beta}\!\left(\frac m2,\frac{d-m}{2}\right)\ }
\tag{17}
$$

（适用 $1\le m<d$； $m=d$ 时 $R\equiv1$ 退化）。【严格】。

**一阶矩。** 设 $\alpha=m/2,\ \beta=(d-m)/2$，对 $\alpha$ 求导并除以 $B(\alpha,\beta)$：

$$
\boxed{\ \mathbb E[\log R]=\psi\!\left(\frac m2\right)-\psi\!\left(\frac d2\right)\ }
\tag{18}
$$

定义

$$
\boxed{\ c_m:=\psi\!\left(\frac d2\right)-\psi\!\left(\frac m2\right)\ }
\tag{19}
$$

则 $\mathbb E[-\log R]=c_m$。

**二阶矩。** 再对 $\alpha$ 求一次导：

$$
\boxed{\ v_m:=\operatorname{Var}(\log R)=\psi_1\!\left(\frac m2\right)-\psi_1\!\left(\frac d2\right)\ }
\tag{20}
$$

【严格】，不含渐近展开。

**闭式。** 令 $Z=\log(s^2/a^2)-\log R$，则

$$
\boxed{\ \mathcal F_{\rm iso}(m,a)=\frac14\left[\left(\log\frac{s^2}{a^2}+c_m\right)^2+v_m\right]\ }
\tag{21}
$$

于是修正后的等尺度目标为

$$
\boxed{
\begin{aligned}
F(m,a)={}&\tfrac12a^2S_m\\
&+\frac{\lambda_{\rm eff}}4\left[
\left(\log\frac{s^2}{a^2}+\psi(d/2)-\psi(m/2)\right)^2
+\psi_1(m/2)-\psi_1(d/2)
\right].
\end{aligned}}
\tag{22}
$$

【限制模型内严格】：在等尺度族 (15) 内，(22) 与 (14) **完全等价**。

**方差项符号的勘误。** 本项目早期实现使用 $v_m^{\rm old}=\psi_1(d/2)+\psi_1(m/2)$（**加号**），正确结果是**减号**。错误来源是把 $\log X$ 与 $\log(X+Y)$ 当作独立；正确的协方差为 $\operatorname{Cov}(\log X,\log(X+Y))=\psi_1(d/2)$，故

$$
\operatorname{Var}\big(\log(X+Y)-\log X\big)
=\psi_1(d/2)+\psi_1(m/2)-2\psi_1(d/2)
=\psi_1(m/2)-\psi_1(d/2).
$$

影响评估：

$$
F_{\rm old}(m,a)-F(m,a)=\frac{\lambda_{\rm eff}}2\,\psi_1(d/2),
$$

在固定 $d,\lambda_{\rm eff}$ 时**与 $(m,a)$ 无关**，因此 $\arg\min$ 不变——**不推翻** E4 的整数维度预测。但它会改变 (i) 不同 $d$ 之间的理论损失比较、(ii) 任何依赖绝对损失值的诊断。

一致性检查（ $d=8$ 的数值，来自 `docs/THEORY.md` §5.9）：

| $m$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $c_m$ | 3.21963 | 1.83333 | 1.21963 | 0.83333 | 0.55296 | 0.33333 | 0.15296 | 0 |
| $v_m$（修正） | 4.65098 | 1.36111 | 0.65098 | 0.36111 | 0.20654 | 0.11111 | 0.04654 | **0** |
| $v_m^{\rm old}$ | 5.21863 | 1.92876 | 1.21863 | 0.92876 | 0.77418 | 0.67876 | 0.61418 | **0.56765** |

$m=d$ 时 $R\equiv1$、方差**必须为零**：修正公式给出 0 ✓，旧公式给出 0.567646 ✗。这是一个独立于迹重排不等式的物理一致性判据。

**两类失真的物理解释。** (21) 的两项对应两类不同的等距失真：

1. **平均尺度失真** $\big(\log(s^2/a^2)+c_m\big)^2$：可以通过调整整体尺度 $a$ **完全补偿**。 $c_m$ 是"活跃维度越少、随机方向被投影压缩得越严重"的平均对数偏置。
2. **方向性随机失真** $v_m\ge0$：**无法通过统一缩放消除**。它度量"丢失维度带来的随机方向涨落"。

$v_m>0$ 正是训练目标**不愿意无限制地坍缩到一个物理模态**的数学原因：坍缩会抬高 $v_m$（ $m=1$ 时 $v_1=4.65$），而多开一个模态会降低 $v_m$，代价是势能项 $\tfrac12a^2S_m$ 上升。

### 3.7 Lambert $W$ 闭式最优尺度与闭式维度预测

令 $t=a^2$， $b_m=s^2e^{c_m}$， $\ell=\lambda_{\rm eff}>0$：

$$
F_m(t)=\tfrac12S_mt+\frac{\ell}{4}\left(\log^2\frac{b_m}{t}+v_m\right).
\tag{23}
$$

一阶条件：

$$
\frac{dF_m}{dt}=\tfrac12S_m-\frac{\ell}{2t}\log\frac{b_m}{t}=0
\quad\Longrightarrow\quad
\frac{S_mt}{\ell}=\log\frac{b_m}{t}.
\tag{24}
$$

两边取指数并乘 $S_m/\ell$： $(S_mt/\ell)\exp(S_mt/\ell)=S_mb_m/\ell$，故当 $S_m>0$ 时

$$
\boxed{\ t_m^\star=\frac{\ell}{S_m}\,W_0\!\left(\frac{S_ms^2e^{c_m}}{\ell}\right)\ }
\tag{25}
$$

$$
\boxed{\ a_m^\star=\sqrt{\frac{\lambda_{\rm eff}}{S_m}\,
W_0\!\left(\frac{S_ms^2e^{c_m}}{\lambda_{\rm eff}}\right)}\ }
\tag{26}
$$

当 $S_m=0$（前 $m$ 个模态刚度全为零）时 $t_m^\star=b_m$，可由 (25) 取极限得到。

**全局最优性。** 令 $x=\log t$，则

$$
\frac{d^2F_m}{dx^2}=\tfrac12S_me^x+\frac{\ell}{2}>0 ,
$$

故 $F_m$ 关于 $x$ **严格凸**；又 $x\to+\infty$ 时 $F_m\to\infty$（ $S_m>0$）， $x\to-\infty$ 时对数平方项 $\to\infty$，故驻点唯一且是**全局最优尺度**。这比数值搜索更强：等尺度模型内**不需要迭代优化**。

**最优损失与闭式维度预测。** 记 $w_m=W_0(S_ms^2e^{c_m}/\ell)$。由 (24)， $\log(b_m/t_m^\star)=w_m$，且 $t_m^\star=\ell w_m/S_m$，代回：

$$
F_m^\star=\frac{\ell}{4}\big(w_m^2+2w_m+v_m\big).
\tag{27}
$$

于是**最优活跃维度**

$$
\boxed{
\begin{aligned}
m^\star&=\arg\min_{1\le m\le d}\big(w_m^2+2w_m+v_m\big),\\
w_m&=W_0\!\left(\frac{2\rho\sigma\,S_m}{\lambda_{\rm eff}}\,
e^{\,\psi(d/2)-\psi(m/2)}\right),\\
S_m&=\sum_{i=1}^m\omega_i^2,\qquad
v_m=\psi_1(m/2)-\psi_1(d/2).
\end{aligned}}
\tag{28}
$$

**输入**： $\{k_i\}$、 $d$、 $\lambda_{\rm eff}$、 $\rho$、 $\sigma$。**不需要**训练神经网络、**不需要**生成仿真轨迹；算完刚度谱后只需枚举 $d$ 个候选维度。

**状态**：(28) 是**等尺度族内的全局最优**，**不是**完整谱问题 (14) 的全局最优。

**相邻维度的比较。** 令 $h(w)=w^2+2w$，则

$$
\Delta F_m=F_{m+1}^\star-F_m^\star
=\frac{\ell}{4}\big(h(w_{m+1})-h(w_m)+v_{m+1}-v_m\big).
\tag{29}
$$

Trigamma 单调递减，故 $v_{m+1}<v_m$：增加活跃维度**一定**降低方向性随机失真。从 $m$ 增到 $m+1$ 有利当且仅当

$$
\boxed{\ h(w_{m+1})-h(w_m)<v_m-v_{m+1}\ }
\tag{30}
$$

示例（E4 `three_soft`， $k=(1,1,1,100,\dots)$）： $S_3=3$、 $S_4=103$，刚度和跳升 34 倍；而方差改善仅 $v_3-v_4=\psi_1(1.5)-\psi_1(2)\approx0.2899$。联合代价远超收益，故最优模型只用 3 个模态。

### 3.8 无量纲标度律

由 (28)， $w_m=W_0(\eta S_me^{c_m})$，其中

$$
\boxed{\ \eta:=\frac{2\rho\sigma}{\lambda_{\rm eff}}\ },\qquad
\boxed{\ \chi_i:=\eta k_i=\frac{2\rho\sigma\,k_i}{\lambda_{\rm eff}}\ }.
\tag{31}
$$

令 $g_i=s^2x_i$ 代入 (14) 并除以 $\ell/4$：

$$
\boxed{\ \frac4\ell\,\mathcal F(s^2\boldsymbol x)
=2\sum_i\chi_ix_i+\mathbb E_u\!\left[
\log^2\frac{\sum_i u_i^2}{\sum_i x_iu_i^2}\right]\ }
\tag{32}
$$

【严格】。因此**最优归一化谱 $\boldsymbol x^\star$ 只依赖 $\{\chi_i\}$**，绝对尺度由 $g^\star=s^2x^\star$ 给出。

**三个等价性（必须精确表述）**：

1. $\sigma\to c\sigma$ 与 $\lambda_{\rm eff}\to\lambda_{\rm eff}/c$ 各自都把 $\chi_i$ 乘 $c$，因此给出**完全相同**的归一化谱问题 (32)。
2. $k_i\to ck_i$ 与 $\sigma\to c\sigma$ 各自都把 $\chi_i$ 乘 $c$。
3. **真正的不变量是 $\eta=2\rho\sigma/\lambda_{\rm eff}$**： $\sigma$ 与 $\lambda_{\rm eff}$ 必须**同乘**同一常数才保持 $\chi_i$ 不变。

> **勘误**：早期任务描述里举的例子" $\lambda\to\lambda/c$、 $\sigma\to c\sigma$"**并不保持 $\chi_i$**（它把 $\chi$ 乘 $c^2$）。`docs/theory_verification.md` §A5 已数值确认这一点。

**可检验预测**：

- **P1（标度律）**：固定刚度谱与 $d$，只要保持 $\sigma/\lambda_{\rm eff}$ 不变，归一化度量谱 $p^\star=g^\star/\sum g^\star$ 与熵有效秩 $r_{\rm eff}$ 完全相同；绝对尺度 $\operatorname{tr}(G)$ 随 $\sigma$ 变化。
- **P2（刚度标度）**：把整个刚度谱乘 $c$ 与把 $\sigma$ 乘 $c$ 应产生相同的归一化谱与有效秩。

P1 已被实测验证（`runs/jobs_collapse/`，见第 8.8 节）；P2 只有数值验证（`scripts/verify_theory.py` 的 A5），没有真实 FEM 实验。

### 3.9 完整谱理论

去掉等尺度假设，直接优化 $(g_1,\dots,g_d)$。

**Dirichlet 表示。** 定义 $r_i=u_i^2/\sum_j u_j^2$，由于 $u_i^2$ 是独立 Gamma 变量，

$$
\boldsymbol r\sim\operatorname{Dirichlet}\!\left(\tfrac12,\dots,\tfrac12\right).
\tag{33}
$$

令 $D(\boldsymbol g,\boldsymbol r)=\sum_i g_ir_i$，则

$$
\boxed{\ \mathcal F(\boldsymbol g)
=\tfrac12\boldsymbol k^\top\boldsymbol g
+\frac{\ell}{4}\,\mathbb E_{\boldsymbol r}\!\left[\log^2\frac{s^2}{\boldsymbol g^\top\boldsymbol r}\right]\ }
\tag{34}
$$

【严格】。这是完整谱理论最简洁的形式：**线性二次无数据学习问题 = Dirichlet 分布下的谱优化问题**。

**一阶条件与 KKT。** 令 $h=\log(s^2/D)$，则 $\partial h/\partial g_i=-r_i/D$，故

$$
\frac{\partial\mathcal F}{\partial g_i}
=\frac12\left(k_i-\ell\,\mathbb E_{\boldsymbol r}\!\left[\frac{r_i}{D}\log\frac{s^2}{D}\right]\right).
\tag{35}
$$

对活跃模态 $g_i^\star>0$，驻点条件

$$
\boxed{\ k_i=\ell\,\mathbb E_{\boldsymbol r}\!\left[\frac{r_i}{D^\star}\log\frac{s^2}{D^\star}\right]\ }
\tag{36}
$$

物理解释：**边际物理能量代价 = 边际等距改善收益**。约束 $g_i\ge0$ 的 KKT 条件为

$$
\boxed{
\begin{cases}
k_i=\ell\,\mathbb E\!\left[\dfrac{r_i}{D^\star}\log\dfrac{s^2}{D^\star}\right],&g_i^\star>0,\\[6pt]
k_i\ge\ell\,\mathbb E\!\left[\dfrac{r_i}{D^\star}\log\dfrac{s^2}{D^\star}\right],&g_i^\star=0.
\end{cases}}
\tag{37}
$$

【必要条件】。两点必须强调：(i) 在 $g_i^\star=0$ 的边界上 (35) 的期望可能发散，此时应直接分析**单侧方向导数**；(ii) (36)(37) 只是局部最优的必要条件。

**Hessian 与局部凸区域。**

$$
\frac{\partial^2\mathcal F}{\partial g_i\partial g_j}
=\frac{\ell}{2}\,\mathbb E\!\left[\frac{r_ir_j}{D^2}
\left(1+\log\frac{s^2}{D}\right)\right].
\tag{38}
$$

若对所有随机方向都有 $D\le e s^2$（一个简单充分条件是 $\max_i g_i\le e s^2$），则 Hessian 半正定。目标在该**凸区域**内是凸的，但在整个非负象限上**不能**断言全局凸——完整谱问题的全局最优性仍是开放问题。

**秩亏边界的发散与秩下界。** 考虑秩为 $m$ 的等尺度候选解 $g_1=\cdots=g_m=t>0$。令 $R=\sum_{i=1}^m r_i\sim\operatorname{Beta}(m/2,(d-m)/2)$，对非活跃模态 $j>m$：

$$
\mathbb E\!\left[\frac{r_j}{D}\log\frac{s^2}{D}\right]
=\frac{1}{t(d-m)}\,\mathbb E\!\left[\frac{1-R}{R}
\left(\log\frac{s^2}{t}-\log R\right)\right].
\tag{39}
$$

Beta 密度在 $R\to0$ 附近满足 $p(R)\propto R^{m/2-1}$，故被积函数在零点附近是 $R^{m/2-2}(-\log R)$，而 $\int_0^\epsilon R^{m/2-2}(-\log R)\,dR$ 收敛当且仅当

$$
\frac m2-2>-1\quad\Longleftrightarrow\quad m>2.
$$

> **推论（秩下界）**：对 $d\ge3$、有限物理刚度、正等距权重、无数值截断的**理想期望损失**，精确秩为 1 或 2 的谱**无法成为局部最优解**，因此
>
> $$
> \boxed{\ \operatorname{rank}(G^\star)\ge\min(3,d)\ }
> \tag{40}
> $$
>
> 这里的 rank 是**严格数学秩**，不是熵有效秩，也不是按数值阈值计算的数值秩。

【严格（在理想假设下）】。前提： $d\ge3$；所有 $k_i$ 有限； $\ell>0$； $s^2>0$；目标是**连续期望** (34)，不含 $\epsilon$ 正则、不含有限 batch 截断、不含浮点下溢。

**重要限定**：这条发散是对数型的，获胜的 $\epsilon$ 尺度为 $\epsilon^\star\sim\exp(-\sqrt{K/c})$。 $K=10^4$ 时 $\epsilon^\star\sim10^{-23}$，任何数值实验都观察不到；只有 $K\lesssim100$ 时有限样本优化器才给出 $g_3>0$（`docs/theory_verification.md` §A6）。因此"实测秩 2"既不能证实也不能证伪该推论。

**激活阈值（ $m>2$）。** 对 $R\sim\operatorname{Beta}(\alpha,\beta)$（ $\alpha=m/2,\beta=(d-m)/2$）：

$$
\mathbb E\!\left[\frac{1-R}{R}\right]=\frac{\beta}{\alpha-1},
\qquad
\mathbb E\!\left[\frac{1-R}{R}(-\log R)\right]
=\frac{\beta}{\alpha-1}\big(\psi(\alpha+\beta)-\psi(\alpha-1)\big).
$$

代回 (39) 并利用 $\psi(x+1)=\psi(x)+1/x$ 与 $\log(s^2/t)+c_m=w_m$：

$$
\mathbb E\!\left[\frac{r_j}{D}\log\frac{s^2}{D}\right]
=\frac{w_m+2/(m-2)}{t(m-2)}.
\tag{42}
$$

于是等尺度候选解的一个非活跃模态 $j>m$ **不具有一阶激活收益**的条件为

$$
\boxed{\ k_j\ \ge\ \frac{\ell}{t_m^\star(m-2)}\left(w_m+\frac{2}{m-2}\right)\ }
\tag{43}
$$

再用 $t_m^\star=\ell w_m/S_m$：

$$
\boxed{\ k_j\ \ge\ \frac{S_m}{m-2}\left(1+\frac{2}{(m-2)w_m}\right)\ }
\tag{44}
$$

【必要条件】。这是明确的**刚度激活阈值**：它只检查非活跃方向的局部稳定性，还需要检查活跃模态之间重新分配尺度的方向，以及全局最优性。

**尺度–形状分离。** 令 $T=\sum_i g_i$、 $p_i=g_i/T$（ $p\in\Delta^{d-1}$），并定义

$$
Q=\sum_i p_ir_i,\qquad
\bar k(p)=\sum_i k_ip_i,\qquad
c(p)=-\mathbb E[\log Q],\qquad
v(p)=\operatorname{Var}(\log Q).
$$

则 (34) 精确地写成

$$
\boxed{
\mathcal F(T,\boldsymbol p)
=\tfrac12T\bar k(\boldsymbol p)
+\frac{\ell}{4}\left[\left(\log\frac{s^2}{T}+c(\boldsymbol p)\right)^2+v(\boldsymbol p)\right]
}
\tag{45}
$$

【严格】。这个形式与等尺度模型 (22) **完全同构**，因此对任意固定形状 $p$，整体尺度同样有 Lambert $W$ 闭式：

$$
\boxed{\ T^\star(\boldsymbol p)
=\frac{\ell}{\bar k(\boldsymbol p)}\,W_0\!\left(\frac{\bar k(\boldsymbol p)s^2e^{c(\boldsymbol p)}}{\ell}\right)\ }
\tag{46}
$$

（ $\bar k=0$ 时取极限 $T^\star=s^2e^{c(p)}$。）记 $w(p)=W_0(\bar k(p)s^2e^{c(p)}/\ell)$，消去整体尺度后得到**最终形式**：

$$
\boxed{\ \min_{\boldsymbol p\in\Delta^{d-1}}\ \frac{\ell}{4}\big(w(\boldsymbol p)^2+2w(\boldsymbol p)+v(\boldsymbol p)\big)\ }
\tag{47}
$$

【严格】。至此，整个线性二次系统的无数据学习问题被约化为**$d-1$ 维概率单纯形上的谱形状优化问题**，不再需要"所有活跃模态等尺度"的假设。

> **等尺度模型在单纯形中的位置**：等尺度近似只搜索 $d$ 个特殊顶点 $\boldsymbol p^{(m)}=(\underbrace{1/m,\dots,1/m}_{m},0,\dots,0)$。对这些点， $c(p^{(m)})=c_m+\log m$、 $v(p^{(m)})=v_m$、 $\bar k(p^{(m)})=S_m/m$，代回 (46) 得 $T^\star=mt_m^\star$，与第 3.7 节完全一致。

**熵有效秩： $m$ 与 $r_{\rm eff}$ 不是同一个量。**

$$
\boxed{\ r_{\rm eff}=\exp\!\left(-\sum_{i=1}^d p_i\log p_i\right)\ }
\tag{48}
$$

（约定 $0\log0=0$。）若 $p_i=1/m\ (i\le m)$ 则 $r_{\rm eff}=m$。一般情况下

$$
\boxed{\ 1\le r_{\rm eff}\le\operatorname{rank}(G)\le d\ }
\tag{49}
$$

> **关键区分**：等尺度模型预测的是整数 $m^\star$；实验测的是熵有效秩 $r_{\rm eff}$。二者**只有在活跃模态完全等尺度时相等**。完整谱理论真正应当预测的是**形状 $\boldsymbol p^\star$**，由此可同时给出 $r_{\rm eff}$、 $\operatorname{rank}(G)$、 $\operatorname{tr}(G)$、条件数与平均势能。

### 3.10 非单调性的闭式判据

向 $m$ 个等权模态的谱 $(1,\dots,1)$ 加入一个相对权重 $\varepsilon$ 的新模态后：

- **参与率** $\operatorname{PR}=(m+\varepsilon)^2/(m+\varepsilon^2)$，令 $\operatorname{PR}<m$ 得闭式解

  $$
  \boxed{\ \varepsilon^\star=\frac{2m}{m-1}\ }
  $$

  （数值解与解析解逐位吻合： $m=2\to4.0000$， $m=4\to2.6667$， $m=16\to2.1333$； $m\to\infty$ 时趋于 2。）

- **熵有效秩** $\operatorname{erank}=(m+\varepsilon)\,\varepsilon^{-\varepsilon/(m+\varepsilon)}$，临界值由 $(m+\varepsilon)\varepsilon^{-\varepsilon/(m+\varepsilon)}=m$ 数值求解： $m=2\to6.8070$， $m=4\to4.0000$， $m=16\to2.9667$， $m\to\infty$ 时趋于 $e=2.7183$。

> **勘误**：早期草案给出的判据 `ε > e/erank` 与 `ε > 2/(PR−1)` **是错的**（数值临界值分别是 6.81 与 4.00，而 `e/erank=1.36`、`2/(PR−1)=2.00`）。以本节为准。

**重要限定**：这个判据描述的是"**加入**一个模态"的情形。E1 里新出现的模态权重很小，按判据它们只会**抬高**有效秩。E1 观察到的下降来自**重新分配**——名义维度增大使等距目标距离变大（见第 4 节），网络把这部分额外形变集中到最便宜的软模态上，使谱更集中、有效秩下降。

### 3.11 推广到非线性 FEM 的限制

对非线性 decoder $q=f_\theta(z)$，完整链式法则为

$$
\boxed{
\nabla_z^2(E\circ f)
=J^\top KJ+\sum_{a=1}^N\frac{\partial E}{\partial q_a}\nabla_z^2f_a
}
\tag{50}
$$

第二项是 **decoder 曲率与物理力之间的耦合项**，**只在平衡点（ $\nabla_qE=0$）消失**。在偏离平衡点的构型上， $\partial E/\partial q_a\ne0$，定理 1 的"势能 Hessian = $J^\top KJ$"这一前提不再成立，因此模态对齐结论**不能**直接搬过去。

此外还有第二个限制：原始等距损失是针对**有限距离**的样本对，而不是单纯的局部 Jacobian 正则，因此还需要 (i) 局部采样尺度足够小；(ii) decoder 在该区域内近似线性。

**多平衡点系统只能建立局部理论。** 对双稳态杆这类系统，势能面上存在多个稳定平衡点 A、B 以及其间的能垒。在 A 附近可以建立一套局部谱理论（用 $K(q_A)$），在 B 附近可以建立另一套；**单个平衡点的二次模型无法描述跨势垒的大形变过程**。

因此对真实 FEM 系统，本理论只能以如下形式表述：

> **【未验证的推广假设】** 在稳定平衡构型附近、局部线性近似有效的区域内，decoder 的活跃切空间倾向于与低刚度物理模态对齐；其度量谱受到局部刚度谱与训练目标竞争机制的控制。

这**不是**已经证明的全局非线性定理。

### 3.12 陈述状态一览

| 理论结果 | 数学状态 |
|---|---|
| (1)→(2)， $s^2=2\rho\sigma$ | 严格 |
| $\lambda_{\rm eff}=(B-1)\lambda$ | 严格（依赖实现归一化） |
| 二次势能 (3) | 二次系统严格 / 真实 FEM 近似 |
| 线性 decoder 与 $G=A^\top MA$ (4) | 仿射严格 / MLP 近似 |
| 势能期望 (5)、等距损失 (6)、目标 (7) | 严格 |
| **定理 1：软模态对齐 (13)** | **严格证明** |
| **精确谱约化 (14)** | **严格推导** |
| **定理 2：均匀刚度下满秩等尺度** | **严格证明** |
| Beta 形式 (17)、digamma/trigamma 矩 (18)(20) | 严格推导 |
| 方差项修正不影响 $\arg\min$ | 严格（差为常数） |
| Lambert $W$ 最优尺度 (25)(26) | 限制模型内严格（严格凸） |
| 等尺度最优维度预测 (28) | 限制模型内全局最优 |
| 无量纲控制参数 $\chi_i=\eta k_i$ (31)(32) | 严格推导 |
| 标度律预测 P1/P2 | 严格推论；P1 已实测、P2 仅数值验证 |
| 完整谱 Dirichlet 目标 (34)、梯度 (35)、Hessian (38) | 严格推导 |
| KKT 条件 (36)(37) | 有条件的必要条件 |
| 秩下界 (40) | 理想假设下的严格推论（实践中不可观测） |
| 激活阈值 (43)(44) | 局部稳定（必要）条件 |
| 尺度–形状分离 (45)–(47) | 严格推导 |
| 真实非线性 FEM 的全局谱理论 | **尚未建立** |

---

## 4. DNI（维度归一化等距）

### 4.1 动机：维度尺度效应

因为 $z\sim\mathcal N(0,I_d)$，两个独立样本的差满足 $\Delta z\sim\mathcal N(0,2I_d)$，故

$$
\mathbb E\lVert\Delta z\rVert^2=2d .
$$

等距项为零要求 $\lVert\Delta q\rVert_M=s\lVert\Delta z\rVert$， $s^2=2\rho\sigma$，因此**目标平均平方距离**

$$
\boxed{\ \mathbb E\lVert\Delta q\rVert_M^2=s^2\,\mathbb E\lVert\Delta z\rVert^2=4\rho\sigma d\ }
\tag{51}
$$

**随 $d$ 线性增长**。等价地，对 $u\sim\mathcal N(0,I_d)$ 有 $\mathbb E[u^\top Gu]=\operatorname{tr}(G)$，而目标要求 $u^\top Gu\approx s^2\lVert u\rVert^2$，故

$$
\operatorname{tr}(G)\approx s^2d=2\rho\sigma d .
\tag{52}
$$

**这就是维度尺度效应**：若 decoder 只用少数软模态，它必须把这些模态的形变幅度放大到 $d$ 倍才能满足等距目标，于是势能上升、等距更难满足、谱更集中、有效秩下降。

实测完全支持 (52)：双稳态杆（ $\sigma=10^{-3}$、 $\rho=1$，故 $s^2d=2\times10^{-3}d$）

| $d$ | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| $s^2d$（理论目标） | 0.0040 | 0.0080 | 0.0160 | 0.0320 | 0.0640 |
| 实测 $\operatorname{tr}(G)$ | 0.0039 | 0.0078 | 0.0310 | 0.0777 | 0.0960 |

$d=2,4$ 时实测几乎精确等于 $s^2d$； $d$ 增大后因等距约束无法满足（stretch 掉到 0.77）而系统性超出。

### 4.2 公式与为什么是 $1/d$ 而不是 $1/\sqrt d$

**DNI**：取

$$
\boxed{\ \sigma(d)=\sigma_0\frac{d_0}{d}=:\frac{C}{d}\ }
\tag{53}
$$

则

$$
\mathbb E\lVert\Delta q\rVert_M^2=4\rho\sigma(d)d=4\rho\sigma_0d_0=4\rho C,
$$

**不随 $d$ 变化**。不改网络结构、不需要额外数据、单步计算开销不变（但 $\lambda$ 需要在新尺度下重新标定一次）。

**为什么是 $1/d$**：这是一个**量纲约定**问题，必须显式声明。

- 本仓库实现里 $\sigma$ **线性进入平方距离**： $\lVert\Delta q\rVert_M/\lVert\Delta z\rVert=\sqrt{2\rho\sigma}$，故 $\mathbb E\lVert\Delta q\rVert_M^2\propto\sigma d$，要消去 $d$ 必须 $\sigma\propto 1/d$。
- 若采用**长度尺度约定**（原论文的写法 $\lVert\Delta q\rVert_M\approx\sigma\lVert\Delta z\rVert$），则 $\mathbb E\lVert\Delta q\rVert_M^2\propto\sigma^2d$，应取 $\sigma\propto1/\sqrt d$。

两者相差一个平方根，不声明会让读者认为指数写错了。换算关系为 $\sigma_{\rm ours}=\sigma_{\rm sharp}^2/(2\rho)$。

**$C$ 是唯一真正起作用的量**。在 $\alpha=1$ 时 $\sigma(d)=\sigma_0d_0/d=C/d$， $\sigma_0$ 与 $d_0$ 只有乘积 $C$ 有意义。因此必须把两件事分开：

| 实验 | 做法 | 实际改变了什么 | 用途 |
|---|---|---|---|
| **整体尺度 $C$ 的敏感性** | 固定 $\sigma_0$，扫 $d_0$ | 目标形变尺度 $4\rho C$ | 与 $\sigma$ 扫描等价，衡量"目标尺度多大合适" |
| **参数化一致性检查** | 固定 $C=\sigma_0d_0$，同时改 $\sigma_0$ 与 $d_0$ | 什么都不改变 | 验证实现没有把 $d_0$ 当成独立自由度（应逐位相同） |

第二项是**平凡的**（同一个 $\sigma$ 必然给出同一次训练），只能作为实现正确性的回归测试。**不应把两者混称为" $d_0$ 敏感性"**。

### 4.3 与 $\lambda(d)$ 对照的区别

审稿人最可能问：DNI 的秩改善能否只靠让 $\lambda$ 随 $d$ 变化复现？对照设置：固定 $\sigma=\sigma_0$，令 $\lambda(d)=\lambda_0\cdot d/d_0$。理论预测（两者 $\chi_i=s^2k_i/\lambda_{\rm eff}\propto k_i/d$ 相同）：

| | 归一化谱 $p_i=g_i/\sum g$ | 有效秩 | 绝对尺度 $g$ | 势能 | 下游误差 |
|---|---|---|---|---|---|
| DNI（ $\sigma\propto1/d$） | 相同 | 相同 | $\propto1/d$（流形随 $d$ 缩小） | 更低 | 待测 |
| $\lambda$ 对照（ $\lambda\propto d$） | 相同 | 相同 | 不随 $d$ 变 | 更高 | 待测 |

**若实测谱形相近但物理尺度与任务误差不同，就清楚地把"维持谱形"和"固定目标形变尺度"分开。** 这是判断 DNI 价值的关键对照，实测见第 8.5 节。

### 4.4 连续旋钮： $\alpha$ 与 $C$

把 DNI 写成更一般的形式

$$
\sigma(d)=\sigma_0\left(\frac{d_0}{d}\right)^{\alpha},
\tag{54}
$$

则 $\alpha=0$ 是原始设置、 $\alpha=1$ 是 DNI、 $\alpha>1$ 进一步压缩流形。实测（第 8.3 节）显示**权衡是连续的，不存在单一最优 $\alpha$**，且最优方向**依赖系统**。

---

## 5. 实现总览

### 5.1 目录与数据流

```
src/romkin/
  config.py            全局精度（ROMKIN_X64=1 打开双精度）
  physics/             mesh / fem / cloth / analytic / base
  learning/            decoder / losses / schedule / paas / trainer
  simulation/          lbfgs(+newton) / integrator / modal
  evaluation/          metrics
  ui/studio.py         Polyscope 交互界面
scripts/               20 个脚本（训练 / 评测 / 理论 / 汇总 / 界面）
runs/                  全部实验产物（每个 run 一个目录）
results/               自动生成的汇总表
figures/               图与界面截图
report/                3 页 LaTeX 报告
docs/                  过程文档（12 个文件，约 6800 行）
reference_upstream/    官方仓库（只读参考，不随提交打包）
```

**数据流**（一次完整实验）：

```
physics.*  ──►  system 对象（n_free / mass_free / potential_energy）
                    │
learning.decoder ──►  f_θ(z) = base + ρ·MLP(z)
                    │
learning.losses  ──►  batch_loss  ──►  learning.trainer.train  ──►  runs/<space>/<run>/{train.csv, model.npz, config.json}
                    │
simulation.*    ──►  全阶 / 降阶 proximal 积分器、线性模态基线
                    │
evaluation.metrics ──► scripts/evaluate.py ──►  <run>/eval.json
                    │
scripts/final_tables.py ──►  results/*.md  +  figures/*.png
```

### 5.2 `src/romkin/physics/`

| 文件 | 关键对象 | 职责 |
|---|---|---|
| `base.py` | `class System` | 抽象基类。持有 `init_state`、`fixed_mask`、`mass_full/mass_free`、`n_full/n_free`、`free_idx/fixed_idx`、`fixed_val`；提供 `to_full(q)`（把自由 DOF 填回完整向量并回填 Dirichlet 值）、`potential_energy(q, ext_force)`、`kinetic_energy`、`inertial_energy`（ $\tfrac12\Delta q^\top M\Delta q$，等距损失就建在它上面）、`inversion_rate`、`positions`、`rest_positions` |
| `mesh.py` | `grid_2d`、`grid_3d`、`tet_signed_volumes`、`fix_tet_orientation`、`tet_boundary_faces`、`interior_edges`、`triangle_areas` | 全程序化生成网格，**不使用任何外部网格文件**。3D 用 Kuhn 剖分（每个六面体 6 个四面体，同一主对角线保证协调） |
| `fem.py` | `neohookean_psi`、`rest_alpha`、`class FEMSystem`、`bistable_bar`、`cantilever_beam` | 2D 三角形 / 3D 四面体 + 稳定 neo-Hookean；集总质量；重力与外力项 |
| `cloth.py` | `class ClothSystem`、`cloth_ball` | StVK 膜 + 离散壳弯曲 + 顶点罚函数接触 + 两条有界性约束 |
| `analytic.py` | `class QuadraticSystem`、`SPECTRA`、`spectrum_system` | $E=\tfrac12q^\top Kq$（ $K$ 对角），Hessian 处处为 $K$；三个预设刚度谱 |

### 5.3 `src/romkin/learning/`

| 文件 | 关键函数/类 | 职责 |
|---|---|---|
| `decoder.py` | `init_decoder(key, latent_dim, n_out, base, width=128, n_layers=5)`、`decode(params, z, rho)`、`decode_batch` | $f_\theta(z)=\text{base}+\rho\cdot\text{MLP}(z)$。`n_layers` 个线性层，除最后一层外都加 ELU；权重与偏置都从 $U(-1/\sqrt{\text{in}},1/\sqrt{\text{in}})$ 初始化（对齐 equinox 的默认）。**`n_layers=1` 时不施加 ELU，decoder 是精确仿射映射**——这是 E4 线性 decoder 的实现方式 |
| `losses.py` | `batch_loss(params, z_batch, rho, sigma, lam, system, ext_force, beta=0.0, n_local=0)`、`local_metric_loss`、`local_metric_spectrum` | 训练目标。返回 `(loss, stats)`，`stats` 含 `energy`、`energy_p95`、`expand`、`stretch_median`、`log_ratio_mean`、`inversion`。`_EPS = 1e-8` 同时加在两个对数的自变量里（保证对角项精确为 0） |
| `schedule.py` | `LinearSchedule`、`AdaptiveSchedule`、`make_schedule(name, **kw)` | $\rho$ 的调度：`linear`（论文的 $\rho=\text{step}/\text{total}$）、`fixed`（前 `refine_frac` 段线性升到 1，之后恒为 1）、`adaptive`（反馈控制器：stretch 与翻转率达标才前进，另有 floor 保证在 `refine_frac` 处到达 1） |
| `paas.py` | `quantile_normalize`、`compute_pool_state`、`draw_batch`、`eta_schedule`、`default_paas_config`、`make_pool_updater` | 物理感知自适应采样，见第 7.1 节 |
| `trainer.py` | `make_optimizer`、`flatten_params`/`unflatten_params`、`save_params`/`load_params`、`train(system, cfg, out_dir, log_every, verbose, base)` | 训练主循环，见第 7.1 节 |

### 5.4 `src/romkin/simulation/`

| 文件 | 关键函数 | 职责 |
|---|---|---|
| `lbfgs.py` | `lbfgs(fun, x0, maxiter=200, m=10, c1=1e-4, maxls=25, gtol=1e-6, ftol=1e-9)`、`newton_minimize(...)` | 自研 L-BFGS（两循环递归 + Armijo 回溯线搜索），写成可被 `jax.jit` 追踪的 `lax.while_loop`。官方实现依赖的 `jax.scipy.optimize.minimize(method='l-bfgs-experimental-do-not-rely-on-this')` 在当前 JAX 已不存在。`newton_minimize` 是给 $d\le64$ 的降阶问题用的修正牛顿（特征值截断保证下降方向）。返回 `(x, f, g, status, it)`，status 0=迭代上限 / 1=收敛 / 2=线搜索失败 |
| `integrator.py` | `make_stepper(system, decode, h=0.05, maxiter=200, m=10, solver='lbfgs')`、`rollout`、`settle`、`identity_decode` | proximal（变分）隐式欧拉： $z_{t+1}=\arg\min_z \tfrac12\lVert\text{decode}(z)-q_{\rm inertial}\rVert_M^2+h^2E_{\rm pot}(\text{decode}(z))$， $q_{\rm inertial}=2q_t-q_{t-1}$。`decode=identity` 即全阶模拟；用学到的 decoder 或线性模态基即降阶模拟。两状态位置形式，不存速度 |
| `modal.py` | `relax`、`hessian`、`modal_basis`、`make_linear_decode` | 线性模态基线：`relax` 用 L-BFGS 最小化势能；`hessian` 用 Hessian-vector product 拼稠密 Hessian；`modal_basis` 解 $H\phi=\mu M\phi$ 取最低 $d$ 个；`make_linear_decode` 给出 $q_{\rm eq}+\Phi z$ |

### 5.5 `src/romkin/evaluation/`

`metrics.py` 提供：

| 函数 | 返回 | 说明 |
|---|---|---|
| `sample_latents(n, d, seed=2027)` | 隐样本 | 标准高斯 |
| `energy_stats` | `energy_mean/median/p95`、`inversion` | 在 $n$ 个隐样本上 |
| `stretch_stats` | `stretch_median/p05/p95` | **与训练期定义差一个 $\sqrt2$**，见第 7.3 节 |
| `metric_matrices` / `metric_spectrum` | `spectrum`、`effective_rank`、`effective_rank_pointwise_std`、`effective_rank_of_mean`、`effective_rank_norm`、`metric_trace`、`metric_min_eig`、`metric_cond`、`mean_metric_spectrum` | $G(z)=J^\top MJ$ 的谱与两种有效秩 |
| `projection_error(params, system, refs, rho=1.0, n_init=8, seed=0, maxiter=200)` | `proj_abs`、`proj_rel`、`proj_rel_p95` | 拟合参考态的相对质量加权误差 |
| `origin_spectrum` | `origin_eig_gram`、`origin_eig_metric` | Neural Modes 的 mode-collapse 检验（在隐空间原点处） |
| `modal_overlap(params, system, q_eq, n_modes=8, rho=1.0, n_z=32, seed=2027)` | `modal_cos`、`modal_capture`、`modal_capture_min`、`modal_active_dirs`、`modal_eigs` | 切空间与低频物理模态的主夹角余弦；只对数值活跃的隐方向做正交归一（阈值 $10^{-6}\lambda_{\max}$），死方向置零而不是除以特征值 |
| `trajectory_error(qs_a, qs_b, system)` | `traj_mass_rms`、`traj_pos_rms` | 两条轨迹的质量加权 RMS 差 |

### 5.6 `src/romkin/ui/studio.py`

Polyscope 交互界面。slot 0 是全阶参考，每个学到的模型一个 slot（各自的 decoder、隐状态、降阶积分器），可加一个线性模态 slot。界面文字**故意用英文**（Polyscope 的 ImGui 字体图集没有 CJK 字形，Python 绑定里加字体会 `std::bad_cast`）。

主要结构：`class ReducedModel`（单个模型的 decoder / 隐状态 / 降阶积分器，含 `short` 短标签）、`class Studio`（`reset_all`、`compute_branches`、`compute_spectrum`、`_update_energy_map`、`_layout`、`_frame_camera`、`_project`、`_overlay`、`_callback`、`_spectrum_panel`、`_refresh_scene`）。

**画面布局**（窗口固定 1680×960）：

- 顶部横幅 + 每个 slot 上方的标签块（名称与实时势能）+ 底部应变色条，都画在
  `psim.GetBackgroundDrawList()` 上，因此位于场景之上、面板之下；
- 右侧 `SUBSPACE STUDIO` 面板：slot 列表与势能、活动模型、隐坐标滑条（`CollapsingHeader`，
  $d>8$ 时默认折叠）、运行/单步/重置/截图、外力与鼠标抓取、显示开关、势能曲线；
- 左下 `METRIC SPECTRUM` 面板：物理刚度谱 / 理论预测谱 / 实测度量谱三张直方图，
  以及双稳态杆的屈曲支投影按钮。

**三个容易踩的坑**（都已在代码里处理）：

1. Polyscope 把窗口布局存进项目根目录的 `imgui.ini`，因此 `ImGuiCond_FirstUseEver`
   在第二次运行后失效、面板会塌成空窗口。代码在前 8 帧用 `ImGuiCond_Always` 强制布局，
   之后不再调用 `SetNextWindow*`，把窗口交还给用户。
2. `_layout()` 返回的 `map_box` 是能量图的**中心**而非左下角（网格坐标是
   `map_lo ± size/2`）。早先把 `map_lo` 当左下角用，导致取景框与标注都偏了半个图宽。
3. `_frame_camera()` 会把场景向左平移并略微拉远，否则最后一个 slot 会滑到右侧面板底下。

`scripts/studio.py` 的 `--selftest N` 不开窗口跑 N 帧（无显示时 Polyscope 无法初始化，
需要 `DISPLAY`）；`--shot PATH --warmup N` 会跑真实渲染循环、N 步后停下并打印 `READY`，
配合外部抓屏得到带 UI 的截图。

### 5.7 `scripts/` 逐个脚本

| 脚本 | 作用 | 典型用法 |
|---|---|---|
| `train.py` | 训练单个模型 | `train.py --system bistable --out runs/x --latent-dim 8 --iters 1000000` |
| `sweep.py` | 多 GPU 实验调度器（每卡一进程，无 DDP） | `sweep.py --space rank_d --gpus 1,2,3,4,5` |
| `evaluate.py` | 单个模型的完整评测 | `evaluate.py --model runs/rank_d/xxx --n-ref 16 --n-steps 40 --n-modes 8 --maxiter 120` |
| `eval_all.py` | 批量评测（多 GPU 并行，默认跳过已有 `eval.json`，`--force` 重跑） | `eval_all.py --runs runs --pattern "rank_d/*/model.npz" --gpus 1,2,3,4,5` |
| `aggregate.py` | 早期汇总（pandas + 柱状图/曲线/权衡图），按 method 分组 | `aggregate.py --runs runs/formal --out figures` |
| `final_tables.py` | **最终汇总表与 Pareto 曲线**，生成 `results/*.md` 与 `figures/{pareto_C,alpha_ablation}.png` | `final_tables.py`（在项目根目录运行） |
| `benchmark.py` | 全阶 vs 降阶的公平计时基准 | `benchmark.py --n-steps 60 --settle 40 --maxiter 150 --models ... --out runs/benchmark.json` |
| `make_modal_baseline.py` | 把线性模态基线存成"普通模型"（`n_layers=1`，`W=Φ`、`base=q_eq`），使评测流水线可以一视同仁 | `make_modal_baseline.py --systems bistable,cantilever --dims 4,8,16,32` |
| `check_bistable_branches.py` | 两个屈曲平衡态的投影误差（可达范围的直接度量） | `check_bistable_branches.py --models runs/rank_d/bistable_* --out runs/bistable_branches_all.json` |
| `e4_analytic_spectrum.py` | E4：解析刚度谱训练 + 等尺度闭式预测（`predict()`） | `e4_analytic_spectrum.py --out runs/e4 --shard 0/6 --sigmas 0.001,0.01,0.1,1.0,10.0 --dims 8 --layers 1,5 --lams 0.5,8.0 --iters 60000` |
| `e4_full_spectrum.py` | 完整谱变分模型（对 $\boldsymbol g\ge0$ 直接优化）+ 与 E4 实测对比 | `e4_full_spectrum.py --compare runs/e4 --out runs/theory` |
| `e4_postprocess.py` | 给 E4 JSON 补上主夹角余弦、数值秩与修正后的闭式尺度 | `e4_postprocess.py` |
| `e1_theory_prediction.py` | 用完整谱模型**无拟合**预测 E1 的有效秩曲线 | `e1_theory_prediction.py --out runs/e1_theory` |
| `verify_theory.py` | 谱理论的六条数值验证（A1–A6） | `verify_theory.py --out runs/theory` |
| `verify_physics.py` | 能量梯度 / Hessian 的有限差分校验（需 `ROMKIN_X64=1`） | `ROMKIN_X64=1 verify_physics.py` |
| `verify_analytic.py` | Prop 3.1 退化、训练恢复模态、pull-back 度量判别满秩/退化 | `ROMKIN_X64=1 verify_analytic.py` |
| `plot_e1_e9.py` / `plot_e4.py` / `plot_spectrum.py` | 三张核心图 | `plot_e1_e9.py figures` |
| `profile_step.py` | 单步剖析（decoder / 能量 / 梯度 / Jacobian / 全阶与降阶单步） | `profile_step.py --model runs/...` |
| `studio.py` | 启动交互界面 | `studio.py --system bistable --models runs/... runs/...` |
| `fetch_wheels.py` | 在快网机器上下载全部 wheel，供离线安装 | `python3 fetch_wheels.py wheels` |

**`sweep.py` 的实验空间**（`SPACES` 字典）：

| 空间 | 内容 | 是否已跑 |
|---|---|---|
| `pilot` | 2 系统 × 6 方法 × $d\in\{8,16\}$ × 2 种子 × 100k 步 | **只跑了 6/48**（中途中止） |
| `formal` | 2 系统 × 6 方法 × $d\in\{4,8,16\}$ × 5 种子 × 1M 步 | **未跑** |
| `highdim` | 悬臂梁 × 3 方法 × $d\in\{2..32\}$ × 3 种子 | **未跑** |
| `rank_d` | 2 系统 × `fixed` × $d\in\{2,4,8,16,32\}$ × 3 种子 × 1M 步 | ✅ 30 组（E1） |
| `paas_ablation` | 悬臂梁 PAAS × $\eta\in\{0,0.125,0.25,0.5\}$ | **未跑** |
| `cloth` | 布料 × {fixed, paas} × $d\in\{3,8\}$ × 2 种子 × 1M 步，`cloth_n=33`，`settle=200` | ✅ 8 组 |
| `lambda` | 2 系统 × $d=8$ × $\lambda\in\{0.125,0.5,2,8,32\}$ × 3 种子 | ✅ 30 组（E2） |
| `sigma` | 2 系统 × $d=8$ × `sigma_mult`$\in\{0.1,1,10,100\}$ × 3 种子 | ✅ 24 组（E3） |
| `length` | 双稳态 $d=8$ × 200k/500k/1M/2M 步 × 3 种子 | ✅ 12 组（E7） |
| `capacity` | 双稳态 $d=8$ × 宽度 64/128/256 × 3 种子 | ✅ 9 组（E7） |
| `probe` / `method200k` | 临时探测 | 部分 |

另有 4 个显式任务文件：`runs/jobs_e9.json`（DNI，24 组）、`runs/jobs_alpha.json`（ $\alpha$ 消融，36 组）、`runs/jobs_lamdnorm.json`（ $\lambda(d)$ 对照，18 组）、`runs/jobs_Csens.json`（ $C$ 敏感性，9 组）、`runs/jobs_collapse.json`（ $\sigma/\lambda$ 恒定，15 组）。

`to_cli()` 的 method→schedule 映射：`original→linear`、`fixed→fixed`、`fae→adaptive`、`paas→fixed+paas`、`combined→adaptive+paas`、`paas_shuffle→fixed+paas+--paas-shuffle`。

### 5.8 "要改某个功能该动哪个文件"

| 想改的东西 | 动哪里 |
|---|---|
| 换一个物理系统 / 材料 / 网格 | `src/romkin/physics/`（新系统继承 `System` 并实现 `energy_full`、`positions`、`rest_positions`、`inversion_rate`）；在 `scripts/train.py` 的 `SYSTEMS` 与 `DEFAULTS` 里注册 |
| 改损失（等距项形式、 $\epsilon$、归一化方式） | `src/romkin/learning/losses.py::batch_loss`（同时检查 `scripts/evaluate.py` 与 `evaluation/metrics.py::stretch_stats` 的口径是否要跟着改） |
| 改 decoder 结构 / 初始化 | `src/romkin/learning/decoder.py` |
| 改 $\rho$ 调度 | `src/romkin/learning/schedule.py`（`make_schedule` 是唯一入口） |
| 改采样策略（PAAS 指标、池大小、 $\eta$ 调度） | `src/romkin/learning/paas.py`；命令行参数在 `scripts/train.py` 的 `--paas-*` |
| 改优化器 / 学习率调度 / 训练循环 / 日志字段 | `src/romkin/learning/trainer.py` |
| 改积分器或求解器 | `src/romkin/simulation/integrator.py`、`src/romkin/simulation/lbfgs.py` |
| 改评测指标 | `src/romkin/evaluation/metrics.py`；在 `scripts/evaluate.py::main()` 里接入 |
| 改投影误差的参考态生成 | `scripts/evaluate.py::full_order_reference` |
| 改等尺度理论预测 | `scripts/e4_analytic_spectrum.py::predict` |
| 改完整谱模型 | `scripts/e4_full_spectrum.py`（`solve_full_spectrum`、`equal_scale`、`spectrum_stats`） |
| 加一个新的扫描实验 | 在 `scripts/sweep.py::SPACES` 里加一项，或写一个 `runs/jobs_xxx.json` 用 `--jobs-file` |
| 改汇总表 | `scripts/final_tables.py`（注意它从 run 目录名里用正则恢复 `sigma_dnorm` / `sigma_dnorm_alpha`） |
| 改交互界面 | `src/romkin/ui/studio.py`、`scripts/studio.py` |
| 改数值精度 | 环境变量 `ROMKIN_X64=1`（`src/romkin/config.py`） |

---

## 6. 物理实现

### 6.1 2D / 3D 稳定 neo-Hookean FEM

能量密度（Smith et al. 2018 的稳定 neo-Hookean，按维度 $d$ 写）：

$$
\psi(F)=\frac{\mu}{2}\big(I_C-d\big)+\frac{\lambda}{2}(J-\alpha)^2-\frac{\mu}{2}\log(I_C+1),
\qquad I_C=\operatorname{tr}(F^\top F),\quad J=\det F .
$$

体项对 $J$ 是二次的，因此**单元翻转（ $J\le0$）时能量仍然有限**——这正是它能作为"随机采样构型上的训练目标"的原因。

$\alpha$ 由"静止构型 $F=I$ 是精确临界点"这一条件解出：

$$
\alpha=1+\frac{\mu d}{(d+1)\lambda}.
$$

> 注意：文献里常写的 3D 常数 $\alpha=1+\mu/\lambda$ 在 $F=I$ 处留下残余应力；按维度 $d$ 解驻点条件才得到上式（`fem.py::rest_alpha`）。

`FEMSystem` 的实现要点：

- 预计算每个单元的静止 Jacobian 逆 `Bm = inv(Dm)`（`Dm` 的第 $k$ 列是 $X_{k+1}-X_0$），单元测度 $A=|\det D_m|/d!$；
- 变形梯度 $F=D_sB_m$， $D_s$ 的列是当前构型的边；
- 总能量 $E=\sum_e A_e\big(\psi(F_e)-\psi(I)\big)-\boldsymbol g^\top\boldsymbol x-\boldsymbol f_{\rm ext}^\top\boldsymbol x$（减去 $\psi(I)$ 使静止构型能量为 0；重力项 $\boldsymbol g$ 已乘质量）；
- **集总质量**：每个单元把 $\rho A_e$ 平分到它的 $d+1$ 个顶点，每顶点一个标量，再按坐标分量重复；
- 固定 DOF 从状态向量里**移除**（`System.to_full` 回填），因此 decoder 只产生自由 DOF，边界条件自动精确满足。

两个具体系统：

| 系统 | 构造函数 | 网格 | 自由 DOF | 材料 | 重力 |
|---|---|---|---|---|---|
| 双稳态杆 | `bistable_bar(nx=85, ny=5, length=1.0, height=0.12, compress=0.8, Y=1e3, nu=0.45, density=10.0)` | 2D 三角形，425 顶点 / 672 三角形 | **830** | neo-Hookean | 无 |
| 悬臂梁 | `cantilever_beam(nx=31, ny=4, nz=4, lx=1.0, ly=0.1, lz=0.1, Y=5e3, nu=0.4, density=30.0, gravity=(0,-0.98,0))` | 3D 四面体（Kuhn），496 顶点 / 1620 四面体 | **1440** | neo-Hookean | 有 |

双稳态杆：两端（ $x=0$ 与 $x=L$）整列钉住，初始构型在 $x$ 方向压缩到 0.8 倍。直的压缩构型是**不稳定平衡**，杆向上或向下屈曲得到两个稳定态。

> **与官方实现的差异（必须知道）**：官方 `bistable` 是 431 点 / 738 三角形 / dim 830，本项目是 425 点 / 672 三角形 / dim 830——自由度相同但网格不同。官方 `load3d`（dim 1017，用 StVK）与 `heterobeam`（dim 1500）都与本项目的悬臂梁（dim 1440，neo-Hookean）不同。

### 6.2 布料 + 小球

`cloth_ball(n=25, size=1.0, mu=1e2, lam=1e2, k_bend=1e-1, density=1.0, ball_radius=0.15, ball_mass=0.5, gravity=(0,-9.8,0), contact_weight=1e3, side_weight=1e4, wall_weight=1e4)`

- 方形布在 $xz$ 平面，四角钉住；**球心是状态向量的一部分**（所以学到的子空间同时编码布形状与球位置，对应论文 Fig.1）。
- **StVK 膜**：2D 参数化由 `param=V2`（平面网格坐标）给出， $C=F_m^\top F_m$， $S=\tfrac12(C-I)$， $\psi=\mu\lVert S\rVert_F^2+\tfrac{\lambda}{2}(\operatorname{tr}S)^2$。
- **离散壳弯曲**：每条内部边一个二面角 $\theta$（`interior_edges` 给出邻接）， $e_{\rm bend}=\sum k_{\rm bend}(\theta-\theta_0)^2\lVert e\rVert^2/(A_1+A_2)$。
- **球接触（顶点罚函数）**： $e_{\rm contact}=w_c\sum_v\min(\lVert x_v-c\rVert-R,0)^2$。这是**顶点**罚函数，不保证严格无穿透，也不处理布料自碰撞。
- 重力： $-(\boldsymbol g\cdot\boldsymbol x)$ 对布顶点与球同时作用（已乘质量）。

实验用 `n=33`（1089 顶点），**自由 DOF = 3258**（3270 个总 DOF 减去 4 个钉住角点的 12 个 DOF）。

### 6.3 为什么加了那两条约束

**问题**：自由小球使势能**无下界**。重力项是 $-m_{\rm ball}\boldsymbol g\cdot c=+4.9\,c_y$（ $m=0.5$、 $g_y=-9.8$），球一旦穿过布继续下落， $c_y\to-\infty$ 时 $E\to-\infty$。实测训练在 $\rho\approx0.1$– $0.2$ 时发散（早期 `runs/cloth/*/train.csv`：step 84k 时 $E=0.14$、stretch 1.005；step 167k 时 $E=-1.3\times10^4$、stretch 8.8）。

**第一次修正（仅全局双侧约束）仍有两个漏洞**：球可以从布边缘滚走并无限漂移（实测球心 $x=+8.08$）；离开布后约束会让它悬在布的平均高度。

**最终方案**（`cloth.py::energy_full`）：

1. **局部单侧约束**：令 $d_{xz}^2=(x_v-c_x)^2+(z_v-c_z)^2$、 $w=\operatorname{softmax}(-d_{xz}^2/0.01)$、 $y_{\rm cloth}=\sum_v w_v y_v$、 $\text{near}=\exp(-\min_v d_{xz}^2/(2R^2))$，

   $$
   e_{\rm side}=w_s\cdot\max\big(0,\ y_{\rm cloth}-c_y+0.02\big)^2\cdot \text{near}.
   $$

   球不能穿过布（`softmax` 加权的局部布高），但**离开布后约束自动失效**（`near` 趋于 0）。

2. **软墙**： $h=\text{size}/2-R$，

   $$
   e_{\rm wall}=w_w\Big(\max(0,|c_x|-h)^2+\max(0,|c_z|-h)^2\Big),
   $$

   球留在布的范围内。

**审计结果**（21×21 网格，从四个初始位置出发各跑 120 步；数据见 `docs/findings.md` §21，**未在 `runs/` 落盘**）：

| 初始位置 | 球心 | 穿透深度 | 翻转率 | 势能 |
|---|---|---|---|---|
| 中心 | (+0.020, −0.143, +0.020) | 0.0008 | 0.000 | −1.5616 |
| 靠近边缘 | (+0.002, −0.145, −0.026) | 0.0013 | 0.000 | −1.5597 |
| 布边缘 | (−0.042, −0.144, −0.015) | 0.0016 | 0.000 | −1.5580 |
| 布外 | (+0.047, −0.144, +0.026) | 0.0013 | 0.000 | −1.5554 |

球始终停在布上、穿透 $<0.002$、无翻转单元、势能有界。

**与原论文的差异（必须在报告中说明）**：原论文的布料模型无法从官方代码获得（`contact_energy` 是占位符），本项目的实现是 StVK 膜 + 离散壳弯曲 + 顶点罚函数接触 + 上述两条约束。

### 6.4 解析二次系统

`QuadraticSystem(k_diag, mass)`： $E(q)=\tfrac12\sum_i k_iq_i^2-\boldsymbol f^\top\boldsymbol q$， $M=I$，无固定项。最小点在 $q=0$，Hessian 处处为 $K$，因此"最优线性子空间"有闭式解（Prop 3.1）： $(M,K)$ 的 $d$ 个最低广义特征向量，按 $A^\top MA=s^2I$ 定标。

E4 用的三个刚度谱（`analytic.py::SPECTRA`，都是 8 维）：

| 名称 | 谱 | 用途 |
|---|---|---|
| `uniform` | $(1,\dots,1)$ | 定理 2 的检验：应恒为满秩 |
| `three_soft` | $(1,1,1,100,100,100,100,100)$ | 等尺度近似应当成立：应精确收敛到 3 |
| `geometric` | $2^{0..7}=(1,2,4,8,16,32,64,128)$ | 连续谱：等尺度近似失效，检验完整谱模型 |

`scripts/train.py` 里另有一个 6 维 `quadratic` 系统（ $k=(1,2,3,10,20,100)$），只用于 `verify_analytic.py`。

---

## 7. 训练与评测

### 7.1 训练循环

`trainer.train(system, cfg, out_dir, log_every=20, verbose=True, base=None)`：

1. 初始化 decoder：`base` 默认为 `system.init_state[system.free_idx]`（种子构型），**`base` 是可训练参数**（跟随官方代码，见第 10 节约定 3）。
2. 优化器：`optax.adam(optax.exponential_decay(lr, transition_steps=decay_every, decay_rate=decay_frac, staircase=True))`，默认 `lr=1e-4`、`decay_every=250000`、`decay_frac=0.5`（即每 250k 步学习率减半）。
3. 把 `n_iters` 切成 `n_blocks = n_iters // block_size` 个 block；每个 block 是一次 `jax.jit` + `jax.lax.scan`，内部跑 `block_size` 步 Adam。
4. 每个 block 结束后：跑一次 `validate`（`val_size=64` 个固定隐样本，种子 `eval_seed=2027`）与一次 `rank_stats`（`rank_size=16` 个样本），把 `loss / energy / stretch_median / eff_rank / metric_trace / inversion` 等写进 `train.csv` 的一行。
5. 训练结束写 `model.npz`（权重）、`model.json` 与 `config.json`（配置 + `final` 指标 + `train_seconds`）。

**采样器**：`sampling="uniform"` 时每步从 $\mathcal N(0,I_d)$ 采 $B$ 个样本；`sampling="paas"` 时用 `draw_batch` 采 $B-n_{\rm hard}$ 个新样本 + $n_{\rm hard}$ 个池样本。

**PAAS**（`paas.py`，只实现了"有偏"变体）：

- 候选池 `pool_size=512` 个 $\mathcal N(0,I_d)$ 样本，每 `update_every=500` 步刷新；
- 三个物理指标（各自做分位数截断归一化到 $[0,1]$，权重各 $1/3$）：

  $$
  D(z)=\mathbb E_u\Big[\log^2\frac{\lVert f(z+hu)-f(z)\rVert_M}{s(\rho)h}\Big],\quad
  P(z)=E_{\rm pot}(f(z)),\quad
  C(z)=1-\frac{r_{\rm eff}(G(z))}{d};
  $$

- 综合分数标准化后 $\pi\propto\exp(S/\tau)$（`tau=1.0`），并截断 $\pi\le \pi_{\max}=10/\text{pool\_size}$；
- 丢弃 $\lVert z\rVert^2>r^2_{\max}=\chi^2_{0.999}(d)$ 的远尾样本与翻转率超标的样本；
- 混合比例 $\eta$ 由 `eta_schedule` 控制：前 `warmup_frac=0.05` 升到 `eta=0.25`，最后 `polish_frac=0.15` 降回 0； $n_{\rm hard}=\operatorname{round}(\eta B)$；
- `--paas-shuffle` 是对照：同样的混合与熵，但把分数随机打乱（分数不携带信息）。

`docs/paas_math.md` 论证了：局部等距不蕴含仿射（有显式反例）、"加入局部度量正则会把模型锁回线性子空间"不成立、以及为什么只实现有偏变体（原子 $p_{\rm hard}$ 支持在候选池上时，重要性权重 $p_0/p_{\rm train}$ 在池样本上恰为 0）。

### 7.2 评测指标定义

| 指标 | 定义 | 实现 |
|---|---|---|
| **有效秩** | $r_{\rm eff}=\exp(-\sum_i p_i\log p_i)$， $p_i=\mu_i/\sum_j\mu_j$， $\mu_i$ 是 $G(z)=J(z)^\top MJ(z)$ 的特征值（先截断到 $\ge0$） | 训练期 `trainer.rank_stats`（16 样本逐点平均）；评测期 `metrics.metric_spectrum`（256 样本逐点平均 `effective_rank`，以及平均度量矩阵的 `effective_rank_of_mean`） |
| **模态重合度** | 物理模态 $\Phi$（ $(M,H)$ 在平衡点的最低 `n_modes` 个广义特征向量）与 decoder 切空间的主夹角余弦；`modal_capture` $=\frac1{n_{\rm active}}\sum_j\cos^2\theta_j$ | `metrics.modal_overlap` |
| **投影误差** | 对全阶仿真器产生的参考态 $q_{\rm ref}$，求 $\min_z \tfrac12\lVert f(z)-q_{\rm ref}\rVert_M^2$（多初值 L-BFGS），相对误差 $=\lVert f(z^\star)-q_{\rm ref}\rVert_M/\lVert q_{\rm ref}-q_{\rm rest}\rVert_M$ | `metrics.projection_error` + `evaluate.py` 里的逐态循环 |
| **轨迹误差** | 同一外力序列下全阶与降阶轨迹的质量加权 RMS 差 | `metrics.trajectory_error`；由 `evaluate.py::dynamics` 或 `benchmark.py` 驱动 |
| **stretch** | $\lVert\Delta q\rVert_M/(\sqrt{2\rho\sigma}\lVert\Delta z\rVert)$ 的中位数，目标 1 | 训练期 `losses.batch_loss`；评测期 `metrics.stretch_stats`（**口径不同**，见下） |
| **平均势能** | 像集上势能的均值 | 训练期 64 样本 / 评测期 256 样本 |

**参考态的生成**（`evaluate.py::full_order_reference`）：先在零外力下跑 40 步让系统到达重力平衡（否则采样到的状态离种子构型只有一丝，相对投影误差没有意义），然后每步在 8 个随机自由 DOF 上施加幅度为 `force_scale` $\times$ `median|grad|` 的随机外力，取 `n_ref` 个状态。**这些参考态只用于评测，从不参与训练**，因此 data-free 设定得以保持。

### 7.3 评测指标的坑（接手必读）

1. **投影误差必须看中位数，而且均值与中位数来自两套不同的拟合**。`metrics.projection_error` 默认 `n_init=8, maxiter=200`；`evaluate.py` 里另外写的逐态循环用 `n_init=16, maxiter=300`（并且每个参考态用独立的随机种子）。因此 `proj_rel`（均值）与 `proj_rel_median` **不是同一个量**。实测证据：`runs/capacity/bistable_fixed_d8_s11_iters1000000_width128` 的 `proj_rel=0.4931`、`proj_rel_p95=1.1949`，而同一批 16 个参考态的逐态误差全部落在 $[0.017,0.031]$、中位数 0.0234。**均值比中位数大 20 倍，主要来自拟合不充分，而不是"少数够不着的参考态"**。`docs/findings.md` §28 把原因归为离群参考态，这一解释需要修正。

2. **`metrics.stretch_stats` 与训练期 `stretch_median` 差一个 $\sqrt2$**。训练期是 $\sqrt{\text{ke}/(\rho\sigma\lVert\Delta z\rVert^2)}=\lVert\Delta q\rVert_M/(s\lVert\Delta z\rVert)$；评测期是 $\sqrt{\text{ke}/\lVert\Delta z\rVert^2}/\sqrt{2\rho\sigma}=\lVert\Delta q\rVert_M/(\sqrt2\,s\lVert\Delta z\rVert)$。实测比值：双稳态 $d=2$ 的三个种子都是 1.414（= $\sqrt2$）。**`results/*.md` 的 stretch 列取自训练期，是对的；`eval.json` 里的 `stretch_*` 字段不能与表格混用。**

3. **"有效秩"有三种口径**：`effective_rank`（逐点平均）、`effective_rank_of_mean`（平均度量矩阵的有效秩）、以及严格数学秩 / 数值秩（阈值口径）。双稳态 $d=32$ 的一个模型逐点平均是 1.97，而平均度量矩阵的有效秩是 3.85——两者可以差一倍。**报告数值秩必须写明阈值**（E4 的 `runs/e4/results_*.json` 用相对阈值 $10^{-8}$，`docs/theory_verification.md` 用 $10^{-6}$，两者在 11/30 组线性配置上不同）。

4. **`metric_cond` 在最小特征值接近 0 时没有意义**（实测出现过 $6.6\times10^{28}$）。

5. **模态重合度用的"平衡点"可能是鞍点**。`evaluate.py` 与 `make_modal_baseline.py`、`e1_theory_prediction.py` 都用 `relax(system, q0+噪声)` 找平衡点；双稳态杆上得到的是 $E=2.1777$ 的构型，其最低广义特征值是**负的**（`runs/modal/*/config.json` 里 `-77.86`，`eval.json` 的 `modal_eigs` 里 `-76.37`）。两个真正的屈曲平衡态（ $E=1.4215$）要用 `check_bistable_branches.py` 的 $\pm0.02$ 推力才能得到。详见第 14 节。

6. **轨迹误差有两个协议**：`evaluate.py::dynamics` 从**未沉降**的种子构型出发；`benchmark.py` 先沉降 40 步。两者不可直接比较（双稳态 $d=32$ s11：评测 0.1743 vs 基准 0.1756）。

---

## 8. 实验结果

除非另注，所有实验为 $10^6$ 步、3 种子（11/22/33）、`fixed` 调度（`refine_frac=0.8`）、`width=128`、`n_layers=5`、`batch=32`、`lr=1e-4`（每 250k 步减半）。

### 8.1 E1：有效秩随名义维度（原始设置）

`results/e1_table.md`（ $\sigma=10^{-3}$ 双稳态 / $10^{-2}$ 悬臂梁， $\lambda=0.5$）：

| 系统 | $d$ | 有效秩 | 势能 | stretch | $\operatorname{tr}(G)$ | 投影误差(中位) | 轨迹误差 | 模态重合度 |
|---|---:|---|---|---|---|---|---|---|
| bistable | 2 | 1.99±0.00 | 1.751±0.003 | 0.985±0.000 | 0.0039±0.0000 | 0.085±0.055 | 0.179±0.000 | 0.953±0.010 |
| bistable | 4 | 3.60±0.01 | 2.544±0.007 | 0.951±0.004 | 0.0078±0.0004 | 0.042±0.008 | 0.176±0.001 | 0.911±0.003 |
| bistable | 8 | 2.84±0.09 | 3.161±0.088 | 0.946±0.017 | 0.0310±0.0039 | 0.023±0.000 | 0.168±0.001 | 0.774±0.014 |
| bistable | 16 | 2.25±0.06 | 3.833±0.037 | 0.871±0.020 | 0.0777±0.0166 | 0.050±0.004 | 0.173±0.004 | 0.796±0.006 |
| bistable | 32 | 1.99±0.06 | 4.708±0.025 | 0.774±0.007 | 0.0960±0.0216 | 0.041±0.003 | 0.172±0.005 | 0.790±0.005 |
| cantilever | 2 | 1.97±0.00 | 0.059±0.000 | 0.991±0.001 | 0.0413±0.0000 | 0.029±0.001 | 0.024±0.003 | 0.984±0.000 |
| cantilever | 4 | 3.39±0.02 | 0.737±0.017 | 0.952±0.007 | 0.0873±0.0031 | 0.054±0.001 | 0.119±0.003 | 0.896±0.011 |
| cantilever | 8 | 2.78±0.07 | 1.302±0.022 | 0.866±0.006 | 0.1879±0.0607 | 0.021±0.001 | 0.060±0.022 | 0.771±0.012 |
| cantilever | 16 | 2.43±0.04 | 2.567±0.066 | 0.734±0.006 | 0.3929±0.1089 | 0.054±0.011 | 0.169±0.043 | 0.795±0.011 |
| cantilever | 32 | 2.19±0.05 | 4.125±0.055 | 0.597±0.007 | 0.3825±0.0491 | 0.039±0.015 | 0.050±0.004 | 0.805±0.011 |

三点结论：

1. 两个独立系统呈现同一规律：有效秩在 $d=4$ 达峰后单调下降，势能与 $\operatorname{tr}(G)$ 单调上升，等距 stretch 持续恶化。
2. **投影误差中位数随 $d$ 基本不变（0.02–0.09）**，尽管有效秩从 3.60 塌到 1.92——原因是流形尺度 $\operatorname{tr}(G)$ 同时涨了 25 倍，**秩塌缩被"更大的流形"补偿了**。这改变了比较方式：不应问"谁的有效秩更高"，而应问"**在匹配的投影误差下，谁的势能更低 / 有效秩更高**"，即 Pareto 前沿。
3. 模态重合度随 $d$ 从 0.98 降到 0.80： $d$ 增大后活跃模态数增加，其中一部分超出最低的 8 个物理模态。

### 8.2 E9：DNI 使有效秩与势能随 $d$ 近似不变

`results/lam_vs_dni.md` + `runs/jobs_e9/`（ $d_0=4$， $\sigma(d)=\sigma_0\cdot4/d$）：

| 系统 | $d$ | 原始 $r_{\rm eff}$ | DNI $r_{\rm eff}$ | 原始势能 | DNI 势能 | 原始 $\operatorname{tr}(G)$ | DNI $\operatorname{tr}(G)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| bistable | 4 | 3.60 | 3.60 | 2.544 | 2.544 | 0.0078 | 0.0078 |
| bistable | 8 | 2.84 | **3.64** | 3.161 | 2.797 | 0.0310 | 0.0102 |
| bistable | 16 | 2.25 | 3.37 | 3.833 | 2.842 | 0.0777 | 0.0125 |
| bistable | 32 | 1.99 | **3.34** | 4.708 | **2.824** | 0.0960 | 0.0117 |
| cantilever | 4 | 3.39 | 3.39 | 0.737 | 0.737 | 0.0873 | 0.0872 |
| cantilever | 8 | 2.78 | 3.02 | 1.302 | 0.740 | 0.1879 | 0.1637 |
| cantilever | 16 | 2.43 | 2.73 | 2.567 | 0.784 | 0.3929 | 0.2367 |
| cantilever | 32 | 2.19 | **2.83** | 4.125 | **0.776** | 0.3825 | 0.1857 |

（ $d=4$ 时 $\sigma(4)=\sigma_0$，DNI 与原始设置是同一组超参；`jobs_e9` 与 `rank_d` 在 $d=4$ 上是两次独立训练，结果在噪声内一致。）

**归一化后有效秩从"3.60 → 1.99 塌缩"变成"3.60 → 3.34 几乎走平"，势能从"涨 1.9 倍"变成"几乎不变"。** DNI 把 $\operatorname{tr}(G)$ 钉在 $s^2d=2C=0.008$ 附近（实测 0.008–0.0125），而原始设置下它涨到 0.096。

下游指标（`results/lam_vs_dni.md`）：双稳态 $d=32$ 的投影误差中位数 0.041 → 0.031、轨迹误差 0.172 → 0.175；悬臂梁 $d=32$ 的投影误差中位数 0.039 → 0.035、轨迹误差 0.050 → 0.072。

**注意 DNI 并不能把有效秩提到 $d$**：归一化后它稳定在 $\sim3.3$（双稳态），这部分是**物理谱选择**造成的低秩，与维度尺度效应无关。两个机制不互相排斥。

### 8.3 $\alpha$ 消融

`results/alpha_table.md`（ $\sigma(d)=\sigma_0(d_0/d)^\alpha$， $d_0=4$； $\alpha=0$ 为原始设置）。摘录 $d=32$：

| 系统 | $\alpha$ | 有效秩 | 势能 | stretch | 投影误差(中位) | 上支误差 |
|---|---:|---|---|---|---|---|
| bistable | 0.0 | 1.99±0.06 | 4.708±0.025 | 0.774±0.007 | 0.041±0.003 | 0.022±0.004 |
| bistable | 0.5 | 2.51±0.05 | 3.419±0.148 | 0.908±0.025 | 0.033±0.010 | 0.021±0.004 |
| bistable | 1.0 | 3.34±0.09 | 2.824±0.043 | 0.949±0.012 | 0.031±0.009 | 0.169±0.112 |
| bistable | 1.5 | **4.59±0.09** | **2.301±0.020** | 0.964±0.009 | 0.159±0.108 | 0.138±0.185 |
| cantilever | 0.0 | 2.19±0.05 | 4.125±0.055 | 0.597±0.007 | 0.039±0.015 | — |
| cantilever | 0.5 | 2.60±0.08 | 1.777±0.028 | 0.786±0.005 | 0.051±0.010 | — |
| cantilever | 1.0 | 2.83±0.10 | 0.776±0.039 | 0.934±0.016 | 0.035±0.031 | — |
| cantilever | 1.5 | **3.48±0.06** | **0.547±0.022** | 0.977±0.007 | **0.012±0.006** | — |

**$\alpha$ 越大有效秩越高、势能越低、等距 stretch 越好，但流形越小。权衡是连续的，不存在单一最优 $\alpha$。**

**权衡方向依赖系统**：悬臂梁上 $\alpha=1.5$ 除模态重合度略降外各项都更好（投影误差 0.012、势能 0.547）；双稳态上 $\alpha=1.5$ 的有效秩与势能更好，但投影误差（0.159）与屈曲支可达性都变差。机制解释：DNI 类方法缩小流形，悬臂梁的目标形变范围小（重力下垂），小流形仍能覆盖；双稳态杆需要覆盖两个大幅屈曲态，小流形够不着。**因此 $C$ 的合适取值取决于"目标形变范围 / 流形尺度"之比。**

### 8.4 $C=\sigma_0d_0$ 的 Pareto 前沿

`results/pareto_C.md`（双稳态， $d=32$，3 种子；"上/下支"是两个屈曲平衡态的相对投影误差，直接度量可达范围）：

| $C$ | 有效秩 | 势能 | 上支投影误差 | 下支投影误差 | 投影误差(中位) | 轨迹误差 |
|---|---|---|---|---|---|---|
| 0.002 | 4.16±0.03 | 2.484±0.050 | 0.403±0.375 | 0.097±0.105 | 0.187±0.053 | 0.182±0.001 |
| 0.004 | 3.34±0.09 | 2.824±0.043 | 0.169±0.112 | 0.090±0.106 | 0.031±0.009 | 0.175±0.001 |
| **0.008** | 2.72±0.08 | 3.170±0.077 | **0.015±0.003** | **0.013±0.002** | 0.042±0.009 | 0.171±0.003 |
| 0.016 | 2.30±0.10 | 3.819±0.104 | 0.024±0.005 | 0.032±0.007 | 0.046±0.006 | 0.173±0.007 |
| 0.032（原始） | 1.99±0.06 | 4.708±0.025 | 0.022±0.004 | 0.021±0.001 | 0.041±0.003 | 0.172±0.005 |

结论：

1. **$C$ 存在明确的下限**： $C\le0.004$ 时流形够不着上支屈曲态（误差 17–40%，且种子间波动大）； $C\ge0.008$ 时两个支的可达性都不受损。
2. **$C=0.008$ 同时优于原始设置**：有效秩 2.72 vs 1.99（+37%）、势能 3.17 vs 4.71（−33%），且两个屈曲支的投影误差与原始相当甚至更好。**这是 DNI 的最佳工作点。**
3. **参数选择规律**： $C=\sigma(d)\cdot d$ 必须大于"目标形变范围 / 隐空间典型半径"所要求的尺度；该下限由物理形变范围决定（双稳态杆需要覆盖两个大幅屈曲态，故 $C_{\min}\approx0.008$）。悬臂梁的目标形变小， $C$ 可以更小。
4. **读法提醒**：投影误差中位数在 $C=0.004$ 最低（0.031），但此时流形够不着上支屈曲态。**中位数指标衡量的是采样状态上的平均可达性，屈曲支投影衡量的是极端形变的可达性，两者可以给出相反的排序。**

$\operatorname{tr}(G)$ 与 $C$ 的关系（ $s^2d=2C$， $\rho=1$）：实测 $\operatorname{tr}(G)/(2C)$ 在 $C=0.002,0.004,0.008,0.016,0.032$ 上分别是 1.43、1.46、1.46、1.78、1.50，即流形尺度稳定在目标尺度的 1.4–1.8 倍。

### 8.5 $\lambda(d)$ 对照：DNI 的收益不能靠缩放 $\lambda$ 复现

`results/lam_vs_dni.md`（固定 $\sigma=\sigma_0$、 $\lambda(d)=\lambda_0 d/d_0$， $d_0=4$）：

| 变体 | $d$ | 有效秩 | 势能 | $\operatorname{tr}(G)$ | 投影误差(中位) | 轨迹误差 |
|---|---:|---|---|---|---|---|
| DNI | 32 | **3.34±0.09** | **2.824±0.043** | 0.0117 | **0.031±0.009** | 0.175±0.001 |
| $\lambda(d)$ | 32 | 2.87±0.13 | **11.675±0.284** | 0.1385 | 0.096±0.023 | 0.140±0.067 |
| 原始 | 32 | 1.99±0.06 | 4.708±0.025 | 0.0960 | 0.041±0.003 | 0.172±0.005 |
| DNI | 8 | 3.64±0.02 | 2.797±0.025 | 0.0102 | 0.032±0.015 | 0.171±0.006 |
| $\lambda(d)$ | 8 | 3.36±0.06 | 3.809±0.159 | 0.0269 | 0.040±0.004 | 0.166±0.002 |
| DNI | 16 | 3.37±0.01 | 2.842±0.015 | 0.0125 | 0.049±0.022 | 0.173±0.000 |
| $\lambda(d)$ | 16 | 3.02±0.12 | 6.621±0.189 | 0.0594 | 0.083±0.005 | 0.180±0.001 |

悬臂梁（ $d=32$）：DNI 有效秩 2.83 / 势能 0.776 / 投影误差 0.035； $\lambda(d)$ 有效秩 2.65 / 势能 17.800 / 投影误差 0.222。

**$\lambda(d)$ 只能恢复一部分有效秩（双稳态 1.99→2.87），代价是势能涨到 11.68（原始的 2.5 倍、DNI 的 4 倍）；DNI 的有效秩更高（3.34）而势能只有 2.82。** 这正是理论预测的"维持谱形"与"固定目标形变尺度"的区别：两者 $\chi_i$ 相同，但 $\lambda(d)$ 保持流形尺度不变（ $\operatorname{tr}(G)$ 0.139），DNI 让它按 $1/d$ 缩小（0.012）。**因此 DNI 不是"有效秩上的调参"，而是同时改变了流形尺度。**

（理论预测两者的归一化谱应相同；实测有效秩 2.87 vs 3.34 有差异，来自非线性 decoder 与有限形变，超出线性二次模型的范围。）

### 8.6 E2： $\lambda$ 扫描（ $d=8$）

`results/e2_table.md`。摘录双稳态：

| $\lambda$ | 有效秩 | 势能 | stretch | 投影误差(中位) | 轨迹误差 | 模态重合度 |
|---:|---|---|---|---|---|---|
| 0.125 | 2.05±0.10 | 2.217±0.015 | 0.952±0.012 | **0.008±0.002** | 0.166±0.005 | 0.813±0.003 |
| 0.5 | 2.84±0.09 | 3.159±0.083 | 0.946±0.017 | 0.018±0.006 | 0.163±0.008 | 0.772±0.015 |
| 2.0 | 4.12±0.08 | 4.902±0.196 | 0.965±0.010 | 0.026±0.006 | 0.175±0.045 | 0.768±0.009 |
| 8.0 | 6.07±0.01 | 9.042±0.322 | 0.983±0.008 | 0.015±0.001 | 0.168±0.009 | 0.794±0.012 |
| 32.0 | **7.62±0.00** | 14.610±0.754 | 0.985±0.002 | 0.034±0.017 | 0.178±0.003 | 0.790±0.011 |

悬臂梁同向（0.125→32：有效秩 2.27→5.71，势能 0.479→25.842）。

**$\lambda$ 能把浪费的维度找回来，代价是能量**： $\lambda$ 越大等距约束越硬，decoder 必须在更多方向上产生运动，代价是像集的平均势能更高。**mode collapse 不是方法的失败，而是 $\lambda$– $\sigma$ 平衡点的性质。**

同时注意： $\lambda=0.125$ 的有效秩最低（2.05）而投影误差最低（0.008）——**有效秩不是下游质量的单调指标**。

### 8.7 E3： $\sigma$ 扫描（ $d=8$）

`results/e3_table.md`：

| 系统 | $\sigma$ | 有效秩 | 势能 | stretch | $\operatorname{tr}(G)$ | 投影误差(中位) | 轨迹误差 | 模态重合度 |
|---|---:|---|---|---|---|---|---|---|
| bistable | 1e-4 | **5.80±0.05** | 2.038±0.042 | 0.974±0.006 | 0.0017±0.0001 | 0.273±0.036 | 0.189±0.027 | 0.802±0.009 |
| bistable | 1e-3 | 2.84±0.09 | 3.160±0.085 | 0.946±0.017 | 0.0308±0.0036 | **0.020±0.005** | 0.182±0.039 | 0.769±0.015 |
| bistable | 1e-2 | 1.88±0.03 | 6.875±0.179 | 0.638±0.024 | 0.1669±0.0373 | 0.024±0.009 | 0.189±0.014 | 0.813±0.006 |
| bistable | 1e-1 | 1.65±0.10 | 15.380±0.420 | 0.303±0.004 | 0.4829±0.1426 | 0.117±0.069 | 0.161±0.018 | 0.843±0.010 |
| cantilever | 1e-3 | 4.74±0.08 | 0.427±0.025 | 0.983±0.010 | 0.0195±0.0017 | 0.004±0.001 | 0.079±0.019 | 0.770±0.004 |
| cantilever | 1e-2 | 2.78±0.06 | 1.327±0.039 | 0.873±0.003 | 0.1867±0.0383 | 0.017±0.001 | 0.064±0.002 | 0.773±0.015 |
| cantilever | 1e-1 | 2.38±0.05 | 7.236±0.224 | 0.442±0.003 | 0.3750±0.0859 | 0.057±0.021 | 0.111±0.026 | 0.875±0.008 |
| cantilever | 1.0 | 2.18±0.05 | 17.307±0.613 | 0.180±0.002 | 1.1241±0.3239 | 0.145±0.026 | 0.164±0.031 | 0.857±0.018 |

**$\sigma$ 越小有效秩越高**（双稳态 1e-4 时 5.80，1e-1 时 1.65）。与理论一致：模态 $i$ 的能量代价是 $\tfrac12k_ig_i$，而 $g\sim s^2=2\sigma$，所以 $\sigma$ 越小"多开一个模态"的代价越低。

**但 $\sigma=10^{-4}$ 的有效秩最高（5.80）而投影误差最差（0.273）**—— $\sigma$ 太小会把流形缩到够不着参考状态。**不能把"有效秩越高越好"当作默认假设。**

### 8.8 无量纲标度律验证（ $\sigma/\lambda$ 恒为 0.02，跨 16 倍）

`runs/jobs_collapse/`（双稳态， $d=8$，3 种子）：

| $\lambda$ | $\sigma$ | 有效秩 | 势能 | $\operatorname{tr}(G)$ | stretch | 投影误差(均值) | 模态重合度 |
|---:|---:|---|---|---|---|---|---|
| 0.5 | 0.01 | 1.88±0.06 | 6.821 | 0.3182 | 0.632 | 0.628 | 0.809 |
| 1.0 | 0.02 | 1.90±0.02 | 13.456 | 0.2916 | 0.611 | 0.747 | 0.838 |
| 2.0 | 0.04 | 1.91±0.07 | 28.781 | 0.6086 | 0.595 | 0.834 | 0.854 |
| 4.0 | 0.08 | 2.02±0.09 | 62.167 | 1.0376 | 0.579 | 1.054 | 0.877 |
| 8.0 | 0.16 | 2.09±0.09 | 135.445 | 2.3390 | 0.563 | 1.301 | 0.873 |

**有效秩在 16 倍的 $(\lambda,\sigma)$ 范围内几乎不变（1.88–2.09）**，而绝对尺度 $\operatorname{tr}(G)$ 与势能按 $\sigma$ 增长。这验证了理论的核心标度律：归一化谱只依赖 $\chi_i=s^2k_i/\lambda_{\rm eff}$。

注意这组实验的 stretch 只有 0.56–0.63（大 $\sigma$ 下训练未完全收敛），因此投影误差随 $\lambda$ 增大而变差不能归因于标度律失效。

### 8.9 E7：排除优化偶然性（双稳态， $d=8$）

`runs/length/`（训练时长）与 `runs/capacity/`（网络宽度）：

| 训练步数 | 200k | 500k | 1M | 2M |
|---|---|---|---|---|
| $r_{\rm eff}$ | 2.89±0.08 | 2.86±0.04 | 2.83±0.08 | 2.86±0.10 |
| 势能 | 3.197 | 3.122 | 3.162 | 3.188 |
| 模态重合度 | 0.719 | 0.746 | 0.774 | 0.753 |

| 网络宽度 | 64 | 128 | 256 |
|---|---|---|---|
| $r_{\rm eff}$ | 2.91±0.06 | 2.84±0.09 | 2.95±0.07 |
| 势能 | 3.127 | 3.161 | 3.206 |

**有效秩与训练时长、网络容量都无关**——不是欠收敛，也不是容量不足。

### 8.10 E4：解析刚度谱验证

`results/e4_table.md`（60 组：3 系统 × 2 $\lambda$ × 5 $\sigma$ × 线性/MLP decoder， $d=8$，60k 步，1 种子）。摘要（每格为「实测有效秩 / 等尺度理论 $m^\star$」，取自 `docs/findings.md` §8）：

| 系统 | $\lambda$ | $\sigma=10^{-3}$ | $10^{-2}$ | $10^{-1}$ | $1$ | $10$ |
|---|---:|---|---|---|---|---|
| uniform | 0.5 | 8.00 / 8 | 8.00 / 8 | 8.00 / 8 | 8.00 / 8 | 8.00 / 8 |
| uniform | 8.0 | 8.00 / 8 | 8.00 / 8 | 8.00 / 8 | 8.00 / 8 | 8.00 / 8 |
| three_soft | 0.5 | 7.79 / 8 | **4.27 / 3** | 3.00 / 3 | 3.00 / 3 | 3.00 / 3 |
| three_soft | 8.0 | 8.00 / 8 | 7.90 / 8 | **5.25 / 3** | 3.00 / 3 | 3.00 / 3 |
| geometric | 0.5 | 7.89 / 8 | 6.04 / 6 | 3.89 / 4 | 2.61 / 3 | 2.16 / 2 |
| geometric | 8.0 | 8.00 / 8 | 7.93 / 8 | 6.44 / 6 | 4.20 / 4 | 2.77 / 3 |

三点结论：

1. **均匀刚度谱恒为满秩**（定理 2 保证），**三软五硬塌到 3**，**连续谱逐步衰减**——与理论预测逐格吻合。
2. **$\lambda$ 越大越晚塌缩**（需要更大的 $\sigma$ 才塌），与双稳态杆上" $\lambda=8$ 秩更高"的观测一致。
3. **线性 decoder 与 MLP 的有效秩几乎相同** ⇒ 塌缩**不是**非线性网络优化的偶然退化，而是目标函数（能量项 vs 等距项）在给定刚度谱下的性质。

**定理 1 的直接数值验证**（`scripts/e4_postprocess.py` 落盘的 `modal_cos` 字段）：

| decoder | `min cos` 最小值 | `min cos` 中位数 | 满足 $>0.9999$ 的组数 | 低于 0.99 的组数 |
|---|---|---|---|---|
| 线性（30 组） | **0.999430** | 0.999999965 | **26 / 30** | 0 / 30 |
| MLP（30 组） | **0.004937** | 0.999999962 | 19 / 30 | **9 / 30** |

另由保存的权重精确计算 $\tfrac12\operatorname{tr}(A^\top KA)-\tfrac12\sum k_ig_i$（迹重排不等式的"对齐损失"）：30 组线性配置最大 0.0109（相对 $1.3\times10^{-3}$），中位数 $\sim10^{-3}$。

**闭式尺度预测的准确度**（线性 decoder，30 组）：`pred_a2` 与实测前 $m^\star$ 个特征值均值之比，26 行落在 $[0.955,1.07]$，2 行为 1.19 / 1.11，只有 2 行显著偏离（0.754、0.638）——恰好就是等尺度预测失效的两格。**这说明 $\lambda_{\rm eff}=(B-1)\lambda$ 与 $s^2=2\rho\sigma$ 的归一化约定与实现一致**：若 $\lambda_{\rm eff}$ 差一个常数因子，尺度会整体偏移而不会出现这种逐格吻合。

**E4 的证据强度限制**：三个系统 $M=I$ 且 $K$ 对角，物理模态就是坐标轴，因此"主夹角余弦为 1"等价于"decoder 的列空间恰好由最软 $m$ 个坐标轴张成"。这**仍然**是非平凡的检验（排除了"任意方向但尺度恰好补偿"的可能），但**没有**检验简并/近简并情形下的子空间选择，也没有检验非对角 $M$、非对角 $K$ 的情形。

### 8.11 完整谱模型 vs 实测

`docs/theory_verification.md` §4（30 组线性 decoder 配置， $d=8$）：

| 指标 | 等尺度模型 中位数 / 最大 | 完整谱模型 中位数 / 最大 |
|---|---|---|
| 活跃特征值最大相对误差 | 4.63% / 183.1% | 3.49% / 48.1% |
| 熵有效秩相对误差 | 0.05% / **42.9%** | 0.03% / **0.88%** |
| $\operatorname{tr}(G)$ 相对误差 | 0.64% / 28.7% | 0.37% / 1.66% |
| 平均势能相对误差 | 1.11% / 93.1% | 0.43% / 5.06% |
| 原始训练目标相对误差 | 3.79% / 66.5% | **0.64%** / 66.5% |

唯一的 66.5% 异常点是 `uniform, λ=8, σ=0.001`（实测 `train_loss=0.0239` vs 理论 0.0080），但该组的谱、 $\operatorname{tr}(G)$、平均势能都吻合到 0.3%，说明是**该次训练在等距方向未收敛**（等距项在 $g\approx2\times10^{-3}$ 附近极平坦），不是理论错误。

**逐个特征值都对上**（`geometric, d=8, λ=0.5, σ=0.1`，刚度 $1,2,4,\dots,128$）：

| 模态 | 1 | 2 | 3 | 4 | 5 | 6–8 |
|---|---|---|---|---|---|---|
| 完整谱 $g^\star$ | 0.5593 | 0.4343 | 0.2812 | 0.1338 | 0.0306 | 0 |
| **实测（线性）** | **0.5602** | **0.4475** | **0.2739** | **0.1406** | **0.0350** | ~0 |
| 等尺度 | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0 | 0 |

这一例也是"**整数 $m$ 与熵有效秩不是同一个量**"的直接证据：实测 5 个活跃模态、熵有效秩 3.894；等尺度模型只能给整数 $m^\star=4$，完整谱模型同时给出 $r_{\rm eff}=3.860$（误差 0.88%）与数值秩 5（正确）。

**MLP decoder 不能用本理论直接预测**（定理 1 与谱约化都要求线性 decoder），但可做定量对照（30 组）：熵有效秩相对误差中位 1.90% / 最大 42.0%， $\operatorname{tr}(G)$ 4.67% / 58.0%，训练目标 8.48% / 53.9%。MLP 在 `three_soft` 上保留 3 个大特征值但**不会精确压到 0**，且其训练目标**低于**线性 decoder 的理论最优——**线性谱理论只是所有 decoder 的一个下界，不是全局下界**。

### 8.12 理论预测真实 FEM（无拟合）

`runs/e1_theory/prediction.json`（`scripts/e1_theory_prediction.py`）：对两个 FEM 系统在平衡点求 $(M,H)$ 的广义模态，取最低的 $d$ 个代入完整谱变分模型，超参数与 E1 训练完全一致（ $\lambda$、 $\sigma$、`batch=32`、 $\rho=1$），**不使用任何 E1 实测结果**：

| $d$ | 双稳态 预测 | 双稳态 实测 | 悬臂梁 预测 | 悬臂梁 实测 |
|---:|---:|---:|---:|---:|
| 2 | 1.99 | 1.99 ± 0.00 | 2.00 | 1.97 ± 0.00 |
| 4 | **3.62** | **3.60 ± 0.01** | **3.70** | **3.39 ± 0.02** |
| 8 | 3.41 | 2.84 ± 0.09 | 3.50 | 2.78 ± 0.07 |
| 16 | 2.48 | 2.25 ± 0.06 | 2.76 | 2.43 ± 0.04 |
| 32 | 1.77 | 1.99 ± 0.06 | 2.33 | 2.19 ± 0.05 |

**理论预测出了"先升到 $d=4$ 达峰、随后下降"的完整形状**，两个系统都是。 $d=2,4$ 吻合到 0.02–0.3； $d=8,16$ 理论高估 0.3–0.7（线性二次近似在有限形变区的误差）。预测的势能同样随 $d$ 单调上升（双稳态 0.34 → 2.90），与实测趋势（1.75 → 4.71）一致。

预测的数值秩在 $d\ge8$ 后停在 5，说明**再增加名义维度也不会增加活跃模态数**。

> **必须知道的实现细节**：双稳态的"平衡点"由 `relax(system, q0+1e-3 噪声, maxiter=3000)` 得到，能量 $E=2.1777$，其**最低广义特征值是负的**（`-77.86`），而 `e1_theory_prediction.py` 用 `np.maximum(mu, 0.0)` 把它截成 0。因此这条预测曲线用的谱在最低模态上是"被截断的鞍点谱"，不是稳定屈曲态的谱。详见第 14 节。

### 8.13 理论的数值验证（`scripts/verify_theory.py`，六条全部通过）

`runs/theory/verify_theory.json`：

| 验证 | 内容 | 结果 |
|---|---|---|
| A1 | $\operatorname{Var}(\log R)=\psi_1(m/2)-\psi_1(d/2)$ | 与 MC 一致（最大 1.67 se）； $m=d$ 时严格为 0（**旧公式给 0.5676，错**） |
| A2 | 等尺度等距项闭式 (21) | 与高斯 MC 最大偏差 1.46 se |
| A3 | Lambert $W$ 闭式 vs 数值优化 | 直接 `minimize_scalar` 2.8e-8；两阶段无相消形式 7.5e-13；`brentq` 独立核对 6.9e-16 |
| A4 | 新旧方差项的 $\arg\min$ | 18 组 $m^\star$ 全部相同，损失差恰为常数 $\lambda_{\rm eff}/2\cdot\psi_1(d/2)$（相对偏差 8.1e-15） |
| A5 | 无量纲塌缩 | 固定 $\chi_i$ 时归一化谱差 2.0e-9、 $r_{\rm eff}$ 差 2.7e-9（ $\operatorname{tr}(G)$ 变化 60 倍） |
| A6 | $\operatorname{rank}\ge\min(3,d)$ | $m=1,2$ 边际收益发散（2.8e6 倍、66 倍）， $m\ge3$ 收敛并与闭式 (42) 吻合（1.5e-5） |

完整谱模型本身的数值可靠性（`docs/theory_verification.md` §3）：三种初始化（等尺度解 / 均匀解 / 随机解）收敛到同一个最优解，验证集目标值最大差 8.5e-11、 $g^\star$ 最大差 3.0e-7；解析梯度与中心差分最大相对误差 6.4e-10；有限样本过拟合检查 2.7e-4。

### 8.14 布料 + 小球场景

`runs/cloth/`（33×33 网格，**3258 自由 DOF**，1e6 步，2 种子，`settle=200`）：

| 方法 | $d$ | 势能 | stretch | 有效秩 | 翻转率 |
|---|---:|---:|---:|---:|---:|
| fixed | 3 | 2.214 | 0.861 | 2.34 | 0.000 |
| fixed | 3 | 1.861 | 0.821 | 2.59 | 0.000 |
| fixed | 8 | 5.493 | 0.731 | 1.75 | 0.000 |
| fixed | 8 | 6.310 | 0.778 | 1.45 | 0.000 |
| paas | 3 | 1.920 | 0.873 | 2.54 | 0.000 |
| paas | 3 | 1.762 | 0.839 | 2.20 | 0.000 |
| paas | 8 | 6.001 | 0.742 | 1.48 | 0.000 |
| paas | 8 | 5.784 | 0.781 | 1.51 | 0.000 |

无发散、无翻转单元。**$d=8$ 的有效秩低于 $d=3$——与双稳态杆、悬臂梁相同的塌缩模式**。PAAS 与 fixed 的差异在种子噪声范围内。

> **注意**：这批模型**没有 `eval.json`**——`evaluate.py` 的 `build_system` 用 `cfg.get("cloth_n", 25)`，而 `train.py` 没有把 `cloth_n` 写进 `config.json`，于是评测时构建了 25×25 的布（1866 DOF）并因形状不匹配报错（3258 vs 1866）。**布料模型目前没有任何下游评测（投影误差 / 轨迹误差 / 模态重合度）**。

### 8.15 仿真基准

`results/benchmark_table.md`（`scripts/benchmark.py`，同一外力序列，60 步，预热后稳态中位数）：

| 运行 | 系统 | $d$ | DNI | 全阶 ms | 降阶 ms | 加速 | 全阶迭代 | 降阶迭代 | 轨迹误差 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| bistable_fixed_d32 | bistable | 32 | 否 | 0.81 | 1.30 | 0.62x | 1.1 | 17.6 | 0.1756 |
| bistable_fixed_d32_dnorm4.0 | bistable | 32 | 是 | 0.99 | 1.30 | 0.76x | 1.3 | 12.7 | 0.1849 |
| bistable_fixed_d4 | bistable | 4 | 否 | 0.99 | 1.11 | 0.89x | 1.1 | 2.3 | 0.1806 |
| bistable_modal_d32 | bistable | 32 | 否 | 1.38 | 1.05 | 1.32x | 1.0 | 1.1 | **0.0012** |
| cantilever_fixed_d32 | cantilever | 32 | 否 | 9.68 | 1.91 | **5.08x** | 69.4 | 14.6 | 0.1077 |
| cantilever_fixed_d32_dnorm4.0 | cantilever | 32 | 是 | 7.71 | 2.99 | 2.57x | 51.6 | 22.3 | 0.0765 |
| cantilever_modal_d32 | cantilever | 32 | 否 | 9.17 | 2.05 | 4.48x | 54.0 | 10.3 | 0.0875 |

三点结论：

1. **加速比依赖系统规模**： $n\approx830$ 的双稳态杆没有加速（0.6–0.9×），因为全阶问题在平衡点附近只需 1 次 L-BFGS 迭代，而降阶流形是弯曲的、需要 13–18 次； $n\approx1440$ 的悬臂梁有 2.6–5.1× 加速。这与论文自承的"不加速能量函数求值"一致。
2. **线性模态基线在小运动下明显更准**（双稳态轨迹误差 0.0012 vs 学到的 0.176）：线性子空间就是围绕平衡点展开的，对小振荡几乎精确；而学到的子空间为了覆盖大形变范围牺牲了平衡点附近的精度。**这是公平比较中必须说明的一点**——线性模态无法表示另一个屈曲态，但对小幅运动它是更好的选择。
3. DNI 在悬臂梁上同时降低轨迹误差（0.108 → 0.077）但降低加速比（5.08× → 2.57×），因为更高的有效秩使降阶问题需要更多迭代。

### 8.16 PAAS

PAAS 是本项目的次要组件，**在主实验规模上未证明有效**：

| 实验 | 步数 | fixed | paas | paas_shuffle |
|---|---:|---:|---:|---:|
| `runs/pilot/`（双稳态 $d=8$，2 种子） | 50k | 2.95 | 2.87 | 2.935 |
| `runs/method200k/`（双稳态 $d=8$，2 种子） | 200k | 2.93 | 2.94 | 2.895 |
| `runs/cloth/`（布料 $d=3$） | 1M | 2.34 / 2.59 | 2.54 / 2.20 | — |
| `runs/cloth/`（布料 $d=8$） | 1M | 1.75 / 1.45 | 1.48 / 1.51 | — |

差距都在种子噪声范围内。**1e6 步的正式 PAAS 对照（`sweep.py` 的 `formal` / `paas_ablation` 空间）从未运行**。

---

## 9. 复现指南

### 9.1 环境

**依赖**：`jax[cuda12]`（实测 jax 0.10.2 / jaxlib 0.10.2 / numpy 2.4.6 / scipy 1.17.1 / optax 0.2.9）、matplotlib、pyyaml、pandas、pytest、polyscope。Python 3.11。

**主目录有 10 GB 配额，而 CUDA 轮子约 3 GB**，因此环境放在 `/tmp`：

```bash
bash setup_env.sh              # 默认装到 <ROMKIN_HOME>/env，并在项目下建 env 软链接
```

**但要注意当前磁盘上的实际状态**（这是接手后第一个会踩的坑）：

| 路径 | 内容 | 可用性 |
|---|---|---|
| `./env` → `<ROMKIN_HOME>/env` | 只有部分 nvidia 轮子（`install_gpu_env.sh` 在 `nvidia-cublas-cu12` 554 MB 下载处失败） | **没有 jax，README 里的 `PY=./env/bin/python` 现在跑不通** |
| `<ROMKIN_HOME>/env_local` | jax 0.10.2 + cuda12 plugin + nvidia-cudnn-cu12 9.29.0.40 | **这是实际使用的 GPU 环境**（`env_gpu.sh` 里 `ROMKIN_PYTHON` 指向它） |
| `<ROMKIN_HOME>/env_cpu` | jax 0.10.2（CPU） | 理论验证脚本用它 |

`env_gpu.sh` 通过 `LD_LIBRARY_PATH` 复用机器上已有的 CUDA 12.4 栈（`/opt/miniconda/envs/pubpy/lib/python3.13/site-packages/nvidia/*/lib`），并把 `env_local` 里与 jaxlib 编译版本匹配的 CuDNN 9.29 放在最前面。机器有 10 张 RTX 4080，本项目用 GPU 1–5。

**建议**：接手后按 `env_gpu.sh` 的方式重建 `env_local`（`uv venv` + 装 jax 0.10.2 + `nvidia-cudnn-cu12==9.29.0.40`），或直接改 `env_gpu.sh` 里的 `ROMKIN_PYTHON`。`/tmp` 可能在重启后被清空。

### 9.2 步骤与耗时

实测时间线（`runs/gpu_*.log`，5 张 GPU，每卡一进程）：

| 阶段 | 命令 | 组数 | 墙钟 |
|---|---|---:|---|
| 数值验证 | `ROMKIN_X64=1 $PY scripts/verify_physics.py`；`ROMKIN_X64=1 $PY scripts/verify_analytic.py` | — | CPU 几分钟 |
| 理论验证 | `$PY scripts/verify_theory.py --out runs/theory`（约 80 s）；`$PY scripts/e4_full_spectrum.py --compare runs/e4 --out runs/theory`（约 75 s） | — | CPU 约 3 分钟 |
| E4 | `e4_analytic_spectrum.py --out runs/e4 --shard {0..5}/6 --sigmas 0.001,0.01,0.1,1.0,10.0 --dims 8 --layers 1,5 --lams 0.5,8.0 --iters 60000` | 60 | CPU，每组约 24 s，6 进程并行约 5 分钟 |
| E4 后处理 | `e4_postprocess.py`；`plot_e4.py figures`；`plot_spectrum.py figures` | — | 秒级 |
| E1 | `./run_gpu_sweep.sh --space rank_d --gpus 1,2,3,4,5` | 30 | 25 分钟 |
| E2 | `--space lambda` | 30 | 25 分钟 |
| E3 | `--space sigma` | 24 | 17 分钟 |
| 标度律 | `--jobs-file runs/jobs_collapse.json` | 15 | 8 分钟 |
| E7 | `--space length`；`--space capacity` | 12 + 9 | 8 + 5 分钟 |
| 布料 | `--space cloth`（`cloth_n=33`、`settle=200`） | 8 | 约 15 分钟 |
| E9 | `--jobs-file runs/jobs_e9.json` | 24 | 19 分钟 |
| $\alpha$ 消融 | `--jobs-file runs/jobs_alpha.json` | 36 | 25 分钟 |
| $\lambda(d)$ 对照 | `--jobs-file runs/jobs_lamdnorm.json` | 18 | 14 分钟 |
| $C$ 敏感性 | `--jobs-file runs/jobs_Csens.json` | 9 | 10 分钟 |
| 评测 | `eval_all.py --runs runs --pattern "<space>/*/model.npz" --gpus 1,2,3,4,5 --n-ref 16 --n-steps 40 --n-modes 8 --maxiter 120 [--force]` | 每个模型 145–210 s | 全部约 2.5 小时 |
| 屈曲支投影 | `check_bistable_branches.py --models <所有 bistable 模型> --out runs/bistable_branches_all.json` | 63 | 约 2.5 分钟 |
| 基准 | `benchmark.py --n-steps 60 --settle 40 --maxiter 150 --models ... --out runs/benchmark.json` | 7 | 约 2 分钟 |
| 理论预测 | `e1_theory_prediction.py --out runs/e1_theory` | — | CPU 约 1 分钟 |
| 汇总 | `final_tables.py`（**必须在项目根目录运行**，它用相对路径 `runs/`、`results/`、`figures/`） | — | 秒级 |

**单次训练耗时**（1e6 步，GPU）：双稳态 $d=8$ 约 146 s、 $d=32$ 约 134 s；悬臂梁 $d=32$ 约 220 s；布料 $d=8$ 约 379 s。E4 的 60k 步在 CPU 上每组约 24 s。

**整个实验战役**（04:51 → 11:33）约 6.7 小时，5 张 GPU。

**GPU 需求**：每个模型显存远小于 1 GB（`XLA_PYTHON_CLIENT_PREALLOCATE=false`），所以用"实验级并行"（每卡一进程）而不是 DDP。1 张卡也能跑，只是时间乘 5。

### 9.3 常见坑

1. **`./env/bin/python` 现在没有 jax**（见 9.1）。用 `source ./env_gpu.sh` 后的 `$ROMKIN_PYTHON`，或 `env_cpu` 跑纯 CPU 脚本。
2. **`final_tables.py` 必须在项目根目录运行**，它内部用 `runs/`、`results/`、`figures/` 的相对路径。
3. **`sweep.py` 会跳过已有 `model.npz` 的 run**。要重训必须先删目录（布料在物理修正后重训就是这么做的）。
4. **`eval_all.py` 默认跳过已有 `eval.json`**，要重跑必须加 `--force`。历史上第一次评测用的是 `--n-ref 24 --n-steps 60 --maxiter 150`，后来全部改成 `--n-ref 16 --n-steps 40 --maxiter 120` 重跑；**报告里的数字来自后者**。
5. **`run_eval_gpu.sh` 里有一个 `--pattern "collapse/*/model.npz"`**，而实际目录叫 `jobs_collapse`，这一条是空跑。
6. **`cloth_n` 没有写进 `config.json`**，导致布料模型无法评测（见 8.14）。
7. **`jobs_e9` / `jobs_alpha` 的 `config.json` 里没有 `sigma_dnorm`**（`train.py` 是在这些 run 之后才补上记录该字段的），`final_tables.py` 靠**目录名正则**恢复；`check_bistable_branches.py` 读不到就写 0。`jobs_Csens` 的 run 是修正后跑的，`config.json` 里有正确值。
8. **`ROMKIN_X64=1` 只用于参考仿真与有限差分校验**；训练与交互界面用单精度。
9. **E4 的 `config.json` 里 `final.eff_rank` 有 22/60 是 NaN**（来自当时的 `trainer.rank_stats` 实现，`trainer.py` 在 E4 跑完之后才加了截断/掩码）。E4 表格用的是评测侧 `metric_spectrum` 的 `eff_rank_of_mean`，是有限值。
10. **`runs/e4/results_*.json` 的 `pred_a2` 已经是修正后的 $a^2$**（`e4_postprocess.py` 在 04:57 用修正后的 `predict()` 重写过）。`docs/THEORY.md` 附录 A.2 说"JSON 里存的是 $a^4$"**已经过时**。

---

## 10. 实现中必须注意的约定

### 10.1 等距尺度差一个平方根

训练损失用**平方距离之比**，且动能带 $\tfrac12$ 因子，因此代码里实际生效的等距尺度是

$$
\lVert\Delta q\rVert_M/\lVert\Delta z\rVert=\sqrt{2\rho\sigma},
$$

**不是 $\rho\sigma$**。论文 Table 1 的 $\sigma$ 直接当作 `sigma_scale` 传入（官方 README 的用法），但两者相差一个平方根。换算： $\sigma_{\rm ours}=\sigma_{\rm sharp}^2/(2\rho)$。

**所有调参以无量纲的 `stretch_median`（目标 1）为准**，而不是原始 $\sigma$。

### 10.2 $\lambda$ 的 $(B-1)$ 归一化

成对项对 batch 内**全部**有序样本对求和后只除以 batch size，所以相对于"逐对平均"的写法，有效权重是 $(B-1)\lambda$。代码里的 `lam` 即官方实现的 `weight_expand`。本项目 $B=32$，故 $\lambda_{\rm eff}=31\lambda$。

**这个系数完全取决于 reduction 的写法**：先对 $B^2$ 取平均或只取上三角会给出 $1$ 或 $(B-1)/2$。理论中所有无量纲量只依赖 $\lambda_{\rm eff}$。

### 10.3 种子构型跟代码而非论文

论文式 (8) 写 $f_\theta(z):=\rho\cdot\text{MLP}_\theta(z)+(1-\rho)\cdot q_{\rm seed}$，并说"训练结束时种子构型完全消失"。官方代码是 `z = self.base_output + t_schedule * z`，即

$$
f_\theta(z)=\bar q+\rho\cdot\text{MLP}_\theta(z),
$$

且 `base_output` **可训练**。本项目跟随代码实现（`decoder.py::decode`）。

后果： $\rho$ 同时做了两件事——缩放输出（ $\lVert J_f\rVert\propto\rho\lVert J_g\rVert$）与缩放目标（ $s^2=2\rho\sigma$，即 $s\propto\sqrt\rho$），两者速率不同。所有主实验用 `fixed` 调度，训练末段 $\rho\equiv1$，因此所有测量都在 $\rho=1$ 处进行。

### 10.4 $\sigma$ 的量纲

本项目的 $\sigma$ **线性进入平方距离**（ $\lVert\Delta q\rVert_M/\lVert\Delta z\rVert=\sqrt{2\rho\sigma}$），故 DNI 取 $\sigma\propto1/d$；若采用长度尺度约定（ $\lVert\Delta q\rVert_M\approx\sigma\lVert\Delta z\rVert$）则应取 $\sigma\propto1/\sqrt d$。

### 10.5 其它必须知道的实现细节

- **$\rho$ 的双重作用**（见 10.3）。
- **对数中的数值稳定常数**：实现用 `factor = log(rho*sigma*dz2 + 1e-8) - log(ke + 1e-8)`。这把理想的 $\log(s^2/D)$ 截断在 $\log(s^2/\epsilon)$ 之内，**会抹掉第 3.9 节秩亏边界的对数发散**，因此秩下界 (40) 是关于 $\epsilon\to0$ 理想目标的结果。
- **固定 DOF 不参与度量**：`mass_free` 只含自由 DOF，所以 $\lVert\Delta q\rVert_M^2$ 只统计自由 DOF。
- **官方实现强制 float32**（即使开 x64），本项目没有这个限制。
- **官方 L-BFGS 的 `maxiter=1024`、`maxls=128` 是硬编码**，本项目 `lbfgs()` 的默认是 `maxiter=200, m=10, maxls=25`。

---

## 11. 已知局限与未做的事

### 11.1 理论的适用边界

1. **定理 1 与精确谱约化只对线性 decoder + 二次势能成立。** MLP 上是实验观察：30 组里 9 组的最小主夹角余弦低于 0.99（最低 0.0049）。
2. **秩下界 $\operatorname{rank}\ge\min(3,d)$ 在实践中不可观测**：发散是对数型的， $K=10^4$ 时获胜的 $\epsilon\sim10^{-23}$。它既不能用来解释具体实验数值，也不能被数值实验证伪。
3. **完整谱问题 (47) 的全局最优性未证**：目标在 $\max_i g_i\le es^2$ 区域凸，但在整个非负象限上未证凸。
4. **非线性 FEM 的全局谱理论尚未建立**：链式法则第二项 (50) 使"有效刚度"变成 $J^\top KJ+\sum_a(\partial E/\partial q_a)\nabla_z^2f_a$，其谱结构未知。
5. **$r_{\rm eff}$ 随 $d$ 变化的预测目前只能靠数值求解 (47)**；理论对固定 $d$ 给出 $m^\star$，但没有解析的 $d$ 依赖。
6. **E4 的三个系统 $M=I$、 $K$ 对角**，模态对齐检验退化成了"选了哪些坐标轴"；没有检验非对角 $M$/ $K$ 与简并/近简并情形。
7. **不能据此声称已解释原论文 Limitations 的"d>10 不一定能捕获更多效应"**，也不能声称已解释 Neural Modes 报告的 mode collapse——两者使用不同的架构、损失与数据设置。

### 11.2 实验上的局限

1. **DNI 不是"消除了塌缩"**，而是提供了一个由 $C$（或 $\alpha$）连续调节的精度—形变范围权衡。 $C$ 过小会牺牲大幅度屈曲形态的可达性（ $C=0.002$ 时上支误差 40.3%）。
2. **物理谱选择造成的低秩仍然存在**：归一化后有效秩稳定在 $\sim3.3$ 而不是 8。
3. **有效秩不是下游质量的单调指标**： $\sigma=10^{-4}$ 的有效秩最高（5.80）但投影误差最差（0.273）； $\lambda=0.125$ 的有效秩最低（2.05）而投影误差最低（0.008）。
4. **布料接触是顶点罚函数**，不保证严格无穿透（实测 $<0.002$），也不处理布料自碰撞；布料模型**没有下游评测**（见 8.14）。
5. **加速比依赖系统规模**： $n\approx830$ 无加速， $n\approx1440$ 约 2.6–5.1×。降阶积分仍需在完整网格上求值能量。
6. **线性模态基线在小幅运动下明显更准**（双稳态轨迹误差 0.0012 vs 0.176），只是表示不了另一个屈曲态。
7. **PAAS 在主实验规模上未证明有效**；1e6 步的正式对照从未运行。
8. **只有两个真实 FEM 系统**（双稳态杆、悬臂梁）+ 一个布料场景；没有异质材料梁、刚体机构、链等。

### 11.3 明确未做的事

| 项目 | 状态 |
|---|---|
| `sweep.py` 的 `formal`（2 系统 × 6 方法 × 3 维 × 5 种子 × 1M 步）、`highdim`、`paas_ablation` 空间 | **从未运行** |
| `pilot` 空间 48 组 | 只跑了 6 组 |
| 条件子空间（论文 §3.5 / Table 1 "Conditional bar"） | 未实现（官方代码里 `sample_conditional_params` 也是空的） |
| 论文的 chain 碰撞惩罚（Fig.6）、hanging cow（Fig.7）、elephant（Fig.9） | 未实现 |
| 论文 Future Work 建议的 cubature / 超降阶 | 未实现（属于性能优化） |
| 非对角 $M$、非对角 $K$、简并谱下的模态对齐检验（`docs/THEORY.md` T7） | 未做 |
| 只有两个极软模态的刚度谱下检验秩下界（T5） | 未做 |
| 非活跃模态激活阈值 (43)(44) 的数值验证（T6） | 未做 |
| 参数化一致性回归测试（ $\sigma_0=10^{-3},d_0=4$ vs $\sigma_0=5\times10^{-4},d_0=8$ 在 $d=8$ 应逐位相同） | 未做 |
| 布料的物理审计（21×21 网格四初值各 120 步） | 做过但**未落盘** |
| `docs/findings.md` §20 的"DNI 情形理论预测（1.97/3.62/4.30/4.22/4.17）" | **未落盘**，无法复算 |
| `docs/findings.md` §7 的双稳态屈曲平衡点谱（169.5, 192.1, 658.7, …） | **未落盘**，且与 `runs/` 里的谱不一致（见第 14 节） |

---

## 12. 后续可以做什么

按"投入产出比"排序。

### 12.1 先修 bug / 补落盘（半天）

1. **把 `cloth_n` 写进 `config.json`**（`scripts/train.py::main()` 里加 `cfg["cloth_n"] = args.cloth_n`），然后给 8 个布料模型补跑评测——这是当前唯一完全没有下游指标的模型族。
2. **统一 `projection_error` 的两套拟合**：让 `proj_rel` 与 `proj_rel_median` 用同一组参考态、同一 `n_init`/`maxiter`，或干脆只保留逐态数组。**在此之前，任何"均值 vs 中位数"的比较都不成立。**
3. **修 `metrics.stretch_stats` 的 $\sqrt2$ 偏差**（把 `ratio` 改成 `sqrt(2*ke/dz2)/sqrt(2*rho*sigma)`），或在文档里明确标注。
4. **修 `trainer.rank_stats` 在 float32 下产生 NaN 的问题**（E4 的 22/60 个 `config.json` 因此为 NaN），并统一到评测侧实现。
5. **在 `e1_theory_prediction.py` / `make_modal_baseline.py` / `evaluate.py` 里改用真正的稳定平衡点**（例如用 `check_bistable_branches.py` 的 $\pm0.02$ 推力，或在 `relax` 后检查最小特征值是否为负并重试），并去掉 `np.maximum(mu, 0.0)` 的静默截断。这会直接改变双稳态的理论预测曲线。
6. **把 `docs/findings.md` §7 与 §20 的谱/预测数字重算并落盘**，或删掉。

### 12.2 让理论更完整（1–2 周）

1. **定理 1 在非对角 $M$、非对角 $K$、含简并/近简并谱下的检验**（T7）：构造一个 $M$ 非对角、 $K$ 有重根的二次系统，验证最优子空间的唯一性判据。这是当前证据链最薄弱的一环。
2. **把 $r_{\rm eff}$ 的 $d$ 依赖解析化**：分析 $c(p),v(p)$ 对 Dirichlet 参数个数 $d$ 的依赖，特别是 $d\to\infty$ 的极限。目标是给出"有效秩何时饱和"的闭式判据。
3. **完整谱问题 (47) 的全局最优性**：刻画 $c(p),v(p)$ 在单纯形上的结构，或证明在 $\max_i g_i\le es^2$ 凸区域外的解仍满足某种单调性。
4. **非线性推广**：把链式法则第二项 (50) 的谱结构写出来。已有的实验数据显示 MLP 的训练目标**低于**线性最优，说明这一项不是小量，值得认真建模。

### 12.3 让方法更有用（1–2 周）

1. **由物理量预测 $C$**：理论已经给出 $\chi_i=s^2k_i/\lambda_{\rm eff}$，但没有给出"如何从目标形变范围算出 $C_{\min}$"。可以定义一个无量纲的"目标形变范围 / 流形尺度"之比，在三个系统上标定它与屈曲支投影误差的关系，给出 $C_{\min}$ 的经验公式。
2. **把 DNI 与局部度量型等距正则对比**（Isometric Autoencoders / GEM 那一路）：局部正则的目标天然不含 $d$ 依赖的成对距离，是审稿人最可能提的替代方案。`losses.py` 里已经有 `local_metric_loss`（`beta`、`n_local`），只是所有实验都设 `beta=0`。
3. **用完整谱模型做"选 $d$"的实用工具**：给定刚度谱与 $(\lambda,\sigma)$，直接解 (47) 得到 $p^\star$，据此建议 $d$ 与 $C$。当前 `e1_theory_prediction.py` 已经有一半（预测 $r_{\rm eff}$），缺的是"反过来推荐超参"。
4. **超降阶 / cubature**：降阶积分仍需在完整网格上求值能量，这是加速比的上限来源。可以对能量求值做 cubature，只在少数单元上求值。

### 12.4 补齐实验（视 GPU 时间）

1. **PAAS 的 1e6 步正式对照**（`formal` 或 `paas_ablation` 空间）。当前"PAAS 无效"的结论只基于 50k/200k 步与布料。
2. **第三个真实系统**（异质材料梁：软材料占体积 44%、 $Y=10^2$ vs $10^4$，官方 `heterobeam` 有 1500 维）。它能检验"物理谱选择"机制在非均匀刚度下是否仍成立，且刚度谱形状与双稳态杆差别很大。
3. **P2（刚度标度）的真实 FEM 检验**：把整个刚度谱乘 $c$（即 $Y\to cY$）与把 $\sigma$ 乘 $c$，比较归一化谱是否相同。这是标度律里唯一还没在真实系统上验证的预测。
4. **DNI 的理论预测落盘**（`docs/findings.md` §20 提到但未保存的那条曲线）。

---

## 13. 文件索引

路径相对项目根目录 `<PROJECT>/`。

### 13.1 代码

| 路径 | 用途 |
|---|---|
| `src/romkin/__init__.py` | 包入口，导出 `System`、`FEMSystem`、`bistable_bar`、`cantilever_beam`、`ClothSystem`、`cloth_ball` |
| `src/romkin/config.py` | 全局精度（`ROMKIN_X64`）与 `DTYPE` |
| `src/romkin/physics/base.py` | `System` 抽象基类 |
| `src/romkin/physics/mesh.py` | 程序化网格生成 |
| `src/romkin/physics/fem.py` | 稳定 neo-Hookean FEM、`bistable_bar`、`cantilever_beam` |
| `src/romkin/physics/cloth.py` | 布料 + 球 + 两条有界性约束 |
| `src/romkin/physics/analytic.py` | `QuadraticSystem` 与三个刚度谱 |
| `src/romkin/learning/decoder.py` | decoder 网络 |
| `src/romkin/learning/losses.py` | 训练目标与局部度量诊断 |
| `src/romkin/learning/schedule.py` | $\rho$ 调度（linear / fixed / adaptive） |
| `src/romkin/learning/paas.py` | PAAS 采样器 |
| `src/romkin/learning/trainer.py` | 训练主循环、优化器、checkpoint |
| `src/romkin/simulation/lbfgs.py` | 自研 L-BFGS 与修正牛顿 |
| `src/romkin/simulation/integrator.py` | proximal 隐式欧拉、rollout、settle |
| `src/romkin/simulation/modal.py` | 线性模态基线 |
| `src/romkin/evaluation/metrics.py` | 全部评测指标 |
| `src/romkin/ui/studio.py` | Polyscope 交互界面 |
| `scripts/*.py` | 见第 5.7 节的逐脚本说明 |

### 13.2 结果与实验产物

| 路径 | 内容 |
|---|---|
| `results/supplementary.md` | **全部实验结果的汇总**（自动生成） |
| `results/e1_table.md` | E1：有效秩随 $d$ |
| `results/e2_table.md` | E2： $\lambda$ 扫描 |
| `results/e3_table.md` | E3： $\sigma$ 扫描 |
| `results/e4_table.md` | E4：解析刚度谱（60 行） |
| `results/alpha_table.md` | $\alpha$ 消融 |
| `results/pareto_C.md` | $C$ 的 Pareto 前沿 |
| `results/lam_vs_dni.md` | $\lambda(d)$ 对照与 DNI |
| `results/benchmark_table.md` | 仿真基准 |
| `runs/rank_d/` | E1 的 30 个 run |
| `runs/lambda/`、`runs/sigma/` | E2 / E3 |
| `runs/jobs_e9/`、`runs/jobs_alpha/`、`runs/jobs_lamdnorm/`、`runs/jobs_Csens/` | DNI / $\alpha$ / $\lambda(d)$ / $C$ 敏感性 |
| `runs/jobs_collapse/` | $\sigma/\lambda$ 恒定的标度律验证 |
| `runs/length/`、`runs/capacity/` | E7（时长 / 宽度） |
| `runs/cloth/` | 布料（8 个 run，**无 `eval.json`**） |
| `runs/modal/` | 线性模态基线（8 个 run，**无 `eval.json`**） |
| `runs/e4/` | E4 的 60 个 run + 6 个 `results_*of6.json` |
| `runs/theory/` | `verify_theory.json`、`full_spectrum.json` |
| `runs/e1_theory/prediction.json` | E1 的无拟合理论预测 |
| `runs/benchmark.json` | 基准原始数据 |
| `runs/bistable_branches_all.json` | 63 个双稳态模型的屈曲支投影误差 |
| `runs/jobs_*.json` | 5 个显式任务定义 |
| `runs/gpu_*.log` | 各阶段调度日志（含时间戳） |

### 13.3 文档

| 路径 | 内容 | 状态 |
|---|---|---|
| `README.md` | 项目定位、目录、复现流程、四个约定 | 现行；`PY=./env/bin/python` 已失效 |
| `docs/findings.md`（697 行，38 节） | **全部实验发现**，最重要 | 现行；§7、§20、§28 有问题（见第 14 节） |
| `docs/THEORY.md`（1708 行） | 理论推导 | 现行；附录 A.2 已过时 |
| `docs/theory_verification.md`（601 行） | 完整谱模型与六条数值验证 | 现行 |
| `docs/reference_notes.md`（1355 行） | 官方实现精读备忘录 | 现行 |
| `docs/paas_math.md`（1368 行） | PAAS 的数学推导 | 现行（PAAS 未证明有效） |
| `docs/novelty_check.md`（322 行） | 原创性查重 | 现行 |
| `docs/related_work.md`（331 行） | PAAS 相关工作调研 | 现行 |
| `docs/paper_outline.md`（129 行） | 论文级叙事草稿 | 部分过时（实验清单里"在跑"的已完成） |
| `docs/experiment_plan.md`、`docs/plan_v2.md`、`docs/tasks.md`、`docs/report_draft.md` | 早期计划与任务清单 | **已过时**，仅供了解演进过程 |
| `report/main.tex`、`report/main.pdf` | 3 页最终报告 | 现行 |

### 13.4 图与界面截图

`figures/`：`e1_e9_comparison.png`（有效秩/势能 vs $d$，原始 vs DNI）、`e1_rank_vs_d.png`、`e1_theory_vs_measured.png`、`e4_effective_rank.png`、`e4_spectrum.png`、`alpha_ablation.png`、`pareto_C.png`、`gui_bistable.png`、`gui_cloth.png`、`studio_bistable.png`、`studio_cloth_ball.png`。

带 UI 的截图是用 `ffmpeg -f x11grab` 从 Xvfb 抓的（Polyscope 的 `screenshot(include_UI=True)` 在 `show()` 内不可用；`scripts/studio.py --shot` 只负责预热并打印 `READY`）。

---

## 14. 文档与代码/数据不一致清单

这一节是给接手的人最重要的部分。按"影响大小"排序。

### 14.1 会影响结论解读的问题

1. **`proj_rel`（均值）与 `proj_rel_median` 来自两套不同的拟合设置。**
   `metrics.projection_error` 用 `n_init=8, maxiter=200`；`scripts/evaluate.py` 里的逐态循环用 `n_init=16, maxiter=300` 且每个参考态独立随机种子。实测：`runs/capacity/bistable_fixed_d8_s11_iters1000000_width128` 的 `proj_rel=0.4931`，而同一批 16 个参考态的逐态误差全部在 $[0.017,0.031]$、中位数 0.0234。
   **`docs/findings.md` §28 把这个差距归因于"少数够不着的参考态"，这一解释与数据不符**：差距主要来自均值那一套拟合不充分。`results/*.md` 用的是中位数，所以**表格本身没被污染**，但任何引用"均值"的旧表（findings §27、§33–§36）都不能与新表混用。

2. **双稳态杆的"平衡点"是鞍点，且最低模态被静默截断。**
   `evaluate.py`、`make_modal_baseline.py`、`e1_theory_prediction.py` 都用 `relax(system, q0+1e-3 噪声)` 找平衡点，得到 $E=2.1777$ 的构型，其最低广义特征值是**负的**（`runs/modal/*/config.json` 里 `-77.86`；`eval.json` 的 `modal_eigs` 里 `-76.37`）。`e1_theory_prediction.py` 用 `np.maximum(mu, 0.0)` 把它截成 0。
   影响：(a) 第 8.12 节的双稳态理论预测曲线基于一个"最低模态被截断的鞍点谱"；(b) 所有双稳态模型的"模态重合度"也是相对这个鞍点的模态算的；(c) 线性模态基线 `bistable_modal_d32` 的最低模态是一个不稳定方向。
   `docs/findings.md` §15 把这个 0 描述为"零模态"，不准确。

3. **`docs/findings.md` §7 的双稳态屈曲平衡点谱（ $\omega^2=169.5,192.1,658.7,\dots$，"无负特征值"）在 `runs/` 里找不到任何落盘数据**，而且与 `runs/modal/`、`runs/e1_theory/` 里的谱（最低项被截断成 0，其后是 $392.7,471.5,1341.1,\dots$）完全不同。`docs/THEORY.md` §10.4 复算 §7 时用的是前一组数字。**这两组数字不能同时成立**，需要重算并落盘。

4. **`docs/findings.md` §20 的"DNI 情形理论预测（双稳态 1.97 / 3.62 / 4.30 / 4.22 / 4.17）"未落盘**，无法复算。

5. **`docs/findings.md` §20 的悬臂梁 DNI 数字与 `runs/` 不符**：
   §20 写 $d=16$ 为 2.83±0.08 / 0.762、 $d=32$ 为 2.90±0.03 / 0.764；
   `runs/jobs_e9/` 实测为 $d=16$：2.73±0.16 / 0.784、 $d=32$：2.83±0.10 / 0.776（与 `results/alpha_table.md` 一致）。
   `docs/paper_outline.md` §4 的"悬臂梁 32：2.19→2.90（+32%）、4.13→0.76（−82%）"同样用的是旧数字。

6. **布料模型没有下游评测**：`train.py` 没有把 `cloth_n` 写进 `config.json`，`evaluate.py` 的 `build_system` 用默认值 25，构建出 1866 DOF 的系统，与训练时的 3258 DOF 不匹配（`eval.log` 里的报错是 `Incompatible types for broadcasting: input type=float32[3258] and requested type=float32[1866]`）。因此 `docs/findings.md` §29 里"理论预测在第三个系统上再次吻合：d=3 时完整谱模型预测 r_eff=3.00，实测 2.98（逐点平均 2.41）"**无法从 `runs/` 复算**（`runs/cloth/` 的 `final.eff_rank` 是 2.34 / 2.59）。

7. **`docs/findings.md` §29 写布料是"3267 自由度"，实际是 3258**（`stdout.log` 第一行 `system=cloth_ball n_free=3258`）。

8. **`docs/findings.md` §21 的布料物理审计（21×21 网格、四初值各 120 步）未落盘**。

9. **`docs/findings.md` §25 的屈曲支数字与 `runs/bistable_branches_all.json` 有微小出入**：`runs/bistable_branches.json`（07:38 跑的）给出 $d=4$ s11 上支 11.90%，`bistable_branches_all.json`（10:13 跑的）给出 11.83%。同一次训练、同一脚本，差异应来自 GPU 上的非确定性或期间的小改动。

### 14.2 代码层面的不一致

10. **`metrics.stretch_stats` 与训练期 `stretch_median` 差一个 $\sqrt2$**（实测比值 1.414，见第 7.3 节）。`eval.json` 的 `stretch_*` 字段不能与 `results/*.md` 的 stretch 列混用。

11. **`trainer.rank_stats` 在 float32 下会产出 NaN**：E4 的 60 个 `config.json` 里有 22 个 `final.eff_rank` 是 NaN。`trainer.py` 在 E4 跑完（04:07）之后于 04:51 被修改过，当前代码已加截断与掩码，但 E4 的产物是旧代码留下的。E4 表格用的是评测侧 `metric_spectrum`，不受影响。

12. **`docs/THEORY.md` 附录 A.2 说 `runs/e4/results_*.json` 的 `pred_a2` 存的是 $a^4$——已过时。** `e4_postprocess.py` 在 04:57 用修正后的 `predict()` 重写了这些字段；实测 `three_soft, λ=0.5, σ=0.1` 的 `pred_a2=0.6026319357142921`，正是正确的 $a^2$（不是 $a^4$）。`results/e4_table.md` 的 "pred a^2" 列也是对的。

13. **`docs/THEORY.md` §9.1 说 E4 是"60 行：3 系统 × 2 维 × 2 $\lambda$ × 5 $\sigma$ × 2 decoder"——实际只有 $d=8$ 一维**（`runs/e4/results_*.json` 的 `d` 字段全部是 8）。`e4_analytic_spectrum.py` 的默认 `--dims 4,8` 只是默认值，实际运行用的是 `--dims 8`。

14. **`jobs_e9` / `jobs_alpha` 的 `config.json` 里没有 `sigma_dnorm` / `sigma_dnorm_alpha` / `lam_dnorm`**（`train.py` 是在这些 run 之后才补上记录）。`final_tables.py` 靠目录名正则恢复，`check_bistable_branches.py` 读不到就写 0（`runs/bistable_branches.json` 里那个 DNI run 的 `"sigma_dnorm": 0` 就是这么来的）。`jobs_Csens` 是修正后跑的，`config.json` 里有正确值。

15. **`run_eval_gpu.sh` 里 `--pattern "collapse/*/model.npz"` 的目录名写错**（实际是 `jobs_collapse`），这一条是空跑。

16. **README 的 `PY=./env/bin/python` 现在跑不通**：`<ROMKIN_HOME>/env` 里只有部分 nvidia 轮子，没有 jax（`install_gpu_env.sh` 在 `nvidia-cublas-cu12` 处失败）。实际可用的是 `env_local`（GPU，`env_gpu.sh` 已指向）与 `env_cpu`（CPU）。`install_gpu_env_local.sh` 也指向 `env`，同样不能直接复现当前环境；真正建出 `env_local` 的是 `/tmp` 下一个不在项目里的临时脚本。

17. **`scripts/evaluate.py::dynamics` 与 `scripts/benchmark.py` 的轨迹误差协议不同**：前者从未沉降的种子构型出发，后者先沉降 40 步。双稳态 $d=32$ s11：0.1743 vs 0.1756。

18. **数值秩阈值口径不统一**：`e4_postprocess.py` 用相对阈值 $10^{-8}$，`docs/theory_verification.md` 用 $10^{-6}$，两者在 11/30 组线性配置上给出不同的秩（例如 `geometric λ=0.5 σ=0.1`：7 vs 5）。`results/e4_table.md` 的 `rank` 列是 $10^{-8}$ 口径。

19. **`scripts/aggregate.py` 的 method 映射已经过时**：它只认 `linear/fixed/adaptive` 三种 schedule，而主实验用的是 `sweep.py` 的 `method` 字段；`aggregate.py` 用的是 `runs/formal`（从未运行）。汇总请用 `final_tables.py`。

### 14.3 已被取代的旧说法（不要再引用）

| 旧说法 | 出处 | 被什么取代 |
|---|---|---|
| "方差项 $v_m=\psi_1(d/2)+\psi_1(m/2)$" | 早期 `e4_analytic_spectrum.py` 与 findings 早期版本 | 减号 (20)；差为常数， $\arg\min$ 不变 |
| "`pred_a2` 存的是 $a^4$，不要与实测比较" | `docs/THEORY.md` 附录 A.2 | 已被 `e4_postprocess.py` 修正 |
| "非单调判据 $\varepsilon>e/\text{erank}$ 或 $\varepsilon>2/(\text{PR}-1)$" | 早期草案 | $\varepsilon^\star=2m/(m-1)$（PR）与数值临界值（erank），见 3.10 |
| " $\lambda\to\lambda/c$、 $\sigma\to c\sigma$ 保持 $\chi_i$ 不变" | 任务描述 | 它把 $\chi$ 乘 $c^2$；不变量是 $\eta=2\rho\sigma/\lambda_{\rm eff}$ |
| "排除 H2（优化退化）" | `docs/findings.md` §6 | 更准确的表述：在当前超参与三个解析系统上**未观察到** MLP 相对线性 decoder 的额外退化 |
| "DNI 消除了塌缩" | 早期叙事 | DNI 提供由 $C$ 连续调节的精度—形变范围权衡；物理谱选择造成的低秩仍在 |
| "有效秩越高越好" | 早期叙事 | 有效秩不是下游质量的单调指标（8.6、8.7） |
| "`d_0` 敏感性" | `docs/findings.md` §23 之前 | 真正起作用的是 $C=\sigma_0d_0$；固定 $C$ 改 $d_0$ 只是参数化一致性检查 |
| 投影误差用均值 | findings §27、§33–§36 | 一律用中位数（且见 14.1 第 1 条） |
| `docs/tasks.md` 的任务表、`docs/report_draft.md`、`docs/plan_v2.md`、`docs/experiment_plan.md` | 早期文档 | 已被 `docs/findings.md` + `results/` + `report/main.tex` 取代 |

---

## 15. 参考文献

| 简称 | 正式出处 |
|---|---|
| 原论文（Sharp et al. 2023） | N. Sharp, C. Romero, A. Jacobson, E. Vouga, P. Kry, D. I. W. Levin, J. Solomon. *Data-Free Learning of Reduced-Order Kinematics*. ACM SIGGRAPH 2023 Conference Proceedings, pp. 1–9, 2023. doi:10.1145/3588432.3591521 |
| Neural Modes（CVPR 2024） | J. Wang, Y. Du, S. Coros, B. Thomaszewski. *Neural Modes: Self-supervised Learning of Nonlinear Modal Subspaces*. IEEE/CVF CVPR 2024, pp. 23158–23167. doi:10.1109/CVPR52733.2024.02185 |
| Lipschitz 优化（TOG 2024） | A. Lyu, S. Zhao, C. Xian, Z. Cen, H. Cai, G. Fang. *Accelerate Neural Subspace-Based Reduced-Order Solver of Deformable Simulation by Lipschitz Optimization*. ACM Trans. Graph. 43(6), pp. 1–10, 2024. doi:10.1145/3687961 |
| Force-Dual Modes（TOG 2025） | O. Benchekroun, E. Grinspun, M. Chiaramonte, P. A. Etter. *Force-Dual Modes: Subspace Design from Stochastic Forces*. ACM Trans. Graph. 44(6), pp. 1–14, 2025. doi:10.1145/3763310 |

官方实现（MIT，仅用于核对公式与超参数）：https://github.com/nmwsharp/neural-physics-subspaces

---

## 附录 A：关键公式速查

| 编号 | 公式 | 含义 |
|---|---|---|
| (1) | 原损失 | 论文目标 |
| (2) | $s^2=2\rho\sigma$ 改写 | 实际等距尺度 |
| (7) | $\mathcal L(A)=\tfrac12\operatorname{tr}(A^\top KA)+\tfrac{\lambda_{\rm eff}}4\mathbb E_u[\log^2\frac{s^2u^\top u}{u^\top A^\top MAu}]$ | 线性二次精确目标 |
| (11) | $\operatorname{tr}(HCC^\top)\ge\sum k_ig_i$ | 迹重排不等式 |
| (13) | $\operatorname{Im}(A^\star)=\operatorname{span}\{\phi_1,\dots,\phi_m\}$ | 定理 1 |
| (14) | $\mathcal F(\boldsymbol g)=\tfrac12\sum k_ig_i+\tfrac{\lambda_{\rm eff}}4\mathbb E_u[\log^2\frac{s^2\sum u_i^2}{\sum g_iu_i^2}]$ | 精确谱约化 |
| (20) | $v_m=\psi_1(m/2)-\psi_1(d/2)$ | 方向性随机失真 |
| (25) | $t_m^\star=\frac{\ell}{S_m}W_0(\frac{S_ms^2e^{c_m}}{\ell})$ | Lambert $W$ 最优尺度 |
| (28) | $m^\star=\arg\min_m(w_m^2+2w_m+v_m)$ | 闭式维度预测 |
| (31) | $\chi_i=s^2k_i/\lambda_{\rm eff}$ | 无量纲控制参数 |
| (34) | $\mathcal F=\tfrac12\boldsymbol k^\top\boldsymbol g+\tfrac{\ell}{4}\mathbb E_{\boldsymbol r}[\log^2\frac{s^2}{\boldsymbol g^\top\boldsymbol r}]$ | 完整谱（Dirichlet 形式） |
| (40) | $\operatorname{rank}(G^\star)\ge\min(3,d)$ | 秩下界（理想模型） |
| (46) | $T^\star(\boldsymbol p)=\frac{\ell}{\bar k(p)}W_0(\frac{\bar k(p)s^2e^{c(p)}}{\ell})$ | 尺度–形状分离 |
| (51) | $\mathbb E\lVert\Delta q\rVert_M^2=4\rho\sigma d$ | 维度尺度效应 |
| (53) | $\sigma(d)=C/d$ | DNI |

## 附录 B：核心数字速查

| 事实 | 数字 | 出处 |
|---|---|---|
| 双稳态杆自由 DOF | 830 | `runs/rank_d/*/stdout.log` |
| 悬臂梁自由 DOF | 1440 | `runs/calib_cant_s05.log` |
| 布料（33×33）自由 DOF | 3258 | `runs/cloth/*/stdout.log` |
| $d=32$ DNI 效果（双稳态） | 有效秩 1.99→3.34，势能 4.71→2.82，投影误差中位 0.041→0.031 | `results/lam_vs_dni.md` |
| $d=32$ DNI 效果（悬臂梁） | 有效秩 2.19→2.83，势能 4.13→0.78 | `results/alpha_table.md` |
| DNI 最佳工作点 | $C=0.008$：有效秩 2.72、势能 3.17、两支误差 1.5%/1.3% | `results/pareto_C.md` |
| 定理 1 数值验证（线性） | 30 组最小主夹角余弦 0.999430 | `runs/e4/results_*of6.json` |
| 定理 1 数值验证（MLP） | 9/30 组低于 0.99，最低 0.004937 | 同上 |
| 完整谱模型精度 | 训练目标中位误差 0.64%， $r_{\rm eff}$ 最大误差 0.88% | `docs/theory_verification.md` |
| 加速比 | 双稳态 0.62–1.32×，悬臂梁 2.57–5.08× | `results/benchmark_table.md` |
| 训练耗时（1e6 步） | 双稳态 134–146 s，悬臂梁 220 s，布料 379 s | `runs/*/config.json` |
| 整个实验战役 | 约 6.7 小时，5 张 RTX 4080 | `runs/gpu_*.log` |
