# 无数据降阶运动学的谱理论

> **Spectral Theory of Data-Free Reduced-Order Kinematics**
>
> 本文是本项目理论部分的自洽说明，从原论文（SIGGRAPH 2023, arXiv:2305.03846）的损失函数出发，
> 推导在**二次势能 + 线性 decoder** 条件下可严格证明的谱结构，并给出两条预测公式
> （等尺度闭式维度预测、完整谱变分模型）。公式编号与推导原材料保持一致，便于交叉引用。
>
> 配套材料：`docs/findings.md`（E4/E6 实验结果）、`scripts/e4_analytic_spectrum.py`（等尺度模型的实现）、
> `docs/paas_math.md`（原始损失与 PAAS 的数学分析）。

---

## 0. 阅读指南

### 0.1 陈述分级（本文最重要的约定）

全文对每一条结论标注其数学状态。**请勿跨级引用。**

| 标记 | 含义 |
|---|---|
| **【严格】** | 在明确列出的假设下可完整证明，不含任何近似 |
| **【限制模型内严格】** | 在一个明确受限的函数族（如等尺度族）内可证明是全局最优，但族外可能更优 |
| **【近似】** | 需要额外近似假设（如等尺度假设、平衡点线性化），误差未作先验估计 |
| **【必要条件】** | 变分/KKT 条件，只排除一部分解，不能断言充分性或全局性 |
| **【实验观察】** | 来自本仓库 `runs/` 中的实测数据，理论只提供解释框架 |
| **【未验证的推广假设】** | 从线性二次模型外推到非线性 decoder / 真实 FEM，尚未证明也尚未系统验证 |

### 0.2 记号

| 记号 | 含义 | 维度 |
|---|---|---|
| $N$ | 物理自由度 | 标量 |
| $d$ | 隐空间维度（名义维度） | 标量， $d\ll N$ |
| $z,z'$ | 隐变量， $z\sim\mathcal N(0,I_d)$ | $\mathbb R^d$ |
| $f_\theta$ | decoder， $q=f_\theta(z)$ | $\mathbb R^d\to\mathbb R^N$ |
| $M$ | 质量矩阵 | $\mathbb R^{N\times N}$， $M\succ0$ |
| $K$ | 平衡点处的切线刚度 $\nabla^2E(q_0)$ | $\mathbb R^{N\times N}$， $K\succeq0$ |
| $\lambda$ | 代码中的等距项权重 | 正标量 |
| $\lambda_{\rm eff}$ | 期望目标中的等距项权重（依赖归一化约定） | 正标量 |
| $\sigma$ | 等距尺度参数（**不是**高斯标准差） | 正标量 |
| $\rho$ | 尺度调度参数 | $[0,1]$ |
| $s^2$ | 目标等距尺度 $2\rho\sigma$ | 正标量 |
| $G$ | 隐空间拉回度量 $G=A^\top MA$ | $\mathbb R^{d\times d}$，半正定 |
| $g_i$ | $G$ 的特征值（降序） | 标量 |
| $k_i$ | 广义特征值 $K\phi_i=k_iM\phi_i$（升序）， $k_i=\omega_i^2$ | 标量 |
| $\phi_i$ | $M$-正交归一的物理模态 | $\mathbb R^N$ |
| $A$ | 线性 decoder 的矩阵 | $\mathbb R^{N\times d}$ |
| $\ell$ | 简记 $\ell=\lambda_{\rm eff}$ | 正标量 |
| $\psi,\psi_1$ | Digamma、Trigamma 函数 | — |
| $W_0$ | Lambert $W$ 主分支 | — |

### 0.3 依赖链

```
原论文损失 (1)
   └─ 二次势能 (2) + 线性 decoder (3)
        └─ 精确目标 (6)                        【严格】
             ├─ 定理 1：软模态对齐 (11)(12)     【严格】
             │    └─ 精确谱约化 (13)            【严格】
             │         ├─ 定理 2：均匀刚度满秩   【严格】
             │         ├─ 等尺度族 (14)–(22)     【限制模型内严格】
             │         │    └─ Lambert W (25)(26) / 维度预测 (28)
             │         ├─ 无量纲参数 (31)(32)    【严格】
             │         └─ 完整谱 (33)–(38)       【严格 + 必要条件】
             │              ├─ 秩下界 (40)       【严格（理想目标下）】
             │              ├─ 激活阈值 (43)(44) 【必要条件】
             │              └─ 尺度-形状分离 (45)–(47) 【严格】
             └─ 非线性推广 (50)(51)              【未验证的推广假设】
```

---

## 1. 问题设定与原始损失

### 1.1 无数据降阶运动学

物理系统有 $N$ 个自由度 $q\in\mathbb R^N$，势能 $E(q)$，稳定平衡构型 $q_0$。
训练一个 decoder $f_\theta:\mathbb R^d\to\mathbb R^N$（ $d\ll N$），隐变量服从**各向同性标准高斯**
$z\sim\mathcal N(0,I_d)$。整个训练过程**不使用任何仿真轨迹数据**，只使用势能函数本身。

### 1.2 原始训练目标

$$
\mathcal L(\theta)
=\mathbb E_z\big[E(f_\theta(z))\big]
+\lambda_{\rm eff}\,\mathbb E_{z,z'}\!\left[
\left(\frac12\log\frac{\rho\sigma\lVert\Delta z\rVert^2}{\operatorname{KE}(\Delta q)}\right)^2
\right],
\tag{1}
$$

其中 $\Delta z=z-z'$， $\Delta q=f_\theta(z)-f_\theta(z')$， $\operatorname{KE}(\Delta q)=\tfrac12\Delta q^\top M\Delta q$。

### 1.3 $s^2=2\rho\sigma$

由 $\operatorname{KE}=\tfrac12\lVert\Delta q\rVert_M^2$，

$$
\frac12\log\frac{\rho\sigma\lVert\Delta z\rVert^2}{\tfrac12\lVert\Delta q\rVert_M^2}
=\frac12\log\frac{2\rho\sigma\,\lVert\Delta z\rVert^2}{\lVert\Delta q\rVert_M^2}.
$$

因此定义

$$
\boxed{\,s^2:=2\rho\sigma\,}
$$

并把 (1) 改写为

$$
\mathcal L(\theta)=\mathbb E_z\big[E(f_\theta(z))\big]
+\frac{\lambda_{\rm eff}}4\,\mathbb E_{z,z'}\!\left[
\log^2\frac{s^2\lVert\Delta z\rVert^2}{\lVert f_\theta(z)-f_\theta(z')\rVert_M^2}
\right].
\tag{1'}
$$

**【严格】** 这是代数恒等变换。注意 $s=\sqrt{2\rho\sigma}$ 是"目标等距尺度"，
即损失为零时要求 $\lVert\Delta q\rVert_M=s\lVert\Delta z\rVert$；
它与隐变量的高斯标准差（恒为 1）无关。`docs/paas_math.md` 命题 0.1 已独立验证该换算。

### 1.4 $\lambda_{\rm eff}=(B-1)\lambda$：这是实现约定，不是普适常数

本仓库 `src/romkin/learning/losses.py` 的实现为

```python
loss = jnp.mean(energy) + lam * jnp.sum(repel) / B
```

其中 `repel` 是 $B\times B$ 的**有序样本对**矩阵上的逐对项，对角元恒为 0
（ $\Delta z=0,\operatorname{KE}=0$，两个对数相等）。于是

$$
\lambda\sum_{i\ne j}\mathrm{repel}_{ij}\Big/B
=(B-1)\lambda\cdot\frac1{B(B-1)}\sum_{i\ne j}\mathrm{repel}_{ij},
$$

即在期望意义下

$$
\boxed{\,\lambda_{\rm eff}=(B-1)\lambda\,}
$$

**【严格（对本仓库实现）】**。但必须强调：

> $\lambda_{\rm eff}$ 与 $\lambda$ 的换算系数**完全取决于代码如何对 batch 内样本对求和/取平均**。
> 换一种 reduction（例如先对 $B^2$ 取平均、或只取上三角），系数会变成 $1$、 $(B-1)/2$ 等。
> 理论中出现的所有无量纲量都只依赖 $\lambda_{\rm eff}$；若把它误当作普适常数，
> 预测出的**绝对尺度**会整体偏移，而预测的**整数维度**在某些参数区会改变。

本文统一使用 $\lambda_{\rm eff}$，并在需要数值时注明所采用的约定。

### 1.5 本仓库实现中必须注意的两处细节

1. **$\rho$ 的双重作用**。`src/romkin/learning/decoder.py` 的 decoder 是
   $f_\theta(z;\rho)=\bar q+\rho\cdot g_\theta(z)$，因此 $J_f=\rho J_g$、 $G=\rho^2J_g^\top MJ_g$；
   同时目标尺度 $s^2=2\rho\sigma$。二者对 $\rho$ 的依赖不同。
   E4 实验使用 `schedule="fixed", refine_frac=0.5`，训练后半段 $\rho\equiv1$，
   因此**所有 E4 测量都在 $\rho=1$ 处进行**，此时 $s^2=2\sigma$， $J_f=J_g$。
   训练前半段（ $\rho<1$）的动态不在本文理论覆盖范围内。
2. **对数中的数值稳定常数**。实现使用
   `factor = log(rho*sigma*dz2 + 1e-8) - log(ke + 1e-8)`。
   这把理想的 $\log(s^2/D)$ 截断在 $\log(s^2/\epsilon)$ 之内，
   **会抹掉 §8.4 中秩亏边界的对数发散**。因此 §8.4 的秩下界是关于 $\epsilon\to0$ 理想目标的结果。

---

## 2. 二次势能 + 线性 decoder 的精确目标

### 2.1 势能的二次展开

在平衡点 $q_0$ 附近

$$
E(q_0+x)=E(q_0)+\nabla E(q_0)^\top x+\tfrac12x^\top Kx+O(\lVert x\rVert^3),
\qquad K=\nabla^2E(q_0).
$$

平衡点处 $\nabla E(q_0)=0$，丢掉常数 $E(q_0)$：

$$
\boxed{\,E(q_0+x)\approx\tfrac12x^\top Kx\,}
\tag{2}
$$

- **【严格】** 对 E4 的人工二次系统 `QuadraticSystem`（ $E=\tfrac12q^\top Kq$， $K$ 对角），
  这是**等式**而不是近似，因为 Hessian 处处为 $K$。
- **【近似】** 对真实 FEM 系统，这只是平衡点邻域的局部近似，误差为 $O(\lVert x\rVert^3)$。

### 2.2 Decoder 线性化

取仿射 decoder

$$
f(z)=q_0+Az,\qquad A\in\mathbb R^{N\times d},
$$

Jacobian 为常数 $J_f\equiv A$。定义**隐空间拉回度量**

$$
\boxed{\,G=A^\top MA\,}
\tag{3}
$$

$G\succeq0$；它的特征值衡量"隐空间不同方向产生物理形变的能力"。

**【近似】** 对 MLP decoder 这是局部线性化；**【严格】** 对 E4 的 `n_layers=1` decoder
（`decode` 在单层时不施加 ELU， $f(z)=\bar q+\rho(Wz+b)$）这是精确的仿射映射，
而仿射映射与线性映射只差一个平移， $\Delta q$ 与 $G$ 都不受平移影响。

### 2.3 势能期望

$z\sim\mathcal N(0,I_d)\Rightarrow\mathbb E[zz^\top]=I_d$，故

$$
\mathbb E[E(f(z))]
=\tfrac12\mathbb E\big[z^\top A^\top KAz\big]
=\tfrac12\operatorname{tr}\!\big(A^\top KA\,\mathbb E[zz^\top]\big)
=\tfrac12\operatorname{tr}(A^\top KA).
$$

$$
\boxed{\ \mathcal L_{\rm energy}(A)=\tfrac12\operatorname{tr}(A^\top KA)\ }
\tag{4}
$$

**【严格】**（在 2.1 为等式、2.2 为仿射的前提下）。

### 2.4 等距损失

$\Delta q=A\Delta z$，于是 $\Delta q^\top M\Delta q=\Delta z^\top G\Delta z$。
又 $z,z'$ 独立同分布标准高斯，故 $\Delta z\sim\mathcal N(0,2I_d)$。令 $u=\Delta z/\sqrt2\sim\mathcal N(0,I_d)$，
分子分母中的因子 2 抵消：

$$
\frac{s^2\lVert\Delta z\rVert^2}{\Delta z^\top G\Delta z}
=\frac{s^2u^\top u}{u^\top Gu}.
$$

$$
\boxed{\ \mathcal L_{\rm iso}(A)=\frac14\,\mathbb E_u\!\left[\log^2\frac{s^2u^\top u}{u^\top Gu}\right]\ }
\tag{5}
$$

**【严格】**。

### 2.5 精确目标与"严格/近似"清单

合并 (4)(5)：

$$
\boxed{
\begin{aligned}
\mathcal L(A)
={}&\tfrac12\operatorname{tr}(A^\top KA)\\
&+\frac{\lambda_{\rm eff}}4\,\mathbb E_u\!\left[
\log^2\frac{s^2\,u^\top u}{u^\top A^\top MA\,u}
\right].
\end{aligned}}
\tag{6}
$$

**本节陈述状态清单**

| 步骤 | 状态 | 说明 |
|---|---|---|
| (1) $\to$(1') | **严格** | $s^2=2\rho\sigma$ 的代数换算 |
| $\lambda_{\rm eff}=(B-1)\lambda$ | **严格（依赖实现）** | 换一种 batch reduction 系数即变 |
| (2) 二次势能 | 二次系统**严格** / 真实 FEM **近似** | |
| (3) 线性 decoder | 仿射 decoder **严格** / MLP **近似** | |
| (4) 势能期望 | **严格** | 只用 $\mathbb E[zz^\top]=I_d$ |
| (5) 等距损失 | **严格** | 只用 $\Delta z\sim\mathcal N(0,2I_d)$ |
| (6) 整体 | **严格**（在其前提之下） | 到此为止**未使用任何平均场假设** |

---

## 3. 定理 1：软模态对齐

**这是整个理论的地基。** E4 中"decoder 切空间与最软物理模态主夹角余弦为 1"的观察，
在线性二次模型下是一个可以证明的矩阵分析结论，而不是经验猜测。

### 3.1 质量归一化

令

$$
C=M^{1/2}A,\qquad H=M^{-1/2}KM^{-1/2}.
$$

则 $G=A^\top MA=C^\top C$， $\operatorname{tr}(A^\top KA)=\operatorname{tr}(C^\top HC)$，问题 (6) 等价为

$$
\min_{C}\ \tfrac12\operatorname{tr}(C^\top HC)
+\frac{\lambda_{\rm eff}}4\mathbb E_u\!\left[\log^2\frac{s^2u^\top u}{u^\top C^\top Cu}\right].
\tag{7}
$$

**【严格】** 这只是把非欧氏度量 $M$ 吸收进 $C$，没有引入任何近似。

### 3.2 物理模态分解

$H$ 实对称半正定，作谱分解

$$
H=U\Lambda U^\top,\qquad
\Lambda=\operatorname{diag}(k_1,\dots,k_N),\qquad
0\le k_1\le k_2\le\cdots\le k_N .
$$

定义 $\phi_i=M^{-1/2}U_i$，则

$$
K\phi_i=k_iM\phi_i,\qquad \phi_i^\top M\phi_j=\delta_{ij}.
$$

即经典结构力学中的广义特征值问题。 $k_i$ 越小，单位质量度量形变所需势能越少（越"软"）。

### 3.3 Decoder 的 SVD：等距项只依赖 $G$ 的特征值

对 $C$ 作薄 SVD（ $d\le N$）：

$$
C=P\Sigma V^\top,\quad P^\top P=I_d,\ V^\top V=I_d,\quad
\Sigma=\operatorname{diag}(\sqrt{g_1},\dots,\sqrt{g_d}),
$$

$g_1\ge\cdots\ge g_d\ge0$。于是 $G=C^\top C=V\operatorname{diag}(g_1,\dots,g_d)V^\top$。

势能项：

$$
\operatorname{tr}(C^\top HC)
=\operatorname{tr}(\Sigma P^\top HP\Sigma)
=\sum_{i=1}^d g_i\,p_i^\top Hp_i .
\tag{8}
$$

等距项：标准高斯旋转不变（ $V^\top u\overset{\mathcal D}=u$），故

$$
\mathcal L_{\rm iso}
=\frac14\mathbb E_u\!\left[\log^2\frac{s^2\sum_i u_i^2}{\sum_i g_i u_i^2}\right].
\tag{9}
$$

> **关键结构**：等距项**只依赖度量特征值 $(g_1,\dots,g_d)$，完全不依赖 decoder 在物理空间中的方向 $P$**。
> 因此一旦固定度量谱，就可以**单独**优化物理方向。

**【严格】**。这里用到：(i) $G$ 的谱只由 $\Sigma$ 决定；(ii) 高斯分布的旋转不变性。
第二条是"各向同性高斯隐变量"这一假设的全部用处——若隐变量分布各向异性， $V$ 会进入等距项，定理失效。

### 3.4 迹重排不等式

固定 $g_1\ge\cdots\ge g_d\ge0$，问题化为

$$
\min_{P^\top P=I_d}\sum_{i=1}^d g_i\,p_i^\top Hp_i .
$$

把 $CC^\top$ 的特征值补零为 $(g_1,\dots,g_d,0,\dots,0)$。
由对称矩阵的 von Neumann 迹重排不等式，

$$
\boxed{\ \operatorname{tr}(HCC^\top)\ \ge\ \sum_{i=1}^d k_i g_i\ }
\tag{10}
$$

（较大的 $g_i$ 与较小的 $k_i$ 配对时取等）。等号在 $P=(U_1,\dots,U_d)$ 时取得。

### 3.5 最优 decoder 的形式

$$
C^\star=(U_1,\dots,U_d)\,\Sigma V^\top
\quad\Longrightarrow\quad
\boxed{\ A^\star=(\phi_1,\dots,\phi_d)\,\operatorname{diag}(\sqrt{g_1},\dots,\sqrt{g_d})\,V^\top\ }
\tag{11}
$$

**【严格】**。

> **附注（隐空间方向的不可辨识性）**： $V\in O(d)$ 在目标 (6) 中完全不出现
> （势能项只含 $A^\top KA$，等距项只含 $G$ 的谱）。因此**隐空间坐标系的旋转是目标函数的严格规范自由度**，
> 只有 $G$ 的谱（或 $A$ 的列空间与奇异值）才有物理意义。定理 1 讲的是列空间，不是隐空间坐标。

### 3.6 定理 1 的正式陈述

> **定理 1（线性二次无数据降阶学习的物理谱对齐）**
>
> **假设**：
> 1. 质量矩阵 $M\succ0$；
> 2. 刚度矩阵 $K\succeq0$（来自平衡点处的二次势能 (2)）；
> 3. 隐变量 $z\sim\mathcal N(0,I_d)$（**各向同性**高斯）；
> 4. decoder 为线性/仿射映射 $f(z)=q_0+Az$；
> 5. 训练目标为式 (6)（期望目标，非有限 batch 目标）；
> 6. $d\le N$。
>
> **结论**：对任意固定的非零度量谱 $g_1\ge\cdots\ge g_m>0$（ $g_{m+1}=\cdots=g_d=0$），
> 存在一个使 (6) 最小的 decoder，其像空间满足
>
> $$
> \boxed{\ \operatorname{Im}(A^\star)=\operatorname{span}\{\phi_1,\dots,\phi_m\}\ }
> \tag{12}
> $$
>
> 即**活跃子空间恰好由最软的 $m$ 个物理模态张成**。
>
> **唯一性**：若存在严格谱间隙 $k_m<k_{m+1}$，则最优的 $m$ 维物理子空间**唯一**；
> 若存在重根，最优子空间可能不唯一，但总可以在相应的低刚度特征空间中选取。

**【严格】**（证明即 3.1–3.5）。

**证明要点回顾**：质量归一化把问题变成 $\operatorname{tr}(C^\top HC)$ 与只依赖 $G$ 谱的等距项之和 →
固定 $G$ 的谱后等距项冻结 → 只需最小化 $\operatorname{tr}(HCC^\top)$ → 迹重排不等式给出最小值 $\sum k_ig_i$ →
取等条件即 $P$ 为 $H$ 最低特征向量的排列。

**唯一性的来源**：在迹重排不等式中，若 $k_m<k_{m+1}$ 且所有活跃 $g_i>0$，
则 $H$ 的前 $m$ 个特征向量必须全部被选中且不能被替换，因此 $m$ 维子空间唯一。
（例如 E4 的 `three_soft`： $k=(1,1,1,100,\dots)$， $m=3$ 时 $k_3=1<k_4=100$，子空间唯一，
尽管 $k_1=k_2=k_3$ 三重简并——因为三个简并方向**全部**必须被选中。）

### 3.7 定理 1 不覆盖什么

- **MLP decoder**：定理 1 的结论变成**实验观察**（见 §9.5），不能直接套用。
- **真实非线性 FEM**：只构成平衡点附近的**局部**预测（见 §10）。
- **有限 batch / 有限迭代 / $\epsilon$ 正则**：定理关于期望目标；有限样本目标的最优解可能不同。
- **最优性方向**：定理 1 只说"对固定度量谱，存在这样的最优 decoder"；
  它**不**说全局最优解一定取这一形式——但由于等距项与 $P$ 无关，
  对任意 $A$ 都可以在不改变 $G$ 的前提下把 $P$ 换成 $(U_1,\dots,U_d)$ 而不增加损失，
  所以全局最优解**总可以**取这一形式。**这一点是严格的。**

---

## 4. 精确谱约化

把 (10) 代入 (6)， $A\in\mathbb R^{N\times d}$ 的矩阵优化**精确地**约化为 $d$ 维谱优化：

$$
\boxed{
\begin{aligned}
\min_{\mathbf g\ge0,\ \mathbf g\ne0}\ \mathcal F(\mathbf g)
={}&\tfrac12\sum_{i=1}^d k_i g_i\\
&+\frac{\lambda_{\rm eff}}4\,\mathbb E_u\!\left[
\log^2\frac{s^2\sum_{i=1}^d u_i^2}{\sum_{i=1}^d g_i u_i^2}
\right].
\end{aligned}}
\tag{13}
$$

其中最优谱按**降序** $g_1\ge\cdots\ge g_d$ 与**升序**刚度 $k_1\le\cdots\le k_d$ 配对。

**【严格】**（这是精确约化，不是平均场近似）。

**规模对比**： $N=30{,}000$、 $d=8$ 时，优化变量从 $240{,}000$ 个降到 $8$ 个。
注意：这**不等同于**实际训练加速比，只说明理论问题的自由度。

### 4.1 定理 2：均匀刚度谱的最优解是满秩等尺度

> **定理 2（均匀刚度下的满秩性）**
>
> 在 (13) 的设定下，若 $k_1=\cdots=k_d=k>0$，则全局最优谱满足
> $g_1^\star=\cdots=g_d^\star>0$，从而 $\operatorname{rank}(G^\star)=d$、 $r_{\rm eff}=d$。

**【严格】**。证明：

令 $T=\sum_i g_i$， $p_i=g_i/T$（ $p\in\Delta^{d-1}$）， $r_i=u_i^2/\sum_j u_j^2$，
$Q=\sum_i p_i r_i$， $c(p)=-\mathbb E[\log Q]$， $v(p)=\operatorname{Var}(\log Q)$。
均匀刚度下势能项只依赖 $T$： $\tfrac12\sum k_ig_i=\tfrac12 kT$。
由 §8.6 的尺度-形状分离，固定形状 $p$ 后对 $T$ 的最优值为
$\tfrac{\ell}{4}(w(p)^2+2w(p)+v(p))$，其中
$w(p)=W_0(ks^2e^{c(p)}/\ell)$。

- 由 Jensen： $c(p)=-\mathbb E[\log Q]\ge-\log\mathbb E[Q]=-\log(1/d)=\log d$，
  等号当且仅当 $Q$ 几乎必然为常数。
- $v(p)=\operatorname{Var}(\log Q)\ge0$，等号当且仅当 $Q$ 几乎必然为常数。
- $r\sim\operatorname{Dirichlet}(\tfrac12,\dots,\tfrac12)$ 在单纯形内部有全支撑，
  故 $Q=p^\top r$ 几乎必然为常数 $\iff p_i\equiv1/d$。

由于 $h(w)=w^2+2w$ 在 $w>0$ 上严格递增、 $w$ 关于 $c$ 递增，
目标关于 $c$ 和 $v$ 分别单调递增，而 $p_i=1/d$ **同时**达到两者的下界。
故 $p^\star=(1/d,\dots,1/d)$， $g_i^\star=T^\star/d>0$。 $\square$

> 这条定理直接解释了 E4 中"均匀谱恒为 8.00"的现象（见 §9.2），
> **它是本项目中少数"实验结果由定理完全保证"的例子。**

---

## 5. 等尺度活跃模态近似

### 5.1 假设

在 (13) 上再加一个限制：最优度量谱取**等尺度活跃模态**形式

$$
g_i=\begin{cases}a^2,&i\le m,\\ 0,&i>m,\end{cases}
\tag{14}
$$

即 $G=V\begin{bmatrix}a^2I_m&0\\0&0\end{bmatrix}V^\top$。

> **命名**：这**不是**统计物理中通常意义的平均场理论，更准确的名称是
> **等尺度活跃模态近似（Equal-Scale Active-Mode Approximation）**。
> 它在"活跃模态刚度相同"的系统（如 E4 的 `three_soft`）中非常合理；
> 对连续刚度谱则一般不成立（见 §9.4 与 §11）。

### 5.2 势能项

定义前 $m$ 个最软模态的刚度和 $S_m=\sum_{i=1}^m k_i$：

$$
\boxed{\ \mathcal F_{\rm energy}(m,a)=\tfrac12a^2S_m\ }
\tag{15}
$$

**【限制模型内严格】**。

### 5.3 等距项中的随机变量

(13) 的等距项变为

$$
\mathcal F_{\rm iso}
=\frac14\mathbb E\!\left[\log^2\frac{s^2\sum_{i=1}^d u_i^2}{a^2\sum_{i=1}^m u_i^2}\right].
$$

令

$$
X=\sum_{i=1}^m u_i^2\sim\chi_m^2,\qquad
Y=\sum_{i=m+1}^d u_i^2\sim\chi_{d-m}^2,\qquad X\perp Y,
$$

以及

$$
R:=\frac{X}{X+Y}.
$$

则

$$
\boxed{\ \mathcal F_{\rm iso}(m,a)=\frac14\mathbb E\!\left[\left(\log\frac{s^2}{a^2}-\log R\right)^2\right]\ }
\tag{16}
$$

$R$ 的几何意义：随机隐空间方向的平方长度中，落在活跃子空间内的比例，
即 $R=\lVert P_m u\rVert^2/\lVert u\rVert^2$， $P_m$ 为活跃子空间的正交投影。

### 5.4 Beta–Gamma 关系

$X\sim\operatorname{Gamma}(m/2,2)$， $Y\sim\operatorname{Gamma}((d-m)/2,2)$，
两个独立且**尺度参数相同**的 Gamma 变量满足经典 Beta–Gamma 关系：

$$
\boxed{\ R=\frac{X}{X+Y}\sim\operatorname{Beta}\!\left(\frac m2,\frac{d-m}{2}\right)\ }
\tag{17}
$$

适用 $1\le m<d$。当 $m=d$ 时 $R\equiv1$ 是退化随机变量。

**【严格】**。

### 5.5 一阶矩：Digamma 的来源

设 $\alpha=m/2$， $\beta=(d-m)/2$， $B(\alpha,\beta)=\int_0^1 r^{\alpha-1}(1-r)^{\beta-1}dr$。
对 $\alpha$ 求导并除以 $B$：

$$
\mathbb E[\log R]=\frac{\partial}{\partial\alpha}\log B(\alpha,\beta).
$$

由 $\log B=\log\Gamma(\alpha)+\log\Gamma(\beta)-\log\Gamma(\alpha+\beta)$ 与
$\psi(x)=\frac{d}{dx}\log\Gamma(x)$：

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

### 5.6 二阶矩：Trigamma 的来源

再对 $\alpha$ 求一次导：

$$
\frac{\partial^2}{\partial\alpha^2}\log B(\alpha,\beta)=\operatorname{Var}(\log R).
$$

由 $\psi_1(x)=\psi'(x)$：

$$
\boxed{\ v_m:=\operatorname{Var}(\log R)=\psi_1\!\left(\frac m2\right)-\psi_1\!\left(\frac d2\right)\ }
\tag{20}
$$

**【严格】**。这是精确结果，不含任何渐近展开。

### 5.7 等距损失的闭式

令 $Z=\log(s^2/a^2)-\log R$。则 $\mathbb E[Z]=\log(s^2/a^2)+c_m$， $\operatorname{Var}(Z)=v_m$，
由 $\mathbb E[Z^2]=(\mathbb E Z)^2+\operatorname{Var}(Z)$：

$$
\boxed{\ \mathcal F_{\rm iso}(m,a)=\frac14\left[\left(\log\frac{s^2}{a^2}+c_m\right)^2+v_m\right]\ }
\tag{21}
$$

### 5.8 修正后的等尺度目标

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

**【限制模型内严格】**：在等尺度族 (14) 内，(22) 与 (13) **完全等价**，没有额外近似。

### 5.9 对原实现方差项的诊断与修正

本项目早期实现（以及 `docs/findings.md` 早期版本引用的公式）使用

$$
v_m^{\rm old}=\psi_1(d/2)+\psi_1(m/2),
$$

即**加号**。正确结果是**减号** $v_m=\psi_1(m/2)-\psi_1(d/2)$。

**错误来源**：把 $\log X$ 与 $\log(X+Y)$ 当作独立。 $X$ 本身就是 $X+Y$ 的组成部分，
显然不能视为独立。正确的协方差为

$$
\operatorname{Cov}\big(\log X,\log(X+Y)\big)=\psi_1(d/2),
$$

于是

$$
\operatorname{Var}\big(\log(X+Y)-\log X\big)
=\psi_1(d/2)+\psi_1(m/2)-2\psi_1(d/2)
=\psi_1(m/2)-\psi_1(d/2).
$$

**影响评估（关键）**：

$$
F_{\rm old}(m,a)-F(m,a)
=\frac{\lambda_{\rm eff}}4\big[\,2\psi_1(d/2)\,\big]
=\frac{\lambda_{\rm eff}}2\,\psi_1(d/2).
$$

在固定 $d,\lambda_{\rm eff}$ 时，该差值**与 $(m,a)$ 无关**。因此

$$
\boxed{\ \arg\min_{m,a}F_{\rm old}=\arg\min_{m,a}F\ }
$$

**结论**：修正只改变**绝对损失值**，不改变最优 $m^\star$ 与 $a^\star$，
因此**不推翻** E4 现有的整数维度预测。但它会影响：
(i) 不同 $d$ 之间的理论损失比较（因为 $\psi_1(d/2)$ 随 $d$ 变化）；
(ii) 任何依赖绝对损失值的诊断。

**数值核对（ $d=8$）**：

| $m$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $c_m$ | 3.21963 | 1.83333 | 1.21963 | 0.83333 | 0.55296 | 0.33333 | 0.15296 | 0 |
| $v_m$（修正） | 4.65098 | 1.36111 | 0.65098 | 0.36111 | 0.20654 | 0.11111 | 0.04654 | **0** |
| $v_m^{\rm old}$ | 5.21863 | 1.92876 | 1.21863 | 0.92876 | 0.77418 | 0.67876 | 0.61418 | **0.56765** |
| 差值 | 0.56765 | 0.56765 | 0.56765 | 0.56765 | 0.56765 | 0.56765 | 0.56765 | 0.56765 |

差值恒为 $2\psi_1(4)=0.567646$。

**一致性检查（ $m=d$）**：当 $m=d$ 时 $R\equiv1$， $\log R\equiv0$，方差**必须为零**。
修正公式给出 $v_d=\psi_1(d/2)-\psi_1(d/2)=0$ ✓；
原公式给出 $v_d^{\rm old}=2\psi_1(d/2)\ne0$ ✗。
这一检查是独立于迹重排不等式的**物理一致性判据**： $m=d$ 时 decoder 是满秩等尺度映射，
随机方向上不存在不可消除的尺度涨落。

> **实现状态**：`scripts/e4_analytic_spectrum.py` 的 `predict()` **已经**使用修正后的
> $v_m=\psi_1(m/2)-\psi_1(d/2)$ 与 Lambert $W$ 闭式。详见附录 A。

### 5.10 两类失真的物理解释

(21) 中的两项对应两类不同的等距失真：

1. **平均尺度失真** $\big(\log(s^2/a^2)+c_m\big)^2$：可以通过调整整体尺度 $a$ **完全补偿**。
   $c_m=\psi(d/2)-\psi(m/2)$ 是"活跃维度越少、随机方向被投影压缩得越严重"的平均对数偏置。
2. **方向性随机失真** $v_m=\psi_1(m/2)-\psi_1(d/2)\ge0$：**无法通过统一缩放消除**。
   它度量"丢失维度带来的随机方向涨落"。

> $v_m>0$ 正是训练目标**不愿意无限制地坍缩到一个物理模态**的数学原因：
> 坍缩会抬高 $v_m$（ $m=1$ 时 $v_1=4.65$），而多开一个模态会降低 $v_m$，
> 代价是势能项 $\tfrac12a^2S_m$ 上升。

---

## 6. Lambert $W$ 闭式最优尺度与闭式维度预测

### 6.1 变量替换

令 $t=a^2$， $b_m=s^2e^{c_m}$， $\ell=\lambda_{\rm eff}>0$：

$$
\boxed{\ F_m(t)=\tfrac12S_mt+\frac{\ell}{4}\left(\log^2\frac{b_m}{t}+v_m\right)\ }
\tag{23}
$$

### 6.2 一阶条件

$$
\frac{dF_m}{dt}=\tfrac12S_m-\frac{\ell}{2t}\log\frac{b_m}{t}=0
\quad\Longrightarrow\quad
\boxed{\ \frac{S_mt}{\ell}=\log\frac{b_m}{t}\ }
\tag{24}
$$

两边取指数： $t\exp(S_mt/\ell)=b_m$；两边乘 $S_m/\ell$：

$$
\frac{S_mt}{\ell}\exp\!\left(\frac{S_mt}{\ell}\right)=\frac{S_mb_m}{\ell}.
$$

### 6.3 Lambert $W$ 闭式

由 $W(x)e^{W(x)}=x$（ $W_0$ 为主分支），当 $S_m>0$ 时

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

**【限制模型内严格】**。

### 6.4 全局最优性（严格凸性论证）

令 $x=\log t$，则

$$
F_m(x)=\tfrac12S_me^x+\frac{\ell}{4}\big((\log b_m-x)^2+v_m\big),
$$

$$
\frac{d^2F_m}{dx^2}=\tfrac12S_me^x+\frac{\ell}{2}>0 .
$$

因此 $F_m$ 关于 $x$ **严格凸**；又 $x\to+\infty$ 时 $F_m\to\infty$（ $S_m>0$），
$x\to-\infty$ 时 $F_m\to\infty$（对数平方项），故驻点唯一且是**全局最优尺度**。

> 这比原实现的 `minimize_scalar` 数值搜索更强：等尺度模型内**不需要迭代优化**。
> $S_m=0$ 时 $F_m(x)=\frac{\ell}{4}((\log b_m-x)^2+v_m)$ 同样严格凸，最优 $x=\log b_m$。

### 6.5 最优损失与闭式维度预测

记 $w_m=W_0\!\big(S_ms^2e^{c_m}/\ell\big)$。由 (24)， $\log(b_m/t_m^\star)=w_m$，
且 $t_m^\star=\ell w_m/S_m$，代回：

$$
F_m^\star=\tfrac12S_m\frac{\ell}{S_m}w_m+\frac{\ell}{4}(w_m^2+v_m)
=\boxed{\ \frac{\ell}{4}\big(w_m^2+2w_m+v_m\big)\ }
\tag{27}
$$

于是**最优活跃维度**

$$
\boxed{\ m^\star=\arg\min_{1\le m\le d}\ \big(w_m^2+2w_m+v_m\big)\ }
\tag{28}
$$

展开所有变量：

$$
\boxed{
\begin{aligned}
m^\star&=\arg\min_{1\le m\le d}\big(w_m^2+2w_m+v_m\big),\\
w_m&=W_0\!\left(\frac{2\rho\sigma\,S_m}{\lambda_{\rm eff}}\,
e^{\,\psi(d/2)-\psi(m/2)}\right),\\
S_m&=\sum_{i=1}^m\omega_i^2,\qquad
v_m=\psi_1(m/2)-\psi_1(d/2).
\end{aligned}}
\tag{28'}
$$

**输入**： $\{k_i\}$、 $d$、 $\lambda_{\rm eff}$、 $\rho$、 $\sigma$。
**不需要**训练神经网络，**不需要**生成仿真轨迹；算完刚度谱后只需枚举 $d$ 个候选维度。

**状态**：(28) 是**等尺度族内的全局最优**（对 $a$ 严格凸 + 对 $m$ 枚举），
**不是**完整谱问题 (13) 的全局最优。

### 6.6 相邻维度的比较：增加一个模态何时有利

令 $h(w)=w^2+2w$，

$$
\Delta F_m=F_{m+1}^\star-F_m^\star
=\boxed{\ \frac{\ell}{4}\big(h(w_{m+1})-h(w_m)+v_{m+1}-v_m\big)\ }
\tag{29}
$$

Trigamma 单调递减，故 $v_{m+1}<v_m$：增加活跃维度**一定**降低方向性随机失真。
从 $m$ 增到 $m+1$ 有利当且仅当

$$
\boxed{\ h(w_{m+1})-h(w_m)<v_m-v_{m+1}\ }
\tag{30}
$$

- 左边：重新优化尺度之后，势能与平均尺度失真构成的**联合代价变化**；
- 右边：增加维度带来的**不可消除方向失真减少量**。

> 这比"多一个模态会增加能量"更准确，因为增加模态后最优尺度 $a_m^\star$ 也会变化。
> **注意**：相邻维度的局部比较不足以确定全局最优，实际仍应枚举全部 $m$。

**示例（E4 `three_soft`， $k=(1,1,1,100,\dots)$）**： $S_3=3$， $S_4=103$，
刚度和跳升 $34$ 倍；而方差改善仅 $v_3-v_4=\psi_1(1.5)-\psi_1(2)\approx0.2899$。
联合代价远超收益，故最优模型只用 3 个模态。

---

## 7. 无量纲控制参数

### 7.1 $\eta$ 与 $\chi_i$

由 (28')， $w_m=W_0(\eta S_me^{c_m})$，其中

$$
\boxed{\ \eta:=\frac{2\rho\sigma}{\lambda_{\rm eff}}\ }
\tag{31}
$$

真正无量纲的量是

$$
\boxed{\ \chi_i:=\eta k_i=\frac{2\rho\sigma\,k_i}{\lambda_{\rm eff}}\ }
$$

即"物理刚度"与"等距目标尺度 + 损失权重"组合后的相对代价。

### 7.2 归一化谱问题

令 $g_i=s^2x_i$，代入 (13) 并除以 $\ell/4$：

$$
\boxed{\ \frac4\ell\,\mathcal F(s^2\mathbf x)
=2\sum_i\chi_ix_i+\mathbb E_u\!\left[
\log^2\frac{\sum_i u_i^2}{\sum_i x_iu_i^2}\right]\ }
\tag{32}
$$

**【严格】**。因此**最优归一化谱 $\mathbf x^\star$ 只依赖 $\{\chi_i\}$**，
绝对尺度则由 $g^\star=s^2x^\star$ 给出。

### 7.3 两个等价性（精确陈述）

由于 $\chi_i=\dfrac{2\rho\sigma}{\lambda_{\rm eff}}k_i$：

1. **增大 $\sigma$ 等价于按比例减小 $\lambda_{\rm eff}$**。
   $\sigma\to c\sigma$ 时 $\chi_i\to c\chi_i$； $\lambda_{\rm eff}\to\lambda_{\rm eff}/c$ 时同样 $\chi_i\to c\chi_i$。
   二者给出**完全相同**的归一化谱问题 (32)，因而 $m^\star$、归一化谱形状 $p^\star$、 $r_{\rm eff}$ 都不变。
2. **整体增大材料刚度等价于按比例增大 $\sigma$**。
   $k_i\to ck_i$ 时 $\chi_i\to c\chi_i$； $\sigma\to c\sigma$ 时同样 $\chi_i\to c\chi_i$。

> **等价性的正确读法**：等价的是"两种操作各自单独施加时的效果相同"，
> 而不是"同时做 $\sigma\to c\sigma$ 与 $\lambda_{\rm eff}\to\lambda_{\rm eff}/c$ 会保持不变"
> （后者会使 $\chi_i\to c^2\chi_i$）。**真正的不变量是 $\eta=2\rho\sigma/\lambda_{\rm eff}$**。
> 换言之： $\sigma$ 与 $\lambda_{\rm eff}$ 必须**同乘**同一常数才保持 $\chi_i$ 不变。

### 7.4 可检验预测

> **预测 P1（标度律）**：固定刚度谱 $\{k_i\}$ 与 $d$，只要保持 $\sigma/\lambda_{\rm eff}$ 不变
> （等价地 $\eta$ 不变），则**归一化度量谱 $p^\star=g^\star/\sum g^\star$ 与熵有效秩 $r_{\rm eff}$ 完全相同**；
> 绝对尺度 $\operatorname{tr}(G)$ 随 $\sigma$ 变化。

> **预测 P2（刚度标度）**：把整个刚度谱乘以 $c$，与把 $\sigma$ 乘以 $c$，
> 应产生相同的归一化谱与有效秩。

具体设计（固定 $\rho$ 与 batch 归一化方式）：

| 实验 | $\lambda$ | $\sigma$ | $\sigma/\lambda$ | $\eta=2\sigma/\lambda_{\rm eff}$ |
|---|---:|---:|---:|---:|
| A | 0.5 | 0.01 | 0.02 | $1.29\times10^{-3}$ |
| B | 1 | 0.02 | 0.02 | $1.29\times10^{-3}$ |
| C | 2 | 0.04 | 0.02 | $1.29\times10^{-3}$ |
| D | 4 | 0.08 | 0.02 | $1.29\times10^{-3}$ |
| E | 8 | 0.16 | 0.02 | $1.29\times10^{-3}$ |

（ $\lambda_{\rm eff}=31\lambda$， $\rho=1$。）

### 7.5 现有 E4 数据**没有**覆盖该预测

E4 网格为 $\lambda\in\{0.5,8\}$、 $\sigma\in\{10^{-3},10^{-2},10^{-1},1,10\}$。
对应 $\eta$：

| | $\sigma=10^{-3}$ | $10^{-2}$ | $10^{-1}$ | $1$ | $10$ |
|---|---:|---:|---:|---:|---:|
| $\lambda=0.5$ | $1.29\!\times\!10^{-4}$ | $1.29\!\times\!10^{-3}$ | $1.29\!\times\!10^{-2}$ | $1.29\!\times\!10^{-1}$ | $1.29$ |
| $\lambda=8$ | $8.06\!\times\!10^{-6}$ | $8.06\!\times\!10^{-5}$ | $8.06\!\times\!10^{-4}$ | $8.06\!\times\!10^{-3}$ | $8.06\!\times\!10^{-2}$ |

两行的 $\eta$ 值相差约 $1.6$ 倍，**网格中不存在 $\eta$ 精确相等的配对**。
因此 **P1/P2 目前是未被直接检验的理论预测**。
（弱证据：把 `three_soft` 的实测 $r_{\rm eff}$ 按 $\eta$ 排序，
得到 $\eta=8.06\!\times\!10^{-6}\!\to\!8.00$、 $8.06\!\times\!10^{-5}\!\to\!7.90$、
$1.29\!\times\!10^{-4}\!\to\!7.79$、 $8.06\!\times\!10^{-4}\!\to\!5.25$、
$1.29\!\times\!10^{-3}\!\to\!4.27$、 $8.06\!\times\!10^{-3}\!\to\!3.00$、
$1.29\!\times\!10^{-2}\!\to\!3.00$，单调且跨 $\lambda$ 无明显分裂，
与" $r_{\rm eff}$ 只是 $\eta$ 的函数"相容；但这不是直接检验。）

---

## 8. 完整谱理论

去掉等尺度假设，直接优化 $(g_1,\dots,g_d)$。

### 8.1 Dirichlet 表示

回到 (13)。定义

$$
r_i=\frac{u_i^2}{\sum_j u_j^2},\qquad r_i\ge0,\ \sum_i r_i=1 .
$$

由于 $u_i^2$ 是独立 Gamma 变量，

$$
\boxed{\ \mathbf r\sim\operatorname{Dirichlet}\!\left(\tfrac12,\dots,\tfrac12\right)\ }
\tag{33}
$$

令 $D(\mathbf g,\mathbf r)=\sum_i g_ir_i$，则

$$
\boxed{\ \mathcal F(\mathbf g)
=\tfrac12\mathbf k^\top\mathbf g
+\frac{\ell}{4}\,\mathbb E_{\mathbf r}\!\left[\log^2\frac{s^2}{\mathbf g^\top\mathbf r}\right]\ }
\tag{34}
$$

**【严格】**。这是完整谱理论最简洁的形式：
**线性二次无数据学习问题 = Dirichlet 分布下的谱优化问题。**

### 8.2 一阶条件与 KKT

令 $h=\log(s^2/D)$，则 $\partial h/\partial g_i=-r_i/D$，故

$$
\boxed{\ \frac{\partial\mathcal F}{\partial g_i}
=\frac12\left(k_i-\ell\,\mathbb E_{\mathbf r}\!\left[\frac{r_i}{D}\log\frac{s^2}{D}\right]\right)\ }
\tag{35}
$$

对活跃模态 $g_i^\star>0$，驻点条件

$$
\boxed{\ k_i=\ell\,\mathbb E_{\mathbf r}\!\left[\frac{r_i}{D^\star}\log\frac{s^2}{D^\star}\right]\ }
\tag{36}
$$

物理解释：**边际物理能量代价 = 边际等距改善收益**。

约束 $g_i\ge0$ 的 KKT 条件（拉格朗日函数 $\mathscr L=\mathcal F-\sum\mu_ig_i$）：

$$
\boxed{
\begin{cases}
k_i=\ell\,\mathbb E\!\left[\dfrac{r_i}{D^\star}\log\dfrac{s^2}{D^\star}\right],&g_i^\star>0,\\[6pt]
k_i\ge\ell\,\mathbb E\!\left[\dfrac{r_i}{D^\star}\log\dfrac{s^2}{D^\star}\right],&g_i^\star=0.
\end{cases}}
\tag{37}
$$

**状态：【必要条件】**。两点必须强调：

1. **秩亏边界上不能无条件使用有限梯度形式的 KKT**：在 $g_i^\star=0$ 的边界上，
   (35) 中的期望可能发散（正是 §8.4 的机制），此时应直接分析**单侧方向导数**。
2. (36)(37) 只是**局部最优的必要条件**，一般情况下不是全局最优的充分条件。

### 8.3 Hessian 与局部凸区域

$$
\boxed{\ \frac{\partial^2\mathcal F}{\partial g_i\partial g_j}
=\frac{\ell}{2}\,\mathbb E\!\left[\frac{r_ir_j}{D^2}
\left(1+\log\frac{s^2}{D}\right)\right]\ }
\tag{38}
$$

若对所有随机方向都有 $D\le e s^2$（一个简单充分条件是 $\max_i g_i\le e s^2$），
则 $1+\log(s^2/D)\ge0$，Hessian 半正定。

> **状态**：目标函数在 $\max_i g_i\le e s^2$ 这一**凸区域**内是凸的；
> 但在整个非负正交象限上**不能**断言全局凸。完整谱问题的全局最优性仍是开放问题。

### 8.4 秩亏边界的发散与 $\operatorname{rank}(G^\star)\ge\min(3,d)$

这是完整谱模型的一个新推论，**不是**此前实验已经验证的结论。

考虑秩为 $m$ 的等尺度候选解 $g_1=\cdots=g_m=t>0$， $g_{m+1}=\cdots=g_d=0$。
令 $R=\sum_{i=1}^m r_i$，则 $D=tR$， $R\sim\operatorname{Beta}(m/2,(d-m)/2)$。
对非活跃模态 $j>m$，由 Dirichlet 对称性 $\mathbb E[r_j\mid R]=(1-R)/(d-m)$，故

$$
\mathbb E\!\left[\frac{r_j}{D}\log\frac{s^2}{D}\right]
=\frac{1}{t(d-m)}\,\mathbb E\!\left[\frac{1-R}{R}
\left(\log\frac{s^2}{t}-\log R\right)\right].
\tag{39}
$$

**发散性**：Beta 密度在 $R\to0$ 附近满足 $p(R)\propto R^{m/2-1}$，
故 (39) 的被积函数在零点附近的行为是 $R^{m/2-2}(-\log R)$，
而 $\int_0^\epsilon R^{m/2-2}(-\log R)\,dR$ 收敛当且仅当

$$
\frac m2-2>-1\quad\Longleftrightarrow\quad \boxed{m>2}.
$$

因此 $m=1$ 或 $m=2$ 时，**激活一个原本为零的模态的边际等距收益发散**。

> **推论（秩下界）**：对 $d\ge3$、有限物理刚度、正等距权重、无数值截断的**理想期望损失**，
> 精确秩为 1 或 2 的谱**无法成为局部最优解**——给某个零特征值增加一个足够小的正值，
> 可以获得超过有限能量代价的等距收益。因此
>
> $$
> \boxed{\ \operatorname{rank}(G^\star)\ge\min(3,d)\ }
> \tag{40}
> $$
>
> 这里的 rank 是**严格数学秩**，不是熵有效秩，也不是按数值阈值计算的数值秩。

**推广到非等尺度活跃谱**：由于 $g_{\min}R\le D\le g_{\max}R$，
零点附近积分具有**相同的收敛阶**，因此发散结论对活跃尺度不完全相等的情况同样成立。

**状态：【严格（在理想假设下）】**。前提条件必须写清：
$d\ge3$；所有 $k_i$ 有限； $\ell>0$； $s^2>0$；目标是**连续期望** (34)，
**不含** $\epsilon$ 正则、不含有限 batch 截断、不含浮点下溢。

> **为什么 E4 中还会出现 $r_{\rm eff}=2.16$？** 因为 $r_{\rm eff}\ne\operatorname{rank}(G)$。
> 例如 $g=(1,1,0.01,0,\dots)$ 的严格秩为 3，但熵有效秩接近 2。
> 实测（`geometric`， $\lambda=0.5,\sigma=10$）：
> $g=(17.163,5.916,1.365,0.0766,0,0,0,0)$， $r_{\rm eff}=2.16$，
> **严格秩为 4 $\ge3$**，与 (40) 一致。
> 实际训练还可能因有限 batch、对数中的数值稳定常数（ $\epsilon=10^{-8}$）、
> 有限浮点精度、优化停止条件、非线性 decoder 而改变或掩盖该发散性质。

> **重要限定**：这条推论**不能**用来解释"双稳态杆的有效秩 2.9"等具体实验数值；
> 它只说明秩 1、2 的精确解在理想模型下不是局部最优。

### 8.5 激活阈值（ $m>2$）

对 $R\sim\operatorname{Beta}(\alpha,\beta)$（ $\alpha=m/2,\ \beta=(d-m)/2$， $m>2$）：

$$
\mathbb E\!\left[\frac{1-R}{R}\right]=\frac{\beta}{\alpha-1},
\qquad
\mathbb E\!\left[\frac{1-R}{R}(-\log R)\right]
=\frac{\beta}{\alpha-1}\big(\psi(\alpha+\beta)-\psi(\alpha-1)\big).
$$

代回 (39)：

$$
\boxed{\ \mathbb E\!\left[\frac{r_j}{D}\log\frac{s^2}{D}\right]
=\frac{1}{t(m-2)}
\left(\log\frac{s^2}{t}+\psi(d/2)-\psi(m/2-1)\right)\ }
\tag{41}
$$

利用 $\psi(x+1)=\psi(x)+1/x$ 与 $\log(s^2/t)+c_m=w_m$：

$$
\boxed{\ \mathbb E\!\left[\frac{r_j}{D}\log\frac{s^2}{D}\right]
=\frac{w_m+2/(m-2)}{t(m-2)}\ }
\tag{42}
$$

于是，等尺度候选解的一个非活跃模态 $j>m$ **不具有一阶激活收益**的条件为

$$
\boxed{\ k_j\ \ge\ \frac{\ell}{t_m^\star(m-2)}\left(w_m+\frac{2}{m-2}\right)\ }
\tag{43}
$$

再用 $t_m^\star=\ell w_m/S_m$（ $S_m>0$）：

$$
\boxed{\ k_j\ \ge\ \frac{S_m}{m-2}\left(1+\frac{2}{(m-2)w_m}\right)\ }
\tag{44}
$$

**状态：【必要条件】**。这是明确的**刚度激活阈值**：
它分析的是"一个被丢弃的模态从零开始获得无穷小尺度时，是否能降低原始期望损失"，
与枚举整数 $m$ 的等尺度模型是两个不同的判据。
它只检查了**非活跃方向**的局部稳定性，还需要检查活跃模态之间重新分配尺度的方向，以及全局最优性。

### 8.6 尺度–形状分离

令 $T=\sum_i g_i$， $p_i=g_i/T$（ $p\in\Delta^{d-1}$），并定义

$$
Q=\sum_i p_ir_i,\qquad
\bar k(p)=\sum_i k_ip_i,\qquad
c(p)=-\mathbb E[\log Q],\qquad
v(p)=\operatorname{Var}(\log Q).
$$

则 (34) 精确地写成

$$
\boxed{
\mathcal F(T,\mathbf p)
=\tfrac12T\bar k(\mathbf p)
+\frac{\ell}{4}\left[\left(\log\frac{s^2}{T}+c(\mathbf p)\right)^2+v(\mathbf p)\right]
}
\tag{45}
$$

**【严格】**。这个形式与等尺度模型 (22) **完全同构**，因此对任意固定形状 $p$，
整体尺度同样有 Lambert $W$ 闭式：

$$
\boxed{\ T^\star(\mathbf p)
=\frac{\ell}{\bar k(\mathbf p)}\,W_0\!\left(\frac{\bar k(\mathbf p)s^2e^{c(\mathbf p)}}{\ell}\right)\ }
\tag{46}
$$

（ $\bar k=0$ 时取极限 $T^\star=s^2e^{c(p)}$。）

记 $w(p)=W_0\big(\bar k(p)s^2e^{c(p)}/\ell\big)$，消去整体尺度后得到**最终形式**：

$$
\boxed{\ \min_{\mathbf p\in\Delta^{d-1}}\ \frac{\ell}{4}\big(w(\mathbf p)^2+2w(\mathbf p)+v(\mathbf p)\big)\ }
\tag{47}
$$

**【严格】**。至此，整个线性二次系统的无数据学习问题被约化为
**$d-1$ 维概率单纯形上的谱形状优化问题**，不再需要"所有活跃模态等尺度"的假设。

> **等尺度模型在单纯形中的位置**：平均场只搜索 $d$ 个特殊顶点
> $\mathbf p^{(m)}=(\underbrace{1/m,\dots,1/m}_{m},0,\dots,0)$。
> 对这些点， $c(p^{(m)})=c_m+\log m$、 $v(p^{(m)})=v_m$、 $\bar k(p^{(m)})=S_m/m$，
> 代回 (46) 得 $T^\star=mt_m^\star$，与 §6 完全一致。

### 8.7 熵有效秩： $m$ 与 $r_{\rm eff}$ 不是同一个量

$$
\boxed{\ r_{\rm eff}=\exp\!\left(-\sum_{i=1}^d p_i\log p_i\right)\ }
\tag{48}
$$

（约定 $0\log0=0$。）若 $p_i=1/m\ (i\le m)$ 则 $r_{\rm eff}=m$。一般情况下

$$
\boxed{\ 1\le r_{\rm eff}\le\operatorname{rank}(G)\le d\ }
\tag{49}
$$

> **关键区分**：等尺度模型预测的是整数 $m^\star$；实验测的是熵有效秩 $r_{\rm eff}$。
> 二者**只有在活跃模态完全等尺度时相等**。
> 完整谱理论真正应当预测的是**形状 $\mathbf p^\star$**，
> 由此可同时给出 $r_{\rm eff}$、 $\operatorname{rank}(G)$、 $\operatorname{tr}(G)$、条件数与平均势能。

---

## 9. 与实验的对应关系

### 9.1 数据来源与口径

- 原始结果：`runs/e4/results_{0..5}of6.json`（60 行：3 系统 × 2 维 × 2 $\lambda$ × 5 $\sigma$ × 2 decoder）。
  本节表格取 `decoder == "linear"`（即 `n_layers=1`，仿射 decoder）的 30 行。
- 报告口径：`docs/findings.md` 第 8、9 节。
- E4 配置：`d=8`，`batch_size=32`，`n_iters=60000`，`schedule="fixed", refine_frac=0.5`（末段 $\rho=1$），
  `eval_seed=2027`，`val_size=64`。
- 三个解析系统（`src/romkin/physics/analytic.py`）的刚度谱（ $M=I$， $K=\operatorname{diag}(k)$）：
  `uniform` $=(1,\dots,1)$；`three_soft` $=(1,1,1,100,100,100,100,100)$；
  `geometric` $=2^{0..7}=(1,2,4,8,16,32,64,128)$。

> **注意**：这三个系统 $M=I$ 且 $K$ 对角，物理模态就是坐标轴。
> 这使得"模态对齐"实验退化成一个"选了哪些坐标轴"的问题（见 §9.5 的证据强度说明）。

### 9.2 均匀谱恒为 8.00 —— **由定理 2 保证**

| 系统 | $\lambda$ | $\sigma=10^{-3}$ | $10^{-2}$ | $10^{-1}$ | $1$ | $10$ |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 0.5 | 8.000 / 8 | 7.999 / 8 | 7.999 / 8 | 7.997 / 8 | 7.996 / 8 |
| uniform | 8.0 | 7.999 / 8 | 8.000 / 8 | 8.000 / 8 | 8.000 / 8 | 7.999 / 8 |

（每格为「实测 $r_{\rm eff}$ / 理论 $m^\star$」。）

**对应理论**：**定理 2**（§4.1）——均匀刚度下全局最优谱是满秩等尺度，故 $r_{\rm eff}=d=8$。
这是**定理保证**的结论，**不是**拟合结果；实测的 $7.996$– $8.000$ 与定理一致。
注意实测谱并非严格相等（例如 $\lambda=0.5,\sigma=1$ 时为
$1.170,1.144,1.144,1.118,1.106,1.098,1.074,1.074$，离散约 $9\%$），
这是有限迭代 + 优化噪声；**定理断言的是最优解，不是训练终点**。

### 9.3 三软五硬收敛到 3.00 —— **等尺度模型的预测 + 实验确认**

| 系统 | $\lambda$ | $\sigma=10^{-3}$ | $10^{-2}$ | $10^{-1}$ | $1$ | $10$ |
|---|---:|---:|---:|---:|---:|---:|
| three_soft | 0.5 | 7.79 / 8 | **4.27 / 3** | 3.00 / 3 | 3.00 / 3 | 3.00 / 3 |
| three_soft | 8.0 | 8.00 / 8 | 7.90 / 8 | **5.25 / 3** | 3.00 / 3 | 3.00 / 3 |

- 10 格中理论预测 $m^\star=3$ 的有 7 格，其中 **5 格实测恰为 3.00**。
- 实测谱（ $\lambda=0.5,\sigma=1$）： $g=(3.481,3.454,3.381,\sim10^{-6},\dots)$，
  即**恰好 3 个活跃模态，尺度相差 $<3\%$**——等尺度假设在此高度成立。
- **两格例外**（ $\lambda=0.5,\sigma=10^{-2}$ 得 4.27； $\lambda=8,\sigma=10^{-1}$ 得 5.25）
  见 §11.1。

**对应理论**：等尺度模型 (28) 的**限制模型内全局最优** + 定理 1（活跃子空间为最软 3 个模态）。
**不是定理保证的"精确秩为 3"**：完整谱理论只保证 $\operatorname{rank}\ge3$（§8.4），
(28) 的 $m^\star=3$ 是在等尺度族内的最优，整数 3 与实测 $r_{\rm eff}$ 的吻合属于**模型预测被实验确认**。

### 9.4 连续谱 5 个 $\sigma$ 全部吻合 —— **模型预测，非定理**

| 系统 | $\lambda$ | $\sigma=10^{-3}$ | $10^{-2}$ | $10^{-1}$ | $1$ | $10$ |
|---|---:|---:|---:|---:|---:|---:|
| geometric | 0.5 | 7.89 / 8 | 6.04 / 6 | 3.89 / 4 | 2.61 / 3 | 2.16 / 2 |
| geometric | 8.0 | 8.00 / 8 | 7.93 / 8 | 6.44 / 6 | 4.20 / 4 | 2.77 / 3 |

最大偏差 $0.39$（`geometric`， $\lambda=0.5,\sigma=1$）。

**必须澄清三点**：

1. 整数 $m^\star$ 与熵有效秩 $r_{\rm eff}$ **不是同一个物理量**（§8.7）。
   "吻合"是指数值接近，**不是**理论预测了 $r_{\rm eff}$。
2. 实测谱**明显不等尺度**： $\lambda=0.5,\sigma=0.1$ 时
   $g=(0.560,0.448,0.274,0.141,0.035,0,0,0)$，最大/最小活跃特征值之比 $16$。
   这正是等尺度假设在连续谱下失效的直接证据，也是完整谱理论 (47) 存在的理由。
3. 该系统的实测 $r_{\rm eff}$ 与 $m^\star$ 的偏差方向（多数格 $r_{\rm eff}<m^\star$）
   与"等尺度模型用一个平均尺度替代递减谱"导致的偏差一致，但**未做定量误差分析**。

### 9.5 主夹角余弦全为 1.000000 —— **定理 1 的实验对应，但证据强度有限**

`docs/findings.md` 第 9 节报告：三个系统（分别取 $m=3,5,8$）中
decoder 切空间与最软 $m$ 个物理模态的主夹角余弦全部为 $1.000000$。

**对应理论**：**定理 1**（式 (12)），在线性二次模型下是严格结论。

**证据强度说明（必须如实记录）**：

- 这是**【实验观察】**，其原始数据**未在 `runs/` 中留存**（`runs/e4` 的 JSON 中没有主夹角字段，
  各分片日志中也没有）。要引用该结论，应重新运行测量并保存原始数组。
- E4 的三个系统 $M=I$、 $K$ 对角，物理模态就是坐标轴，因此"主夹角余弦为 1"
  等价于"decoder 的列空间恰好由最软 $m$ 个坐标轴张成"。
  这**仍然**是一个非平凡的检验（它排除了"decoder 用任意方向但尺度恰好补偿"的可能），
  但它**没有**检验简并/近简并情形下的子空间选择，也没有检验非对角 $M$、非对角 $K$ 的情形。
- `scripts/verify_analytic.py` 中的另一处检验只断言最大主夹角 $<0.3\ \text{rad}$（ $\cos>0.955$），
  判据远弱于"余弦为 1"，两者不应混用。
- 对 MLP decoder，模态对齐是**实验观察**，不能套用定理 1。

### 9.6 绝对尺度 $a^2$ 的核对（本次整理新增的只读数值核对）

> **方法说明**：以下三小节（9.6–9.8）是在撰写本文档时对**已存储的** `runs/e4/results_*.json`
> 做的**只读**数值核对（纯 Python / NumPy 计算，未训练、未修改任何文件）。
> 它们是新的**交叉检验**，不是新的实验。

用修正后的闭式 (25)(26) 重新计算 $a_m^{\star 2}$，并与实测度量谱的**前 $m^\star$ 个特征值均值**比较。
下表是 30 个线性行中的**代表性行**（全部行的统计见结论）：

| 系统 | $\lambda$ | $\sigma$ | $m^\star$ | $a^{\star 2}$（理论） | 实测前 $m^\star$ 均值 | 比值 |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 0.5 | 0.1 | 8 | 0.1821 | 0.1809 | 0.994 |
| uniform | 8.0 | 1.0 | 8 | 1.8822 | 1.8758 | 0.997 |
| three_soft | 0.5 | 0.1 | 3 | 0.6026 | 0.5930 | 0.984 |
| three_soft | 0.5 | 1.0 | 3 | 3.4638 | 3.4387 | 0.993 |
| three_soft | 0.5 | 10 | 3 | 9.9227 | 9.8583 | 0.994 |
| three_soft | 8.0 | 1.0 | 3 | 6.2767 | 6.2556 | 0.997 |
| three_soft | 8.0 | 10 | 3 | 41.1597 | 41.0002 | 0.996 |
| geometric | 0.5 | 0.001 | 8 | 0.0019 | 0.0020 | 1.019 |
| geometric | 0.5 | 0.01 | 6 | 0.0252 | 0.0259 | 1.026 |
| geometric | 0.5 | 0.1 | 4 | 0.3333 | 0.3556 | 1.067 |
| geometric | 8.0 | 0.1 | 6 | 0.2612 | 0.2530 | 0.969 |
| geometric | 8.0 | 1.0 | 4 | 3.6830 | 3.5828 | 0.973 |
| geometric | 0.5 | 1.0 | 3 | 2.3467 | 2.8010 | 1.194 |
| geometric | 8.0 | 10 | 3 | 29.4728 | 32.8294 | 1.114 |
| three_soft | 0.5 | 0.01 | 3 | 0.0668 | 0.0504 | **0.754** |
| three_soft | 8.0 | 0.1 | 3 | 0.6717 | 0.4286 | **0.638** |

**结论**（全部 30 个线性行）：

- **26 行**的尺度比值落在 $[0.955,1.07]$；
- 另有 **2 行**（`geometric` $\lambda=0.5,\sigma=1$ 与 $\lambda=8,\sigma=10$）为 $1.19$、 $1.11$；
- 只有 **2 行**显著偏离（ $0.754$、 $0.638$）——**恰好就是 §11.1 中等尺度预测失效的两格**。
- 这说明 $\lambda_{\rm eff}=(B-1)\lambda$ 与 $s^2=2\rho\sigma$ 的归一化约定**与实现一致**：
  若 $\lambda_{\rm eff}$ 差一个常数因子，尺度会整体偏移而不会出现这种逐格吻合。
- 这同时说明：理论不仅能预测整数维度，还能在等尺度成立的情形下预测**绝对度量尺度**到约 $1\%$。
- **状态**：这是**【实验观察】层面的交叉检验**，不是定理。
  等尺度模型预测的是一个单一尺度，而实测是递减谱；"前 $m^\star$ 个的均值"是一个方便但非唯一的选择。

### 9.7 尺度–形状分离 (45)(46) 的核对

给定**实测形状** $p=g/\sum g$（不再假设任何模型），用 Monte Carlo
（ $8\times10^6$ 个 $\operatorname{Dirichlet}(\tfrac12,\dots,\tfrac12)$ 样本）计算
$c(p)=-\mathbb E[\log Q]$、 $v(p)=\operatorname{Var}(\log Q)$、 $\bar k(p)$，
再用 (46) 计算 $T^\star(p)$，与实测 $T=\sum g_i$ 比较：

| 系统 | $\lambda$ | $\sigma$ | 实测 $T$ | $T^\star(p)$ | 比值 | $\bar k$ | $c(p)$ | $v(p)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 0.5 | 1.0 | 8.9270 | 8.9704 | 0.995 | 1.0000 | 2.0795 | 0.0002 |
| three_soft | 0.5 | 1.0 | 10.3162 | 10.3898 | 0.993 | 1.0000 | 2.3180 | 0.6511 |
| three_soft | 0.5 | 0.1 | 1.7791 | 1.8076 | 0.984 | 1.0000 | 2.3180 | 0.6512 |
| three_soft | 8.0 | 1.0 | 18.7669 | 18.8255 | 0.997 | 1.0000 | 2.3180 | 0.6511 |
| geometric | 0.5 | 0.1 | 1.4572 | 1.4310 | 1.018 | 2.9067 | 2.2362 | 0.3734 |
| geometric | 0.5 | 0.01 | 0.1582 | 0.1548 | 1.022 | 8.2908 | 2.1295 | 0.1147 |
| geometric | 0.5 | 1.0 | 8.5486 | 8.5140 | 1.004 | 1.6953 | 2.3798 | 0.7340 |
| geometric | 0.5 | 10 | 24.5209 | 24.5173 | 1.000 | 1.4301 | 2.4658 | 0.9645 |
| geometric | 8.0 | 1.0 | 14.9464 | 14.9395 | 1.000 | 3.3538 | 2.2129 | 0.3184 |

**结论**：9 个算例中 $T^\star(p)$ 与实测 $T$ 的偏差为 $0.0\%$– $2.2\%$。
这是对 (45)(46) 的**直接定量检验**：给定形状，整体尺度确实由 Lambert $W$ 闭式给出。

**两项一致性核对**：

- `uniform` 的 $c(p)=2.0795=\log 8$， $v(p)=0.0002\approx0$，
  数值上确认了定理 2 证明中" $p$ 均匀时同时达到 $c$ 与 $v$ 的下界"。
- `three_soft`（ $m=3$）的 $c(p)=2.3180$， $v(p)=0.6511$，
  与解析值 $c_3+\log3=1.21963+1.09861=2.31824$、 $v_3=0.650979$ 一致，
  确认了 §8.6 末尾给出的 $c(p^{(m)})=c_m+\log m$、 $v(p^{(m)})=v_m$ 换算。

### 9.8 KKT 条件 (36)(37) 的残差核对

用同一批 Dirichlet 样本，对**实测谱**计算
$\mathrm{RHS}_i=\ell\,\mathbb E[r_i/D\log(s^2/D)]$，与 $k_i$ 比较（Monte Carlo 误差 $\approx0.03$）：

| 系统 | $\lambda$ | $\sigma$ | 活跃模态的 $k_i/\mathrm{RHS}_i$ | 非活跃模态是否满足 $k_i\ge\mathrm{RHS}_i$ |
|---|---:|---:|---|---|
| three_soft | 0.5 | 1.0 | $0.994,\ 0.986,\ 0.966$ | $100\ge11.5\sim12.0$ ✓ |
| uniform | 0.5 | 1.0 | $0.965$– $1.013$（8 个） | —（无零特征值） |
| geometric | 0.5 | 0.1 | $1.159,\ 1.158,\ 1.024,\ 1.082,\ 1.085$ | $32,64,128\ge23.5$ ✓ |
| three_soft | 8.0 | 0.1 | $-2.04,\ 4.59,\ 0.688$（**不一致**） | $100\ \text{vs}\ 94.3$– $105.7$（**最硬两个模态违反**） |

**结论**：

- 前三行：KKT 残差 $0.6\%$– $16\%$，且非活跃模态的不等式成立。
  **完整谱理论的一阶条件与实测谱定量一致**，这是对 (36)(37) 最直接的实验支持。
- `geometric`（ $\lambda=0.5,\sigma=0.1$）的残差虽达 $16\%$，但**各模态残差方向一致**
  （ $\mathrm{RHS}$ 系统性偏低约 $2\%$– $14\%$），与"训练未完全收敛到驻点"相容。
- 第四行（`three_soft`， $\lambda=8,\sigma=0.1$）：三个活跃模态的 $\mathrm{RHS}$ 彼此相差数倍
  （ $-0.49$、 $0.21$、 $1.45$，而 $k_i$ 均为 1），且最硬的两个模态违反 $k_i\ge\mathrm{RHS}_i$
  （ $\mathrm{RHS}=103.0,105.7>100$）。**该实测谱不是 (36)(37) 的 KKT 点**。见 §11.1。
- **状态**：这是**【实验观察】层面的核对**。KKT 只是必要条件，
  残差小只能说明"接近某个驻点"，不能证明全局最优。

### 9.9 线性 decoder vs MLP decoder

| 系统 | $\lambda$ | 线性 $r_{\rm eff}$ | MLP $r_{\rm eff}$（5 个 $\sigma$） |
|---|---:|---:|---|
| uniform | 0.5 | 8.00–8.00 | 7.998, 7.990, 7.953, 7.758, 7.306 |
| uniform | 8.0 | 8.00–8.00 | 7.993, 7.995, 7.989, 7.965, 7.806 |
| three_soft | 0.5 | 7.79–3.00 | 7.390, 4.081, 2.784, 2.707, 2.639 |
| three_soft | 8.0 | 8.00–3.00 | 7.992, 7.661, 4.767, 2.784, 2.702 |
| geometric | 0.5 | 7.89–2.16 | 7.630, 5.333, 3.544, 2.518, 2.165 |
| geometric | 8.0 | 8.00–2.77 | 7.990, 7.782, 5.824, 3.792, 2.723 |

MLP 与线性 decoder 的有效秩随 $\sigma$ 的变化趋势**高度一致**。
`docs/findings.md` 由此推断"塌缩不是非线性网络优化的偶然退化"。

**状态：【实验观察】**。它支持（但不证明）"低有效秩是目标函数的性质而非优化退化"。
更严格的表述是：**在当前超参数与训练预算下，未观察到 MLP 相对线性 decoder 的额外退化**。
见 §11.7。

### 9.10 汇总：哪些由定理保证，哪些只是观察

| 实验现象（E4） | 对应理论 | 状态 |
|---|---|---|
| 均匀谱恒为 $r_{\rm eff}=8$ | 定理 2（§4.1） | **定理保证**（最优解层面） |
| 活跃子空间 = 最软 $m$ 个物理模态 | 定理 1（式 (12)） | **定理保证**（线性 decoder + 二次势能） |
| 主夹角余弦为 1.000000 | 定理 1 的实验对应 | 定理保证其"应当成立"；**实测为观察**，且原始数据未留存 |
| 三软五硬 $\to$ 3.00（5/10 格） | 等尺度 (28) + 定理 1 | **限制模型内严格** + 实验确认；完整谱问题只保证秩 $\ge3$ |
| 连续谱 5 个 $\sigma$ 与 $m^\star$ 吻合（偏差 $\le0.4$） | 等尺度 (28) | **模型预测被观察确认**； $m^\star$ 与 $r_{\rm eff}$ 不是同一量 |
| 绝对尺度与 $a^{\star 2}$ 吻合（24/30 行 $\le7\%$） | (25)(26) | **观察层面的交叉检验** |
| $T^\star(p)$ 与实测 $T$ 吻合（ $\le2.2\%$） | (45)(46) | **观察层面的交叉检验** |
| KKT 残差小（3/4 算例） | (36)(37) | **观察层面的核对**；仅必要条件 |
| 严格秩 $\ge3$（`geometric` $\sigma=10$ 实测秩 4） | (40) | **理想模型下的推论**；实测与之相容，但非直接检验 |
| $\lambda$ 越大越晚塌缩 | $\eta=2\rho\sigma/\lambda_{\rm eff}$ 减小 $\Rightarrow\chi_i$ 减小 | **定理层面的定性推论** + 观察 |
| MLP 与线性 $r_{\rm eff}$ 接近 | — | **纯实验观察** |

---

## 10. 推广到非线性 FEM 的限制

这是理论到实际图形学应用之间的桥梁，也是**最不能草率处理**的地方。

### 10.1 局部线性化

对非线性 decoder $q=f_\theta(z)$，在 $z_0$ 附近

$$
f_\theta(z_0+\delta z)=q_0+J_0\delta z+O(\lVert\delta z\rVert^2),\qquad J_0=J_f(z_0).
$$

局部度量 $G(z_0)=J_0^\top MJ_0$，物理切线刚度 $K(q_0)=\nabla_q^2E(q_0)$。
若 $q_0$ 是**稳定平衡点**（ $\nabla_qE(q_0)=0$），则

$$
\boxed{\ \nabla_z^2(E\circ f)(z_0)=J_0^\top K(q_0)J_0\ }
\tag{50}
$$

### 10.2 完整链式法则：第二项只在平衡点消失

一般情况下

$$
\boxed{
\nabla_z^2(E\circ f)
=J^\top KJ+\sum_{a=1}^N\frac{\partial E}{\partial q_a}\nabla_z^2f_a
}
\tag{51}
$$

第二项是 **decoder 曲率与物理力之间的耦合项**。

> **它什么时候可以忽略？** 只有在平衡点（ $\nabla_qE=0$）或该项恰好消失的其他条件下。
> 在偏离平衡点的构型上， $\partial E/\partial q_a\ne0$，定理 1 的"势能 Hessian = $J^\top KJ$"
> 这一前提**不再成立**，因此模态对齐结论**不能**直接搬过去。

此外还有第二个限制：原始等距损失是针对**有限距离**的样本对，
而不是单纯的局部 Jacobian 正则。因此还需要：
(i) 局部采样尺度足够小；(ii) decoder 在该区域内近似线性。

### 10.3 多平衡点系统：只能建立局部理论

对双稳态杆这类系统，势能面上存在多个稳定平衡点 A、B 以及其间的能垒。

- 在平衡点 A 附近可以建立一套局部谱理论（用 A 处的 $K(q_A)$）；
- 在平衡点 B 附近可以建立另一套（用 B 处的 $K(q_B)$）；
- **单个平衡点的二次模型无法描述跨势垒的大形变过程**。
  跨势垒需要的是全局非线性结构，不是任何单一平衡点处的谱信息。

因此对真实 FEM 系统，本文理论只能以如下形式表述：

> **【未验证的推广假设】**
> 在稳定平衡构型附近、局部线性近似有效的区域内，
> decoder 的活跃切空间倾向于与低刚度物理模态对齐；
> 其度量谱受到局部刚度谱与训练目标竞争机制的控制。

这**不是**已经证明的全局非线性定理。

### 10.4 E6 的量级一致性

`docs/findings.md` 第 7 节：双稳态杆在屈曲平衡点的广义特征值
$\omega^2=169.5,192.1,658.7,993.5,2256.4,2869.5,4971.1,5437.5,\dots$（无负特征值）。

用 (28) 复算（ $d=8$， $\sigma=10^{-3}$）：

| $\lambda$ | $\lambda_{\rm eff}$ | $\eta$ | 理论 $m^\star$ | 实测 $r_{\rm eff}$ | 目标函数 $F_m^\star$ 最小处 |
|---:|---:|---:|---:|---:|---|
| 0.5 | 15.5 | $1.29\times10^{-4}$ | **4** | 2.88 | $m=4$（ $F=5.125$； $m=3$ 为 $5.428$） |
| 8.0 | 248 | $8.06\times10^{-6}$ | **7** | 5.86 | $m=7$（ $F=16.274$； $m=8$ 为 $16.455$） |

量级与 $\lambda$ 依赖关系都对得上，理论高估 $1$– $1.5$。
`docs/findings.md` 给出的解释是：理论只用平衡点处的线性化，而学到的子空间覆盖一个有限区域。
**状态：【实验观察】+【近似】**。

> 注意 $\lambda=8$ 时 $m=7$ 与 $m=8$ 的目标值只差 $1.1\%$，该预测**不稳健**；
> 刚度谱第 8 项之后还有更高阶模态（原文以"…"结尾），精确核对需要完整谱。

---

## 11. 当前理论还不能解释的实验结果

本节明确列出**理论尚未解释或尚未解释好**的现象。**不要在报告中把它们写成理论的成功。**

### 11.1 `three_soft` 的两个过渡格

| 格 | 理论 $m^\star$ | 实测 $r_{\rm eff}$ | 实测谱 |
|---|---:|---:|---|
| $\lambda=0.5,\sigma=10^{-2}$ | 3 | 4.27 | $0.0520,0.0508,0.0485,0.0041,0.0035,0.0031,0.0026,0.0020$ |
| $\lambda=8.0,\sigma=10^{-1}$ | 3 | 5.25 | $0.4373,0.4304,0.4181,0.0634,0.0592,0.0568,0.0523,0.0485$ |

两格中实测谱都是**满秩（8 个非零特征值）且分级**的，而不是"3 个大 + 5 个零"。
这与等尺度模型的预测结构不符。§9.8 的 KKT 核对显示第二格的谱**不是** (36) 的驻点
（三个活跃模态的 $\mathrm{RHS}$ 相差数倍）。

**可能原因（均未验证）**：(i) 训练未收敛（60k 步、有限学习率）；
(ii) 完整谱问题的最优解本身就是分级满秩的，而等尺度族的最优不是全局最优；
(iii) 实现中的 $\epsilon$、batch 采样与 $B$ 归一化引入的偏差；
(iv) 目标函数在该区域平坦，优化停在非驻点。
**目前无法区分这四种可能。**

### 11.2 双稳态杆的定量偏差

理论 $m^\star=4$ vs 实测 $r_{\rm eff}=2.88$；理论 $m^\star=7$ vs 实测 $5.86$。
趋势正确、量级正确，但**定量偏差 $1$– $1.5$ 没有被理论解释**。
此外 $m^\star$ 与 $r_{\rm eff}$ 本就不是同一量（§8.7），"高估"这一说法本身需要更谨慎。

### 11.3 $d$ 增大时 $r_{\rm eff}$ 不单调

`docs/findings.md` 第 1 节（双稳态杆， $\lambda=0.5$， $\sigma=10^{-3}$）：

| $d$ | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| $r_{\rm eff}$ | 1.99 | 3.65 | 2.88 | 2.55 |
| $\operatorname{tr}(G)$ | 0.0039 | 0.0073 | 0.0247 | 0.0449 |

本文理论对固定 $d$ 给出 $m^\star$，但**没有给出 $r_{\rm eff}$ 随 $d$ 变化的预测**。
$m^\star(d)$ 是对 $d$ 个候选值枚举得到的， $r_{\rm eff}$ 则由完整谱形状决定；
当 $d$ 增大时，完整谱形状可能因 Dirichlet 参数变化而改变。
" $\operatorname{tr}(G)$ 随 $d$ 增长 11 倍而 $r_{\rm eff}$ 不增"这一现象**尚无理论解释**。

### 11.4 $\sigma$ 必须按系统重新标定

`docs/findings.md` 第 3 节：论文 Table 1 的 $\sigma$ 不能跨系统照搬
（悬臂梁 $\sigma=0.5$ 时 stretch $=0.420$、翻转率 $0.004$； $\sigma=0.01$ 才正常）。
本文理论可以说明" $\sigma$ 与刚度谱通过 $\chi_i=\eta k_i$ 耦合"，
因此跨系统迁移需要重新标定；但**没有给出如何从物理量预测合适的 $\sigma$**。

### 11.5 PAAS 未见效

`docs/findings.md` 第 5 节：50k 步预实验中 PAAS 的有效秩 2.87 vs fixed 2.95，
差距在种子噪声范围内。本文理论**不涉及**训练动态或采样策略，
无法预测 PAAS 是否有效。`docs/paas_math.md` 的 PAAS 分析与本文谱理论是两条独立线索。

### 11.6 严格秩下界尚未被直接验证

(40) 的 $\operatorname{rank}(G^\star)\ge\min(3,d)$ 是一个**理想模型下**的数学预测。
现有数据与它相容（`geometric` $\sigma=10$ 实测严格秩 4，实测 $r_{\rm eff}=2.16$），
但**没有任何实验专门检验它**（例如构造只有两个极软模态的系统，
观察第三个特征值是否始终微小但非零）。
同时，实现中的 $\epsilon=10^{-8}$ 会截断对数发散，因此**实际训练未必能重现该现象**。

### 11.7 优化退化未被排除

`docs/findings.md` 第 6 节据此写"排除 H2（优化退化）"。
更准确的表述是：

> 在当前超参数（60k 步、`lr=1e-3`、`batch=32`、固定 `fixed` 调度）与三个解析系统上，
> **未观察到** MLP decoder 相对线性 decoder 的额外有效秩退化。
> 这**不构成**对一般情形下优化退化的排除。

本文理论只刻画**期望目标的全局/局部最优**，不刻画：
SGD 的收敛性、有限迭代的停止点、鞍点与平坦区域、以及初始化依赖。

### 11.8 不能据此声称的两件事

- **不能**声称本文理论已完整解释原论文 Limitations 中" $d>10$ 不一定能捕获更多效应"。
  本文只说明"在给定刚度谱与 $(\lambda,\sigma)$ 下，等尺度模型预测一个有限的 $m^\star$"；
  把该结论外推到原论文的实验设置需要额外论证，目前没有。
- **不能**声称已解释 Neural Modes（CVPR 2024）报告的 mode collapse。
  两者使用不同的架构、损失与数据设置，本文的谱理论未在那一设置下被检验。

---

## 12. 开放问题与验证清单

### 12.1 理论层面

1. **完整谱问题 (47) 的全局最优性**：目标在 $\max_ig_i\le es^2$ 区域凸，
   但在整个非负象限上的凸性未证。需要刻画 $c(p),v(p)$ 在单纯形上的结构。
2. **$c(p)$ 与 $v(p)$ 的解析性质**：仅对等尺度点有闭式；一般 $p$ 只有 Monte Carlo 值。
3. **$r_{\rm eff}$ 的直接预测**：目前只能通过数值求解 (47) 得到 $p^\star$ 再算 (48)。
4. **$d$ 依赖性**： $c(p),v(p)$ 依赖 $d$（Dirichlet 参数个数），需要分析 $d\to\infty$ 的极限。
5. **激活阈值 (43)(44) 的充分性**：目前只是非活跃方向的局部稳定条件。
6. **非线性推广**：在非平衡构型上，链式法则第二项 (51) 使问题变成
   "有效刚度 = $J^\top KJ+\sum_a(\partial E/\partial q_a)\nabla^2f_a$"，其谱结构未知。

### 12.2 数值验证清单

| 编号 | 验证内容 | 优先级 |
|---|---|---|
| T1 | Beta 分布解析期望/方差 (18)(20) 与 Monte Carlo 一致性； $m=d$ 时方差为 0 | P0 |
| T2 | Lambert $W$ 解 (25)(26) 与原 `minimize_scalar` 数值解一致 | P0 |
| T3 | 完整谱模型 (47) 的数值最优解 vs 线性 decoder 实测**全部特征值**（不只是 $r_{\rm eff}$） | P0 |
| T4 | 固定 $\sigma/\lambda_{\rm eff}$（表 7.4 的 A–E 五组）的**归一化谱重合性**（预测 P1） | P0 |
| T5 | 只有两个极软模态的刚度谱下，第三个特征值是否始终微小但非零（检验 (40)） | P0 |
| T6 | 非活跃模态激活阈值 (43)(44) 的数值验证 | P1 |
| T7 | 非对角 $M$、非对角 $K$、含简并/近简并谱下的模态对齐（定理 1 的更强检验） | P1 |
| T8 | 多个稳定平衡点附近的局部谱预测（真实 FEM） | P1 |
| T9 | 非线性形变、投影误差与动态仿真精度 | P1 |
| T10 | 基于谱理论的自适应降阶算法 | P2 |

**实施注意**：完整谱优化应使用多种初始化、约束优化器与**独立**积分样本验证；
**不要**用只能生成严格正特征值的参数化（如 softmax）去证明精确秩亏。

---

## 附录 A：现有实现的对应关系

### A.1 `scripts/e4_analytic_spectrum.py::predict()`

当前实现**已经**是本文 §5–§6 的修正版：

- 方差项：`v = polygamma(1, m/2) - polygamma(1, d/2)`（减号，式 (20)）；
- 最优尺度：`w = lambertw(S*b/ell).real; a2 = ell*w/S`（式 (25)）；
- 目标值：`loss = 0.5*S*a2 + ell/4*(w*w + v)`（式 (27)，用最优性条件把平均失真项化为 $w^2$）；
- 返回 `(m, a2, loss)`，其中第二个返回值**已经是 $a^2$**。

### A.2 历史产物中的一处已修正缺陷（影响解读）

早期 `predict()` 的优化变量是 `log_a2`，返回 `np.exp(res.x)`（已是 $a^2$），
但调用处写成 `row["pred_a2"] = pa * pa`，因此**存储的是 $a^4$**。
当前代码已修正（`row["pred_a2"] = pa2`），但**已生成的 `runs/e4/results_*.json` 仍是旧值**。

只读核对确认：该 JSON 字段与 $(a^{\star2})^2$ 相等
（例如 `three_soft`, $\lambda=0.5,\sigma=1$：JSON 存 $11.9978$，
正确值 $a^{\star2}=3.4638$， $3.4638^2=11.998$）。
因此：

> **不要**把 `runs/e4/results_*.json` 中的 `pred_a2` 与实测度量特征值直接比较；
> 若要比较，请用式 (25) 重新计算，或对 JSON 字段开平方。
> 该缺陷**不影响** `pred_m`，因此 `docs/findings.md` 第 8 节的整数维度对照表仍然有效。

### A.3 仓库中与本文对应的两个新脚本

撰写本文档期间，仓库中出现（由其他进程创建，本文**未运行、未审查其输出**）：

- `scripts/e4_full_spectrum.py`：直接优化完整谱目标 (13)/(34)，
  $F(g)=\tfrac12\sum k_ig_i+\tfrac{\lambda_{\rm eff}}4\,\mathbb E_u[\log^2(s^2\sum u_i^2/\sum g_iu_i^2)]$，
  梯度按 (35) 计算，用固定 Sobol 准蒙特卡洛样本估计期望并在**独立样本**上验证。
  对应 §12.2 的 T3。
- `scripts/verify_theory.py`：六项数值核对 A1–A6，分别对应
  (18)(20) 的 Beta 矩、 $m=d$ 时方差为 0、(21) 的闭式、(25) 的 Lambert $W$、
  §5.9 的 $\arg\min$ 不变性、(32) 的 $\chi_i$ 标度坍缩（预测 P1）、
  以及 (40) 的秩下界发散性。对应 §12.2 的 T1、T2、T4、T5。

> **状态说明**：本文档**不**引用这两个脚本的任何结果。
> 在它们被实际运行、并把输出与本文 §9 的实测对照之前，
> §12.2 中的 T1–T5 仍应视为**待验证**。

### A.4 参考实现要点（等尺度族内的精确解）

```
k        = sort(k_eigs)[:d]
s2       = 2 * rho * sigma
ell      = lambda_eff            # 本仓库约定：(B-1) * lam
for m in 1..d:
    S  = sum(k[:m])
    c  = digamma(d/2) - digamma(m/2)          # 式 (19)
    v  = polygamma(1, m/2) - polygamma(1, d/2) # 式 (20)
    b  = s2 * exp(c)
    if S == 0: w, a2 = 0.0, b
    else:      w = lambertw(S*b/ell).real;  a2 = ell*w/S   # 式 (25)
    loss = 0.5*S*a2 + ell/4*(w*w + v)        # 式 (27)
m_star = argmin loss
```

---

## 附录 B：本文档新增只读核对的局限

§9.6–§9.8 的核对是在撰写本文档时对**已存储**结果做的只读计算（未训练、未修改任何文件），
其局限必须写清：

1. **不是新实验**。它们重新分析 `runs/e4/results_*.json` 中已有的 `metric_spectrum`
   （即 64 个隐样本上 $G(z)$ 的**均值矩阵**的特征值）。对线性 decoder， $G$ 与 $z$ 无关，均值无信息损失。
2. **Monte Carlo 误差**：§9.7/§9.8 使用 $4\times10^6$– $8\times10^6$ 个样本，
   估计误差约 $0.03$（对 $RHS$）与 $10^{-4}$（对 $c,v$）。
3. **舍入**：JSON 中的特征值舍入到 4–7 位有效数字，§9.6 的尺度比对受此影响约 $10^{-4}$。
4. **$m^\star$ 与 $r_{\rm eff}$ 不可互换**。§9.6 用"前 $m^\star$ 个特征值均值"作为比对对象，
   这是一个方便但非唯一的选择；在分级谱上它不是理论直接预测的量。
5. **KKT 是必要条件**。§9.8 残差小只说明接近某个驻点，不能证明全局最优；
   残差大也可能是 Monte Carlo 之外的训练未收敛、 $\epsilon$ 正则或模型不匹配。
6. **这些核对不能替代** §12.2 中的 T1–T10（尤其是 T3、T4、T5）。

---

## 附录 C：结论状态一览

| 理论结果 | 数学状态 | 本文位置 |
|---|---|---|
| 原始损失到 (1')， $s^2=2\rho\sigma$ | **严格** | §1.3 |
| $\lambda_{\rm eff}=(B-1)\lambda$ | **严格（依赖实现归一化）** | §1.4 |
| 二次势能 (2) | 二次系统严格 / 真实 FEM **近似** | §2.1 |
| 线性 decoder 与 $G=A^\top MA$ (3) | 仿射严格 / MLP **近似** | §2.2 |
| 势能期望 (4)、等距损失 (5)、目标 (6) | **严格** | §2.3–2.5 |
| 定理 1：最优 decoder 与最软物理模态对齐 (12) | **严格证明** | §3 |
| 精确谱约化 (13) | **严格推导** | §4 |
| 定理 2：均匀刚度下满秩等尺度 | **严格证明** | §4.1 |
| Beta 形式的等距失真 (17) | **严格推导** | §5.4 |
| Digamma / Trigamma 期望与方差 (18)(20) | **严格推导** | §5.5–5.6 |
| 方差项修正不影响 $\arg\min$ | **严格**（差为常数） | §5.9 |
| Lambert $W$ 最优尺度 (25)(26) | **限制模型内严格**（严格凸） | §6.3–6.4 |
| 等尺度最优维度预测 (28) | **限制模型内全局最优** | §6.5 |
| 无量纲控制参数 $\chi_i=\eta k_i$ (31)(32) | **严格推导** | §7 |
| 标度律预测 P1/P2 | **严格推论，但尚未被实验检验** | §7.4–7.5 |
| 完整谱的 Dirichlet 目标 (34)、梯度 (35)、Hessian (38) | **严格推导** | §8.1–8.3 |
| KKT 激活条件 (36)(37) | **有条件的必要条件** | §8.2 |
| 理想模型下 $\operatorname{rank}(G^\star)\ge\min(3,d)$ (40) | **理想假设下的严格推论** | §8.4 |
| 非活跃模态刚度阈值 (43)(44) | **局部稳定（必要）条件** | §8.5 |
| 尺度–形状分离 (45)–(47) | **严格推导** | §8.6 |
| 真实非线性 FEM 的全局谱理论 | **尚未建立** | §10 |
| 理论的学术原创性 | **尚未做文献查重** | — |

---

*本文档只整理理论，不含可执行代码；实现见 `scripts/`。
撰写过程中未运行任何训练，未修改本文件以外的任何文件。*
