# PAAS 的数学推导：物理感知主动采样

> 配套文档：`reference_notes.md`（上游实现精读）、`related_work.md`（相关工作）。
> 本文只做数学推导，不含可执行代码；第 7 节给出可直接照抄实现的伪代码。
> 记号与本仓库实现（`src/romkin/`）保持一致，凡涉及实现细节之处均标注文件与行号。

---

## 0. 记号与设定

| 记号 | 含义 | 维度 |
|---|---|---|
| $d$ | 隐空间维度（极小，2–8） | 标量 |
| $n$ | 自由度（去掉 Dirichlet 约束后的自由 DOF，上万） | 标量 |
| $z,z'$ | 隐变量 | $\mathbb{R}^d$ |
| $q = f_\theta(z)$ | decoder 输出（自由 DOF） | $\mathbb{R}^n$ |
| $M$ | 集总质量矩阵（实现里是对角阵 `mass_free`） | $\mathbb{R}^{n\times n}$，SPD |
| $\lVert \Delta q\rVert_M^2$ | $\Delta q^\top M\Delta q$ | 标量 |
| $\mathrm{KE}(\Delta q)$ | $\tfrac12\Delta q^\top M\Delta q = \tfrac12\lVert\Delta q\rVert_M^2$ | 标量 |
| $J(z)$ | decoder 的 Jacobian $\partial f_\theta/\partial z$ | $\mathbb{R}^{n\times d}$ |
| $G(z)$ | pull-back 度量 $J(z)^\top M J(z)$ | $\mathbb{R}^{d\times d}$，对称半正定 |
| $p_0$ | 标准高斯 $\mathcal{N}(0,I_d)$ | $\mathbb{R}^d$ 上的密度 |
| $\rho$ | 探索尺度，训练中从 $0$ 增长到 $1$ | $[0,1]$ |
| $\sigma$ | 论文中的等距尺度常数 | 正标量 |
| $s(\rho)$ | **实际生效**的等距尺度 $s(\rho)=\sqrt{2\rho\sigma}$ | 正标量 |
| $E_{\mathrm{pot}}$ | 势能（含外力项 $-\mathbf{f}_{\mathrm{ext}}\cdot q$） | $\mathbb{R}^n\to\mathbb{R}$ |
| $\lambda$ | 等距项权重 | 正标量 |

### 0.1 损失与"实际等距尺度"

论文损失（本文沿用）：

$$
L(\theta)=\mathbb{E}_{z\sim p_0}\big[E_{\mathrm{pot}}(f_\theta(z))\big]
+\lambda\,\mathbb{E}_{z,z'\sim p_0}\big[\ell_\theta(z,z')\big],
\qquad
\ell_\theta(z,z')=\Big(\tfrac12\log\frac{\rho\sigma\lVert z-z'\rVert^2}{\mathrm{KE}(\Delta q)}\Big)^2 .
\tag{0.1}
$$

**命题 0.1（等距尺度换算）.** $\ell_\theta(z,z')=0$ 当且仅当
$\lVert f_\theta(z)-f_\theta(z')\rVert_M = \sqrt{2\rho\sigma}\,\lVert z-z'\rVert$。

*证明.* $\ell=0 \iff \rho\sigma\lVert\Delta z\rVert^2 = \mathrm{KE}(\Delta q)=\tfrac12\lVert\Delta q\rVert_M^2
\iff \lVert\Delta q\rVert_M^2 = 2\rho\sigma\lVert\Delta z\rVert^2 \iff \lVert\Delta q\rVert_M = \sqrt{2\rho\sigma}\lVert\Delta z\rVert $（两边非负）。$\square$

因此定义**实际等距尺度** $s(\rho):=\sqrt{2\rho\sigma}$，并定义无量纲的**伸长比**

$$
r_\theta(z,z'):=\frac{\lVert f_\theta(z)-f_\theta(z')\rVert_M}{s(\rho)\,\lVert z-z'\rVert},
\qquad
\ell_\theta(z,z')=\big(\log r_\theta(z,z')\big)^2 .
\tag{0.2}
$$

第二个等号来自 $\tfrac12\log\frac{\rho\sigma\lVert\Delta z\rVert^2}{\tfrac12\lVert\Delta q\rVert_M^2}
=\tfrac12\log\frac{2\rho\sigma\lVert\Delta z\rVert^2}{\lVert\Delta q\rVert_M^2}=-\log r $。这个恒等式在后文反复使用：**原损失的第二项就是 $\log^2(\text{伸长比}) $**，$r=1$ 即命中目标。

### 0.2 本仓库实现中的 $\rho$（与论文的差别，务必注意）

本仓库 `src/romkin/learning/decoder.py:30-37` 的 decoder 是

$$
f_\theta(z;\rho)=\bar q+\rho\cdot g_\theta(z),
\tag{0.3}
$$

其中 $\bar q$ 是 seed 构型（可训练）， $g_\theta$ 是 MLP。上游实现是 $f=\rho\,\mathrm{MLP}(z)+(1-\rho)q_{\mathrm{seed}}$（两者在 $g(0)\approx0$ 时近似等价）。这意味着 **$\rho$ 同时做了两件事**：

1. 缩放输出：实际局部尺度 $\lVert J_f\rVert \propto \rho\lVert J_g\rVert$（**线性于 $\rho$**）；
2. 缩放目标： $s(\rho)^2=2\rho\sigma$（**线性于 $\rho$**，即 $s\propto\sqrt\rho$）。

两者速率不同，这一点在第 5 节的公平性分析中是关键。训练循环（`trainer.py:110`）把同一个 $\rho$ 同时传给 decoder 和损失。

### 0.3 三个 PAAS 指标的定义

$$
\begin{aligned}
D(z)&=\mathbb{E}_{u\sim\mathrm{Unif}(\mathbb{S}^{d-1})}\Big[\log^2\frac{\lVert f_\theta(z+hu)-f_\theta(z)\rVert_M}{s(\rho)h}\Big],\\
P(z)&=E_{\mathrm{pot}}(f_\theta(z)),\\
C(z)&=1-\frac{r_{\mathrm{eff}}(G(z))}{d},\qquad
G(z)=J(z)^\top M J(z),\quad
r_{\mathrm{eff}}=\exp\Big(-\sum_{i=1}^d p_i\log p_i\Big),\quad p_i=\frac{\mu_i}{\sum_j\mu_j}.
\end{aligned}
\tag{0.4}
$$

$\mu_i$ 是 $G$ 的特征值。评分 $S(z)=\alpha\tilde D(z)+\beta\tilde P(z)+\gamma\tilde C(z)$，波浪号表示"在候选池上归一化 + 截断"（第 7 节给出具体做法）。

---

## 1. 全局等距 vs 局部等距

### 1.1 两个条件的严格定义

**定义 1.1（全局 $s$-等距）.** 映射 $f:\mathbb{R}^d\to\mathbb{R}^n$ 满足
$$
\lVert f(z)-f(z')\rVert_M = s\lVert z-z'\rVert,\qquad \forall\,z,z'\in\mathbb{R}^d .
\tag{1.1}
$$

**定义 1.2（局部 $s$-等距 / 逐点等距）.** $f$ 光滑，且
$$
J(z)^\top M J(z)=s^2 I_d,\qquad \forall\,z\in\mathbb{R}^d .
\tag{1.2}
$$

等价说法： $df_z:\big(\mathbb{R}^d,\langle\cdot,\cdot\rangle\big)\to\big(\mathbb{R}^n,\langle\cdot,\cdot\rangle_M\big)$ 是 $s$ 倍的等距线性映射； $f$ 的像是 $\mathbb{R}^n$ 中的**平坦（可展）子流形**，诱导度量恒等于 $s^2$ 倍欧氏度量。

**命题 1.1（全局 $\Rightarrow$ 局部）.** 若 $f$ 满足 (1.1) 且可微，则 $f$ 满足 (1.2)。

*证明.* 固定 $z$ 与 $u\in\mathbb{R}^d$，令 $z_t=z+tu$。由 (1.1)，
$\lVert f(z_t)-f(z)\rVert_M^2=s^2t^2\lVert u\rVert^2$。两边除以 $t^2$ 并令 $t\to0$：
$\lim_{t\to0}\lVert \frac{f(z+tu)-f(z)}{t}\rVert_M^2 = \lVert J(z)u\rVert_M^2 = s^2\lVert u\rVert^2$。
由极化恒等式， $\langle J u, J v\rangle_M = s^2\langle u,v\rangle$ 对一切 $u,v$ 成立，即 $J^\top M J=s^2I$。 $\square$

### 1.2 论文 Prop B.1 的结论与一个自包含证明

**定理 1.2（= 论文 Prop B.1）.** 若 $f:\mathbb{R}^d\to\mathbb{R}^n$ 满足全局 $s$-等距 (1.1)，则 $f$ 是仿射映射：
$f(z)=Az+b$，且 $A^\top M A=s^2 I_d$。反之亦然。

*证明（初等版，不依赖 Myers–Steenrod）.* 令 $g=M^{1/2}f:\mathbb{R}^d\to\mathbb{R}^n$，则 (1.1) 变为欧氏距离保持： $\lVert g(z)-g(z')\rVert=s\lVert z-z'\rVert$。

**第一步： $g$ 保持凸组合.** 任取 $z,z'$ 与 $t\in[0,1]$，令 $m=(1-t)z+tz'$。则
$\lVert z-m\rVert=t\lVert z-z'\rVert$， $\lVert m-z'\rVert=(1-t)\lVert z-z'\rVert$。由距离保持，
$$
\lVert g(z)-g(m)\rVert=st\lVert z-z'\rVert,\quad
\lVert g(m)-g(z')\rVert=s(1-t)\lVert z-z'\rVert,\quad
\lVert g(z)-g(z')\rVert=s\lVert z-z'\rVert .
$$
三角不等式给出 $\lVert g(z)-g(z')\rVert\le \lVert g(z)-g(m)\rVert+\lVert g(m)-g(z')\rVert$，而此处**恰好取等**。欧氏空间中三角不等式取等当且仅当三点共线且 $g(m)$ 位于 $g(z),g(z')$ 之间；再由距离唯一确定该点的位置，得
$$
g\big((1-t)z+tz'\big)=(1-t)g(z)+tg(z'),\qquad \forall t\in[0,1].
\tag{1.3}
$$

**第二步：Jensen $\Rightarrow$ 仿射.** 取 $z'=0$，令 $b=g(0)$， $T(z):=g(z)-b$。由 (1.3) 取 $t$ 为任意实数（把 $t$ 换成 $1/t$、对负数用同样的共线论证，或直接注意 (1.3) 对 $t\in[0,1]$ 成立即可推出对 $t\in\mathbb{R}$ 成立：先证 $g(2z)=2g(z)-g(0)$，即 $t=1/2$ 作用于 $(0,2z)$；再由归纳得 $g(kz)=kg(z)-(k-1)b$， $k\in\mathbb{Z}$；再除以 $k$ 得有理齐次性；最后由 $g$ 的连续性——距离保持蕴含 1-Lipschitz——取极限得实数齐次性）。同理 (1.3) 对任意两点给出加性，于是 $T$ 是线性映射， $T(z)=Bz$，即 $g(z)=Bz+b$。

**第三步：回到 $f$.** $f(z)=M^{-1/2}Bz+M^{-1/2}b=Az+c$。代入 (1.1)： $\lVert A\Delta z\rVert_M^2=\Delta z^\top A^\top M A\Delta z=s^2\lVert\Delta z\rVert^2$ 对一切 $\Delta z$ 成立 $\iff A^\top M A=s^2I_d$。反向显然。 $\square$

**结论 1.3.** 全局 $s$-等距映射的集合**恰好等于**"满足 $A^\top MA=s^2I$ 的仿射映射"的集合。这是一个**刚性**结论：没有弯曲的余地。

### 1.3 局部等距**不**蕴含仿射：显式反例

**反例 1（柱面， $d=2,n=3$， $M=I$， $s=1$）.**

$$
f(u,v)=\Big(R\cos\tfrac{u}{R},\ R\sin\tfrac{u}{R},\ v\Big),\qquad R>0 .
\tag{1.4}
$$

*验证局部等距.*
$$
\partial_u f=\big(-\sin\tfrac uR,\ \cos\tfrac uR,\ 0\big),\qquad
\partial_v f=(0,0,1),
$$
$\lVert\partial_u f\rVert^2=1$， $\lVert\partial_v f\rVert^2=1$， $\langle\partial_u f,\partial_v f\rangle=0$，故 $J^\top J=I_2$，**处处局部等距**。

*验证非仿射.* $\partial_{uu}f=(-\frac1R\cos\frac uR,-\frac1R\sin\frac uR,0)\neq0$，故 $f$ 不是仿射；其第二基本形式为 $\mathrm{II}(\partial_u,\partial_u)=-\frac1R\hat n$，主曲率 $\kappa=1/R\neq0$。

*验证不满足全局等距.* 取 $z=(0,0)$， $z'=(2\pi R,0)$： $\lVert z-z'\rVert=2\pi R$ 但 $f(z)=f(z')$，故 $\lVert f(z)-f(z')\rVert=0\neq2\pi R$。

**反例 2（单射的、非周期的、处处局部等距但非仿射的嵌入， $d=2,n=4$）.** 反例 1 不单射（ $u$ 方向周期），有人会argue"流形自交不算"。下面给一个**单射**的例子：

$$
f(u,v)=\big(a u,\ b\cos(\kappa u),\ b\sin(\kappa u),\ v\big),
\qquad a,b,\kappa>0,\quad a^2+b^2\kappa^2=1 .
\tag{1.5}
$$

*验证.* $\partial_u f=(a,-b\kappa\sin\kappa u,b\kappa\cos\kappa u,0)$， $\lVert\partial_u f\rVert^2=a^2+b^2\kappa^2=1$； $\partial_v f=(0,0,0,1)$；两者正交，故 $J^\top J=I_2$。单射性：第一坐标 $au$ 唯一确定 $u$，第四坐标唯一确定 $v$。非仿射： $\partial_{uu}f=(0,-b\kappa^2\cos\kappa u,-b\kappa^2\sin\kappa u,0)\neq0$。几何上这是"绕一条螺旋线的广义柱面"。

**反例 3（ $d=1$，任意单位速曲线）.** $f:\mathbb{R}\to\mathbb{R}^n$， $\lVert f'(t)\rVert_M\equiv s$ 且 $f''\not\equiv0$（例如 $f(t)=(s t\cos t,\,st\sin t)$ 的单位速重参数化）。局部条件 $J^\top MJ=s^2$ 是**一个标量等式**，对 $f''$ 没有任何约束。

**反例 4（平坦环面）.** 抽象流形 $\mathbb{T}^2=\mathbb{R}^2/\Lambda$（ $\Lambda$ 为格）带平坦度量是局部等距的；Nash–Kuiper 定理保证它有 $C^1$ 等距嵌入 $\mathbb{T}^2\hookrightarrow\mathbb{R}^3$（ $C^2$ 不可能，但 $C^1$ 可以任意弯曲）。这说明"局部等距"对**外在曲率**几乎不施加任何约束。

**一般结论 1.4.** 局部等距 (1.2) 只约束**一阶**信息（诱导度量）。由 Gauss 公式，
$$
D^2f[\Delta,\Delta]=\nabla_\Delta(J\Delta)+\mathrm{II}(\Delta,\Delta),
\tag{1.6}
$$
对平坦的 $\mathbb{R}^d$ 上的等距浸入，诱导联络 $\nabla$ 的 Christoffel 符号为零（度量恒为常数），故 $\nabla_\Delta(J\Delta)=0$，于是 $D^2f[\Delta,\Delta]=\mathrm{II}(\Delta,\Delta)$ 完全落在**法空间**里。局部条件对 $\mathrm{II}$ **没有任何限制**。全局等距则额外强制 $\mathrm{II}=0$（定理 1.2 的第一步已经证明：距离保持迫使测地线映到直线）。

**一句话总结.** 局部等距 = "参数化没有被拉伸/压缩"；全局等距 = "参数化没有被拉伸/压缩 **且** 流形不弯曲"。前者允许任意可展弯曲（柱面、广义柱面），后者不允许。

### 1.4 局部等距流形上，全局等距项要付出多少代价（定量）

**命题 1.5.** 设 $f$ 是局部 $s$-等距映射， $\mathrm{II}$ 为其第二基本形式（取值于法空间，按 $M$-度量取模）。则对任意 $z,\Delta$，

$$
\boxed{\ \lVert f(z+\Delta)-f(z)\rVert_M^2
= s^2\lVert\Delta\rVert^2-\tfrac{1}{12}\lVert \mathrm{II}(\Delta,\Delta)\rVert_M^2+O(\lVert\Delta\rVert^5)\ }.
\tag{1.7}
$$

*证明.* 先取到四阶的 Taylor 展开：
$f(z+\Delta)-f(z)=J\Delta+\tfrac12D^2f[\Delta,\Delta]+\tfrac16D^3f[\Delta,\Delta,\Delta]+O(\lVert\Delta\rVert^4)$。取 $M$-模平方：
$$
\lVert\Delta f\rVert_M^2
=\lVert J\Delta\rVert_M^2
+\underbrace{\langle J\Delta,D^2f[\Delta,\Delta]\rangle_M}_{\text{(I)}}
+\underbrace{\tfrac13\langle J\Delta,D^3f[\Delta,\Delta,\Delta]\rangle_M}_{\text{(II)}}
+\underbrace{\tfrac14\lVert D^2f[\Delta,\Delta]\rVert_M^2}_{\text{(III)}}
+O(\lVert\Delta\rVert^5).
$$
- 第一项 $=s^2\lVert\Delta\rVert^2$（局部等距）。
- (I) $=0$： $J\Delta\in T_z$，而由 (1.6) 的讨论 $D^2f[\Delta,\Delta]=\mathrm{II}(\Delta,\Delta)\perp T_z$。
- (II)：局部等距给出恒等式 $\langle J\Delta,D^2f[\Delta,\Delta]\rangle_M\equiv0$（对**所有**基点成立）。把它沿 $\Delta$ 方向求导：
  $$
  0=\frac{d}{dt}\Big|_{t=0}\langle J(z+t\Delta)\Delta,\ D^2f(z+t\Delta)[\Delta,\Delta]\rangle_M
  =\lVert D^2f[\Delta,\Delta]\rVert_M^2+\langle J\Delta,D^3f[\Delta,\Delta,\Delta]\rangle_M ,
  $$
  故 $\langle J\Delta,D^3f[\Delta^3]\rangle_M=-\lVert D^2f[\Delta,\Delta]\rVert_M^2=-\lVert\mathrm{II}(\Delta,\Delta)\rVert_M^2$。
- (III) $=\tfrac14\lVert\mathrm{II}(\Delta,\Delta)\rVert_M^2$。

合并： $-\tfrac13+\tfrac14=-\tfrac1{12}$，得 (1.7)。 $\square$

> **符号校验（单位速圆）.** 取 $f(t)=R(\cos\frac tR,\sin\frac tR)$， $s=1$， $\lVert\mathrm{II}(\Delta,\Delta)\rVert^2=\Delta^4/R^2$。弦长平方的精确值是 $2R^2(1-\cos\frac{\Delta}{R})=\Delta^2-\frac{\Delta^4}{12R^2}+O(\Delta^6)$，与 (1.7) 一致。**注意负号：弦长总是小于弧长。**

**推论 1.6（弯曲的定量代价）.** 把 (1.7) 代入 (0.2)：

$$
r(z,z+\Delta)=\frac{\lVert\Delta f\rVert_M}{s\lVert\Delta\rVert}
=\sqrt{1-\frac{\lVert\mathrm{II}(\Delta,\Delta)\rVert_M^2}{12\,s^2\lVert\Delta\rVert^2}+O(\lVert\Delta\rVert^3)}
=1-\frac{\lVert\mathrm{II}(\Delta,\Delta)\rVert_M^2}{24\,s^2\lVert\Delta\rVert^2}+O(\lVert\Delta\rVert^3),
$$

$$
\boxed{\ \ell(z,z+\Delta)=\big(\log r\big)^2
=\frac{\lVert\mathrm{II}(\Delta,\Delta)\rVert_M^4}{576\,s^4\lVert\Delta\rVert^4}+O(\lVert\Delta\rVert^5)\ }.
\tag{1.8}
$$

*解释：* 弯曲使**弦长短于弧长**，因此弯曲的局部等距流形**必然**在全局等距项上付出代价；代价随曲率的四次方、随点对距离的四次方增长。

**具体化（柱面）.** 对 (1.4)， $\mathrm{II}(\Delta,\Delta)=\kappa\langle\Delta,e_u\rangle^2\hat n$， $\kappa=1/R$，故
$$
\ell(z,z+\Delta)\approx\frac{\kappa^4\lVert\Delta\rVert^4\cos^8\theta}{576\,s^4},
\qquad \cos\theta=\frac{\langle\Delta,e_u\rangle}{\lVert\Delta\rVert}.
$$
对 $d=2$ 在方向上平均 $\mathbb{E}_\theta[\cos^8\theta]=\frac{35}{128}\approx0.273$，再取典型点对距离 $L=\lVert\Delta\rVert\approx\sqrt{2d}=2$（因为 $z-z'\sim\mathcal{N}(0,2I_d)$），得
$$
\mathbb{E}[\ell]\approx\frac{0.273\,\kappa^4L^4}{576\,s^4}\approx 7.6\times10^{-3}\,\frac{\kappa^4}{s^4}\quad(d=2,\ L=2).
\tag{1.9}
$$

### 1.5 "加入局部度量正则会把模型锁回线性子空间"——**不成立**

**论断的成立范围.**

1. 论文 Prop B.1 的前提是**全局**等距（任意两点），不是局部等距。局部度量正则（ $\beta\lVert G/\bar\mu-I\rVert_F^2/d$ 或指标 $C$）只约束 (1.2)，而 (1.2) 允许任意可展弯曲（反例 1–4）。因此"局部度量正则 $\Rightarrow$ 线性子空间"**在数学上是错的**。
2. 更进一步：原损失里的等距项本身是**全局**惩罚项，且是**软约束**（带权重 $\lambda$ 的惩罚，不是硬约束）。"退化为线性模态分析"是 Prop 3.1 在 $\lambda\to\infty,\sigma\to0$ **极限**下的结论；有限 $\lambda$ 时模型本来就不被锁在线性子空间里。
3. 局部度量正则与全局等距项惩罚的是**正交的两类误差**：前者惩罚度量的各向异性（ $G\neq s^2I$），后者主要惩罚外在曲率（(1.8)）。**局部正则不能替代全局项**，反之亦然。

**正确的表述应当是：** 局部度量正则限制了模型"通过拉伸/压缩参数化来降低能量"的自由度；它与全局等距项一起，把模型推向"等距 + 低能量"的可展子流形，但**不排除弯曲**。

### 1.6 "局部各向同性约束与低能量目标可能冲突"——在什么意义下成立（定量）

这句话需要精确化。分三个层面：

**(a) 隐空间能量梯度的切向限制（严格成立）.** 令 $\hat E(z):=E_{\mathrm{pot}}(f(z))$， $g_M:=M^{-1}\nabla_q E_{\mathrm{pot}}$（ $M$-梯度，满足 $dE[\delta q]=\langle g_M,\delta q\rangle_M$）。则

$$
\nabla_z\hat E=J^\top M g_M .
\tag{1.10}
$$

若 $J^\top MJ=s^2I$，则 $P_T:=s^{-2}JJ^\top M$ 是 $M$-正交投影（ $P_T^2=s^{-4}JJ^\top M JJ^\top M=s^{-2}JJ^\top M=P_T$， $M$-对称），且

$$
\lVert\nabla_z\hat E\rVert^2
=g_M^\top MJJ^\top M g_M=s^2\lVert P_Tg_M\rVert_M^2
\le s^2\lVert g_M\rVert_M^2 ,
\tag{1.11}
$$

等号成立当且仅当 $g_M\in T_z$（力完全切向）。

*含义.* 定义**切向分数** $\tau(z):=\lVert P_Tg_M\rVert_M^2/\lVert g_M\rVert_M^2\in[0,1]$。在局部等距流形上， $\tau(z)$ 就是"沿流形滑动能消除的力的比例"。 $\tau(z)\to0$ 的区域是**卡住**的区域：沿流形怎么动都降不了能量，只能靠**改变流形本身**（弯曲，付 (1.8) 的代价；或破坏度量，付局部正则的代价）。**这正是 PAAS 的 $P(z)$ 项想定位的区域**——高能量 + 低切向分数 = 真正的"物理异常"，而不仅仅是"数值大"。

**注意（重要的限定）.** (1.11) 说的是**隐空间梯度**（固定 $\theta$ 时流形的几何）。对**参数梯度**，
$\nabla_\theta\hat E=(\partial f/\partial\theta)^\top\nabla_qE_{\mathrm{pot}}$，法向分量**并非**不可见——它会整体移动流形。所以"梯度被限制在切空间内"必须理解为"**流形上**的一阶能量下降方向被限制在切空间内"，而不是"参数更新被限制"。

**(b) 能量项与全局等距项的定量冲突.** 设在某点附近，能量沿法向 $N$（ $M$-单位法向量）有二阶展开
$E_{\mathrm{pot}}(q+\eta N)=E_{\mathrm{pot}}(q)+a\eta+\tfrac12c\eta^2+O(\eta^3)$， $a=\langle\nabla E,N\rangle$， $c=N^\top\nabla^2E_{\mathrm{pot}}N$。让流形沿 $N$ 弯曲一个曲率 $\kappa$（在切向尺度 $L$ 上），可以把该区域的能量降低约 $|a|\kappa L^2/2$（法向位移 $\eta\sim\kappa L^2/2$），代价是全局等距项 $\lambda\cdot\kappa^4L^4/(576s^4)$（由 (1.8)，取 $\lVert\mathrm{II}\rVert\sim\kappa L^2$）。极小化
$$
\Phi(\kappa)=-\frac{|a|\kappa L^2}{2}+\lambda\frac{\kappa^4L^4}{576\,s^4}
$$
得
$$
\kappa^\star=\Big(\frac{72\,|a|\,s^4}{\lambda L^2}\Big)^{1/3},
\qquad
\Phi(\kappa^\star)=-\frac{3}{8}|a|L^2\Big(\frac{72|a|s^4}{\lambda L^2}\Big)^{1/3}<0 .
\tag{1.12}
$$

*结论.* **在有限 $\lambda$ 下，能量项与全局等距项的最优解是一个"带曲率的局部等距流形"**，曲率 $\kappa^\star\propto(\lambda L^2)^{-1/3}$。 $\lambda\to\infty$ 时 $\kappa^\star\to0$，退化回线性（与 Prop 3.1 一致）。所以"局部各向同性约束与低能量目标冲突"应当表述为：

> 局部各向同性约束（禁止通过各向异性拉伸来降能量）与全局等距惩罚（禁止弯曲）共同作用时，模型只能通过**弯曲**来降能量，而弯曲的代价是 $\kappa^4$ 量级；因此在中等 $\lambda$ 下二者存在**可量化的张力**，其平衡点由 (1.12) 给出。

**(c) 局部约束确实封死了一条"廉价"的降能量路径.** 若没有局部约束，模型可以把参数化沿低能量方向**拉长**、沿高能量方向**压短**（各向异性），使 $\lVert\Delta q\rVert_M/\lVert\Delta z\rVert$ 沿不同方向不同，从而在不弯曲流形的前提下把更多参数体积放到低能量区域。这条路径的代价是全局等距项的 $\log^2 r$，其中 $r$ 是各向异性比。局部约束（各向同性）直接封死这条路。**这是"冲突"的第二种（更字面的）含义**：局部各向同性约束与"用各向异性换低能量"是直接矛盾的。定量地，若把度量从 $s^2I$ 改成 $\mathrm{diag}(\mu_1,\dots,\mu_d)$，能量项的下降与 $\sum_i(\mu_i-s^2)\langle\text{方向 }i\text{ 上的能量曲率}\rangle$ 成正比，而代价是 $\beta\lVert G/\bar\mu-I\rVert_F^2/d$（本仓库 `losses.py:58-64`） $= \beta\cdot\frac{d\,\mathrm{tr}(G^2)}{\mathrm{tr}(G)^2}-1$（各向异性度）。

**小结（Q1 答案）.**

| 论断 | 是否成立 | 依据 |
|---|---|---|
| 全局等距 $\Rightarrow$ 仿射 | **成立** | 定理 1.2（论文 Prop B.1） |
| 局部等距 $\Rightarrow$ 仿射 | **不成立** | 反例 1–4 |
| 局部度量正则会把模型锁回线性子空间 | **不成立** | 局部条件只约束一阶度量，对 $\mathrm{II}$ 无约束（1.4） |
| 局部各向同性约束与低能量目标冲突 | **部分成立，需限定** | (1.11) 切向限制；1.6(b) 的 $\kappa^\star\propto\lambda^{-1/3}$；1.6(c) 各向异性路径被封死 |

---

## 2. 改变采样分布对目标函数的影响

### 2.0 一个必须先说清楚的技术前提： $p_{\mathrm{hard}}$ 是原子的

按题设， $p_{\mathrm{hard}}(z_i)\propto\exp(S(z_i)/\tau)$ 定义在**有限候选池** $\mathcal{Z}=\{z_1,\dots,z_N\}$ 上，即

$$
p_{\mathrm{hard}}=\sum_{i=1}^N\pi_i\,\delta_{z_i},
\qquad
\pi_i=\frac{\exp(S(z_i)/\tau)}{\sum_j\exp(S(z_j)/\tau)} .
\tag{2.1}
$$

这是一个**离散测度**，而 $p_0$ 是勒贝格连续密度。于是混合分布

$$
p_{\mathrm{train}}=(1-\eta)p_0+\eta p_{\mathrm{hard}}
\tag{2.2}
$$

**不绝对连续于 $p_0$**（ $p_{\mathrm{train}}\not\ll p_0$）：密度比 $w(z)=p_{\mathrm{train}}(z)/p_0(z)$ 在 $z_i$ 处是 Dirac 尖峰，**作为密度不存在**。但我们真正需要的方向是反过来的（见 2.2）：

**命题 2.0（方向性 + 原子上的权重为零）.** 对 $\eta<1$，(i) $p_0\ll p_{\mathrm{train}}$，且 Radon–Nikodym 导数满足
$$
\frac{dp_0}{dp_{\mathrm{train}}}(z)=
\begin{cases}
\dfrac{1}{1-\eta}, & z\notin\{z_1,\dots,z_N\}\quad(\text{连续部分}),\\[4pt]
0, & z\in\{z_1,\dots,z_N\}\quad(\text{原子上}).
\end{cases}
\tag{2.2a}
$$
特别地 $\frac{dp_0}{dp_{\mathrm{train}}}\le\frac{1}{1-\eta}<\infty$。

*证明.* $p_{\mathrm{train}}\ge(1-\eta)p_0$（作为测度），故 $p_0\ll p_{\mathrm{train}}$。在连续部分上 $dp_{\mathrm{train}}=(1-\eta)p_0\,dz+\eta\sum_i\pi_i\delta_{z_i}$，去掉零测集后密度为 $(1-\eta)p_0$，比值为 $1/(1-\eta)$；在原子 $z_i$ 上， $p_0$ 的质量为 0 而 $p_{\mathrm{train}}$ 的质量为 $\eta\pi_i>0$，故导数为 0。 $\square$

**这个命题有两个直接后果：**

1. **权重有界**： $\omega(z):=dp_0/dp_{\mathrm{train}}\le 1/(1-\eta)$，**混合采样本身保证了重要性权重不会爆炸**。这与"纯 hard 采样"（ $\eta=1$）形成对比：此时 $p_0\not\ll p_{\mathrm{hard}}$， $dp_0/dp_{\mathrm{hard}}$ 根本不存在，估计量无定义。
2. **从池里直接抽出来的原子样本，对 $p_0$-期望的贡献精确为 0。** 换句话说，**如果 $p_{\mathrm{hard}}$ 保持原子形式，硬样本在"保持原目标不变"这件事上不携带任何信息**——有效样本量恰好退化为 $(1-\eta)B$（这在 2.2 中会再次出现）。

> **因此：若要让硬样本对 $p_0$-目标有非零贡献，必须把 $p_{\mathrm{hard}}$ 光滑化，并且按光滑后的分布实际采样：**
> $$
> \tilde p_{\mathrm{hard}}(z)=\sum_{i=1}^N\pi_i\,\phi_{h_{\mathrm{kde}}}(z-z_i),
> \qquad \phi_{h_{\mathrm{kde}}}=\mathcal{N}(0,h_{\mathrm{kde}}^2I_d),
> \tag{2.2b}
> $$
> 即"选一个池中点 $z_i$（概率 $\pi_i$）**再加一个高斯抖动** $h_{\mathrm{kde}}\xi$"。此时 $p_{\mathrm{train}}=(1-\eta)p_0+\eta\tilde p_{\mathrm{hard}}$ 有密度， $\omega$ 在全空间上为
> $$
> \omega(z)=\frac{p_0(z)}{(1-\eta)p_0(z)+\eta\tilde p_{\mathrm{hard}}(z)}\le\frac{1}{1-\eta}.
> \tag{2.2c}
> $$
> **KDE 的带宽 $h_{\mathrm{kde}}$ 是一个新的超参数**：太小则权重在池点附近接近 0（退化为原子情形），太大则 $p_{\mathrm{hard}}$ 被抹平、失去"聚焦难样本"的意义。

后文凡写 $w(z)=p_{\mathrm{train}}(z)/p_0(z)$ 均指光滑化后的版本（(2.2b)）， $\omega=1/w$。

### 2.1 (a) 直接替换：优化的是哪个目标？

定义（记 $\mathcal{E}_\theta(z):=E_{\mathrm{pot}}(f_\theta(z))$）

$$
L_{\mathrm{train}}(\theta)=\mathbb{E}_{z\sim p_{\mathrm{train}}}[\mathcal{E}_\theta(z)]
+\lambda\,\mathbb{E}_{z,z'\sim p_{\mathrm{train}}\otimes p_{\mathrm{train}}}[\ell_\theta(z,z')].
\tag{2.5}
$$

把 (2.2) 展开：

$$
\begin{aligned}
L_{\mathrm{train}}(\theta)
&=(1-\eta)\,\mathbb{E}_{p_0}[\mathcal{E}]+\eta\,\mathbb{E}_{p_{\mathrm{hard}}}[\mathcal{E}]\\
&\quad+\lambda\Big[(1-\eta)^2\mathbb{E}_{p_0\otimes p_0}[\ell]
+2\eta(1-\eta)\mathbb{E}_{p_0\otimes p_{\mathrm{hard}}}[\ell]
+\eta^2\mathbb{E}_{p_{\mathrm{hard}}\otimes p_{\mathrm{hard}}}[\ell]\Big].
\end{aligned}
\tag{2.6}
$$

**注意交叉项系数是 $2\eta(1-\eta)$ 而不是 $\eta(1-\eta)$**（ $\ell$ 对称， $p_0\otimes p_{\mathrm{hard}}$ 与 $p_{\mathrm{hard}}\otimes p_0$ 各贡献一次）。这一点在实现里极易写错。

**与原目标的关系（重要性权重写法）.** 用 $w(z)=p_{\mathrm{train}}(z)/p_0(z)$，

$$
\mathbb{E}_{p_{\mathrm{train}}}[\mathcal{E}]=\mathbb{E}_{p_0}\big[w(z)\mathcal{E}(z)\big],
\qquad
\mathbb{E}_{p_{\mathrm{train}}\otimes p_{\mathrm{train}}}[\ell]
=\mathbb{E}_{p_0\otimes p_0}\big[w(z)w(z')\ell(z,z')\big].
\tag{2.7}
$$

所以 $L_{\mathrm{train}}$ 是**原目标 $L$ 的加权（重加权）版本**，权重为 $w(z)$（能量项）与 $w(z)w(z')$（成对项）。差值：

$$
\begin{aligned}
L_{\mathrm{train}}-L
&=\eta\big(\mathbb{E}_{p_{\mathrm{hard}}}[\mathcal{E}]-\mathbb{E}_{p_0}[\mathcal{E}]\big)\\
&\quad+\lambda\Big[2\eta(1-\eta)\big(\mathbb{E}_{p_0\otimes p_{\mathrm{hard}}}[\ell]-\mathbb{E}_{p_0\otimes p_0}[\ell]\big)
+\eta^2\big(\mathbb{E}_{p_{\mathrm{hard}}\otimes p_{\mathrm{hard}}}[\ell]-\mathbb{E}_{p_0\otimes p_0}[\ell]\big)\Big].
\end{aligned}
\tag{2.8}
$$

**它优化的不是原目标。** 一般地 $\arg\min L_{\mathrm{train}}\neq\arg\min L$。若 $p_{\mathrm{hard}}$ 集中在高损失区域，则在**当前** $\theta$ 处 (2.8) 的每一项都为正（ $L_{\mathrm{train}}(\theta)>L(\theta)$），但这只是"当前点"的比较，与极小点无关。

**偏差的显式上界.** 若单样本损失有界， $|\mathcal{E}_\theta(z)|\le M_E$， $|\ell_\theta(z,z')|\le M_\ell$（实现中由 $\varepsilon$ 截断保证有限，见 `losses.py:37`），则由 $\mathbb{E}_{p_{\mathrm{train}}}[g]-\mathbb{E}_{p_0}[g]=\eta(\mathbb{E}_{p_{\mathrm{hard}}}[g]-\mathbb{E}_{p_0}[g])$ 及 $|\mathbb{E}_{p_h}[g]-\mathbb{E}_{p_0}[g]|\le 2\lVert g\rVert_\infty$：

$$
\boxed{\ \big|L_{\mathrm{train}}(\theta)-L(\theta)\big|
\le 2\eta M_E+4\eta\lambda M_\ell\ }.
\tag{2.9}
$$

**这是 PAAS 的"偏差-方差旋钮"：偏差线性于 $\eta$。** 同时它提示实现上应当**截断单对损失**（clip $\ell$），否则 $M_\ell$ 巨大、界没有意义、梯度也不稳。

### 2.2 (b) 成对项的重要性修正

**目标.** 用 $p_{\mathrm{train}}$ 的样本**无偏**估计原目标 $L$ 的成对项 $I:=\mathbb{E}_{p_0\otimes p_0}[\ell]$。

**联合密度比.** 成对项是 $(z,z')$ 的函数，样本来自乘积分布 $p_{\mathrm{train}}\otimes p_{\mathrm{train}}$，故权重必须是**联合密度比**

$$
\frac{p_0(z)p_0(z')}{p_{\mathrm{train}}(z)p_{\mathrm{train}}(z')}
=\frac{1}{w(z)w(z')}.
\tag{2.10}
$$

> **符号约定提醒.** 题面写"权重应该是 $w(z)w(z')$"，若 $w:=p_{\mathrm{train}}/p_0$，则**保持原目标不变**的估计量用的是 $1/(w(z)w(z'))$；若把 $w$ 定义成 $p_0/p_{\mathrm{train}}$，才是 $w(z)w(z')$。二者互为倒数，**不能混用**：用 $w(z)w(z')$ 去乘会把目标变成 $\mathbb{E}_{p_0}[w^2\ell]=\mathbb{E}_{p_{\mathrm{train}}}[w\ell]$，既不是原目标也不是 $L_{\mathrm{train}}$。

**无偏估计量（严格表述）.** 设 $z_1,\dots,z_B\overset{\text{iid}}{\sim}p_{\mathrm{train}}$， $\omega_i:=1/w(z_i)$。则

$$
\boxed{\ \widehat I_{\mathrm{IS}}
=\frac{1}{B(B-1)}\sum_{i\neq j}\omega_i\omega_j\,\ell_\theta(z_i,z_j)\ }
\tag{2.11}
$$

满足 $\mathbb{E}[\widehat I_{\mathrm{IS}}]=I$。

*证明.*
$$
\mathbb{E}\big[\omega_i\omega_j\ell(z_i,z_j)\big]
=\iint p_{\mathrm{train}}(z)p_{\mathrm{train}}(z')
\frac{p_0(z)}{p_{\mathrm{train}}(z)}\frac{p_0(z')}{p_{\mathrm{train}}(z')}
\ell(z,z')\,dz\,dz'
=\iint p_0(z)p_0(z')\ell(z,z')\,dz\,dz'=I .
$$
对 $i\neq j$ 求平均即得。 $\square$

**为什么必须排除对角项.** 原始实现（`losses.py:33-39`）用 `sum(...,axis=1)` 再 `mean`，即 $\frac{1}{B^2}\sum_{i,j}\ell_{ij}$。在 $\varepsilon$ 截断下 $\ell_{ii}=0$（`log(ρσ·0+ε) − log(0+ε) = 0`），故它等于 $\frac{B-1}{B}\cdot\frac{1}{B(B-1)}\sum_{i\neq j}\ell_{ij}$，**自带 $-1/B$ 的相对偏差**（ $B=32$ 时约 $-3.1\%$）。这个偏差对所有方法一致，无害；但**一旦引入权重， $\ell_{ii}$ 不再自动为 0**（ $\ell_{ii}=0$ 仍然成立，因为 $\ell$ 本身为 0；但归一化常数必须改成 $B(B-1)$，否则权重和不为 1）。因此：**加权版本必须显式去掉对角并改用 $B(B-1)$ 归一化**。

**方差分析（有界性）.**

$$
\mathbb{E}\big[(\omega_i\omega_j\ell_{ij})^2\big]
=\iint \frac{p_0(z)^2}{p_{\mathrm{train}}(z)}\frac{p_0(z')^2}{p_{\mathrm{train}}(z')}\ell(z,z')^2\,dz\,dz'
\le\frac{1}{(1-\eta)^2}\,\mathbb{E}_{p_0\otimes p_0}[\ell^2] .
\tag{2.12}
$$

（用到 (2.2c)。）所以**二阶矩至多被放大 $(1-\eta)^{-2}$ 倍**（ $\eta=0.25$ 时 $1.78$ 倍）。这与"重要性权重可以很大"的直觉相反——**在混合采样下权重有上界 $1/(1-\eta)$**。真正的问题不是权重爆炸，而是：

**有效样本量塌缩.** 在 $p_{\mathrm{hard}}$ 主导的区域， $p_0/p_{\mathrm{train}}\approx 0$，这些样本对 $p_0$-期望几乎**没有贡献**。于是 $\widehat I_{\mathrm{IS}}$ 的有效样本量至多为 $B_0\approx(1-\eta)B$，方差

$$
\mathrm{Var}(\widehat I_{\mathrm{IS}})\ \gtrsim\ \frac{\mathrm{Var}_{p_0}(\ell)}{(1-\eta)B}
\tag{2.13}
$$

——**比"老老实实用 $p_0$ 采样"还差一个 $1/(1-\eta)$ 因子**。 $\eta=0.25$ 时方差大 $33\%$。

**结论（重要）.** 如果目标真的只是"保持原目标不变"，那么**纯重要性修正（PAAS-IS）是一个方差更大、期望相同的估计量，严格劣于原实现**。硬样本唯一能帮上忙的方式是：(i) 改变目标（PAAS-Biased）；(ii) 作为**控制变量**降低方差。下面给出在 batch=32、成对求和的原始实现下**可用的**估计量。

#### 配方 1（推荐）：分层采样 + 精确混合分解（无权重、无密度估计）

既然 batch 本来就要组装成" $(1-\eta)$ 比例来自 $p_0$、 $\eta$ 比例来自 $p_{\mathrm{hard}}$"，那就**分别**用两个子批估计 (2.6) 的三块。记 $I_0$（ $|I_0|=B_0$）为 $p_0$ 子批， $I_1$（ $|I_1|=B_1$）为 $p_{\mathrm{hard}}$ 子批， $B_0+B_1=B$：

$$
\widehat L_{\mathrm{strat}}
=(1-\eta)\frac{1}{B_0}\sum_{i\in I_0}\mathcal{E}_i+\eta\frac{1}{B_1}\sum_{j\in I_1}\mathcal{E}_j
+\lambda\Big[(1-\eta)^2\widehat\ell_{00}+2\eta(1-\eta)\widehat\ell_{01}+\eta^2\widehat\ell_{11}\Big],
\tag{2.14}
$$

$$
\widehat\ell_{00}=\frac{1}{B_0(B_0-1)}\!\!\sum_{\substack{i,i'\in I_0\\ i\neq i'}}\!\!\ell_{ii'},\quad
\widehat\ell_{01}=\frac{1}{B_0B_1}\sum_{i\in I_0}\sum_{j\in I_1}\ell_{ij},\quad
\widehat\ell_{11}=\frac{1}{B_1(B_1-1)}\!\!\sum_{\substack{j,j'\in I_1\\ j\neq j'}}\!\!\ell_{jj'} .
\tag{2.15}
$$

**性质.** 对 (2.5) 严格无偏（条件于候选池固定）；**不需要任何密度比**；作为分层估计量，其方差**不大于**"从混合分布直接采 $B$ 个样本再求平均"的朴素估计量（分层抽样定理）。梯度同样无偏。 $B=32,\eta=0.25$ 时 $B_0=24,B_1=8$，三块分别有 $552$、 $192$、 $56$ 对。

**唯一的软肋**： $\widehat\ell_{11}$ 只有 $56$ 对且全部来自 8 个样本（高相关），方差最大，而它只占 $\eta^2=6.25\%$ 的权重。**建议监控 $\widehat\ell_{11}$ 的跨步方差**，必要时把 $B_1$ 提高到 $12$（ $\eta=0.375$）或对 $\ell$ 做截断。

#### 配方 2（PAAS-IS 的最简实现）：只用 $p_0$ 子批

$$
\widehat I_{00}=\frac{1}{B_0(B_0-1)}\sum_{i\neq i'\in I_0}\ell_{ii'},\qquad
\widehat{\mathcal{E}}_{00}=\frac{1}{B_0}\sum_{i\in I_0}\mathcal{E}_i .
\tag{2.16}
$$

无偏、零权重、方差 $\mathrm{Var}_{p_0}(\ell)/B_0$。**硬样本被完全浪费**——这正是"保持原目标不变"的代价：PAAS-IS 在期望上等价于 Original，只是把 batch 从 32 缩到 24。**因此 PAAS-IS 应当被定位为"诊断对照"，不是改进方法**（见 2.4）。

#### 配方 3（控制变量）：让硬样本真正降低方差

由 (2.2) 反解 $p_0=(p_{\mathrm{train}}-\eta p_{\mathrm{hard}})/(1-\eta)$，代入得**恒等式**

$$
\mathbb{E}_{p_0\otimes p_0}[\ell]
=\frac{1}{(1-\eta)^2}\Big[\mathbb{E}_{q\otimes q}[\ell]-2\eta\,\mathbb{E}_{q\otimes p_{\mathrm{hard}}}[\ell]
+\eta^2\mathbb{E}_{p_{\mathrm{hard}}\otimes p_{\mathrm{hard}}}[\ell]\Big],\quad q=p_{\mathrm{train}} .
\tag{2.17}
$$

右边每一项都能用分层 batch 直接估（把合并后的 batch 当作 $q$ 的样本即可），**同样不需要密度比**。于是有两个无偏估计量： $\widehat I_{00}$（配方 2）与 $\widehat I_{\mathrm{mix}}$（配方 3）。取凸组合

$$
\widehat I_{\mathrm{CV}}=(1-c)\widehat I_{00}+c\,\widehat I_{\mathrm{mix}},
\qquad
c^\star=\frac{\mathrm{Cov}(\widehat I_{00},\widehat I_{\mathrm{mix}})}{\mathrm{Var}(\widehat I_{\mathrm{mix}})}\ (\text{实践中用滑动平均估计})
\tag{2.18}
$$

即标准控制变量法。这是**唯一**能让硬样本在"不改目标"的前提下带来收益的途径。代价： $\widehat I_{\mathrm{mix}}$ 是两个几乎相等量的差，方差上界约 $(1-\eta)^{-4}$（ $\eta=0.25$ 时 $3.2$ 倍），所以 $c$ 必须自适应、不能固定为 1。

#### 配方 4（若坚持用权重）：自归一化 + 截断

$$
\widehat I_{\mathrm{SNIS}}
=\frac{\sum_{i\neq j}\min(\omega_i,\bar\omega)\min(\omega_j,\bar\omega)\ell_{ij}}
{\sum_{i\neq j}\min(\omega_i,\bar\omega)\min(\omega_j,\bar\omega)},
\tag{2.19}
$$

有偏（ $O(1/B)$），但在 $\omega$ 有界 (2.2c) 时偏差很小；**注意分子分母必须用同一组截断权重**。若 $\eta$ 接近 1，截断阈值 $\bar\omega$ 是必需的（此时 (2.2c) 的界 $1/(1-\eta)$ 失效）。

### 2.3 (c) 两个版本的精确数学定义

**PAAS-Biased（直接用 $p_{\mathrm{train}}$ 采样，不修正）.**

$$
\boxed{
\theta^\star_{\mathrm{PB}}=\arg\min_\theta
\Big\{\mathbb{E}_{z\sim p_{\mathrm{train}}}[\mathcal{E}_\theta(z)]
+\lambda\,\mathbb{E}_{z,z'\sim p_{\mathrm{train}}\otimes p_{\mathrm{train}}}[\ell_\theta(z,z')]\Big\}
}
\tag{2.20}
$$

推荐估计量：配方 1（分层，精确无偏）。它优化的目标是 (2.6)，与原目标相差 (2.8)，偏差上界 (2.9)。

**PAAS-IS（重要性修正）.**

$$
\boxed{
\theta^\star_{\mathrm{PIS}}=\arg\min_\theta
\Big\{\mathbb{E}_{z\sim p_0}[\mathcal{E}_\theta(z)]
+\lambda\,\mathbb{E}_{z,z'\sim p_0\otimes p_0}[\ell_\theta(z,z')]\Big\}
\equiv \theta^\star_{\mathrm{original}}
}
\tag{2.21}
$$

**但**用 $p_{\mathrm{train}}$ 的样本 + 联合密度比 (2.10) 来估计（配方 2/3/4）。**目标函数与 Original 完全相同**，差别只在估计量（方差更大）。

**PAAS-IS 的正确定位：它是一个"控制实验"**——它把"采样噪声/方差"与"目标改变"两个因素分离开。任何 PAAS-IS 相对 Original 的差异都只能来自随机性；**如果 PAAS-IS 显著差于 Original，说明实现有 bug 或方差过大**，而不是方法有问题。

### 2.4 (d) "保持原目标不变"是否必要？

我们的真实目标是"学出一个好的降阶子空间"，评价指标是下游量：参考构型的投影误差、轨迹误差、能量覆盖、有效秩。原损失只是**代理**。在这个意义下：

#### 支持"必须保持原目标"的论证

1. **可比性与可复现性.** 原目标是论文分析的对象（Prop 3.1： $\lambda\to\infty,\sigma\to0$ 时退化为线性模态分析）。改了目标就改了问题，与论文、与 baseline 的比较失去意义。
2. **理论保证继承.** Prop B.1 / Prop 3.1 的结论都是在 $p_0$ 期望下成立的；换成 $p_{\mathrm{train}}$ 后这些结论**不再适用**（例如 $p_{\mathrm{hard}}$ 集中在尾部时， $\mathbb{E}_{p_{\mathrm{train}}}[\ell]$ 主要由大 $\lVert\Delta z\rVert$ 的点对主导，而 (1.8) 显示 $\ell\propto\lVert\Delta\rVert^4$，**惩罚被放大**，等效于增大了 $\lambda$）。
3. **安全性.** 若"hard"样本其实是噪声（数值垃圾、单元翻转），IS 修正保证不会把梯度长期压在坏样本上。
4. **$p_0$ 是评价分布.** 如果最终用 $p_0$ 采样评估，那么训练目标与评估目标一致时，训练-评估 gap 最小。

#### 反对"必须保持原目标"的论证

1. **模型类必然误设定（misspecified）.** $d\ll n$ 的 decoder 不可能精确表示低能量流形。经典结论（Shimodaira 2000）：**在模型误设定时，重要性加权 M-估计的渐近风险（按测试分布 $p_0$ 度量）可以严格低于不加权的 M-估计**，最优权重不是均匀的。直觉：误设定时，"在哪些区域拟合得准"是一种资源分配，最优分配不是按 $p_0$ 的质量分配，而是向"误差大且可修正"的区域倾斜。**这是 PAAS-Biased 最强的理论支撑。**
2. **$p_0$ 的质量集中在"已经学会"的区域.** 损失的两个项在 $\lVert z\rVert$ 大时最大（能量 $\propto\lVert z\rVert^2$ 以上，等距误差 $\propto\lVert\Delta\rVert^4$），但 $p_0$ 在那里的质量指数衰减。**原目标系统性地欠加权它自己最难的部分**，而这部分恰恰决定了子空间的"覆盖范围"。
3. **优化效率.** 硬样本挖掘/课程学习的全部动机就是"把梯度花在能降损失的地方"。在固定 batch 下， $p_0$ 采样的 batch 里 hard 样本占比 $\ll1$，梯度信噪比低。
4. **方差-偏差权衡可控.** 由 (2.9)，偏差线性于 $\eta$，且可通过 $\eta\to0$ 退火完全消除。

#### 我们应当如何设计实验来区分这两种目标

**核心原则：评估分布固定为 $p_0$、评估尺度固定为 $\rho=1$（见第 5 节），训练分布可变。**

| 实验 | 目的 |
|---|---|
| **E1 阶梯消融**：Original（线性 $\rho$， $p_0$）/ FAE（自适应 $\rho$， $p_0$）/ PAAS-Biased（线性 $\rho$， $p_{\mathrm{train}}$）/ PAAS-IS（线性 $\rho$， $p_{\mathrm{train}}$+修正）/ Combined（FAE+PAAS-Biased） | 把"调度"、"采样"、"目标改变"三个因素分开 |
| **E2 PAAS-IS 校验**：PAAS-IS vs Original，3 个随机种子 | 期望：差异在种子噪声内。若显著更差 $\Rightarrow$ 实现 bug 或方差过大（先修 bug 再谈别的） |
| **E3 收尾打磨（polish）**：PAAS-Biased 训练到最后 $10\%\text{–}20\%$ 步时令 $\eta\to0$ | 若 $p_0$-测试指标在打磨后保持或提升 $\Rightarrow$ 偏差没有伤害；若变差 $\Rightarrow$ 发生了遗忘 |
| **E4 $\eta$ 扫描**： $\eta\in\{0,0.1,0.25,0.5\}$，固定 $\tau$ | 检验 (2.9) 的"偏差线性于 $\eta$"；观察 $p_0$ 指标随 $\eta$ 的非单调性 |
| **E5 $\tau$ 扫描**： $\tau\in\{0.1,0.5,1,\infty\}$（ $\infty$ 即均匀， $p_{\mathrm{train}}=p_0$） | $\tau=\infty$ 必须复现 Original；这是实现正确性的端到端检查 |
| **E6 双测试集**：固定 $p_0$ 测试集（主指标）+ "hard 区域"测试集（用**最终模型**重算 $S$ 得到的 $p_{\mathrm{hard}}$ 采样，或 $\lVert z\rVert$ 大的尾部样本） | 区分"整体变好"与"只是把难区域换了个地方差" |
| **E7 下游指标**：投影误差 `proj_rel`、轨迹误差 `traj_mass_rms`（`evaluation/metrics.py`） | 代理指标变好但下游不变好 $\Rightarrow$ 采样只是过拟合了代理 |
| **E8 分数稳定性**：把候选池打分成两半（独立随机方向 $u$、独立能量评估），算 $S$ 的 Spearman 相关 | 相关性低 $\Rightarrow$ 分数被噪声主导，PAAS 退化为随机采样（见第 8 节） |

**主指标**必须是在固定 $p_0$ 测试集上、 $\rho=1$、 $s(1)$ 下算的：能量均值/p95、伸长比中位数与 p05/p95、翻转率、有效秩 + $\mathrm{tr}(G)$、投影误差。

---

## 3. 指标 $D(z)$ 与原损失的关系

记 $D_h(z)$ 为 (0.4) 中步长为 $h$ 的版本（显式标出 $h$）。

### 3.1 $D_h(z)$ 就是"点对距离固定为 $h$"的等距项

**命题 3.1.** 对任意 $h>0$ 与单位向量 $u$，

$$
\log^2\frac{\lVert f_\theta(z+hu)-f_\theta(z)\rVert_M}{s(\rho)h}
=\ell_\theta(z,z+hu).
\tag{3.1}
$$

*证明.* 直接把 $z'=z+hu$ 代入 (0.2)： $\lVert z-z'\rVert=h$，故
$r(z,z+hu)=\lVert f(z+hu)-f(z)\rVert_M/(s(\rho)h)$，而 $\ell=\log^2 r$。 $\square$

于是

$$
\boxed{\ D_h(z)=\mathbb{E}_{u\sim\mathrm{Unif}(\mathbb{S}^{d-1})}\big[\ell_\theta(z,z+hu)\big]\ }
\tag{3.2}
$$

**$D_h$ 不是"另一个"指标，它就是原等距项在"点对距离 $=h$、方向均匀"这一层上的条件期望。**

### 3.2 $h\to0$ 的极限

**命题 3.2.** 若 $f$ 是 $C^2$ 的，则

$$
D_0(z):=\lim_{h\to0}D_h(z)
=\mathbb{E}_u\Big[\log^2\frac{\lVert J(z)u\rVert_M}{s(\rho)}\Big]
=\frac14\,\mathbb{E}_u\Big[\log^2\frac{u^\top G(z)u}{s(\rho)^2}\Big].
\tag{3.3}
$$

*证明.* $f(z+hu)-f(z)=hJ(z)u+\tfrac{h^2}{2}D^2f(z)[u,u]+O(h^3)$。取 $M$-模平方：
$\lVert f(z+hu)-f(z)\rVert_M^2=h^2u^\top Gu+O(h^3)$。故
$\frac{\lVert f(z+hu)-f(z)\rVert_M}{s h}=\frac{\sqrt{u^\top Gu}}{s}\big(1+O(h)\big)$，取 $\log$ 后 $O(h)$ 项在 $h\to0$ 时消失。 $\square$

**含义.** $D_0(z)$ **只依赖 pull-back 度量 $G(z)$**，即只依赖一阶信息；它**看不见**曲率（命题 1.5 的 $-\tfrac1{12}\lVert\mathrm{II}\rVert^2$ 项在 $h\to0$ 时消失）。因此：

> $D(z)$ 是原等距项的**局部（一阶）版本**；原等距项 = 局部版本 + 曲率贡献。

### 3.3 有限 $h$ 的偏差展开

把 3.2 的展开推到 $O(h^2)$：

$$
\lVert f(z+hu)-f(z)\rVert_M^2
=h^2u^\top Gu+h^3\langle Ju,D^2f[u,u]\rangle_M
+h^4\Big(\tfrac13\langle Ju,D^3f[u^3]\rangle_M+\tfrac14\lVert D^2f[u,u]\rVert_M^2\Big)+O(h^5).
$$

记 $A(u):=u^\top G u$， $B(u):=\langle Ju,D^2f[u,u]\rangle_M$，则

$$
\log r=\tfrac12\log\frac{A}{s^2}+\frac{h}{2}\frac{B}{A}+O(h^2),
$$

$$
\boxed{\ D_h(z)=D_0(z)+\frac{h}{2}\,\mathbb{E}_u\Big[\log\frac{A(u)}{s^2}\cdot\frac{B(u)}{A(u)}\Big]+O(h^2)\ }.
\tag{3.4}
$$

**关键观察.** 若 $f$ 局部等距，则 $A(u)\equiv s^2$ 且 $B(u)\equiv0$（命题 1.5 的证明），于是 **(3.4) 的 $O(h)$ 偏差项恒为零**， $D_h(z)=D_0(z)+O(h^2)$。进一步用 $\langle Ju,D^3f[u^3]\rangle_M=-\lVert\mathrm{II}(u,u)\rVert_M^2$（命题 1.5 的证明）代入 $h^4$ 系数：

$$
D_h(z)=\underbrace{D_0(z)}_{=0\text{（局部等距）}}
+\frac{h^4}{576\,s^4}\mathbb{E}_u\big[\lVert\mathrm{II}(u,u)\rVert_M^4\big]+O(h^5).
\tag{3.5}
$$

与 (1.8) 完全一致（ $\Delta=hu$）。**所以：偏差的主项是"局部度量误差 $\times$ 曲率"；对已经局部等距的模型， $D_h$ 对 $h$ 极其不敏感（四阶小量）。**

**中心差分更准.** 若改用中心差分
$D_h^{c}(m)=\mathbb{E}_u\big[\log^2\frac{\lVert f(m+hu/2)-f(m-hu/2)\rVert_M}{sh}\big]$，
则 $f(m+hu/2)-f(m-hu/2)=hJu+\tfrac{h^3}{24}D^3f[u^3]+O(h^5)$（偶次项相消），故**对一般映射** $D_h^c=D_0+O(h^2)$（一阶偏差消失），对局部等距映射 $D_h^c=D_0+O(h^4)$。实现上中心差分每次方向需要 2 次前向，但可以**与 $f(m)$ 复用**： $f(m\pm hu/2)$ 两个点都要算，而 $f(m)$ 在能量项里已经算过——所以前向次数是 $2K$（而非 $K+1$）。**只有当 $O(h)$ 偏差是瓶颈时才值得。**

### 3.4 $D$ 的期望与 $\lambda\cdot$（等距项）的精确关系

**定理 3.3（精确恒等式）.** 设 $z,z'\overset{\text{iid}}{\sim}p_0=\mathcal{N}(0,I_d)$。令 $\Delta=z'-z$， $m=\frac{z+z'}2$， $h=\lVert\Delta\rVert$， $u=\Delta/h$。则 $m\sim\mathcal{N}(0,\tfrac12I_d)$， $\Delta\sim\mathcal{N}(0,2I_d)$， $m\perp\Delta$， $u\sim\mathrm{Unif}(\mathbb{S}^{d-1})$， $u\perp h$，且 $h^2\sim 2\chi^2_d$。于是

$$
\boxed{
\mathbb{E}_{z,z'\sim p_0}[\ell_\theta(z,z')]
=\mathbb{E}_{h^2\sim 2\chi^2_d}\Big[\ \mathbb{E}_{m\sim\mathcal{N}(0,I_d/2)}\big[D_h^{c}(m)\big]\ \Big]
}
\tag{3.6}
$$

*证明.* 正态的线性变换： $m,\Delta$ 联合高斯， $\mathrm{Cov}(m,\Delta)=\tfrac12(\mathrm{Cov}(z,z')-\mathrm{Cov}(z,z))=0$，故独立。 $m$ 的协方差 $\tfrac14(I+I)=\tfrac12I$； $\Delta$ 的协方差 $I+I=2I$。 $\Delta=h u$ 的球坐标分解给出 $u$ 均匀且独立于 $h$。代入 $\ell=\log^2\frac{\lVert f(m+hu/2)-f(m-hu/2)\rVert_M}{sh}$ 即得。 $\square$

**与 $\mathbb{E}_{z\sim p_0}[D_h(z)]$ 的差别（两处，都必须知道）.**

1. **基点分布不同.** (3.6) 里基点是 $m\sim\mathcal{N}(0,I_d/2)$（方差 $1/2$），而候选池从 $p_0=\mathcal{N}(0,I_d)$ 采（方差 $1$）。若想让 $D$ 的平均与损失完全对齐，池应当从 $\mathcal{N}(0,I_d/2)$ 采；但**不推荐**——池应当覆盖我们关心的区域（ $p_0$），而 (3.6) 的 $I/2$ 只是"成对中点"的副产品。
2. **$h$ 的分布不同.** 损失在 $h^2\sim2\chi^2_d$ 上平均， $h$ 的典型值是
   $$
   \mathbb{E}[h]=2\frac{\Gamma((d+1)/2)}{\Gamma(d/2)}\approx\sqrt{2d}\Big(1-\frac{1}{4d}\Big),
   $$
   $d=2$ 时 $\mathbb{E}[h]=\sqrt{\pi}\approx1.77$， $d=8$ 时约 $3.9$。**损失由"远距离点对"主导，而 $D$ 探测的是 $h\to0$。** 二者不是同一量的近似，而是**互补的两个尺度**。

**定量关系.** 结合 (3.3)(3.5)(3.6)：

$$
\lambda\,\mathbb{E}_{z,z'}[\ell]
=\lambda\,\mathbb{E}_{h^2\sim2\chi^2_d}\Big[\mathbb{E}_{m}\big[D_0(m)\big]\Big]
+\frac{\lambda}{576s^4}\mathbb{E}_{m,h,u}\big[h^4\lVert\mathrm{II}_m(u,u)\rVert_M^4\big]+\cdots
\tag{3.7}
$$

$$
\lambda\,\mathbb{E}_{z\sim p_0}[D_h(z)]
=\lambda\,\mathbb{E}_{z\sim p_0}[D_0(z)]+\frac{\lambda h}{2}\mathbb{E}\Big[\log\frac{A}{s^2}\frac{B}{A}\Big]+O(\lambda h^2).
\tag{3.8}
$$

**结论.** $\lambda\mathbb{E}[D]$ 是 $\lambda\cdot$（等距项）中" $h\to0$ 的那一层"；二者的差正是**曲率贡献**（(3.7) 第二项，量级 $\kappa^4L^4/s^4$）。因此 PAAS 的 $D$ 项**不是**原损失的替代品，而是它的**一阶诊断**： $D$ 大 $\Rightarrow$ 局部度量被拉伸/压缩（各向异性或尺度错）； $D$ 小但 $\ell$ 大 $\Rightarrow$ 度量对但流形弯了。

### 3.5 计算代价： $D$ 比完整 Jacobian 便宜多少

| 量 | decoder 前向次数 | 额外存储 | 备注 |
|---|---|---|---|
| 能量 $P(z)$ | $1$（ $f(z)$，batch 内复用） | $B\times n$ | 已在损失里算过 |
| $D_h(z)$（单侧差分， $K$ 个方向） | $K$（ $f(z)$ 复用） | $N\times K\times n$ | 无需反向 |
| $D_h^c$（中心差分） | $2K$ | $N\times 2K\times n$ | 偏差 $O(h^2)$ |
| 完整 Jacobian $J$（`jacfwd`） | $d$ 次 JVP | $N\times n\times d$ | $G=J^\top MJ$ 再 $O(nd^2)$ |
| $C(z)$（需 $G$ 的谱） | $d$ 次 JVP + $d\times d$ 特征分解 | 同上 | |

**结论.**
- 若只需要 $D$：**$K$ 次前向 vs $d$ 次 JVP**。当 $K<d$ 时更便宜； $d\le8$ 时**没有本质差别**（JVP 与一次前向同量级）。真正的节省在于： $D$ 不需要保留 $n\times d$ 的 Jacobian、不需要 $O(nd^2)$ 的 $J^\top MJ$、不需要特征分解，且**$f(z)$ 已在能量项里算过**。
- 若同时需要 $C$（要 $G$ 的谱），则 Jacobian 已经必须算，此时 $D$ 的边际成本反而更低（ $K$ 次前向 vs 已有 $J$ 的 $d$ 个切向量）。**实践中 $C$ 才是昂贵的那个**（见第 8 节）。
- **无偏替代方案.** 用 JVP 直接算 $Ju$（精确，无 $h$ 偏差、无舍入误差）， $K$ 次 JVP 即可得到 $\log^2(\lVert Ju\rVert_M/s)$ 的 $K$ 样本平均。**强烈建议在 float32 下用 JVP 代替有限差分**（见 3.6）。

### 3.6 用随机方向 $u$ 估计：偏差与方差

估计量（ $K$ 个方向， $u_k\overset{\text{iid}}{\sim}\mathrm{Unif}(\mathbb{S}^{d-1})$）：

$$
\widehat D_{h,K}(z)=\frac1K\sum_{k=1}^K\log^2\frac{\lVert f(z+hu_k)-f(z)\rVert_M}{s(\rho)h}.
\tag{3.9}
$$

**偏差**只有 $h$ 的偏差（(3.4)）： $\mathbb{E}[\widehat D_{h,K}]=D_h(z)=D_0(z)+O(h)$，与 $K$ 无关。

**方差**来自 $u$ 的抽样。记 $X(u):=u^\top G u$。对均匀方向有标准结果：

$$
\mathbb{E}_u[X]=\frac{\mathrm{tr}(G)}{d},\qquad
\mathbb{E}_u[X^2]=\frac{\mathrm{tr}(G)^2+2\,\mathrm{tr}(G^2)}{d(d+2)},
$$

$$
\mathrm{Var}_u(X)=\frac{2\big(\mathrm{tr}(G^2)-\mathrm{tr}(G)^2/d\big)}{d+2}.
\tag{3.10}
$$

（验证： $G=I$ 时 $\mathrm{Var}=0$。）定义**各向异性度** $a(G):=\frac{d\,\mathrm{tr}(G^2)}{\mathrm{tr}(G)^2}\ge1$（ $=1$ 当且仅当 $G\propto I$）。则

$$
\mathrm{CV}^2(X)=\frac{\mathrm{Var}(X)}{\mathbb{E}[X]^2}=\frac{2d\,(a-1)}{d+2}.
\tag{3.11}
$$

用 delta 方法， $\mathrm{Var}_u(\log X)\approx\mathrm{CV}^2(X)$，故

$$
\boxed{\ \mathrm{Var}\big(\widehat D_{h,K}\big)\approx\frac{1}{K}\cdot\frac14\,\mathrm{Var}_u\Big(\log^2\frac{X}{s^2}\Big)
\ \approx\ \frac{1}{K}\cdot\frac14\Big[4\big(\mathbb{E}\log\tfrac{X}{s^2}\big)^2+\,2\,\mathrm{Var}(\log X)\Big]\cdot\mathrm{Var}(\log X)\ }
\tag{3.12}
$$

**关键性质：当 $G\propto I$（局部等距）时 $a=1$， $\mathrm{Var}_u(X)=0$，估计量方差为零**——所有方向给出同一个值。反之各向异性越强、 $K$ 越少，方差越大。

**$K$ 的选取（启发式）.** 令 $\delta=\mathbb{E}_u[\log^2(X/s^2)]/4=D_0$。相对误差 $\mathrm{SE}/\delta\approx\sqrt{\mathrm{Var}(\log^2X)/(4K)}/\delta$。要使相对误差 $\le\varepsilon_{\mathrm{rel}}$，取

$$
K\gtrsim \frac{\mathrm{Var}_u(\log^2(X/s^2))}{4\varepsilon_{\mathrm{rel}}^2\delta^2}.
\tag{3.13}
$$

实践中：**$K=8$ 起步**（ $d=2$ 时 8 个方向已足够； $d=8$ 且强各向异性时取 $K=16$）。**并用同一组 $u_1,\dots,u_K$（common random numbers）给候选池里所有点打分**——这样分数之间的比较是"配对的"，排序稳定性大幅提升（PAAS 只关心排序，不关心绝对值）。

**$h$ 太小会怎样（数值抵消）.** 在浮点下， $f(z+hu)-f(z)$ 的相对误差约为 $\varepsilon_{\mathrm{mach}}\lVert f(z)\rVert/(h\lVert Ju\rVert_M)$，于是

$$
\mathrm{std}\big(\log r\big)\ \gtrsim\ \frac{\varepsilon_{\mathrm{mach}}\lVert f(z)\rVert_M}{h\,s(\rho)} .
\tag{3.14}
$$

float32（ $\varepsilon_{\mathrm{mach}}\approx6\times10^{-8}$）、 $\lVert f(z)\rVert_M\sim10^2$（ $n\sim10^4$ 个 DOF）、 $s\sim1$：要使噪声 $<10^{-2}$，需 $h\gtrsim6\times10^{-4}$。**$\rho$ 很小的时候更糟**：由 (0.3)， $\lVert J_f\rVert\propto\rho$ 而 $s(\rho)\propto\sqrt\rho$，故 $\lVert f\rVert_M/(hs)$ 中的 $s$ 变小、噪声变大。**训练早期（ $\rho\approx0.02$） $D$ 的有限差分估计基本是噪声。** 结论：

- float32 下取 $h\in[10^{-3},10^{-2}]$；float64 下可取到 $10^{-6}$；
- 或者**直接用 JVP**（ $Ju$ 精确，无抵消误差），这是推荐做法；
- 做一次 $h$ 与 $h/2$ 的对比即可估出偏差量级（Richardson 外推）。

**$h$ 太大会怎样.** $O(h)$ 偏差（(3.4)）随曲率增长；当 $h$ 大到 $\lVert\mathrm{II}(u,u)\rVert h^2\sim s^2$ 时， $D_h$ 已经不是在测度量，而是在测全局等距误差（回到 $\ell$ 本身）。粗略上界： $h\ll 1/\kappa_{\max}$，其中 $\kappa_{\max}$ 是流形的最大主曲率。**经验值 $h=10^{-2}$（相对隐空间尺度 1）通常是安全窗口。**

**小结（Q3 答案）.** $D_h$ 与原等距项**精确同源**（命题 3.1）； $h\to0$ 时退化为只依赖 $G$ 的一阶量 (3.3)；原损失在 $h^2\sim2\chi^2_d$ 上平均（定理 3.3），因此 $\lambda\mathbb{E}[D]$ 刻画的是等距项的**局部层**，与曲率层互补；代价是 $K$ 次前向（vs $d$ 次 JVP 的完整 Jacobian），在 $d$ 小的时候主要省在内存与无需特征分解；随机方向估计的方差由 (3.12) 控制， $h$ 的选择受 (3.14) 的数值噪声与曲率偏差两头夹击。

---

## 4. 指标 $C(z)$ 与"隐空间维度退化"

### 4.1 谱、有效秩与"只用到少数方向"

$G(z)=J(z)^\top M J(z)\in\mathbb{R}^{d\times d}$ 是对称半正定的，特征值 $\mu_1\ge\dots\ge\mu_d\ge0$。记 $T=\sum_i\mu_i=\mathrm{tr}(G)$， $p_i=\mu_i/T$。

**命题 4.1（ $r_{\mathrm{eff}}$ 的性质）.** $r_{\mathrm{eff}}=\exp(H(p))$， $H(p)=-\sum p_i\log p_i$ 为 Shannon 熵。则

1. $1\le r_{\mathrm{eff}}\le d$；
2. $r_{\mathrm{eff}}=d\iff p_i=1/d\ \forall i\iff \mu_1=\dots=\mu_d\iff G=cI$（**局部等距**，尺度 $\sqrt c$）；
3. $r_{\mathrm{eff}}=1\iff p$ 是点质量 $\iff \mathrm{rank}(G)=1$（**局部一维退化**）；
4. 尺度不变： $G\mapsto cG$ 不改变 $r_{\mathrm{eff}}$；
5. 与参与率（participation ratio）的关系： $\mathrm{PR}=1/\sum_ip_i^2=T^2/\mathrm{tr}(G^2)\in[1,d]$，且
   $$
   \mathrm{PR}\ \le\ r_{\mathrm{eff}}\ \le\ d .
   \tag{4.1}
   $$
   （因为 $H_1(p)\ge H_2(p)=-\log\sum p_i^2$，即 $H(p)\ge-\log\sum p_i^2$。）

*证明.* 1–3 是熵的初等性质；4 显然；5 由 Rényi 熵的单调性 $H_1\ge H_2$。 $\square$

**与"隐空间只用到少数方向"的联系.** $G$ 的零空间 $\ker J(z)$ 就是"在该点**不产生任何运动**的隐空间方向"。若 $\mu_i\approx0$，则第 $i$ 个方向上 $\lVert Jv_i\rVert_M^2=\mu_i\approx0$：模型在该点附近**只用了 $d-1$ 个（甚至更少）方向**。 $r_{\mathrm{eff}}$ 正是"实际被使用的方向数"的连续版本：

| $r_{\mathrm{eff}}$ | 几何含义 | 对训练的含义 |
|---|---|---|
| $\approx d$ | $G\approx cI$：局部等距， $d$ 个方向都被均匀使用 | 理想状态；但**必须同时检查 $c$ 是否等于 $s(\rho)^2$** |
| 中等 | 部分方向被压缩（各向异性） | 模型在"用不同的拉伸换能量"，与等距项冲突 |
| $\approx1$ | $\mathrm{rank}(G)\approx1$：局部只剩一个方向在动 | **维度退化（mode collapse）**， $d-1$ 个隐维度是死维度 |

**$C(z)=1-r_{\mathrm{eff}}(z)/d\in[0,1-1/d]$**： $C=0$ 最好， $C=1-1/d$ 最差。

### 4.2 为什么必须同时报告 $\mathrm{tr}(G)$

**核心问题： $r_{\mathrm{eff}}$（以及 $C$）对尺度完全不变。** 考虑一个"几乎不动"的 decoder： $f_\theta(z)=\bar q+\varepsilon\,Az$， $\varepsilon\to0$。则 $G=\varepsilon^2A^\top MA$。若 $A^\top MA\propto I$，则

$$
r_{\mathrm{eff}}=d,\qquad C=0,\qquad \text{但}\quad \mathrm{tr}(G)/d=\varepsilon^2\lVert A\rVert^2\to0 .
$$

**这个"几乎不动的空间"会拿到满分。** 这不是假想：训练早期 $\rho$ 很小， $f=\bar q+\rho g$ 的 $\mathrm{tr}(G)\propto\rho^2$， $C$ 天然接近 0——**如果只看 $C$，会误以为模型已经学会了等距**。

**必须同时报告的三个量.**

1. **局部尺度** $\bar\mu(z):=\mathrm{tr}(G(z))/d$，以及它与目标 $s(\rho)^2=2\rho\sigma$ 的比值
   $$
   \delta_s(z):=\log\frac{\mathrm{tr}(G(z))}{d\,s(\rho)^2}\quad(\text{目标}=0).
   \tag{4.2}
   $$
2. **归一化有效秩** $r_{\mathrm{eff}}/d$（即 $1-C$）。
3. **尺度感知的度量偏差**（同时含尺度与各向异性）
   $$
   \mathcal{M}(z):=\frac{1}{d}\Big\lVert \frac{G(z)}{s(\rho)^2}-I_d\Big\rVert_F^2
   =\frac1d\sum_{i=1}^d\Big(\frac{\mu_i}{s^2}-1\Big)^2 .
   \tag{4.3}
   $$
   $\mathcal{M}(z)=0\iff G=s^2I$，**恰好是局部等距条件**，且对尺度敏感。

**三者之间的定量关系（把"各向异性"与"尺度"分开）.** 令 $T=\mathrm{tr}(G)$， $c:=T/(d s^2)$， $p_i=\mu_i/T$。则 $\mu_i/s^2=cd\,p_i$，故

$$
\mathcal{M}=\frac1d\sum_i(cd\,p_i-1)^2
=d\,c^2\sum_i p_i^2-2c+1
=\frac{d\,c^2}{\mathrm{PR}}-2c+1 .
\tag{4.4}
$$

对固定的各向异性（固定 $\mathrm{PR}$）关于 $c$ 求极小： $c^\star=\mathrm{PR}/d$， $\mathcal{M}_{\min}=1-\mathrm{PR}/d$。因此

$$
\boxed{\ 1-\frac{\mathrm{PR}}{d}\ \le\ \mathcal{M}(z)\ \le\ \infty,\qquad
\mathcal{M}=1-\frac{\mathrm{PR}}d\ \Longleftrightarrow\ \frac{\mathrm{tr}(G)}{d\,s^2}=\frac{\mathrm{PR}}{d}\ }
\tag{4.5}
$$

结合 (4.1) 的 $\mathrm{PR}\le r_{\mathrm{eff}}$，得

$$
C(z)=1-\frac{r_{\mathrm{eff}}}{d}\ \le\ 1-\frac{\mathrm{PR}}{d}\ \le\ \mathcal{M}(z).
\tag{4.6}
$$

**读法.** $C$ 是 $\mathcal{M}$ 的一个**下界型**代理： $C$ 小只说明"各向异性弱"，**完全不能保证尺度对**；而 $\mathcal{M}$ 把两者都算进去。**因此报告 $C$ 时必须同时报告 $\delta_s$（或 $\mathrm{tr}(G)/d$）**，否则会出现"归一化有效秩很高但子空间几乎不动"的假阳性。

> 本仓库已有的 `losses.py:58-64` 的 `local_metric_loss` 用 $G/(\mathrm{tr}(G)/d)-I$，**同样是尺度不变的**，因此它也无法单独发现"几乎不动"的解。评估时应当补上 $\mathcal{M}$ 或 $\delta_s$。

### 4.3 退化在原损失里的表现（为什么 $C$ 是"早期预警"）

若某点 $z$ 处 $\mathrm{rank}(G(z))=1$（设 $v$ 是唯一的非零方向），则对 $z'=z+\Delta$ 且 $\Delta\perp v$：

$$
f(z+\Delta)-f(z)=J\Delta+O(\lVert\Delta\rVert^2)=O(\lVert\Delta\rVert^2),
\qquad
r(z,z')=\frac{O(\lVert\Delta\rVert^2)}{s\lVert\Delta\rVert}=O(\lVert\Delta\rVert)\to0,
$$

于是 $\ell(z,z')=\log^2r\to+\infty$。**局部退化会在全局等距项上产生巨大的惩罚**——但注意这是**平均**意义上的： $p_0$ 的质量集中在 $\lVert z\rVert$ 小的区域，尾部（ $\lVert z\rVert$ 大、 $p_0$ 质量小）的退化对 $p_0$-期望的贡献被指数压低。**这正是 $C(z)$ 的价值：它是一个逐点的、便宜的早期预警信号，能发现"整体平均还行、局部已经塌了"的区域。**

### 4.4 使用 $C$ 时的三条注意事项

1. **不要用 $C$ 单独做判据**（4.2）。 $C$ 与 $\delta_s$ 一起报。
2. **$r_{\mathrm{eff}}$ 是逐点的**，应报告其在 $p_0$ 上的**均值与下分位数**（如 p05），因为退化往往是局部的。
3. **$C$ 与 $D$ 高度相关但不冗余**： $D_0(z)=\tfrac14\mathbb{E}_u[\log^2(u^\top Gu/s^2)]$ 惩罚的是"度量的对数偏差的平方"， $C$ 惩罚的是"谱的熵"。当 $G=cI$ 但 $c\neq s^2$ 时，**$C=0$ 而 $D_0=\tfrac14\log^2(c/s^2)>0$**；当 $G$ 各向异性但迹恰好等于 $ds^2$ 时， $D_0>0$ 且 $C>0$。**$D$ 抓尺度+各向异性， $C$ 只抓各向异性**——这是把两者都放进评分的理由。

---

## 5. 公平性约束：所有方法必须以相同的 $\rho=1$ 结束

### 5.1 问题的设定

记方法 $m$ 训练结束时所处的探索尺度为 $\rho_m\in(0,1]$。由 (0.3)，decoder 为 $f_\theta(z;\rho)=\bar q+\rho\,g_\theta(z)$；由命题 0.1，其等距目标尺度为 $s(\rho_m)=\sqrt{2\rho_m\sigma}$。**方法 A 在 $\rho=1$ 结束，方法 B 在 $\rho_f<1$ 结束。**

### 5.2 不公平性的定量形式

**(i) 能量项： $\rho_f$ 到 $\rho_f^2$ 倍的虚假优势.** 把 $f=\bar q+\rho g(z)$ 代入势能并在 seed 附近展开：

$$
E_{\mathrm{pot}}(\bar q+\rho g)=E_{\mathrm{pot}}(\bar q)
+\rho\,\langle\nabla E_{\mathrm{pot}}(\bar q),g\rangle
+\tfrac{\rho^2}{2}g^\top\nabla^2E_{\mathrm{pot}}(\bar q)\,g+O(\rho^3\lVert g\rVert^3).
\tag{5.1}
$$

记"能量超出量" $\Delta E(z;\rho):=E_{\mathrm{pot}}(f(z;\rho))-E_{\mathrm{pot}}(\bar q)$。则

$$
\boxed{\ \frac{\Delta E(z;\rho_f)}{\Delta E(z;1)}
\ \in\ [\rho_f,\ \rho_f^2]\quad\text{（线性项主导时为 }\rho_f\text{，二次项主导时为 }\rho_f^2\text{）}\ }
\tag{5.2}
$$

**B 的能量"更好"完全是因为它形变更小。** $\rho_f=0.8$ 时，B 凭空获得 $20\%\text{–}36\%$ 的能量优势； $\rho_f=0.5$ 时是 $50\%\text{–}75\%$。

**(ii) 等距项：方向相反的偏差.** B 的实际伸长比（用**它自己的**目标尺度算）

$$
r_B(z,z')=\frac{\rho_f\lVert\Delta g\rVert_M}{\sqrt{\rho_f}\,s(1)\lVert\Delta z\rVert}
=\sqrt{\rho_f}\cdot r^{(1)}(z,z'),
\qquad r^{(1)}:=\frac{\lVert\Delta g\rVert_M}{s(1)\lVert\Delta z\rVert}.
\tag{5.3}
$$

故

$$
\boxed{\ \ell_B=\big(\log r_B\big)^2
=\ell^{(1)}+\tfrac14\log^2\rho_f+\log\rho_f\cdot\log r^{(1)}\ }
\tag{5.4}
$$

特别地，若" $\rho=1$ 的那套权重"是完美等距（ $r^{(1)}\equiv1$），则 $\ell_B=\tfrac14\log^2\rho_f>0$： $\rho_f=0.8$ 时 $+0.0124$， $\rho_f=0.5$ 时 $+0.120$。**B 在等距项上被罚，在能量项上被奖。**

**(iii) 投影误差：线性膨胀.** 设 $\rho=1$ 的模型能精确表示参考构型 $q_{\mathrm{ref}}=\bar q+g(z^\star)$， $D:=\lVert q_{\mathrm{ref}}-\bar q\rVert_M$。则在 $\rho_f$ 下， $f(z^\star;\rho_f)=\bar q+\rho_f(q_{\mathrm{ref}}-\bar q)$，其到 $q_{\mathrm{ref}}$ 的 $M$-距离为 $(1-\rho_f)D$。在"可达集是 $\rho_f$ 倍缩放"的假设下，

$$
\boxed{\ \mathrm{proj\_abs}_B\ \gtrsim\ (1-\rho_f)\,\lVert q_{\mathrm{ref}}-\bar q\rVert_M\ }
\tag{5.5}
$$

**B 的投影误差被系统性地抬高 $(1-\rho_f)D$。**

**(iv) 可达集体积： $\rho_f^d$ 倍.** $\mathrm{Range}(f(\cdot;\rho_f))-\bar q=\rho_f\cdot\mathrm{Range}(g)$，故 $d$ 维体积 $\propto\rho_f^d$、直径 $\propto\rho_f$。翻转率也随形变减小而下降（B 在 `inversion` 上也占便宜）。

**汇总表（ $\rho_f<1$ 的系统性后果）**

| 指标 | 方向 | 定量 |
|---|---|---|
| 能量均值 / p95 | **B 虚好** | $\times[\rho_f,\rho_f^2]$ (5.2) |
| 翻转率 | **B 虚好** | 形变更小 $\Rightarrow$ 更少翻转 |
| 等距残差（按自身尺度） | B 虚差 | $+\tfrac14\log^2\rho_f$ (5.4) |
| 投影误差 | B 虚差 | $\gtrsim(1-\rho_f)D$ (5.5) |
| 可达集体积 | B 虚差 | $\times\rho_f^d$ |

**结论.** 提前结束的方法在**目标函数的两项上被反向偏置**，因此：

> **总损失的比较完全不可解释；任何单一指标的比较都带有可预测方向的偏差。** "用更小的形变范围换更低的能量"就是 (5.2) 定量描述的虚假优势。

### 5.3 消除不公平性的评估协议

**协议 A（推荐，主协议）.**

1. **训练侧**：所有方法必须在**同一步**到达 $\rho=1$。本仓库 `schedule.py:56-62` 的自适应调度已有"地板"机制（`refine_frac` 之前线性强制推进到 1），**必须保留**；同时记录 `forced_advances`（被强制推进的次数）作为诊断。
2. **训练侧**：所有方法在 $\rho=1$ 上的**训练步数必须相同**。否则"更多全尺度训练"与"更好的探索"混淆——这正是 `fixed` 调度（先快速升到 1 再全程全尺度）作为对照存在的原因。**报告每个方法的 `steps_at_rho_1`。**
3. **评估侧**：所有指标一律用 **$\rho=1$ 的 decoder** 与 **$s(1)=\sqrt{2\sigma}$ 的目标**计算（`evaluation/metrics.py` 中 `rho` 参数统一传 1.0，`stretch_stats` 的目标尺度用 $\sqrt{2\sigma}$ 而非 $\sqrt{2\rho\sigma}$）。
4. **报告**：每个方法记录 $\rho_{\mathrm{final}}$、`steps_at_rho_1`、`forced_advances`、训练耗时（含 PAAS 的池刷新开销）。

**协议 B（退路：某方法确实到不了 $\rho=1$，例如发散）.** 此时**不要**直接比较原始指标，改用**统一投影到相同目标尺度**：

1. 先在 $\rho=1$、 $s(1)$ 下测该模型的**实际伸长比中位数** $\bar r$（`stretch_stats` 的 `stretch_median`）。
2. 构造重标定模型 $\tilde f(z)=\bar q+\bar r^{-1}\big(f(z;\rho_f)-\bar q\big)$，使其中位伸长比在 $s(1)$ 下等于 1。
3. 在 $\tilde f$ 上报告等距指标（此时与其它方法可比），能量按 $\tilde E\approx\bar r^{-2}\Delta E$（二次主导）换算后报告。
4. **明确标注这是重标定后的结果，不是训练所得模型**，并同时给出原始数值。

**协议 C（禁止）.** 用各自训练结束时的 $\rho_m$ 直接比较能量/翻转率/伸长比——这正是 (5.2)(5.4) 描述的偏差来源。

**一个容易忽略的陷阱.** 评估时若把" $\rho=1$"重新喂给一个在 $\rho_f$ 训练的模型（即协议 A 的第 3 条），其伸长比会变成 $r^{(1)}=r_B/\sqrt{\rho_f}$，**偏大**（(5.3)）——即"在 $\rho_f$ 训练、在 1 评估"会**反向**惩罚该方法。因此协议 A 的第 1、2 条（训练期就必须到达 $\rho=1$）是**不可省略**的；评估侧统一只是必要条件，不是充分条件。

---

## 6. PAAS 的理论动机是否成立

### 6.1 从优化角度：为什么把样本集中到高损失区域可能更快降损失

**(a) 梯度的信噪比.** 把 $p_0$ 离散化为 $K$ 个区域， $\pi_k$ 为其 $p_0$ 质量， $\ell_k(\theta)$ 为该区域的平均损失。则

$$
\nabla_\theta L=\sum_k\pi_k\nabla\ell_k,
\qquad
\mathrm{Var}(\widehat{\nabla L})=\frac1B\Big(\sum_k\pi_k\lVert\nabla\ell_k\rVert^2-\lVert\nabla_\theta L\rVert^2\Big).
\tag{6.1}
$$

$p_0$ 的质量集中在 $\lVert z\rVert$ 小的区域，而损失（能量 $\propto\lVert z\rVert^2$ 以上、等距误差 $\propto\lVert\Delta\rVert^4$）在尾部最大。**结果是： $\pi_k$ 小的区域恰好是 $\lVert\nabla\ell_k\rVert$ 大的区域，它们对 (6.1) 的贡献被 $\pi_k$ 压低。** 一次 SGD 步的期望损失下降约为 $\eta\lVert\nabla L\rVert^2$，而 $\lVert\nabla L\rVert^2\le\sum_k\pi_k\lVert\nabla\ell_k\rVert^2$（Jensen），当 $\pi_k$ 与 $\lVert\nabla\ell_k\rVert^2$ **反相关**时两者差距很大——**这正是"重要性采样向高梯度范数区域倾斜可以降低梯度方差"的经典结论**（Zhao & Zhang 2015： $q^\star\propto\lVert\nabla\ell\rVert$ 在固定期望梯度下最小化方差）。PAAS 的 $S(z)$ 就是 $\lVert\nabla\ell(z)\rVert$ 的一个廉价代理（能量 $P$、度量失真 $D$、退化 $C$）。

**(b) 课程学习效应（自动的）.** 训练早期 $\rho$ 小、模型处处都差， $S$ 在池上分布集中 $\Rightarrow p_{\mathrm{hard}}$ 接近均匀 $\Rightarrow p_{\mathrm{train}}\approx p_0$；随着训练推进，主体区域被解决， $S$ 的分布拉开， $p_{\mathrm{hard}}$ 自动锐化。**PAAS 因此自带一个"由易到难"的课程**，与 FAE 的 $\rho$ 课程在**两个正交维度**上互补： $\rho$ 控制"探索范围多大"，PAAS 控制"范围内重点学哪里"。

**(c) 对 U-统计量（成对项）的额外好处.** 配方 1 的三块中， $\widehat\ell_{11}$（hard-hard 对）恰好是**两个都很难的点**构成的点对——它们在 $\lVert\Delta z\rVert$ 大、模型又差的区域，是信息量最大的点对。同时 $\widehat\ell_{01}$（p0-hard 交叉）提供"从易到难"的过渡对。

**(d) 误设定下的最优加权（最强论证）.** 见 2.4：模型类必然误设定时，按测试分布 $p_0$ 加权并非最优；Shimodaira (2000) 证明在误设定下存在严格优于均匀加权的权重。PAAS-Biased 就是这种"有偏但更优"的加权。

### 6.2 风险

**(a) 灾难性遗忘 / 分布漂移（定量）.** 由 (2.9)， $|L_{\mathrm{train}}-L|\le 2\eta M_E+4\eta\lambda M_\ell$：**偏差线性于 $\eta$**，且混合采样保留了 $(1-\eta)$ 的 $p_0$ 质量作为**持续回放**。若 $\eta\to1$，则 $p_{\mathrm{train}}=p_{\mathrm{hard}}$， $p_0$ 主体被完全放弃 $\Rightarrow$ 遗忘 + 重要性权重无界（2.0）。**混合采样是遗忘的第一道防线。**

**(b) 非平稳目标.** $p_{\mathrm{hard}}$ 由**当前**模型打分决定， $\theta$ 一变它就变 $\Rightarrow$ 目标函数随时间漂移，SGD 的收敛性分析不再适用。缓解：

- 每 $R$ 步才刷新一次候选池（ $R\in[50,200]$），**块内采样律固定**（本仓库 `trainer.py` 的 block 结构天然支持）；
- 分数做 EMA： $\bar S^{(t)}=(1-\kappa)\bar S^{(t-1)}+\kappa S^{(t)}$， $\kappa\in[0.2,0.5]$；
- 温度退火： $\tau$ 从大到小（先宽后窄）。

**(c) 噪声样本主导 / 赢家诅咒（定量）.** 分数本身是噪声估计（ $K$ 个方向、一次能量评估）。设 $S=S_{\mathrm{true}}+\varepsilon$， $\varepsilon\sim\mathcal{N}(0,\sigma_\varepsilon^2)$， $\mathrm{Var}(S_{\mathrm{true}})=\sigma_t^2$。则给定观测分数 $S$，真分数的条件期望为

$$
\mathbb{E}[S_{\mathrm{true}}\mid S]=\mu+\frac{\sigma_t^2}{\sigma_t^2+\sigma_\varepsilon^2}(S-\mu)=\mu+\rho_{\mathrm{rel}}(S-\mu),
\qquad
\rho_{\mathrm{rel}}:=\frac{\sigma_t^2}{\sigma_t^2+\sigma_\varepsilon^2}\in[0,1].
\tag{6.2}
$$

**被选中的"高分样本"的真实分数被压缩了 $\rho_{\mathrm{rel}}$ 倍**——若 $\rho_{\mathrm{rel}}\ll1$，PAAS 实际上是在**按噪声采样**，等价于随机采样但更贵。**可操作的判据：用独立的两半打分算 $S$ 的 Spearman 相关 $\varrho$； $\varrho\approx\rho_{\mathrm{rel}}$。要求 $\varrho\gtrsim0.5$**（实验 E8）。缓解：增大 $K$、EMA、增大池 $N\gg B$、限制 $\pi_{\max}$。

**(d) 尾部不可学.** hard 区域常常是 $\lVert z\rVert$ 大的尾部，模型在那里是**外推**；等距误差因曲率（1.8）而**不可约**。把梯度压到不可约损失上是浪费，甚至导致发散。缓解：

- **硬过滤**：把翻转率超过阈值（如 `inversion > 0.01`）的候选从池中剔除——翻转的构型是"不可能"的，不是"难但可学"的；
- **半径截断**：只保留 $\lVert z\rVert^2\le \chi^2_{d,0.999}$ 的候选；
- **上限**： $\pi_i\le \pi_{\max}=10/N$，防止单个点垄断。

**(e) hard-hard 块方差大.** 见 2.2 配方 1 的软肋： $B_1=8$ 时只有 56 对且来自 8 个样本。

### 6.3 $\eta$ 与 $\tau$ 的选择准则（启发式）

**$\eta$（hard 样本占比）.**

- 默认 $\eta=0.25$（ $B=32$ 时 $B_1=8$， $B_0=24$）；
- **预热**： $\eta(t)=\eta_{\max}\cdot\min(1,\,t/t_{\mathrm{warm}})$， $t_{\mathrm{warm}}\approx5\%\text{–}10\%$ 总步数。理由： $\rho$ 很小时 $f$ 几乎是常数， $S$ 无意义（3.6）；
- **收尾打磨**：最后 $10\%\text{–}20\%$ 步令 $\eta\to0$（实验 E3）；
- 上界由 (2.9) 给出： $\eta\le0.3$ 时偏差 $\le$ 损失量程的 $60\%$（ $2\eta$ 系数），实践中足够安全。

**$\tau$（softmax 温度）——用一个可计算的量来定.** 关键指标是**池的有效样本量**

$$
N_{\mathrm{eff}}(\tau):=\frac{1}{\sum_{i=1}^N\pi_i^2}.
\tag{6.3}
$$

若把分数标准化为 $\mathrm{std}(S)=1$，并假设 $S_i\overset{\text{iid}}{\sim}\mathcal{N}(0,1)$、 $N$ 大，则 $\pi_i\propto e^{S_i/\tau}$， $\mathbb{E}[e^{cS}]=e^{c^2/2}$，

$$
\sum_i\pi_i^2\approx\frac{N\,e^{2/\tau^2}}{\big(N e^{1/(2\tau^2)}\big)^2}=\frac{e^{1/\tau^2}}{N}
\quad\Longrightarrow\quad
\boxed{\ \frac{N_{\mathrm{eff}}}{N}\approx e^{-1/\tau^2}\ }.
\tag{6.4}
$$

| $\tau$（以 $\mathrm{std}(S)$ 为单位） | $N_{\mathrm{eff}}/N$ | 评价 |
|---|---|---|
| $\infty$ | $1$ | 退化为 $p_0$（正确性检查，实验 E5） |
| $1.5$ | $0.64$ | 很温和 |
| $1.0$ | $0.37$ | **推荐起点** |
| $0.7$ | $0.13$ | 偏尖锐 |
| $0.5$ | $0.018$ | 过尖锐，接近 argmax |

**准则：先标准化 $S$（零均值单位方差），再取 $\tau\in[0.7,1.5]$，使 $N_{\mathrm{eff}}/N\in[0.13,0.64]$ 且 $\pi_{\max}\le10/N$。** 标准化是必须的——它让 $\tau$ 与 $\rho$、与三个指标的绝对量级无关（3.6 指出这些量级随训练剧烈变化）。

**$\alpha,\beta,\gamma$（三个指标的权重）.** 先各自归一化到 $[0,1]$（第 7 节），再取 $\alpha=\beta=\gamma=1/3$ 为默认；做消融 $\alpha=1,\beta=\gamma=0$ 等。**不要**用未归一化的原始量直接加权—— $E_{\mathrm{pot}}$ 跨池可以差几个数量级。

### 6.4 混合采样如何缓解遗忘（小结）

$$
p_{\mathrm{train}}=(1-\eta)p_0+\eta p_{\mathrm{hard}}
$$

1. **持续回放**：每一步的梯度都含 $(1-\eta)$ 权重的 $p_0$ 项，主体区域不会被丢弃；
2. **偏差有界**：(2.9) 的 $2\eta$ 上界，且 $\eta$ 可退火到 0（打磨阶段完全恢复原目标）；
3. **权重有界**：(2.2c) 保证 PAAS-IS 的重要性权重 $\le1/(1-\eta)$，方差可控；
4. **控制变量**： $p_0$ 分量与 $p_{\mathrm{hard}}$ 分量的差是"难-易"对比，可用于方差缩减（2.2 配方 3）。

---

## 7. 可直接实现的伪代码（含张量形状）

> 记号：`M` 为 `mass_free`，形状 $(n,)$；`decode(params,z,rho)` 为 `decoder.py:30`；`E_pot` 为 `system.potential_energy`；`inv_rate` 为 `system.inversion_rate`。
> **所有形状都显式写出**；`eps=1e-8`（float32）。

### 7.1 超参数（默认值）

```
B        = 32        # batch size
d        = latent_dim          # 2..8
n        = n_free              # 自由度
N        = 4096      # 候选池大小（>> B）
K        = 8         # D 的随机方向数
h        = 1e-2      # 有限差分步长（float32；或改用 JVP，见 3.6）
R        = 100       # 候选池刷新间隔（步）
eta_max  = 0.25      # hard 样本占比上限
t_warm   = 0.05      # eta 预热（占总步数比例）
t_polish = 0.15      # 收尾打磨（占总步数比例），此阶段 eta -> 0
tau      = 1.0       # 作用于"标准化后的分数"
alpha, beta, gamma = 1/3, 1/3, 1/3
pi_max   = 10/N      # 单个候选的采样概率上限
ell_clip = 25.0      # 单对损失截断（log 比率 ~ +-5）
inv_tol  = 0.01      # 翻转率硬过滤阈值
r2_max   = chi2.ppf(0.999, d)   # 半径截断
```

### 7.2 归一化 + 截断（三个指标共用）

```python
def normalize(x, mask, qlo=0.01, qhi=0.99):
    """x: (N,)  mask: (N,) bool  ->  (N,) in [0,1]"""
    lo = jnp.quantile(x[mask], qlo)        # 标量
    hi = jnp.quantile(x[mask], qhi)        # 标量
    xc = jnp.clip(x, lo, hi)               # (N,)  截断到 [q01, q99]
    return (xc - lo) / (hi - lo + 1e-12)   # (N,)
```

> **为什么必须归一化**： $E_{\mathrm{pot}}$ 跨池可以差几个数量级； $D$ 的量级随 $\rho$ 剧烈变化（3.6）。不归一化则 $\alpha,\beta,\gamma$ 失去意义。**为什么必须截断**：防止单个极端点（如数值垃圾）把整段量程拉到 0。

### 7.3 候选池刷新（每 $R$ 步一次）

```python
def refresh_pool(params, rho, sigma, key):
    # ---- 1. 候选池 ----
    Z = jax.random.normal(key, (N, d))                    # (N, d)
    Q = jax.vmap(lambda z: decode(params, z, rho))(Z)     # (N, n)
    E = jax.vmap(lambda q: system.potential_energy(q, ef))(Q)   # (N,)
    inv = jax.vmap(system.inversion_rate)(Q)              # (N,)
    ok = (jnp.sum(Z**2, -1) <= r2_max) & (inv <= inv_tol) # (N,) bool

    # ---- 2. D(z)：局部距离失真（K 次 decoder 前向，f(z) 复用）----
    U = jax.random.normal(key, (K, d))                    # (K, d)
    U = U / jnp.linalg.norm(U, axis=1, keepdims=True)     # (K, d) 单位方向
    Zp = Z[:, None, :] + h * U[None, :, :]                # (N, K, d)
    Qp = jax.vmap(lambda z: decode(params, z, rho))(
            Zp.reshape(N*K, d)).reshape(N, K, n)          # (N, K, n)
    dQ = Qp - Q[:, None, :]                               # (N, K, n)
    num = jnp.sqrt(jnp.sum(M[None, None, :] * dQ**2, -1)) # (N, K)
    s = jnp.sqrt(2.0 * rho * sigma)                       # 标量
    logr = jnp.log(num / (s * h) + 1e-8)                  # (N, K)
    D_raw = jnp.mean(logr**2, axis=1)                     # (N,)

    # ---- 3. C(z)：局部退化（d 次 JVP + d×d 特征分解）----
    J = jax.vmap(jax.jacfwd(lambda z: decode(params, z, rho)))(Z)   # (N, n, d)
    G = jnp.einsum('nid,n,njd->nij', J, M, J)             # (N, d, d)
    mu = jnp.linalg.eigvalsh(G)                           # (N, d) 升序
    trG = jnp.sum(mu, -1)                                 # (N,)   <<< 必须记录
    p = mu / (trG[:, None] + 1e-30)                       # (N, d)
    reff = jnp.exp(-jnp.sum(p * jnp.log(p + 1e-30), -1))  # (N,)
    C_raw = 1.0 - reff / d                                # (N,)

    # ---- 4. 归一化 + 组合 ----
    Dn = normalize(D_raw, ok)                             # (N,)
    Pn = normalize(E, ok)                                 # (N,)
    Cn = normalize(C_raw, ok)                             # (N,)
    S  = alpha*Dn + beta*Pn + gamma*Cn                    # (N,)

    # ---- 5. 标准化 + softmax 采样分布 ----
    mu_S, sd_S = jnp.mean(S[ok]), jnp.std(S[ok])          # 标量, 标量
    S_std = (S - mu_S) / (sd_S + 1e-12)                   # (N,)
    S_std = jnp.where(ok, S_std, -jnp.inf)                # (N,) 屏蔽被剔除的候选
    pi = jax.nn.softmax(S_std / tau)                      # (N,)
    pi = jnp.minimum(pi, pi_max)                          # (N,) 概率上限
    pi = pi / jnp.sum(pi)                                 # (N,)

    diagnostics = {"trG": trG, "reff": reff, "D": D_raw, "E": E,
                   "scale_defect": jnp.log(trG/(d*s**2) + 1e-30),   # (4.2)
                   "metric_defect": jnp.sum((mu/s**2 - 1)**2, -1)/d} # (4.3)
    return Z, pi, diagnostics
```

> **形状自检**： $Z:(N,d)$， $Q:(N,n)$， $Zp:(N,K,d)$， $Qp:(N,K,n)$， $J:(N,n,d)$， $G:(N,d,d)$， $mu:(N,d)$， $pi:(N,)$。
> **代价**： $N(K+1)$ 次 decoder 前向 + $N\cdot d$ 次 JVP。 $N=4096,K=8,d=8$ 时约 $3.7\times10^4$ 次前向 + $3.3\times10^4$ 次 JVP，**相当于 1000 个 batch**——所以 $R$ 必须 $\ge50$（见第 8 节）。

### 7.4 batch 组装 + 损失（PAAS-Biased，分层精确估计量）

```python
def paas_loss(params, Z, pi, rho, sigma, lam, eta, key):
    B1 = int(round(eta * B)); B0 = B - B1                 # 标量
    # ---- batch 组装 ----
    z0  = jax.random.normal(key, (B0, d))                 # (B0, d) 来自 p0
    idx = jax.random.categorical(key, jnp.log(pi + 1e-30), shape=(B1,))  # (B1,) 有放回
    z1  = Z[idx]                                          # (B1, d) 来自 p_hard
    zb  = jnp.concatenate([z0, z1], axis=0)               # (B, d)
    # ---- 能量 ----
    Q = jax.vmap(lambda z: decode(params, z, rho))(zb)    # (B, n)
    E = jax.vmap(lambda q: system.potential_energy(q, ef))(Q)   # (B,)
    # ---- 成对项（全 batch 两两，与 losses.py 一致）----
    dq  = Q[:, None, :] - Q[None, :, :]                   # (B, B, n)
    ke  = 0.5 * jnp.sum(M[None, None, :] * dq**2, -1)     # (B, B)
    dz2 = jnp.sum((zb[:, None, :] - zb[None, :, :])**2, -1)     # (B, B)
    fac = jnp.log(rho*sigma*dz2 + 1e-8) - jnp.log(ke + 1e-8)    # (B, B)
    ell = jnp.minimum((0.5*fac)**2, ell_clip)             # (B, B)
    # ---- 三块分层估计（去掉对角）----
    e00 = ell[:B0, :B0]; e01 = ell[:B0, B0:]; e11 = ell[B0:, B0:]   # (B0,B0) (B0,B1) (B1,B1)
    l00 = (jnp.sum(e00) - jnp.trace(e00)) / (B0*(B0-1))   # 标量
    l01 = jnp.mean(e01)                                   # 标量（两个方向由系数 2 承担）
    l11 = (jnp.sum(e11) - jnp.trace(e11)) / max(B1*(B1-1), 1)      # 标量
    L = ((1-eta)*jnp.mean(E[:B0]) + eta*jnp.mean(E[B0:])
         + lam*((1-eta)**2*l00 + 2*eta*(1-eta)*l01 + eta**2*l11))   # 标量
    stats = {"E_p0": jnp.mean(E[:B0]), "E_hard": jnp.mean(E[B0:]),
             "l00": l00, "l01": l01, "l11": l11}
    return L, stats
```

> **若 $\eta=0$**： $B_1=0$，`l01`/`l11` 置 0，`L` 退化为原始损失（`losses.py:39` 的形式，只差 $1/B$ 的对角归一化）。**这是实现正确性的端到端检查。**

### 7.5 PAAS-IS 版本（保持原目标不变）

**最简形式（配方 2，推荐用于对照实验）**：只用 $p_0$ 子批。

```python
L_IS = jnp.mean(E[:B0]) + lam * l00          # 无偏，方差 Var/(B0)
```

**带权形式（配方 4，需要 $p_{\mathrm{hard}}$ 的密度）**：必须用 KDE 光滑化 (2.2b)，且**实际采样也要加同样的抖动**。

```python
def paas_is_loss(params, Z, pi, rho, sigma, lam, eta, key, h_kde=0.05):
    zb = sample_from_mixture(Z, pi, eta, key)             # (B, d)
    # --- 密度比 p0/p_train ---
    d2   = jnp.sum((zb[:, None, :] - Z[None, :, :])**2, -1)      # (B, N)
    logk = -0.5*d2/h_kde**2 - 0.5*d*jnp.log(2*jnp.pi*h_kde**2)   # (B, N)
    log_ph = jax.scipy.special.logsumexp(jnp.log(pi + 1e-30)[None, :] + logk, axis=1)  # (B,)
    log_p0 = -0.5*jnp.sum(zb**2, -1) - 0.5*d*jnp.log(2*jnp.pi)  # (B,)
    log_w  = jnp.log((1-eta) + eta*jnp.exp(log_ph - log_p0))    # (B,)
    omega  = jnp.exp(-log_w)                              # (B,) = p0/p_train <= 1/(1-eta)
    # --- 成对项（自归一化，必须去对角）---
    W = omega[:, None] * omega[None, :]                   # (B, B)
    off = 1.0 - jnp.eye(B)                                # (B, B)
    I_snis = jnp.sum(W * ell * off) / jnp.sum(W * off)    # 标量
    L = jnp.mean(E) + lam * I_snis                        # 标量
    return L, {"omega_max": jnp.max(omega), "ess": (jnp.sum(omega)**2)/jnp.sum(omega**2)}
```

> **注意**：`omega` 必须 $\le 1/(1-\eta)$（(2.2c)），用 `jnp.max(omega)` 做断言。若 $\eta$ 接近 1，界失效，必须截断。
> **注意**： $p_{\mathrm{hard}}$ 的支撑集是池 + 高斯抖动，采样时必须写成 `Z[idx] + h_kde*normal(...)`，否则权重与实际采样律不一致（2.0）。

### 7.6 训练主循环（骨架）

```python
for step in range(n_iters):
    if step % R == 0:                       # 刷新候选池
        Z, pi, diag = refresh_pool(params, rho, sigma, key)
        S_ema = (1-kappa)*S_ema + kappa*S   # 分数 EMA（可选，6.2b）
    progress = step / n_iters
    eta = eta_max * min(1, progress/t_warm) * min(1, (1-progress)/t_polish)   # 预热 + 打磨
    L, stats = paas_loss(params, Z, pi, rho, sigma, lam, eta, key)
    grads = jax.grad(...)(params)
    params, opt_state = update(params, opt_state, grads)
```

---

## 8. 这套方法最可能失败的地方

按"发生概率 × 危害"排序，每条附**可观测的诊断信号**与**缓解手段**。

1. **hard 区域是尾部，而尾部不可学（最可能）.** $\lVert z\rVert$ 大的地方模型在**外推**，等距误差由曲率主导（(1.8)）而**不可约**。PAAS 把梯度压到不可约损失上 $\Rightarrow$ 浪费容量、可能发散。
   *诊断*：hard 子批的损失（`stats["E_hard"]`、`l11`）随训练**不下降**；hard 样本的 $\lVert z\rVert$ 分布持续右移。
   *缓解*：半径截断 `r2_max`、翻转率硬过滤 `inv_tol`、 $\pi_{\max}$ 上限；必要时把 $P(z)$ 换成"能量**超出量**的可约部分"（如 $E_{\mathrm{pot}}$ 减去二次模型预测）。

2. **分数被噪声主导（赢家诅咒）.** $S$ 由 $K$ 个方向、一次能量评估估出，排序噪声大；被选中的"高分"样本真实分数被压缩 $\rho_{\mathrm{rel}}$ 倍（(6.2)）。
   *诊断*：**分半打分算 Spearman 相关 $\varrho$**（实验 E8）； $\varrho<0.5$ 即噪声主导。
   *缓解*：增大 $K$、分数 EMA、增大 $N$、提高 $\tau$（降低锐度）。

3. **三个指标互相矛盾，组合变成"和稀泥".** $D$（度量失真）、 $P$（能量）、 $C$（退化）可能几乎不相关；线性组合后既不针对瓶颈也不针对任何东西。
   *诊断*：池上 $(D,P,C)$ 的相关矩阵；以及 $\alpha=\beta=\gamma$ 与单指标消融的对比。
   *缓解*：改为**乘性/门控**组合（如只在 $C$ 高的点上看 $D$），或按阶段切换权重（早期 $\beta$ 大、后期 $\alpha$ 大）。

4. **PAAS-Biased 改了目标， $p_0$ 指标变差.** 这是最"成功"的失败：训练损失下降、hard 区域变好，但固定 $p_0$ 测试集上的能量/投影误差变差。
   *诊断*：E3（打磨阶段）与 E6（双测试集）。
   *缓解*：打磨阶段 $\eta\to0$；降低 $\eta$；用 FAE 补偿（Combined）。

5. **代价失控.** 池刷新 = $N(K+1)$ 次前向 + $Nd$ 次 JVP， $N=4096,K=8,d=8$ 时 $\approx1000$ 个 batch 的开销。若 $R$ 太小，PAAS 的总耗时是基线的数倍，**"更快收敛"被"每步更贵"完全抵消**。
   *诊断*：总墙钟时间 vs 步数曲线。
   *缓解*： $N\in[512,2048]$、 $R\in[100,500]$； $C$ 的 Jacobian 可以只在池的**子样本**上算（其余用 $D$ 代替）；或每隔几次刷新才算一次 $C$。

6. **hard-hard 块方差过大.** $B_1=8$ 时 $\widehat\ell_{11}$ 只有 56 对且全部来自 8 个样本（2.2 配方 1 的软肋），它虽只占 $\eta^2=6.25\%$ 权重，但方差可能主导。
   *诊断*：`l11` 的跨步方差 / `l00` 的跨步方差。
   *缓解*：提高 $B_1$（ $\eta=0.375$， $B_1=12$）、截断 $\ell$、或干脆去掉 $\eta^2$ 块（把它并入交叉块）。

7. **与 FAE 的交互把"更多全尺度训练"混进来.** 若 PAAS 让收敛变慢，FAE 的地板会强制推进 $\rho$，导致 PAAS 组在 $\rho=1$ 上的训练步数**少于**其它组 $\Rightarrow$ 第 5 节的混淆。
   *诊断*：记录每个方法的 `steps_at_rho_1` 与 `forced_advances`。
   *缓解*：固定 `refine_frac`，保证 $\rho=1$ 步数一致；或把" $\rho=1$ 步数"作为第二个自变量做 $2\times2$ 实验。

8. **$\rho$ 很小时分数无意义.** 由 (0.3)， $\rho\to0$ 时 $f$ 几乎是常数， $P$ 的排序由 $\rho\nabla E(\bar q)\cdot g(z)$ 主导、 $D$ 的有限差分被舍入误差淹没（(3.14)）。若预热不足，早期会在噪声上浪费梯度。
   *诊断*： $\rho<0.05$ 时 $S$ 的分半相关性。
   *缓解*：`t_warm` 预热；或对 $D$ 用 JVP 而非有限差分。

9. **$C$ 与 $D$ 的尺度不变性造成假阳性.** 只看 $C$（或本仓库的 `local_metric_loss`）会把"几乎不动的子空间"判为完美（4.2）。
   *诊断*：同时报告 $\delta_s=\log(\mathrm{tr}G/(ds^2))$ 与 $\mathcal{M}=\lVert G/s^2-I\rVert_F^2/d$。
   *缓解*：主指标用 $\mathcal{M}$， $C$ 只作辅助。

10. **理论动机可能不成立.** 硬样本挖掘的前提是"损失可分解、难样本有信息量"。这里成对项是 U-统计量（不可分解），且难区域可能"难"恰恰因为**不可达**而非"欠训练"。若 E7（下游指标）不改善，说明 PAAS 只是过拟合了代理损失。
    *诊断*：E7（投影误差、轨迹误差）必须与代理指标一起报。

---

## 附：本文用到的主要结论速查

| 编号 | 结论 | 位置 |
|---|---|---|
| 命题 0.1 | $\ell=0\iff\lVert\Delta q\rVert_M=\sqrt{2\rho\sigma}\lVert\Delta z\rVert$ | 0.1 |
| 定理 1.2 | 全局等距 $\iff$ 仿射且 $A^\top MA=s^2I$（论文 Prop B.1） | 1.2 |
| 反例 1–4 | 局部等距 $\not\Rightarrow$ 仿射（柱面、螺旋广义柱面、单位速曲线、平坦环面） | 1.3 |
| 命题 1.5 / 推论 1.6 | 弯曲的代价 $\ell\approx\lVert\mathrm{II}\rVert^4/(576s^4\lVert\Delta\rVert^4)$ | 1.4 |
| (1.11) | 局部等距时 $\lVert\nabla_z\hat E\rVert^2=s^2\lVert P_Tg_M\rVert_M^2$（切向限制） | 1.6 |
| (1.12) | 能量-等距平衡曲率 $\kappa^\star=(72\lvert a\rvert s^4/(\lambda L^2))^{1/3}$ | 1.6 |
| (2.2c) | 混合采样使 $p_0/p_{\mathrm{train}}\le1/(1-\eta)$（权重有界） | 2.0 |
| (2.6)(2.8) | $L_{\mathrm{train}}$ 的三块分解与原目标的差 | 2.1 |
| (2.9) | 偏差上界 $2\eta M_E+4\eta\lambda M_\ell$ | 2.1 |
| (2.11)(2.17)(2.18) | 成对 IS 估计量 / 混合反演恒等式 / 控制变量 | 2.2 |
| 命题 3.1 / 3.2 | $D_h(z)=\mathbb{E}_u[\ell(z,z+hu)]$； $D_0=\tfrac14\mathbb{E}_u[\log^2(u^\top Gu/s^2)]$ | 3.1–3.2 |
| 定理 3.3 | $\mathbb{E}_{p_0p_0}[\ell]=\mathbb{E}_{h^2\sim2\chi^2_d}[\mathbb{E}_{m}[D_h^c(m)]]$ | 3.4 |
| (3.11)(3.12) | 随机方向估计的方差与各向异性度 $a(G)$ | 3.6 |
| 命题 4.1 / (4.4)(4.6) | $r_{\mathrm{eff}}$ 的性质； $\mathcal{M}=\frac{dc^2}{\mathrm{PR}}-2c+1$； $C\le1-\mathrm{PR}/d\le\mathcal{M}$ | 4.1–4.2 |
| (5.2)(5.4)(5.5) | $\rho_f<1$ 的能量 $\times[\rho_f,\rho_f^2]$、等距 $+\tfrac14\log^2\rho_f$、投影 $+(1-\rho_f)D$ | 5.2 |
| (6.2) | 赢家诅咒的收缩因子 $\rho_{\mathrm{rel}}=\sigma_t^2/(\sigma_t^2+\sigma_\varepsilon^2)$ | 6.2 |
| (6.4) | $N_{\mathrm{eff}}/N\approx e^{-1/\tau^2}$ | 6.3 |

**参考文献（本文引用但未展开）**

- Sharp et al., *Data-Free Learning of Reduced-Order Kinematics*, SIGGRAPH 2023, arXiv:2305.03846（Prop B.1、Prop 3.1、损失形式）。
- Shimodaira, *Improving predictive inference under covariate shift by weighting the log-likelihood function*, JSPI 2000（误设定下的最优加权）。
- Zhao & Zhang, *Stochastic optimization for importance sampling*, Statistics and Computing 2015（ $q^\star\propto\lVert\nabla\ell\rVert$ 最小化梯度方差）。
- Nash & Kuiper, *The imbedding problem for Riemannian manifolds*, Ann. Math. 1956（ $C^1$ 等距嵌入）。
- Gauss / Codazzi–Mainardi 方程（第二基本形式与诱导度量的关系）。

