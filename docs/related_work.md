# PAAS 相关工作调研报告

> 调研对象：SIGGRAPH 2023 "Data-Free Learning of Reduced-Order Kinematics"（[arXiv:2305.03846](https://arxiv.org/abs/2305.03846)）的复现与改进
> 拟改进点：**PAAS (Physics-Aware Adaptive Sampling)** —— 用物理反馈驱动的隐空间自适应采样替换原论文的均匀高斯采样
> 检索截止：2026-12-16（本次检索覆盖 arXiv 2023-05 至 2026-12、ACM DL、CVPR/TOG/SIGGRAPH 论文集）

---

## ① 一句话结论（新颖性判断）

**这个"具体组合"我没找到已发表工作，但新颖性属于"增量级"，不是"开山级"**：在 data-free 降阶子空间训练中做物理感知的隐空间自适应采样，检索范围内**未见先例**；但你的三个打分指标 A/B/C **全部是已有量**（A 就是原论文损失的第二个项，B 就是 Neural Modes 的全部损失，C 是 Neural Modes 用来批评 Sharp 的 mode-collapse 诊断的逐点推广），而"用误差/难度指示子驱动的自适应采样 + 重要性采样修正 + 与原分布混合"这套模板在 PINN、flow matching、ROM 参数空间里**已经非常成熟**。最大风险是审稿人/老师把它读成"隐空间版的 RAD/RAR-D"。要立住，必须把差异点做在**理论侧（为什么均匀高斯采样在这个损失下必然失败）**或**把采样分数同时用于配置空间的 partial decoding** 上，详见 ③-Q4。

---

## ② 相关工作表格

### 2.1 data-free / self-supervised 降阶建模的后续工作（2023 之后）

| 论文 | 会议/年份 | 核心思想 | 与 PAAS 的差异 |
|---|---|---|---|
| [Data-Free Learning of Reduced-Order Kinematics](https://arxiv.org/abs/2305.03846)（Sharp, Romero, Jacobson, Vouga, Kry, Levin, Solomon） | SIGGRAPH 2023 | 损失 `min_θ E_{z,z'~N}[E_pot(f_θ(z)) + λ(log(|f_θ(z)−f_θ(z')|_M/(σ|z−z'|))²)]`；**z, z' 独立采自标准高斯 N(0,I)**，实践中在一个 batch 内对所有 z 两两配对估计；seeded exploration：`f_θ(z):=ρ·MLP(z)+(1−ρ)q_seed`，ρ 0→1 线性，同时 σ 乘以 ρ | 这是你的 baseline。**它的采样调度只有一个全局标量 ρ（annealing），没有任何逐样本/逐区域的自适应**。PAAS 的定位应是"把全局退火换成局部自适应"，而不是"引入调度" |
| [Neural Modes: Self-supervised Learning of Nonlinear Modal Subspaces](https://arxiv.org/abs/2404.17620)（Wang, Du, Coros, Thomaszewski） | CVPR 2024 | 损失 `L=E_z[E(X+l+y[θ](z)) + λ(lᵀy[θ](z))²] + η‖y[θ](0)‖²`；把 nonlinear compliant modes 扩展到多维模态空间 | **与 PAAS 高度重叠但方向正交**：它把势能放进损失，PAAS 把势能当采样分数。它明说 "we draw the modal coordinates z from a uniform distribution with predefined domain"，并对比 stochastic 与 9³ 均匀网格采样——**同样没有自适应采样**。它还给出了 PAAS 指标 C 的原型（见 ③-Q3） |
| [Accelerate Neural Subspace-Based Reduced-Order Solver by Lipschitz Optimization](https://arxiv.org/abs/2409.03807)（Lyu, Zhao, Xian, Cen, Cai, Fang） | ACM TOG 2024（[DOI:10.1145/3687961](https://doi.org/10.1145/3687961)） | 在 Sharp 的 unsupervised 损失上加二阶 Lipschitz 正则 `L_LS=E_{z1,z2~Π_θ}[‖∇²_z E(z1)−∇²_z E(z2)‖²/‖z1−z2‖²]`；**训练期用 cubature 近似子空间 Hessian** | 明确写 "For the unsupervised setting, the pull-back distribution is set as the standard Gaussian distribution N"——**再次是均匀高斯**。它的贡献轴是"损失地形"，PAAS 的贡献轴是"采样分布"，两者**互补而非竞争**（可作为强 baseline 或组合对象）。它已经做了你计划的 partial decoding（训练期 cubature） |
| [Simplicits: Mesh-Free, Geometry-Agnostic Elastic Simulation](https://dblp.org/rec/journals/tog/ModiSPSL24)（Modi, Sharp, Perel, Sueda, Levin） | SIGGRAPH 2024 / TOG 43(4) | 用隐式神经场构造 physics-aware 子空间，data-free 训练；已在 [NVIDIA Kaolin](https://developer.nvidia.com/kaolin) 中以 "Representation Agnostic Physics Simulation" 发布 | 同一 data-free 训练范式的表示无关版；未见隐空间自适应采样的报告。是 PAAS 的天然"可迁移宿主"（若 PAAS 有效，应能在 Simplicits 上复现增益） |
| [PhysSkin](https://arxiv.org/abs/2603.23194) / [PhysSkin++](https://arxiv.org/abs/2610.26067)（Lei, Liu, Li, ..., Chen, Bao, Cui） | arXiv 2026 | 神经蒙皮场自编码器 + "Physics-Informed Self-Supervised Learning"（skinning-field normalization + conflict-aware gradient correction） | 同属"无仿真轨迹的物理自监督子空间"；其梯度修正解决的是多目标冲突，不是采样分布。**注意它的 conflict-aware 梯度修正与 PAAS 的重要性加权在动机上相近（都在改梯度质量），需在论文里区分** |
| [NeuROK: Generative 4D Neural Object Kinematics](https://arxiv.org/abs/2605.30347)（Geng, He, Gao, Zhang, Wu, Wu） | CVPR 2026 | 大规模 4D 数据上训练 transformer encoder-decoder，学"运动学状态参数化"；显式与"训练实例专属神经网络的 reduced-order simulation"划界 | **不是 data-free**，是 amortized/数据驱动；隐空间来自编码器而非自由采样。与 PAAS 差异大，但可作为"为什么 instance-specific 子空间仍有价值"的对照 |
| [Precise Gradient Discontinuities in Neural Fields for Subspace Physics](https://arxiv.org/abs/2505.20421)（Liu, Chang, Wang, Chen, Grinspun） | arXiv 2025 | 神经场 + lifting 框架表示梯度间断（折痕、刚度突变） | 同一 neural-subspace-physics 谱系（引用 Sharp）。解决表示能力，不解决采样 |
| [Lifting the Winding Number](https://arxiv.org/abs/2502.00626)（Chang 等） | arXiv 2025 | 神经场表示切割（值间断）用于子空间物理 | 同上 |
| [Low-Rank Koopman Deformables with Log-Linear Time Integration](https://arxiv.org/abs/2602.07687)（Chang, Chen, Grinspun, Chiaramonte） | arXiv 2026 | DMD 参数化 Koopman 算子加速可形变子空间仿真 | 换时间积分器，不涉及训练期采样 |
| [RealSimLoop](https://arxiv.org/abs/2609.09828)（Cen, Xian, ..., Fang） | arXiv 2026（[DOI:10.1145/3829340.3842376](https://doi.org/10.1145/3829340.3842376)） | 在神经子空间内做可微降阶仿真 + 可微渲染做在线 real-to-sim 自适应 | 用**真实观测**做自适应（外部数据），PAAS 用**物理能量/几何**做自适应（内生信号）。这是区分"physical feedback"一词歧义的好例子 |
| [Self-supervised Learning of Latent Space Dynamics](https://arxiv.org/abs/2507.07440)（Li, Lin, Larionov, ..., Thomaszewski, Stuyck, Chen） | TOG 2025 | 子空间仿真 + 神经隐空间积分器，自监督提升推理稳定性 | 训练期仍在隐空间内均匀采样 |
| [Force-Dual Modes](https://arxiv.org/abs/2505.23969)（Benchekroun, Grinspun, Chiaramonte, Etter） | arXiv 2025 | 从**力分布**线性化推位移分布，拟合低秩高斯构造子空间 | 换子空间构造来源（力 vs 能量），非采样策略 |

### 2.2 隐空间 / 参数空间自适应采样（物理信息学习、ROM）

| 论文 | 会议/年份 | 核心思想 | 与 PAAS 的差异 |
|---|---|---|---|
| [A comprehensive study of non-adaptive and residual-based adaptive sampling for PINNs](https://arxiv.org/abs/2207.10289)（Wu, Zhu, Tan, Kartha, Lu） | CMAME 403 (2023) | 系统对比 6 类均匀采样 + 提出 RAD / RAR-D（残差驱动自适应分布/细化） | **PAAS 最直接的方法学祖先**。差别：RAD 采样的是**配点（collocation points，空间坐标）**，指示子是 PDE 残差；PAAS 采样的是**隐向量 z**，指示子是物理能量/等距畸变/秩 |
| [DAS-PINNs](https://doi.org/10.1016/j.jcp.2022.111868)（Tang, Wan, Yang） | JCP 476 (2021) | 把残差当概率密度，用 KRnet 深度生成模型建模，自适应细化训练集 | 同上；**"用生成模型拟合误差指示子分布"的做法 PAAS 可以直接借用**（比固定 softmax 打分更细腻） |
| [Domain-informed Adaptive Sampling for Generalizable PINNs via Conditional Flow Matching](https://arxiv.org/abs/2610.09126)（Lee, Jeong） | arXiv 2026 | 条件 flow matching 学高残差分布 + **与 domain-informed base distribution 混合**生成配点；给出 ERM 框架下"条件感知自适应采样严格优于静态采样"的分析 | **结构上与 PAAS 的 `(1−η)·p0 + η·p_hard` 几乎同构**（学到的难样本分布 + 基分布混合）。差别仅在域（配点 vs 隐空间）与指示子（PDE 残差 vs 物理能量）。**必须引用并明确区分**，否则会被认为重复 |
| [Where to Learn the Flow: Adaptive Collocation for Flow Matching](https://arxiv.org/abs/2612.24314)（Huang, Kim） | arXiv 2026-12 | pair-conditioned 自适应采样 `q_φ(t|x0,x1)` + **重要性加权保持原目标不变**；给出方差最小化调度、χ² 意义下的方差比较、"与标准调度混合可界定最坏方差增量" | **方法学模板与 PAAS 高度一致**（自适应 proposal + IS 修正 + 与基分布混合 + 方差分析），只是域是 flow matching 的训练时间 t。**强烈建议作为理论写作范本引用**，并在文中说清 PAAS 的 χ² 分析是"移植"而非原创 |
| [PACMANN](https://arxiv.org/abs/2411.19632) | arXiv 2024 | 点自适应配点法 | 配点域，非隐空间 |
| [CGMPINN](https://arxiv.org/abs/2605.19263)（Yang, Wang, Li, Cao, Yan, Liu） | arXiv 2026 | 周期性对 PDE 残差分布拟合 GMM 量化"空间变化的学习难度"，课程调度从易到难 + 方差调制；给出时变损失梯度范数次线性收敛、课程加权损失与标准损失的等价性、含权重诱导偏差的泛化界 | **这是"难度打分→课程"路线最完整的理论配套**，PAAS 若只做采样不做课程，可以借它的偏差刻画来论证"混合分布不改变最优解" |
| [SRAS: Solution-Residual Adaptive Sampling](https://arxiv.org/abs/2611.37404) | arXiv 2026 | 解诱导分布 + 残差引导高斯混合的**混合采样** | 同样是"两个分布混合"，域为 Fokker-Planck 密度估计 |
| [gLaSDI](https://arxiv.org/abs/2204.12005)（He, Choi 等） | arXiv 2022 | 物理信息**贪心**主动学习：按残差误差指示子自适应选**参数点**，再跑全阶模型生成快照 | **最接近的"物理感知自适应采样 + ROM"工作，但采样的是参数空间（决定跑哪些全阶仿真），不是 data-free decoder 的隐空间**。这是 PAAS 最关键的一句话差异 |
| [WgLaSDI](https://arxiv.org/abs/2407.00337)（He, Tran, Bortz, Choi） | IJNME 126(1) 2025 | gLaSDI + WENDy 弱形式，抗噪 | 同上 |
| [tLaSDI](https://arxiv.org/abs/2506.08475)（He, Shin, Gruber, Jung, Lee, Choi） | TMLR 2026 | 热力学一致潜空间动力学 + 贪心残差指示子的物理信息主动学习，**明确"优于同等算力下的均匀采样"** | 同上；它的"同等算力下优于均匀采样"论证方式正是 PAAS 该用的实验协议 |
| [Active learning for data-driven reduced models with Bayesian operator inference](https://arxiv.org/abs/2601.00038)（McQuarrie, Guo, Chaudhuri） | arXiv 2025/2026 | 概率化 OpInf，用预测不确定度做序贯自适应采样选训练参数 | 不确定度驱动（epistemic），PAAS 是物理/几何驱动（aleatoric-like）。**可作为"另一种指示子"的对照** |
| [A Discrete Neural Operator with Adaptive Sampling for Darcy Flows](https://arxiv.org/abs/2512.03113) | Computers & Fluids 314 (2026) | **"generative latent space adaptive sampling"**：用 GMM 对泛化误差做密度估计，在隐空间自适应采样 | 名字最像 PAAS 的工作。差别：它的隐空间是**输出场的低维表示**（用于代理建模），指示子是泛化误差；PAAS 的隐空间是**自由采样、无编码器的子空间参数**，指示子是物理量 |
| [Adaptive surrogate modeling for high-dimensional spatio-temporal output](https://arxiv.org/abs/2608.17250) | Struct. Multidiscip. Optim. 65:290 (2022) | 先降维到隐空间再建代理，按原始空间预测误差（含重构误差）自适应加点 | 隐空间自适应采样，但为**代理模型选训练点**，非训练 decoder |
| [Coarse-mesh GNN ROM + dynamics-informed adaptive sampling](https://arxiv.org/abs/2610.37986) | arXiv 2026 | 按频谱变化驱动的自适应采样，最大误差降一个量级 | 域为网格/参数，非隐空间 |
| [LAST: Latent Space Assisted Adaptive Sampling for Protein Trajectories](https://arxiv.org/abs/2204.13040) | arXiv 2022 | VAE 隐空间选种子结构 → 追加 MD 仿真 | **隐空间自适应采样，但目的是"探索构象空间"而非"改进训练"**，与 PAAS 目标不同 |
| [Gaussian mixture distribution-based adaptive sampling for PINNs](https://dl.acm.org/doi/10.1016/j.engappai.2024.108770) | EAAI (2024) | GMM 自适应采样 | 配点域 |

### 2.3 hard example mining / curriculum learning（物理/仿真）

| 论文 | 会议/年份 | 核心思想 | 与 PAAS 的差异 |
|---|---|---|---|
| [Focal Loss](https://arxiv.org/abs/1708.02002)（Lin 等） | ICCV 2017 | 按预测置信度降权易样本 | **pointwise 损失**的难度重加权，与 pairwise 无关；PAAS 需引用以说明"难度加权"是通用思想 |
| OHEM（Shrivastava 等） | CVPR 2016 | 在线选高损失样本 | 同上，pointwise |
| [Physics-informed CNN + pixel-level OHEM](https://arxiv.org/abs/2109.12482)（Zhao, Gong, Zhang, Chen, Yao） | arXiv 2021 | 像素级 OHEM 克服计算域内优化难度不均衡 | **物理信息学习里用 hard example mining 的少数实例**；但难度定义是"与真值差异"，data-free 场景没有真值——这正是 PAAS 需要自己定义难度的原因 |
| [Curriculum Learning of PINNs based on Spatial Correlation](https://arxiv.org/abs/2605.15254) | arXiv 2026 | 空间因果权重 + 低频信息桥 + 区域自适应重加权 | 课程（改变目标），PAAS 是采样（改变梯度估计）。**注意两者在"是否改变最优解"上不同** |
| [LIGO-PINN](https://arxiv.org/abs/2607.14233) | arXiv 2026 | 综述性批评：超参调优/课程/动态重采样难配点各有缺陷，主张改初始化 | 明确指出"dynamic re-sampling of hard collocation points"在复杂 PDE 下仍失败——**PAAS 应做鲁棒性讨论** |
| [CTL-PINN](https://arxiv.org/abs/2502.07325) | arXiv 2025 | 长时程问题拆成短时子问题 + 课程迁移 | 时间维课程 |
| [Conflict-gated gradient scaling](https://arxiv.org/abs/2603.23799) | arXiv 2026 | 用数据梯度与物理梯度的余弦相似度动态调惩罚权重；证明保持 O(1/T) 收敛率 | "用梯度几何自适应调权"的理论范式，可借用于论证 PAAS 的混合权重 η |

### 2.4 active learning for neural deformation manifolds / neural subspaces

| 论文 | 会议/年份 | 核心思想 | 与 PAAS 的差异 |
|---|---|---|---|
| [Active Learning Neural C-space Signed Distance Fields for Reduced Deformable Self-Collision](https://www.cs.toronto.edu/~jacobson/)（Cai, Coevoet, Jacobson, Kry） | Graphics Interface 2022 | 在**降阶可形变体的配置空间（C-space）**上做主动学习，训练神经 C-space SDF | **最接近的"对形变流形上的神经场做主动学习"**。差别：学的是碰撞距离场（非运动学子空间），主动学习选的是 C-space 采样点，训练目标是监督回归；PAAS 学的是子空间映射本身，无标签 |
| [PoseShield](https://arxiv.org/abs/2606.29686) | arXiv 2026 | 在隐空间内近似"碰撞/无碰撞"边界 SDF | 隐空间神经场，但用于碰撞解析 |
| [Evolving Gaussian Subspace](https://arxiv.org/abs/2612.14247) | arXiv 2026 | 逐帧自适应低维形变子空间（Gaussian skinning 权重）用于逆向仿真 | **"自适应"的对象是子空间本身**（每帧重拟合），不是训练期的采样分布。措辞上要小心区分 |

### 2.5 neural implicit（形状/形变）表示的自适应采样

| 论文 | 会议/年份 | 核心思想 | 与 PAAS 的差异 |
|---|---|---|---|
| [I²-SDF](https://arxiv.org/abs/2303.07634) | CVPR 2023 | error-guided adaptive sampling 提升大规模室内场景重建 | 采样的是**空间查询点**（沿光线/体素），指示子是重建误差 |
| [NRDF: Neural Riemannian Distance Fields](https://arxiv.org/abs/2403.03122) | CVPR 2024 | 新的采样算法保证测地距离服从目标分布，从而只靠正样本学距离场 | **"控制采样分布使某个统计量成立"**的思路对 PAAS 的 A 指标（控制 log 距离比分布）有直接启发 |
| [Guiding-Based Importance Sampling for Walk on Stars](https://arxiv.org/abs/2410.18944) | SIGGRAPH 2025 | 用轻量神经场在线学方向分布，做重要性采样降方差 + MIS | 神经场 + IS 降方差的成熟做法 |
| [INFAMOUS-NeRF](https://arxiv.org/abs/2312.16197) | arXiv 2023 | loss-guided adaptive sampling 减少采样冗余 | 损失驱动，域为光线采样 |
| [Tokenized Neural Fields](https://arxiv.org/abs/2612.12185) | arXiv 2026 | 跨注意力 token 化，处理稀疏非均匀观测 | 表示层面 |

### 2.6 超降阶 hyper-reduction / cubature × 非线性神经 decoder（"partial decoding"）

| 论文 | 会议/年份 | 核心思想 | 与 PAAS 的差异 |
|---|---|---|---|
| [Model reduction for the MPM via an INR of the deformation map](https://arxiv.org/abs/2109.12390)（Chen, Chiaramonte, Grinspun, Carlberg） | arXiv 2021 | 用隐式神经表示逼近形变映射；每步只在**quadrature points 上算全空间运动学**，在**部分 sample material points 上算全空间动力学**，再投影回低维流形与切空间；用 hyper-reduction 让三步都只在一小部分空间域上执行 | **这就是"神经 decoder 的 partial decoding"的最早完整范式**。PAAS 的 partial decoding 若只是"少解码一些单元"，已被它覆盖。差异只能在"训练期（data-free）用物理分数决定解码哪些单元" |
| [Accelerate ... by Lipschitz Optimization](https://arxiv.org/abs/2409.03807) | TOG 2024 | **训练期**用 cubature 近似子空间 Hessian：`P̃=Σ_{e∈S} w_e P_e`，存储从 O(2rB(r+N+n+pE)) 降到 O(BprS)；cubature 子集由**初始子空间**（仅优化 L_C 后）生成 | **"训练期 partial decoding"已被做过**，且是在 Sharp 的 unsupervised 设置上。PAAS 的 partial decoding 必须与它区分：它用固定 cubature 权重，PAAS 主张用物理分数**自适应选点** |
| [Hyper-Reduced Autoencoders](https://arxiv.org/abs/2303.09630)（Cocola, Tencer, Rizzi, Parish, Blonigan） | arXiv 2023 | **只在高保真快照的子采样版本上训练网络** + collocation-based hyper-reduction + Gappy-POD | 直接支撑"partial decoding 训练可行" |
| [NM-ROM / shallow masked autoencoder](https://arxiv.org/abs/2009.11990)（Kim, Choi, Widemann, Zohdi） | JCP 451:110841 (2022) | 非线性流形 ROM + hyper-reduction，含后验误差界 | 经典基线 |
| [Nonlinear-manifold ROM with domain decomposition](https://arxiv.org/abs/2312.00713)（Diaz, Choi, Heinkenschloss） | NeurIPS 2023 MLSW | 子域 NM-ROM + 稀疏自编码器实现 hyper-reduction | 并行训练 |
| [Explicable hyper-reduced order models on nonlinearly approximated solution manifolds](https://arxiv.org/abs/2308.03396)（Romor, Stabile, Rozza） | arXiv 2023 | 神经自编码器 + 残差非线性最小二乘 Petrov-Galerkin + **自适应 hyper-reduction 策略** | **"自适应 hyper-reduction"已存在**（自适应的是选点/权重），但基于重构/残差误差，非物理分数 |
| [Neural Galerkin schemes on quadratic manifolds](https://arxiv.org/abs/2412.17695)（Weder, Schwerdtner, Peherstorfer） | arXiv 2024 | 二次流形上的 Neural Galerkin；**用与全模型网格不同的 collocation 点求残差 = 一种 hyper-reduction** | 说明"部分求值"在神经 Galerkin 里已是标准技巧 |
| [MAW-ECM: empirical cubature with manifold-adaptive weights](https://arxiv.org/abs/2609.03068)（Hernández, Ares de Parga, Rossi） | arXiv 2026 | 让 cubature **权重随隐坐标连续非线性变化**，贪心剪枝 + 凸二次权重重分配；相比固定权重模型再减少 ~80%/97% 采样点 | **最接近"隐空间自适应 + hyper-reduction"的组合**。但它是**离线/推理期**的权重自适应，且基于线性压缩 + 输入信息化的隐坐标，不是 data-free 神经 decoder |
| [Neural-Manifold Primal-Dual MOR + Hyper-Reduction](https://arxiv.org/abs/2607.21242)（Ezzehi, Ehrlacher, Enchéry, Faney） | arXiv 2026 | 两个前馈网络学 POD 截断坐标的修正；用贪心非负最小二乘的稀疏 cubature 做 hyper-reduction | 变分不等式场景 |
| [Physics-informed ROM via Differentiable Solvers](https://arxiv.org/abs/2505.14595) | arXiv 2025 | INR decoder + **对动力学损失做 hyper-reduction**；可处理不规则稀疏观测 | INR decoder + hyper-reduction 的直接组合 |
| [Deep-HyROMnet](https://arxiv.org/abs/2202.02658) | arXiv 2022 | 用 DNN 逼近降阶残差与 Jacobian，绕开 DEIM 类侵入式 hyper-reduction | 替代路线 |

### 2.7 Neural Modes 与 Lipschitz 优化两篇的直接关系

| | [Neural Modes (CVPR 2024)](https://arxiv.org/abs/2404.17620) | [Lipschitz Optimization (TOG 2024)](https://arxiv.org/abs/2409.03807) | PAAS |
|---|---|---|---|
| 问题设定 | 无监督/自监督学物理子空间 | 在（监督/无监督）神经子空间上优化目标地形 | 同左（data-free） |
| 与 Sharp 2023 的关系 | 直接以 Sharp 为 baseline 并**证明其 mode collapse**（Armadillo 5D 子空间实际有效维只有 3） | **逐字复现 Sharp 的 unsupervised 损失**（其式 4），再加 L_LS | 在 Sharp 的损失上改采样分布 |
| 采样分布 | 预定义域上的**均匀分布**（对比 stochastic vs 网格） | 无监督情形下 pull-back 分布**设为标准高斯** | **(1−η)·p0 + η·p_hard** |
| 优化器 | L-BFGS + line search | 未在正文给出特殊说明 | 需自选（Adam 沿用 Sharp） |
| 与 PAAS 指标的关系 | B ≈ 它的全部损失；C ≈ 它的 collapse 诊断 | L_LS 与 A 同属"度量/Lipschitz 类"量，但 L_LS 是 Hessian 的 Lipschitz，A 是映射的等距畸变 | — |
| 结论 | **两者都没有做采样自适应**，PAAS 的采样轴是空白；因此 PAAS 与它们**互补** | | |

---

## ③ 逐条回答四个必须回答的问题

### Q1：有没有工作已经提出"在 data-free 降阶子空间训练中做物理感知的隐空间自适应采样"？

**答：在我检索范围内，没有。** 但需要给出三条非常明确的"最接近"边界，否则新颖性站不住：

1. **data-free 降阶子空间这一支，采样分布至今没人动过。** 三个直接后继都明确写着均匀/高斯：
   - Sharp 2023：`z, z' ~ N(0, I)`，唯一的调度是全局标量 ρ（seeded exploration 中 ρ:0→1 且 σ 乘以 ρ）——[原文 §3.2/§4.1](https://arxiv.org/abs/2305.03846)。
   - Neural Modes：「During training, we draw the modal coordinates z from a uniform distribution with predefined domain」，并做 stochastic vs 9³ 网格对比实验——[原文 §3.3/§4.1](https://arxiv.org/abs/2404.17620)。
   - Lipschitz 优化：「For the unsupervised setting, the pull-back distribution is set as the standard Gaussian distribution N」——[原文 §4.2](https://arxiv.org/abs/2409.03807)。

2. **"物理感知 + 自适应采样"在 ROM 里已经做过，但采样的是参数空间、目的是决定跑哪些全阶仿真。** gLaSDI / WgLaSDI / tLaSDI 一系（[2204.12005](https://arxiv.org/abs/2204.12005)、[2407.00337](https://arxiv.org/abs/2407.00337)、[2506.08475](https://arxiv.org/abs/2506.08475)）用贪心残差误差指示子选训练参数点，并明确报告"同等算力下优于均匀采样"。**这就是你必须在 related work 里第一句话就划清的界：他们自适应的是"数据采集"，你自适应的是"训练时的梯度估计"。**（tLaSDI 甚至把"物理信息主动学习优于同等算力均匀采样"写进摘要——你的实验协议应该照抄这个说法。）

3. **"难度分数驱动的自适应采样 + 与基分布混合 + IS 修正"这套模板，在别的域里已经非常成熟，且有两篇 2026 年的工作结构几乎同构：**
   - [arXiv:2610.09126](https://arxiv.org/abs/2610.09126)：学一个高残差分布 + 与 domain-informed base distribution 混合采样，并给出 ERM 下"条件感知自适应采样严格优于静态采样"的分析。
   - [arXiv:2612.24314](https://arxiv.org/abs/2612.24314)（2026-12，非常新）：pair-conditioned 自适应采样 + **重要性加权保持原目标不变** + χ² 意义下方差比较 + "与标准调度混合可界定最坏方差增量"。
   - PINN 侧的 RAD/RAR-D（[2207.10289](https://arxiv.org/abs/2207.10289)）、DAS-PINNs（KRnet 作误差指示子）、PACMANN（[2411.19632](https://arxiv.org/abs/2411.19632)）、GMM 自适应采样、SRAS（[2611.37404](https://arxiv.org/abs/2611.37404)）、CGMPINN（[2605.19263](https://arxiv.org/abs/2605.19263)）构成完整谱系。
   - 甚至名字最像的一篇：[arXiv:2512.03113](https://arxiv.org/abs/2512.03113) 提出 "generative latent space adaptive sampling"，用 GMM 对泛化误差做密度估计在隐空间自适应采样——但它的隐空间是**输出场的降维表示**（代理模型），不是 data-free decoder 的自由隐变量。

**因此，PAAS 的准确定位是：**
> 把 PINN/RAD 系成熟的"难度驱动自适应采样"模板，**首次**迁移到 data-free 神经子空间训练的隐变量分布上，并用**子空间特有的三个物理-几何量**（等距畸变、势能、pullback 度量有效秩）替代 PDE 残差作为难度指示子。

这个定位是诚实的、可写的，但它是**"方法迁移 + 领域特定指示子"**，不是新范式。课程大作业完全够用；投会议则需要 ③-Q4 的加强。

---

### Q2："hard example mining"类方法在**成对（pairwise）损失**下的重要性采样修正有没有现成理论？

**答：有，而且相当成熟。但要注意一个关键的技术细节：Sharp 的损失在实现上是"batch 内所有 z 两两配对"，因此它的期望是关于乘积测度 p(z)·p(z') 的，改变 z 的分布就等于同时改变了两个因子。**

现成理论（按相关性排序）：

| 文献 | 结果 | 对 PAAS 的用处 |
|---|---|---|
| [Debiased Contrastive Learning](https://arxiv.org/abs/2007.00224)（Chuang, Robinson, Yen-Chen, Torralba, Jegelka, NeurIPS 2020） | 负样本从"可能同类"的分布采出时，标准对比损失有偏；给出**无需标签的偏差修正目标**并证明下游分类泛化界 | **pairwise 损失下"采样分布 ≠ 目标分布 ⇒ 偏差 ⇒ 修正"的范式源头**。PAAS 若想"保持原目标不变"，必须引用 |
| [Sampling Matters in Deep Embedding Learning](https://arxiv.org/abs/1706.07567)（Wu, Manmatha, Smola, Krähenbühl, ICCV 2017） | 指出 pairwise/triplet 度量学习中**均匀采样次优**，提出 distance-weighted sampling（按距离平方加权） | 直接对应你的指标 A：距离越"不合适"的点越该被采 |
| [Pairwise Learning via Stagewise Training in Proximal Setting](https://arxiv.org/abs/2208.04075)（AlQuabeh, Abdurahimov） | 把**重要性采样与 pairwise 目标结合**，给出非光滑凸 pairwise 损失的收敛保证；并证明"每轮采样对立实例"降低梯度方差 | 唯一明确"pairwise + IS + 收敛保证"的理论工作，**必须引用** |
| [On the Effectiveness of Sampled Softmax Loss for Item Retrieval](https://arxiv.org/abs/2201.02327) | 综述 pointwise vs pairwise（BPR）vs sampled softmax；系统讨论采样偏差修正与 hard negative mining | 综述性引用 |
| [In-context Ranking Preference Optimization](https://arxiv.org/abs/2504.15477) | 证明 pairwise 排序目标的梯度**等价于一个重要性采样估计子**，无偏且方差更小 | "pairwise 梯度 ↔ IS 估计子"的形式化对应，写作时可直接借用其论证骨架 |
| [Where to Learn the Flow](https://arxiv.org/abs/2612.24314) | 自适应 proposal + IS 加权保持目标不变；χ² 散度下的方差比较；与标准调度混合界定最坏方差增量 | **PAAS 理论部分的最佳写作模板**（尤其"混合分布控制最坏方差"正好对应你的 η） |
| [Heat-Kernel Entropy Profiles and Geometric Effective Sample Size](https://arxiv.org/abs/2607.06696) | 自归一化重要性采样（SNIS）在流形加权测度下的有界比值结果、几何有效样本量 | 你在隐流形上做 SNIS 时的理论依据 |
| [Pairwise Distortion Distribution with Graph-Based Importance Sampling](https://arxiv.org/abs/2611.04341) | 用**图上的自适应重要性采样**估计 pairwise 失真分布 | 与"成对距离失真统计量 + 重要性采样"在形式上最接近的工作 |
| [Nested importance sampling for pairwise vetting](https://arxiv.org/abs/2312.05287) | 按 pairwise 相似度用嵌套 IS 选对做人工校验，给出渐近无偏估计与置信区间 | 方法学参考 |
| [MISP-DPO](https://arxiv.org/abs/2509.25717) | 多负样本 Plackett-Luce + IS 提升训练效率 | 侧面参考 |

**具体到 PAAS 的三个技术要点：**

1. **无偏性是"可选"的，不是"必须"的。** 你有两种合法立场：
   - **(a) 改变目标（hard-example reweighting）**：不做 IS 修正，直接用 p_hard 训练。这等价于把损失从 `E_{p0}[ℓ]` 换成 `E_{p_hard}[ℓ]`，最优解会变（更关注难区域，可能牺牲低能区域质量）。这与 Focal Loss / OHEM 同源，理论最简单，但必须在论文里说清"我们改变了目标"。
   - **(b) 保持目标（IS correction）**：用权重 `w(z)w(z')/(p_hard(z)p_hard(z'))` 修正，使估计子对原 `E_{p0×p0}[ℓ]` 无偏。[arXiv:2612.24314](https://arxiv.org/abs/2612.24314) 与 [2208.04075](https://arxiv.org/abs/2208.04075) 提供了现成骨架。

2. **你的 `(1−η)p0 + η p_hard` 是标准的"防御性混合（defensive mixture）"。** 其已知性质：权重有界（`w ≤ 1/(1−η)`，因为 `p_mix ≥ (1−η)p0`），从而方差增量有界、不会因 p_hard 在某些区域密度极小而爆炸。这正是 [2612.24314](https://arxiv.org/abs/2612.24314) 里"mixing with the standard schedule bounds the worst-case increase in variance"的那条性质。**这是一个可以写进论文的、干净的理论卖点。**

3. **pairwise 结构带来的额外偏差必须处理。** Sharp 的实现是"batch 内所有 z 配对"，即估计 `1/(B(B−1)) Σ_{i≠j} ℓ(z_i,z_j)`，这是一个 U-统计量。当 z_i 独立同分布采自 p_mix 时，`E[Σ ℓ] = E_{p_mix×p_mix}[ℓ]`。若要估计 `E_{p0×p0}[ℓ]`，则每对权重应为 `w(z_i)w(z_j)`（乘积形式），**不是** `w(z_i)`。这一点很容易写错，也是与 pointwise 情形（只需 `w(z_i)`）的本质区别。**这是 PAAS 相对 PINN 系 RAD 的一个真实技术差异点，值得强调。**

---

### Q3：我们的指标 A / B / C 分别与已有工作的哪些量对应？

#### 指标 A：局部距离失真 `D(z) = E_u[ log²( |f(z+hu)−f(z)|_M / (s(ρ)h) ) ]`

- **直接对应：Sharp 2023 的第二个损失项（其式 3 / 式 4）**。原文：`E_{z,z'~N}[(log |f_θ(z)−f_θ(z')|_M /(σ|z−z'|))²]`，并解释「Intuitively, this expression prefers maps f_θ(·) whose Lipschitz constant is roughly σ everywhere」，同时引用 Du et al. 2021 指出类似公式已被用于其他语境。你的写法是这个项的**局部化（z' = z+hu, h→0）+ 逐点化**版本，`s(ρ)` 对应原文被 ρ 调制的 σ。
- **微分几何解读（更强的定位）**：当 h→0，`|f(z+hu)−f(z)|_M / h → sqrt(uᵀ J(z)ᵀ M J(z) u) = sqrt(uᵀ G(z) u)`，其中 `G(z)=J(z)ᵀMJ(z)` 正是你指标 C 里的 pullback 度量。所以 **`D(z)` 是 pullback 度量 `G(z)` 偏离目标各向同性尺度 `s(ρ)²·I` 的程度的 Monte-Carlo 估计**。因此 A 与 C 在数学上是"同一个对象 G(z) 的两种统计量"（A 看偏离各向同性的程度，C 看秩亏程度）。
- **已有对应文献**：pullback 度量作为正则化对象见 [Pullback Flow Matching on Data Manifolds](https://arxiv.org/abs/2410.04543)（显式用 pullback metric 定义新度量）；[Graph Geometry-Preserving Autoencoders](https://icml.cc/virtual/2024/poster/33680)（ICML 2024，自编码器几何保持正则）；等距自编码器一系（如 "Rate-Distortion Optimization Guided Autoencoder for Isometric Embedding in Euclidean Latent Space"）。
- **重要提醒**：Sharp 原文的 Proposition 3.1 证明 `λ→∞, σ→0` 时解退化为线性模态分析（`A = σ·top-d generalized eigenvectors(M, H(b))`）。**任何对采样分布的改动都会改变这个极限行为的成立条件**——如果你把采样分布改成非均匀的，这个命题就不再直接适用，必须在论文里说明（这是差异点，也是风险点）。

#### 指标 B：物理势能异常 `P(z) = E_pot(f(z))`

- **直接对应：Sharp 2023 的第一个损失项（其式 1）** —— `E_{z~N}[E_pot(f_θ(z))]`。
- **同时是 Neural Modes 的全部损失**（其式 12）：`L(θ)=E_z[E(X+l+y[θ](z)) + λ(lᵀy[θ](z))²] + η‖y[θ](0)‖²`。Neural Modes 的核心主张就是"直接最小化机械能"。
- **结论：B 本身是最不新颖的指标**——它是这条线路上所有人都在优化的目标。你的贡献只能在于"把它从损失项改用作采样难度分数"这一**用法转换**。写作时务必承认这一点，并给出"为什么同一个量既当损失又当采样权重不会退化"的论证（否则审稿人会问：既然已经在最小化 E_pot，为什么还要按 E_pot 加权采样？答案应该是：损失是**期望**，采样改变的是**梯度的方差/条件数**，两者作用在不同层面——这个论证可以借 [2208.04075](https://arxiv.org/abs/2208.04075) 的"IS 降方差"框架）。

#### 指标 C：局部退化 `C(z) = 1 − r_eff(G(z))/d`，`G(z)=J(z)ᵀMJ(z)`，`r_eff` 为特征值有效秩

- **直接对应：Neural Modes §4.4 对 Sharp 的 mode collapse 诊断**。原文做法：在原点处求网络梯度得到隐方向 `E=[e_1|…|e_5]`，计算相关矩阵 `EᵀE` 的特征值，得到 `(2.3, 1.6, 1.1, 0.0, 0.0)`，结论是"子空间实际上只有 3 维"。**你的 C(z) 是这个诊断的逐点、度量加权（用 M 而非欧氏）推广**——而且 `EᵀE` 本质上就是 `JᵀJ`（欧氏版本），你用 `JᵀMJ` 是更物理的版本（与 Sharp 损失里的 `|·|_M` 一致）。
- **`r_eff` 的出处**：有效秩（effective rank）来自 Roy & Vetterli 2007, "The effective rank: A measure of effective dimensionality"（EUSIPCO），定义 `r_eff = exp(−Σ p_i log p_i)`，`p_i = σ_i/Σσ_j`（或特征值归一化）。这是标准量，在表示学习里被广泛用于检测 dimensional collapse（例：[arXiv:2605.17180](https://arxiv.org/2605.17180) "The Geometry of Projection Heads" 讨论 pullback 度量秩下降；[arXiv:2405.13980](https://arxiv.org/abs/2405.13980) Rank Reduction Autoencoders）。
- **结论：C 是三个指标里最有"故事"的一个**，因为它直接对应一个被 CVPR 2024 论文公开指出的、Sharp 2023 的**已知缺陷（mode collapse）**。**强烈建议把 C 从"第三个打分指标"提升为论文的核心论点**：PAAS 不只是加速收敛，而是**针对 mode collapse 的检测-纠正机制**。

---

### Q4：诚实结论与更有差异的替代方向

#### 诚实结论

1. **新颖性：中等偏弱。** "data-free 子空间训练 + 物理感知隐空间自适应采样"这个具体组合**未被做过**（检索范围内），但它的三个组成部分（data-free 训练、难度驱动的自适应采样、IS 修正）都是现成的，且指标 A/B/C 全部可追溯到已有论文的损失项或诊断量。**放在本科课程大作业里，这是完全合格甚至优秀的改进点**（有明确 baseline、有理论可写、有实验可做）；但如果目标是投稿，**当前形态的新颖性不足以过审**。

2. **最主要的两个风险：**
   - **"这不就是隐空间版 RAD 吗？"** ——PINN 系的 RAD/RAR-D（[2207.10289](https://arxiv.org/abs/2207.10289)）、DAS-PINNs、SRAS、CGMPINN，以及 2026 年结构几乎同构的 [2610.09126](https://arxiv.org/abs/2610.09126)（学难样本分布 + 与基分布混合）和 [2612.24314](https://arxiv.org/abs/2612.24314)（自适应 + IS + 混合 + χ² 方差分析）已经把方法学占满了。
   - **"指标 B 是循环论证"** ——用损失项当采样权重，需要论证它改变的是梯度方差/条件数而非目标本身。
   - **次要风险**：Sharp 的 Proposition 3.1（λ→∞, σ→0 退化为线性模态分析）在非均匀采样下不再直接成立；Lipschitz 论文指出 cubature 构造需要确定性映射（他们用仅优化 L_C 的初始子空间生成 cubature），所以 partial decoding 在 data-free 训练中途切换采样分布时会有 cubature 失效问题。

3. **必须做的 baseline（否则实验没有说服力）：** (i) Sharp 2023 原版均匀高斯；(ii) Neural Modes 的 uniform-on-box + 网格采样；(iii) 纯 IS 修正版（保持目标不变）；(iv) 纯 hard-mining 版（改变目标）；(v) 用 Lipschitz 论文的 L_LS 作为替代指示子；(vi) 随机打分（score shuffling）作为"分数是否真的有用"的对照。**没有 (vi) 这条消融，实验几乎无法排除"只是多加了正则"的可能。**

#### 更有差异的替代方向（按推荐度排序）

**方向 1（最推荐）：把 C 从"打分指标"升级为"核心论点"——用 pullback 度量有效秩做 mode collapse 的检测与纠正。**
- 动机硬：Neural Modes（CVPR 2024）公开证明 Sharp 的 5D 子空间实际有效维只有 3，这是这条线路上**最明确的已知缺陷**。
- 做法：把 `r_eff(G(z))` 作为**训练监控指标**（画出训练过程中 r_eff 的曲线），证明均匀高斯采样下 r_eff 会塌缩，而 PAAS 采样能维持；用 Neural Modes 完全相同的 `EᵀE` 特征值检验作为评价协议。
- 为什么更好：把工作从"加速收敛"（容易被读成工程优化）变成"解决一个被顶会点名的开放问题"（有明确的外部评价标准）。

**方向 2（最推荐）：让采样分数同时驱动"隐空间在哪里采样"和"配置空间在哪里解码"，把 PAAS 与 partial decoding 统一。**
- 现有工作里，这两件事是分开的：[2409.03807](https://arxiv.org/abs/2409.03807) 用固定 cubature 做训练期部分求值，[2609.03068](https://arxiv.org/abs/2609.03068)（MAW-ECM）让 cubature 权重随隐坐标变化但仍在推理期且非 data-free。
- 你的独特点：**用同一个物理分数同时决定 (z) 的采样密度和 (单元 e) 的解码子集**，即"高势能/高畸变区域 → 更密的隐空间采样 + 更多的解码单元"。这是一个真正没被做过的统一。
- 理论卖点：能量/力是局部的（逐单元），而 Sharp 的损失是对全空间求和，因此**"该在哪里花算力"这个问题在 data-free 设定下没有 ground truth，只能靠物理分数**——这比"加速收敛"有说服力得多。

**方向 3：把各向同性的 σ 换成位置相关的尺度场 s(z)，做一个"各向异性隐空间度量"。**
- Sharp 的 Proposition 3.1 表明：λ→∞、σ→0 时解退化为线性模态分析（`A = σ·top-d generalized eigenvectors(M,H(b))`）。引入 `s(z)` 会**破坏这个极限**并给出一个新的、局部化的"能量 vs 覆盖"权衡。
- 这比"自适应采样"更接近一个**理论贡献**（改的是模型的参数化，而不是优化过程的采样）。
- 与指标 A 天然耦合（A 正是度量 G(z) 偏离 `s(z)²I` 的程度）。

**方向 4：做理论而非算法——证明"均匀高斯采样在 Sharp 损失下随 d 增大必然失败"。**
- 已知：Sharp 原文 Limitations 明确写「fitting higher dimensional subspaces d>10 with our method does not necessarily capture additional effects, perhaps because Equation 3 becomes less effective as dimension increases」。这说明**高维时均匀采样确实失效**，但没人给出解释。
- 你的机会：给出定量解释（例如 d 维高斯下，两点距离集中、`log` 比值的方差随 d 增长，导致梯度信号被"平均掉"），并证明物理感知 proposal 能把梯度方差降下来。写作模板直接照 [2612.24314](https://arxiv.org/abs/2612.24314) 的 χ² 方差分析。
- 这是"用理论解释一个已知但未被解释的实验现象"，比"加一个采样技巧"更有分量。

**方向 5（保底）：只做"改变目标"版本，不做 IS 修正。**
- 如果时间和精力有限，把 PAAS 定位成"物理感知的课程/重加权"（与 Focal Loss / OHEM / [2605.19263](https://arxiv.org/abs/2605.19263) CGMPINN 同源），不做无偏性论证。理论负担最轻，实验最易出效果。适合课程作业。

---

## ④ 参考文献列表

### 核心（被复现论文与其直接后继）

1. Sharp, Romero, Jacobson, Vouga, Kry, Levin, Solomon. **Data-Free Learning of Reduced-Order Kinematics.** SIGGRAPH 2023. [arXiv:2305.03846](https://arxiv.org/abs/2305.03846) · [项目页](https://nmwsharp.com/research/neural-physics-subspaces/) · [代码](https://github.com/nmwsharp/neural-physics-subspaces)
2. Wang, Du, Coros, Thomaszewski. **Neural Modes: Self-supervised Learning of Nonlinear Modal Subspaces.** CVPR 2024. [arXiv:2404.17620](https://arxiv.org/abs/2404.17620)
3. Lyu, Zhao, Xian, Cen, Cai, Fang. **Accelerate Neural Subspace-Based Reduced-Order Solver of Deformable Simulation by Lipschitz Optimization.** ACM TOG 2024. [arXiv:2409.03807](https://arxiv.org/abs/2409.03807) · [DOI:10.1145/3687961](https://doi.org/10.1145/3687961)
4. Modi, Sharp, Perel, Sueda, Levin. **Simplicits: Mesh-Free, Geometry-Agnostic Elastic Simulation.** SIGGRAPH 2024 / TOG 43(4). [DBLP](https://dblp.org/rec/journals/tog/ModiSPSL24) · [NVIDIA Kaolin](https://developer.nvidia.com/kaolin)

### data-free / 自监督降阶建模的其他后续

5. Liu, Chang, Wang, Chen, Grinspun. **Precise Gradient Discontinuities in Neural Fields for Subspace Physics.** [arXiv:2505.20421](https://arxiv.org/abs/2505.20421)
6. Chang et al. **Lifting the Winding Number: Precise Representation of Complex Cuts in Subspace Physics Simulations.** [arXiv:2502.00626](https://arxiv.org/abs/2502.00626)
7. Chang, Chen, Grinspun, Chiaramonte. **Low-Rank Koopman Deformables with Log-Linear Time Integration.** [arXiv:2602.07687](https://arxiv.org/abs/2602.07687)
8. Cen, Xian, Sun, Liufu, Zhang, Chu, Cai, Zhang, Fang. **RealSimLoop: Online Real-to-Sim Adaptation via Differentiable Reduced-Order Simulation with Vision Feedback.** [arXiv:2609.09828](https://arxiv.org/abs/2609.09828)
9. Li, Lin, Larionov, Bozic, Roble, Kavan, Coros, Thomaszewski, Stuyck, Chen. **Self-supervised Learning of Latent Space Dynamics.** TOG 2025. [arXiv:2507.07440](https://arxiv.org/abs/2507.07440)
10. Benchekroun, Grinspun, Chiaramonte, Etter. **Force-Dual Modes: Subspace Design from Stochastic Forces.** [arXiv:2505.23969](https://arxiv.org/abs/2505.23969)
11. Lei et al. **PhysSkin: Real-Time and Generalizable Physics-Based Animation.** [arXiv:2603.23194](https://arxiv.org/abs/2603.23194)
12. Lei et al. **PhysSkin++: Generalizable Self-Supervised Neural Skinning for Real-Time Interactive Physics-Based Animation.** [arXiv:2610.26067](https://arxiv.org/abs/2610.26067)
13. Geng, He, Gao, Zhang, Wu, Wu. **NeuROK: Generative 4D Neural Object Kinematics.** CVPR 2026. [arXiv:2605.30347](https://arxiv.org/abs/2605.30347)
14. Wu, Gao, Li, Cai, Umetani. **Evolving Gaussian Subspace: Physics-Based Deformation Reconstruction with Adaptive Skinning Weights.** [arXiv:2612.14247](https://arxiv.org/abs/2612.14247)
15. Chen, Chiaramonte, Grinspun, Carlberg. **Model reduction for the material point method via an implicit neural representation of the deformation map.** [arXiv:2109.12390](https://arxiv.org/abs/2109.12390)

### 自适应采样（PINN / ROM / 隐空间）

16. Wu, Zhu, Tan, Kartha, Lu. **A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks.** CMAME 403 (2023). [arXiv:2207.10289](https://arxiv.org/abs/2207.10289) · [代码](https://github.com/lu-group/pinn-sampling)
17. Tang, Wan, Yang. **DAS-PINNs: A deep adaptive sampling method for solving high-dimensional PDEs.** JCP 476 (2021). [DOI](https://doi.org/10.1016/j.jcp.2022.111868)
18. **PACMANN: Point Adaptive Collocation Method for Artificial Neural Networks.** [arXiv:2411.19632](https://arxiv.org/abs/2411.19632)
19. Lee, Jeong. **Domain-informed Adaptive Sampling for Generalizable PINNs in Metal Additive Manufacturing via Conditional Flow Matching.** [arXiv:2610.09126](https://arxiv.org/abs/2610.09126)
20. Huang, Kim. **Where to Learn the Flow: Adaptive Collocation for Flow Matching.** [arXiv:2612.24314](https://arxiv.org/abs/2612.24314)
21. Yang, Wang, Li, Cao, Yan, Liu. **From Simple to Complex: Curriculum-Guided PINNs via Gaussian Mixture Models (CGMPINN).** [arXiv:2605.19263](https://arxiv.org/abs/2605.19263)
22. Chen, Zeng. **Solving stationary Fokker-Planck equations via adaptive sampling from solution-induced and residual-guided distributions (SRAS).** [arXiv:2611.37404](https://arxiv.org/abs/2611.37404)
23. **A Gaussian mixture distribution-based adaptive sampling method for physics-informed neural networks.** EAAI (2024). [ACM DL](https://dl.acm.org/doi/10.1016/j.engappai.2024.108770)
24. He, Choi et al. **gLaSDI: Parametric Physics-informed Greedy Latent Space Dynamics Identification.** [arXiv:2204.12005](https://arxiv.org/abs/2204.12005)
25. He, Tran, Bortz, Choi. **Physics-informed active learning with simultaneous weak-form latent space dynamics identification (WgLaSDI).** IJNME 126(1) 2025. [arXiv:2407.00337](https://arxiv.org/abs/2407.00337)
26. He, Shin, Gruber, Jung, Lee, Choi. **Thermodynamically Consistent Latent Dynamics Identification for Parametric Systems (tLaSDI).** TMLR 2026. [arXiv:2506.08475](https://arxiv.org/abs/2506.08475)
27. McQuarrie, Guo, Chaudhuri. **Active learning for data-driven reduced models of parametric differential systems with Bayesian operator inference.** [arXiv:2601.00038](https://arxiv.org/abs/2601.00038)
28. Chen, Zhang, Yan, Zhai, Liu, Zhang. **A Discrete Neural Operator with Adaptive Sampling for Surrogate Modeling of Parametric Transient Darcy Flows in Porous Media.** Computers & Fluids 314 (2026). [arXiv:2512.03113](https://arxiv.org/abs/2512.03113)
29. Kapusuzoglu, Matsumoto, Miyagi, Watanabe, Mahadevan. **Adaptive surrogate modeling for high-dimensional spatio-temporal output.** Struct. Multidiscip. Optim. 65:290 (2022). [arXiv:2608.17250](https://arxiv.org/abs/2608.17250)
30. Tian, Jiang, La Force, Larson, Tao. **LAST: Latent Space Assisted Adaptive Sampling for Protein Trajectories.** [arXiv:2204.13040](https://arxiv.org/abs/2204.13040)
31. Ramos, Wolf, Oliveira, Dawson. **Predicting Sparse Observables in Parameterized Unsteady Flows Using Coarse-Mesh GNNs.** [arXiv:2610.37986](https://arxiv.org/abs/2610.37986)

### hard example mining / curriculum（物理/仿真）

32. Zhao, Gong, Zhang, Chen, Yao. **Physics-informed CNNs for Temperature Field Prediction of Heat Source Layout without Labeled Data**（含 pixel-level OHEM）. [arXiv:2109.12482](https://arxiv.org/abs/2109.12482)
33. Chen, Hu, Chen, Shi, Fan. **Curriculum Learning of Physics-Informed Neural Networks based on Spatial Correlation.** [arXiv:2605.15254](https://arxiv.org/abs/2605.15254)
34. Anurag, Adhikari, Kapoor, Muralidhar. **LIGO-PINN: Learned Initialization via Gated Optimization.** [arXiv:2607.14233](https://arxiv.org/abs/2607.14233)
35. Guo, Fu, Lin, Zhuang et al. **Curriculum-Transfer-Learning based PINNs (CTL-PINN).** [arXiv:2502.07325](https://arxiv.org/abs/2502.07325)
36. Golooba, Woldegerima. **Resolving gradient pathology in physics-informed epidemiological models（conflict-gated gradient scaling）.** [arXiv:2603.23799](https://arxiv.org/abs/2603.23799)

### pairwise 损失下的重要性采样 / 偏差修正理论

37. Chuang, Robinson, Yen-Chen, Torralba, Jegelka. **Debiased Contrastive Learning.** NeurIPS 2020. [arXiv:2007.00224](https://arxiv.org/abs/2007.00224)
38. Wu, Manmatha, Smola, Krähenbühl. **Sampling Matters in Deep Embedding Learning.** ICCV 2017. [arXiv:1706.07567](https://arxiv.org/abs/1706.07567)
39. AlQuabeh, Abdurahimov. **Pairwise Learning via Stagewise Training in Proximal Setting.** [arXiv:2208.04075](https://arxiv.org/abs/2208.04075)
40. **On the Effectiveness of Sampled Softmax Loss for Item Retrieval.** [arXiv:2201.02327](https://arxiv.org/abs/2201.02327)
41. Wu, Surana, Xie, Yu, Shen, McAuley, Shang, Rossi, Ammanabrolu. **In-context Ranking Preference Optimization.** [arXiv:2504.15477](https://arxiv.org/abs/2504.15477)
42. Li, Wang, Surana, Yu, McAuley, Shang. **Importance Sampling for Multi-Negative Multimodal DPO (MISP-DPO).** [arXiv:2509.25717](https://arxiv.org/abs/2509.25717)
43. Chen, Nuzman, Jalali. **Pairwise Distortion Distribution with Graph-Based Importance Sampling for Quantization Error and Intrinsic Dimension Estimation.** [arXiv:2611.04341](https://arxiv.org/abs/2611.04341)
44. You, Cho. **Heat-Kernel Entropy Profiles and Geometric Effective Sample Size for Weighted Measures on Manifolds.** [arXiv:2607.06696](https://arxiv.org/abs/2607.06696)
45. Perez, Sheldon, Van Horn, Maji. **Human-in-the-Loop Visual Re-ID for Population Size Estimation（nested importance sampling for pairs）.** [arXiv:2312.05287](https://arxiv.org/abs/2312.05287)

### 指标 A / C 的数学对应

46. **Pullback Flow Matching on Data Manifolds.** [arXiv:2410.04543](https://arxiv.org/abs/2410.04543)
47. **Graph Geometry-Preserving Autoencoders.** ICML 2024. [ICML poster](https://icml.cc/virtual/2024/poster/33680)
48. **Rank Reduction Autoencoders.** [arXiv:2405.13980](https://arxiv.org/abs/2405.13980)
49. **The Geometry of Projection Heads: Conditioning, Invariance, and Collapse.** [arXiv:2605.17180](https://arxiv.org/abs/2605.17180)
50. Roy, Vetterli. **The effective rank: A measure of effective dimensionality.** EUSIPCO 2007.（r_eff 的原始定义；被 [arXiv:2605.24956](https://arxiv.org/abs/2605.24956) 等大量引用）

### active learning for neural deformation manifolds / neural implicit

51. Cai, Coevoet, Jacobson, Kry. **Active Learning Neural C-space Signed Distance Fields for Reduced Deformable Self-Collision.** Graphics Interface 2022. [作者论文列表](https://www.cs.toronto.edu/~jacobson/)
52. Li et al. **PoseShield: Neural Collision Fields for Human Self-Collision Resolution.** [arXiv:2606.29686](https://arxiv.org/abs/2606.29686)
53. He, Tiwari, Birdal, Lenssen, Pons-Moll. **NRDF: Neural Riemannian Distance Fields for Learning Articulated Pose Priors.** CVPR 2024. [arXiv:2403.03122](https://arxiv.org/abs/2403.03122)
54. Zhu, Huo, Zhang, Luan, Xi, Bao. **I²-SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs**（含 error-guided adaptive sampling）. CVPR 2023. [arXiv:2303.07634](https://arxiv.org/abs/2303.07634)
55. Huang, Ling, Zhao, Xu. **Guiding-Based Importance Sampling for Walk on Stars.** SIGGRAPH 2025. [arXiv:2410.18944](https://arxiv.org/abs/2410.18944)

### hyper-reduction / cubature × 神经 decoder（partial decoding）

56. Cocola, Tencer, Rizzi, Parish, Blonigan. **Hyper-Reduced Autoencoders for Efficient and Accurate Nonlinear Model Reductions.** [arXiv:2303.09630](https://arxiv.org/abs/2303.09630)
57. Kim, Choi, Widemann, Zohdi. **A fast and accurate physics-informed neural network reduced order model with shallow masked autoencoder (NM-ROM).** JCP 451:110841 (2022). [arXiv:2009.11990](https://arxiv.org/abs/2009.11990)
58. Diaz, Choi, Heinkenschloss. **Nonlinear-manifold reduced order models with domain decomposition.** NeurIPS 2023 MLSW. [arXiv:2312.00713](https://arxiv.org/abs/2312.00713)
59. Romor, Stabile, Rozza. **Explicable hyper-reduced order models on nonlinearly approximated solution manifolds.** [arXiv:2308.03396](https://arxiv.org/abs/2308.03396)
60. Weder, Schwerdtner, Peherstorfer. **Nonlinear model reduction with Neural Galerkin schemes on quadratic manifolds.** [arXiv:2412.17695](https://arxiv.org/abs/2412.17695)
61. Hernández, Ares de Parga, Rossi. **Dimensional hyperreduction of nonlinear FEM via empirical cubature with manifold-adaptive weights (MAW-ECM).** [arXiv:2609.03068](https://arxiv.org/abs/2609.03068)
62. Ezzehi, Ehrlacher, Enchéry, Faney. **Neural-Manifold Primal-Dual Model Order Reduction and Hyper-Reduction for Nonlinear Parametric Variational Inequalities.** [arXiv:2607.21242](https://arxiv.org/abs/2607.21242)
63. **Physics-informed Reduced Order Modeling of Time-dependent PDEs via Differentiable Solvers.** [arXiv:2505.14595](https://arxiv.org/abs/2505.14595)
64. Cicci, Fresca, Manzoni. **Deep-HyROMnet: A deep learning-based operator approximation for hyper-reduction of nonlinear parametrized PDEs.** [arXiv:2202.02658](https://arxiv.org/abs/2202.02658)
65. Zhang, Zhang, Lin. **Data-Adaptive Entropy-Based Moment Reduction for Vlasov-Poisson-Dougherty Dynamics**（POD 基 + 神经网络拟合 + ECM 超降阶）. [arXiv:2611.27904](https://arxiv.org/abs/2611.27904)

---

## 附：调研方法与局限

- 检索路径：arXiv API（`export.arxiv.org/api/query`，按 `abs:` 字段组合关键词 + `cat:cs.GR` 限定）覆盖 2023-05 至 2026-12；辅以 WebSearch/WebFetch 检索 ACM DL、CVPR/TOG/SIGGRAPH 论文集、DBLP。
- 已核对原文全文的关键论文：Sharp 2023（损失、采样、ρ 调度、Limitations）、Neural Modes（损失、采样、mode collapse 诊断）、Lipschitz 优化（损失、pull-back 分布、cubature 训练期用法）。
- **局限**：(1) 未覆盖非 arXiv 的会议论文全文（如 Simplicits、Cai et al. GI 2022 只核对了二手摘要与 DBLP/作者页）；(2) 2026 年下半年论文数量多，可能存在未检索到的同期工作；(3) "physics-aware sampling" 这一措辞在文献中并无统一术语，跨领域检索存在漏检风险。
