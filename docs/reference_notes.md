# 官方开源实现精读备忘录（neural-physics-subspaces）

> 用途：为独立重新实现 SIGGRAPH 2023 论文 *"Data-Free Learning of Reduced-Order Kinematics"*（arXiv:2305.03846）提供**逐行可核对**的数学定义与超参数依据。
> 本文档只做**阅读与审计**，不含任何训练代码；所有结论均给出 `文件:行号` 与代码片段作为证据。

## 0. 版本锁定与文件清单

| 项 | 值 |
|---|---|
| 上游仓库 | https://github.com/nmwsharp/neural-physics-subspaces （MIT） |
| 本地隔离目录 | `/home/stu2026/stu2400011325/rom_kinematics_final/reference_upstream` |
| **锁定 commit** | `9a07c8d24815aa8dbe43d12eb5082f9705f4273d` |
| 最近 3 次提交 | `9a07c8d Update README.md` / `bf40cad Update README.md` / `b4c62b0 add big teaser` |
| 分支 | `main`（无其它分支，无 tag） |

源码行数（`wc -l`）：

```
src/config.py               69      src/rigid3d_model.py   377
src/fem_model.py           631      src/subspace.py         35
src/integrators.py         188      src/system_template.py 170
src/layers.py              143      src/system_utils.py     32
src/main_learn_subspace.py 326      src/utils.py           226
src/main_run_system.py     244      src/minimize.py         54
environment.yml             40
```

下文所有行号均以该 commit 为准。论文公式编号（Eq.1–Eq.9、Table 1）取自 ar5iv 版正文 `https://ar5iv.labs.arxiv.org/html/2305.03846`。

---

# A. 训练损失的确切形式

## A.1 `batch_loss_fn` / `batch_repulsion` 完整实现

`src/main_learn_subspace.py:144-175`（成对斥力项）：

```python
144    def batch_repulsion(z_batch, q_batch, t_schedule):
145        # z_batch: [B,Z]
146        # q_batch: [B,Q]
147        # Returns [B] vector sum along columns
148        DIST_EPS = 1e-8
149
150        stats = {}
151
152        def q_dists_one(q):
153            return jax.vmap(partial(system.kinetic_energy, system_def,
154                                    q))(q_batch - q[None, :]) + DIST_EPS
155
156        all_q_dists = jax.vmap(q_dists_one)(q_batch)  # [B,B]
157
158        def z_dists_one(z):
159            z_delta = z_batch - z[None, :]
160            return jnp.sum(z_delta*z_delta,axis=-1)
161
162        all_z_dists = jax.vmap(z_dists_one)(z_batch)  # [B,B]
163
164        if args.expand_type == 'iso':
165
166            factor = jnp.log(t_schedule * args.sigma_scale * all_z_dists + DIST_EPS) - jnp.log(all_q_dists)
167            repel_term = jnp.sum(jnp.square(0.5*factor), axis=-1)
168
169            stats['mean_scale_log'] = jnp.mean(-factor)
170
171        else:
172            raise ValueError("expand type should be 'iso'")
173
174
175        return repel_term, stats
```

`src/main_learn_subspace.py:188-213`（总损失）：

```python
188    def batch_loss_fn(params, ex_params, rngkey):
189
190        model_params, other_params = params
191        t_schedule = ex_params['t_schedule']
192
193        subkey_b = jax.random.split(rngkey, args.batch_size)
194        z_samples, cond_samples, q_samples, E_pots = jax.vmap(
195            partial(sample_system_and_Epot, system_def, model_params, other_params,
196                    ex_params))(subkey_b)
197
198        expand_loss, repel_stats = batch_repulsion(z_samples, q_samples, t_schedule)
199        expand_loss = expand_loss * args.weight_expand
200
201        loss_dict = {}
202        loss_dict['E_pot'] = E_pots
203        loss_dict['E_expand'] = expand_loss
204
205        out_stats_b = {}
206        out_stats_b.update(repel_stats)
207
208        # sum up a total loss (mean over batch)
209        total_loss = 0.
210        for _, v in loss_dict.items():
211            total_loss += jnp.mean(v)
212
213        return total_loss, (loss_dict, out_stats_b)
```

单个样本的采样与势能求值 `src/main_learn_subspace.py:123-142`：

```python
123    def sample_system_and_Epot(system_def, model_params, other_params, ex_params, rngkey):
124        system_def = system_def.copy()
125        t_schedule = ex_params['t_schedule']
126
127        # Sample a conditional values
128        rngkey, subkey = jax.random.split(rngkey)
129        cond_params = system.sample_conditional_params(system_def, subkey, rho=t_schedule)
130        system_def['cond_param'] = cond_params
131
132        subspace_f = lambda zz: apply_subspace(model_params, zz, cond_params, t_schedule)
133
134        # Sample latent value
135        rngkey, subkey = jax.random.split(rngkey)
136        z = sample_subspace(1, subkey)[0, :]
137
138        # Map the latent state to config space
139        q = subspace_f(z)
140        E_pot = system.potential_energy(system_def, q)
141
142        return z, cond_params, q, E_pot
```

### 归一化方式（关键）

- **`E_pot` 项**：对 batch **求均值**（`jnp.mean(E_pots)`，`E_pots` 形状 `[B]`）——`main_learn_subspace.py:202, 211`。
- **成对斥力项**：先对**每个样本 i** 把 batch 内**全部** `j` 的成对项**求和**（`jnp.sum(..., axis=-1)`，`main_learn_subspace.py:167`，得到 `[B]` 向量），乘 `weight_expand`（:199），再对 batch **求均值**（:211）。
- **没有任何除以 B 或 (B−1) 的成对归一化**。因此总损失的精确表达式是：

```
total_loss = (1/B) Σ_i E_pot(q_i)
           + weight_expand · (1/B) Σ_i Σ_{j=1..B} (0.5 · factor_ij)²
```

其中 `j = i` 的对角项**精确为 0**（见 A.6），所以 `Σ_j` 实际只有 `B−1` 个非零项。
换算成论文 Eq.(4) 的"对 z,z′ 的期望"口径：**代码的等效 λ_paper = weight_expand × (B−1)**（B=32 时为 31×）。
例：论文 Table 1 的 `λ=0.5` ⇒ 想复现需 `weight_expand ≈ 0.5/31 ≈ 0.0161`；`λ=1.0` ⇒ `≈0.0323`。
（README:39 给的示例 `--weight_expand=1.0` 相当于 λ_eff ≈ 31，仅是示例值。）

## A.2 `all_q_dists` 是怎么算出来的

`src/main_learn_subspace.py:152-156`：`jax.vmap` 两次，把 `kinetic_energy(system_def, q_i, q_j − q_i)` 对全部 (i,j) 求值。
注意 `kinetic_energy` 的**第二个位置参数是 `q_dot`**，第一个 `q` 只用于 `update_conditional`（FEM 下是恒等）。

`src/fem_model.py:520-529`（FEM 动能定义，**带 1/2 因子**）：

```python
520    def kinetic_energy(self, system_def, q, q_dot):
521        system_def = self.update_conditional(self, system_def)
522
523        pos_dot = system_utils.apply_fixed_entries(
524                    system_def['fixed_inds'], system_def['unfixed_inds'],
525                    0., q_dot).reshape(-1, self.pos_dim)
526
527        mass_lumped = self.mesh["VA"] * system_def['density']
528
529        return 0.5 * jnp.sum(mass_lumped * jnp.sum(jnp.square(pos_dot), axis=-1))
```

因此

```
all_q_dists[i,j] = 0.5 · Σ_v m_v · ‖Δpos_v‖²  +  DIST_EPS ,   m_v = VA_v · density
                = 0.5 · ‖q_i − q_j‖²_M + DIST_EPS
```

要点：

1. **是平方距离（带 1/2）**，不是范数。论文口径 `|x|²_M := xᵀMx`（无 1/2），所以 `‖Δq‖²_M = 2·all_q_dists(去 eps)`。
2. `pos_dot` 的**固定自由度被置 0**（`apply_fixed_entries(..., 0., q_dot)`，`fem_model.py:523-525`；实现见 `system_utils.py:21-32`），所以这个度量**只统计自由自由度**（被钉住的顶点对度量无贡献）。
3. 质量是**集总到顶点**的标量 `VA`（不是逐自由度向量），按 `dim` 个分量广播。
4. 刚性体系统的 `kinetic_energy`（`rigid3d_model.py:318-324`）是 `0.5·tr(q̇ᵀ M q̇)`，M 为 4×4 质量矩阵（`make_body` 用 `igl.massmatrix` 构造，`rigid3d_model.py:20-37`）。

## A.3 `all_z_dists` 是平方距离还是距离？

**平方欧氏距离**（不是距离本身），`src/main_learn_subspace.py:158-162`：

```python
158        def z_dists_one(z):
159            z_delta = z_batch - z[None, :]
160            return jnp.sum(z_delta*z_delta,axis=-1)
```

即 `all_z_dists[i,j] = ‖z_i − z_j‖²`（**平方**）。
`src/subspace.py:22-23` 的 `domain_dist2_fn` 同样是平方距离（但**损失里没用它**，只在域定义里提供）：

```python
22        def domain_dist2_fn(q_a, q_b):
23            return jnp.sum(jnp.square(q_a-q_b), axis=-1)
```

## A.4 `factor` 的确切表达式、`factor=0` 的条件、σ 换算

精确表达式（`main_learn_subspace.py:166`）：

```
factor_ij = log( ρ · σ_scale · ‖z_i − z_j‖² + ε ) − log( 0.5·‖q_i − q_j‖²_M + ε )
          = log( 2ρσ_scale ‖Δz‖² / ‖Δq‖²_M )                       （忽略 ε）
          = −2 · log( ‖Δq‖_M / ( √(2ρσ_scale) · ‖Δz‖ ) )
```

其中 `ρ = t_schedule = i_iter / n_train_iters`（:242），`σ_scale = --sigma_scale`，`ε = DIST_EPS = 1e-8`。

**`jnp.square(0.5*factor)` 里的 0.5 正是用来抵消"平方距离取对数"带来的 2 倍**：

```
(0.5·factor_ij)² = [ log( ‖Δq‖_M / ( √(2ρσ_scale)·‖Δz‖ ) ) ]²
```

即：**每对项与论文 Eq.(3)/(4) 的形式完全一致，只是把 σ 替换成 `√(2ρσ_scale)`**。
（`factor` 本身 = 论文 log 比值的 **−2 倍**；符号因平方而无影响。）

**`factor = 0` 的条件**（等距目标）：

```
ρ · σ_scale · ‖Δz‖² = 0.5 · ‖Δq‖²_M
⟺ ‖Δq‖_M = √( 2 · ρ · σ_scale ) · ‖Δz‖
```

**"实际生效的等距尺度"与 `--sigma_scale` 的换算关系**：

```
σ_eff(ρ) = √( 2 · ρ · σ_scale ) = √( 2 · t_schedule · σ_scale )
σ_scale  = σ_target² / (2ρ)          （ρ→1 时 σ_scale ≈ σ_target² / 2）
```

推论与论文 Table 1 的对应（ρ_final ≈ 1）：

| 论文实验 | Table 1 的 σ | 对应 `--sigma_scale`（ρ→1） |
|---|---|---|
| Bistable bar（d=8, λ=0.5） | 1e-3 | ≈ 5e-7 |
| Cantilever / heterobeam（d=2, λ=0.5） | 0.5 | ≈ 0.125 |
| Klann（d=1, λ=1.0） | 1.0 | ≈ 0.5 |
| Stewart（d=6, λ=0.5） | 1.0 | ≈ 0.5 |

注意：`σ_scale` 在代码里乘的是**平方**潜变量距离，所以**调度形状是 σ_eff ∝ √ρ**，而论文正文写的是"σ 乘以 ρ"（σ ∝ ρ）。见 §G.2。

## A.5 `DIST_EPS` 的值与出现位置

- 值：`1e-8`（`main_learn_subspace.py:148`）。
- 全仓库**只有 3 处**引用（grep `DIST_EPS`）：`:148` 定义、`:154`（加在 `all_q_dists` 上）、`:166`（加在 log 的分子里）。
- 作用 1：**让对角项精确为 0**。当 `i=j` 时 `‖Δz‖²=0`、`‖Δq‖²_M=0`，于是 `factor_ii = log(ε) − log(ε) = 0`（浮点上完全相等），`repel_term` 的对角贡献为 0，`mean_scale_log` 的对角贡献为 `log(1)=0`。
- 作用 2：防止 `log(0) = −inf`/`NaN` 出现在 `t_schedule = 0` 的第 0 次迭代（见 A.7）。
- 另一处相似但**完全不同**的 eps：`main_learn_subspace.py:119-120` 的 `mollify_norm(x, eps=1e-20)` —— **死代码，全仓库未被调用**。

## A.6 训练日志里的 `mean_scale_log` / "mean metric stretch"

定义（`main_learn_subspace.py:169`）：

```python
169            stats['mean_scale_log'] = jnp.mean(-factor)
```

`-factor_ij = 2·log( ‖Δq‖_M / (√(2ρσ_scale)‖Δz‖) )`，所以

```
mean_scale_log = mean_{i,j ∈ B×B} [ 2 · log( stretch_ij ) ] ,
其中 stretch_ij = ‖Δq‖_M / ( √(2ρσ_scale) · ‖Δz‖ )
```

累加与打印（`main_learn_subspace.py:251-252, 301-304`）：

```python
251        if 'mean_scale_log' in out_stats:
252            mean_scale_log.append(out_stats['mean_scale_log'])
...
301            if len(mean_scale_log) > 0:
302                mean_scale = jnp.exp(jnp.mean(jnp.stack(mean_scale_log)))
303                print(
304                    f"    mean metric stretch: {mean_scale:g}    (scaled so current target is 1.)")
```

**精确定义**：在当前报告窗口（默认 1000 次迭代）内，先对每次迭代的 `mean_{i,j}(-factor)` 取平均，再取 `exp`：

```
mean_metric_stretch = exp( mean_{iters in window} mean_{i,j} [ 2·log(stretch_ij) ] )
                    = stretch 的几何平均的 **平方**
```

**坑**：打印出来的数值是 **stretch²**（不是 stretch）。想读"伸长比"，要开平方。
另外，`mean_{i,j}` 包含 `B` 个对角零项，会把 `|log(stretch)|` 系统性压低 `(B²−B)/B² = 1−1/B`（B=32 时为 31/32）；同理 `mean_scale_log` 向 0 偏移。
`(scaled so current target is 1.)` 的含义：目标已按当前 `√(2ρσ_scale)` 归一化，故 1 表示"恰好达到当前等距目标"。

## A.7 损失各项与训练日志统计的其它细节

- `E_pot` **没有权重**（`loss_dict['E_pot'] = E_pots`，:202）；`weight_expand` **只乘 expand 项**（:199），并且**乘完才进 `loss_dict`**，所以日志里的 `E_expand` 已含权重。
- 日志的每项打印值 = `loss_term_sums[k] / n_sum_total`（:257, :298），`n_sum_total += args.batch_size`（:259）⇒ **每样本平均值**；`E_expand` 的"每样本平均"里仍含 `Σ_j`（B 项），不是每对平均。
- 打印的 `loss` 是窗口内 `total_loss` 的均值（:291-292）。
- 窗口在每次报告后清零（:316-319）。
- 第 0 次迭代 `ρ = 0`：网络输出恒为 `base_output`（见 B.1），故 `all_q_dists` 全为 `ε`、`factor ≡ 0`，**expand 项精确为 0**，只剩 `E_pot` 项。

---

# B. 网络参数化

## B.1 `SubspaceMLP.__call__` 完整前向公式

`src/layers.py:98-143`：

```python
 98 class SubspaceMLP(eqx.Module):
 99
100     linear_layers: typing.List[eqx.nn.Linear]
101     activation: typing.Callable
102     base_output: jaxtyping.Array
103
104     def __init__(self, spec_dict, rngkey, base_output):
105
106         # MLP layers
107         self.activation = str_to_act(spec_dict['activation'])
108
109         self.linear_layers = []
110         prev_width = spec_dict['in_dim']
111         for i_layer in range(spec_dict['MLP_hidden_layers']):
112             is_last = (i_layer + 1 == spec_dict['MLP_hidden_layers'])
113             next_width = spec_dict['out_dim'] if is_last else spec_dict['MLP_hidden_layer_width']
114
115             rngkey, subkey = jax.random.split(rngkey)
116             self.linear_layers.append(
117                 eqx.nn.Linear(prev_width, next_width, use_bias=True, key=subkey))
118             prev_width = next_width
119
120         rngkey, subkey = jax.random.split(rngkey)
121
122         if base_output is None:
123             self.base_output = jax.random.uniform(subkey, (spec_dict['out_dim'], ),
124                                                   minval=-1.,
125                                                   maxval=1.)
126         else:
127             self.base_output = base_output
128
129     def __call__(self, z, t_schedule=1.):
130
131         # MLP layes
132         n_layers = len(self.linear_layers)
133         for i_layer in range(n_layers):
134             is_last = (i_layer + 1 == n_layers)
135
136             z = self.linear_layers[i_layer](z)
137
138             if not is_last:
139                 z = self.activation(z)
140
141         z = self.base_output + t_schedule * z
142
143         return z
```

**前向公式**（设 `L = MLP_hidden_layers`，`W = MLP_hidden_layer_width`，输入 `x = concat(z, c)`）：

```
h_0 = x                                  (in_dim = subspace_dim + cond_dim)
h_{k+1} = act( W_k h_k + b_k ),  k = 0..L-2      （L−1 个隐藏层，宽度 W）
out    = W_{L-1} h_{L-1} + b_{L-1}               （**无激活**，输出维度 out_dim = system.dim）
q      = base_output + t_schedule · out
```

**`base_output` 是什么 / 是否可训练**：

- 训练时传入 `base_output = base_state = system_def['interesting_states'][0, :]`（`main_learn_subspace.py:91, 104`），即系统的 `init_pos`（`fem_model.py:462`）。
- 它是 `eqx.Module` 的一个 `jaxtyping.Array` 字段（`layers.py:102`），`eqx.partition(model, eqx.is_array)`（`main_learn_subspace.py:105`）会把它归入 **`model_params`**，因此**它是被 Adam 优化的可训练参数**（不是冻结常量）。
- 若 `base_output=None`（推理加载时），会被随机初始化为 `U(−1,1)`（`layers.py:122-125`），随后被 `.eqx` 权重覆盖。
- ⚠️ 与论文 Eq.(8) `f(z) := ρ·MLP(z) + (1−ρ)·q_seed` 不同：代码是 `q_seed + ρ·MLP(z)`，**ρ=1 时种子项仍在**。见 §G.1。
- 训练/推理都用 `t_schedule` 缩放：`main_learn_subspace.py:117`（训练，动态 ρ）、`main_run_system.py:84-87`（推理，固定 `t_schedule_final`）。

## B.2 `MLP_hidden_layers` / `MLP_hidden_layer_width` 默认值与"5 层"的准确含义

`src/config.py:15-17`：

```python
15 def add_learning_args(parser):
16     parser.add_argument("--MLP_hidden_layers", type=int, default=5)
17     parser.add_argument("--MLP_hidden_layer_width", type=int, default=64)
```

**"5 层"的准确含义**（`layers.py:111-118`）：循环 `range(5)`，只有 `i_layer = 4`（`is_last`）时输出宽度为 `out_dim`，其余 4 层宽度为 `MLP_hidden_layer_width`。所以默认值下：

- **5 个 `eqx.nn.Linear`**（全部 `use_bias=True`），层宽序列：`in_dim→64, 64→64, 64→64, 64→64, 64→out_dim`
- **4 个激活函数**（最后一层**不加激活**，`layers.py:138-139`）
- 即：**4 个隐藏层 + 1 个输出层**，`MLP_hidden_layers` 这个名字有歧义（它数的是"线性层总数"）。

论文 §4.2 写"ELU activations and 5 hidden layers"、Table 1 写 `5x128`；代码默认是 `4 隐藏层 × 64 + 输出层`。若要"5 个隐藏层 × 128"，必须传 `--MLP_hidden_layers=6 --MLP_hidden_layer_width=128`。见 §G.5。

## B.3 激活函数默认值与可选集合

- 默认 `--activation ELU`（`main_learn_subspace.py:54`）⇒ `jax.nn.elu`。
- 可选（`layers.py:11-22`）：`'ReLU'`, `'LeakyReLU'`, `'ELU'`, `'Cos'`（`jnp.cos`），其它值抛 `ValueError`。

## B.4 初始化方式（`eqx.nn.Linear` 的默认 init）

代码只传 `use_bias=True, key=subkey`（`layers.py:116-117`），不传 `dtype`。
`environment.yml:29` 锁定 `equinox==0.9.2`；该版本 `equinox/nn/linear.py`（v0.9.2 tag，commit `253522c`）的 `__init__` 为：

```python
        wkey, bkey = jrandom.split(key, 2)
        lim = 1 / math.sqrt(in_features)
        self.weight = jrandom.uniform(
            wkey, (out_features, in_features), minval=-lim, maxval=lim
        )
        if use_bias:
            self.bias = jrandom.uniform(bkey, (out_features,), minval=-lim, maxval=lim)
        else:
            self.bias = None
```

**结论（易错点）**：

- `weight ~ U(−1/√in_features, +1/√in_features)`，形状 `(out_features, in_features)`；
- **`bias` 也是 `U(−1/√in_features, +1/√in_features)`，不是全 0**（0.9.2 如此；新版本 equinox 同样是 uniform bias）；
- 每层 key 由 `jax.random.split` 链式派生（`layers.py:115`）；`base_output=None` 时再取一次 split（:120）；
- `__call__` 为 `x = weight @ x + bias`。
- 之后 `create_model` 把**整个模型强制转成 float32**（`layers.py:86-89`）：

```python
86    # Always create the model in 32-bit, even if the system is defaulting to 64 bit.
87    # Otherwise serialization things fail. Passing 64-bit inputs to the model should give
88    # the expected up-conversion at evaluation time.
89    model = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32) if eqx.is_array(x) else x, model)
```

⚠️ 即使 `--enable_double_precision`（`config.py:42-43`），**网络参数（含 `base_output`）始终是 float32**；物理系统部分是 float64。这会引入 dtype 提升/降级边界，重新实现时要明确决定。

## B.5 是否存在 `model_type="Linear"` 的可用分支

**存在分支，但未实现，不可用**。

`src/layers.py:45-51`（spec 构造）：

```python
45    # Add linear-specific args
46    elif spec_dict['model_type'] == "Linear":
47        # TODO implement
48        pass
49
50    else:
51        raise ValueError(f"unrecognized model_type {spec_dict['model_type']}")
```

`src/layers.py:78-81`（模型构造）：

```python
78    elif spec_dict['model_type'] == "Linear":
79        # TODO implement
80        model = None
81        pass
```

⇒ `--model_type Linear` 会让 `model = None`，随后 `eqx.partition(None, ...)` / `model(...)` 直接崩溃。
另外 `create_model` 里还有 `"MLP"`、`"MLP-Layers"`、`"PeriodicMLP"` 三个分支（`layers.py:61-77`），但 **`layers.py` 中只定义了 `SubspaceMLP` 一个类**，`MLP` / `PeriodicMLP` 会 `NameError`；而且 `model_spec_from_args` 只会产出 `SubspaceMLP`（或 `Linear`），所以**从命令行只有 `--model_type SubspaceMLP` 可用**（默认，`main_learn_subspace.py:53`）。

## B.6 输入/输出维度

`src/main_learn_subspace.py:90-104`：

```python
 90    target_dim = system.dim
 91    base_state = system_def['interesting_states'][0, :]
...
 99    in_dim = args.subspace_dim + system.cond_dim
100    model_spec = layers.model_spec_from_args(args, in_dim, target_dim)
101    if subspace_domain_dict['domain_name'] == 'torus':
102        model_spec['encode_periodic'] = True
```

- `in_dim = subspace_dim + cond_dim`（FEM 下 `cond_dim = 0`，`fem_model.py:317`），默认 `subspace_dim = 6`（`main_learn_subspace.py:57`）。
- `out_dim = system.dim`（bistable 830 / load3d 1017 / heterobeam 1500）。
- `:101-102` 的 `torus` 分支是**死代码**：`subspace.py:32-33` 只实现了 `'normal'`，其它名字直接 `ValueError`。
- 拼接方式：`model(jnp.concatenate((x, cond_params), axis=-1), t_schedule=t_schedule)`（`main_learn_subspace.py:117`）。

---

# C. 训练循环与调度

## C.1 默认超参数（全部来自 `config.py` 与 `main_learn_subspace.py`）

| 参数 | 默认值 | 位置 |
|---|---|---|
| `--n_train_iters` | `1000000` | `config.py:21` |
| `--batch_size` | `32` | `config.py:22` |
| `--report_every` | `1000` | `config.py:23` |
| `--lr` | `1e-4` | `config.py:24` |
| `--lr_decay_every` | `250000` | `config.py:25` |
| `--lr_decay_frac` | `0.5` | `config.py:26` |
| `--MLP_hidden_layers` | `5` | `config.py:16` |
| `--MLP_hidden_layer_width` | `64` | `config.py:17` |
| `--timestep_h` | `0.05` | `config.py:13`（**两个 main 脚本都未使用**，见 E.5） |
| `--model_type` | `SubspaceMLP` | `main_learn_subspace.py:53` |
| `--activation` | `ELU` | `main_learn_subspace.py:54` |
| `--subspace_dim` | `6` | `main_learn_subspace.py:57` |
| `--subspace_domain_type` | `normal` | `main_learn_subspace.py:58` |
| `--sigma_scale` | **无默认（必填）** | `main_learn_subspace.py:61` |
| `--weight_expand` | **无默认（必填）** | `main_learn_subspace.py:62` |
| `--expand_type` | `iso`（唯一合法值） | `main_learn_subspace.py:63`, `:171-172` |
| `--output_dir` / `--output_prefix` | `"output"` / `""` | `main_learn_subspace.py:49-50` |
| `--run_name` | `"training"`（**未被使用**） | `config.py:20` |
| `--system_name` / `--problem_name` | **必填** | `config.py:11-12` |

`--sigma_scale` / `--weight_expand` 没有默认值 ⇒ **不传会 argparse 报错**，这是复现时第一个会踩的坑。

## C.2 `t_schedule`（即 ρ）怎么随迭代变化

`src/main_learn_subspace.py:240-246`：

```python
240    for i_train_iter in range(args.n_train_iters):
241
242        ex_params['t_schedule'] = i_train_iter / args.n_train_iters
243
244        rngkey, subkey = jax.random.split(rngkey)
245        loss, loss_dict, opt_state, out_stats = train_step(i_train_iter, subkey, ex_params,
246                                                           opt_state)
```

- **全程线性、无分阶段**：`ρ = i / N`，从 `0`（第 0 步）到 `(N−1)/N`（最后一步，**永远到不了 1**）。
- `ρ` 有**两处**作用：
  1. 网络输出缩放 `q = base_output + ρ·MLP(z)`（`layers.py:141`）；
  2. 斥力项的目标尺度 `ρ·σ_scale`（`main_learn_subspace.py:166`）。
- `ex_params` 初始为 `{'t_schedule': jnp.array(0.0)}`（`main_learn_subspace.py:112`），每步被**重新赋值为 Python float**（:242），作为 jit 的动态参数传入（不会重编译）。
- 与论文 §4.1 "ρ linearly increases from 0→1" 一致（除"到不了 1"与 σ 调度形状差异，见 §G.2）。

## C.3 优化器与随机种子

`src/main_learn_subspace.py:177-186`：

```python
177    # Create an optimizer
178    print(f"Creating optimizer...")
179
180    def step_func(i_iter):
181        out = args.lr * (args.lr_decay_frac**(i_iter // args.lr_decay_every))
182        return out
183
184    opt = optimizers.adam(step_func)
185    all_params = (model_params, other_params)
186    opt_state = opt.init_fn(all_params)
```

- 优化器：`jax.example_libraries.optimizers.adam(step_func)`（`main_learn_subspace.py:16` 导入），**默认 `b1=0.9, b2=0.999, eps=1e-8`**，更新式（jax 0.4.1 `optimizers.py`）：
  `m=(1−b1)g+b1 m; v=(1−b2)g²+b2 v; m̂=m/(1−b1^{i+1}); v̂=v/(1−b2^{i+1}); x −= lr(i)·m̂/(√v̂+eps)`。
- **学习率是阶梯（staircase）衰减**：`lr(i) = 1e-4 · 0.5^{⌊i/250000⌋}`。默认 `N=1e6` 时实际取值段：
  `[0,250k): 1e-4`、`[250k,500k): 5e-5`、`[500k,750k): 2.5e-5`、`[750k,1e6): 1.25e-5`（第 4 次衰减发生在 `i=1e6`，**永远达不到**）。
- `i_iter` 同时用于 lr 调度和 Adam 的偏差修正（`opt.update_fn(i_iter, grads, opt_state)`，:223）。
- 可训练参数树：`all_params = (model_params, other_params)`，`other_params = {}`（:109；:108 注释掉了 `{'base_state': base_state}`）。
- **随机种子硬编码**：`rngkey = jax.random.PRNGKey(0)`（`main_learn_subspace.py:75`）；`layers.create_model` 的默认 key 也是 `PRNGKey(0)`（`layers.py:58-59`）。没有 `--seed` 参数。
- 每次迭代 `rngkey, subkey = split(rngkey)`（:244），batch 内 `jax.random.split(rngkey, batch_size)`（:193）。
- `train_step` 整体 `@jax.jit`（:215-227），用 `jax.value_and_grad(..., has_aux=True)`。

## C.4 checkpoint 保存格式与频率

`src/main_learn_subspace.py:261-280`：

```python
261        def save_model(this_name):
262
263            network_filename_pre = os.path.join(args.output_dir, network_filename_base) + this_name
264
265            print(f"Saving result to {network_filename_pre}")
266
267            model = eqx.combine(model_params, model_static)
268            eqx.tree_serialise_leaves(network_filename_pre + ".eqx", model)
269            with open(network_filename_pre + '.json', 'w') as json_file:
270                json_file.write(json.dumps(model_spec))
271            np.save(
272                network_filename_pre + "_info", {
273                    'system': args.system_name,
274                    'problem_name': args.problem_name,
275                    'subspace_domain_type': args.subspace_domain_type,
276                    'subspace_dim': args.subspace_dim,
277                    't_schedule_final': ex_params['t_schedule'],
278                })
```

- **三个文件**：`<prefix>.eqx`（equinox `tree_serialise_leaves`，含所有权重 + `base_output`）、`<prefix>.json`（`model_spec`：in_dim/out_dim/model_type/activation/MLP_hidden_layers/MLP_hidden_layer_width）、`<prefix>_info.npy`（numpy pickle dict）。
- **频率**：每 `report_every`（默认 1000）次迭代保存一次（:283, :308-313），文件名 `_save{i_save:04d}_sigma{ρ·σ_scale:g}`；训练结束后再存一次 `_final`（:322）。默认 1e6 迭代 ⇒ 1000 个周期 checkpoint + 1 个 final。
- 文件名前缀（:85）：`{output_prefix}neural_subspace_{system}_{problem}_{domain}_dim{d}_wexp{weight_expand:g}`（**不含 sigma_scale**，σ 只出现在每次保存的后缀里）。
- ⚠️ **已知 bug（重要）**：`save_model` 闭包读的是 `main()` 作用域里的 `model_params`，而它只在报告块里被重新绑定为当前优化器参数（:294-295）：

```python
294            opt_params = opt.params_fn(opt_state)
295            model_params, other_params = opt_params
```

  循环外的 `save_model("_final")`（:322）**用的是最后一次报告时的参数**，而不是最终参数。默认配置下最后一次报告在 `i=999000`，而训练跑到 `i=999999` ⇒ **`_final` 落后 999 次迭代**（`n_train_iters` 不是 `report_every` 整数倍时同样会落后）。重新实现时必须每步从 `opt_state` 取参数再存。
- 加载侧（`main_run_system.py:64-87`）：读 `.json` → `layers.create_model(spec)`（此时 `base_output` 随机初始化）→ `eqx.tree_deserialise_leaves(prefix + ".eqx", model)` 覆盖 → `np.load(prefix + "_info.npy", allow_pickle=True).item()` 取 `subspace_dim` / `subspace_domain_type` / `t_schedule_final`。
- ⚠️ README:49 写的是 `--subspace [prefix]`，**实际参数名是 `--subspace_model`**（`main_run_system.py:38`）。

## C.5 `sample_conditional_params` 在 FEM 系统里返回什么

`src/fem_model.py:535-536`：

```python
535    def sample_conditional_params(self, system_def, rngkey, rho=1.):
536        return jnp.zeros((0,))
```

- 返回**长度为 0 的空向量**，`rngkey` 与 `rho` 都被忽略；`system.cond_dim = 0`（`fem_model.py:317`）。
- 因此 FEM 训练时 `in_dim = subspace_dim + 0`，`cond_param` 为空数组（`fem_model.py:316`）。
- 刚性体同样返回空向量（`rigid3d_model.py:330-331`）。
- ⇒ **论文 §3.5 / Fig.5 / Table 1 的 "Conditional bar"（cond dim = 2）在本仓库中未实现**。

---

# D. 物理系统

## D.0 网格预计算与单元求值（`precompute_mesh` / `fem_energy`）

`src/fem_model.py:128-150`：

```python
128 def precompute_mesh(mesh):
129
130     dim = mesh["Vrest"].shape[1]
131     Vrest = mesh["Vrest"]
132     E = mesh["E"]
133
134     DT = Vrest[E[:, 1:]] - Vrest[E[:, 0]][:,None]
135     DTI = jnp.linalg.inv(DT)
136     A = jnp.abs(jnp.linalg.det(DT)) / (dim * (dim-1))
137
138     mesh["DTI"] = DTI
139     mesh["A"] = A
140
141     VA = jnp.zeros(Vrest.shape[0])
142     Atile = jnp.tile(A, dim + 1).reshape((A.shape[0], dim + 1)) / (dim + 1)
143     VA = VA.at[E].add(Atile)
144
145     mesh["VA"] = VA
146
147     if E.shape[-1] == 4:
148         mesh['boundary_triangles'] = tet_mesh_boundary_faces(E)
149
150     return mesh
```

- `DT[e] = [V_rest[E[e,1]] − V_rest[E[e,0]], ..., V_rest[E[e,dim]] − V_rest[E[e,0]]]`（**列向量是边向量**，形状 `(dim,dim)`）。
- `DTI = DT⁻¹`（逐单元逆）。
- **`A` = 单元静止测度**：`|det(DT)| / (dim·(dim−1))` ⇒ 三角形 `|det|/2`（面积）、四面体 `|det|/6`（体积）。
- **集总质量 `VA`（D.4 详述）**：每个单元把 `A_e` **均分给它的 `dim+1` 个顶点**，再 scatter-add 到顶点。
- 单元形变梯度（`fem_model.py:97-105`）：

```python
 97 def fem_energy(system_def, mesh, material_energy, V):
 98
 99     E = mesh["E"]
100     DTI = mesh["DTI"]
101
102     DT = V[E[:, 1:]] - V[E[:, 0]][:,None]
103     FT = DTI @ DT
104
105     return material_energy(system_def, FT, mesh)
```

  ⇒ `F_e = DTI_e · DT_e`，**线性（常应变）单纯形单元、单点求积**（能量 = `Σ_e A_e · Ψ(F_e)`，无高斯求积、无体积力/面力项）。
- 四面体网格才计算边界面 `boundary_triangles`（`igl.boundary_facets`，:124-126）。

## D.1 `neohook_energy` 的确切公式

`src/fem_model.py:50-71`（**逐字**）：

```python
50 def neohook_energy(system_def, FT, mesh):
51
52     poisson = system_def['poisson']
53     Y = system_def['Y']
54     A = mesh["A"]
55
56     mu = 0.5 * Y / (1.0 + poisson)
57     lamb = (Y * poisson) / ((1.0 + poisson)*(1.0 - 2.0*poisson)) # Plane strain condition (thick)
58     # lamb = (Y * poisson) / (1.0 - poisson*poisson) # Plane stress condition (thin)
59
60
61     dim = mesh["Vrest"].shape[1]
62     lambRep = lamb + mu
63     alpha = 1.0 + (mu / lambRep)
64
65     FTn = (FT * FT).sum(axis=(1, 2))
66     dec = jnp.linalg.det(FT) - alpha
67
68     energies0 = 0.5*( mu*dim + lambRep*(1.0-alpha)*(1.0-alpha) )
69     energies = 0.5*( mu*FTn + lambRep*dec*dec )
70
71     return (A*(energies - energies0)).sum()
```

逐项：

| 符号 | 代码 | 含义 |
|---|---|---|
| `μ` | `0.5*Y/(1+ν)` | 拉梅第一参数（剪切模量） |
| `λ` | `Yν/((1+ν)(1−2ν))` | **平面应变**（注释里给了平面应力版本但被注释掉） |
| `λ̃` (`lambRep`) | `λ + μ` | 重参数化的 λ |
| `α` (`alpha`) | `1 + μ/λ̃` | Smith et al. 2018 "stable neo-Hookean" 的 α |
| `FTn` | `(FT*FT).sum(axis=(1,2))` | `‖F‖_F²`（**平方 Frobenius 范数**） |
| `dec` | `det(F) − α` | `J − α` |
| `energies` | `0.5*(μ·‖F‖²_F + λ̃·(J−α)²)` | 每单元能量密度 |
| `energies0` | `0.5*(μ·dim + λ̃·(1−α)²)` | **归零项**（使 `Ψ(I)=0`） |
| 返回 | `Σ_e A_e (energies_e − energies0)` | 体积/面积加权求和 |

- **有 `energies0` 归零项**，且它是**逐单元**的（当 `Y`/`ν` 是数组时 `energies0` 也是 `(1,n_tri)` 数组，与 `(n_tri,)` 的 `A` 广播）。
- 注意 `energies0` 中第一项是 `μ·dim`（`dim` = 2 或 3），即 `½μ(‖F‖²−d)` 的常数部分。
- `energies0` 的计算方式：直接用解析式 `0.5*(mu*dim + lambRep*(1-alpha)**2)`，**不是**"在参考构型上调用一次能量函数"。
- 这是 **Smith et al. 2018 的 stable neo-Hookean**（论文 §5.1 亦写明），**不是**经典 `½μ(I₁−d) − μ ln J + ½λ(J−1)²`。
- 广播细节：`A` 形状 `(n_tri,)`，`energies` 形状 `(n_tri,)`（`Y` 为标量时）⇒ 乘积 `(n_tri,)`；`Y` 为 `(1,n_tri)` 数组时（heterobeam）结果是 `(1,n_tri)`，`.sum()` 仍然正确。

## D.2 `StVK_energy` / `linear_energy` / `neohook_thin_energy`

**`StVK_energy`**（`fem_model.py:34-48`，**load3d 使用**）：

```python
45     E = 0.5*(FT @ jnp.swapaxes(FT,1,2) - jnp.eye(dim)[None,:,:])
46     energies = mu*(E * E).sum(axis=(1, 2)) + 0.5*lamb*E.trace(axis1=1, axis2=2)**2
47
48     return (A*energies).sum()
```

⇒ `E = ½(FᵀF − I)`（Green 应变），`Ψ = μ‖E‖²_F + ½λ·tr(E)²`，`Σ_e A_e Ψ_e`。**无归零项**（`E(I)=0` 自然成立）。`μ, λ` 与 D.1 相同（平面应变）。

**`linear_energy`**（`fem_model.py:19-32`，**全仓库未被调用**）：

```python
29     E = 0.5*(FT + jnp.swapaxes(FT,1,2)) - jnp.eye(dim)[None,:,:]
30     energies = mu*(E * E).sum(axis=(1, 2)) + 0.5*lamb*E.trace(axis1=1, axis2=2)**2
31
32     return (A*energies).sum()
```

⇒ `E = ½(F + Fᵀ) − I`（**无穷小应变**，线性弹性），其余同 StVK。

**`neohook_thin_energy`**（`fem_model.py:74-95`，**全仓库未被调用**）：与 `neohook_energy` 完全相同，唯一区别是

```python
82     lamb = (Y * poisson) / (1.0 - poisson*poisson) # Plane stress condition (thin)
```

即**平面应力** λ。

## D.3 三个问题的全部参数

### D.3.1 `bistable`（2D 双稳态杆，`fem_model.py:334-381`）

| 项 | 值 / 代码 |
|---|---|
| 网格来源 | **文件**：`os.path.join(".", "data", "longerCantileverP2")`（:336），即 `data/longerCantileverP2.ele` + `.node`（Triangle 格式），由 `load_tri_mesh` 解析（:202-240） |
| 网格规模（实测） | **431 顶点 / 738 三角形**；`.ele` 头 `738 3 0`（`n_attribT=0` ⇒ **无分区域**），`.node` 头 `431 2 0 1`；节点编号从 1 开始（`first_node_index=1`） |
| 归一化 | `verts = (verts − center)/scale.max()`（:220-222），原始 bbox `x∈[−4,4], y∈[−0.5,0.5]`，`scale=[8,1]`, `scale.max=8` ⇒ 归一化后 `x∈[−0.5,0.5], y∈[−0.0625,0.0625]` |
| **额外的厚度缩放** | `mesh["Vrest"][:,1] = 0.5 * mesh["Vrest"][:,1]`（:337）⇒ **静止构型 `x∈[−0.5,0.5], y∈[−0.03125,0.03125]`**（长宽比 16:1）。**这一步在 `precompute_mesh` 之前**，所以 `DTI/A/VA` 用的是"y 已减半"的静止形状 |
| 单元类型 | 2D 线性三角形（`E.shape[-1]==3`，`pos_dim=2`） |
| 材料模型 | **`neohook_energy`**（默认，:330） |
| `Y` / `ν` / `density` | `1e3` / `0.45` / `10.0`（:343-345），**标量**（覆盖掉 `load_tri_mesh` 里可能生成的逐单元 `mesh["Y"]`） |
| 重力 | **`[0., 0.]`**（:342）；`[0.,-0.98]` 被注释掉（:341）⇒ **训练时无重力**（与论文 Fig.3 描述"under gravity"不符，见 §G.6） |
| 固定自由度 | `pinned = (x < xmin+1e-3) OR (x > xmax−1e-3)`（:360）⇒ **两端都被钉住**（注释 "identify verts that are on the x min and pin them" 有误导）。实测 **16 个顶点**（`xmin=−0.4, xmax=0.4`），`jnp.repeat(mask,2)` ⇒ **32 个固定 DOF** |
| **初始构型 / 预变形** | 见下 |
| 外力 | `force_verts_mask` = `|x − xmid| < 0.1` 的中间条带（:370，实测 **104 个顶点**）；`pull_X=0, pull_Y=0`（:371-372）；`pull_strength_minmax=(−0.1,0.1)`，`pull_strength = 0.5·(min+max) = 0.0`（:373-375）⇒ **训练时外力能量恒为 0** |
| `system.dim` | **830**（= 2·431 − 32，与论文 Table 1 "Bistable bar Full dim 830" 完全一致 ✅） |
| 静止测度/质量（实测） | 总面积 `ΣA = 0.0625`，总质量 `= 10·0.0625 = 0.625`；单顶点 `VA ∈ [2.25e-5, 2.00e-4]` |

**初始构型与预压缩（关键，:347-379）**：

```python
347            verts = mesh["Vrest"]
348
349            verts_compress = verts
350            verts_compress[:,0] *= 0.8
351            verts_init = verts*0.8
352
353            verts = jnp.array(verts)
354            verts_compress = jnp.array(verts_compress)
355            verts_init = jnp.array(verts_init)
...
362            fixed_inds, unfixed_inds, fixed_values, unfixed_values = \
363                system_utils.generate_fixed_entry_data(pinned_verts_mask_flat, verts_compress.flatten())
...
378            system_def['init_pos'] = unfixed_values
```

- `verts_compress = verts` 是**别名（同一 numpy 对象）**，`verts_compress[:,0] *= 0.8` 是**原地修改** ⇒ `mesh["Vrest"][:,0]` 也被压缩了（**但 `DTI/A/VA` 是压缩前算好的**，见 :339）。
- **固定 DOF 的取值 = 压缩后的静止位置**（x 方向 ×0.8，y 不变）；`init_pos` = 压缩后的**自由** DOF。
- ⇒ 物理上：**静止形状未压缩（x∈[−0.5,0.5]），当前/边界构型在 x 方向被压缩 20%（x∈[−0.4,0.4]）**，两端夹死 ⇒ 预压缩屈曲（双稳态）来源。
- `verts_init = verts*0.8`（:351, :355）是**死代码**，从未被使用。
- ⚠️ 重新实现时若"先压缩再 `precompute_mesh`"会得到**不同的物理**（DTI/A 会变），必须保持"先 precompute、后压缩"。

### D.3.2 `load3d`（3D 悬臂杆，`fem_model.py:383-413`）

| 项 | 值 / 代码 |
|---|---|
| 网格来源 | **文件**：`data/beam365.mesh`（Medit 格式），`load_tet_mesh_igl(..., normalize=True)`（:385, :242-254），用 `igl.read_mesh` 读 |
| 网格规模（实测） | **365 顶点 / 1343 四面体**（`Vertices 365`、`Triangles 0`、`Tetrahedra 1343`；文件内 1-based 索引，libigl 转 0-based） |
| 归一化 | `center/scale.max`，原始 bbox `x∈[−0.610,0.590], y∈[−0.634,0.566], z∈[−2.119,1.993]`，`scale.max=4.1119` ⇒ 归一化后 `z∈[−0.5,0.5]`，`x,y∈[−0.1459,0.1459]` |
| 单元类型 | 3D 线性四面体（`pos_dim=3`，会算 `boundary_triangles`） |
| 材料模型 | **`StVK_energy`**（:388 显式覆盖默认的 neohook） |
| `Y` / `ν` / `density` | `5e3` / `0.45` / `100.0`（:391-393） |
| 重力 | **`[0, −0.98, 0]`**（:390） |
| 固定自由度 | `verts[:,2] < zmin + 1e-3`（:398-399，注释写 "x min" 但**实际是 z-min 端面**），`repeat(mask,3)` ⇒ 实测 **26 个顶点 / 78 DOF** |
| 初始构型 | **静止位置，无压缩**：`fixed_values`/`init_pos` 都取 `verts.flatten()` 的对应分量（:402, :411） |
| 外力 | ⚠️ `system_def['force_verts_mask'] = verts[:,2] > zmax−1e-3`（:408）写在**顶层**而不是 `system_def['external_forces']` 里，且**没有 `pull_X/Y/Z`** ⇒ `potential_energy` 的三个 `if` 都不成立 ⇒ **外力能量恒为 0，这段数据是死数据**（实测 mask 有 25 个顶点） |
| `system.dim` | **1017**（= 3·365 − 78） |
| 静止测度/质量（实测） | 总体积 `ΣA = 0.085168`，总质量 `= 8.5168`；`VA ∈ [6.05e-6, 9.34e-4]` |

### D.3.3 `heterobeam`（非均匀刚度 3D 梁，`fem_model.py:416-457`）

| 项 | 值 / 代码 |
|---|---|
| 网格来源 | **文件**：`data/heterobeam`（`.ele` + `.node`），`load_tet_mesh`（:418, :257-294） |
| 网格规模（实测） | **536 顶点 / 1726 四面体**；`.ele` 头 `1726 4 1`（**`n_attribT=1` ⇒ 有分区域**），`.node` 头 `536 3 1 1`；节点编号从 0 开始（`first_node_index=0`） |
| 归一化 | 原始 bbox `z∈[−1.743,1.772]`，`scale.max=3.5146` ⇒ 归一化后 `z∈[−0.5,0.5]` |
| 单元类型 | 3D 线性四面体 |
| 材料模型 | **`neohook_energy`**（默认，未覆盖） |
| `Y` / `ν`（**逐单元数组**） | `load_tet_mesh`（:285-292）：`Y = full((1,n_tri), 100e2)`，**`region == 0` 的单元改为 `1e2`**；`poisson = full((1,n_tri), 0.4)`，且 `np.put(poisson, region==0, 0.4)` 是**空操作**（本来就是 0.4）。实测区域直方图：`{0: 743, 2: 494, 1: 489}` ⇒ **743 个软单元（Y=1e2）+ 983 个硬单元（Y=1e4）** |
| `system_def['Y'/'poisson']` | `jnp.array(mesh["Y"])` / `jnp.array(mesh["poisson"])`（:426-427）⇒ **形状 `(1, 1726)` 的数组**，能量函数里靠广播生效 |
| `density` | `100.0`（:428） |
| 重力 | `heterobeam-gravity` → `[0,−1.0,0]`，否则 `[0,−1,0]`（:421-424）⇒ **两个分支完全相同**（都是 −1），该分支无实际区别 |
| 固定自由度 | `z < zmin+1e-3`（:433-434），实测 **36 个顶点 / 108 DOF** |
| 初始构型 | 静止位置，无压缩（:437, :455） |
| 外力 | `force_verts_mask = z > zmax−1e-3`（:446，实测 36 个顶点），`pull_X=pull_Y=pull_Z=0`（:447-449），`pull_strength_minmax=(−0.005,0.005)`，`pull_strength=0.0`（:450-452）⇒ **训练时外力能量为 0** |
| `system.dim` | **1500**（= 3·536 − 108，与论文 Table 1 "Cantilever Full dim 1500" 完全一致 ✅，即论文 Fig.8 的 heterogeneous bar） |
| 静止测度/质量（实测） | 总体积 `0.066294`，总质量 `6.6294`；**软材料（region 0）占体积 44.0%**；`VA ∈ [5.68e-6, 6.31e-4]` |

## D.4 集总质量怎么算（`VA`）

`fem_model.py:141-145`：

```python
141     VA = jnp.zeros(Vrest.shape[0])
142     Atile = jnp.tile(A, dim + 1).reshape((A.shape[0], dim + 1)) / (dim + 1)
143     VA = VA.at[E].add(Atile)
```

- `Atile[e, k] = A_e / (dim+1)`，即**每个单元把自己的静止测度均分给它的 `dim+1` 个顶点**（三角形 /3，四面体 /4）。
- `VA.at[E].add(Atile)` 做 scatter-add ⇒ `VA_v = Σ_{e ∋ v} A_e/(dim+1)`（**标量，每顶点一个**，不是每自由度）。
- 质量：`mass_lumped = VA * density`（`fem_model.py:482`、`:527`）⇒ `m_v = VA_v · ρ`。
- `VA` 由**静止**构型算出（`precompute_mesh` 在任何预变形之前调用）。
- 总质量 = `ρ · Σ_v VA_v = ρ · Σ_e A_e`（实测：bistable 0.625、load3d 8.517、heterobeam 6.629）。
- 注意：`VA` 与网格的 `mesh["Vrest"]` 之后被原地压缩（bistable）**无关**，因为 `VA` 早已算好。

## D.5 `potential_energy` 由哪几项组成

`src/fem_model.py:477-518`：

```python
477    def potential_energy(self, system_def, q):
478        system_def = self.update_conditional(self, system_def)
479
480        pos = self.get_full_position(self, system_def, q)
481
482        mass_lumped = self.mesh["VA"] * system_def['density']
483
484        contact_energy = 0
485
486
487        gravity = system_def["gravity"]
488        gravity_energy = -jnp.sum(pos * gravity[None,] * mass_lumped[:,None])
489
490        ext_force_energy = jnp.array(0.)
491        if 'pull_X' in system_def['external_forces']:
...
518        return fem_energy(system_def, self.mesh, self.material_energy, pos) + gravity_energy + contact_energy + ext_force_energy
```

**四项**：

1. `fem_energy(...)` = `Σ_e A_e·Ψ(F_e)`（材料能量，`material_energy` 由问题决定：neohook / StVK）；
2. `gravity_energy = −Σ_v m_v · (pos_v · g)`（**含被钉住的顶点**，因为 `pos` 是完整位置；钉住点贡献常数，不影响梯度）；
3. `contact_energy = 0`（**Python int 占位符**，见 F.1）；
4. `ext_force_energy` = 三个可选方向项之和，每个形如
   `Σ_v mask_v · (dir · pull_{X,Y,Z} · pull_strength) · pos_v`（:491-516）。**符号为正**（即 `E_ext = −F·x` 的相反数：这里 `masked_force*pos` 前没有负号 ⇒ 相当于 `E = +f·x`，即力为 `−f`）。三个问题的默认值都是 0。

`get_full_position`（`fem_model.py:319-324`）把自由 DOF `q` 与固定值拼回完整位置：

```python
319        def get_full_position(self, system_def, q):
320            pos = system_utils.apply_fixed_entries(
321                    system_def['fixed_inds'], system_def['unfixed_inds'],
322                    system_def['fixed_values'], q).reshape(-1, self.pos_dim)
323            return pos
```

## D.6 `mean_strain_metric` 的确切定义

`src/fem_model.py:107-122`：

```python
107 def mean_strain_metric(system_def, mesh, V):
108
109     dim = mesh["Vrest"].shape[1]
110
111     E = mesh["E"]
112     DTI = mesh["DTI"]
113     A = mesh["A"]
114
115     DT = V[E[:, 1:]] - V[E[:, 0]][:,None]
116     FT = DTI @ DT
117
118     E = 0.5*(FT @ jnp.swapaxes(FT,1,2) - jnp.eye(dim)[None,:,:])
119
120     rigidity_density = jnp.sqrt((E * E).sum(axis=(1, 2)))
121
122     return (A*rigidity_density).sum() / A.sum()
```

- `E = ½(FᵀF − I)`（**Green 应变**，与 StVK 的应变相同）；
- `rigidity_density_e = √(Σ_ij E_ij²) = ‖E_e‖_F`（**Frobenius 范数，不是平方**）；
- 返回 **`Σ_e A_e‖E_e‖_F / Σ_e A_e`**：按静止测度加权的"平均 Green 应变 Frobenius 范数"。
- 归一化用 `A.sum()`（**静止总面积/体积**），不除以 `dim`。
- 包装方法 `FEMSystem.mean_strain`（:471-475）；**两个 main 脚本都没有调用它**，属于评估/可视化用的工具函数。

---

# E. 积分器

## E.1 `proximal_func` 的确切形式

`src/integrators.py:18-30`：

```python
18 def proximal_func(system, system_def, timestep_h, q_tm1, q_t, q_tp1, subspace_fn=None):
19
20     if subspace_fn is not None:
21         q_tm1 = subspace_fn(system_def, q_tm1)
22         q_t = subspace_fn(system_def, q_t)
23         q_tp1 = subspace_fn(system_def, q_tp1)
24
25     q_inertial = 2 * q_t - q_tm1
26
27     l2_term = system.kinetic_energy(system_def, q_inertial, q_tp1 - q_inertial)
28     E_term = timestep_h**2 * system.potential_energy(system_def, q_tp1)
29
30     return l2_term + E_term
```

精确形式（忽略子空间映射）：

```
q_inertial = 2·q_t − q_tm1                       （**不乘 h，不除 h**）
objective(q_{t+1}) = ½‖q_{t+1} − q_inertial‖²_M  +  h² · E_pot(q_{t+1})
```

- `l2_term` 通过 `kinetic_energy(system_def, q_inertial, q_tp1 − q_inertial)` 得到 ⇒ **含 1/2 因子**（FEM: `fem_model.py:529`；rigid: `rigid3d_model.py:324`），且固定 DOF 被置零。
- `E_term` **乘了 `h²`**（`timestep_h**2`）。
- 与论文 Eq.(6) `ẑ = argmin_z [ (1/(2h²))|f_θ(z) − q̄|²_M + E_pot(f_θ(z)) ]` 对比：**代码的目标函数 = 论文目标函数 × h²**（正因子 ⇒ **argmin 完全相同**）。但注意这会改变 L-BFGS 的**绝对**梯度容差含义（见 E.4）。
- ⚠️ **没有 `1/h²`**（即"惯性项没有除以 h²"），也没有 `h` 出现在 `q_inertial` 里。

## E.2 `state_style='2-state'` 时积分器状态包含哪些量

`src/integrators.py:62-71`：

```python
62 methods = ['implicit-proximal']
63
64
65 def state_style(method):
66     if method in ['implicit-proximal']:
67         return '2-state'
68     elif method in []:
69         return 'state-vel'
70     else:
71         raise ValueError("unrecognized method")
```

- 唯一可用方法：`'implicit-proximal'` ⇒ 状态风格 `'2-state'`（`'state-vel'` 分支的列表是空的，**不可达**）。
- `int_state` 的键（由 `main_run_system.py:123-129` 的 `reset_state` 创建）：

```python
123    def reset_state():
124        if use_subspace:
125            int_state['q_t'] = base_latent
126        else:
127            int_state['q_t'] = system_def['init_pos']
128        int_state['q_tm1'] = int_state['q_t']
129        int_state['qdot_t'] = jnp.zeros_like(int_state['q_t'])
```

  ⇒ **`q_t`、`q_tm1`、`qdot_t`** 三个键。
- **`qdot_t` 实际不参与积分**（2-state 风格下 `update_state` 只动 `q_t`/`q_tm1`，`integrators.py:159-171`），但它会被 `apply_domain_projection` 传给 `domain_project_fn`（:184-188）。`'normal'` 域下 `initial_val = 0.`（`subspace.py:28`），`main_run_system.py:119` 用的正是这个键名（无拼写不一致）。
- `update_state(..., with_velocity=False)`（"stop velocity" 按钮）会把 `q_tm1 ← q_t`（:169-170）；`with_velocity=True` 时 `q_tm1` 保持不变（:166-168）。
- 初始状态 `base_latent = jnp.zeros(subspace_dim) + initial_val`（`main_run_system.py:119`），即 **z = 0**。

## E.3 子空间模式下 `q_t/q_tm1/q_tp1` 存的是 latent 还是全空间？惯性外推在哪一步做？

- **`int_state['q_t']` / `['q_tm1']` 存的是 latent 向量**（`main_run_system.py:125` 赋 `base_latent`；`proximal_step` 的优化变量 `y` 也是 latent，`integrators.py:47-50`）。
- **映射与外推的顺序**（`integrators.py:20-25`）：
  1. **先**把 `q_tm1`、`q_t`、`q_tp1`（latent）**各自映射到全空间**（:21-23，`subspace_fn = state_to_system`，`main_run_system.py:133-138, 145-148`）；
  2. **再在全空间**做惯性外推 `q_inertial = 2·q_t − q_tm1`（:25）；
  3. `l2_term`、`E_term` 都在**全空间**求值。
- ⇒ **惯性外推发生在子空间映射之后（全空间）**。
- ⚠️ **不一致点**：`proximal_step` 的**优化初值**是在 **latent 空间**外推的（`integrators.py:45`）：

```python
45     initial_guess = 2 * q_t - q_tm1
```

  而目标函数内部的 `q_inertial` 是全空间外推。二者不是同一个量（因为 `f` 非线性，`f(2z_t − z_{t−1}) ≠ 2f(z_t) − f(z_{t−1})`）。重新实现时需决定跟哪一个（建议保持官方行为：初值用 latent 外推）。
- 求解完成后 `int_state['q_tm1'] = q_t; int_state['q_t'] = result`（:56-57），`result` 是 **latent**；随后 `apply_domain_projection`（:59）——`'normal'` 域下是恒等映射（`subspace.py:19-20`）。

## E.4 `minimize.py` 的求解器方法名与 `maxiter`/`maxls`

`src/minimize.py:10-34`：

```python
10 methods = [
11     'JAX-LBFGS',
12 ]
...
17 def minimize_nonlinear(func, init_guess, method):
18
19     if method == 'JAX-LBFGS':
20         res = jax.scipy.optimize.minimize(func,
21                                           init_guess,
22                                           method='l-bfgs-experimental-do-not-rely-on-this',
23                                           options={
24                                               'maxiter': 1024,
25                                               'maxls': 128
26                                           })
27         return (res.x, {
28             "success": res.success,
29             "scipy_optimize_status": res.status,
30             "n_iter": res.nit,
31         })
```

- **方法名**：内部用 `jax.scipy.optimize.minimize(..., method='l-bfgs-experimental-do-not-rely-on-this')`，对外标签是 `'JAX-LBFGS'`（默认由 `integrators.py:132` 的 `soft_add('solver_type','JAX-LBFGS')` 设定；`minimize.methods` 只有这一个元素）。
- **`maxiter = 1024`、`maxls = 128`**（硬编码，无 CLI/GUI 可调）。
- **未传入的其它 L-BFGS 默认值**（jax 0.4.1 `jax/_src/scipy/optimize/_lbfgs.py::_minimize_lbfgs`）：
  `norm=jnp.inf`、`maxcor=10`、`ftol=2.220446049250313e-09`、`gtol=1e-05`、`maxfun=None`、`maxgrad=None`。
  收敛判据：`jnp.linalg.norm(g_k, ord=inf) < gtol`（**梯度的无穷范数 < 1e-5，绝对值**）；`status=4` 表示 `f_k − f_{k+1} < ftol`（进展不足）；`status=1` 表示达到 `maxiter`；`status=5` 表示线搜索失败。
- **重要影响**：因为代码的目标函数是 `½‖Δ‖²_M + h²E_pot`（**没有除以 h²**），这个**绝对** `gtol=1e-5` 作用在"h² 缩放后"的目标上；论文 Eq.(6) 写法（除以 2h²）下等价容差是 `gtol/h²`（h=0.05 ⇒ 相差 400 倍）。
- `jax.scipy.optimize.minimize` 的 `tol` 参数在 l-bfgs 分支**被忽略**（只把 `**options` 透传给 `_minimize_lbfgs`）。
- `solver_info` 被返回但**未被使用**（`integrators.py:54` 的 `# TODO do something with solver_info?`）⇒ 求解失败/未收敛**不会**被报告或处理。
- 状态码打印映射见 `minimize.py:37-54`（`print_solver_info`，两个 main 脚本都没调用）。

## E.5 默认时间步长 `--timestep_h`

- CLI 默认值：`0.05`（`config.py:13`，`add_system_args`）——`main_learn_subspace.py:43` 和 `main_run_system.py:33` 都注册了它。
- 积分器内部默认：`soft_add('timestep_h', 0.05)`（`integrators.py:127`）。
- ⚠️ **`args.timestep_h` 在两个 main 脚本里都没有被引用**（grep `args\.` 于 `main_run_system.py` 只出现 `system_name/problem_name/integrator/subspace_model`）。`main_run_system.py:105-107` 是 `int_opts = {}` + `initialize_integrator(...)`，因此**实际步长永远是 0.05**，除非在 GUI 里改（`integrators.py:142` 的 `psim.InputFloat("timestep", ...)`）。
- ⇒ **`--timestep_h` 是死参数**，重新实现时不要以为传了它就生效。

## E.6 `proximal_step` 完整流程

`src/integrators.py:33-59`：

```python
33 def proximal_step(system, system_def, int_state, int_opts, subspace_fn=None, subspace_domain_dict=None):
40     q_t = int_state['q_t']
41     q_tm1 = int_state['q_tm1']
42     timestep_h = int_opts['timestep_h']
43     solver_type = int_opts['solver_type']
44
45     initial_guess = 2 * q_t - q_tm1
46
47     def objective(y):
48         if subspace_domain_dict is not None:
49             y, _, _ = subspace_domain_dict['domain_project_fn'](y, None, None)
50         return proximal_func(system, system_def, timestep_h, q_tm1, q_t, y, subspace_fn)
51
52     result, solver_info = minimize.minimize_nonlinear(objective, initial_guess, solver_type)
...
56     int_state['q_tm1'] = q_t
57     int_state['q_t'] = result
58
59     apply_domain_projection(int_state, subspace_domain_dict)
```

- 整个 `timestep_internal` 被 `@jax.jit`（`integrators.py:74-75`），`system` / `int_opts_tuple` / `subspace_fn` / `subspace_domain_tuple` 是 **static**（字典先 `utils.dict_to_tuple` 转成可哈希元组，:98-107）。
- 优化变量在 latent 空间（子空间模式）或全空间（非子空间模式，`subspace_fn=None`）。

---

# F. 其他

## F.1 `contact_energy` 在 FEM 和 rigid3d 里是不是占位符？

**都是占位符（恒为 0），没有任何接触实现。**

- FEM：`fem_model.py:484` `contact_energy = 0`（Python int），在 `:518` 被加进总能量。
- rigid3d：`rigid3d_model.py:280` `contact_energy = 0.0`，在 `:316` 被加进总能量。
- `rigid3d_model.py:94` 设置了 `system_def["contact_stiffness"] = 1000000.0`，但**全仓库再无引用**（grep 只命中 :94）⇒ 死数据。
- ⇒ 论文 §5.1 的"Penalty Functions / cloth-object / chain 碰撞"在**本仓库中未实现**（仓库只有 FEM 与 klann/stewart 两种刚性连杆）。
- rigid3d 的实际能量组成（`rigid3d_model.py:241-316`）：`joint_energy`（关节位置惩罚 `0.5·300000·‖d‖²` + 对齐项 `0.5·500·(1−v_b0·v_b1)`）+ `gravity_energy` + `ext_force_energy` + `rigid_energy`（`5000·Σ(RᵀR−I)²`）+ `contact_energy(=0)`。

## F.2 `system_template.py` 规定的系统接口

**`system_def` 必须字段**（`system_template.py:28-85` 的 docstring）：

| 字段 | 类型/形状 | 说明 |
|---|---|---|
| `system.system_name` | str | 系统名（:31-32） |
| `system.problem_name` | str | 问题名（:36-37） |
| `system.dim` | int | 配置空间维度 n（:41-46）；**内部扩展的钉住点坐标不计入** |
| `system_def['init_pos']` | jnp.array `(n,)` | 初始位置，**不一定是静止姿态**（:50-52） |
| `system.cond_dim` | int | 条件参数维度，无则 0（:56-58） |
| `system_def['cond_param']` | jnp.array `(c,)` | 当前条件参数，无则长度 0（:61-63） |
| `system_def['external_forces']` | dict | 运行时可调外力数据，未用则空 dict（:66-71） |
| `system_def['interesting_states']` | jnp.array `(i,n)` | 要显式保留的状态集合（:74-78） |
| 其它 | 任意 | 用户自定义（:81-82） |
| 备注 | — | 新系统类要注册到 `config.py` 的 `system_class_registry`（:84） |

**必须实现的函数**（`system_template.py:118-170`）：

| 函数 | 签名 | 说明 |
|---|---|---|
| `construct` | `@staticmethod construct(problem_name)` | 构造（:12-116） |
| `potential_energy` | `(system_def, q)` | 势能（:124-126） |
| `kinetic_energy` | `(system_def, q, q_dot)` | 动能（:129-131） |
| `sample_conditional_params` | `(system_def, rngkey)` | 采样合法条件参数（:137-141） |
| `build_system_ui` | `(system_def)` | Polyscope GUI（:147-154） |
| `visualize` | `(system_def, q)` | 可视化（:156-160） |
| `visualize_set_nice_view` | `(system_def, q)` | 相机（:163-170） |

**模板与真实实现的不一致（重新实现时要以真实代码为准）**：

1. 模板的 `construct` **只 `return system_def`**（:116），而 `config.py:66` 的 `construct_system_from_name` 期望 `system_class.construct(problem_name)` 返回 **`(system, system_def)`** 二元组（`fem_model.py:464`、`rigid3d_model.py:239` 都是这样）。
2. 模板把 `system_name` / `problem_name` / `dim` 放进 **`system_def`**（:92-93, :100），真实实现放在 **`system` 对象**上（`fem_model.py:311-312, 317, 379-380`；`main_learn_subspace.py:90` 用 `system.dim`）。
3. 模板的 `sample_conditional_params(system_def, rngkey)` **缺 `rho` 参数**，而 `main_learn_subspace.py:129` 以 `rho=t_schedule` 关键字调用 ⇒ 直接照模板写会 `TypeError`。
4. 模板的 `visualize(system_def, q)` 缺真实实现的 `prefix` / `transparency` 形参（`fem_model.py:570`、`rigid3d_model.py:355`）。
5. 模板没有真实实现用到的 `update_conditional`（`fem_model.py:326-328`）、`get_full_position`（:319-324）、`export`（:615-624）、`mean_strain`（:471-475）。
6. 模板里 `system_def['cond_params']`（复数，:94）与真实实现的 `cond_param`（单数）不一致。

## F.3 `environment.yml` 完整依赖

`environment.yml:1-40`（逐字）：

```yaml
name: subspace_env_clean
channels:
  - conda-forge
  - defaults
dependencies:
  - _libgcc_mutex=0.1
  - _openmp_mutex=4.5
  - bzip2=1.0.8
  - ca-certificates=2022.12.7
  - ld_impl_linux-64=2.39
  - libffi=3.4.2
  - libgcc-ng=12.2.0
  - libgomp=12.2.0
  - libnsl=2.0.0
  - libsqlite=3.40.0
  - libuuid=2.32.1
  - libzlib=1.2.13
  - ncurses=6.3
  - openssl=3.0.7
  - pip=22.3.1
  - python=3.9.15
  - readline=8.1.2
  - setuptools=66.1.1
  - tk=8.6.12
  - tzdata=2022g
  - wheel=0.38.4
  - xz=5.2.6
  - pip:
    - equinox==0.9.2
    - jax==0.4.1
    - jaxlib==0.4.1
    - jaxtyping==0.2.11
    - libigl==0.0.3
    - numpy==1.24.1
    - opt-einsum==3.3.0
    - polyscope==1.3.1
    - potpourri3d==0.0.8
    - scipy==1.10.0
    - typeguard==2.13.3
    - typing-extensions==4.4.0
```

关键版本：`python 3.9.15`、`jax/jaxlib 0.4.1`、`equinox 0.9.2`、`numpy 1.24.1`、`scipy 1.10.0`、`libigl 0.0.3`、`polyscope 1.3.1`、`potpourri3d 0.0.8`。

## F.4 死代码 / 未使用项清单（重新实现时不必照搬）

| 项 | 位置 | 说明 |
|---|---|---|
| `mollify_norm` | `main_learn_subspace.py:119-120` | 定义后从未调用 |
| `verts_init` | `fem_model.py:351, 355` | 计算后从未使用 |
| `linear_energy` | `fem_model.py:19-32` | 未被任何问题使用 |
| `neohook_thin_energy` | `fem_model.py:74-95` | 未被使用 |
| `build_quad_mesh` / `build_tet_mesh` | `fem_model.py:152-190` | 未被使用（调试用） |
| `load_obj` | `fem_model.py:192-200` | 未被使用 |
| `mean_strain` / `mean_strain_metric` | `fem_model.py:107-122, 471-475` | 未被 main 脚本调用 |
| `config.build_proximal_network_filename_` | `config.py:45-46` | 未被使用 |
| `--run_name` | `config.py:20` | 未被使用 |
| `--timestep_h` | `config.py:13` | 两个 main 脚本都未使用 |
| `system_def['force_verts_mask']`（load3d 顶层） | `fem_model.py:408` | 死数据（外力分支不触发） |
| `system_def["contact_stiffness"]` | `rigid3d_model.py:94` | 死数据 |
| `latent_comb_dim` | `main_run_system.py:81` | 赋值后未使用 |
| `encode_periodic` / torus 分支 | `main_learn_subspace.py:101-102` | `'torus'` 域未实现 |
| `MLP` / `MLP-Layers` / `PeriodicMLP` 分支 | `layers.py:61-77` | 类未定义，不可达 |
| `Linear` 分支 | `layers.py:46-48, 78-81` | `# TODO implement`，`model=None` |
| `state-vel` 分支 | `integrators.py:68-69` | 方法列表为空，不可达 |
| `solver_info` | `integrators.py:54` | 返回后丢弃 |
| `subspace_domain_dict['initial_val']` | `subspace.py:28` | `'normal'` 下为 `0.`，被 `main_run_system.py:119` 使用（键名一致，无 bug） |
| `utils.torus_dist2` / `smoothstep` / `binary_cross_entropy_loss` 等 | `utils.py:204-225` | 未被使用 |

---

# G. 与论文公式不一致的地方汇总

> 论文公式取自 ar5iv 版（Eq.1–Eq.9、§4.1、§4.2、Table 1、附录 C.1）。

### G.1 种子状态参数化：论文 Eq.(8) vs 代码
- **论文 Eq.(8)**：`f_θ(z) := ρ·MLP_θ(z) + (1−ρ)·q_seed`，并明确"at the conclusion of training, this seed state is entirely absent"。
- **代码**（`layers.py:141`）：`z = self.base_output + t_schedule * z` ⇒ `f(z) = q_seed + ρ·MLP(z)`。
- **差异**：仅在 `ρ=0` 时两者相同（都是 `q_seed`）；`ρ=1` 时论文完全丢弃种子，代码仍保留（且 `base_output` **可训练**，`main_learn_subspace.py:105` 把它分进 `model_params`）。
- 影响：最终模型是"种子 + MLP"而非纯 MLP；`q_seed` 会被优化器改动。

### G.2 σ 的调度形状：论文"σ ← ρσ" vs 代码 `σ_eff = √(2ρσ_scale)`
- **论文 §4.1**："we also modulate the scale parameters σ … multiplying by a factor of ρ"。
- **代码**（`main_learn_subspace.py:166`）：`ρ·σ_scale` 乘的是**平方**潜变量距离 ⇒ 实际等距幅度 `σ_eff = √(2ρσ_scale) ∝ √ρ`。
- 差异：论文是线性 `∝ρ`，代码是 `∝√ρ`（且多一个 √2）。

### G.3 成对项的归一化：论文是"期望" vs 代码是"批内求和后对批求均值"
- **论文 Eq.(3)/(4)**：`E_{z,z'~N}[(log ratio)²]`（对独立采样的点对取期望）。
- **代码**（`main_learn_subspace.py:167, 211`）：`(1/B)Σ_i Σ_j (0.5·factor_ij)²`，对角项为 0 ⇒ **等效权重 = `weight_expand·(B−1)`**。
- 差异：同样的 `weight_expand` 数值在代码里比论文口径**强 (B−1)=31 倍**（B=32）。论文 Table 1 的 `λ` 必须除以 31 才能对上。

### G.4 `factor` 里的 ε 修正项
- 论文 Eq.(2)/(3) 是干净的 `log(|Δq|_M/(σ|Δz|))`，**没有 ε**。
- 代码在**两个 log 的自变量里都加了 `1e-8`**（`main_learn_subspace.py:148, 154, 166`）。对极小距离（`‖Δz‖² ≲ 1e-8`）会显著改变梯度；也让 `t=0` 时损失精确为 0。

### G.5 网络深度："5 hidden layers" vs 代码的 5 个线性层
- **论文 §4.2**："ELU activations and 5 hidden layers"；Table 1 写 `5x128` / `5x64`。
- **代码**（`config.py:16-17`, `layers.py:111-118`）：`MLP_hidden_layers=5` ⇒ **4 个隐藏层（宽 64）+ 1 个输出层**，共 5 个 `Linear`、4 个激活。
- 差异：差一层。若要"5 隐藏层"，需 `--MLP_hidden_layers=6`。
- 另外论文 Table 1 的宽度是 128（多数实验），代码默认 64。

### G.6 bistable 的重力
- **论文 Fig.3 说明**："neohookean elastic bar **under gravity** in a compressed buckling configuration"。
- **代码**（`fem_model.py:341-342`）：`gravity = [0., 0.]`（`[0.,-0.98]` 被注释掉）⇒ **无重力**。

### G.7 时间积分目标函数的 h² 缩放
- **论文 Eq.(6)**：`(1/(2h²))|f(z)−q̄|²_M + E_pot(f(z))`。
- **代码**（`integrators.py:27-28`）：`½|f(z)−q̄|²_M + h²·E_pot(f(z))`。
- 差异：**argmin 完全相同**（相差正常数 h²），但 L-BFGS 的**绝对** `gtol=1e-5` 因此作用在 h² 缩放后的目标上（等价于论文口径下的 `gtol/h²`）。

### G.8 条件子空间（论文 §3.5 / Table 1 "Conditional bar, cond dim 2"）未实现
- 代码里 FEM 与 rigid3d 的 `sample_conditional_params` 都返回空向量（`fem_model.py:535-536`、`rigid3d_model.py:330-331`），`cond_dim=0`。
- 但 `main_learn_subspace.py:99, 117, 129-130` 的条件化管线是**完整存在**的（`in_dim = subspace_dim + cond_dim`、`concat`）。⇒ 只需实现 `sample_conditional_params` 即可启用。

### G.9 其它论文元素未实现
- 论文的 cloth（Fig.1/Fig.4）、碰撞惩罚（Fig.6 chain）、条件杆（Fig.5）、hanging cow（Fig.7）、elephant（Fig.9）在本仓库**都没有**；只有 `fem`（bistable/load3d/heterobeam）与 `rigid3d`（klann/stewart）。
- `contact_energy` 两处都是占位符（F.1）。
- **刚性体维度与 Table 1 不一致**：仓库里 `system.dim = 12 × (未被固定的刚体数)`（`rigid3d_model.py:217-223`，`x0` 是 4×3）。klann 有 5 个刚体、`numBodiesFixed=0` ⇒ **dim = 60**；stewart 有 14 个刚体、`numBodiesFixed=1` ⇒ **dim = 156**。而论文 Table 1 写 Klann **84**、Stewart **168** ⇒ 论文用的刚体数比仓库多（7 个 / 14 个可动体）。重新实现时不要按 Table 1 的维度去对齐仓库模型。

### G.10 与论文一致、值得确认的部分（无差异）
- 损失结构 `E_pot + λ·(log 比值)²`（在 A.4 的 σ 换算下逐项一致）。
- 潜变量 `z ~ N(0, I_d)`（`subspace.py:16-17`），无缩放。
- 批内全点对估计（论文 §3.2 末句）。
- ρ 从 0 线性增长（§4.1）。
- Adam、lr=1e-4、1e6 步、batch=32、每 250k 乘 0.5（§4.2 vs `config.py:21-26`）。
- L-BFGS 求解（§3.4 vs `minimize.py:20-26`）。
- 单元类型/材料：2D 三角形 / 3D 四面体 + stable neo-Hookean（§5.1 vs `fem_model.py:50-71`）。
- 维度：bistable 830、Cantilever(heterobeam) 1500 与 Table 1 完全一致。

---

# H. 我们重新实现时必须注意的坑

### H.1 损失与 σ 换算（最容易搞错）
1. **`all_q_dists` 是"带 1/2 的平方 M-距离"**（`½‖Δq‖²_M + ε`），`all_z_dists` 是**平方**欧氏距离。**不要**先开方再取对数——`0.5*factor` 里的 0.5 就是为了把"平方量之比的对数"折回"量之比的对数"。
2. **生效的等距尺度是 `σ_eff = √(2·ρ·σ_scale)`**，不是 `ρ·σ_scale`。想复现论文 Table 1 的 σ，用 `sigma_scale ≈ σ²/2`（ρ→1）。
3. **成对项不除以 B**：`λ_eff = weight_expand·(B−1)`。想复现论文 λ，用 `weight_expand = λ/(B−1)`。
4. **对角项必须精确为 0**：两个 log 的自变量都要加**同一个** ε（1e-8），否则 `i=j` 会产生 `log(0)` 或巨大的假梯度。
5. **第 0 步 `ρ=0`**：网络输出恒为 `base_output`，此时 `factor≡0`，expand 项精确为 0（靠 ε 才能不 NaN）。
6. **固定 DOF 不参与度量**：`kinetic_energy` 会把固定自由度置 0，所以 `‖Δq‖²_M` 只统计自由 DOF。
7. **日志里的 `mean metric stretch` 是 stretch²**（几何平均的平方），读数要开方；且被 B 个对角零项稀释 `(1−1/B)`。
8. **`E_pot` 项没有权重**，`weight_expand` 只作用在 expand 项上。

### H.2 网络与初始化
9. **`base_output`（= `init_pos`）是可训练参数**，不是常量；它随 Adam 一起更新。
10. **网络输出层无激活**；默认 5 个 Linear = 4 隐藏层 + 1 输出层，4 个激活。
11. **equinox 0.9.2 的 `Linear` 的 bias 也是 `U(−1/√in, 1/√in)`，不是 0**（weight 同样是这个均匀分布）。
12. **模型参数被强制转 float32**（`layers.py:89`），即使开了 x64；物理系统可以 是 float64。要注意 dtype 边界。
13. **`in_dim = subspace_dim + cond_dim`**，`cond_dim=0` 时 `concat` 仍然是必需的（空数组拼接）。
14. **推理时用 `t_schedule_final`**（`= (N−1)/N`，不是 1）作为输出缩放（`main_run_system.py:84-87`）。
15. `--model_type` 只有 `SubspaceMLP` 可用（`Linear` 是 TODO、`MLP`/`PeriodicMLP` 类不存在）。

### H.3 训练循环
16. **`--sigma_scale` 与 `--weight_expand` 没有默认值，必须显式传**。
17. **随机种子硬编码 `PRNGKey(0)`**，无 `--seed`。
18. **lr 是阶梯衰减**（`0.5^{⌊i/250k⌋}`），不是连续衰减；`N=1e6` 时最后一次衰减到不了。
19. **checkpoint 的 `_final` 是过期的**（读到的是最后一次 `report_every` 时的参数，闭包变量未更新）。自己实现时每步都从优化器状态取参数。
20. **checkpoint 是三件套**：`.eqx` + `.json`（model_spec）+ `_info.npy`（pickle dict，含 `t_schedule_final`）。加载时必须先按 `.json` 建同结构模型再 `tree_deserialise_leaves`。
21. **保存名里的 σ 是 `ρ·σ_scale`**（不是 `σ_eff`），仅用于区分文件名。
22. README 里的 `--subspace` 参数名**是错的**，实际是 `--subspace_model`。
23. `--timestep_h` 在两个 main 脚本里都是**死参数**；实际步长由 `integrators.soft_add` 的 0.05 决定。

### H.4 物理建模
24. **bistable 的顺序很关键**：`load → y×0.5 → precompute_mesh → 再对 x 做 ×0.8 压缩`。`DTI/A/VA` 必须来自**未压缩**的静止形状；`init_pos` 和固定值来自**压缩后**的形状。若顺序反了，物理完全不同。
25. **`verts_compress = verts` 是别名 + 原地修改**，会连带改掉 `mesh["Vrest"]`（但不影响已算好的 `DTI/A/VA`）。
26. **固定 DOF 用 `fixed_inds/unfixed_inds` 索引 + `apply_fixed_entries` 回填**；`generate_fixed_entry_data` 的 `fixed_mask` 是**展平的 DOF 级布尔数组**（`jnp.repeat(mask, pos_dim)`）。
27. **bistable 两端都钉住**（`x<xmin+1e-3 OR x>xmax−1e-3`），不是只钉一端。
28. **load3d 钉的是 z-min 端面**（注释写的 "x min" 是错的）；`heterobeam` 同理。
29. **heterobeam 的 `Y`/`ν` 是 `(1, n_tri)` 数组**，靠广播进入能量函数；`energies0` 也因此是数组。`np.put(Y, argwhere(region==0), 1e2)` 用展平索引写入。软材料（region 0）占体积 44%，Y=1e2；其余 Y=1e4；ν 全 0.4。
30. **材料模型按问题不同**：bistable=neohook、**load3d=StVK**、heterobeam=neohook。别统一用 neohook。
31. **neohook 是 Smith 2018 的 stable neo-Hookean**（`½μ‖F‖²_F + ½λ̃(J−α)²`，`α=1+μ/λ̃`），**且减去解析的 `energies0`**；λ 用**平面应变**公式。
32. **单元测度**：`A = |det(DT)|/(dim(dim−1))`（三角形 /2、四面体 /6）；`F = DTI @ DT`，`DT` 的列是"从第 0 个顶点出发的边"。
33. **集总质量**：`VA_v = Σ_{e∋v} A_e/(dim+1)`，`m_v = VA_v·density`；**每顶点一个标量**，不是每自由度。
34. **重力能量包含被钉住的顶点**（`pos` 是完整位置）⇒ 贡献常数项，不影响梯度，但会让能量数值偏移。
35. **bistable 的外力在训练时恒为 0**（`pull_strength=0`）；**load3d 的 `force_verts_mask` 是死数据**（写在错误的字典层级且无 `pull_X/Y/Z`）。
36. **`contact_energy` 是占位符**，不要指望有接触。
37. **`heterobeam-gravity` 分支与默认分支完全相同**（都是 `[0,−1,0]`）。
38. 实测规模（用于核对）：bistable 431 点/738 三角形/dim 830；load3d 365 点/1343 四面体/dim 1017；heterobeam 536 点/1726 四面体/dim 1500。总质量：0.625 / 8.517 / 6.629。

### H.5 积分器
39. **`q_inertial = 2q_t − q_tm1`（全空间，不含 h）**；目标 `½‖q_{t+1}−q_inertial‖²_M + h²E_pot(q_{t+1})`。
40. **子空间模式：状态里存 latent**，映射在 `proximal_func` 开头对三个量都做，**外推在全空间**；但**优化初值在 latent 空间**外推（`integrators.py:45`）——这是官方的一个不一致，跟哪个要自行决定。
41. **L-BFGS 的 `maxiter=1024`、`maxls=128` 是硬编码**；`gtol=1e-5`（梯度无穷范数，**绝对**）、`ftol=2.22e-9`、`maxcor=10` 是 jax 默认值；`tol` 参数被忽略。
42. **求解失败不会被处理**（`solver_info` 被丢弃）。
43. `timestep_internal` 把 `system` 对象作为 **static** 参数 jit ⇒ 系统对象必须可哈希（不能在构造后改）。
44. `qdot_t` 存在于状态里但 2-state 积分不用它。

### H.6 精度/工程
45. `jax_enable_x64` 默认**关闭**（`config.py:42-43` 只在传 `--enable_double_precision` 时开启）；numpy 读入的 float64 网格在转 jnp 时会降成 float32。
46. `load_tri_mesh`/`load_tet_mesh` 用 `np.loadtxt(StringIO(...))`，**过滤空行与 `#` 注释**；`first_node_index` 取 `.node` **第一条数据行**的编号（bistable=1、heterobeam=0），索引要相应平移。
47. 归一化是 `(v − center)/scale.max()`（**各轴共用最大边长**），所以不同轴的相对尺寸被保留。
48. `igl.read_mesh` 读 `.mesh`（Medit）返回 `(V, F, T)`，仓库用 `verts, tets, _ = ...` 取的是**四面体**。
49. 所有 `vmap` 的 `kinetic_energy` 都用**外层** `system_def`（不是带 `cond_param` 的副本）——FEM 下无差别，但有条件参数时要留意。

---

## 附：关键行号速查

| 主题 | 文件:行号 |
|---|---|
| `batch_repulsion` 全实现 | `src/main_learn_subspace.py:144-175` |
| `factor` / `repel_term` / `mean_scale_log` | `src/main_learn_subspace.py:166, 167, 169` |
| `DIST_EPS = 1e-8` | `src/main_learn_subspace.py:148, 154, 166` |
| `batch_loss_fn`（归一化） | `src/main_learn_subspace.py:188-213`（尤其 199, 209-211） |
| `t_schedule = i/N` | `src/main_learn_subspace.py:242` |
| lr 调度 + adam | `src/main_learn_subspace.py:180-186` |
| checkpoint 保存 | `src/main_learn_subspace.py:261-280, 283-322` |
| `SubspaceMLP`（含 `base_output`） | `src/layers.py:98-143`（尤其 141） |
| float32 强制转换 | `src/layers.py:86-89` |
| 训练超参默认值 | `src/config.py:15-26` |
| 潜域采样 `N(0,I)` | `src/subspace.py:14-30` |
| `neohook_energy` | `src/fem_model.py:50-71` |
| `StVK_energy` / `linear_energy` / `neohook_thin_energy` | `src/fem_model.py:34-48` / `19-32` / `74-95` |
| `precompute_mesh`（`DTI`/`A`/`VA`） | `src/fem_model.py:128-150` |
| `mean_strain_metric` | `src/fem_model.py:107-122` |
| `potential_energy`（四项） | `src/fem_model.py:477-518` |
| `kinetic_energy`（带 1/2） | `src/fem_model.py:520-529` |
| bistable / load3d / heterobeam 参数 | `src/fem_model.py:334-381` / `383-413` / `416-457` |
| `sample_conditional_params`（FEM） | `src/fem_model.py:535-536` |
| `proximal_func` | `src/integrators.py:18-30` |
| `proximal_step`（初值/更新） | `src/integrators.py:33-59` |
| `state_style` / `update_state` | `src/integrators.py:65-71` / `159-181` |
| `timestep_h` 默认 | `src/integrators.py:127`；`src/config.py:13` |
| L-BFGS 调用与选项 | `src/minimize.py:19-31` |
| 固定自由度工具 | `src/system_utils.py:5-32` |
| 系统接口规范 | `src/system_template.py:28-85, 118-170` |
| `contact_energy` 占位 | `src/fem_model.py:484, 518`；`src/rigid3d_model.py:280, 316` |
| 依赖版本 | `environment.yml:1-40` |
