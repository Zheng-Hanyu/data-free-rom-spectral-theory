### 仿真基准（同一外力序列，60 步，预热后稳态中位数）

| 运行 | 系统 | d | DNI | 全阶 ms | 降阶 ms | 加速 | 全阶迭代 | 降阶迭代 | 轨迹误差 |
|---|---|---|---|---|---|---|---|---|---|
| bistable_fixed_d32_s11_iters1000000 | bistable | 32 | 否 | 0.81 | 1.30 | 0.62x | 1.1 | 17.6 | 0.1756 |
| bistable_fixed_d32_s11_iters1000000_sigma_dnorm4.0 | bistable | 32 | 是 | 0.99 | 1.30 | 0.76x | 1.3 | 12.7 | 0.1849 |
| bistable_fixed_d4_s11_iters1000000 | bistable | 4 | 否 | 0.99 | 1.11 | 0.89x | 1.1 | 2.3 | 0.1806 |
| bistable_modal_d32 | bistable | 32 | 否 | 1.38 | 1.05 | 1.32x | 1.0 | 1.1 | 0.0012 |
| cantilever_fixed_d32_s11_iters1000000 | cantilever | 32 | 否 | 9.68 | 1.91 | 5.08x | 69.4 | 14.6 | 0.1077 |
| cantilever_fixed_d32_s11_iters1000000_sigma_dnorm4.0 | cantilever | 32 | 是 | 7.71 | 2.99 | 2.57x | 51.6 | 22.3 | 0.0765 |
| cantilever_modal_d32 | cantilever | 32 | 否 | 9.17 | 2.05 | 4.48x | 54.0 | 10.3 | 0.0875 |
