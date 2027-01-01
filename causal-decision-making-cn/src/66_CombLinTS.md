# CombLinTS

## 概览

- **优点**：使用特征时具备可扩展性；在实践中优于基于其他框架（如 UCB）的算法。

- **缺点**：易受模型误设影响。

- **适用场景**：需要呈现一个项目列表、且每个项目都会产生各自的部分结果（奖励）时适用；结果为连续型。

## 主要思路

注意到特征信息在实践中很常见，Wen 等（2015）通过对 $\boldsymbol{\theta}$ 假设线性泛化模型，实现跨项目的信息共享，从而获得与 $N$ 无关的更低遗憾界。具体地，假设

$$
\theta_{i} = \boldsymbol{s}_{i,t}^{T}\boldsymbol{\gamma}.
$$

在第 $t$ 轮，**CombLinTS** 从更新后的后验分布 $N(\hat{\boldsymbol{\gamma}}_{t},\hat{\boldsymbol{\Sigma}}_{t})$ 中抽取 $\tilde{\boldsymbol{\gamma}}_{t}$，并令 $\tilde{\theta}_{i}^{t} = \boldsymbol{s}_{i,t}^{T}\tilde{\boldsymbol{\gamma}}_{t}$，其中 $\hat{\boldsymbol{\gamma}}_{t}$ 与 $\hat{\boldsymbol{\Sigma}}_{t}$ 由卡尔曼滤波算法 [1] 更新。注意，当结果分布 $\mathcal{P}$ 为高斯时，由于 **CombLinTS** 假设高斯先验，更新后的后验分布即为 $\boldsymbol{\gamma}$ 的精确后验。

同样需要指出，如有必要可简单修改后验更新步骤以适配不同先验/奖励分布设定。此外，为简化起见，这里仅考虑最基本的规模约束，即动作空间包含所有大小为 $K$ 的子集。因此寻找最优子集 $A_{t}$ 的优化过程等价于选取吸引力因子最高的 $K$ 个项目。当然，欢迎用户修改 **optimization** 函数以满足更复杂的约束。

## 关键步骤

对第 $t = 1,2,\cdots$ 轮：

1.  用高斯先验近似 $P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；

2.  抽样 $\tilde{\boldsymbol{\gamma}} \sim P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；

3.  更新 $\tilde{\boldsymbol{\theta}}$ 为 $\boldsymbol{s}_{i,t}^T \tilde{\boldsymbol{\gamma}}$；

4.  依据 $\tilde{\boldsymbol{\theta}}$ 采取动作 $A_{t}$，使得 $A_t = arg max_{a \in \mathcal{A}} E(R_t(a) \mid \tilde{\boldsymbol{\theta}})$；

5.  收到奖励 $R_{t}$。

\* 符号定义见「结构化老虎机」章节引言或组合半老虎机问题介绍。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Structured_Bandits.Combinatorial_Semi import CombLinTS
```

### 生成环境

此处基于 Adult 数据集模拟一个环境，时域长度 $T$ 设为 $500$。

```python
from causaldm.learners.CPL4.Structured_Bandits.Combinatorial_Semi import _env_realComb as _env
env = _env.CombSemi_env(T = 500, seed = 0)
```

### 指定超参数

- K：每轮推荐的项目数

- L：候选项目总数

- p：特征数（若考虑截距项，p 也包含截距）

- sigma：奖励分布的标准差（注：假设所有项目观测奖励的随机噪声来自同一分布）

- prior_gamma_mu：$\boldsymbol{\gamma}$ 高斯先验的均值

- prior_gamma_cov：$\boldsymbol{\gamma}$ 高斯先验的协方差矩阵

- seed：随机种子

```python
L = env.L
K = 10
p = env.p
sigma = 1
prior_gamma_mu = np.zeros(p)
prior_gamma_cov = np.identity(p)
seed = 0
LinTS_agent = CombLinTS.LinTS_Semi(sigma = sigma, prior_gamma_mu = prior_gamma_mu, 
                                   prior_gamma_cov = prior_gamma_cov,L = L, K = K, 
                                   p = p, seed = seed)
```

### 推荐与交互

首先通过 ` S = env.Phi ` 观测特征信息 $\boldsymbol{S}$（注意：若考虑截距项，S 应包含一列 1）。从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作（一组项目集合） ` A = LinTS_agent.take_action(S) `

2.  从环境获取每个推荐项目的奖励 ` R, _, tot_R = env.get_reward(A, t) `

3.  更新后验分布 ` LinTS_agent.receive_reward(t, A, R, S) `

```python
S = env.Phi
t = 0
A = LinTS_agent.take_action(S)
R, _, tot_R = env.get_reward(A, t)
LinTS_agent.receive_reward(t, A, R, S)
t, A, R, tot_R
```

**解读**：在第 0 步，智能体决定向 10 位潜在客户（480、1895、1700、2219、2807、1593、2784、172、2831、1523）投放广告，随后获得总奖励 $2.36$。

## 参考文献

[1] Wen, Z., Kveton, B., & Ashkan, A. (2015, June). Efficient learning in large-scale combinatorial semi-bandits. In *International Conference on Machine Learning* (pp. 1113-1122). PMLR.
