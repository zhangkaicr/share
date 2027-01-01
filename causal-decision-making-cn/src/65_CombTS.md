# CombTS

## 概览

- **优点**：在实践中通常优于同样不使用特征但基于其他框架（如 UCB）的算法。

- **缺点**：当项目数量很大时不可扩展。

- **适用场景**：需要呈现一个项目列表、且每个项目都会产生各自的部分结果（奖励）时适用；结果为连续型。

## 主要思路

近期研究者开始从贝叶斯视角将 TS 框架适配到组合半老虎机问题。**CombTS** [2] 针对一般的次高斯（sub-Gaussian）结果 $Y_{i,t}(a)$，为每个 $\theta_i$ 假设高斯先验，再用贝叶斯规则更新后验分布。最优动作可由基于各项目平均奖励 $\theta_i$ 估计值的组合优化问题获得，在多数实际应用中可通过相应的组合优化算法高效求解 [1]。

需要指出，后验更新步骤随「每个项目期望潜在奖励的先验分布与奖励分布」的组合而异，代码可按需轻松修改。此外，为简化起见，这里只考虑最基本的规模约束，即动作空间包含所有大小为 $K$ 的子集。因此，寻找最优子集 $A_{t}$ 的优化过程等价于选取吸引力因子最高的 $K$ 个项目。当然，欢迎用户修改 **optimization** 函数以满足更复杂的约束。

## 关键步骤

1.  为每个 $\theta_i$ 指定先验分布，即 Normal(0,1)。

2.  对 t = $0, 1,\cdots, T$：

    - 从 $\boldsymbol{\theta}$ 的后验分布（第 0 轮为先验分布）中抽取 $\tilde{\boldsymbol{\theta}}^{t}$

    - 采取动作 $A_t$，使得 $A_t = arg max_{a \in \mathcal{A}} E(R_t(a) \mid \tilde{\boldsymbol{\theta}}^{t})$，由合适的组合优化算法求解

    - 收到奖励 $R_t$，并相应更新后验分布。

\* 符号定义见「结构化老虎机」章节引言或组合半老虎机问题介绍。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Structured_Bandits.Combinatorial_Semi import CombTS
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

- sigma：奖励分布的标准差（注：假设所有项目观测奖励的随机噪声来自同一分布）

- u_prior_mean：平均奖励 $\boldsymbol{\theta}$ 的高斯先验均值

- u_prior_cov_diag：平均奖励 $\boldsymbol{\theta}$ 的高斯先验协方差矩阵的对角线

- seed：随机种子

```python
L = env.L
K = 10
sigma = 1
u_prior_mean = np.zeros(L)
u_prior_cov_diag = np.ones(L)
seed = 0
TS_agent = CombTS.TS_Semi(L = L, K = K, sigma = sigma, u_prior_mean = u_prior_mean,
                          u_prior_cov_diag = u_prior_cov_diag, seed = seed)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含四个步骤：

1.  推荐动作（一组项目集合） ` A = TS_agent.take_action() `

2.  从环境获取每个推荐项目的奖励 ` R, _, tot_R = env.get_reward(A, t) `

3.  更新后验分布 ` TS_agent.receive_reward(t, A, R) `

```python
t = 0
A = TS_agent.take_action()
R, _, tot_R = env.get_reward(A, t)
TS_agent.receive_reward(t, A, R)
t, A, R, tot_R
```

**解读**：在第 0 步，智能体决定向 10 位潜在客户（1054、2060、943、494、1488、1351、1816、898、1587、1114）投放广告，随后获得总奖励 $28.06$。

## 参考文献

[1] Chen, W., Wang, Y., & Yuan, Y. (2013, February). Combinatorial multi-armed bandit: General framework and applications. In *International conference on machine learning* (pp. 151-159). PMLR.

[2] Perrault, P., Boursier, E., Valko, M., & Perchet, V. (2020). Statistical efficiency of thompson sampling for combinatorial semi-bandits. *Advances in Neural Information Processing Systems*, 33, 5429-5440.
