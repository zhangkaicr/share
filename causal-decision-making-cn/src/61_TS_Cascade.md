# TS_Cascade

## 概览

- **优点**：在实践中通常优于同样不使用特征但基于其他框架（如 UCB）的算法。

- **缺点**：当项目数量很大时不可扩展。

- **适用场景**：需要呈现项目的有序列表、且每次交互仅有一个被选中时适用；结果为二值。

## 主要思路

近来，[1] 从贝叶斯视角出发，将 TS 算法适配到级联老虎机，以处理探索–利用权衡。具体地，注意到潜在观测 $W(a)$ 服从伯努利分布，**TS_Cascade** 直接改造标准 TS 算法：假设 $\theta_{i}=E[W_t(i)]$ 的先验分布为 Beta 分布，并相应采用 Beta-Bernoulli 共轭更新。在第 $t$ 轮更新 $\theta_{i}$ 的后验分布后，选取估计吸引力因子最高的前 $K$ 个项目。需要指出，后验更新步骤随「期望潜在奖励的先验分布与奖励分布」的组合而异，代码可按需轻松修改为不同的先验/奖励分布设定。

## 关键步骤

1.  为每个 $\theta_i$ 指定先验分布，即 Beta(1,1)。

2.  对 t = $0, 1,\cdots, T$：

    - 从 $\boldsymbol{\theta}$ 的后验分布（第 0 轮为先验分布）中抽取 $\tilde{\boldsymbol{\theta}}^{t}$

    - 选取使 $\tilde{\theta}_{a}$ 最大的前 $K$ 个项目，即 $A_t = arg max_{a \in \mathcal{A}} E(R_t(a) \mid \tilde{\boldsymbol{\theta}}^{t})$

    - 收到奖励 $R_t$，并相应更新后验分布。

\* 符号定义见「结构化老虎机」章节引言或级联老虎机问题介绍。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Structured_Bandits.Cascade import TS_Cascade
```

### 生成环境

此处基于 Yelp 数据集模拟一个环境，每轮推荐的项目数 $K$ 设为 $3$。

```python
from causaldm.learners.CPL4.Structured_Bandits.Cascade import _env_realCascade as _env
env = _env.Cascading_env(K = 3, seed = 0)
```

### 指定超参数

- K：每轮推荐的项目数

- L：候选项目总数

- u_prior_alpha：先验 Beta 分布的 Alpha 参数

- u_prior_beta：先验 Beta 分布的 Beta 参数

- seed：随机种子

```python
K = env.K
L = env.L
u_prior_alpha = np.ones(L)
u_prior_beta = np.ones(L)
seed = 0

TS_agent = TS_Cascade.TS_Cascade(K = K, L = L, u_prior_alpha = u_prior_alpha, 
                                 u_prior_beta = u_prior_beta, seed = seed)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作（一个有序餐厅集合） ` A = TS_agent.take_action(X) `

2.  从环境获得奖励（即 $W$、$E$ 与 $R$） ` W,E,R = env.get_reward(A) `

3.  更新后验分布 ` TS_agent.receive_reward(A,W,E,t) `

```python
t = 0
A = TS_agent.take_action()
W, E, R = env.get_reward(A)
TS_agent.receive_reward(A, W, E, t)
A, W, E, R
```

**解读**：在第 0 步，智能体决定展示三家餐厅：第一是餐厅 507，第二是餐厅 2690，第三是餐厅 2006。遗憾的是，顾客对推荐餐厅均未表现出兴趣，因此智能体在第 $0$ 轮获得零奖励。

## 参考文献

[1] Cheung, W. C., Tan, V., & Zhong, Z. (2019, April). A Thompson sampling algorithm for cascading bandits. In *The 22nd International Conference on Artificial Intelligence and Statistics* (pp. 438-447). PMLR.
