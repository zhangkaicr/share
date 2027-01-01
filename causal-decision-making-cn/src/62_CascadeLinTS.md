# CascadeLinTS

## 概览

- **优点**：使用特征时具备可扩展性；在实践中优于基于其他框架（如 UCB）的算法。

- **缺点**：易受模型误设影响。

- **适用场景**：需要呈现项目的有序列表、且每次交互仅有一个被选中时适用；结果为二值。

## 主要思路

源于现实应用通常存在大量候选项目这一观察，Zong 等（2016）提出利用广泛可得的特征信息来提升学习效率。借助每个项目 $i$ 的特征信息，**CascadeLinTS** [1] 通过如下假设刻画 $\theta_{i}=E[W_t(i)]$：

$$
\theta_{i} = logistic(\boldsymbol{s}_{i,t}^T \boldsymbol{\gamma}),
$$

类似于广义线性老虎机下的 Thompson 采样算法 [2]，我们用拉普拉斯近似来逼近 $\boldsymbol{\gamma}$ 的后验分布。具体地，将 $\boldsymbol{\gamma}$ 的后验近似为：

$$
\begin{split}

    \tilde{\boldsymbol{\gamma}}^{t} &\sim \mathcal{N}\Big(\hat{\boldsymbol{\gamma}}_{t}, \alpha^2 \boldsymbol{H}_{t}^{-1}\Big),\\

    \boldsymbol{H}_{t} &= \sum_{t}\mu'(\boldsymbol{S}_{t}^{T}\hat{\boldsymbol{\gamma}}^{t})\boldsymbol{S}_{t}\boldsymbol{S}_{t}^{T},

    \end{split}
$$

## 关键步骤

对第 $t = 1,2,\cdots$ 轮：

1.  用拉普拉斯近似 $P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；

2.  抽样 $\tilde{\boldsymbol{\gamma}} \sim P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；

3.  更新 $\tilde{\boldsymbol{\theta}}$ 为 $logistic(\boldsymbol{s}_{i,t}^T \tilde{\boldsymbol{\gamma}})$；

4.  依据 $\tilde{\boldsymbol{\theta}}$ 采取动作 $A_{t}$，使得 $A_t = arg max_{a \in \mathcal{A}} E(R_t(a) \mid \tilde{\boldsymbol{\theta}})$；

5.  收到奖励 $R_{t}$。

\* 符号定义见「结构化老虎机」章节引言或级联老虎机问题介绍。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Structured_Bandits.Cascade import CascadeLinTS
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

- p：特征数（若考虑截距项，p 也包含截距）

- alpha：探索程度（默认 = 1）

- retrain_freq：训练广义线性模型的频率（即每 retrain_freq 步更新一次）

- seed：随机种子

```python
K = env.K
L = env.L
p = env.p
alpha = 1
retrain_freq = 1
seed = 0
LinTS_agent = CascadeLinTS.CascadeLinTS(K = K, L = L, p = p, alpha = alpha, 
                                        retrain_freq = retrain_freq, seed = seed)
```

### 推荐与交互

首先通过 ` S = env.Phi ` 观测特征信息 $\boldsymbol{S}$（注意：若考虑截距项，S 应包含一列 1）。从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作（一个有序餐厅集合） ` A = LinTS_agent.take_action(S) `

2.  从环境获得奖励（即 $W$、$E$ 与 $R$） ` W,E,R = env.get_reward(A) `

3.  更新后验分布 ` LinTS_agent.receive_reward(A,W,E,t,S) `

```python
t = 0
S = env.Phi
A = LinTS_agent.take_action(S)
W,E,R = env.get_reward(A)
LinTS_agent.receive_reward(A,W,E,t,S)
A, W, E, R
```

**解读**：在第 0 步，智能体决定展示三家餐厅：第一是餐厅 1301，第二是餐厅 2087，第三是餐厅 1123。遗憾的是，顾客对推荐餐厅均未表现出兴趣，因此智能体在第 $0$ 轮获得零奖励。

## 参考文献

[1] Zong, S., Ni, H., Sung, K., Ke, N. R., Wen, Z., & Kveton, B. (2016). Cascading bandits for large-scale recommendation problems. *arXiv preprint arXiv:1603.05359*.

[2] Kveton, B., Zaheer, M., Szepesvari, C., Li, L., Ghavamzadeh, M., & Boutilier, C. (2020, June). Randomized exploration in generalized linear bandits. In *International Conference on Artificial Intelligence and Statistics* (pp. 2066-2076). PMLR.
