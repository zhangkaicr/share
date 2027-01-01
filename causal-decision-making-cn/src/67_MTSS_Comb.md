# MTSS_Comb

## 概览

- **优点**：兼具可扩展性与稳健性，同时能够刻画项目间异质性（inter-item heterogeneity）。

- **缺点**：（原文未列出）

- **适用场景**：需要呈现一个项目列表、且每个项目都会产生各自的部分结果（奖励）时适用；结果为连续型；需要静态特征信息。

## 主要思路

MTSS_Comb 是通用 Thompson 采样（TS）框架 MTSS [1] 在在线组合优化问题上的一个实例。

**MTSS 回顾：** MTSS[1] 是为大规模结构化老虎机问题 [2] 设计的元学习框架。它主要是一种基于 TS 的算法，在最小化累积遗憾的同时学习信息共享结构。通过将 TS 框架适配到特定问题的贝叶斯分层模型，MTSS 既能借助特征实现项目间的信息共享，又能刻画项目间异质性。具体地，它假设项目特定参数 $\theta_i = E[Y_{t}(i)]$ 抽自分布 $g(\theta_i|\boldsymbol{s}_i, \boldsymbol{\gamma})$，而非由 $\boldsymbol{s}_i$ 通过确定性函数完全决定。这里 $g$ 是由**未知**向量 $\boldsymbol{\gamma}$ 参数化的模型。以下是 MTSS 所考虑的通用基于特征的分层模型：

$$
\label{eqn:general_hierachical}

  \begin{alignedat}{2}

&\text{(Prior)} \quad

\quad\quad\quad\quad\quad\quad\quad\quad\quad

\boldsymbol{\gamma} &&\sim Q(\boldsymbol{\gamma}),\\

&\text{(Generalization function)} \;

\;    \theta_i| \boldsymbol{s}_i, \boldsymbol{\gamma}  &&\sim g(\theta_i|\boldsymbol{s}_i, \boldsymbol{\gamma}), \forall i \in [N],\\ 

&\text{(Observations)} \quad\quad\quad\quad\quad\quad\;

\;    \boldsymbol{Y}_t(a) &&\sim f(\boldsymbol{Y}_t(a)|\boldsymbol{\theta}),\\

&\text{(Reward)} \quad\quad\quad\quad\quad\quad\quad\quad\;

\;   R_t(a) &&= f_r(\boldsymbol{Y}_t(a) ; \boldsymbol{\eta}), 

      \end{alignedat}
$$

其中 $Q(\boldsymbol{\gamma})$ 是 $\boldsymbol{\gamma}$ 的先验分布。总体上，MTTS 是一个**通用**框架，涵盖大量实际问题，对大规模系统**可扩展**，并且对泛化模型的设定**稳健**。

**MTSS_Comb 回顾：** 本教程以高斯结果 $Y_{i, t}$ 的组合半老虎机为例，采用线性混合模型（LMM）作为泛化模型来共享信息。具体地，完整模型如下：

$$
\label{eqn:LMM}

    \begin{split}

     \theta_i &\sim \mathcal{N}(\boldsymbol{s}_i^T \boldsymbol{\gamma}, \sigma_1^2), \forall i \in [N],\\

    Y_{i, t}(a) &\sim \mathcal{N}(\theta_i, \sigma_2^2), \forall i \in a,\\

    R_t(a) &= \sum_{i \in a} Y_{i,t}(a), 

    \end{split}
$$

通常假定 $\sigma_1$ 与 $\sigma_2$ 已知。取先验 $\boldsymbol{\gamma} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\gamma}}, {\boldsymbol{\Sigma}}_{\boldsymbol{\gamma}})$，其参数已知。值得注意的是，视应用不同，许多其他结果分布（如伯努利）与模型假设（如高斯过程）也可类似表述，用户可直接修改后验更新代码以适配不同模型假设。此外，为简化起见，这里仅考虑最基本的规模约束，即动作空间包含所有大小为 $K$ 的子集；因此寻找最优子集 $A_{t}$ 等价于选取吸引力因子最高的 $K$ 个项目。当然，欢迎用户修改 **optimization** 函数以满足更复杂的约束。

## 算法细节

在 LMM 假设下，依据贝叶斯定理可显式推出各后验分布。在第 $t$ 轮，给定此前各轮反馈 $\mathcal{H}_{t}$，包含后验采样与组合优化两大步骤。其中后验采样步骤分解为四步：1. 更新 $\boldsymbol{\gamma}$ 的后验分布 $P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；2. 从 $P(\boldsymbol{\gamma}|\mathcal{H}_{t})$ 抽取 $\tilde{\boldsymbol{\gamma}}$；3. 在给定 $\tilde{\boldsymbol{\gamma}}$ 下更新 $\boldsymbol{\theta}$ 的后验分布 $P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}_{t})$；4. 从 $P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}_{t})$ 抽取 $\tilde{\boldsymbol{\theta}}$。随后贪心选取动作 $A_t = arg max_{a \in \mathcal{A}} E(R_t(a) \mid \tilde{\boldsymbol{\theta}})$。在简单规模约束下，$A_{t}$ 即 $\tilde{\theta}_{i}$ 最高的 $K$ 个项目列表。注意，$\tilde{\boldsymbol{\gamma}}$ 可以批量抽样，以进一步提升在线部署的计算效率。

## 关键步骤

对第 $t = 1,2,\cdots$ 轮：

1.  更新 $P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；

2.  抽样 $\tilde{\boldsymbol{\gamma}} \sim P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；

3.  更新 $P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}_{t})$；

4.  抽样 $\tilde{\boldsymbol{\theta}} \sim P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}_{t})$；

5.  依据 $\tilde{\boldsymbol{\theta}}$ 采取动作 $A_{t}$，使得 $A_t = arg max_{a \in \mathcal{A}} E(R_t(a) \mid \tilde{\boldsymbol{\theta}})$；

6.  收到奖励 $R_{t}$。

\* 符号定义见「结构化老虎机」章节引言或组合半老虎机问题介绍。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Structured_Bandits.Combinatorial_Semi import MTSS_Comb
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

- sigma_1：$\sigma_1$

- sigma_2：$\sigma_2$

- prior_gamma_mean：$\boldsymbol{\gamma}$ 高斯先验的均值

- prior_gamma_cov：$\boldsymbol{\gamma}$ 高斯先验的协方差矩阵

- Xs：特征信息 $\boldsymbol{S}$（注意：若考虑截距项，$\boldsymbol{S}$ 应包含一列 1）

- update_freq：更新 $\boldsymbol{\gamma}$ 后验分布的频率（即每 update_freq 步更新一次）

- seed：随机种子

```python
sigma_1 = 1
sigma_2 = 1
L = env.L
T = 100
K = 10
p = env.p
gamma_prior_mean = np.zeros(env.p)
gamma_prior_cov = np.identity(env.p)
Xs = env.Phi
update_freq = 1
seed = 0
MTSS_agent = MTSS_Comb.MTSS_Semi(sigma_1 = sigma_1, sigma_2 = sigma_2, L=L, T = T, K = K,
                                 gamma_prior_mean = gamma_prior_mean, gamma_prior_cov = gamma_prior_cov,
                                 Xs = Xs, update_freq = update_freq, seed = seed)
```

### 推荐与交互

首先通过 ` S = env.Phi ` 观测特征信息 $\boldsymbol{S}$（注意：若考虑截距项，S 应包含一列 1）。从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作（一组项目集合） ` A = MTSS_agent.take_action(S) `

2.  从环境获取每个推荐项目的奖励 ` R, _, tot_R = env.get_reward(A, t) `

3.  更新后验分布 ` MTSS_agent.receive_reward(t, A, R, S) `

```python
S = env.Phi
t = 0
A = MTSS_agent.take_action(S)
R, _, tot_R = env.get_reward(A, t)
MTSS_agent.receive_reward(t, A, R, S)
t, A, R, tot_R
```

**解读**：在第 0 步，智能体决定向 10 位潜在客户（686、2132、1114、689、1523、1645、1733、2671、1611、2099）投放广告，随后获得总奖励 $20.46$。

## 参考文献

[1] Wan, R., Ge, L., & Song, R. (2022). Towards Scalable and Robust Structured Bandits: A Meta-Learning Framework. *arXiv preprint arXiv:2202.13227*.

[2] Van Parys, B., & Golrezaei, N. (2020). Optimal learning for structured bandits. *Available at SSRN 3651397*.
