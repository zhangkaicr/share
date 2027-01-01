# MTSS_Cascade

## 概览

- **优点**：兼具可扩展性与稳健性，同时能够刻画项目间异质性（inter-item heterogeneity）。

- **缺点**：（原文未列出）

- **适用场景**：需要呈现项目的有序列表、且每次交互仅有一个被选中时适用；结果为二值；需要静态特征信息。

## 主要思路

MTSS_Cascade 是通用 Thompson 采样（TS）框架 MTSS [1] 在在线学习排序问题上的一个实例。

**MTSS 回顾：** MTSS[1] 是为大规模结构化老虎机问题 [2] 设计的元学习框架。它主要是一种基于 TS 的算法，在最小化累积遗憾的同时学习信息共享结构。通过将 TS 框架适配到特定问题的贝叶斯分层模型，MTSS 既能借助特征实现项目间的信息共享，又能刻画项目间异质性。具体地，它假设项目特定参数 $\theta_i = E[W_t(i)]$ 抽自分布 $g(\theta_i|\boldsymbol{s}_i, \boldsymbol{\gamma})$，而非由 $\boldsymbol{s}_i$ 通过确定性函数完全决定。这里 $g$ 是由**未知**向量 $\boldsymbol{\gamma}$ 参数化的模型。以下是 MTSS 所考虑的通用基于特征的分层模型：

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

**MTSS_Cascade 回顾：** 为借助特征刻画项目之间的关系，$g$ 的一个常见选择是 Beta-Bernoulli logistic 模型 [1,2]，即 $\theta_i {\sim} Beta(logistic(\boldsymbol{s}_i^T \boldsymbol{\gamma}), \phi)$，其中 $\phi$ 为已知参数。我们采用 Beta 分布的「均值–精度」参数化，以 $logistic(\boldsymbol{s}_i^T \boldsymbol{\gamma})$ 为均值、$\phi$ 为精度参数。具体地，完整模型如下：

$$
\label{eqn:model_cascading}

    \begin{split}

    \theta_i & \sim Beta(logistic(\boldsymbol{s}_i^T \boldsymbol{\gamma}), \phi), \forall i \in [N]\\

    W_{k, t}(a) &\sim Bernoulli(\theta_{a^k}), \forall k \in [K], \\

    Y_{k,t}(a) &= W_{k,t}(a) E_{k,t}(a), \forall k \in [K],\\

    E_{k,t}(a) &= \{1-Y_{k-1,t}(a)\} E_{k-1,t}(a), \forall k \in [K],\\

    R_t(a) &= \sum_{k \in [K]} Y_{k,t}(a), 

    \end{split}
$$

先验 $Q(\boldsymbol{\gamma})$ 可选为多种合适分布，例如我们取 $\boldsymbol{\gamma} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\gamma}}, {\boldsymbol{\Sigma}}_{\boldsymbol{\gamma}})$，其参数已知。为更新 $\boldsymbol{\gamma}$ 的后验，使用 **Pymc3** 包 [3]。在给定 $\boldsymbol{\gamma}$ 时，$\boldsymbol{\theta}$ 的后验具有 Beta-Geometric 共轭关系，因而可显式且高效地更新。最后，每一轮选取估计吸引力因子最高的前 $K$ 个项目。需要指出，后验更新步骤随 $Q(\boldsymbol{\gamma})$ 与奖励分布的组合而异，相应代码可按需轻松修改。

## 算法细节

在第 $t$ 轮，给定此前各轮反馈 $\mathcal{H}_{t}$，包含后验采样与组合优化两大步骤。其中后验采样步骤分解为四步：1. 用 **Pymc3** 近似 $\boldsymbol{\gamma}$ 的后验分布 $P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；2. 从 $P(\boldsymbol{\gamma}|\mathcal{H}_{t})$ 抽取 $\tilde{\boldsymbol{\gamma}}$；3. 在给定 $\tilde{\boldsymbol{\gamma}}$ 下更新 $\boldsymbol{\theta}$ 的后验分布 $P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}_{t})$，在 Beta-Bernoulli logistic 模型假设下该后验有显式形式；4. 从 $P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}_{t})$ 抽取 $\tilde{\boldsymbol{\theta}}$。随后贪心选取动作 $A_t = arg max_{a \in \mathcal{A}} E(R_t(a) \mid \tilde{\boldsymbol{\theta}})$，即展示 $\tilde{\theta}_{i}$ 最高的前 $K$ 个项目。注意，$\tilde{\boldsymbol{\gamma}}$ 可以批量抽样，以进一步提升在线部署的计算效率。

## 关键步骤

对第 $t = 1,2,\cdots$ 轮：

1.  用 **Pymc3** 近似 $P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；

2.  抽样 $\tilde{\boldsymbol{\gamma}} \sim P(\boldsymbol{\gamma}|\mathcal{H}_{t})$；

3.  更新 $P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}_{t})$；

4.  抽样 $\tilde{\boldsymbol{\theta}} \sim P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}_{t})$；

5.  依据 $\tilde{\boldsymbol{\theta}}$ 采取动作 $A_{t}$，使得 $A_t = arg max_{a \in \mathcal{A}} E(R_t(a) \mid \tilde{\boldsymbol{\theta}})$；

6.  收到奖励 $R_{t}$。

\* 符号定义见「结构化老虎机」章节引言或级联老虎机问题介绍。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Structured_Bandits.Cascade import MTSS_Cascade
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

- phi_beta：Beta 分布的精度（即 $\phi$）

- Xs：特征信息 $\boldsymbol{S}$（注意：若考虑截距项，$\boldsymbol{S}$ 应包含一列 1）

- gamma_prior_mean：$\boldsymbol{\gamma}$ 先验分布的均值

- gamma_prior_cov：$\boldsymbol{\gamma}$ 先验分布的协方差矩阵

- n_init：决定 pymc3 更新后验时抽取的样本数

- update_freq：更新 $\boldsymbol{\gamma}$ 后验分布的频率（即每 update_freq 步更新一次）

- seed：随机种子

```python
phi_beta = 1/4
K = env.K
S = env.Phi
gamma_prior_mean = np.zeros(env.p)
gamma_prior_cov = np.identity(env.p)
update_freq = 10
n_init = 1000
seed = 0
MTSS_agent = MTSS_Cascade.MTSS_Cascade(phi_beta = phi_beta, K = K, Xs = S, 
                                       gamma_prior_mean = gamma_prior_mean, gamma_prior_cov = gamma_prior_cov,
                                       update_freq = update_freq, n_init = n_init, seed = seed)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含四个步骤：

1.  推荐动作（一个有序餐厅集合） ` A = MTSS_agent.take_action(S) `

2.  从环境获得奖励（即 $W$、$E$ 与 $R$） ` W,E,R = env.get_reward(A) `

3.  更新后验分布 ` MTSS_agent.receive_reward(A,W,E,t,S) `

```python
t = 0
A = MTSS_agent.take_action(S)
W, E, R = env.get_reward(A)
MTSS_agent.receive_reward(A, W, E, t, S)
A, W, E, R
```

**解读**：在第 0 步，智能体决定展示三家餐厅：第一是餐厅 2189，第二是餐厅 1610，第三是餐厅 1206。遗憾的是，顾客对推荐餐厅均未表现出兴趣，因此智能体在第 $0$ 轮获得零奖励。

## 参考文献

[1] Wan, R., Ge, L., & Song, R. (2022). Towards Scalable and Robust Structured Bandits: A Meta-Learning Framework. *arXiv preprint arXiv:2202.13227*.

[2] Forcina, A. and Franconi, L. Regression analysis with the beta-binomial distribution. *Rivista di Statistica Applicata*, 21(1), 1988.

[3] Salvatier J., Wiecki T.V., Fonnesbeck C. (2016) Probabilistic programming in Python using PyMC3. *PeerJ Computer Science* 2:e55 DOI: 10.7717/peerj-cs.55.
