# MTSS_MNL

## 概览

- **优点**：兼具可扩展性与稳健性，同时能够刻画项目间异质性（inter-item heterogeneity）。

- **缺点**：（原文未列出）

- **适用场景**：需要呈现一个项目列表，每个项目对应价格或收入，每次交互仅有一个被选中时适用；用户的二值响应包括点击/不点击、购买/不购买。

## 主要思路

MTSS_MNL 是通用 Thompson 采样（TS）框架 MTSS [1] 在动态品类优化问题上的一个实例。

**MTSS 回顾：** MTSS[1] 是为大规模结构化老虎机问题 [2] 设计的元学习框架。它主要是一种基于 TS 的算法，在最小化累积遗憾的同时学习信息共享结构。通过将 TS 框架适配到特定问题的贝叶斯分层模型，MTSS 既能借助特征实现项目间的信息共享，又能刻画项目间异质性。具体地，它假设项目特定参数 $\theta_i$ 抽自分布 $g(\theta_i|\boldsymbol{s}_i, \boldsymbol{\gamma})$，而非由 $\boldsymbol{s}_i$ 通过确定性函数完全决定。这里 $g$ 是由**未知**向量 $\boldsymbol{\gamma}$ 参数化的模型。以下是 MTSS 所考虑的通用基于特征的分层模型：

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

**MTSS_MNL 回顾：** 本教程以周期式提供安排为例，采用如下 Beta-Geometric logistic 模型刻画 $\theta_i$ 与 $\boldsymbol{s}_i$ 的关系：

$$
\label{eqn1}

    \begin{split}

     \theta_i &\sim Beta \big(\frac{logistic(\boldsymbol{s}_i^T \boldsymbol{\gamma})+ 1}{2}, \phi \big) , \forall i \in [N],\\

    Y_{i}^l(a) &\sim Geometric(\theta_i), \forall i \in a,\\

    R^l(a) &= \sum_{i\in a}Y_{i}^l(a)\eta_{i},

    \end{split}
$$

先验 $Q(\boldsymbol{\gamma})$ 可选为多种合适分布，例如 $\boldsymbol{\gamma} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\gamma}}, {\boldsymbol{\Sigma}}_{\boldsymbol{\gamma}})$，其参数已知。为更新 $\boldsymbol{\gamma}$ 的后验，使用 **Pymc3** 包 [4]。给定 $\boldsymbol{\gamma}$ 时，$\boldsymbol{\theta}$ 的后验具有 Beta-Geometric 共轭关系，因而可显式且高效地更新。最后，对每个周期 $l$，通过线性规划选择 $A^{l}$：

$$
A^{l} = argmax_{a \in \mathcal{A}} \frac{\sum_{i\in a}\eta_{i}v_{i}}{1+\sum_{j\in a} v_{j}}.
$$

需要指出，后验更新步骤随 $Q(\boldsymbol{\gamma})$ 与奖励分布的组合而异，相应代码可按需轻松修改。

## 算法细节

在每个周期 $l$，给定此前各轮反馈 $\mathcal{H}^{l}$，包含后验采样与组合优化两大步骤。后验采样步骤分解为四步：1. 用 **Pymc3** 近似 $\boldsymbol{\gamma}$ 的后验分布 $P(\boldsymbol{\gamma}|\mathcal{H}^{l})$；2. 从 $P(\boldsymbol{\gamma}|\mathcal{H}^{l})$ 抽取 $\tilde{\boldsymbol{\gamma}}$；3. 在给定 $\tilde{\boldsymbol{\gamma}}$ 下更新 $\boldsymbol{\theta}$ 的后验分布 $P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}^{l})$，在 Beta-Geometric logistic 模型假设下该后验有显式形式；4. 从 $P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}^{l})$ 抽取 $\tilde{\boldsymbol{\theta}}$。随后计算 $\tilde{v}_{i} = \frac{1}{\tilde{\theta}_{i}}-1$，再通过线性规划贪心选出动作 $A^{l}$。注意 $\tilde{\boldsymbol{\gamma}}$ 可批量抽样，以进一步提升在线部署的计算效率。

## 关键步骤

对周期 $l = 1,2,\cdots$：

1.  用 **Pymc3** 近似 $P(\boldsymbol{\gamma}|\mathcal{H}^{l})$；

2.  抽样 $\tilde{\boldsymbol{\gamma}} \sim P(\boldsymbol{\gamma}|\mathcal{H}^{l})$；

3.  更新 $P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}^{l})$

4.  抽样 $\tilde{\boldsymbol{\theta}} \sim P(\boldsymbol{\theta}|\tilde{\boldsymbol{\gamma}},\mathcal{H}^{l})$；

5.  计算效用 $\tilde{v}_{i} = \frac{1}{\tilde{\theta}_{i}}-1$；

6.  依据 $\{\tilde{v}_{i}\}_{i=1}^{N}$ 采取动作 $A^{l}$，使得 $A^{l} = arg max_{a \in \mathcal{A}} E(R_t(a) \mid\tilde{\boldsymbol{v}})=argmax_{a \in \mathcal{A}} \frac{\sum_{i\in a}\eta_{i}\tilde{v}_{i}}{1+\sum_{j\in a} \tilde{v}_{j}}$；

7.  持续提供 $A^{l}$ 直到出现「不购买」；

8.  收到奖励 $R^{l}$。

\* 符号定义见「结构化老虎机」章节引言或多项 Logit 老虎机问题介绍。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Structured_Bandits.MNL import MTSS_MNL
```

### 生成环境

此处基于 MovieLens 数据集模拟一个环境。

```python
from causaldm.learners.CPL4.Structured_Bandits.MNL import _env_realMNL as _env
env = _env.MNL_env(seed = 0)
```

### 指定超参数

- K：每轮推荐的项目数

- L：候选项目总数

- Xs：特征信息 $\boldsymbol{S}$（注意：若考虑截距项，$\boldsymbol{S}$ 应包含一列 1）

- phi_beta：Beta 分布的精度（即 $\phi$）

- gamma_prior_mean：$\boldsymbol{\gamma}$ 先验分布的均值

- gamma_prior_cov：$\boldsymbol{\gamma}$ 先验分布的协方差矩阵

- r：项目收入

- same_reward：各项目收入是否相同

- n_init：决定 pymc3 更新 $\boldsymbol{\gamma}$ 后验时抽取的样本数

- update_freq：更新 $\boldsymbol{\gamma}$ 后验分布的频率（即每 update_freq 步更新一次）

- clip：是否将 $\boldsymbol{\theta}$ 截断在 $.5$ 与 $.999$ 之间

- seed：随机种子

```python
L = env.L
K = 5
Xs = env.Phi
phi_beta = .002
gamma_prior_mean = np.ones(env.p)
gamma_prior_cov = np.identity(env.p)
r = env.r
same_reward = False
n_init = 1000
update_freq = 100
clip = True
seed = 0

MTSS_agent = MTSS_MNL.MTSS_MNL(L = L, K = K, Xs = Xs, phi_beta = phi_beta, gamma_prior_mean = gamma_prior_mean, 
                                gamma_prior_cov = gamma_prior_cov, r = r, same_reward = same_reward, 
                                n_init = n_init, update_freq=update_freq, clip = clip, seed = seed)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作（一组项目集合） ` A = MTSS_agent.take_action() `

2.  从环境获得被点击项目及相应收入 ` c, _, R = env.get_reward(A) `

3.  更新后验分布 ` MTSS_agent.receive_reward(A,c,R) `

```python
t = 0
A = MTSS_agent.take_action()
c, _, R= env.get_reward(A)
MTSS_agent.receive_reward(A, c, R)
A, c, R
```

**解读**：在第 0 步，智能体向顾客推荐了五部电影，编号为 20、275、421、448 与 836。顾客最终点击了电影 275，智能体获得收入 .95。

## 参考文献

[1] Wan, R., Ge, L., & Song, R. (2022). Towards Scalable and Robust Structured Bandits: A Meta-Learning Framework. *arXiv preprint arXiv:2202.13227*.

[2] Agrawal, S., Avadhanula, V., Goyal, V., & Zeevi, A. (2017, June). Thompson sampling for the mnl-bandit. In *Conference on Learning Theory* (pp. 76-78). PMLR.

[3] Oh, M. H., & Iyengar, G. (2019). Thompson sampling for multinomial logit contextual bandits. *Advances in Neural Information Processing Systems*, 32.

[4] Salvatier J., Wiecki T.V., Fonnesbeck C. (2016) Probabilistic programming in Python using PyMC3. *PeerJ Computer Science* 2:e55 DOI: 10.7717/peerj-cs.55.
