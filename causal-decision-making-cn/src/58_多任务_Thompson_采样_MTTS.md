# 多任务 Thompson 采样（MTTS）

## 概览

- **优点**：兼具可扩展性与稳健性，同时能够刻画任务间异质性（inter-task heterogeneity）。

- **缺点**：（原文未列出）

- **适用场景**：适用于需要学习大量任务的情形，尤其是新任务定期加入时；结果可为二值或连续；需要静态基线信息。

## 主要思路

**MTTS**[1] 利用基线信息，通过构建贝叶斯分层模型在不同任务之间高效共享信息。具体地，假设

$$
\begin{alignedat}{2}

&\text{(Prior)} \quad

\quad\quad\quad    \boldsymbol{\gamma} &&\sim Q(\boldsymbol{\gamma}), \\

&\text{(Inter-task)} \quad

\;    \boldsymbol{\mu}_j | \boldsymbol{s}_j, \boldsymbol{\gamma} &&\sim g(\boldsymbol{\mu}_j | \boldsymbol{s}_j, \boldsymbol{\gamma})=\boldsymbol{s}_j^{T}\boldsymbol{\gamma} + \boldsymbol{\delta}_{j}, \\

&\text{(Intra-task)} \quad

\;    R_{j,t}(a) = Y_{j,t}(a) &&= \mu_{j,a} + \epsilon_{j,t}, 

      \end{alignedat}
$$

类似地，对于伯努利老虎机，假设

$$
\label{eqn:hierachical_model}

  \begin{alignedat}{2}

&\text{(Prior)} \quad

\quad\quad\quad    \boldsymbol{\gamma} &&\sim Q(\boldsymbol{\gamma}), \\

&\text{(Inter-task)} \quad

\;    \boldsymbol{\mu}_j | \boldsymbol{x}_j, \boldsymbol{\gamma} &&\sim g(\boldsymbol{\mu}_j | \boldsymbol{x}_j, \boldsymbol{\gamma})=\text{Beta}\big(logistic(\boldsymbol{x}_j^T \boldsymbol{\gamma}), \psi \big), \\

&\text{(Intra-task)} \quad

\;    R_{j,t}(a) = Y_{j,t}(a) &&\sim  \text{Bernoulli} \big( \mu_{j, a} \big), 

      \end{alignedat}
$$

其中 $logistic(c) \equiv 1 / (1 + exp^{-1}(c))$，$\psi$ 为已知参数，$\text{Beta}(\mu, \psi)$ 表示均值为 $\mu$、精度为 $\psi$ 的 Beta 分布。仍假设 $\boldsymbol{\gamma}$ 服从正态先验。由于对应后验没有显式形式，故通过 **Pymc3** 更新后验分布。

在 TS 框架下，在任务 $j$ 的第 $t$ 轮，智能体从按上述分层模型更新后的后验分布中抽取一个 $\tilde{\boldsymbol{\mu}}_{j}$，然后拉动使抽样值 $\tilde{\mu}_{j,a}$ 最大的动作 $a$。数学上，

$$
A_{j,t} = argmax_{a \in \mathcal{A}} \hat{E}(R_{j,t}(a)) = argmax_{a \in \mathcal{A}} \tilde\mu_{j,a}.
$$

本质上，**MTTS** 假设平均奖励 $\boldsymbol{\mu}_{j}$ 抽自由未知参数 $\boldsymbol{\gamma}$ 参数化、并以任务特征 $\boldsymbol{s}_{j}$ 为条件的模型 $g$。**MTTS** 并未假设 $\boldsymbol{\mu}_j$ 由其特征通过确定性函数完全决定，而是加入项目特定噪声项以刻画任务间异质性。通过同时建模异质性并借助 $g$ 在任务间共享信息，**MTTS** 能够提供具有信息量的先验分布来引导探索。由于恰当地处理了任务间异质性，MTTS 已被证明在实践中具有更优表现 [1]。

## 关键步骤

对 $(j,t) = (0,0),(0,1),\cdots$：

1.  通过 **Pymc3** 或计算后验分布的显式形式近似元后验 $P(\boldsymbol{\gamma}|\mathcal{H})$；

2.  抽样 $\tilde{\boldsymbol{\gamma}} \sim P(\boldsymbol{\gamma}|\mathcal{H})$；

3.  更新 $P(\boldsymbol{\mu}|\tilde{\boldsymbol{\gamma}},\mathcal{H})$，并抽样 $\tilde{\boldsymbol{\mu}} \sim P(\boldsymbol{\mu}|\tilde{\boldsymbol{\gamma}},\mathcal{H})$；

4.  采取动作 $A_{j,t}$，使得 $A_{j,t} = argmax_{a \in \mathcal{A}} \tilde\mu_{j,a}$；

5.  收到奖励 $R_{j,t}$。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Meta_Bandits import MTTS_Gaussian
```

### 生成环境

此处基于 MovieLens 数据模拟一个环境。

```python
from causaldm.learners.CPL4.Meta_Bandits import _env_realMultiTask as _env
env = _env.MultiTask_Env(seed = 0, Binary = False)
```

### 指定超参数

- `sigma`：奖励分布的标准差

- `order`：若采用顺序安排（即前一个任务完成后才与下一个任务交互）则为 'episodic'；若采用并发安排（即每一步 $t$ 智能体与全部 $N$ 个任务交互）则为 'concurrent'

- `T`：每个任务的总步数

- `theta_prior_mean`：元先验分布的均值

- `theta_prior_cov`：元先验分布的协方差矩阵

- `delta_cov`：$\boldsymbol{\delta}_j$ 的协方差

- `Xs`：所有任务的基线信息，维度为 (N,K,p) 的矩阵

- `approximate_solution`：若为 `True`，采用 [1] 中的算法 2。具体地，order = 'episodic' 时每完成一个任务更新一次元后验分布；order = 'concurrent' 时智能体在每步 $t$ 完成与所有任务的交互后更新一次元后验分布

- `update_freq`：若 `approximate_solution = False`，则每 `update_freq` 步更新一次元后验

- `seed`：随机种子

```python
sigma = 1
order="episodic"
T = 100
theta_prior_mean = np.zeros(env.p)
theta_prior_cov = np.identity(env.p)
delta_cov = np.identity(env.K)
Xs = env.Phi
update_freq = 1
approximate_solution = False
seed = 42

MTTS_Gaussian_agent = MTTS_Gaussian.MTTS_agent(sigma = sigma, order=order,T = T, theta_prior_mean = theta_prior_mean, theta_prior_cov = theta_prior_cov,
                                               delta_cov = delta_cov, Xs = Xs, update_freq = update_freq, approximate_solution = approximate_solution, 
                                               seed = seed)
```

### 推荐与交互

从 i = 0、t = 0 开始，对每个 (i,t) 包含四个步骤：

1.  观测特征信息 ` X, feature_info = env.get_Phi(i, t) `

2.  推荐动作 ` A = MTTS_Gaussian_agent.take_action(i, t) `

3.  从环境获得奖励 ` R = env.get_reward(i, t, A) `

4.  更新各臂平均奖励的后验分布 ` MTTS_Gaussian_agent.receive_reward(i, t, A, R, X) `

```python
i = 0
t = 0
X, feature_info = env.get_Phi(i, t)
A = MTTS_Gaussian_agent.take_action(i, t)
R = env.get_reward(i, t, A)
MTTS_Gaussian_agent.receive_reward(i, t, A, R, X)
i,t,A,R,feature_info
```

**解读**：在与第一位顾客（25 岁、大学生/研究生身份的男性）交互的第 0 步，TS 智能体推荐了惊悚片（臂 3），并收到用户评分 3。

**注**：使用 `MTTS_Gaussian_agent.posterior_u[i]` 获取 $\mu_{i,a}$ 的最新后验均值，使用 `MTTS_Gaussian_agent.posterior_cov_diag[0]` 获取相应的后验协方差。

### 伯努利老虎机演示代码

步骤与上述高斯老虎机类似。注意，在指定期望奖励的先验分布时，此处采用 Beta 分布的「均值–精度」形式，即 Beta($\mu$, $\phi$)，其中 $\mu$ 为每个臂的平均奖励，$\phi$ 为 Beta 分布的精度。默认采用 [1] 中的算法 2 以节省更新元后验的计算时间；若指定 `update_freq`，则每 `update_freq` 轮交互更新一次元后验。

```python
from causaldm.learners.CPL4.Meta_Bandits import MTTS_Binary
env = _env.MultiTask_Env(seed = 0, Binary = True)
theta_prior_mean = np.zeros(env.p)
theta_prior_cov = np.identity(env.p)
phi_beta = 1/4
order="episodic"
T = 100
Xs = env.Phi
update_freq = None
seed = 42

MTTS_Binary_agent = MTTS_Binary.MTTS_agent(T = T, theta_prior_mean = theta_prior_mean, theta_prior_cov = theta_prior_cov,
                                           phi_beta = phi_beta, order = order, Xs = Xs, update_freq = update_freq, 
                                           seed = seed)
i = 0
t = 0
X, feature_info = env.get_Phi(i, t)
A = MTTS_Binary_agent.take_action(i, t)
R = env.get_reward(i, t, A)
MTTS_Binary_agent.receive_reward(i, t, A, R, X)
i,t,A,R,feature_info
```

**解读**：在与第一位顾客（25 岁、大学生/研究生身份的男性）交互的第 0 步，TS 智能体推荐了喜剧片（臂 0），并收到用户评分 1。

**注**：使用 `MTTS_Binary_agent.theta` 获取最新的抽样 $\tilde{\boldsymbol{\gamma}}$；使用 `(MTTS_Binary_agent.posterior_alpha[i], MTTS_Binary_agent.posterior_beta[i])` 获取 $\mu_{i,a}$ 的最新后验 Beta($\alpha$,$\beta$) 分布。

## 参考文献

[1] Wan, R., Ge, L., & Song, R. (2021). Metadata-based multi-task bandits with bayesian hierarchical models. *Advances in Neural Information Processing Systems*, 34, 29655-29668.

[2] Basu, S., Kveton, B., Zaheer, M., & Szepesvári, C. (2021). No regrets for learning the prior in bandits. *Advances in Neural Information Processing Systems*, 34, 28029-28041.
