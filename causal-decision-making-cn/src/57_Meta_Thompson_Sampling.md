# Meta Thompson Sampling

## 概览

- **优点**：当各任务实例从同一个未知的实例先验中抽样（即任务彼此相似）时，它能高效学习平均潜在奖励的先验分布，从而获得与已知先验的 TS 算法相当的遗憾界。

- **缺点**：当存在大量不同任务时，算法不可扩展且效率低下。

- **适用场景**：存在多个**相似**的多臂老虎机任务、且各任务动作空间相同时适用；奖励空间可为二值或连续。

## 主要思路

**Meta-TS**[1] 假设每个任务 $j$ 的平均潜在奖励 $\mu_{j,a} = E(R_{j,t}(a))$ 独立同分布地抽自某个由 $\boldsymbol{\gamma}$ 参数化的分布。具体地，假设

$$
\begin{alignedat}{2}

&\text{(meta-Prior)} \quad

\quad\quad\quad    \boldsymbol{\gamma} &&\sim Q(\boldsymbol{\gamma}), \\

&\text{(Prior)} \quad

\; \quad\quad\quad\quad   \boldsymbol{\mu}_j | \boldsymbol{\gamma} &&\sim g(\boldsymbol{\mu}_j | \boldsymbol{\gamma})\\

&\text{(Reward)} \quad

\;    R_{j,t}(a) = Y_{j,t}(a) &&\sim f(Y_{j,t}(a)|\mu_{j,a}).

      \end{alignedat}
$$

为学习 $\boldsymbol{\mu}_{j}$ 的先验分布，它引入带元先验分布 $Q(\boldsymbol{\gamma})$ 的元参数 $\boldsymbol{\gamma}$。**Meta-TS** 通过维护 $\boldsymbol{\gamma}$ 的元后验分布，高效利用来自不同任务的信息学习先验分布，并以此引导每个任务的探索。理论上已证明，它具有与已知 $\mu_{j,a}$ 先验分布的 Thompson 采样方法相当的遗憾界。

考虑高斯老虎机，假设

$$
\begin{alignedat}{2}

&\text{(meta-Prior)} \quad

\quad\quad\quad    \boldsymbol{\gamma} &&\sim Q(\boldsymbol{\gamma}), \\

&\text{(Prior)} \quad

\;  \quad\quad\quad\quad \boldsymbol{\mu}_j |\boldsymbol{\gamma} &&\sim g(\boldsymbol{\mu}_j |\boldsymbol{\gamma})=\boldsymbol{\gamma}+ \boldsymbol{\delta}_{j}, \\

&\text{(Reward)} \quad

\;    R_{j,t}(a) = Y_{j,t}(a) &&= \mu_{j,a} + \epsilon_{j,t}, 

      \end{alignedat}
$$

类似地，考虑伯努利老虎机，假设

$$
\begin{alignedat}{2}

&\text{(meta-Prior)} \quad

\quad\quad\quad    \boldsymbol{\gamma} &&\sim Q(\boldsymbol{\gamma}), \\

&\text{(Prior)} \quad

\;  \quad\quad\quad\quad \boldsymbol{\mu}_j |\boldsymbol{\gamma} &&\sim Beta(\boldsymbol{\gamma}), \\

&\text{(Reward)} \quad

\;    R_{j,t}(a) = Y_{j,t}(a) &&= Bernoulli(\mu_{j,a}). 

      \end{alignedat}
$$

虽然可以使用多种元先验，默认考虑 $\boldsymbol{\gamma}$ 取有限空间：

$$
\mathcal{P} = \{(\alpha_{i,j})_{i=1}^{K}, (\beta_{i,j})_{i=1}^{K}\}_{j=1}^{L},
$$

其中包含 **L** 个候选实例先验，并在 $\mathcal{P}$ 上假设一个分类分布作为元先验。关于相应元后验更新的更多信息见 [1]。

**注**：原始系统仅支持顺序式交互安排（即前一个任务完成后才与下一个任务交互）；我们调整了算法以适配不同的推荐安排。

## 关键步骤

对 $(j,t) = (0,0),(0,1),\cdots$：

1.  通过 **Pymc3** 或计算后验分布的显式形式，近似元后验分布 $P(\boldsymbol{\gamma}|\mathcal{H})$；

2.  抽样 $\tilde{\boldsymbol{\gamma}} \sim P(\boldsymbol{\gamma}|\mathcal{H})$；

3.  更新 $P(\boldsymbol{\mu}|\tilde{\boldsymbol{\gamma}},\mathcal{H})$，并抽样 $\tilde{\boldsymbol{\mu}} \sim P(\boldsymbol{\mu}|\tilde{\boldsymbol{\gamma}},\mathcal{H})$；

4.  采取动作 $A_{j,t}$，使得 $A_{j,t} = argmax_{a \in \mathcal{A}} \tilde\mu_{j,a}$；

5.  收到奖励 $R_{j,t}$。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Meta_Bandits import meta_TS_Gaussian
```

### 生成环境

此处基于 MovieLens 数据模拟一个环境。

```python
from causaldm.learners.CPL4.Meta_Bandits import _env_realMultiTask as _env
env = _env.MultiTask_Env(seed = 0, Binary = False)
```

### 指定超参数

- `K`：臂的个数

- `N`：任务个数

- `sigma`：奖励分布的标准差

- `sigma_0`：每个臂平均奖励先验分布的标准差

- `sigma_q`：元先验分布的标准差

- `order`：若采用顺序安排则为 'episodic'（注：order = 'episodic' 时，每完成一个任务更新一次元后验；否则每一步都更新元后验）

- `seed`：随机种子

```python
K = env.K
N = env.N
seed = 42
order = 'episodic'
sigma = 1
sigma_0 = 1 
sigma_q = 1

meta_TS_Gaussian_agent = meta_TS_Gaussian.meta_TS_agent(sigma = sigma, sigma_0 = sigma_0, sigma_q = sigma_q,
                                                        N = N, K = K, order = order, seed = seed)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作 ` A = LinTS_Gaussian_agent.take_action(X) `

2.  从环境获得奖励 ` R = env.get_reward(t,A) `

3.  更新各臂平均奖励的后验分布 ` meta_TS_Gaussian_agent.receive_reward(i, t, A, R, episode_finished = False) `

    - 若采用顺序安排且某任务已完成，则通过设置 `episode_finished = True` 更新元后验；

    - 若非顺序安排，则无需指定 `episode_finished` 参数，元后验分布会在每一步自动更新。

```python
i = 0
t = 0
A = meta_TS_Gaussian_agent.take_action(i,t)
R = env.get_reward(i,t,A)
meta_TS_Gaussian_agent.receive_reward(i, t, A, R, episode_finished = False)
i,t,A,R
```

**解读**：在与任务 0 交互的第 0 步，TS 智能体推荐了惊悚片（臂 3），并从用户处获得评分 2。

**注**：使用 `meta_TS_Gaussian_agent.meta_post` 获取最新的元后验；使用 `meta_TS_Gaussian_agent.posterior_u[i][A]` 获取 $\mu_{i,a}$ 的最新后验均值，使用 `meta_TS_Gaussian_agent.posterior_cov_diag[i][A]` 获取相应的后验协方差。

### 伯努利老虎机演示代码

步骤与上述高斯老虎机类似。注意，在指定期望奖励的先验分布时，此处采用 Beta 分布的「均值–精度」形式，即 Beta($\mu$, $\phi$)，其中 $\mu$ 为每个臂的平均奖励，$\phi$ 为 Beta 分布的精度。如前所述，我们考虑使用含 L 个候选实例先验的元先验。因此，在伯努利老虎机下实现 meta-TS 算法时，需要指定 Beta 先验候选均值列表，具体引入三个额外参数：

- `phi_beta`：Beta 先验的精度

- `candi_means`：Beta 先验的候选均值

- `Q`：`candi_means` 的分类分布，即每个候选均值作为真实均值（$\gamma$）的概率

- `update_freq`：若推荐安排非顺序式，则每 `update_freq` 步更新一次元后验

```python
from causaldm.learners.CPL4.Meta_Bandits import meta_TS_Binary
env = _env.MultiTask_Env(seed = 0, Binary = True)
K = env.K
N = env.N
seed = 42
phi_beta = 1/4
candi_means = [np.ones(K)*.1,np.ones(K)*.2,np.ones(K)*.3,np.ones(K)*.4,np.ones(K)*.5]
Q =  np.ones(len(candi_means)) / len(candi_means)
update_freq = 1
order = 'episodic'

meta_TS_Binary_agent = meta_TS_Binary.meta_TS_agent(phi_beta=phi_beta, candi_means = candi_means, Q = Q,
                                                    N = N, K = K, update_freq=update_freq, order = order,
                                                    seed = seed)
i = 0
t = 0
A = meta_TS_Binary_agent.take_action(i,t)
R = env.get_reward(i,t,A)
meta_TS_Binary_agent.receive_reward(i, t, A, R, episode_finished = False)
i,t,A,R
```

**解读**：在与任务 0 交互的第 0 步，TS 智能体推荐了剧情片（臂 1），并从用户处获得评分 0。

**注**：使用 `meta_TS_Binary_agent.Q` 获取最新的元后验；使用 `(meta_TS_Binary_agent.posterior_alpha[i], meta_TS_Binary_agent.posterior_beta[i])` 获取 $\mu_{i,a}$ 的最新后验 Beta($\alpha$,$\beta$) 分布。

## 参考文献

[1] Kveton, B., Konobeev, M., Zaheer, M., Hsu, C. W., Mladenov, M., Boutilier, C., & Szepesvari, C. (2021, July). Meta-thompson sampling. In *International Conference on Machine Learning* (pp. 5884-5893). PMLR.

[2] Basu, S., Kveton, B., Zaheer, M., & Szepesvári, C. (2021). No regrets for learning the prior in bandits. *Advances in Neural Information Processing Systems*, 34, 28029-28041.
