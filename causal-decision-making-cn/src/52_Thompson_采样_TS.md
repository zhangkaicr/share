# Thompson 采样（TS）

## 概览

- **优点**：能够纳入关于奖励分布的先验知识，当先验信息量较大时尤为有用；通过更新潜在奖励期望的后验分布来考虑不确定性，从而在探索与利用之间取得良好平衡。

- **缺点**：当动作项目数量很大时效率较低。

- **适用场景**：离散动作空间，二值/高斯奖励空间。

## 主要思路

Thompson 采样（TS），又称后验采样（posterior sampling），通过依据各动作的后验分布来选取动作，从而解决探索–利用困境 [1]。在第 $t$ 轮，智能体从潜在奖励期望（即 $E[R_t(a)]$）的对应后验分布中抽样得到奖励估计，然后贪心地选择抽样奖励最大的动作。已有研究表明，当真实奖励分布已知时，以真实奖励分布为先验的 TS 算法接近最优 [2]。然而实践中该分布总是未知的。因此，基于 TS 的算法的主要目标之一就是寻找具有信息量的先验来引导探索。注意，此处算法既支持二值奖励，也支持连续奖励的老虎机问题。

## 算法细节

假设有 $K$ 个选项，动作空间为 $\mathcal{A} = \{0,1,\cdots, K-1\}$。TS 算法首先基于领域知识为潜在奖励指定先验分布。在第 $t$ 轮，智能体从潜在奖励的后验分布中抽取一个向量 $\boldsymbol{\theta}^{t}$，随后选择使 $\theta_{a}^{t}$ 最大的动作 $a$。最后，在每轮结束收到实际奖励后更新后验分布。注意，后验更新步骤随「奖励均值先验分布与奖励分布」的组合而异。这里考虑两类经典 TS 算法：

- 高斯老虎机

$$
\boldsymbol{\theta} &\sim Q(\boldsymbol{\theta}),\\
R_t(a) &\sim \mathcal{N}(\theta_a,\sigma^2),
$$

- 伯努利老虎机

$$
\boldsymbol{\theta} &\sim Q(\boldsymbol{\theta}),\\
R_t(a) &\sim Bernoulli(\theta_a).
$$

对高斯老虎机假设高斯先验、对伯努利老虎机假设 Beta 先验时，后验更新具有简洁的闭式表达。在高斯老虎机中，奖励方差 $\sigma^2$ 假定已知，需手工指定。注意，代码可以很容易地修改为其他先验/潜在奖励分布设定。

## 关键步骤

1.  为 $E[R_0(a)]$, $a \in \mathcal{A}$ 指定先验分布，以及奖励分布的方差；

2.  对 t = $0, 1,\cdots, T$：

    - 从 $E[R_t(a)]$ 的后验分布（第 0 轮为先验分布）中抽取一个 $\boldsymbol{\theta}^{t}$

    - 选择使 $\theta^{t}_{a}$ 最大的动作 $A_t$，即 $A_t = \arg\max_{a \in \mathcal{A}} \theta_{a}^{t}$

    - 收到奖励 $R_t$，并相应更新后验分布。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.MAB import TS
```

### 生成环境

此处基于 MovieLens 数据模拟一个环境。

```python
from causaldm.learners.CPL4.MAB import _env_realMAB as _env
env = _env.Single_Gaussian_Env(seed = 42)
```

### 指定超参数

- Reward_Type：MAB 的类型，即 "Gaussian"/"Bernoulli"

- sigma：奖励分布的标准差

- u_prior_mean：奖励均值先验分布的均值

- u_prior_cov：奖励均值先验分布的协方差矩阵

- seed：随机种子

```python
Reward_Type = "Gaussian"
sigma = 1
K = env.K
u_prior_mean = np.ones(K)
u_prior_cov = 10000*np.identity(K)
seed = 0
TS_Gaussian_agent = TS.TS(Reward_Type = Reward_Type, sigma = sigma, 
                          u_prior_mean = u_prior_mean, u_prior_cov = u_prior_cov, 
                          seed = seed)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作 ` A = TS_Gaussian_agent.take_action() `

2.  从环境获得奖励 ` R = env.get_reward(t,A) `

3.  更新后验分布 ` TS_Gaussian_agent.receive_reward(t,A,R) `

```python
t = 0
A = TS_Gaussian_agent.take_action()
R = env.get_reward(A)
TS_Gaussian_agent.receive_reward(t,A,R)
t, A, R
```

**解读**：在第 0 步，TS 智能体推荐了惊悚片（臂 3），并从环境获得评分 2。

### 伯努利老虎机演示代码

步骤与上述高斯老虎机类似。注意，在指定期望奖励的先验分布时，此处采用 Beta 分布的「均值–精度」形式，即 Beta($\mu$, $\phi$)，其中 $\mu$ 为每个臂的平均奖励，$\phi$ 为 Beta 分布的精度。

```python
env = _env.Single_Bernoulli_Env(seed=42)

K = env.K
Reward_Type = "Bernoulli"
## specify the mean of the prior beta distribution
u_prior_mean = .5*np.ones(K)
## specify the precision of the prior beta distribution
prior_phi_beta = 1
TS_Bernoulli_agent = TS.TS(Reward_Type = Reward_Type,
                           u_prior_mean = u_prior_mean,
                           prior_phi_beta = prior_phi_beta,
                           seed = seed)
t = 0
A = TS_Bernoulli_agent.take_action()
R = env.get_reward(A)
TS_Bernoulli_agent.receive_reward(t,A,R)
t, A, R
```

**解读**：在第 0 步，TS 智能体推荐了科幻片（臂 4），并从环境获得奖励 0。

## 参考文献

[1] Russo, D., Van Roy, B., Kazerouni, A., Osband, I., and Wen, Z. (2017). A tutorial on thompson sampling. *arXiv preprint arXiv:1707.0203*.

[2] Lattimore, T. and Szepesvári, C. (2020). *Bandit algorithms*. Cambridge University Press.
