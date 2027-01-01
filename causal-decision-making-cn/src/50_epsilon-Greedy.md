# $\epsilon$-Greedy

## 概览

- **优点**：简单易懂；与随机策略相比，能更好地利用观测信息。

- **缺点**：难以确定理想的 $\epsilon$：若 $\epsilon$ 较大，则探索占主导；反之则利用占主导。为解决这一问题，我们提供了自适应版本——$\epsilon_t$-greedy，其中 $\epsilon_t$ 随 $t$ 增大而递减。

- **适用场景**：离散动作空间，二值/高斯奖励空间。

## 主要思路

$\epsilon$-Greedy 是一种直观的融合探索与利用的算法，简单且应用广泛 [1]。具体地，在每一轮 $t$，以概率 $\epsilon$ 随机选择一个动作，以概率 $1-\epsilon$ 选择基于迄今历史估计出的、具有最高潜在奖励均值 $\theta_a$ 的动作（对每个臂 $a$）：

$$
\begin{aligned}
\theta_a = \hat{E}(R_t(a)|\{A_t, R_t\})
\end{aligned}
$$

例如在电影推荐中，智能体要么向用户随机推荐一个电影类型，要么推荐该用户过去观看最多的类型。这里参数 $\epsilon$ 需预先指定。一个更自适应的变体是 $\epsilon_{t}$-greedy，其采取随机动作的概率定义为 $t$ 的递减函数。Auer 等 [2] 表明，当 $\epsilon_{t}$ 以 $\frac{1}{t}$ 的速率递减至 0 时，$\epsilon_{t}$-greedy 在实践中表现良好。注意，奖励既可以是二值的，也可以是连续的。

## 算法细节

假设有 $K$ 个选项，动作空间为 $\mathcal{A} = \{0,1,\cdots, K-1\}$。$\epsilon$-greedy 算法首先把每个动作 $a$ 的估计价值 $\theta_a^0$ 与被拉动次数 $C_a^0$ 初始化为 0。在第 $t$ 轮，以概率 $1-\epsilon_{t}$ 选取估计价值 $\theta_a$ 最大的动作，或以概率 $\epsilon_t$ 随机选取一个动作。在观测到所选动作 $A_t$ 对应的奖励后，更新 $A_t$ 的被拉动总次数，并用 $A_t$ 的样本均值更新 $\theta_{A_{t}}$。

注意，我们同时提供了时间自适应与时间固定两个版本的 $\epsilon$-greedy 算法。设置 **decrease_eps=True** 时，第 $t$ 轮的 $\epsilon_{t}$ 按 $\frac{K}{T}$ 计算；否则，$\epsilon_{t}$ 为用户指定的固定值。

## 关键步骤

1.  将 $K$ 个项目的 $\boldsymbol{\theta}^0$ 与 $\boldsymbol{C}^0$ 初始化为 0；

2.  对 t = $0, 1,\cdots, T$：

    2.1. 以概率 $1-\epsilon_t$ 选择具有最大 $\theta_a^t$ 的臂作为动作 $A_t$，或以概率 $\epsilon_t$ 随机选择动作 $A_t$；

    2.2. 收到奖励 $R_t$，并更新 $C$ 与 $Q$：

    $$
    C_{A_{t}}^{t+1} &= C_{A_{t}}^{t} + 1 \\
    \theta_{A_{t}}^{t+1} &=\theta_{A_{t}}^{t} + \frac{1}{C_{A_{t+1}}^{t+1}}*(R_t-\theta_{A_{t}}^{t})
    $$

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.MAB import Epsilon_Greedy
```

### 生成环境

此处基于 MovieLens 数据模拟一个环境。

```python
from causaldm.learners.CPL4.MAB import _env_realMAB as _env
env = _env.Single_Gaussian_Env(seed = 42)
```

### 指定超参数

- K：臂的个数

- epsilon：时间固定版 $\epsilon$-greedy 算法的固定 $\epsilon$

- decrease_eps：是否采用时间自适应 $\epsilon_t = min(1,\frac{K}{t})$

```python
K = env.K
greedy_agent = Epsilon_Greedy.Epsilon_Greedy(K, epsilon = None, decrease_eps = True, seed = 0)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作 ` A = greedy_agent.take_action() `

2.  从环境获得奖励 ` R = env.get_reward(t,A) `

3.  更新后验分布 ` greedy_agent.receive_reward(t,A,R) `

```python
t = 0
A = greedy_agent.take_action()
R = env.get_reward(A)
greedy_agent.receive_reward(t,A,R)
t, A, R
```

**解读**：在第 0 步，$\epsilon$-greedy 智能体推荐了惊悚片（臂 3），并从环境获得评分 4。

### 伯努利老虎机演示代码

步骤与上述高斯老虎机类似。

```python
env = _env.Single_Bernoulli_Env(seed=42)

K = env.K
greedy_agent = Epsilon_Greedy.Epsilon_Greedy(K, epsilon = None, decrease_eps = True, seed = 42)

t = 0
A = greedy_agent.take_action()
R = env.get_reward(A)
greedy_agent.receive_reward(t,A,R)
t, A, R
```

**解读**：在第 0 步，$\epsilon$-greedy 智能体推荐了喜剧片（臂 0），并从环境获得奖励 1。

## 参考文献

[1] Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction*. MIT press.

[2] Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine learning*, 47(2), 235-256.
