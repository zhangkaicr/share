# UCB

## 概览

- **优点**：无需指定任何超参数；通过审慎量化估计的不确定性，更好地结合探索与利用。

- **缺点**：当动作项目数量很大时效率较低。

- **适用场景**：离散动作空间，二值/高斯奖励空间。

## 主要思路

顾名思义，UCB 算法基于观测估计臂 $a$ 的潜在奖励 $R_t(a)$ 均值的**置信上界（Upper Confidence Bound）** $U_{a}^{t}$，随后选择估计值最大的动作。这类基于 UCB 的算法最早由 Auer 等 [1] 提出。一般而言，在第 $t$ 轮，$U_{a}^{t}$ 由基于既往观测得到的估计奖励（利用）与估计置信半径（探索）两部分相加构成，动作 $A_{t}$ 选为

$$
A_t = \arg \max_{a \in \mathcal{A}} U_a^t.
$$

例如，**UCB** [1] 将置信半径估计为 $\sqrt{\frac{2log(t)}{\text{# item i played so far}}}$。如此一来，平均奖励较高的项目或探索不足的项目都有可能被选中。注意，该算法同时支持二值奖励与连续奖励的情形。

## 算法细节

假设有 $K$ 个选项，动作空间为 $\mathcal{A} = \{0,1,\cdots, K-1\}$。UCB1 算法首先把每个动作 $a$ 的估计置信上界 $U_a^{0}$ 与被拉动次数 $C_a^{0}$ 初始化为 0。在第 $t$ 轮，贪心地选取动作 $A_t$：

$$
A_t = \arg \max_{a\in \mathcal{A}} U_{a}^{t}.
$$

观测到所选动作 $A_t$ 对应的奖励后，先相应更新 $A_t$ 的被拉动总次数，再估计每个动作 $a$ 的置信上界：

$$
U_{a}^{t+1} = \frac{1}{C_a^{t+1}}\sum_{t'=0}^{t}R_{t'}I(A_{t'}=a) + \sqrt{\frac{2*log(t+1)}{C_a^{t+1}}} ,
$$

## 关键步骤

1.  将 $K$ 个项目的 $\boldsymbol{U}^0$ 与 $\boldsymbol{C}^0$ 初始化为 0；

2.  对 t = $0, 1,\cdots, T$：

    - 选择具有最大 $U_a^t$ 的臂作为动作 $A_t$

    - 收到奖励 R，并更新 $C$ 与 $U$：

      $$
      C_{A_{t}}^{t+1} &= C_{A_{t}}^{t} + 1 \\
      U_{A_{t}}^{t+1} &= \frac{1}{C_{A_{t}}^{t+1}}\sum_{t'=0}^{t}R_{t'}I(A_{t'}=A_{t}) + \sqrt{\frac{2*log(t+1)}{C_{A_{t}}^{t+1}}}
      $$

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.MAB import UCB
```

### 生成环境

此处基于 MovieLens 数据模拟一个环境。

```python
from causaldm.learners.CPL4.MAB import _env_realMAB as _env
env = _env.Single_Gaussian_Env(seed = 42)
```

### 指定超参数

- K：臂的个数

```python
UCB_agent = UCB.UCB1(env.K)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作 ` A = UCB_agent.take_action() `

2.  从环境获得奖励 ` R = env.get_reward(t,A) `

3.  更新后验分布 ` UCB_agent.receive_reward(t,A,R) `

```python
t = 0
A = UCB_agent.take_action()
R = env.get_reward(A)
UCB_agent.receive_reward(t,A,R)
t, A, R
```

**解读**：在第 0 步，UCB 智能体推荐了喜剧片（臂 0），并从环境获得评分 2。

### 伯努利老虎机演示代码

步骤与上述高斯老虎机类似。

```python
env = _env.Single_Bernoulli_Env(seed=42)

UCB_agent = UCB.UCB1(env.K)

t = 0
A = UCB_agent.take_action()
R = env.get_reward(A)
UCB_agent.receive_reward(t,A,R)
t, A, R
```

**解读**：在第 0 步，UCB 智能体推荐了喜剧片（臂 0），并从环境获得奖励 0。

## 参考文献

[1] Auer, P., Cesa-Bianchi, N., and Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine learning*, 47(2):235–256.
