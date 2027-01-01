# LinUCB

## 概览

- **优点**：通过利用特征信息，比 **UCB** 更具可扩展性与效率。

- **缺点**：（原文未列出）

- **适用场景**：离散动作空间，高斯奖励空间。

## 主要思路

假设有 $K$ 个选项，动作空间为 $\mathcal{A} = \{0,1,\cdots, K-1\}$。**LinUCB**[1] 通过假设期望潜在奖励与特征之间为线性关系，利用特征信息来引导探索。具体地，对高斯老虎机，假设

$$
E(R_{t}(a)) = \theta_a = \boldsymbol{s}_a^T \boldsymbol{\gamma}.
$$

$$
U_a^t = \boldsymbol{s}_a^T \hat{\boldsymbol{\gamma}} + \alpha\sqrt{\boldsymbol{s}_a^T \boldsymbol{V}^{-1}  \boldsymbol{s}_a},
$$

对于伯努利老虎机，假设

$$
\theta_{a} = logistic(\boldsymbol{s}_a^T \boldsymbol{\gamma}),
$$

$$
U_a^t = \boldsymbol{s}_a^T \hat{\boldsymbol{\gamma}} + \alpha\sqrt{\boldsymbol{s}_a^T \boldsymbol{V}^{-1}  \boldsymbol{s}_a},
$$

最后，利用估计得到的置信上界，选取 $A_t = \arg \max_{a \in \mathcal{A}} U_a^t$。

## 关键步骤

1.  初始化 $\hat{\boldsymbol{\gamma}}=\boldsymbol{0}$ 与 $\boldsymbol{V} = I$，并指定 $\alpha$；

2.  对 t = $0, 1,\cdots, T$：

    - 计算置信上界 $U_a^t$；

    - 选取具有最大 $U_a^t$ 的臂作为动作 $A_t$；

    - 收到奖励 R，并更新 $\hat{\boldsymbol{\gamma}}$、$V$。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.CMAB import LinUCB
```

### 生成环境

此处基于 MovieLens 数据模拟一个环境。

```python
from causaldm.learners.CPL4.CMAB import _env_realCMAB as _env
env = _env.Single_Contextual_Env(seed = 0, Binary = False)
```

### 指定超参数

- K：臂的个数

- p：每个臂的特征数

- alpha：探索速率

- seed：随机种子

- exploration_T：起始阶段进行随机探索的轮数

```python
alpha = .1
K = env.K
p = env.p
seed = 42
exploration_T = 10
LinUCB_Gaussian_agent = LinUCB.LinUCB_Gaussian(alpha = .1, K = K, p = p, seed = seed, exploration_T = exploration_T)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含四个步骤：

1.  观测特征信息 ` X = env.get_Phi(t) `

2.  推荐动作 ` A = LinUCB_Gaussian_agent.take_action(X) `

3.  从环境获得奖励 ` R = env.get_reward(t,A) `

4.  更新后验分布 ` LinUCB_Gaussian_agent.receive_reward(t,A,R,X) `

```python
t = 0
X, feature_info = env.get_Phi(t)
A = LinUCB_Gaussian_agent.take_action(X)
R = env.get_reward(t,A)
LinUCB_Gaussian_agent.receive_reward(t,A,R,X)
t,A,R,feature_info
```

**解读**：在第 0 步，智能体遇到一位 25 岁、大学生/研究生身份的男性用户。基于该信息，智能体推荐了科幻片（臂 4），并收到用户评分 4。

### 伯努利老虎机演示代码

步骤与上述高斯老虎机类似。

```python
env = _env.Single_Contextual_Env(seed = 0, Binary = True)
K = env.K
p = env.p
seed = 42
alpha = 1 # exploration rate
retrain_freq = 1 #frequency to train the GLM model
exploration_T = 10
LinUCB_GLM_agent = LinUCB.LinUCB_GLM(K = K, p = p , alpha = alpha, retrain_freq = retrain_freq, 
                                     seed = seed, exploration_T = exploration_T)
t = 0
X, feature_info = env.get_Phi(t)
A = LinUCB_GLM_agent.take_action(X)
R = env.get_reward(t,A)
LinUCB_GLM_agent.receive_reward(t,A,R,X)
t,A,R,feature_info
```

**解读**：在第 0 步，智能体遇到一位 25 岁、大学生/研究生身份的男性用户。基于该信息，智能体推荐了惊悚片（臂 3），并收到用户评分 0。

## 参考文献

[1] Chu, W., Li, L., Reyzin, L., & Schapire, R. (2011, June). Contextual bandits with linear payoff functions. In *Proceedings of the Fourteenth International Conference on Artificial Intelligence and Statistics* (pp. 208-214). JMLR Workshop and Conference Proceedings.
