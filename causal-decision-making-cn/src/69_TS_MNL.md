# TS_MNL

## 概览

- **优点**：在实践中通常优于同样不使用特征但基于其他框架（如 UCB）的算法。

- **缺点**：当项目数量很大时不可扩展。

- **适用场景**：需要呈现一个项目列表，每个项目对应价格或收入，每次交互仅有一个被选中时适用；用户的二值响应包括点击/不点击、购买/不购买。

## 主要思路

首个基于 TS 的算法由 [1] 提出。注意到标准多项 Logit 模型下，由于奖励分布对动作列表 $a$ 存在复杂依赖，直接推断难以处理，因此引入周期式算法结构，这在近年的老虎机文献中愈发流行 [1,2,3]。在周期式提供框架下，

$$
Y_{i}^l(a) &\sim Geometric(\theta_i), \forall i \in a,\\
    R^l(a) &= \sum_{i\in a}Y_{i}^l(a)\eta_{i}.
$$

利用几何分布与 Beta 分布之间良好的共轭关系，基于 TS 的算法 **TS_MNL** [1] 变得易于处理且计算高效。假设 $\theta_{i}$ 服从 Beta 先验，在每个周期 $l$，**TS_MNL** 依据 Beta-Geometric 共轭性质更新 $\theta_{i}$ 的后验分布，从中抽取 $\tilde{\theta}_{i}^{l}$，并直接计算 $\tilde{v}_{i}^{l}=1/\tilde{\theta}_{i}^{l}-1$。最后，通过线性规划 [1] 高效确定最优品类 $A^{l}$：

$$
A^{l} = arg max_{a \in \mathcal{A}} E(R_t(a) \mid\tilde{\boldsymbol{v}})=argmax_{a \in \mathcal{A}} \frac{\sum_{i\in a}\eta_{i}\tilde{v}_{i}}{1+\sum_{j\in a} \tilde{v}_{j}},
$$

## 关键步骤

1.  为每个 $\theta_i$ 指定先验分布，即 Beta(1,1)。

2.  对 l = $0, 1,\cdots$：

    - 从 $\theta$ 的后验分布（第 0 个周期为先验分布）中抽取 $\tilde{\theta}^{l}$

    - 计算效用 $\tilde{v}_{i}^{l} = \frac{1}{\tilde{\theta}_{i}^{l}}-1$；

    - 在周期 $l$ 的第一轮 $t$，通过线性规划选取最优品类 $A^{l} = A_t = arg max_{a \in \mathcal{A}} E(R_t(a) \mid \tilde{\boldsymbol{v}}^{l})$

    - 持续提供 $A^{l}$ 直到出现「不购买」

    - 收到奖励 $R^l$，并相应更新后验分布。

\* 符号定义见「结构化老虎机」章节引言或多项 Logit 老虎机问题介绍。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Structured_Bandits.MNL import TS_MNL_Beta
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

- u_prior_alpha：先验 Beta 分布的 Alpha 参数

- u_prior_beta：先验 Beta 分布的 Beta 参数

- r：项目收入

- same_reward：各项目收入是否相同

- clip：是否将 $\boldsymbol{\theta}$ 截断在 $.5$ 与 $.999$ 之间

- seed：随机种子

```python
L = env.L
K = 5
u_prior_alpha = np.ones(L)
u_prior_beta = np.ones(L)
r = env.r
same_reward = False
clip = True 
seed = 0

TS_agent = TS_MNL_Beta.MNL_TS(L = L, K = K, u_prior_alpha = u_prior_alpha, u_prior_beta = u_prior_beta, 
                              r = r, same_reward = same_reward, clip = clip, seed = seed)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作（一组项目集合） ` A = TS_agent.take_action() `

2.  从环境获得被点击项目及相应收入 ` c, _, R = env.get_reward(A) `

3.  更新后验分布 ` TS_agent.receive_reward(A,c,R) `

```python
t = 0
A = TS_agent.take_action()
c, _, R= env.get_reward(A)
TS_agent.receive_reward(A, c, R)
A, c, R
```

**解读**：在第 0 步，智能体向顾客推荐了五部电影，编号为 864、394、776、911 与 430。顾客最终点击了电影 394，智能体获得收入 .033。

## 参考文献

[1] Agrawal, S., Avadhanula, V., Goyal, V., & Zeevi, A. (2017, June). Thompson sampling for the mnl-bandit. In *Conference on Learning Theory* (pp. 76-78). PMLR.

[2] Agrawal, S., Avadhanula, V., Goyal, V., & Zeevi, A. (2019). Mnl-bandit: A dynamic learning approach to assortment selection. *Operations Research*, 67(5), 1453-1485.

[3] Dong, K., Li, Y., Zhang, Q., & Zhou, Y. (2020, November). Multinomial logit bandit with low switching cost. In *International Conference on Machine Learning* (pp. 2607-2615). PMLR.
