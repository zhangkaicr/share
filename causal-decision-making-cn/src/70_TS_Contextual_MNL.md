# TS_Contextual_MNL

## 概览

- **优点**：使用特征时具备可扩展性；在实践中优于基于其他框架（如 UCB）的算法。

- **缺点**：易受模型误设影响。

- **适用场景**：需要呈现一个项目列表，每个项目对应价格或收入，每次交互仅有一个被选中时适用；用户的二值响应包括点击/不点击、购买/不购买。

## 主要思路

近年来，为大规模问题提供更可行的方案，研究者通过适配 UCB 框架或 TS 框架发展出特征驱动方法。虽然已有方法 [1,2,3] 均在标准提供结构下，此处我们改造 [3] 中的 TS 类算法，使其适配周期式提供框架，并假设效用与项目特征之间为线性关系：

$$
\theta_i = \frac{logistic(\boldsymbol{s}_{i,t}^T \boldsymbol{\gamma})+ 1}{2},
$$

$$
A^{l} = arg max_{a \in \mathcal{A}} E(R_t(a) \mid\tilde{\boldsymbol{v}})=argmax_{a \in \mathcal{A}} \frac{\sum_{i\in a}\eta_{i}\tilde{v}_{i}}{1+\sum_{j\in a} \tilde{v}_{j}},
$$

需要指出，后验更新步骤随 $\boldsymbol{\gamma}$ 的先验分布与奖励分布的组合而异，代码可按需轻松修改为不同设定。

## 关键步骤

对周期 $l = 1,2,\cdots$：

1.  用 **Pymc3** 近似 $P(\boldsymbol{\gamma}|\mathcal{H}^{l})$；

2.  抽样 $\tilde{\boldsymbol{\gamma}} \sim P(\boldsymbol{\gamma}|\mathcal{H}^{l})$；

3.  更新 $\tilde{\boldsymbol{\theta}} = \frac{logistic(\boldsymbol{s}_{i,t}^T \text{ }\tilde{\boldsymbol{\gamma}})+ 1}{2}$

4.  计算效用 $\tilde{v}_{i} = \frac{1}{\tilde{\theta}_{i}}-1$；

5.  依据 $\{\tilde{v}_{i}\}_{i=1}^{N}$ 采取动作 $A^{l}$，使得 $A^{l} = arg max_{a \in \mathcal{A}} E(R_t(a) \mid\tilde{\boldsymbol{v}})=argmax_{a \in \mathcal{A}} \frac{\sum_{i\in a}\eta_{i}\tilde{v}_{i}}{1+\sum_{j\in a} \tilde{v}_{j}}$；

6.  持续提供 $A^{l}$ 直到出现「不购买」；

7.  收到奖励 $R^{l}$。

\* 符号定义见「结构化老虎机」章节引言或多项 Logit 老虎机问题介绍。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.Structured_Bandits.MNL import TS_Contextual_MNL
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

- gamma_prior_mean：$\boldsymbol{\gamma}$ 先验分布的均值

- gamma_prior_cov：$\boldsymbol{\gamma}$ 先验分布的协方差矩阵

- r：项目收入

- same_reward：各项目收入是否相同

- n_init：决定 pymc3 更新 $\boldsymbol{\gamma}$ 后验时抽取的样本数

- update_freq：更新 $\boldsymbol{\gamma}$ 后验分布的频率（即每 update_freq 步更新一次）

- seed：随机种子

```python
L = env.L
K = 5
Xs = env.Phi
gamma_prior_mean = np.ones(env.p)
gamma_prior_cov = np.identity(env.p)
r = env.r
same_reward = False
n_init = 1000
update_freq = 100
seed = 0

LinTS_agent = TS_Contextual_MNL.MNL_TS_Contextual(L = L, K = K, Xs = Xs, gamma_prior_mean = gamma_prior_mean, 
                                                  gamma_prior_cov = gamma_prior_cov, r = r, same_reward = same_reward, 
                                                  n_init = n_init, update_freq=update_freq, seed = seed)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含三个步骤：

1.  推荐动作（一组项目集合） ` A = LinTS_agent.take_action() `

2.  从环境获得被点击项目及相应收入 ` c, _, R = env.get_reward(A) `

3.  更新后验分布 ` LinTS_agent.receive_reward(A,c,R) `

```python
t = 0
A = LinTS_agent.take_action()
c, _, R= env.get_reward(A)
LinTS_agent.receive_reward(A, c, R)
A, c, R
```

**解读**：在第 0 步，智能体向顾客推荐了五部电影，编号为 20、298、421、448 与 836。顾客最终点击了电影 298，智能体获得收入 .97。

## 参考文献

[1] Ou, M., Li, N., Zhu, S., & Jin, R. (2018). Multinomial logit bandit with linear utility functions. *arXiv preprint arXiv:1805.02971*.

[2] Agrawal, P., Avadhanula, V., & Tulabandhula, T. (2020). A tractable online learning algorithm for the multinomial logit contextual bandit. *arXiv preprint arXiv:2011.14033*.

[3] Oh, M. H., & Iyengar, G. (2019). Thompson sampling for multinomial logit contextual bandits. *Advances in Neural Information Processing Systems*, 32.
