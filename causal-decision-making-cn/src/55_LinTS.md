# LinTS

## 概览

- **优点**：通过利用特征信息具备可扩展性；在实践中表现优于基于其他框架（如 UCB）的算法。

- **缺点**：易受模型误设影响。

- **适用场景**：离散动作空间，二值/高斯奖励空间。

## 主要思路

假设有 $K$ 个选项，动作空间为 $\mathcal{A} = \{0,1,\cdots, K-1\}$。注意到特征信息通常可得，**LinTS**[1,2] 考虑用项目 $i$ 的特征对潜在奖励 $R_t(i)$ 的期望建模。以高斯奖励为例，假设

$$
R_t(i)\sim \mathcal{N}(\boldsymbol{s}_i^T \boldsymbol{\gamma},\sigma^2).
$$

对于伯努利奖励，假设

$$
R_t(i) \sim Bernoulli(logistic(\boldsymbol{s}_i^T \boldsymbol{\gamma})).
$$

与标准 TS 算法类似，LinTS 算法首先基于领域知识为参数 $\boldsymbol{\gamma}$ 指定先验分布以及奖励方差。在第 $t$ 轮，智能体从相应的后验分布中抽取一个向量 $\tilde{\boldsymbol{\gamma}}^{t}$，并据此计算平均奖励 $\tilde{\boldsymbol{\theta}}^{t}$，随后选择使 $\tilde{\theta}_{a}^{t}$ 最大的动作 $a$。最后，在每轮结束收到反馈后更新后验分布。需要指出，后验更新步骤随「期望潜在奖励的先验分布与奖励分布」的组合而异；如有必要，代码可轻松修改为不同的先验/奖励分布设定。

## 关键步骤

1.  为 $\boldsymbol{\gamma}$ 指定先验分布，并指定奖励分布的方差；

2.  对 t = $0, 1,\cdots, T$：

    - 从 $\boldsymbol{\gamma}$ 的后验分布（第 0 轮为其先验分布）中抽取 $\tilde{\boldsymbol{\gamma}}^{t}$

    - 基于所假设的线性关系计算 $\tilde{\boldsymbol{\theta}}^{t}$

    - 选择使 $\tilde{\theta}_{a}$ 最大的动作 $A_t$，即 $A_t = \arg\max_{a \in \mathcal{A}} \tilde{\theta}_{a}^{t}$

    - 收到奖励 $R$，并相应更新 $\boldsymbol{\gamma}$ 的后验分布。

## 演示代码

### 导入学习器

```python
import numpy as np
from causaldm.learners.CPL4.CMAB import LinTS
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

- sigma：奖励分布的标准差

- prior_theta_u：系数先验分布的均值

- prior_theta_cov：系数先验分布的协方差矩阵

- seed：随机种子

```python
K = env.K
p = env.p
seed = 42
sigma = 1
prior_theta_u = np.zeros(p)
prior_theta_cov = np.identity(p)

LinTS_Gaussian_agent = LinTS.LinTS_Gaussian(sigma = sigma, prior_theta_u = prior_theta_u, 
                                            prior_theta_cov = prior_theta_cov, 
                                            K = K, p = p,seed = seed)
```

### 推荐与交互

从 t = 0 开始，每一步 t 包含四个步骤：

1.  观测特征信息 ` X = env.get_Phi(t) `

2.  推荐动作 ` A = LinTS_Gaussian_agent.take_action(X) `

3.  从环境获得奖励 ` R = env.get_reward(t,A) `

4.  更新后验分布 ` LinTS_Gaussian_agent.receive_reward(t,A,R,X) `

```python
t = 0
X, feature_info = env.get_Phi(t)
A = LinTS_Gaussian_agent.take_action(X)
R = env.get_reward(t,A)
LinTS_Gaussian_agent.receive_reward(t,A,R,X)
t,A,R,feature_info
```

**解读**：在第 0 步，智能体遇到一位 25 岁、大学生/研究生身份的男性用户。基于该信息，智能体推荐了惊悚片（臂 3），并收到用户评分 2。

### 伯努利老虎机演示代码

步骤与上述高斯老虎机类似。注意，在指定期望奖励的先验分布时，此处采用 Beta 分布的「均值–精度」形式，即 Beta($\mu$, $\phi$)，其中 $\mu$ 为每个臂的平均奖励，$\phi$ 为 Beta 分布的精度。

```python
env = _env.Single_Contextual_Env(seed = 0, Binary = True)
K = env.K
p = env.p
seed = 42
alpha = 1 # exploration rate
retrain_freq = 1 #frequency to train the GLM model

LinTS_GLM_agent = LinTS.LinTS_GLM(K = K, p = p , alpha = alpha, retrain_freq = retrain_freq)
t = 0
X, feature_info = env.get_Phi(t)
A = LinTS_GLM_agent.take_action(X)
R = env.get_reward(t,A)
LinTS_GLM_agent.receive_reward(t,A,R,X)
t,A,R,feature_info
```

**解读**：在第 0 步，智能体遇到一位 25 岁、大学生/研究生身份的男性用户。基于该信息，智能体推荐了惊悚片（臂 3），并收到用户评分 0。

## 参考文献

[1] Agrawal, S., & Goyal, N. (2013, May). Thompson sampling for contextual bandits with linear payoffs. In *International conference on machine learning* (pp. 127-135). PMLR.

[2] Kveton, B., Zaheer, M., Szepesvari, C., Li, L., Ghavamzadeh, M., & Boutilier, C. (2020, June). Randomized exploration in generalized linear bandits. In *International Conference on Artificial Intelligence and Statistics* (pp. 2066-2076). PMLR.
