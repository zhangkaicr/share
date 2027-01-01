# Q-Learning

## 主要思路

早在 2000 年初，作为强化学习的经典方法，Q-learning 被引入决策问题 [1]，并随后发展出多种扩展，例如惩罚 Q-learning [2]。有限决策点情形下的 Q-learning 本质上是一个回归建模问题：在每个决策点分别设定结果变量的回归模型。Q-learning 的目标是寻找一个最优策略 $\pi$，使最终决策点结束时期望获得的回报最大。换言之，希望通过观测数据训练模型，找到最优策略，为每个个体预测使其回报最大化的最优动作。以动机示例 **个性化激励（Personalized Incentives）** 为例，Q-learning 旨在找到最优策略，为不同用户分配不同的激励（$A$），以优化投资回报率（$R$）。总体而言，Q-learning 实用且易于理解，因为可以直接套用各种成熟的回归方法。

注意，这里假设动作空间为**二值**（即 0、1）或**多项**（即 A、B、C、D），且关注的结果 $R$ 为**连续且非负**，其中 $R$ 越大越好。

## 算法细节

在多阶段情形下，我们采用**反向迭代**方法，即从最后一个决策点 $T$ 出发，逐步回推至初始决策点。在最后一步 $T$，问题再次退化为与单决策点情形相同的标准回归建模问题：具体地，为潜在结果 $R(\bar{a}_T)$ 的期望设定模型 $Q_{T}(h_{T},a_{T})$，于是第 $T$ 步的最优策略为 $\text{arg max}_{\pi_{T}}Q_{T}(h_{T},\pi_{T}(h_{T}))$。对于决策点 $T-1$ 直至决策点 $1$，引入一个新的项，即**伪结果（pseudo-outcome）** $\tilde{R}_{t}$：

$$
\tilde{R}_t = \max_{\pi_{t}}\hat{Q}_{t}(h_{t},\pi_{t}(h_{t}),\hat{\boldsymbol{\beta}}_{t}).
$$

通过这一设定，伪结果将**延迟效应（delayed effect）**纳入考量，有助于搜索最优策略。随后，对每个决策点 $t<T$，在算得 $\tilde{R}_{t+1}$ 之后，对 $\tilde{R}_{t+1}$ 重复回归建模步骤。得到拟合模型 $\hat{Q}_{t}(h_{t},a_{t},\hat{\boldsymbol{\beta}}_{t})$ 后，最优策略由 $\arg \max_{\pi_{t}}Q_{t}(h_{t},\pi_{t}(h_{t}))$ 给出。

## 关键步骤

**策略学习：**

1.  在最终决策点 $t=T$，拟合模型 $Q_{T}(h_{T},a_{T},\boldsymbol{\beta}_{T})$；

2.  对每个个体 $i$，计算伪结果 $\tilde{R}_{Ti}=\text{max}_{\pi}\hat{Q}_{T}(h_{Ti},\pi(h_{Ti}),\hat{\boldsymbol{\beta}}_{T})$，以及最优动作 $d^{opt}_{T}(\boldsymbol{s}_{i})=\text{arg max}_{a}\hat{Q}_{T}(h_{Ti},a,\hat{\boldsymbol{\beta}}_{T})$；

3.  对决策点 $t = T-1,\cdots, 1$：

    1.  针对伪结果 $\tilde{R}_{t+1}$ 拟合模型 $\hat{Q}_{t}(h_{t},a_{t},\hat{\boldsymbol{\beta}}_{t})$；

    2.  对每个个体 $i$，计算伪结果 $\tilde{R}_{ti}=\text{max}_{\pi}\hat{Q}_{t}(h_{ti},\pi(h_{ti}),\hat{\boldsymbol{\beta}}_{t})$，以及最优动作 $d^{opt}_{t}(\boldsymbol{s}_{i})=\text{arg max}_{a}\hat{Q}_{t}(h_{ti},a,\hat{\boldsymbol{\beta}}_{t})$；

**策略评估：**
我们采用与策略学习中相同的反向迭代。但这里每一轮的伪结果并非 Q 值的最大值；相反，决策点 $t$ 处的伪结果定义如下：

$$
\tilde{R}_{ti} = \hat{Q}_{t}(h_{ti},d_{t}(h_{ti}),\hat{\boldsymbol{\beta}}_{t}),
$$

则该策略的估计价值为 $\tilde{R}_{1i}$ 的均值。

**注**：我们还提供了 bootstrap 选项。具体而言，对给定策略，利用 bootstrap 重抽样得到该治疗方案的估计价值及相应的估计标准误。

## 演示代码

下面展示如何在真实数据上应用该学习器，分别进行策略学习与策略评估。

### 1. 策略学习

```python
# TODO: feasible set
from causaldm.learners.CPL13.disc import QLearning
from causaldm.test import shared_simulation
import numpy as np
```

```python
#prepare the dataset (dataset from the DTR book)
import pandas as pd
#Important!! reset the index is required
dataMDP = pd.read_csv("dataMDP_feasible.txt", sep=',')#.reset_index(drop=True) 
R = dataMDP['Y']
S = dataMDP[['CD4_0','CD4_6','CD4_12']]
A = dataMDP[['A1','A2','A3']]
```

```python
# initialize the learner
QLearn = QLearning.QLearning()
# specify the model you would like to use
# If want to include all the variable in S and A with no specific model structure, then use "Y~."
# Otherwise, specify the model structure by hand
# Note: if the action space is not binary, use C(A) in the model instead of A
model_info = [{"model": "Y~CD4_0+A1+CD4_0*A1",
              'action_space':{'A1':[0,1]}},
             {"model": "Y~CD4_0+CD4_6+A2+CD4_6*A2",
              'action_space':{'A2':[0,1]}},
             {"model": "Y~CD4_0+CD4_6+CD4_12+A3+CD4_12*A3",
              'action_space':{'A3':[0,1]}}]

# train the policy
QLearn.train(S, A, R, model_info, T=3)
```

```python
#4. recommend action
opt_d = QLearn.recommend_action(S).value_counts()
#5. get the estimated value of the optimal regime
V_hat = QLearn.predict_value(S)
print("fitted model Q0:",QLearn.fitted_model[0].params)
print("fitted model Q1:",QLearn.fitted_model[1].params)
print("fitted model Q2:",QLearn.fitted_model[2].params)
print("opt regime:",opt_d)
print("opt value:",V_hat)
```

```python
QLearn.recommend_action(S).value_counts()
```

```python
# Optional: we also provide a bootstrap standard deviaiton of the optimal value estimation
# Warning: results amay not be reliable
QLearn = QLearning.QLearning()
model_info = [{"model": "Y~CD4_0+A1+CD4_0*A1",
              'action_space':{'A1':[0,1]}},
             {"model": "Y~CD4_0+CD4_6+A2+CD4_0*A2+CD4_6*A2",
              'action_space':{'A2':[0,1]}},
             {"model": "Y~CD4_0+CD4_6+CD4_12+A3+CD4_0*A3+CD4_6*A3+CD4_12*A3",
              'action_space':{'A3':[0,1]}}]
QLearn.train(S, A, R, model_info, T=3, bootstrap = True, n_bs = 200)
fitted_params,fitted_value,value_avg,value_std,params=QLearn.predict_value_boots(S)
print('Value_hat:',value_avg,'Value_std:',value_std)
```

### 2. 策略评估

```python
#specify the fixed regime to be tested
# For example, regime d = 1 for all subjects at all decision points\
N=len(S)
# !! IMPORTANT: INDEX SHOULD BE THE SAME AS THAT OF THE S,R,A
regime = pd.DataFrame({'A1':[1]*N,
                      'A2':[1]*N,
                      'A3':[1]*N}).set_index(S.index)
#evaluate the regime
QLearn = QLearning.QLearning()
model_info = [{"model": "Y~CD4_0+A1+CD4_0*A1",
              'action_space':{'A1':[0,1]}},
             {"model": "Y~CD4_0+CD4_6+A2+CD4_6*A2",
              'action_space':{'A2':[0,1]}},
             {"model": "Y~CD4_0+CD4_6+CD4_12+A3+CD4_12*A3",
              'action_space':{'A3':[0,1]}}]
QLearn.train(S, A, R, model_info, T=3, regime = regime, evaluate = True)
QLearn.predict_value(S)
```

```python
# bootstrap average and the std of estimate value
QLearn.train(S, A, R, model_info, T=3, regime = regime, evaluate = True, bootstrap = True, n_bs = 200)
fitted_params,fitted_value,value_avg,value_std,params=QLearn.predict_value_boots(S)
print('Value_hat:',value_avg,'Value_std:',value_std)
```

## 参考文献

1.  Murphy, S. A. (2005). A generalization error for Q-learning.

2.  Song, R., Wang, W., Zeng, D., & Kosorok, M. R. (2015). Penalized q-learning for dynamic treatment regimens. *Statistica Sinica*, 25(3), 901.
