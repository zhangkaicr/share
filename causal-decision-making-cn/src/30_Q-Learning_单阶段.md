# Q-Learning

## 主要思路

早在 2000 年代初，Q-learning 作为强化学习的经典方法被引入决策问题 [1]，并衍生出诸多扩展，如惩罚 Q-learning [2]。有限决策点的 Q-learning 本质上是一个回归建模问题：在每个决策点设定结果回归模型。Q-learning 的目标是寻找能使期望奖励最大化的最优策略 $\pi$。换言之，我们希望基于观测数据训练模型，为每位个体预测最优动作以最大化奖励。例如，在动机示例**个性化激励**中，Q-learning 旨在找到向不同用户分配不同激励（$A$）以优化投资回报率（$R$）的最优策略。总体而言，Q-learning 实用且易于理解，可直接套用各种成熟的回归方法。

注意，这里假设动作空间为**二值**（即 0、1）或**多项**（即 A、B、C、D），目标结局 $R$ 为**连续且非负**，$R$ 越大越好。

## 算法细节

单决策点 Q-learning 主要是一个回归建模问题，核心是找出潜在奖励期望 $R(a)$ 与 $\{\boldsymbol{s},a\}$ 之间的关系。先定义 Q 函数：

$$
Q(\boldsymbol{s},a) = E(R(a)|\boldsymbol{S}=\boldsymbol{s}).
$$

$$
\text{arg max}_{\pi}Q(\boldsymbol{s}_{i},\pi(\boldsymbol{s}_{i})).
$$

## 关键步骤

**策略学习：**

1.  拟合模型 $\hat{Q}(\boldsymbol{s},a,\hat{\boldsymbol{\beta}})$，可直接用现有方法（如 OLS 等）求解；

2.  对每位个体求最优动作 $d^{opt}(\boldsymbol{s}_{i})$，使 $d^{opt}(\boldsymbol{s}_{i}) = \text{arg max}_{a}\hat{Q}(\boldsymbol{s}_{i},a,\hat{\boldsymbol{\beta}})$。

**策略评估：**

1.  基于抽样数据拟合 Q 函数 $\hat{Q}(\boldsymbol{s},a,\hat{\boldsymbol{\beta}})$；

2.  用估计的 Q 函数估计给定方案 $d$ 的价值（即 $V(d)$）：$\hat{E}(R_{i}[d(\boldsymbol{s}_{i})]) = \hat{Q}(\boldsymbol{s}_{i},d(\boldsymbol{s}_{i}),\hat{\boldsymbol{\beta}})$，且 $\hat{V}(d) = \frac{1}{N}\sum_{i=1}^{N}\hat{E}(R_{i}[d(\boldsymbol{s}_{i})])$。

**注** 我们还提供 bootstrap 选项。具体地，对给定策略，利用 bootstrap 重抽样获得该方案价值的估计及相应标准误。每一轮 bootstrap 中，先抽取与原数据等量的样本，再基于该样本拟合 Q 函数，最后据估计的 Q 函数评估给定方案的价值。

## 演示代码

下面展示如何在真实数据上应用该学习器分别进行策略学习与策略评估。

### 1. 策略学习

```python
# import learner
from causaldm._util_causaldm import *
from causaldm.learners.CPL13.disc import QLearning
```

```python
# get the data
S,A,R = get_data(target_col = 'spend', binary_trt = False)
```

```python
#1. specify the model you would like to use
# If want to include all the variable in S and A with no specific model structure, then use "Y~."
# Otherwise, specify the model structure by hand
# Note: if the action space is not binary, use C(A) in the model instead of A
model_info = [{"model": "Y~C(A)*(recency+history)", #default is add an intercept!!!
              'action_space':{'A':[0,1,2]}}]
```

通过指定 model_info，我们假设回归模型为

$$
\begin{aligned}
Q(\boldsymbol{s},a,\boldsymbol{\beta}) &= \beta_{00}+\beta_{01}*recency+\beta_{02}*history\\
&+I(a=1)*\{\beta_{10}+\beta_{11}*recency+\beta_{12}*history\} \\
&+I(a=2)*\{\beta_{20}+\beta_{21}*recency+\beta_{22}*history\}
\end{aligned}
$$

```python
#2. initialize the learner
QLearn = QLearning.QLearning()
#3. train the policy
QLearn.train(S, A, R, model_info, T=1)
```

```python
#4. recommend action
opt_d = QLearn.recommend_action(S).value_counts()
#5. get the estimated value of the optimal regime
V_hat = QLearn.predict_value(S)
print("fitted model:",QLearn.fitted_model[0].params)
print("opt regime:",opt_d)
print("opt value:",V_hat)
```

**解读：** 拟合模型为

$$
\begin{aligned}
Q(\boldsymbol{s},a,\boldsymbol{\beta}) &= 94.20+4.53*recency+0.0005*history\\
&+I(a=1)*\{23.24-4.15*recency+0.0076*history\} \\
&+I(a=2)*\{20.61-4.84*recency+0.0004history\}.
\end{aligned}
$$

因此，估计的最优方案为：

1.  若 $23.24-4.15*recency+0.0076*history<0$ 且 $20.61-4.84*recency+0.0004history<0$，推荐 $A=0$（不发邮件）；

2.  否则，若 $23.24-4.15*recency+0.0076*history>20.61-4.84*recency+0.0004history$，推荐 $A=1$（女士商品邮件）；

3.  否则，推荐 $A=2$（男士商品邮件）。

该估计最优方案的估计价值为 126.49。

```python
# Optional: 
#we also provide a bootstrap standard deviaiton of the optimal value estimation
# Warning: results amay not be reliable
QLearn = QLearning.QLearning()
model_info = [{"model": "Y~C(A)*(recency+history)", #default is add an intercept!!!
              'action_space':{'A':[0,1,2]}}]
QLearn.train(S, A, R, model_info, T=1, bootstrap = True, n_bs = 200)
fitted_params,fitted_value,value_avg,value_std,params=QLearn.predict_value_boots(S)
print('Value_hat:',value_avg,'Value_std:',value_std)
```

**解读：** 基于 200 次 bootstrap 重抽样，‘Value_hat’ 为最优价值的估计，‘Value_std’ 为对应标准误。

#### 2. 策略评估

```python
#1. specify the fixed regime to be tested (For example, regime d = 'No E-Mail' for all subjects)
# !! IMPORTANT： index shold be the same as that of the S
N=len(S)
regime = pd.DataFrame({'A':[0]*N}).set_index(S.index)
#2. evaluate the regime
QLearn = QLearning.QLearning()
model_info = [{"model": "Y~C(A)*(recency+history)", #default is add an intercept!!!
              'action_space':{'A':[0,1,2]}}]
QLearn.train(S, A, R, model_info, T=1, regime = regime, evaluate = True)
QLearn.predict_value(S)
```

**解读：** 在指定模型下，始终不发邮件（$A=0$）方案的估计价值为 116.41。

```python
# Optional: Boostrap
QLearn.train(S, A, R, model_info, T=1, regime = regime, evaluate = True, bootstrap = True, n_bs = 200)
fitted_params,fitted_value,value_avg,value_std,params=QLearn.predict_value_boots(S)
# bootstrap average and the std of estimate value
print('Value_hat:',value_avg,'Value_std:',value_std)
```

**解读：** ‘Value_hat’ 为始终不发邮件方案的 bootstrap 估计价值，‘Value_std’ 为相应的 bootstrap 标准误（在指定模型下）。

## 参考文献

1.  Murphy, S. A. (2005). A generalization error for Q-learning.

2.  Song, R., Wang, W., Zeng, D., & Kosorok, M. R. (2015). Penalized q-learning for dynamic treatment regimens. Statistica Sinica, 25(3), 901.
