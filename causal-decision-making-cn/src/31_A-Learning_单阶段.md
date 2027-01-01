# A-Learning

## 主要思路

A-Learning（优势学习，Advantage Learning）是学习最优方案的主要方法之一，与 Q-learning 类似。但 Q-learning 需要设定回归模型拟合期望结局，而 A-learning 直接对处理与对照之间的对比（contrast）建模，从而直接给出最优决策。例如在**个性化激励**场景中，A-learning 通过建模不同处理间期望投资回报率（$R$）的差异，为每位用户寻找最优激励（$A$）。Q-learning 与 A-learning 的详细比较见 [1]。[1] 主要聚焦二值处理选项，而多处理选项下 A-learning 的完整综述见 [2]。此处沿用 [1] 的算法考虑基于对比的 A-learning；此外 [3] 提出另一种基于遗憾（regret）的 A-learning。对传统 A-learning 的近期扩展，如深度 A-learning [4] 与高维 A-Learning [5]，将陆续补充。总体而言，A-learning 具有双重稳健性，即对模型误设更不敏感、更稳健。

注意，这里假设动作空间为**二值**（即 0、1）或**多项**（即 0、1、2、3、4，按惯例 0 代表对照组），目标结局 $R$ 为**连续且非负**，$R$ 越大越好。

## 算法细节

假设有 $m$ 个选项，动作空间 $\mathcal{A}=\{0,1,\dots,m-1\}$。基于对比的 A-learning 顾名思义，旨在学习并估计每个处理 $j=1,2,\cdots, m-1$ 的对比函数 $C_{j}(\boldsymbol{S})$。此外，若真实值未给定，还需为对照选项（处理 0）的条件期望潜在结局 $Q(\boldsymbol{S},0)$ 以及倾向函数 $\omega(\boldsymbol{S},A)$ 设定模型。详细定义如下。

- Q 函数：

  $$
  Q(\boldsymbol{s},a)=E[R(a)|\boldsymbol{S}=\boldsymbol{s}],
  $$

  或借助后文定义的对比函数 $C_j(\boldsymbol{S})$ 写作

  $$
  Q(\boldsymbol{s},j) = Q(\boldsymbol{s},0) + C_{j}(\boldsymbol{s}),\quad j=0,\dots,m-1.
  $$

- 对比函数（最优 blip-to-zero 函数）

  $$
  C_{j}(\boldsymbol{s})=Q(\boldsymbol{s},j)-Q(\boldsymbol{s},0),\quad j=0,\dots,m-1,
  $$

  其中 $C_{0}(\boldsymbol{s}) = 0$。

- 倾向得分

  $$
  \omega(\boldsymbol{s},a)=P(A=a|\boldsymbol{S}=\boldsymbol{s})
  $$

- 最优方案

  $$
  d^{opt}(\boldsymbol{s})=\arg\max_{j\in\mathcal{A}}C_{j}(\boldsymbol{s})
  $$

设定模型 $C_{j}(\boldsymbol{s},\boldsymbol{\psi}_{j})$、$Q(\boldsymbol{s},0,\boldsymbol{\phi})$ 与 $\omega(\boldsymbol{s},a,\boldsymbol{\gamma})$ 后，A-learning 通过 g-estimation 估计 $\boldsymbol{\psi}_{j}$、$\boldsymbol{\phi}$ 与 $\boldsymbol{\gamma}$。有了 $\hat{\boldsymbol{\psi}}_{j}$，即可直接导出最优决策 $d^{opt}(\boldsymbol{s})$。

## 关键步骤

**策略学习：**

1.  拟合模型 $\omega(\boldsymbol{s},a,\boldsymbol{\gamma})$，可直接用现有方法（如逻辑回归等）求解；

2.  代入 $\hat{\boldsymbol{\gamma}}$，通过联合求解附录 A.1 中的方程估计 $\hat{\boldsymbol{\psi}}_{j}$；

3.  对每位个体求最优动作 $d^{opt}(\boldsymbol{s}_{i})$，使 $d^{opt}(\boldsymbol{s}_{i}) = \arg\max_{j\in\mathcal{A}}C_{j}(\boldsymbol{s}_i,\hat{\boldsymbol{\psi}_{j}})$。

**策略评估：**

1.  基于抽样数据拟合 $\omega(\boldsymbol{s},a,\boldsymbol{\gamma})$、$\hat{Q}(\boldsymbol{s},0,\hat{\boldsymbol{\beta}})$ 与 $\hat{C}_{j}(\boldsymbol{s},\hat{\boldsymbol{\psi}}_{j})$；

2.  用估计函数估计给定方案 $d$ 的价值：$\hat{R}_{i} = \hat{Q}(\boldsymbol{s}_{i},0,\hat{\boldsymbol{\beta}})+I\{d(\boldsymbol{s}_{i})=j\}\hat{C}_{j}(\boldsymbol{s}_i,\hat{\boldsymbol{\psi}}_{j})$，估计价值即 $\hat{R}_{i}$ 的均值。

**注** 我们还提供 bootstrap 选项。对给定策略，利用有放回重抽样得到与原始数据量相同的样本，基于该样本拟合 $Q(\boldsymbol{s},0)$ 与对比函数，再据此估计给定方案的价值及其标准误。

## 演示代码

下面展示如何在真实数据上应用该学习器分别进行策略学习与策略评估。

### 1. 策略学习

```python
# import learner
from causaldm._util_causaldm import *
from causaldm.learners.CPL13.disc import ALearning
```

```python
# get the data
S,A,R = get_data(target_col = 'spend', binary_trt = False)
```

```python
# transform the data into 2d numpy array
R = np.array(R)
S = np.hstack([np.ones((len(S),1)),np.array(S)])# add an intercept column
A = np.array(A)[:, np.newaxis]
```

```python
#1. specify the model you would like to use
model_info = [{'X_prop': [0,1,2], #[0,1,2] here stands for the intercept, recency and history
              'X_q0': [0,1,2],
               'X_C':{1:[0,1,2],2:[0,1,2]},
              'action_space': {'A':[0,1,2]}}] #A in [0,1,2]
```

通过指定 model_info，我们假设如下模型：

$$
\begin{aligned}
Q(\boldsymbol{s},0,\boldsymbol{\phi}) &= \phi_{00}+\phi_{01}*recency+\phi_{02}*history,\\
C_{0}(\boldsymbol{s},\boldsymbol{\psi}_{0}) &= 0\\
C_{1}(\boldsymbol{s},\boldsymbol{\psi}_{1}) &= \psi_{10}+\psi_{11}*recency+\psi_{12}*history,\\
C_{2}(\boldsymbol{s},\boldsymbol{\psi}_{2}) &= \psi_{20}+\psi_{21}*recency+\psi_{22}*history,\\
\omega(\boldsymbol{s},a=j,\boldsymbol{\gamma}) &= \frac{exp(\gamma_{j0}+\gamma_{j1}*recency+\gamma_{j2}*history)}{\sum_{j=0}^{2}exp(\gamma_{j0}+\gamma_{j1}*recency+\gamma_{j2}*history)},
\end{aligned}
$$

其中 $\gamma_{00}=\gamma_{01}=\gamma_{02}=0$。

```python
#2. initialize the learner
ALearn = ALearning.ALearning()
#3. train the policy
ALearn.train(S, A, R, model_info, T=1)
```

```python
# recommend action
opt_d = ALearn.recommend_action(S).value_counts()
# get the estimated value of the optimal regime
V_hat = ALearn.predict_value(S)
print("fitted contrast model:",ALearn.fitted_model['contrast'])
print("opt regime:",opt_d)
print("opt value:",V_hat)
```

**解读：** 拟合的对比模型为

$$
\begin{aligned}
C_{0}(\boldsymbol{s},\boldsymbol{\psi}_{0}) &= 0\\
C_{1}(\boldsymbol{s},\boldsymbol{\psi}_{1}) &= 23.39-4.03*recency+.005*history,\\
C_{2}(\boldsymbol{s},\boldsymbol{\psi}_{2}) &= 21.03-4.71*recency-.003*history,
\end{aligned}
$$

因此，估计的最优方案为：

1.  若 $23.39-4.03*recency+.005*history<0$ 且 $21.03-4.71*recency-.003*history<0$，推荐 $A=0$（不发邮件）；

2.  否则，若 $23.39-4.03*recency+.005*history>21.03-4.71*recency-.003*history$，推荐 $A=1$（女士商品邮件）；

3.  否则，推荐 $A=2$（男士商品邮件）。

该估计最优方案的估计价值为 126.19。

```python
# Optional: 
#we also provide a bootstrap standard deviaiton of the optimal value estimation
# Warning: results amay not be reliable
ALearn = ALearning.ALearning()
model_info = [{'X_prop': [0,1,2], #[0,1,2] here stands for the intercept, recency and history
              'X_q0': [0,1,2],
               'X_C':{1:[0,1,2],2:[0,1,2]},
              'action_space': {'A':[0,1,2]}}] #A in [0,1,2]
ALearn.train(S, A, R, model_info, T=1, bootstrap = True, n_bs = 100)
fitted_params,fitted_value,value_avg,value_std,params=ALearn.predict_value_boots(S)
print('Value_hat:',value_avg,'Value_std:',value_std)
```

**解读：** 基于 bootstrap 重抽样，‘Value_hat’ 为最优策略的估计价值，‘Value_std’ 为相应标准误。

### 2. 策略评估

```python
#1. specify the fixed regime to be tested
# For example, regime d = 0 for all subjects
N=len(S)
regime = pd.DataFrame({'A':[0]*N})
#2. evaluate the regime
ALearn = ALearning.ALearning()
model_info = [{'X_prop': [0,1,2], #[0,1,2] here stands for the intercept, recency and history
              'X_q0': [0,1,2],
               'X_C':{1:[0,1,2],2:[0,1,2]},
              'action_space': {'A':[0,1,2]}}] #A in [0,1,2]
ALearn.train(S, A, R, model_info, T=1, regime = regime, evaluate = True)
ALearn.predict_value(S)
```

**解读：** 在指定模型下，始终不发邮件（$A=0$）方案的估计价值为 116.37。

```python
# bootstrap average and the std of estimate value
ALearn.train(S, A, R, model_info, T=1, regime = regime, evaluate = True, bootstrap = True, n_bs = 200)
fitted_params,fitted_value,value_avg,value_std,params=ALearn.predict_value_boots(S)
print('Value_hat:',value_avg,'Value_std:',value_std)
```

**解读：** ‘Value_hat’ 为始终不发邮件方案的 bootstrap 估计价值，‘Value_std’ 为相应的 bootstrap 标准误（在指定模型下）。

## 参考文献

1.  Schulte, P. J., Tsiatis, A. A., Laber, E. B., & Davidian, M. (2014). Q-and A-learning methods for estimating optimal dynamic treatment regimes. Statistical science: a review journal of the Institute of Mathematical Statistics, 29(4), 640.

2.  Robins, J. M. (2004). Optimal structural nested models for optimal sequential decisions. In Proceedings of the second seattle Symposium in Biostatistics (pp. 189-326). Springer, New York, NY.

3.  Murphy, S. A. (2003). Optimal dynamic treatment regimes. Journal of the Royal Statistical Society: Series B (Statistical Methodology), 65(2), 331-355.

4.  Liang, S., Lu, W., & Song, R. (2018). Deep advantage learning for optimal dynamic treatment regime. Statistical theory and related fields, 2(1), 80-88.

5.  Shi, C., Fan, A., Song, R., & Lu, W. (2018). High-dimensional A-learning for optimal dynamic treatment regimes. Annals of statistics, 46(3), 925.

## A.1

$$
\begin{split}
\begin{aligned}
&\sum_{i=1}^n \frac{\partial C_{j}(\boldsymbol{S}_{i};\boldsymbol{\psi}_{j})}{\partial \boldsymbol{\psi}_{j}}\{\mathbb{I}\{A_{i}=j\}-\omega(\boldsymbol{S}_{i},j;\hat{\boldsymbol{\gamma}})\}\times \Big\{R_i-\sum_{j'=1}^{m-1} \mathbb{I}\{A_{i}=j'\}C_{j'}(\boldsymbol{S}_{i;\boldsymbol{\psi}_{j'}})-Q(\boldsymbol{S}_{i},0;\boldsymbol{\phi})\Big\}=0\\
&\sum_{i=1}^n \frac{\partial Q(\boldsymbol{S}_{i},0;\boldsymbol{\phi})}{\partial \boldsymbol{\phi}}\Big\{R_i-\sum_{j'=1}^{m-1} \mathbb{I}\{A_{i}=j'\}C_{j'}(\boldsymbol{S}_{i};\boldsymbol{\psi}_{j'}) Q(\boldsymbol{S}_{i},0;\boldsymbol{\phi})\Big\}=0
\end{aligned}
\end{split}
$$
