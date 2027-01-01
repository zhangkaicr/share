# A-Learning

## 主要思路

A-Learning，又称优势学习（Advantage Learning），是学习最优治疗方案的主要方法之一，其思路与 Q-learning 相近。不过，Q-learning 需要设定回归模型来拟合结果期望，而 A-learning 直接对「治疗与对照之间的差异」建模，从而直接给出最优决策。以 **个性化激励（Personalized Incentives）** 为例，A-learning 通过刻画不同 treatments 之间期望投资回报率（$R$）的差异，为每个用户寻找最优激励（$A$）。Q-learning 与 A-learning 的详细比较见 [1]；其中 [1] 主要关注二值治疗选项的情形，而多项治疗选项下 A-learning 的完整综述见 [2]。此处遵循 [1] 的算法，考虑基于对比函数（contrast-based）的 A-learning；此外 [3] 还提出了另一种基于遗憾（regret-based）的 A-learning。对传统 A-learning 的一些近期扩展，如深度 A-learning [4] 与高维 A-Learning [5]，将陆续补充。总体而言，A-learning 具有**双重稳健性**：对模型误设不那么敏感，因而更加稳健。

注意，这里假设动作空间为**二值**（即 0、1）或**多项**（即 0、1、2、3、4，按惯例以 0 表示对照组），且关注的结果 $R$ 为**连续且非负**，其中 $R$ 越大越好。

## 算法细节

假设决策点 $t$ 处有 $m_t$ 个选项，相应的动作空间为 $\mathcal{A}_t=\{0,1,\dots,m_t-1\}$。在每个决策点 $t$，基于对比函数的 A-learning 旨在学习并估计对比函数 $C_{tj}(h_{t}), j=1,2,\dots,m_t-1$。这里 $h_{t}=\{\boldsymbol{S}_{1i},A_{1i},\cdots,\boldsymbol{S}_{ti}\}$ 包含截至第 $t$ 步观测到的全部信息。此外，还需为对照选项（治疗 $0$）下的条件期望结果 $Q_t(h_t,0)$ 以及倾向性函数 $\omega(h_{t},a_{t})$ 设定模型。具体定义如下：

- Q 函数：对最后一步 $T$，

  $$
Q_T(h_T,a_{T})=E[R|H_{T}=h_{T}, A_{T}=a_{T}],
$$

  若总步数 $T>1$ 的多阶段情形，对 $t=1,\cdots,T-1$，

  $$
Q_t(h_t,a_{t})=E[V_{t+1}|H_{t}=h_{t}, A_{t}=a_{t}],
$$

  其中

  $$
V_{t}(h_{t}) = \max_{j\in\mathcal{A}_t}Q_{t}(h_t,j)
$$

  或者，利用稍后定义的对比函数 $C_{tj}(h_t)$，

  $$
Q_t(h_t,j) = Q_t(h_t,0) + C_{tj}(h_t),\quad j=0,\dots,m_t-1,\quad t=1,\dots,T.
$$

- 对比函数（相对零治疗的最优 blip 函数）

  $$
C_{tj}(h_t)=Q_t(h_t,j)-Q_t(h_t,0),\quad j=0,\dots,m_t-1,\quad t=1,\dots,T,
$$

  其中 $C_{t0}(h_t) = 0$。

- 倾向得分

  $$
\omega_{t}(h_t,a_t)=P(A_t=a_t|H_t=h_t)
$$

- 最优方案

  $$
d_t^{opt}(h_t)=\arg\max_{j\in\mathcal{A}_t}C_{tj}(h_t)
$$

为求各决策点的最优治疗方案，可采用反向迭代法。

在决策点 $T$，与之前单决策点的做法类似，通过联合求解 A.1 中的方程来估计 $\boldsymbol{\psi}_{Tj}$、$\boldsymbol{\phi}_T$ 与 $\boldsymbol{\gamma}_T$，并据此计算时刻 $T$ 的最优决策。

随后，在决策点 $t=T-1,\dots,1$，采用与决策点 $T$ 相同的技巧，只是把估计方程中的 $R$ 替换为某个伪结果 $\tilde{R}_{t+1,i}$，使得：

$$
\tilde{R}_{ti}=\tilde{R}_{t+1,i}+\max_{j=0,\dots,m_t-1}C_{tj}(h_{ti},\hat{\boldsymbol{\psi}}_{tj})-\sum_{j=1}^{m_k-1}\mathbb{I}\{A_{ti}=j\}C_{tj}(h_{ti},\hat{\boldsymbol{\psi}}_{tj}),
$$

其中 $\tilde{R}_{T+1,i} = R_{i}$。

对 $t=T-1,\cdots,1$ 迭代估计 $\boldsymbol{\psi}_{tj}$、$\boldsymbol{\phi}_t$ 与 $\boldsymbol{\gamma}_t$，时刻 $t$ 的最优决策 $d^{opt}_{t}(h_{ti})$ 计算为

$$
d^{opt}_{t}(h_{ti})=\arg\max_{j=0,\dots,m_t-1} C_{tj}(h_{ti};\hat{\boldsymbol{\psi}}_{tj}).
$$

## 关键步骤

**策略学习：**

1.  在最终决策点 $t=T$，拟合模型 $\omega_{T}(h_{T},a,\hat{\boldsymbol{\gamma}}_{T})$，并通过联合求解 A.2 中的方程估计 $\boldsymbol{\psi}_{Tj}$、$\boldsymbol{\phi}_{T}$；

2.  对每个个体 $i$，计算伪结果 $\tilde{R}_{Ti}$ 及最优动作 $a_{Ti}$；

3.  对决策点 $t = T-1,\cdots, 1$：

    1.  拟合模型 $\omega_{t}(h_{t},a,\hat{\boldsymbol{\gamma}}_{t})$，并以伪结果 $\tilde{R}_{t+1}$ 联合求解 A.2 中的方程，估计 $\boldsymbol{\psi}_{tj}$、$\boldsymbol{\phi}_{t}$；

    2.  对每个个体 $i$，计算伪结果 $\tilde{R}_{ti}$ 及最优动作 $d_t^{opt}(h_ti)$；

**策略评估：**
我们采用与策略学习中相同的反向迭代。但这里每一轮的伪结果并非 Q 值的最大值；相反，决策点 $t$ 处的伪结果定义如下：

$$
\tilde{R}_{ti}=\tilde{R}_{t+1,i}+C_{tj*}(h_{ti},\hat{\boldsymbol{\psi}}_{tj*})-\sum_{j=1}^{m_k-1}\mathbb{I}\{A_{ti}=j\}C_{tj}(h_{ti},\hat{\boldsymbol{\psi}}_{tj}),
$$

其中 $j*=d(H_{ti})$，$d$ 是待评估的固定方案。策略的估计价值为 $\tilde{R}_{1}$ 的均值。

**注**：我们还提供了 bootstrap 选项。具体而言，对给定策略，利用 bootstrap 重抽样得到该方案的估计价值及相应的估计标准误。

## 演示代码

下面展示如何在真实数据上应用该学习器，分别进行策略学习与策略评估。

### 1. 策略学习

```python
# A demo with code on how to use the package
from causaldm.learners.CPL13.disc import ALearning
from causaldm.test import shared_simulation
import numpy as np
```

```python
import numpy as np
import pandas as pd
dataMDP = pd.read_csv("dataMDP_feasible.txt", sep=',')
R = np.array(dataMDP['Y'])
S = np.hstack([np.ones((len(R),1)),np.array(dataMDP[['CD4_0','CD4_6','CD4_12']])])
A = np.array(dataMDP[['A1','A2','A3']])
```

```python
ALearn = ALearning.ALearning()
model_info = [{'X_prop': list(range(2)),
              'X_q0': list(range(2)),
               'X_C':{1:list(range(2))},
              'action_space': {'A1':[0,1]}},
             {'X_prop': list(range(3)),
              'X_q0': list(range(3)),
               'X_C':{1:list(range(3))},
              'action_space': {'A2':[0,1]}},
             {'X_prop': list(range(4)),
              'X_q0': list(range(4)),
               'X_C':{1:list(range(4))},
              'action_space': {'A3':[0,1]}}]
# train the policy
ALearn.train(S, A, R, model_info, T=3)
```

```python
# recommend action
opt_d = ALearn.recommend_action(S).head()
# get the estimated value of the optimal regime
V_hat = ALearn.predict_value(S)
print("fitted contrast model:",ALearn.fitted_model['contrast'])
print("opt regime:",opt_d)
print("opt value:",V_hat)
```

```python
# Optional: we also provide a bootstrap standard deviaiton of the optimal value estimation
# Warning: results amay not be reliable
ALearn = ALearning.ALearning()
model_info = [{'X_prop': list(range(2)),
              'X_q0': list(range(2)),
               'X_C':{1:list(range(2))},
              'action_space': {'A1':[0,1]}},
             {'X_prop': list(range(3)),
              'X_q0': list(range(3)),
               'X_C':{1:list(range(3))},
              'action_space': {'A2':[0,1]}},
             {'X_prop': list(range(4)),
              'X_q0': list(range(4)),
               'X_C':{1:list(range(4))},
              'action_space': {'A3':[0,1]}}]
ALearn.train(S, A, R, model_info, T=3, bootstrap = True, n_bs = 100)
fitted_params,fitted_value,value_avg,value_std,params=ALearn.predict_value_boots(S)
print('Value_hat:',value_avg,'Value_std:',value_std)
##estimated contrast model at t = 0
print('estimated_contrast:',params[0]['contrast'])
```

### 2. 策略评估

```python
#specify the fixed regime to be tested
# For example, regime d = 0 for all subjects
N, p = S.shape
ALearn = ALearning.ALearning()
# regime should be in the same format as A, which is a dict
regime = pd.DataFrame({'A1':np.array([0]*N),'A2':np.array([0]*N),'A3':np.array([0]*N)})
model_info = [{'X_prop': list(range(2)),
              'X_q0': list(range(2)),
               'X_C':{1:list(range(2))},
              'action_space': {'A1':[0,1]}},
             {'X_prop': list(range(3)),
              'X_q0': list(range(3)),
               'X_C':{1:list(range(3))},
              'action_space': {'A2':[0,1]}},
             {'X_prop': list(range(4)),
              'X_q0': list(range(4)),
               'X_C':{1:list(range(4))},
              'action_space': {'A3':[0,1]}}]
ALearn.train(S, A, R, model_info, T=3, regime = regime, evaluate = True)
ALearn.predict_value(S)
```

```python
# bootstrap average and the std of estimate value
ALearn.train(S, A, R, model_info, T=3, regime = regime, evaluate = True, bootstrap = True, n_bs = 200)
fitted_params,fitted_value,value_avg,value_std,params=ALearn.predict_value_boots(S)
print('Value_hat:',value_avg,'Value_std:',value_std)
```

## 参考文献

1.  Schulte, P. J., Tsiatis, A. A., Laber, E. B., & Davidian, M. (2014). Q-and A-learning methods for estimating optimal dynamic treatment regimes. *Statistical science: a review journal of the Institute of Mathematical Statistics*, 29(4), 640.

2.  Robins, J. M. (2004). Optimal structural nested models for optimal sequential decisions. In *Proceedings of the second seattle Symposium in Biostatistics* (pp. 189-326). Springer, New York, NY.

3.  Murphy, S. A. (2003). Optimal dynamic treatment regimes. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 65(2), 331-355.

4.  Liang, S., Lu, W., & Song, R. (2018). Deep advantage learning for optimal dynamic treatment regime. *Statistical theory and related fields*, 2(1), 80-88.

5.  Shi, C., Fan, A., Song, R., & Lu, W. (2018). High-dimensional A-learning for optimal dynamic treatment regimes. *Annals of statistics*, 46(3), 925.

## A.1

$$
\begin{split}

\begin{aligned}

&\sum_{i=1}^n \left[\frac{\partial C_{Tj}(H_{Ti};\boldsymbol{\psi}_{Tj})}{\partial \psi_{Tj}}\{\mathbb{I}\{A_{Ti}=j\}-\omega_T(H_{Ti},j;\boldsymbol{\gamma}_T)\}\times \Big\{R_i-\sum_{j'=1}^{m_T-1} \mathbb{I}\{A_{Ti}=j'\}C_{Tj'}(H_{Ti};\boldsymbol{\psi}_{Tj'})-Q_T(H_{Ti},0;\boldsymbol{\phi}_{T})\Big\}\right]=0\\

&\sum_{i=1}^n \left[\frac{\partial Q_T(H_{Ti},0;\boldsymbol{\phi}_T)}{\partial \boldsymbol{\phi}_T}\Big\{R_i-\sum_{j'=1}^{m_T-1} \mathbb{I}\{A_{Ti}=j'\}C_{Tj'}(H_{Ti};\boldsymbol{\psi}_{Tj'})-Q_T(H_{Ti},0;\boldsymbol{\phi}_{T})\Big\}\right]=0\\

&\sum_{i=1}^n \left[\frac{\partial \omega_T(H_{Ti},j;\boldsymbol{\gamma}_T)}{\partial \boldsymbol{\gamma}_T}\Big\{R_i-\sum_{j'=1}^{m_T-1} \mathbb{I}\{A_{Ti}=j'\}C_{Tj'}(H_{Ti};\boldsymbol{\psi}_{Tj'})-Q_T(H_{Ti},0;\boldsymbol{\phi}_{T})\Big\}\right]=0

\end{aligned}

\end{split}
$$

## A.2

$$
\begin{split}

\begin{aligned}

&\sum_{i=1}^n \left[\frac{\partial C_{tj}(H_{ti};\boldsymbol{\psi}_{tj})}{\partial \boldsymbol{\psi}_{tj}}\{\mathbb{I}\{A_{ti}=j\}-\omega_T(H_{ti},j;\boldsymbol{\gamma}_t)\}\times \Big\{\tilde{R}_{t+1,i}-\sum_{j'=1}^{m_t-1} \mathbb{I}\{A_{ti}=j'\}C_{tj'}(H_{ti};\boldsymbol{\psi}_{tj'})-Q_t(H_{ti},0;\boldsymbol{\phi}_{t})\Big\}\right]=0\\

&\sum_{i=1}^n \left[\frac{\partial Q_t(H_{ti},0;\boldsymbol{\phi}_t)}{\partial \boldsymbol{\phi}_t}\Big\{\tilde{R}_{t+1,i}-\sum_{j'=1}^{m_t-1} \mathbb{I}\{A_{ti}=j'\}C_{tj'}(H_{ti};\boldsymbol{\psi}_{tj'})-Q_t(H_{ti},0;\boldsymbol{\phi}_{t})\Big\}\right]=0\\

&\sum_{i=1}^n \left[\frac{\partial \omega_t(H_{ti},j;\boldsymbol{\gamma}_t)}{\partial \boldsymbol{\gamma}_t}\Big\{\tilde{R}_{t+1,i}-\sum_{j'=1}^{m_t-1} \mathbb{I}\{A_{ti}=j'\}C_{tj'}(H_{ti};\boldsymbol{\psi}_{tj'})-Q_t(H_{ti},0;\boldsymbol{\phi}_{t})\Big\}\right]=0

\end{aligned}

\end{split}
$$
