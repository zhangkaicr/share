# 平均处理效应（ATE）估计

平均处理效应（average treatment effect, ATE）是用于比较随机实验、政策干预评估与医学试验中不同处理（或干预）的指标。如预备知识所述，它旨在估计处理组与对照组之间某一奖励函数的差异。在潜在结果框架下，或按强化学习文献中的 do 算子记号，我们的主要目标是估计并推断

$$
\text{ATE} = \mathbb{E}[R^*(1) - R^*(0)] = \mathbb{E}[ R|do(A=1)] -  \mathbb{E}[ R|do(A=0)].
$$

## 假设

在因果推断的三个常用假设下，我们可以从观测数据中识别（或一致估计）潜在结果 $\{R(0),R(1)\}$。这三个假设是：1) 一致性，2) 无未测量混杂（NUC），3) 正性假设。

- **SUTVA（稳定单元处理值假设，或一致性假设）**

$$
R_i = R_i^*(1) A_i + R_i^*(0) (1-A_i), i = 1, \cdots, n.
$$

即样本中第 $i$ 个接受处理 $A_i$ 的个体实际观测到的响应 $R_i$，等于该分配处理下的潜在结果，而不依赖于分配处理所采用的具体实验条件。该假设还表明总体中个体间不存在干扰，即任何个体的观测响应不受其他个体响应的影响。

- **NUC（无未测量混杂假设，或强可忽略性）**

$$
\{R^*(0), R^*(1)\} \perp\!\!\!\perp A|S
$$

我们无法利用观测研究中的数据证实或证伪这一假设。然而，若我们相信 $X$ 包含了关于处理分配的全部相关信息，则作出上述假设是合理的。

- **正性假设（Positivity Assumption）**

$$
0 < P(A=1|S=s) < 1
$$

该假设保证对于处理组 $1$ 中的任一给定个体，都能在处理组 $0$ 中找到相似个体，反之亦然。

需要指出，这三个假设是因果推断与个体化治疗方案文献中的常见设定 [1]。此外，在随机化研究中，行为策略通常是与 $s$ 无关的严格正函数，因此 NUC 与正性假设自动成立。

## 识别

基于上述三个假设，我们可将 ATE 改写为观测数据的函数，推导如下：

$$
\begin{aligned}
\mathbb{E}_{R^*(1)}[R^*(1)] &= \mathbb{E}_S[\mathbb{E}_{R^*(1)}[R^*(1)|S]] \quad \text{(全期望公式)} \\
&= \mathbb{E}_S[\mathbb{E}_{R^*(1)}[R^*(1)| S,A=1]] \quad \text{(NUC: $\{R^*(0), R^*(1)\} \perp\!\!\!\perp A|S$)}\\ 
&= \mathbb{E}_S[\mathbb{E}_{R}[R|S,A=1]] \quad\quad \text{(SUTVA: $R_i = R_i^*(1) A_i + R_i^*(0) (1-A_i)$)}
\end{aligned}
$$

类似地，可得 $E_{R^*(0)}[R^*(0)] = E_S[E_{R}\{R|A=0, S\}]$。因此，平均因果处理效应可写为

$$
\begin{aligned}
\text{ATE} = \mathbb{E}_S[\mathbb{E}_{R}[R|S,A=1]] - \mathbb{E}_S[\mathbb{E}_{R}[R| S,A=0]]
\end{aligned}
$$

其中右端已去掉潜在结果记号，因而可仅由观测数据识别。

## 估计

本节介绍 ATE 估计中广泛使用的三类估计量：直接方法（direct method, DM）、重要性采样估计量（importance sampling, IS）与双重稳健估计量（doubly robust, DR）。

### 1. 直接方法

估计平均处理效应的第一种途径，是基于识别结果直接拟合模型，亦称结果回归模型。

具体地，可对 $E[R| S,A] = \mu(S, A;\gamma)$ 设定模型，并通过最小二乘或任意机器学习工具估计参数 $\gamma$。于是 ATE 的 DM 估计量为

$$
\begin{aligned}
\widehat{\text{ATE}}_{\text{DM}} = \frac{1}{n}\sum_{i=1}^n \{\mu(S_i, 1;\hat{\gamma}) - \mu(S_i, 0; \hat{\gamma})\}
\end{aligned}
$$

这一具体估计流程（后文将详述）等价于实施 S-learner 并对全部异质性处理效应求平均以得到 ATE。若对 $A=1$ 与 $A=0$ 分别拟合回归模型，则相应的 HTE 估计方法即为 T-learner。我们将在下一节详细讨论。

接下来，我们在 MovieLens 数据集上实现直接方法，向读者展示详细的 ATE 估计流程。

```python
# import related packages
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt;
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
import os
from causaldm.learners.CEL.Single_Stage import _env_getdata_CEL

# Get the MovieLens data
MovieLens_CEL = _env_getdata_CEL.get_movielens_CEL()
MovieLens_CEL.pop(MovieLens_CEL.columns[0])

# Remove irrelevant columns
MovieLens_CEL = MovieLens_CEL[MovieLens_CEL.columns.drop(['Comedy','Action', 'Thriller', 'Sci-Fi'])]
MovieLens_CEL
```

```python
n = len(MovieLens_CEL) 
userinfo_index = np.array([3,5,6,7,8,9,10])
SandA = MovieLens_CEL.iloc[:, np.array([3,4,5,6,7,8,9,10])]
```

```python
# S-learner
np.random.seed(0)
S_learner = GradientBoostingRegressor(max_depth=5)
S_learner.fit(SandA, MovieLens_CEL['rating'])
```

```python
SandA_all1 = SandA.copy()
SandA_all0 = SandA.copy()
SandA_all1.iloc[:,1]=np.ones(n)
SandA_all0.iloc[:,1]=np.zeros(n)

ATE_DM = np.sum(S_learner.predict(SandA_all1) - S_learner.predict(SandA_all0))/n
```

```python
ATE_DM
```

即人们更倾向于给剧情片而非科幻片打更高分。直接方法给出的期望评分差为 0.356。

### 2. 重要性采样估计量

第二类估计量称为重要性采样（IS）估计量，在因果推断文献中亦称逆倾向得分加权（IPW）与增广逆倾向得分加权（AIPW）。

在继续之前，先定义倾向得分：

$$
\begin{aligned}
\pi(S) = P(A=1|S).
\end{aligned}
$$

在仅有两种处理的情形下，它表示作为协变量函数的接受其中一种处理的倾向。倾向得分的一个吸引人之处在于：在 `SUTVA` 与 `强可忽略性` 假设下，有

$$
\{R^*(1), R^*(0)\} \perp\!\!\!\perp A|\pi(S)
$$

在某些情形下，若难以拟合 $E[R|S,A]$ 的结果回归模型且 $S$ 可能高维，则可基于上述结果改为拟合 $E[R|\pi(S),A]$ 模型。

IPW 的动机如下：对基线协变量为 $S$ 的个体，接受处理 $1$ 的倾向（概率）为 $\pi(S)$，因此样本中协变量为 $X_i$ 且实际接受处理 1 的每个个体，都要以 $1/\pi(S_i)$ 加权，使其响应不仅代表自己，也代表那些未接受处理 1 的相似个体。更严格地，我们可以证明 $\frac{AR}{\pi(S)}$ 是 $E[R^*(1)]$ 的无偏估计量。这由正性假设出发可得：

$$
\begin{aligned}
\mathbb{E}_{R^*(1)}[R^*(1)] &= \mathbb{E}_{R^*(1)}\left[\mathbb{E}_{S,A}\bigg\{\frac{A}{\pi(S)}\Big| S\bigg\}R^*(1)\right] \quad \text{($\mathbb{E}_{S,A}\bigg\{\frac{A}{\pi(S)}\Big| S\bigg\}=1$)}\\
&= \mathbb{E}_{S}\left[\mathbb{E}_{A,R^*(1)}\bigg\{\frac{A*R^*(1)}{\pi(S)}\Big|S\bigg\}\right] \quad  \text{(NUC: $\{R^*(1), R^*(0)\} \perp\!\!\!\perp A|\pi(S)$)}\\ 
&= \mathbb{E}_{A,R^*(1),S}\left[\frac{A*R^*(1)}{\pi(S)}\right] \quad \text{(全期望公式)}\\
&= \mathbb{E}_{A,R,S}\left[\frac{A*R}{\pi(S)}\right] \quad \text{(SUTVA: $R_i = R_i^*(1) A_i + R_i^*(0) (1-A_i)$)}
\end{aligned}
$$

类似地，交换处理（$A=1$）与对照（$A=0$）的角色，有

$$
\begin{aligned}
\mathbb{E}_{R^*(0)}[R*(0)] = \mathbb{E}_{A,R,S}\left[\frac{(1-A)R}{1-\pi(S)} \right].
\end{aligned}
$$

于是，用于估计 ATE 的 IS（或 IPW）估计量为

$$
\begin{aligned}
\widehat{\text{ATE}}_{\text{IS}} =\frac{1}{n}\sum_{i=1}^n \left\{\frac{A_iR_i}{\hat\pi(S_i)}  - \frac{(1-A_i)R_i}{1-\hat\pi(S_i)}  \right\}.
\end{aligned}
$$

```python
# propensity score model fitting
from sklearn.linear_model import LogisticRegression

ps_model = LogisticRegression()
ps_model.fit(MovieLens_CEL.iloc[:, userinfo_index],  MovieLens_CEL['Drama'])
```

```python
pi_S = ps_model.predict_proba(MovieLens_CEL.iloc[:, userinfo_index])
ATE_IS = np.sum((MovieLens_CEL['Drama']/pi_S[:,1] - (1-MovieLens_CEL['Drama'])/pi_S[:,0])*MovieLens_CEL['rating'])/n
```

```python
ATE_IS
```

观看 `Drama` 的期望评分比观看 `Sci-Fi` 高 0.356 分。

### 3. 双重稳健估计量

第三类估计量是双重稳健（DR）估计量。基本上，DR 将 DM 与 IS 估计量结合起来，对模型误设更为稳健。

$$
\begin{aligned}
\widehat{\text{ATE}}_{\text{DR}} = \frac{1}{n}\sum_{i=1}^n \left\{\mu(S_i,1;\hat{\gamma})- \mu(S_i,0;\hat{\gamma})+\frac{A_i(R_i - \mu(S_i,1;\hat{\gamma}))}{\hat{\pi}(S_i)}  - \frac{(1-A_i)(R_i-\mu(S_i,0;\hat{\gamma}))}{1-\hat{\pi}(S_i)} \right\}.
\end{aligned}
$$

更具体地说，右端前两项构成直接估计量，后两项作为增广项，用于修正结果回归模型带来的偏倚。只要结果回归模型或倾向得分模型中至少有一个设定正确，即可证明 $\widehat{\text{ATE}}_{\text{DR}}$ 具有相合性。

在某些温和的熵条件或样本分割下，当 $\hat{\mu}$ 与 $\hat{\pi}$ 的收敛速率均至少达到 $o(n^{-1/4})$ 时，DR 估计量还是半参数有效估计量。细节参见 Chernozhukov 等 2018 [2]。

```python
np.sum(MovieLens_CEL['Drama']*(MovieLens_CEL['rating']-S_learner.predict(SandA_all1))/pi_S[:,1] - (1-MovieLens_CEL['Drama'])*(MovieLens_CEL['rating']-S_learner.predict(SandA_all0))/pi_S[:,0])/n
```

```python
# combine the DM estimator and IS estimator
ATE_DR = ATE_DM + np.sum(MovieLens_CEL['Drama']*(MovieLens_CEL['rating']-S_learner.predict(SandA_all1))/pi_S[:,1] - (1-MovieLens_CEL['Drama'])*(MovieLens_CEL['rating']-S_learner.predict(SandA_all0))/pi_S[:,0])/n
ATE_DR
```

经双重稳健流程修正偏倚后，`Drama` 的期望评分比 `Sci-Fi` 略高一些。

## 参考文献

1.  Zhang, B., A. A. Tsiatis, E. B. Laber, and M. Davidian (2013). Robust estimation of optimal dynamic treatment regimes for sequential treatment decisions. Biometrika 100 (3), 681–694.

2.  Chernozhukov, V., D. Chetverikov, M. Demirer, E. Duflo, C. Hansen, W. Newey, and J. Robins (2018). Double/debiased machine learning for treatment and structural parameters.
