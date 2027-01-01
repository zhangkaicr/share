# **双重差分（Difference in Difference）**

## 背景

双重差分（difference-in-difference, DiD）是一种准实验方法，用于度量处理组与对照组之间结局随时间的变化差异。过去数十年间，DiD 在经济学与统计学中得到广泛研究。

考虑一个营销例子：决策者希望评估广告干预对增量总销售额的效应。传统 DiD 方法假定数据分为处理组与对照组，只有处理组消费者可能接受干预。

处理前时期，所有消费者均未接触干预；处理后时期，只有处理组消费者受到干预。

```python
from IPython import display
display.Image("CEL-DiD.png")
```

上图中，绿色实线表示对照组观测到的结局，紫色实线（连同处理前时期的橙色虚线）表示处理组观测到的结局。DiD 方法的本质建立在**平行趋势假设**之上：即若处理组数据始终未接受处理，其结局趋势（上图中橙线所示）将与对照组相同。

DiD 的目标是估计一项干预随时间推移的处理效应。

## 定义

在面板数据语境下，定义 $Y_t(d)$ 为在阶段 $T=t$ 接受处理 $D=d$ 时会观测到的潜在结局。

我们关注的问题是识别并估计干预 $D$ 对处理组的平均处理效应：

$$
ATT_t = \mathbb{E}[Y_t(1)-Y_t(0)|D=1].
$$

处理组上的异质性处理效应可类似定义为

$$
\tau_t(s) = \mathbb{E}[Y_t(1)-Y_t(0)|D=1,S=s],
$$

其中还以协变量 $S=s$ 为条件，以表示个体化处理效应。

对于处理组单元，我们可以从接受处理后的观测数据中估计 $\mathbb{E}[Y_t(1)|D=1]$（在即将介绍的 SUTVA 假设下）。估计 ATT 的难点在于反事实 $\mathbb{E}[Y_t(0)|D=1]$ 的估计，即需要回答：「若一个接受处理的单元当初未接受处理，其潜在结果会是什么？」

DiD 的核心思想是：可以利用对照组单元的信息，即寻找在处理前后均未接受处理的相似单元，来构造 $\mathbb{E}[Y_t(0)|D=1]$ 的估计量。为此，除 SUTVA 外还需若干假设，以保证处理组与对照组之间的相似性可以「迁移」。

## 假设

- `SUTVA`：$Y_t=dY_t(1) + (1-d) Y_t(0)$，$\forall d\in \{0,1\}$

- `外生性`：协变量 $S$ 不受分配给个体的处理影响，即对任意 $d\in\{0,1\}$ 有 $S(d)=S$。

- `NEPT`：处理对处理前人群无效应（No Effect on the Pre-Treated population），即 $\tau_0(s)=0,$ $\forall s\in\mathcal{S}$。

- `平行趋势`：处理组与对照组的结局遵循相同趋势，即

$$
\begin{aligned}
\mathbb{E}[Y_1(0)|S_i=s,D=1]- \mathbb{E}[Y_1(0)|S_i=s,D=0]=\mathbb{E}[Y_0(0)|S_i=s,D=1]- \mathbb{E}[Y_0(0)|S_i=s,D=0]
\end{aligned}
$$

## 估计

处理组上的异质性处理效应可由下式估计：

$$
\tau_1(s) = \mathbb{E}[Y_1|S=s,D=1]-\mathbb{E}[Y_1|S=s,D=0]-\mathbb{E}[Y_0|S=s,D=1]+\mathbb{E}[Y_0|S=s,D=0]
$$

「双重差分」之名即来自该表达式：先分别求处理组与对照组在处理后与处理前的差异，再对这两个差异作差。

## 演示

本节通过一个简单数据集估计随时间变化的个体化处理效应。该数据来自 [Card and Krueger (1994)](https://davidcard.berkeley.edu/papers/njmin-aer.pdf)，旨在研究州内最低工资上调对就业的影响。

```python
# this is the demo for panel data
# https://www.kaggle.com/code/harrywang/difference-in-differences-in-python/input
# https://www.kaggle.com/datasets/parulpandey/covid19-clinical-trials-dataset
# https://www.kaggle.com/code/sandhyakrishnan02/econometric-analysis-of-panel-data-using-r/input
# employment: https://www.kaggle.com/datasets/harrywang/propensity-score-matching?resource=downloa
```

数据集共 384 行，每行代表新泽西州或宾夕法尼亚州的一家快餐店。1992 年 4 月 1 日，新泽西州将州最低工资从 $\$$4.25 上调至 $\$$5.05，而宾夕法尼亚州维持在 $\$$4.25。对每家公司，记录了 2 月（新政策实施前）与 11 月（新政策实施后）的员工总数。

```python
# load the data
import numpy as np
import pandas as pd
from causaldm.learners.CEL.Panel import _env_getdata_Panel
data_employment = _env_getdata_Panel.get_employment_CEL()
data_employment.head()
```

```python
n_PA = len(data_employment[data_employment.state == 0])
n_NJ = len(data_employment[data_employment.state == 1])
n_PA, n_NJ
```

```python
# calculate the estimated 
Y_PA_feb = round(data_employment[data_employment.state == 0].total_emp_feb.sum()/n_PA,2)
Y_PA_nov = round(data_employment[data_employment.state == 0].total_emp_nov.sum()/n_PA,2)
Y_NJ_feb = round(data_employment[data_employment.state == 1].total_emp_feb.sum()/n_NJ,2)
Y_NJ_nov = round(data_employment[data_employment.state == 1].total_emp_nov.sum()/n_NJ,2)
Y_PA_feb, Y_PA_nov, Y_NJ_feb, Y_NJ_nov
```

三列的定义：

- `State`：PA(0) 与 NJ(1)

- `total_emp_feb`：1992 年 2 月员工总数

- `total_emp_nov`：1992 年 11 月员工总数

本例中，我们将新泽西州餐馆定义为处理组，宾夕法尼亚州餐馆定义为对照组。先看对照组（PA 餐馆）：平均员工数 2 月为 23.38，11 月变为 21.1，得

$$
\hat{\mathbb{E}}[Y_1|D=0]-\hat{\mathbb{E}}[Y_0|D=0] = 21.1 - 23.38 = -2.28.
$$

类似地，处理组（NJ 餐馆）平均员工数 2 月为 20.43，11 月变为 20.9，得

$$
\hat{\mathbb{E}}[Y_1|D=0]-\hat{\mathbb{E}}[Y_0|D=0] = 20.9 - 20.43 = 0.47.
$$

（注：原文第二式条件写作 $D=0$，按语境应为 $D=1$。）

按双重差分表达式，州最低工资上调对就业有正向影响，平均处理效应估计为

$$
\hat{\tau} = \hat{\mathbb{E}}[Y_1|D=1]-\hat{\mathbb{E}}[Y_1|D=0]-\hat{\mathbb{E}}[Y_0|D=1]+\hat{\mathbb{E}}[Y_0|D=0] =  0.47 - (-2.28) = 2.75.
$$

## 时变 ATT

记号：

- $G_i\in\{0,1\}$：状态指示变量，表示单元 $i$ 属于对照组还是处理组；

- $T_i\in\{0,1\}$：观测时间指示，$T_i=0$ 若 $0\leq t\leq T_0$，$T_i=1$ 若 $T_0+1\leq T_i\leq T_0+T_1$。

若单元 $i$ 来自处理组则 $G_i=1$，来自对照组则 $G_i=0$。类似地，若单元处于处理后时期则 $T_i=1$，处理前时期则 $T_i=0$。观测结局为

$$
Y_i = (1-G_iT_i)\cdot Y_i(0) + G_iT_i\cdot Y_i(1),
$$

其中 $Y_i(a)$ 表示在动作 $A=a$ 下会观测到的潜在结果。

$m$ 个处理单元在处理时点前后平均结局之差为

$$
D_{\text{tr}} = \frac{1}{m} \sum_{i=1}^m\Big[\frac{1}{T_1}\sum_{t=T_0+1}^{T_0+T_1} Y_{i,t}-\frac{1}{T_0} \sum_{t=1}^{T_0} Y_{i,t}\Big]
$$

类似地，$n$ 个对照单元在处理时点前后平均结局之差为

$$
D_{\text{co}} = \frac{1}{n} \sum_{i=m+1}^{m+n}\Big[\frac{1}{T_1}\sum_{t=T_0+1}^{T_0+T_1} Y_{i,t}-\frac{1}{T_0}\sum_{t=1}^{T_0} Y_{i,t}\Big]
$$

在平行趋势假设下，我们可以减去并非由处理干预引起的变化：

$$
\hat{\Delta} = D_{\text{tr}} - D_{\text{co}} = \frac{1}{m} \sum_{i=1}^m\Big[\frac{1}{T_1}\sum_{t=T_0+1}^{T_0+T_1} Y_{i,t}-\frac{1}{T_0} \sum_{t=1}^{T_0} Y_{i,t}\Big] - \frac{1}{n} \sum_{i=m+1}^{m+n}\Big[\frac{1}{T_1}\sum_{t=T_0+1}^{T_0+T_1} Y_{i,t}-\frac{1}{T_0}\sum_{t=1}^{T_0} Y_{i,t}\Big].
$$

# 参考文献

1.  Lechner, Michael. “The estimation of causal effects by difference-in-difference methods.” Foundations and Trends® in Econometrics 4.3 (2011): 165-224.

2.  Goodman-Bacon, Andrew. “Difference-in-differences with variation in treatment timing.” Journal of Econometrics 225.2 (2021): 254-277.
