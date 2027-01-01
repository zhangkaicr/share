# **合成控制（Synthetic Control）**

# 背景

与双重差分（DiD）方法不同，当数据集中对照单元与处理单元数量显著失衡时，合成控制是常用技术。DiD 方法通常要求处理组与对照组高度可比，以确立关键的「平行趋势」假设；但当数据集中处理单元数量很少、甚至只有一个时（往往受数据收集或经费限制），该假设便难以满足。此时，合成控制旨在对对照组中丰富的信息重新加权，为处理单元的反事实估计提供另一种视角。

为说明合成控制的基本思想，假设共有 $N$ 个单元、$T$ 个时期，记 $Y_{it}$ 为单元 $i$ 在时期 $t$ 的结局。不失一般性，假设前 $N_{\text{tr}}$ 个单元属于处理组，自时期 $T_0+1$ 起接受处理；其余 $N_{\text{co}} := N-N_{\text{tr}}$ 个单元属于对照组，在任何时期都不可能接触处理。

# 算法

合成控制方法包含两个主要步骤：

**步骤 1：** 计算权重 $\hat{\omega}_i^{\text{sdid}}$，使对照单元的结局在处理前趋势与处理单元对齐；

$$
\hat{Y}_{it} = \hat{\omega}_{i0} + \sum_{j=N_{\text{co}}+1}^{N}\hat{\omega}_{ij} Y_{jt}, \qquad \forall i\in\{1,\dots, N_{\text{tr}}\}, \forall t\in \{1,\dots,T\},
$$

其中

$$
\hat{\omega}_i = \arg\min_{\omega} \sum_{1\leq t\leq T_0} \bigg(Y_{it} - \omega_{i0} -\sum_{j=1}^{N_{\text{co}}} \omega_{ij} Y_{jt}\bigg)^2
$$

**步骤 2：** 利用该权重估计因果效应分析中处理后的反事实结果。

# 演示

下面使用 [Abadie-Diamond-Hainmueller 加州吸烟数据](https://www.tandfonline.com/doi/abs/10.1198/jasa.2009.ap08746?casa_token=aNT_5z3JHO0AAAAA:vyxa3Kh7WQsLZ0w5CzcvyiV-YvIJHO8kJOgYkfM14zIipcgSLxEJXN2Fr0BCpJax3xihcqbCt9S1) 说明如何用合成控制计算处理组平均处理效应。

该数据集中，我们的目标是研究加州 1988 年实施的大型烟草控制项目 Proposition 99 的效应。通常按 1970 至 2000 年的年度烟草消费量评估，共 $N=39$ 个州（含加州）。因此数据集含 $N = 39$ 个单元，对照组 $N_{\text{co}} = 38$ 个州，处理组仅 1 个单元（$N_{\text{tr}} = 1$，即加州），处理自第 $19$ 期开始。

```python
# load the data
# california smoking data: https://github.com/susanathey/MCPanel/blob/master/tests/examples_from_paper/california/smok_outcome.csv
import numpy as np
import pandas as pd
smoke_X = pd.read_csv('smoke_covariates.csv', header = None)
smoke_A = pd.read_csv('smoke_treatment.csv', header = None)
smoke_R = pd.read_csv('smoke_outcome.csv', header = None)

smoke_R.index = list(np.linspace(1970,2000,31).astype(int).astype(str))
smoke_A.index = list(np.linspace(1970,2000,31).astype(int).astype(str))
smoke_R = smoke_R.rename(columns={0: "California"})
smoke_A = smoke_A.rename(columns={0: "California"})

smoke_R.head()
```

数据集细节：

- `smoke_X`：$7\times 39$ 维矩阵，每列表示某州的上下文信息，第一列对应处理单元加州。

- `smoke_A`：$31\times 39$ 维矩阵，每列表示某单元在所有时期的处理轨迹。本例总时期数 $T = 31$，处理前期数 $T_0 = 18$。值得注意的是，除第一列（处理单元加州）外，其余所有单元在所有时期的处理均为 $0$。

- `smoke_R`：$31\times 39$ 维矩阵，第 $(t,i)$ 个元素表示州 $i$ 在时期 $t$ 的观测奖励。

```python
N = np.shape(smoke_R)[1]
T = np.shape(smoke_R)[0]
T0 = 18
```

```python
# Step 1: calculate the weights to quantify the pre-exposure relationship between the treated unit and control units

from sklearn import linear_model
pre_expo_R_ctl = smoke_R.iloc[0:T0+1,1:N]
pre_expo_R_trt = smoke_R.iloc[0:T0+1,0]
post_expo_R_ctl = smoke_R.iloc[T0+1:T,1:N]
post_expo_R_trt = smoke_R.iloc[T0+1:T,0]
# fit a lasso regression to select the top units that have higher influence on the treated unit California

clf = linear_model.Lasso(alpha=1)
clf.fit(pre_expo_R_ctl, pre_expo_R_trt)

print(clf.coef_)
print(len(clf.coef_))
#print(clf.intercept_)
```

```python
# Step 2: using the weights estimated in Step 1 to estimate the counterfactual of treated unit (California) in post-exposure period
post_expo_R_trt_counterfactual = clf.predict(post_expo_R_ctl)

# now we use a plot to show the estimated post-treatment effect in California.
import matplotlib.pyplot as plt
plt.figure(figsize=(15,6))
plt.plot(smoke_R.iloc[:,0], label = "California (observed value)")
plt.plot(clf.predict(smoke_R.iloc[:,1:N]), label = "Synthetic Control (predicted value for counterfactual)")
plt.vlines(x="1988", ymin=40, ymax=130, linestyle=":", label="treatment starting time")
plt.ylabel("per-capita cigarette sales (in packs)")
plt.legend();
```

从上图可见，Proposition 99 的实施有效降低了加州人均香烟销量；距离处理时点越久，处理效应往往越大。

# 参考文献

    [1] Abadie, A., Diamond, A., and Hainmueller, J. (2010), “Synthetic Control Methods for Comparative Case Studies: Estimating the Effect of California’s Tobacco Control Program,” Journal of the American Statistical Association, 105, 493–505. [2068,2069,2070,2071]

    [2] Li, K. T. (2020), “Statistical Inference for Average Treatment Effects Esti-mated by Synthetic Control Methods,”Journal of the American StatisticalAssociation, 115, 2068–2083. [1716]
