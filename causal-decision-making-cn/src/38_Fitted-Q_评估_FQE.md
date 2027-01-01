# Fitted-Q 评估（FQE）

OPE 最直接的方法是直接方法（DM）。顾名思义，此类方法先直接对环境或 Q 函数设定模型，再把学习过程视为回归（或分类）问题来拟合模型，最后根据 $\eta^\pi$ 的定义以 plug-in 估计量计算目标策略的价值。基于 Q 函数的方法与基于环境的方法分别称为**无模型（model-free）**与**基于模型（model-based）**方法。

在众多无模型 DM 估计量中，我们聚焦最经典的一种——Fitted-Q 评估（FQE）[LVY19]。在大规模实证研究中，它的表现被观察到始终良好 [VLJY19]。

***优点***：

1.  概念简单、易于实现

2.  当模型类选择得当时数值表现良好

***适用场景***：

由于存在潜在偏倚，FQE 通常在下列问题中表现良好：

1.  能够恰当选择模型类

## 主要思路

**Q 函数。** 基于 Q 函数的方法旨在直接学习目标策略 $\pi$ 的状态–动作价值函数（即 Q 函数）

$$
Q^\pi(a,s)= \mathbb{E}^{\pi} \Big(\sum_{t=0}^{+\infty} \gamma^t R_{t}\Big|A_{0}=a,S_{0}=s\Big)
$$

随后将 $\hat{Q}^{\pi}$ 代入 $\eta^{\pi} = \mathbb{E}_{s \sim \mathbb{G}, a \sim \pi(\cdot|s)} Q^{\pi}(a, s)$ 构造最终估计量。

**Bellman 方程。** Q-learning 类型的评估通常基于给定策略 $\pi$ 的 Q 函数所满足的 Bellman 方程

$$
Q^\pi(a, s) = \mathbb{E}^\pi \Big(R_t + \gamma Q^\pi(A_{t + 1}, S_{t+1})  \Big| A_t = a, S_t = s \Big). \tag{1}
$$

**FQE。** FQE 的主要动机在于：真实价值函数 $Q^\pi$ 是 Bellman 方程 (1) 的唯一解，且 (1) 右端是一个压缩映射。因此可考虑不动点迭代：给定初始估计 $\widehat{Q}^{0}$，FQE 对 $\ell=1,2,\cdots$ 迭代求解如下优化问题直至收敛，

$$
\widehat{Q}^{{\ell}}=\arg \min_{Q} 
\sum_{i \le n}\sum_{t<T}
\Big\{
\gamma \mathbb{E}_{a' \sim \pi(\cdot| S_{i, t+1})} \widehat{Q}^{\ell-1}(a',S_{i, t+1}) 
+R_{i,t}- Q(A_{i, t}, S_{i, t})  
\Big\}^2,
$$

最终估计量记为 $\widehat{Q}_{FQE}$。

## 参考文献

[LVY19] Hoang M Le, Cameron Voloshin, and Yisong Yue. Batch policy learning under constraints. *arXiv preprint arXiv:1903.08738*, 2019.

[VLJY19] Cameron Voloshin, Hoang M Le, Nan Jiang, and Yisong Yue. Empirical study of off-policy policy evaluation for reinforcement learning. *arXiv preprint arXiv:1911.06854*, 2019.
