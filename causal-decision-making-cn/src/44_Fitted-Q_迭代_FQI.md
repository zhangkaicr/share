# Fitted-Q 迭代（FQI）

## 主要思路

**Q 函数。** 基于 Q 函数的方法旨在直接学习状态–动作价值函数（即 Q 函数）

$$
Q^\pi(a,s)= \mathbb{E}^{\pi} \Big(\sum_{t=0}^{+\infty} \gamma^t R_{t}\Big|A_{0}=a,S_{0}=s\Big)
$$

其对象可以是待评估策略 $\pi$，也可以是最优策略 $\pi = \pi^*$。

**Bellman 最优性方程。** Q-learning 类型的策略学习通常基于刻画最优策略 $\pi^*$ 的 Bellman 最优性方程，该方程常用于策略优化。具体地，$Q^*$ 是如下方程的唯一解：

$$
Q(a, s) = \mathbb{E} \Big(R_t + \gamma \arg \max_{a'} Q(a, S_{t+1})  \Big| A_t = a, S_t = s \Big). \tag{2}
$$

**FQI。** 与 FQE 类似，Fitted-Q 迭代（FQI）[EGW05] 因形式简洁、数值表现良好而广受欢迎。其主要动机在于：最优价值函数 $Q^*$ 是 Bellman 最优性方程 (2) 的唯一解，且 (2) 右端为压缩映射。因此可采用不动点法：给定初始估计 $\widehat{Q}^{0}$，FQI 对 $\ell=1,2,\cdots$ 迭代求解如下优化问题直至收敛，

$$
\widehat{Q}^{{\ell}}=\arg \min_{Q} 
\sum_{i \le n}\sum_{t<T}
\Big\{
\gamma \max_{a'} \widehat{Q}^{\ell-1}(a',S_{i, t+1}) 
+R_{i,t}- Q(A_{i, t}, S_{i, t})  
\Big\}^2,
$$

最终估计记为 $\widehat{Q}_{FQI}$。

## 参考文献

[EGW05] Damien Ernst, Pierre Geurts, and Louis Wehenkel. Tree-based batch mode reinforcement learning. *Journal of Machine Learning Research*, 2005.
