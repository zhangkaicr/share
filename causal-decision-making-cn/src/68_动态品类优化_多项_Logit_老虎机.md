# 动态品类优化（多项 Logit 老虎机）

品类优化（Assortment optimization）[1] 是一个长期存在的问题，旨在求解最有利可图的项目子集，尤其在存在替代效应时更为重要。以动机示例 **推荐系统** 为例：假设有大量商品可供推荐，每件商品都有价格。多项 Logit 老虎机算法旨在在用户每次访问时找出并推荐最优商品列表，最终优化整体收入——它不仅取决于至少一件商品被购买的概率，还取决于所购商品的价格。多项 Logit（MNL）模型 [2] 可以说是刻画用户响应最流行的模型。本教程聚焦 MNL 模型的老虎机版本。

## 问题设定

**标准提供方式（Standard Offering）：** 假设在第 $t$ 轮我们需要最多推荐 $K$ 个项目。在品类优化中，智能体提供一个子集（品类）$A_t \in \mathcal{A} = \{A\subseteq[N]:|A|\leq K\}$，顾客随后从中选择一件，或选择「不购买」（记为项目 $0$）。令 $\boldsymbol{Y}_t(a)=(Y_{0,t}(a),\cdots,Y_{N,t}(a))^{T}$ 为长度 $N+1$ 的指示向量，若提供动作 $a$ 时项目 $i$ 会被选中，则 $Y_{i,t}(a)=1$。令 $\boldsymbol{\eta} = (\eta_0, \eta_1, \dots,\eta_{N})^{T}$，其中 $\eta_k$ 为项目 $k$ 的收入，按惯例 $\eta_0 = 0$。若在第 $t$ 轮提供动作 $a$，潜在收入为 $R_t(a) = \sum_{i\in a} Y_{i,t}(a) \eta_{i}$。在 MNL 老虎机中，每个项目 $i$ 有效用因子 $v_i$，选择行为由如下多项分布刻画：

$$
\label{MNLdist}

    \boldsymbol{Y}_t(a) \sim Multinomial(1, \frac{v_i \mathcal{I}(i \in \{0\}\cup a)}{1 + \sum_{j \in a} v_i}),
$$

其中约定 $v_0 = 1$。注意 $v_{i}$ 由项目特定参数 $\theta_{i}$ 经确定性函数决定。

**周期式提供方式（Epoch-type Offering）：** 由于上述标准 MNL 模型下的直接推断难以处理，为提升计算效率，文献 [4,5,7] 引入了基于周期（epoch）的算法结构。具体地，对每个周期 $l$，持续提供相同品类 $A^l$，直到出现「不购买」。令 $\theta_i = (v_i+1)^{-1}$，记若推荐列表 $a$ 时，每个周期中项目 $i \in a$ 的潜在购买次数为 $Y_{i}^l(a)$。在该设定下容易证明

$$
Y_{i}^l(a) \sim Geometric(\theta_i), \forall i \in a,
$$

于是周期 $l$ 的相应奖励为 $R^l(a) = \sum_{i\in a}Y_{i}^l(a)\eta_{i}$ [4]。

无论采用哪种提供方式，在每个决策轮 $t$，当 $v_i$ 已知时，最优品类 $A_{t}$ 均可通过线性规划高效确定 [4]：

$$
A_{t} = arg max_{a \in \mathcal{A}} E(R_t(a) \mid\boldsymbol{v})=argmax_{a \in \mathcal{A}} \frac{\sum_{i\in a}\eta_{i}v_{i}}{1+\sum_{j\in a} v_{j}}.
$$

## 支持的算法

| 算法 | $Y_{i,t}$ | 是否使用特征 | 优点 |
|----|----|----|----|
| [TS_MNL [4]](http://proceedings.mlr.press/v65/agrawal17a/agrawal17a.pdf) | 二值 |  |  |
| [TS_Contextual_MNL [5]](https://proceedings.neurips.cc/paper/2019/file/36d7534290610d9b7e9abed244dd2f28-Paper.pdf) | 二值 | ✅ |  |
| [MTSS_MNL [3]](https://arxiv.org/pdf/2202.13227.pdf) | 二值 | ✅ | 可扩展、稳健、刻画项目间异质性 |

## 参考文献

[1] Pentico, D. W. (2008). The assortment problem: A survey. *European Journal of Operational Research*, 190(2), 295-309.

[2] Luce, R. D. (2012). *Individual choice behavior: A theoretical analysis*. Courier Corporation.

[3] Wan, R., Ge, L., & Song, R. (2022). Towards Scalable and Robust Structured Bandits: A Meta-Learning Framework. *arXiv preprint arXiv:2202.13227*.

[4] Agrawal, S., Avadhanula, V., Goyal, V., & Zeevi, A. (2017, June). Thompson sampling for the mnl-bandit. In *Conference on Learning Theory* (pp. 76-78). PMLR.

[5] Oh, M. H., & Iyengar, G. (2019). Thompson sampling for multinomial logit contextual bandits. *Advances in Neural Information Processing Systems*, 32.

[6] Agrawal, S., Avadhanula, V., Goyal, V., & Zeevi, A. (2019). Mnl-bandit: A dynamic learning approach to assortment selection. *Operations Research*, 67(5), 1453-1485.

[7] Ou, M., Li, N., Zhu, S., & Jin, R. (2018). Multinomial logit bandit with linear utility functions. *arXiv preprint arXiv:1805.02971*.
