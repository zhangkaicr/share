# 上下文老虎机（Contextual Bandits）

上下文老虎机的主要动机在于：现实应用中通常可以获得上下文信息，例如用户画像（性别、职业）与环境特征（季节、温度等）。尽管奖励分布通常未知，上下文老虎机旨在利用这些上下文信息来辅助学习奖励分布。在经典 MAB 框架的基础上，智能体先观测上下文，再从若干选项中选择一个项目（臂），最后获得所选项目的随机奖励。仍以动机示例 **推荐系统** 为例：假设有若干可推荐的电影类型，且每次用户访问时我们都能获得用户的性别信息。直观上，男性与女性在电影类型偏好上可能不同。因此，上下文老虎机算法旨在研究各电影类型的奖励如何随用户性别而变化，并在每次用户访问时推荐最合适的类型，最终优化整体用户满意度。更多应用场景见 [4]。

上下文老虎机通常有三大类 [5]：

- **Lipschitz 上下文老虎机** [6]：假设每个臂的期望奖励关于上下文是 Lipschitz 连续的；

- **线性上下文老虎机** [7]：假设每个臂的期望奖励关于特征向量是线性的；

- **带策略类的上下文老虎机** [8]：不对期望奖励作任何假设，而是给定一组固定的基于上下文的策略，每轮从中挑选最优策略。

本章聚焦线性上下文老虎机，介绍两种经典算法：

- **LinUCB**[1]，

- **LinTS**[2,3]。

值得注意的是，**线性上下文老虎机** 通常指处理时变上下文问题的算法，而 **随机线性老虎机（Stochastic Linear Bandits）** 则指考虑静态上下文的静态版本。近期的扩展还包括：臂数无限的上下文老虎机、带稀疏性的上下文老虎机，以及非平稳环境中的上下文老虎机。

## 问题设定

设 $T$ 为总轮数，$K$ 为臂（待选动作）的个数。在第 $t = 1, \dots, T$ 轮，智能体首先观测关于环境的特征向量 $\boldsymbol{S}_t$，然后基于 $\boldsymbol{S}_t$ 选择一个臂，并从环境获得相应的随机奖励 $R_t$。记选择臂 $a$ 时将获得的奖励为 $R_t(a)$，称之为臂 $a$ 的**潜在奖励**。由于多数实际应用中随机变量 $R_t(a)$ 的奖励分布未知，智能体需要结合特征信息与收到的反馈来学习每个臂 $a$ 的奖励分布。总体上，目标是找到使累积奖励 $\sum_{t=1}^{T}R_{t}$ 最大化的老虎机算法。

## 图结构数据

![CMAB.png](images/CMAB_4e2b591a.png)

## 真实数据

**1. MovieLens**

MovieLens 是一个帮助用户找到喜爱电影、并对推荐电影打分的网站。[MovieLens 1M 数据集](https://grouplens.org/datasets/movielens/1m/) 收集自在线电影推荐实验，被广泛用于生成在线老虎机模拟研究的数据。下面模拟研究的目标是学习不同电影类型的奖励分布，从而向用户推荐最优电影类型以优化累积用户满意度。换言之，每当用户访问网站时，智能体向用户推荐一个电影类型（$A_t$），随后用户对该类型给出评分（$R_t$）。我们假设用户满意度完全由评分反映。因此，老虎机算法的最终目标是通过找出并推荐能获得最高评分的最优电影类型，来优化累积评分。本章主要关注前 5 个类型，包括：

- **喜剧（Comedy）**：$a=0$，

- **剧情（Drama）**：$a=1$，

- **动作（Action）**：$a=2$，

- **惊悚（Thriller）**：$a=3$，

- **科幻（Sci-Fi）**：$a=4$。

因此 $K=5$。对每个用户，可获得包括年龄、性别与职业在内的特征信息：

- **age**：数值型，从 18 到 56；

- **gender**：二值型，男性 = 1；

- **college/grad student**：二值型，大学生/研究生 = 1；

- **executive/managerial**：二值型，高管/经理 = 1；

- **technician/engineer**：二值型，技术员/工程师 = 1；

- **other**：二值型，属于上述四种职业以外的其他职业 = 1；

- **academic/educator**：若为学者/教育工作者，则上述所有职业相关变量取 0（基线组）。

此外，奖励 $R_t$ 有两种不同类型：

- **高斯老虎机（Gaussian Bandit）**：$R_t$ 为数值变量，取值于 $\{1,2,3,4,5\}$，其中 1 表示最不满意、5 表示最满意。

- **伯努利老虎机（Bernoulli Bandit）**：$R_t$ 为二值变量，评分高于 3 时取 1。

下文在高斯老虎机与伯努利老虎机两种设定下，评估所支持算法在 MovieLens 数据集上的经验表现。

## 参考文献

[1] Chu, W., Li, L., Reyzin, L., & Schapire, R. (2011, June). Contextual bandits with linear payoff functions. In *Proceedings of the Fourteenth International Conference on Artificial Intelligence and Statistics* (pp. 208-214). JMLR Workshop and Conference Proceedings.

[2] Agrawal, S., & Goyal, N. (2013, May). Thompson sampling for contextual bandits with linear payoffs. In *International conference on machine learning* (pp. 127-135). PMLR.

[3] Kveton, B., Zaheer, M., Szepesvari, C., Li, L., Ghavamzadeh, M., & Boutilier, C. (2020, June). Randomized exploration in generalized linear bandits. In *International Conference on Artificial Intelligence and Statistics* (pp. 2066-2076). PMLR.

[4] Bouneffouf, D. and Rish, I. (2019). A survey on practical applications of multi-armed and contextual bandits. *arXiv preprint arXiv:1904.10040*.

[5] Slivkins, A. (2019). Introduction to multi-armed bandits. *Foundations and Trends® in Machine Learning*, 12(1-2), 1-286.

[6] Hazan, E., & Megiddo, N. (2007, June). Online learning with prior knowledge. In *International Conference on Computational Learning Theory* (pp. 499-513). Springer, Berlin, Heidelberg.

[7] Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010, April). A contextual-bandit approach to personalized news article recommendation. In *Proceedings of the 19th international conference on World wide web* (pp. 661-670).

[8] Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002). The nonstochastic multiarmed bandit problem. *SIAM journal on computing*, 32(1), 48-77.
