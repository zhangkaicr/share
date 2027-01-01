# 元老虎机（Meta Bandits）

近来，一类称为**元老虎机（meta Bandits）** 的新型老虎机学习算法得以发展，它从元学习（meta-learning，又称 *学会如何学习*）的视角，利用已学信息加速新任务的学习，并在多个任务之间高效共享信息 [1,2,3,4]。现有关于元老虎机的文献大多基于 TS，且均聚焦于在大量相对简单的老虎机任务（如 MAB）之间共享知识。以我们的动机示例之一 **医疗（Healthcare）** 为例：患者需要在若干（即 $K$ 个）治疗方案中学习自己的最优治疗。此处每位患者就是一个任务，而每位患者的学习过程就是一个简单的 $K$ 臂老虎机。记 $\boldsymbol{\mu}_j$ 为 $K$ 维向量，其中 $\mu_{j,a}$ 是任务 $j$ 下动作 $a$ 的期望奖励。我们希望利用与其他患者 $i$ 交互中观测到的信息，帮助学习需要治疗推荐的患者 $j$ 各治疗方案的期望奖励分布。

## 问题设定

设 $N$ 为任务数，$T$ 为每个任务的轮数，$K$ 为臂（待选动作）的个数。智能体可以按任意顺序反复与各任务交互。具体地，对任务 $j$，在其第 $t$ 个决策点，智能体从动作空间 $\mathcal{A} = \{0,1,\cdots, K-1\}$ 中选择一个臂 $A_{j,t}$，随后收到环境生成的相应随机奖励 $R_{j,t}$。记选择臂 $a$ 时将获得的奖励为 $R_{j,t}(a)$，称之为任务 $i$ 在决策点 $t$ 处臂 $a$ 的**潜在奖励**。与 MAB 问题类似，实际应用中往往缺乏随机变量 $R_{j,t}(a)$ 的奖励分布信息。因此，智能体需要基于收到的反馈学习不同任务和不同臂的奖励分布，最终目标是最大化累积奖励 $\sum_{j=1}^{N}\sum_{t=1}^{T}R_{j,t}$。

注意，对任意正整数 $N$，记集合 $\{1, \dots, N\}$ 为 $[N]$。令 $\mathcal{H}=\{(A_{k}, R_{k}, j(k))\}_{k=1}^n$ 为包含此前 $n$ 轮全部「动作–反馈」元组的观测序列，其中所有任务的数据已合并并重新编号。这里所采取的动作记为 $A_k$，收到的奖励记为 $R_k$，$\mathcal{H}$ 中第 $k$ 个元组对应的任务编号记为 $j(k)$。若存在并被使用了特征信息，则记 $\boldsymbol{s}_j$ 为 $d$ 维的项目特定特征向量，此时 $\mathcal{H}=\{(A_{k}, R_{k}, \boldsymbol{s}_{k}, j(k))\}_{k=1}^n$。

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

我们对数据集做了预处理，仅保留拥有至少 500 条记录的用户，得到 $N=175$ 个用户。此外，奖励 $R_t$ 有两种不同类型：

- **高斯老虎机（Gaussian Bandit）**：$R_t$ 为数值变量，取值于 $\{1,2,3,4,5\}$，其中 1 表示最不满意、5 表示最满意。

- **伯努利老虎机（Bernoulli Bandit）**：$R_t$ 为二值变量，评分高于 3 时取 1。

## 参考文献

[1] Kveton, B., Konobeev, M., Zaheer, M., Hsu, C. W., Mladenov, M., Boutilier, C., & Szepesvari, C. (2021, July). Meta-thompson sampling. In *International Conference on Machine Learning* (pp. 5884-5893). PMLR.

[2] Hong, J., Kveton, B., Zaheer, M., & Ghavamzadeh, M. (2022, May). Hierarchical bayesian bandits. In *International Conference on Artificial Intelligence and Statistics* (pp. 7724-7741). PMLR.

[3] Wan, R., Ge, L., & Song, R. (2021). Metadata-based multi-task bandits with bayesian hierarchical models. *Advances in Neural Information Processing Systems*, 34, 29655-29668.

[4] Basu, S., Kveton, B., Zaheer, M., & Szepesvári, C. (2021). No regrets for learning the prior in bandits. *Advances in Neural Information Processing Systems*, 34, 28029-28041.
