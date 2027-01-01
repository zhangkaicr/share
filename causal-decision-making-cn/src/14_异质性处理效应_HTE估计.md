# 异质性处理效应（HTE）估计

上一节介绍了平均处理效应估计，目标是估计执行动作 $A=1$ 相对于 $A=0$ 时潜在结果的差异，即

$$
\text{ATE}=\mathbb{E}[R^*(1)-R^*(0)].
$$

本节聚焦异质性处理效应（heterogeneous treatment effect, HTE）的估计，这也是因果推断的主要关注点之一。

## 主要思路

首先考虑单阶段设定，观测数据可写为状态–动作–奖励三元组 $\{S_i,A_i,R_i\}_{i=1}^n$，共 $n$ 条轨迹。顾名思义，异质性处理效应旨在度量不同个体间处理效应的异质性。具体地，定义 HTE 为 $\tau(s)$，其中

$$
\tau(s)=\mathbb{E}[R^*(1)-R^*(0)|S=s],
$$

其中 $S=s$ 表示某个体的状态信息。

HTE 估计广泛应用于精准医学、广告、推荐系统等众多实际场景。例如在广告系统中，公司希望了解向某类客户展示广告的影响（如年收入）。此时 $S$ 包含特定客户的全部信息，$A$ 表示广告曝光状态（$A=1$ 为曝光，$A=0$ 为未曝光），$R$ 为在策略 $A$ 下可观测到的奖励。

假设广告是一条连向购物网站商品详情页的连衣裙图片。此时女性更可能点击该图片并浏览详情页，从而比男性有更高的转化率。客户在服饰偏好上的差异即可视为处理效应的异质性。通过考察每位客户的 HTE，我们便能细致入微地估计广告曝光的奖励。

另一个相关概念是条件平均处理效应（conditional average treatment effect, CATE），定义为

$$
\text{CATE}=\mathbb{E}[R^*(1)-R^*(0)|Z],
$$

其中 $Z$ 是具有某些特定特征的状态集合。例如，若公司关心向女性客户展示连衣裙的处理效应，可将 $Z$ 定义为「女性」，问题便归入 CATE 估计框架。

## 单阶段 HTE 估计的不同方法

接下来几小节简要总结 HTE 估计的若干先进方法，包括：

- 元学习器（meta learners）[1]：S-learner、T-learner、X-learner。

- R-learner [2]、DR-learner [4]、Lp-R-learner [4]。

- 其他方法：广义随机森林（GRF）[8]、Dragonnet [9] 等。

除本节将详细介绍的上述方法外，还有若干综述文章总结了文献中常用的方法，其中部分也在以下小节中详述，更多细节参见 [1, 10] 等。

## 不同方法的优势

- **S-learner**：实现最简单，通用性足以纳入任意回归方法，从线性回归到复杂神经网络皆可。值得注意的是，S-learner 将处理变量 $A$ 与所有其他协变量 $S$ 同等对待；若回归方法选择不当，可能导致估计不够敏感。

- **T-learner**：与 S-learner 不同，当潜在处理效应较为复杂，且处理组与对照组之间不存在可在计算 HTE 时相消的共同趋势时，T-learner 表现相当出色。

- **X-learner**：当某一处理组样本量远大于另一组时，或当 X-learner 的各部分能够利用奖励函数与处理效应函数的结构性质时，往往表现尤为良好。

- **R-learner**：易于实现，可适配任意损失最小化方法，如惩罚回归、深度神经网络或Boosting；此外在惩罚核回归下可达到准 oracle 误差界。

- **DR-learner**：思想与双重稳健流程一脉相承，在温和假设下可保证达到 oracle 效率，整体表现始终令人印象深刻。

- **Lp-R-learner**：R-learner 的扩展，在非 oracle 情形下收敛速度快于 DR-learner。但高阶局部多项式回归可能计算开销较大，需在理论性质与计算时间之间权衡。

- **GRF**：用随机森林处理非参数估计的通用方法。它继承了树模型方法的优点，提供了易于理解、实现良好的流程，可在大规模数据集上估计异质性处理效应。依笔者经验，GRF 能处理庞大、复杂的数据结构并给出相当合理的结果。

- **Dragon Net**：能够调整神经网络的设计与训练以提升处理效应最终估计的质量。已有研究表明 Dragonnet 有潜力超越现有方法。

## 参考文献

1.  Kunzel, S. R., Sekhon, J. S., Bickel, P. J., and Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. Proceedings of the national academy of sciences 116, 4156–4165.

2.  Xinkun Nie and Stefan Wager. Quasi-oracle estimation of heterogeneous treatment effects. Biometrika, 108(2):299–319, 2021.

3.  Peter M Robinson. Root-n-consistent semiparametric regression. Econometrica: Journal of the Econometric Society, pages 931–954, 1988.

4.  Edward H Kennedy. Optimal doubly robust estimation of heterogeneous causal effects. arXiv preprint arXiv:2004.14497, 2020

5.  M. J. van der Laan. Statistical inference for variable importance. The International Journal of Biostatistics, 2(1), 2006.

6.  S. Lee, R. Okui, and Y.-J. Whang. Doubly robust uniform confidence band for the conditional average treatment effect function. Journal of Applied Econometrics, 32(7):1207–1225, 2017.

7.  D. J. Foster and V. Syrgkanis. Orthogonal statistical learning. arXiv preprint arXiv:1901.09036, 2019.

8.  Susan Athey, Julie Tibshirani, and Stefan Wager. Generalized random forests. The Annals of Statistics, 47(2):1148–1178, 2019.

9.  Claudia Shi, David Blei, and Victor Veitch. Adapting neural networks for the estimation of treatment effects. Advances in neural information processing systems, 32, 2019.

10. Alicia Curth and Mihaela van der Schaar. Nonparametric estimation of heterogeneous treatment effects: From theory to learning algorithms. In International Conference on Artificial Intelligence and Statistics, pages 1810–1818. PMLR, 2021.
