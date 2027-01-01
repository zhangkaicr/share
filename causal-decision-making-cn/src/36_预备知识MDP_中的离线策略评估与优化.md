# 预备知识：MDP 中的离线策略评估与优化

本节介绍马尔可夫决策过程（MDP）的形式化表述及本章将反复使用的若干概念。我们将在潜在结果框架下展开，它提供了一个独特的因果视角，不同于传统记号 [SB18]，主要依据 *Shi 等* [SWL+20]。将要讨论的若干假设（如序贯随机化假设）在强化学习文献中往往被隐含使用；将其明确写出，旨在为理论提供更严格的基础，并把强化学习与因果推断文献连接起来。

## 潜在结果框架下的马尔可夫决策过程

作为强化学习的底层数据生成模型，我们考虑无限时域折扣 MDP [Put14]。对任意 $t\ge 0$，记 $\bar{a}_t=(a_0,a_1,\cdots,a_t)^\top\in \mathcal{A}^{t+1}$ 为截至时刻 $t$ 的处理历史向量。记 $\mathbb{S} \subset \mathbb{R}^d$ 为状态变量支撑集，$S_0$ 为初始状态变量。对任意 $(\bar{a}_{t-1},\bar{a}_{t})$，令 $S_{t}^*(\bar{a}_{t-1})$ 与 $Y_t^*(\bar{a}_t)$ 分别为若智能体遵循处理历史 $\bar{a}_{t}$ 时在时刻 $t$ 会出现的反事实状态与反事实结局。截至时刻 $t$ 的潜在结果集合为

$$
W_t^*(\bar{a}_t)=\{S_0,Y_0^*(a_0),S_1^*(a_0),\cdots,S_{t}^*(\bar{a}_{t-1}),Y_t^*(\bar{a}_t)\}.
$$

令 $W^*=\cup_{t\ge 0,\bar{a}_t\in \{0,1\}^{t+1}} W_t^*(\bar{a}_t)$ 为全部潜在结果的集合。

确定性策略 $\pi$ 是从状态变量空间到可用动作集合的时间齐次函数。遵循 $\pi$ 时，智能体在每一时刻按 $\pi$ 分配动作。用 $S_t^*(\pi)$ 与 $Y_t^*(\pi)$ 表示若智能体遵循 $\pi$ 时在时刻 $t$ 会出现的相应潜在状态与潜在结局。

策略 $\pi$ 的优劣由其（状态）价值函数度量：

$$
V^{\pi}(s)=\sum_{t\ge 0} \gamma^t \mathbb{E} \{Y_t^*(\pi)|S_0=s\},
$$

其中 $0<\gamma<1$ 为折扣因子，反映即时与未来结局之间的权衡。价值函数度量若遵循 $\pi$ 时智能体将获得的折扣累积结局。注意此处价值函数的定义与现有文献 [SB18] 略有不同：具体地，$V(\pi;s)$ 通过潜在结果而非观测数据定义。

类似地，定义 Q 函数：

$$
Q^{\pi}(a,s)=\sum_{t\ge 0} \gamma^t \mathbb{E} \{Y_t^*(\pi)|S_0=s, A_0 = a\}.
$$

最优策略定义为 $\pi^* = \arg \max_{\pi} V^\pi(s), \forall s \in \mathcal{S}$。

以下两个假设在强化学习设定中居于核心且独具特色。

**(MA) 马尔可夫假设**：存在马尔可夫转移核 $\mathcal{P}$，使得对任意 $t\ge 0$、$\bar{a}_{t}\in \{0,1\}^{t+1}$ 及 $\mathcal{S}\subseteq \mathbb{R}^d$，有 $\mathbb{P}\{S_{t+1}^*(\bar{a}_{t})\in \mathcal{S}|W_t^*(\bar{a}_t)\}=\mathcal{P}(\mathcal{S};a_t,S_t^*(\bar{a}_{t-1})).$

**(CMIA) 条件均值独立假设**：存在函数 $r$，使得对任意 $t\ge 0$、$\bar{a}_{t}\in \{0,1\}^{t+1}$，有 $\mathbb{E} \{Y_t^*(\bar{a}_t)|S_t^*(\bar{a}_{t-1}),W_{t-1}^*(\bar{a}_{t-1})\}=r(a_t,S_t^*(\bar{a}_{t-1}))$.

它们假设 (i) 过程平稳，(ii) 状态变量应包含连接既往处理与当前结局的重要中介变量。这两个条件是大多数 RL 算法实证有效性的核心。具体地，在这两个条件下可证明存在一个时间齐次的平稳最优策略，其价值不逊于任何依赖历史的策略 [Put14]。

## 离线策略评估与优化

在离线（off-policy）设定下，观测数据由 $n$ 条独立同分布轨迹 $\{(S_{i,t},A_{i,t},R_{i,t},S_{i,t+1})\}_{0\le t<T_i,1\le i\le n}$ 组成，其中 $T_i$ 为第 $i$ 条轨迹长度。不失一般性，假设 $T_1=\cdots=T_n=T$ 且即时奖励一致有界。该数据集由遵循某平稳策略 $b$（称为**行为策略**）收集。

**离线策略评估（Off-Policy Evaluation, OPE）。** OPE 的目标是估计给定*目标策略* $\pi$ 相对于初始状态分布 $\mathbb{G}$ 的价值：

$$
\eta^{\pi} = \mathbb{E}_{s \sim \mathbb{G}} V^{\pi}(s).
$$

由定义直接有 $\eta^{\pi} = \mathbb{E}_{s \sim \mathbb{G}, a \sim \pi(\cdot|s)} Q^{\pi}(a, s)$。

除点估计外，许多应用还受益于 $\eta^{\pi}$ 的置信区间。称区间 $[\hat{\eta}^{\pi}_l, \hat{\eta}^{\pi}_u]$ 为 $\eta^{\pi}$ 的 $(1-\alpha)$-置信区间，当且仅当对任意 $\alpha \in (0, 1)$ 有 $P(\hat{\eta}^{\pi}_l \le \eta^{\pi} \le \hat{\eta}^{\pi}_u) \ge 1 - \alpha$。

**离线策略优化（Off-Policy Optimization, OPO）。** OPO 的目标是求解最优策略 $\pi^*$，换言之，学习一个策略 $\hat{\pi}$ 以最小化遗憾 $\eta^{\pi^*} - \eta^{\hat{\pi}}$。

## 因果可识别性

一般而言，集合 $W^*$ 无法被观测；在时刻 $t$，我们仅观测到状态–动作–结局三元组 $(S_t,A_t,Y_t)$。对任意 $t\ge 0$，记 $\bar{A}_t=(A_0,A_1,\cdots,A_t)^\top$ 为观测到的处理历史。与前几章讨论类似，离线策略评估/优化需要特定假设以保证因果可识别性。两个关键假设为：

**(CA) 一致性假设**：对几乎所有情形及所有 $t\ge 0$，$S_{t+1}=S_{t+1}^*(\bar{A}_{t})$ 且 $Y_t=Y_t^*(\bar{A}_t)$。

**(SRA) 序贯随机化假设**：$A_t\perp W^*| S_{t}, \{S_j,A_j,Y_j\}_{0\le j<t}$。

CA 要求观测到的状态与结局对应于按观测处理历史分配处理的潜在状态与潜在结局。它将 SUTVA 推广到本设定，允许潜在结果依赖既往处理。SRA 蕴含不存在未测量混杂；在在线随机实验（或所有轨迹均由依赖同一状态变量集合的策略收集）中自动成立，因为处理分配机制是预先设定的。在 SRA 中，允许 $A_t$ 依赖观测数据历史 $S_{t}, \{S_j,A_j,Y_j\}_{0\le j<t}$，因此处理可以自适应选择。

此外，这两个条件保证 MA 与 CMIA 在观测数据集上同样成立：

$$
\begin{aligned}
P(S_{t+1}\in \mathcal{S}|A_t,S_t,\{S_j,A_j,Y_j\}_{0\le j<t}) &= \mathcal{P}(\mathcal{S};A_t,S_t),\\
\mathbb{E}(Y_t|A_t,S_t,\{S_j,A_j,Y_j\}_{0\le j<t}) &= r(A_t,S_t).
\end{aligned}
$$

因此，$\mathcal{P}$ 对应在给定当前状态–动作对时定义下一状态分布的转移函数，$r$ 对应作为状态–动作对函数的即时奖励条件期望。本章中，我们将在潜在结果与观测变量之间交替使用，不作严格区分。

## 参考文献

[Put14] Martin L Puterman. *Markov decision processes: discrete stochastic dynamic programming*. John Wiley & Sons, 2014.

[SWL+20] Shi 等（原文参考文献条目缺失期刊信息）。

[SB18] Richard S Sutton and Andrew G Barto. *Reinforcement learning: An introduction*. MIT press, 2018.
