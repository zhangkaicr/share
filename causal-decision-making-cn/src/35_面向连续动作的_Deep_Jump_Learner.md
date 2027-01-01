# 面向连续动作的 Deep Jump Learner

尽管针对离散处理的策略优化与评估方法备受关注，连续动作领域（如个体化剂量探索与动态定价）所受关注却少得多。我们回顾连续域的经典解决方案，并详细介绍面向连续动作的**深度跳跃学习器（deep jump learner）**。

***适用场景***：

1.  连续处理设定

2.  不连续或连续的价值函数

***该学习器的优点***：

1.  策略优化：

    - 返回一个个体化区间值决策规则（I2DR），为每位个体推荐一个处理选项区间；

    - 在实践中实施更为灵活。

2.  策略评估：

    - 对不连续价值函数，收敛速度快于基于核的方法；

    - 无需选择核带宽。

## 主要思路

### 概览

为处理**连续处理设定**，我们详述跳跃区间学习（jump interval-learning），以构建最大化期望结局的个体化区间值决策规则（individualized interval-valued decision rule, I2DR）。不同于推荐单一处理的个体化决策规则（IDR），新提出的 I2DR 为每位个体给出一个处理选项区间，使实际实施更灵活。另一方面，对于离线策略评估，我们回顾深度跳跃学习，其关键在于利用深度学习与多尺度变点检测进行「深度离散化」，自适应地离散化处理空间。这使我们能够把离散处理下现有的离线策略评估方法迁移到连续处理，克服文献中核方法的局限，并同时处理**连续/不连续价值函数**。

### 连续动作带来的困难

设离线观测数据集为 $\{(X_i,A_i,Y_i)\}_{1\le i\le n}$，$n$ 为总样本量。决策规则或策略为 $d: \mathcal{X} \to \mathcal{A}$。用 $b$ 表示倾向得分，$p(\bullet|x)$ 表示给定 $X=x$ 时 $A$ 的概率密度函数。定义 $Q$ 函数为 $Q(x, a) = E(Y|X=x,A=a)$。离散处理下，价值 $V(d) = E [Q\{X, d(X)\}]$ 的双重稳健（DR）估计量为

$$
\frac{1}{n}\sum_{i=1}^n \psi(O_i,d,\widehat{Q},\widehat{p})=\frac{1}{n}\sum_{i=1}^n \left[\widehat{Q}\{X_i,d(X_i)\}+\frac{\mathbb{I}\{A_i=d(X_i)\}}{\widehat{p}(A_i|X_i)}\{Y_i-\widehat{Q}(X_i,A_i)\}\right],
$$

其中 $\mathbb{I}(\bullet)$ 为示性函数，$\widehat{Q}$ 与 $\widehat{p}(a|x)$ 分别为条件均值函数 $Q$ 与倾向得分 $b$ 的估计。在连续处理域中，示性函数 $\mathbb{I}\{A_i=d(X_i)\}$ 几乎必然等于 0。因此直接套用 DR 方法只会得到 plug-in 估计量 $\sum_{i=1}^n \widehat{Q}\{X_i,d(X_i)\}/n$。为解决该问题，基于核的方法提议用核函数 $K[\{A_i-d(X_i)\}/h]$ 替换示性函数，即

$$
\frac{1}{n}\sum_{i=1}^n \psi_h(O_i,d,\widehat{Q},\widehat{p})=\frac{1}{n}\sum_{i=1}^n \left[\widehat{Q}\{X_i,d(X_i)\}+\frac{K\{{A_i-d(X_i)\over h}\}}{\widehat{p}(A_i|X_i)}\{Y_i-\widehat{Q}(X_i,A_i)\}\right].
$$

此处带宽 $h$ 代表一种权衡：所得价值估计量的方差随 $h$ 减小，而偏倚随 $h$ 增大。该方法要求 $Q(x,a)$ 的期望二阶导数存在，即 $Q(x,a)$ 必须是关于 $a$ 的**光滑**函数。

### Deep Jump Learner 的细节

为克服上述困难，深度跳跃学习器提出自适应地离散化处理空间。定义 $\mathcal{B}(m)$ 为离散化方案 $\mathcal{D}$ 的集合，其中每个区间 $\mathcal{I}\in \mathcal{D}$ 对应于 $m$ 个初始区间中若干个的并。每个离散化 $\mathcal{D}\in \mathcal{B}(m)$ 关联一组函数 $\{q_{\mathcal{I}}\}_{\mathcal{I}\in \mathcal{D}}$。我们用深度神经网络（DNN）对 $q_{\mathcal{I}}$ 建模，以捕捉结局与特征间的复杂依赖关系。于是 $\widehat{\mathcal{D}}$ 可通过求解下式估计：

$$
\left(\widehat{\mathcal{D}},\{\widehat{q}_{\mathcal{I}}:\mathcal{I}\in \widehat{\mathcal{D}} \}\right)=argmin_{\left(\substack{\mathcal{D}\in \mathcal{B}(m),\\ \{q_{\mathcal{I}}\in \mathcal{Q}_{\mathcal{I}}: \mathcal{I}\in \mathcal{D} \} }\right)}\left(\sum_{\mathcal{I}\in \mathcal{D}} \left[ {1\over n} \sum_{i=1}^{n} \mathbb{I}(A_i\in \mathcal{I})  \big\{Y_i - q_{\mathcal{I}}(X_i) \big\}^2\right]+\gamma_n |\mathcal{D}| \right),
$$

其中 $\gamma_n$ 为正则化参数，$\mathcal{Q}_{\mathcal{I}}$ 为某 DNN 函数类。

***策略优化***：

给定 $\widehat{\mathcal{D}}$ 与 $\{\widehat{q}_{\mathcal{I}}:\mathcal{I}\in \widehat{\mathcal{D}} \}$，为最大化目标期望结局，所提出的 I2DR 为

$$
\widehat{d}(x)=argmax_{\mathcal{I}\in \widehat{\mathcal{D}}}  \widehat{q}_{\mathcal{I}}(x),\,\,\,\,\,\,\,\,\forall x\in \mathbb{X}.
$$

当上式中 argmax 不唯一时，$\widehat{d}(\cdot)$ 输出包含最小处理值的区间。

***策略评估***：

给定 $\widehat{\mathcal{D}}$ 与 $\{\widehat{q}_{\mathcal{I}}:\mathcal{I}\in \widehat{\mathcal{D}} \}$，应用 DR 估计量导出任意目标策略 $d$ 的价值估计：

$$
\widehat{V}^{DR}(d)={1\over n} \sum_{\mathcal{I}\in \widehat{\mathcal{D}}}  \sum_{i=1}^{n} \left( \mathbb{I}\{d(X_i)\in \mathcal{I}\}  \left[  {\mathbb{I}(A_i\in \mathcal{I})\over  \widehat{p}_\mathcal{I}(X_i)}\big\{Y_i - \widehat{q}_\mathcal{I}(X_i) \big\} + \widehat{q}_\mathcal{I}(X_i) \right]\right),
$$

其中 $\widehat{p}_{\mathcal{I}}(x)$ 为广义倾向得分函数 $p(A\in \mathcal{I}|X=x)$ 的估计。

## 演示代码

下面展示如何在真实数据上应用该学习器分别进行策略学习与策略评估。

### 1. 策略学习

```python
# To find the optimal I2DR by the deep jump learner on the Real Data 
# of Warfarin Dosing (20 features)

# code used to import the learner  
from causaldm.learners.CPL13.cont.Deep_Jump_Learner.DJL_opt import *

# real data generator
data_gen = data_generator.RealDataGenerator(file_name='real_envir.pickle') 

n = 300 # total number of visit 

# deep jump learner

DJL_partition, DJL_agent = DJLearn_opt(data_gen, n, seed=2333, mlp_max_iter=50)
```

**解读：** 连续动作空间的估计最优划分为 \[0.0, 0.033, 0.067, 0.1, 0.133, 0.167, 0.333, 1\]，耗时 0.5 分钟。

```python
#Demo code to find an optimal regime
DJL_agent.opt_policy(DJL_partition, np.array(DJL_agent.train_data['xt'][0]).reshape(1,-1))
```

**解读：** 第 0 位患者的估计最优方案（I2DR）为 \[0.333, 1.0\]。

### 2. 策略评估

```python
# To evaluate the deep jump learner on the Real Data of Warfarin Dosing (20 features)

# code used to import the learner  
from causaldm.learners.CPL13.cont.Deep_Jump_Learner.DJL_eval import *

# real data generator
data_gen = data_generator.RealDataGenerator(file_name='real_envir.pickle') 

# policy to be evaluate
def pi_evaluate(context):
    act_list = np.linspace(0, 1, 100)
    x_max = np.max(np.array([data_gen.org_data.iloc[i]['xt'] for i in range(len(data_gen.org_data))]), 0)
    x_min = np.min(np.array([data_gen.org_data.iloc[i]['xt'] for i in range(len(data_gen.org_data))]), 0)
    val = []
    for act in act_list:
        val.append(data_gen.regr_mean.predict(np.append(np.array(context),np.array(act)).reshape(1, len(context)+1))[0])
    return act_list[val.index(max(val))] 

n = 100 # total number of visit 

# policy evaluation

DJLearn_eval(data_gen, n, pi_evaluate, seed=2333, mlp_max_iter=10)
```

**解读：** 分析结果显示：在样本量 $n=100$、特征数 $p=20$ 下，校准后最优策略的估计价值为 -0.1。

## 参考文献

[1] Cai, H., Shi, C., Song, R., & Lu, W. (2021). Deep jump learning for off-policy evaluation in continuous treatment settings. Advances in Neural Information Processing Systems, 34.

[2] Cai, H., Shi, C., Song, R., & Lu, W. (2021). Jump Interval-Learning for Individualized Decision Making. arXiv preprint arXiv:2111.08885.

[3] Zhu, L., Lu, W., Kosorok, M. R., & Song, R. (2020, August). Kernel assisted learning for personalized dose finding. In Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (pp. 56-65).

[4] Kallus, N., & Zhou, A. (2018, March). Policy evaluation and optimization with continuous treatments. In International conference on artificial intelligence and statistics (pp. 1243-1251). PMLR.
