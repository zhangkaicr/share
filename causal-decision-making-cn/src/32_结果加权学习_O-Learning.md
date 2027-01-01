# 结果加权学习（Outcome Weighted Learning）

## 主要思路

策略学习的一个自然想法是：在行为策略表现良好的区域尽量贴近该行为策略。结果加权学习（Outcome Weighted Learning, OWL）正基于类似思想。OWL 最初在 [1] 中针对二值处理提出，并在 [3] 中扩展到多处理情形。OWL 的基础是如下等价关系：最大化 $V(\pi)$ 等价于求解

$$
\text{arg min}_{\pi} \mathbb{E}\Big[ \frac{Y_i}{b(A_i|X_i)}\mathbb{I}(A_i \neq \pi(X_i))\Big].
$$

当 $Y_i$ 非负时，该目标对应一个代价敏感分类（cost-sensitive classification）问题的目标函数，其中 ${Y_i}/{b(A_i|X_i)}$ 为权重，$A_i$ 为真实标签，$\pi$ 为待学习分类器。直观上，$Y_i$ 越大意味着权重越大，鼓励策略采取与观测相同的动作；而奖励较小则作用相反。这正是该估计量被称为「结果加权」的原因。$b(A_i|X_i)$ 用于消除抽样偏倚。

基于该等价关系，OWL 的关键步骤如下：

1.  将数据点 $i$ 的权重估计为 $w_i = (Y_i + c) / b(A_i|X_i)$

    1.  其中 $c$ 为常数，使 $Y_i + c$ 全部非负，这是使用代价敏感分类算法所必需的。注意该平移不影响 (1) 的解，但在有限样本下可能造成不稳定。

    2.  在二值处理下，我们采用 [2] 的方法估计平移常数，从而使算法具有自适应性。

2.  用用户指定的代价敏感分类器求解策略。理论基于支持向量机（SVM）建立。

## 演示

```python
# A demo with code on how to use the package
from causaldm.learners.CPL13.disc import OWL
from causaldm.test import shared_simulation
from causaldm.test import OWL_simu
from causaldm.metric import metric
import numpy as np
```

```python
# generate sample data
instance = OWL_simu.generate_test_case(setup = 'case1', N = 1000, seed = 0, p = 5, sigma = 1)
X, A, Y = instance['XAY']
```

```python
# initialize the learner
owl = OWL.OutcomeWeightedLearning()
# specify the classifier you would like to use
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
clf = SVC(kernel='linear') # fit_intercept = True, 
# Cs = np.logspace(-6, -1, 10)
# clf = GridSearchCV(estimator=clf, param_grid=dict(C=Cs),
#                    n_jobs=-1)

# specify the assignment_prob probability, if your data is from an experiment 
assignment_prob = np.ones(len(A)) / 0.5

# train the policy
owl.train(X, A, Y, classifier = clf, assignment_prob = assignment_prob)
```

```python
# recommend action
owl.recommend_action(X)[:10]
```

## 稀疏 OWL

许多应用中特征数量很大。[4] 通过假设稀疏结构（即大多数特征对策略不起作用）将 OWL 扩展到此类场景。在该假设下，[4] 提出惩罚式策略学习器，并证明了其相合性与渐近分布。值得注意的是，该方法还能同时实现变量选择。

## 参考文献

1.  Zhao, Yingqi, et al. “Estimating individualized treatment rules using outcome weighted learning.” Journal of the American Statistical Association 107.499 (2012): 1106-1118.

2.  Liu, Ying, et al. “Augmented outcome‐weighted learning for estimating optimal dynamic treatment regimens.” Statistics in medicine 37.26 (2018): 3776-3788.

3.  Lou, Zhilan, Jun Shao, and Menggang Yu. “Optimal treatment assignment to maximize expected outcome with multiple treatments.” Biometrics 74.2 (2018): 506-516.

4.  Song, Rui, et al. “On sparse representation for optimal individualized treatment selection with penalized outcome weighted learning.” Stat 4.1 (2015): 59-68.

## A1：推导

$$
\begin{aligned}
V(\pi)
&= \mathbb{E}_{A_i \sim b(X_i)}\Big[ \frac{\mathbb{I}(A_i = \pi(X_i))}{b(A_i|X_i)}Y_i\Big]\\
&= \mathbb{E}_{A_i \sim b(X_i)}\Big[ \frac{1 - \mathbb{I}(A_i \neq \pi(X_i))}{b(A_i|X_i)}Y_i\Big]\\
&= \text{const} - \mathbb{E}_{A_i \sim b(X_i)}\Big[ \frac{\mathbb{I}(A_i \neq \pi(X_i))}{b(A_i|X_i)}Y_i\Big]\\
&= \text{const} - \mathbb{E}_{A_i \sim b(X_i)}\Big[ \frac{Y_i}{b(A_i|X_i)}\mathbb{I}(A_i \neq \pi(X_i))\Big].
\end{aligned}
$$
