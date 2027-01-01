# 第 5 章 Poisson 回归

> 中文精读笔记，要点归纳为主。原书版权归 Göran Broström / CRC Press 所有。

## 5.1 Poisson 分布速览

- 计数数据 $P(X=k)=\lambda^k e^{-\lambda}/k!$；$\lambda$ 同时是均值与方差。
- $\lambda$ 大时形态趋近正态。
- R 中四件套 `dpois / ppois / qpois / rpois`（所有分布皆同此命名规则）。
- **过散度检验（例 5.1）**：19 世纪瑞典婚内生育数明显过散——均值 4.55 vs 方差 8.59，不满足 Poisson"均值=方差"的约束。判断手法极简：比较样本均值与方差，或叠画同均值的理论分布。这个诊断习惯值得移植到任何计数回归前。

## 5.2 Poisson 回归与 Cox 回归的等价性（Johansen 1983）

本章最有理论价值的部分：** Cox 回归可以完全复刻为 Poisson 回归**。构造步骤：

1. 用 `toBinary(dat)` 在每个观测失败时间处"快照"风险集，生成新数据框（新增 `riskset`、`risktime`、`orig.row` 三列）；
2. 拟合 `glm(event ~ riskset + x, family = poisson)`，其中 `riskset` 必须作为因子进入；
3. 结果：协变量 `x` 的系数与 `coxreg` **完全相同**；截距 + `riskset` 系数经 `exp()` 变换后就是基线风险原子，与 `hazards(fit, cum = FALSE)` 输出逐点相等。

- 类似地，`method = "ml"` 的 Cox 回归等价于 **cloglog 联接的 binomial glm**（对应离散时间 PH，呼应第 3.5 节）。
- **实用边界**：这只在小数据上可行——`toBinary` 的输出会爆炸（`child` 数据会产生 5600 万行的中间表）。所以这个等价性的价值在于**理解** Cox 部分似然 = Poisson 风险集回归，而非日常计算。

## 5.3 表格型生存数据：Poisson 回归的主战场

Poisson 回归替代 Cox 并无优势；它真正的用武之地是**聚合表格数据**（人口/死亡按年龄×性别×年份汇总）。

### 例 5.2：瑞典 61–80 岁死亡率，2019 vs 2020（COVID 效应）

模型设定：$D_{ij}\sim\text{Poisson}(\lambda_{ij}P_{ij})$，展开后 $\log$ 尺度上：

$$\log\lambda_{ij}P_{ij} = \log(P_{ij}) + \gamma + \alpha_i + \beta\, j$$

**关键点：$\log(P_{ij})$ 是 offset**——把暴露量（近似暴露时间）固定进模型，不估其系数。

```r
swe$age <- factor(swe$age)   # 年龄先做因子，不预设线性
fit <- glm(deaths ~ offset(log(pop)) + year + sex + age,
           family = poisson, data = swe)
drop1(fit, test = "Chisq")
```

- `drop1()` 做逐项删除的 LR 检验：year、sex、age 全部极显著；`year2020` 系数 0.084 ⟹ 2020 年死亡率显著高于 2019（COVID 影响），打破了"死亡率逐年下降"的常规。
- **PH 与交互的联动判断**：加 `year * age` 交互检验"2019 的优势在各年龄是否恒定"——交互不显著 ⟹ 在这个以 sex 为协变量的生存模型里，**比例风险成立**。这是用表格数据检查 PH 的标准操作。
- 有交互时 `drop1` 只检验交互项本身（主效应在交互存在下无直接意义，呼应第 4 章居中问题）。
- 模型曲线 vs 原始率的差异：模型图高于原始率图，因为模型以女性为参考类画的是女性曲线；原始率图用 **occurrence–exposure rate**（事件数 ÷ 暴露时间，年均人口是暴露时间的良好近似）直接计算。
- 作者自评：直接用裸 `glm` 做这套分析"可行但繁琐"，第 7 章的 `tpchreg` 才是顺手的工具。

## 本章要点自测

1. `toBinary` 构造的快照数据中，`riskset` 因子的系数为什么对应基线风险原子？
2. 表格数据 Poisson 回归中 offset 为什么必须是 $\log(P)$ 而不是 $P$？
3. 如何用"年份×年龄交互是否显著"来回应比例风险问题？
