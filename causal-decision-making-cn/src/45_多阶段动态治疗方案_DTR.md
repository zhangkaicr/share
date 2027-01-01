# 多阶段动态治疗方案（DTR）

## 问题设定

假设有一个数据集包含 $N$ 个个体的观测，每个个体有 $T$ 次观测。对第 $i$ 个个体，观测数据结构为 $(\boldsymbol{S}_{1i},A_{1i},\cdots,\boldsymbol{S}_{Ti},A_{Ti},R_i), i=1,\cdots, N$。记 $h_{ti}=\{\boldsymbol{S}_{1i},A_{1i},\cdots,\boldsymbol{S}_{ti}\}$ 为截至第 $t$ 步所观测到的全部信息，对任意变量 $W$ 记 $\bar{W}_t=(W_1, W_2, \cdots, W_t)$，并令 $R(\bar{a}_T)$ 表示在采取动作序列 $\bar{a}_T$ 时所能观测到的潜在回报。

## 真实数据

来自 DTR 网站（DTR book）的 `datamdp` 数据集。
