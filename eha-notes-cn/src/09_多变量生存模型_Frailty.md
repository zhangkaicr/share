# 第 9 章 多变量生存模型（Frailty）

> 中文精读笔记，要点归纳为主。原书版权归 Göran Broström / CRC Press 所有。

## 9.1 开篇例：混合分布的"选择效应"

两个等大的指数组（$\lambda_1 \ne \lambda_2$）混合后，总体风险函数为加权平均：

$$h(t) = \omega(t)\lambda_1 + (1-\omega(t))\lambda_2,\qquad \omega(t)=\frac{e^{-\lambda_1 t}}{e^{-\lambda_1 t}+e^{-\lambda_2 t}}$$

极限行为 $h(t)\to\min(\lambda_1,\lambda_2)$：**弱者先死，幸存队列越来越"强壮"，总体风险曲线单调下降趋于最强组的水平**——这就是 Vaupel 等人 1979 年提出 frailty 概念的核心（"个体比队列老得快"）。

- **关键识别问题**：仅凭数据无法区分"齐次总体 + 下降的风险曲线"与"异质总体 + 各自常数风险"。
- 推论：**个体 frailty 模型（$Z_i$ 独立同分布）识别性差，作者建议回避**。

## 9.2 共享 frailty（shared frailty）

- 与线性模型中的层次模型/混合效应模型对应。假设**组间独立、组内相关**，最自然的用法。
- 结构：分层 Cox（每层一条基线）+ 层级乘子 $h_{i0}(t)=Z_i h_0(t)$，即

$$h_i(t;\mathbf{x}) = h_0(t)\,e^{\boldsymbol\beta\mathbf{x}+U_i},\qquad U_i\sim N(0,\sigma^2)$$

$Z$ 也可取 gamma 分布。实现用 **`coxme`** 包：

```r
fit <- coxme(Surv(next.ivl, event) ~ age + ses + parity + (1 | id), data = fe)
```

- `sigma^2` 无 p 值：$\sigma=0$ 在参数空间**边界**上，普通渐近理论失效。
- **经验做法**：拟合无 frailty 的对照模型，比较 integrated loglik；差值 Δ ≈ 486，取 $2\Delta$ 当 $\chi^2(1)$、p 值减半——边界情形的近似校正。
- 本例结论：母亲间生育间隔的异质性很强（$\sigma^2=0.565$）。
- **参数化替代**：`glmmML`（Poisson + `survSplit` 切片 + offset），`cluster = id, method = "ghq"`，混合分布尺度 0.851——结论一致，但作者推荐非参数的 coxme。

### ⚠️ NA 陷阱（本章最重要的警示案例）

oldmort 数据用 `(1 | m.id)` 拟合 frailty 后，loglik 是 -5693；直接与全样本 fixed-effects 模型（loglik -13558）比较会得出"frailty 效应巨大"的错觉。真相：**m.id 缺失近 50%，coxme 默认按行删除 NA**，两次分析根本不在同一个数据集上。先 `oldmort[!is.na(m.id), ]` 再拟合无 frailty 模型，loglik -5693.8 vs -5693.4——**完全没有 frailty 效应**。

教训：
1. `coxme` 输出的 "observations deleted due to missingness" 警告必须当回事；
2. 模型比较前先统一样本；多步比较中极易忘记。

## 9.3 分层替代 frailty

- 分层 = 每个母亲一层，生育间隔只与同一母亲的其他间隔比较。
- **代价**：层内常数的协变量（如 ses）效应无法估计；层内变化的协变量（parity、母亲年龄、prev.ivl）适合分层分析。
- 对比结果：分层后 parity 效应增强（-0.084 → -0.329）、prev.ivl 效应减弱（-0.319 → -0.054）——聚合比较会稀释"产次"效应、放大"前次间隔"效应。
- 例外技巧：层内常数协变量可以只以**交互项**形式进入分层模型（不进主效应）——第 10 章 `mage` 就是这个用法。

## 本章要点自测

1. 混合分布的选择效应如何"制造"出下降的总体风险曲线？为什么个体 frailty 模型识别性差？
2. 边界参数的"χ² 减半 p 值"近似怎么来的？
3. NA 行删除如何污染模型比较？
