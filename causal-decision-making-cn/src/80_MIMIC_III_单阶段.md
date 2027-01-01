# MIMIC III（单阶段）

在本笔记本中，我们对 MIMIC III 数据进行单阶段分析：先分析中介效应，再评估所关注策略并计算最优策略。依据因果结构学习的结果，此处将 Glucose 与 PaO2_FiO2 视为混杂因子/状态，IV_Input 为动作，SOFA 为中介变量。

```python
import pandas as pd
import numpy as np
single_data = pd.read_csv('mimic3_single_stage.csv')
single_data.iloc[np.where(single_data['IV Input']<1)[0],3]=0 # change the discrete action to binary
single_data.iloc[np.where(single_data['IV Input']>=1)[0],3]=1 # change the discrete action to binary
single_data.iloc[np.where(single_data['Died within 48H']==-1)[0],-1]=0 # change the discrete action to binary
single_data.head(6)
```

```python
single_data.shape
```

```python
state = np.array(single_data[['Glucose','PaO2_FiO2']])
action = np.array(single_data[['IV Input']])
mediator = np.array(single_data[['SOFA']])
reward = np.array(single_data[['Died within 48H']])
single_dataset = {'state':state,'action':action,'mediator':mediator,'reward':reward}
```

# CEL：单阶段中介分析

在单阶段设定下，我们比较「对所有患者均给予静脉补液」的目标治疗方案与「不给予任何治疗」的对照方案，分析治疗对研究终点 Died_within_48H 的效应。采用 [1] 提出的直接估计量、[2] 提出的 IPW 估计量与 [3] 提出的稳健估计量，基于观测数据考察目标方案的自然直接效应与自然间接效应。以下代码块的估计结果汇总如下：

|                  | NDE    | NIE    | TE     |
|---|--------|--------|--------|
| Direct Estimator | -.2132 | .0030  | -.2103 |
| IPW              | -.2332 | 0      | -.2332 |
| Robust           | -.2274 | -.0163 | -.2438 |

具体而言，与不治疗相比，始终给予静脉补液对生存率有负面影响，其中从动作直接到最终结果效应占主导。

```python
from causaldm.learners.CEL.MA.ME_Single import ME_Single
```

```python
# Control Policy
def control_policy(state = None, dim_state=None, action=None, get_a = False):
    if get_a:
        action_value = np.array([0])
    else:
        state = np.copy(state).reshape(-1,dim_state)
        NT = state.shape[0]
        if action is None:
            action_value = np.array([0]*NT)
        else:
            action = np.copy(action).flatten()
            if len(action) == 1 and NT>1:
                action = action * np.ones(NT)
            action_value = 1-action
    return action_value

def target_policy(state, dim_state = 1, action=None):
    state = np.copy(state).reshape((-1, dim_state))
    NT = state.shape[0]
    pa = 1 * np.ones(NT)
    if action is None:
        if NT == 1:
            pa = pa[0]
            prob_arr = np.array([1-pa, pa])
            action_value = np.random.choice([0, 1], 1, p=prob_arr)
        else:
            raise ValueError('No random for matrix input')
    else:
        action = np.copy(action).flatten()
        action_value = pa * action + (1-pa) * (1-action)
    return action_value
```

```python
problearner_parameters = {"splitter":["best","random"], "max_depth" : range(1,50)},
Direct_est = ME_Single(single_dataset, r_model = 'OLS',
                     problearner_parameters = problearner_parameters,
                     truncate = 50, 
                     target_policy=target_policy, control_policy = control_policy, 
                     dim_state = 2, dim_mediator = 1, 
                     MCMC = 50,
                     nature_decomp = True,
                     seed = 10,
                     method = 'Direct')

Direct_est.estimate_DE_ME()
Direct_est.est_DE, Direct_est.est_ME, Direct_est.est_TE,
```

```python
IPW_est = ME_Single(single_dataset, r_model = 'OLS',
                     problearner_parameters = problearner_parameters,
                     truncate = 50, 
                     target_policy=target_policy, control_policy = control_policy, 
                     dim_state = 2, dim_mediator = 1, 
                     MCMC = 50,
                     nature_decomp = True,
                     seed = 10,
                     method = 'IPW')

IPW_est.estimate_DE_ME()
IPW_est.est_DE, IPW_est.est_ME, IPW_est.est_TE,
```

```python
Robust_est = ME_Single(single_dataset, r_model = 'OLS',
                     problearner_parameters = problearner_parameters,
                     truncate = 50, 
                     target_policy=target_policy, control_policy = control_policy, 
                     dim_state = 2, dim_mediator = 1, 
                     MCMC = 50,
                     nature_decomp = True,
                     seed = 10,
                     method = 'Robust')

Robust_est.estimate_DE_ME()
Robust_est.est_DE, Robust_est.est_ME, Robust_est.est_TE,
```

## CPL：单阶段策略评估

```python
from causaldm.learners.CPL13.disc import QLearning
```

作为示例，我们使用 **Q-learning** 算法基于观测数据评估策略，线性回归模型定义如下：

$$
Q(s,a,\boldsymbol{\beta}) = &\beta_{00}+\beta_{01}*\textrm{Glucose}+\beta_{02}*\textrm{PaO2_FiO2}\\

                    &I(a_1=1)*\{\beta_{10}+\beta_{11}*\textrm{Glucose}+\beta_{12}*\textrm{PaO2_FiO2}\},
$$

使用下面的代码，我们评估了两个目标方案（regimes）。第一个是「始终不治疗」的固定治疗方案（Policy1），估计价值为 .9999；另一个是「始终给予治疗」的固定治疗方案（Policy2），估计价值为 .7646。因此 Policy2 相对 Policy1 的治疗效应为 -.2353，提示接受静脉补液会提高死亡率。

```python
single_data.rename(columns = {'Died within 48H':'R', 'Glucose':'S1', 'PaO2_FiO2':'S2', 'IV Input':'A'}, inplace = True)
R = single_data['R'] #lower the better
S = single_data[['S1','S2']]
A = single_data[['A']]
# specify the model you would like to use
model_info = [{"model": "R~S1+S2+A+S1*A+S2*A",
              'action_space':{'A':[0,1]}}]
```

```python
# Evaluating the policy with no treatment
N=len(S)
regime = pd.DataFrame({'A':[0]*N}).set_index(S.index)
#evaluate the regime
QLearn = QLearning.QLearning()
QLearn.train(S, A, R, model_info, T=1, regime = regime, evaluate = True, mimic3_clip = True)
QLearn.predict_value(S)
```

```python
# Evaluating the policy that gives IV input at both stages
N=len(S)
regime = pd.DataFrame({'A':[1]*N}).set_index(S.index)
#evaluate the regime
QLearn = QLearning.QLearning()
QLearn.train(S, A, R, model_info, T=1, regime = regime, evaluate = True, mimic3_clip = True)
QLearn.predict_value(S)
```

## CPL：单阶段策略优化

进一步，为寻找使期望价值最大的最优策略，我们再次使用 **Q-learning** 算法进行策略优化。采用上述回归模型与以下代码，估计得到的最优方案如下：

1.  若 $-.0003*\textrm{Glucose}+.0012*\textrm{PaO2_FiO2}<.5633$，推荐 $A=0$（IV_Input = 0）；

2.  否则，推荐 $A=1$（IV_Input = 1）。

将该估计最优方案应用于观测数据中的个体，各患者的方案分布汇总如下：

| \# 患者数 | IV_Input |
|----|----|
| 51 | 0 |
| 6 | 1 |
| 估计最优策略的估计价值为 **.9999**。 |  |

```python
# initialize the learner
QLearn = QLearning.QLearning()
# train the policy
QLearn.train(S, A, R, model_info, T=1, mimic3_clip = True)
# get the summary of the fitted Q models using the following code
print("fitted model Q0:",QLearn.fitted_model[0].summary())
#4. recommend action
opt_d = QLearn.recommend_action(S).value_counts()
#5. get the estimated value of the optimal regime
V_hat = QLearn.predict_value(S)
print("opt_d:",opt_d)
print("opt value:",V_hat)
```

## 参考文献

[1] Robins, J. M. and Greenland, S. Identifiability and exchangeability for direct and indirect effects. *Epidemiology*, pp. 143–155, 1992.

[2] Hong, G. (2010). Ratio of mediator probability weighting for estimating natural direct and indirect effects. In *Proceedings of the American Statistical Association, biometrics section* (pp. 2401-2415).

[3] Tchetgen, E. J. T., & Shpitser, I. (2012). Semiparametric theory for causal mediation analysis: efficiency bounds, multiple robustness, and sensitivity analysis. *Annals of statistics*, 40(3), 1816.
