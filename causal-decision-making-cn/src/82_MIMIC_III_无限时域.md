# MIMIC III（无限时域）

在本笔记本中，我们对 MIMIC III 数据进行无限时域分析：先分析中介效应，再评估所关注策略并计算最优策略。依据因果结构学习的结果，此处将 Glucose 与 PaO2_FiO2 视为混杂因子/状态，IV_Input 为动作，SOFA 为中介变量。

```python
import pandas as pd
import numpy as np
import pandas as pd
import pickle
file = open('mimic3_MRL_data_dict_V2.pickle', 'rb')
mimic3_MRL = pickle.load(file)
mimic3_MRL['reward'] = [1 if r == 0 else r for r in mimic3_MRL['reward']]
mimic3_MRL['reward'] = [0 if r == -1 else r for r in mimic3_MRL['reward']]
MRL_df = pd.read_csv('mimic3_MRL_df_V2.csv')
MRL_df.iloc[np.where(MRL_df['Died_within_48H']==0)[0],-1]=1
MRL_df.iloc[np.where(MRL_df['Died_within_48H']==-1)[0],-1]=0
MRL_df[MRL_df.icustayid==1006]
```

## CEL：无限时域中介分析

我们参照强化学习文献处理 MIMIC III 数据：将最终阶段之前每一阶段的奖励设为 0，最终阶段奖励设为观测到的「Died within 48H」。本节分析「始终给予静脉补液」的目标策略相对「完全不给予静脉补液」的对照策略的平均处理效应（ATE）。采用 [1] 提出的多重稳健估计量，将 ATE 分解为四个分量：即时自然直接效应（INDE）、即时自然中介效应（INME）、延迟自然直接效应（DNDE）与延迟自然中介效应（DNME），并分别估计。估计结果汇总如下，括号内为标准误：

| INDE          | INME         | DNDE         | DNME         | ATE           |
|---|---|---|---|---|
| -.0261(.0088) | .0042(.0036) | .0024(.0023) | .0007(.0012) | -.0188(.0069) |

具体而言，目标策略的 ATE 显著为负，效应量为 .0184。进一步看，DNME 与 DNDE 不显著，而 INDE 与 INME 均具统计显著性。再结合效应量可以认为：平均处理效应主要直接来自目标治疗方案所产生的动作，而可归因于中介变量的部分可忽略不计。

```python
from causaldm.learners.CEL.MA import ME_MDP
```

```python
# Control Policy
def control_policy(state = None, dim_state=None, action=None, get_a = False):
    # fixed policy with fixed action 0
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
#Fixed hyper-parameter--no need to modify
MCMC = 50
truncate = 50
problearner_parameters = {"splitter":["best","random"], "max_depth" : range(1,50)},
dim_state=2; dim_mediator = 1
ratio_ndim = 10
d = 2
L = 5
scaler = 'Identity'
method = "Robust"
seed = 0
r_model = "OLS"
Q_settings = {'scaler': 'Identity','product_tensor': False, 'beta': 3/7, 
              'include_intercept': False, 
              'penalty': 10**(-4),'d': d, 'min_L': L, 't_dependent_Q': False}
```

```python
Robust_est = ME_MDP.evaluator(mimic3_MRL, r_model = r_model,
                     problearner_parameters = problearner_parameters,
                     ratio_ndim = ratio_ndim, truncate = truncate, l2penalty = 10**(-4),
                     target_policy=target_policy, control_policy = control_policy, 
                     dim_state = dim_state, dim_mediator = dim_mediator, 
                     Q_settings = Q_settings,
                     MCMC = MCMC,
                     seed = seed, nature_decomp = True, method = method)

Robust_est.estimate_DE_ME()
Robust_est.est_IDE, Robust_est.IME, Robust_est.DDE, Robust_est.DME, Robust_est.TE
```

```python
Robust_est.IDE_se, Robust_est.IME_se, Robust_est.DDE_se, Robust_est.DME_se, Robust_est.TE_se
```

## 参考文献

[1] Ge, L., Wang, J., Shi, C., Wu, Z., & Song, R. (2023). A Reinforcement Learning Framework for Dynamic Mediation Analysis. *arXiv preprint arXiv:2301.13348*.
