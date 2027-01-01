# MIMIC III（三阶段）

在本笔记本中，我们对 MIMIC III 数据进行三阶段分析：先分析中介效应，再评估所关注策略并计算最优策略。依据因果结构学习的结果，此处将 Glucose 与 PaO2_FiO2 视为混杂因子/状态，IV_Input 为动作，SOFA 为中介变量。

```python
import pandas as pd
import pickle
import numpy as np
import pandas as pd
file = open('mimic3_MDTR_data_dict_3stage_V2.pickle', 'rb')
mimic3_MDTR = pickle.load(file)
state, action, mediator, reward = mimic3_MDTR.values()
reward.iloc[np.where(reward['Died_within_48H']==-1)[0],-1]=0 # change the discrete action to binary
MDTR_data = pd.read_csv('mimic3_MDTR_3stage_V2.csv')
MDTR_data.iloc[np.where(MDTR_data['Died_within_48H']==-1)[0],-1]=0
MDTR_data.head()
```

# CEL：三阶段中介分析

在三阶段设定下，我们比较「在全部三个阶段均给予静脉补液」的目标治疗方案与「不给予任何治疗」的对照方案，分析治疗对研究终点 Died_within_48H 的效应。采用 [1] 提出的基于 Q-learning 的估计量，基于观测数据考察目标方案的自然直接效应与自然间接效应。以下代码块的估计结果汇总如下，括号内为 bootstrap 标准误：

| NDE         | NIE        | TE          |
|---|---|---|
| -.213(.695) | .156(.647) | -.057(.284) |

```python
from causaldm.learners.CEL.MA import Mediated_QLearning
MediatedQLearn = Mediated_QLearning.Mediated_QLearning()
N=len(state)
regime_control = pd.DataFrame({'IV_Input_1':[0]*N,'IV_Input_2':[0]*N, 'IV_Input_3':[0]*N}).set_index(state.index)
regime_target = pd.DataFrame({'IV_Input_1':[1]*N,'IV_Input_2':[1]*N, 'IV_Input_3':[1]*N}).set_index(state.index)
MediatedQLearn.train(state, action, mediator, reward, T=3, dim_state = 2, dim_mediator = 1, 
                     regime_target = regime_target, regime_control = regime_control,bootstrap = False)
MediatedQLearn.est_NDE_NIE()
MediatedQLearn.NIE, MediatedQLearn.NDE, MediatedQLearn.TE
```

```python
MediatedQLearn.train(state, action, mediator, reward, T=3, dim_state = 2, dim_mediator = 1, 
                     regime_target = regime_target, regime_control = regime_control,bootstrap = True, n_bs = 500)
MediatedQLearn._predict_value_boots()
MediatedQLearn.NIE_se, MediatedQLearn.NDE_se, MediatedQLearn.TE_se
```

## CPL：三阶段策略评估

```python
from causaldm.learners.CPL13.disc import QLearning
```

作为示例，我们使用 **Q-learning** 算法基于观测数据评估策略，线性回归模型定义如下：

$$
Q_1(s,a_1,\boldsymbol{\beta}) = &\beta_{00}+\beta_{01}*\textrm{Glucose}_1+\beta_{02}*\textrm{PaO2_FiO2}_1\\

                    &I(a_1=1)*\{\beta_{10}+\beta_{11}*\textrm{Glucose}_1+\beta_{12}*\textrm{PaO2_FiO2}_1\},\\

Q_2(s,a_2,\boldsymbol{\mu}) = &\mu_{00}+\mu_{01}*\textrm{Glucose}_1+\mu_{02}*\textrm{PaO2_FiO2}_1+\mu_{03}*\textrm{SOFA}_1+\\

                    &\mu_{04}*\textrm{Glucose}_2+\mu_{05}*\textrm{PaO2_FiO2}_2+\\

                    &I(a_2=1)*\{\mu_{10}+\mu_{11}*\textrm{Glucose}_2+\mu_{12}*\textrm{PaO2_FiO2}_2+\mu_{13}*\textrm{SOFA}_1\},\\

Q_3(s,a_3,\boldsymbol{\theta}) = &\theta_{00}+\theta_{01}*\textrm{Glucose}_1+\theta_{02}*\textrm{PaO2_FiO2}_1+\theta_{03}*\textrm{SOFA}_1+\\

                    &\theta_{04}*\textrm{Glucose}_2+\theta_{05}*\textrm{PaO2_FiO2}_2+\theta_{06}*\textrm{SOFA}_2+\\

                    &\theta_{07}*\textrm{Glucose}_3+\theta_{08}*\textrm{PaO2_FiO2}_3+\\

                    &I(a_2=1)*\{\theta_{10}+\theta_{11}*\textrm{Glucose}_3+\theta_{12}*\textrm{PaO2_FiO2}_3\}
$$

使用下面的代码，我们评估了两个目标方案（regimes）。第一个是「在所有阶段均不治疗」的固定治疗方案（Policy1），估计价值为 .8991；另一个是「在所有阶段均给予治疗」的固定治疗方案（Policy2），估计价值为 .8246。因此 Policy2 相对 Policy1 的治疗效应为 -.0745，提示接受静脉补液会提高死亡率。

```python
MDTR_data.rename(columns = {'Died_within_48H':'R',
                            'Glucose_1':'S1_1', 'Glucose_2':'S1_2','Glucose_3':'S1_3',
                            'PaO2_FiO2_1':'S3_1', 'PaO2_FiO2_2':'S3_2','PaO2_FiO2_3':'S3_3',
                            'SOFA_1':'S4_1', 'SOFA_2':'S4_2', 'SOFA_3':'S4_3',
                            'IV_Input_1':'A1','IV_Input_2':'A2', 'IV_Input_3':'A3'}, inplace = True)
R = MDTR_data['R'] #lower the better
S = MDTR_data[['S1_1','S1_2','S1_3','S3_1','S3_2','S3_3','S4_1','S4_2','S4_3']]
A = MDTR_data[['A1','A2', 'A3']]
# specify the model you would like to use
model_info = [{"model": "R~S1_1+S3_1+A1+S1_1*A1+S3_1*A1",
              'action_space':{'A1':[0,1]}},
             {"model": "R~S1_1+S3_1+S4_1+S1_2+S3_2+A2+S1_2*A2+S3_2*A2+S4_1*A2",
              'action_space':{'A2':[0,1]}},
             {"model": "R~S1_1+S3_1+S4_1+S1_2+S3_2+S4_2+S1_3+S3_3+A3+S1_3*A3+S3_3*A3+S4_2*A3",
              'action_space':{'A3':[0,1]}}]
```

```python
# Evaluating the policy with no treatment
N=len(S)
regime = pd.DataFrame({'A1':[0]*N,
                      'A2':[0]*N,
                     'A3':[0]*N}).set_index(S.index)
#evaluate the regime
QLearn = QLearning.QLearning()
QLearn.train(S, A, R, model_info, T=3, regime = regime, evaluate = True, mimic3_clip = True)
QLearn.predict_value(S)
```

```python
# Evaluating the policy that gives IV input at both stages
N=len(S)
regime = pd.DataFrame({'A1':[1]*N,
                      'A2':[1]*N,
                     'A3':[1]*N}).set_index(S.index)
#evaluate the regime
QLearn = QLearning.QLearning()
QLearn.train(S, A, R, model_info, T=3, regime = regime, evaluate = True, mimic3_clip = True)
QLearn.predict_value(S)
```

## CPL：三阶段策略优化

进一步，为寻找使期望价值最大的最优策略，我们再次使用 **Q-learning** 算法进行策略优化。采用上述回归模型与以下代码，估计得到的最优方案如下：

- 阶段 1：

  1.  若 $.0001*\textrm{Glucose}_1+.0012*\textrm{PaO2_FiO2}_1>.0551$，推荐 $A=0$（IV_Input = 0）；

  2.  否则，推荐 $A=1$（IV_Input = 1）。

- 阶段 2：

  1.  若 $.0002*\textrm{Glucose}_2-.00001*\textrm{PaO2_FiO2}_2+.0070*\textrm{SOFA}_1<.0721$，推荐 $A=0$（IV_Input = 0）；

  2.  否则，推荐 $A=1$（IV_Input = 1）。

- 阶段 3：

  1.  若 $-.0005*\textrm{Glucose}_2+.0008*\textrm{PaO2_FiO2}_2-.0114*\textrm{SOFA}_2<.2068$，推荐 $A=0$（IV_Input = 0）；

  2.  否则，推荐 $A=1$（IV_Input = 1）。

将该估计最优方案应用于观测数据中的个体，各患者的方案组合汇总如下：

| \# 患者数 | IV_Input 1 | IV_Input 2 | IV_Input 3 |
|---|---|---|---|
| 23          | 1          | 1          | 0          |
| 10          | 1          | 0          | 0          |
| 5           | 1          | 1          | 1          |
| 4           | 0          | 0          | 0          |
| 4           | 0          | 1          | 0          |
| 4           | 0          | 1          | 1          |
| 2           | 0          | 0          | 1          |
| 2           | 1          | 0          | 1          |

估计最优策略的估计价值为 **.9637**。

```python
# initialize the learner
QLearn = QLearning.QLearning()
# train the policy
QLearn.train(S, A, R, model_info, T=3, mimic3_clip = True)
# get the summary of the fitted Q models using the following code
#print("fitted model Q0:",QLearn.fitted_model[0].summary())
#print("fitted model Q1:",QLearn.fitted_model[1].summary())
#4. recommend action
opt_d = QLearn.recommend_action(S).value_counts()
#5. get the estimated value of the optimal regime
V_hat = QLearn.predict_value(S)
print("opt_d:",opt_d)
print("opt value:",V_hat)
```

## 参考文献

[1] Zheng, W., & van der Laan, M. (2017). Longitudinal mediation analysis with time-varying mediators and exposures, with application to survival outcomes. *Journal of causal inference*, 5(2).
