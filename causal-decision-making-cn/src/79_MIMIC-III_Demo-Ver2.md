# MIMIC-III Demo-Ver2

[MIMIC-III](https://www.kaggle.com/datasets/asjad99/mimiciii) 是一个大型开放获取、匿名化的单中心数据库，包含 2001–2012 年间在波士顿一家教学医院收集的 61,532 次重症监护入院的综合临床数据。该数据集包含符合 sepsis-3 定义标准的脓毒症患者队列的 47 个特征（包括人口学信息、生命体征与实验室检查结果）。

出于隐私考虑，我们使用了 Kaggle 上公开可获得的原始 MIMIC-III 数据的一个子集。为便于演示，我们选取若干有代表性的特征用于后续分析：

- **Glucose**：患者血糖值

- **PaO2_FiO2**：氧分压（PaO2）/吸入氧浓度（FIO2）之比

- **SOFA**：脓毒症相关器官功能衰竭评分，用于描述器官功能障碍/衰竭

- **iv-input**：给予患者的液体输入量

- **died_within_48h_of_out_time**：给药 48 小时后患者的死亡状态

接下来的小节将从因果发现学习出发，从数据中学习显著的因果图，再通过因果效应学习量化治疗（'iv_input'）对结果（死亡状态，数据中记为 'died_within_48h_of_out_time'）的效应。

# 因果发现学习

```python
%load_ext autoreload
%autoreload 2

##### Import Packages 
from utils import *
from notear import *

from numpy.random import randn
from random import seed as rseed
from numpy.random import seed as npseed

import numpy as np
import pandas as pd
import os
import pickle
import random
import math
import time 

from datetime import datetime

import matplotlib.pyplot as plt

from multiprocessing import Pool

from tqdm import tqdm
from functools import partial 
os.environ["OMP_NUM_THREADS"] = "1"
```

```python
mimic3_data = pd.read_csv('mimic3_single_stage.csv')
mimic3_data.loc[mimic3_data['Died within 48H'] == -1.0,'Died within 48H']=0
```

```python
mimic3_data.head(6)
```

```python
# --- Estimated DAG based on NOTEARS 

mimic3_data_final = mimic3_data  

selected = ['Glucose', 'PaO2_FiO2', 'IV Input', 'SOFA', 'Died within 48H']

sample_demo = mimic3_data_final[selected]
est_mt = notears_linear(np.array(sample_demo), lambda1=0, loss_type='l2',w_threshold=0.1)

# --- Refit Associated Matrix under LSEM 

est_mt, _ = refit(sample_demo, est_mt, selected) 

# --- Plot Associated Estimated DAG based on NOTEARS 

#plot_net(est_mt, labels_name=selected, file_name='demo_res_net')
#topo_list = np.array(selected)[list(nx.topological_sort(nx.DiGraph(est_mt)))].tolist()
#topo_list.reverse()
#print('Topological order from top to buttom:\n', topo_list)
```

# 因果效应学习

为简化起见，我们将数据分为两个治疗组：静脉补液量大于等于 $1$ 的「高补液组（High-IV-Input）」，以及补液量小于 $1$ 的「低补液组（Low-IV-Input）」。我们关注较高液体摄入量治疗是否能够降低患者的 SOFA 评分以及给药后 48 小时内的死亡率。

基于此，将「高补液组」设为治疗组 $A=1$，「低补液组」设为对照组 $A=0$。

```python
data_CEL_selected = mimic3_data.copy()
data_CEL_selected.loc[data_CEL_selected['IV Input']>=1,'IV Input']=1 # change the discrete action to binary
data_CEL_selected.loc[data_CEL_selected['IV Input']<1,'IV Input']=0 # change the discrete action to binary

data_CEL_selected.head(6)
```

```python
print( "The number of patients in treatment group is ", len(np.where(mimic3_data['IV Input']>=1)[0]), ";\n", "The number of patients in control group is ", len(np.where(mimic3_data['IV Input']<1)[0]),".")
```

## 以「Died_Within_48H」为结果变量

```python
n = len(data_CEL_selected)
userinfo_index = ['Glucose', 'PaO2_FiO2']
SandA_index = ['Glucose', 'PaO2_FiO2', 'IV Input']
# outcome: Died within 48H (binary)
# treatment: IV Input (binary)
# Glucose, PaO2_FiO2: covariates
SandA = data_CEL_selected.loc[:, SandA_index]
```

```python
#from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

np.random.seed(0)
S_learner = GradientBoostingClassifier(max_depth=2)
#S_learner = LinearRegression()
#SandA = np.hstack((S.to_numpy(),A.to_numpy().reshape(-1,1)))
S_learner.fit(SandA, data_CEL_selected['Died within 48H'])
```

```python
SandA_all1 = SandA.copy()
SandA_all0 = SandA.copy()
SandA_all1.loc[:,'IV Input']=np.ones(n)
SandA_all0.loc[:,'IV Input']=np.zeros(n)

HTE_S_learner = S_learner.predict_proba(SandA_all1)[:,1] - S_learner.predict_proba(SandA_all0)[:,1]
```

```python
HTE_S_learner
```

从每位个体的估计处理效应可以看出，较高的液体摄入量倾向于对患者健康状况产生负面影响。这看似有违直觉，可能提示这一小样本数据中存在某种选择偏倚。尽管如此，这一结果也提醒我们关注可能提高死亡率的、潜在不必要的液体摄入。

```python
(S_learner.predict(SandA_all1) - S_learner.predict(SandA_all0))
```

具体地，S-learner 模型建议不要让 6 位患者从「高补液组」切换到「低补液组」，因为过量静脉补液可能增加死亡风险。

```python
sum(HTE_S_learner)/len(data_CEL_selected)
```

总体而言，静脉补液预计会使全部患者的 48 小时内死亡率提高 12.71%。

## 以「SOFA」为结果变量

```python
userinfo_index = np.array([1,2])
# outcome: SOFA score (treated as continuous). The smaller, the better
# treatment: iv_input (binary)
# Glucose, PaO2_FiO2: covariates
data_CEL_selected.head(6)
```

类似地，我们估计补液对患者平均 SOFA 评分的因果效应，以检验较高静脉补液量是否能够降低 SOFA 评分。

```python
#from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression

#mu0 = LGBMRegressor(max_depth=2)
#mu1 = LGBMRegressor(max_depth=2)

mu0 = LinearRegression()
mu1 = LinearRegression()

mu0.fit(data_CEL_selected.iloc[np.where(data_CEL_selected['IV Input']==0)[0],userinfo_index],data_CEL_selected.loc[data_CEL_selected['IV Input']==0,'SOFA'] )
mu1.fit(data_CEL_selected.iloc[np.where(data_CEL_selected['IV Input']==1)[0],userinfo_index],data_CEL_selected.loc[data_CEL_selected['IV Input']==1,'SOFA'] )


# estimate the HTE by T-learner
HTE_T_learner = (mu1.predict(data_CEL_selected.iloc[:,userinfo_index]) - mu0.predict(data_CEL_selected.iloc[:,userinfo_index]))
```

```python
HTE_T_learner
```

尽管对部分患者而言，较高的液体摄入量能够降低其总体 SOFA 评分，但其余多数患者则受到了不利影响。

```python
sum(HTE_T_learner)/len(data_CEL_selected)
```

**结论**：静脉补液预计会使 SOFA 评分提高 0.259。
