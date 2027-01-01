# MovieLens

MovieLens 是一个帮助用户找到喜爱电影、并对推荐电影打分的网站。[MovieLens 1M 数据集](https://grouplens.org/datasets/movielens/1m/) 收集自在线电影推荐实验，被广泛用于生成在线老虎机模拟研究的数据。下面模拟研究的目标是学习不同电影类型的奖励分布，从而向用户推荐最优电影类型以优化累积用户满意度。换言之，每当用户访问网站时，智能体向用户推荐一个电影类型（$A_t$），随后用户对该类型给出评分（$R_t$）。我们假设用户满意度完全由评分反映。因此，老虎机算法的最终目标是通过找出并推荐能获得最高评分的最优电影类型，来优化累积评分。本教程主要关注以下 5 个类型，包括

- **喜剧（Comedy）**：$a=0$，

- **剧情（Drama）**：$a=1$，

- **动作（Action）**：$a=2$，

- **惊悚（Thriller）**：$a=3$，

- **科幻（Sci-Fi）**：$a=4$。

因此 $K=5$。对每个用户，可获得包括年龄、性别与职业在内的特征信息：

- **age**：数值型，从 18 到 56；

- **gender**：二值型，男性 = 1；

- **college/grad student**：二值型，大学生/研究生 = 1；

- **executive/managerial**：二值型，高管/经理 = 1；

- **technician/engineer**：二值型，技术员/工程师 = 1；

- **other**：二值型，属于上述四种职业以外的其他职业 = 1；

- **academic/educator**：若为学者/教育工作者，则上述所有职业相关变量取 0（基线组）。

实际奖励 $R_t$ 为数值变量，取值于 $\{1,2,3,4,5\}$，其中 1 表示最不满意、5 表示最满意。下文先对日志数据做因果效应学习，输出各电影类型的估计奖励；随后开展在线学习，结合估计结果与实时在线交互中收集的新信息，高效探索最优策略。

## 因果效应学习

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from causaldm.learners.CPL4.CMAB import _env_realCMAB as _env
from causaldm.learners.CPL4.CMAB import LinTS
import warnings
warnings.filterwarnings('ignore')
env = _env.Single_Contextual_Env(seed = 0, Binary = False)
logged_data, arms = env.get_logged_dat()
```

```python
logged_data.keys()
```

```python
logged_data['Comedy']
```

```python
userinfo_index = np.array([3,9,11,12,13,14])
movie_generes = ['Comedy', 'Drama', 'Action', 'Thriller', 'Sci-Fi']
```

```python
# convert the sampled dataset of interest to dataframe format
data_CEL_sample = logged_data['Comedy']
for movie_genere in movie_generes[1:5]:
    data_CEL_sample = pd.concat([data_CEL_sample, logged_data[movie_genere]])
```

```python
len(data_CEL_sample) # the total sample size we selected: n=1286
```

### 非线性模型拟合

```python
models_CEL = {}

# initialize the models we'll fit in Causal Effect Learning
for i in movie_generes:
    models_CEL[i] = None   
from lightgbm import LGBMRegressor
for movie_genere in movie_generes: 
    models_CEL[movie_genere] = LGBMRegressor(max_depth=3)
    models_CEL[movie_genere].fit(data_CEL_sample.iloc[np.where(data_CEL_sample[movie_genere]==1)[0],userinfo_index],data_CEL_sample.iloc[np.where(data_CEL_sample[movie_genere]==1)[0],2] )
```

```python
# record thev estimated expected reward for each movie genere, under each possible combination of state variable
age_range = np.linspace(min(data_CEL_sample['age']),max(data_CEL_sample['age']),int(max(data_CEL_sample['age'])-min(data_CEL_sample['age'])+1)).astype(int)
```

```python
import itertools

gender = np.array([0,1])
occupation_college = np.array([0,1])
occupation_executive = np.array([0,1])
occupation_other  = np.array([0,1])
occupation_technician = np.array([0,1])

# result contains all possible combinations.
combinations = pd.DataFrame(itertools.product(age_range,gender,occupation_college,
                                              occupation_executive,occupation_other,occupation_technician))
combinations.columns =['age','gender','occupation_college', 'occupation_executive','occupation_other','occupation_technician']
```

```python
models_CEL['Comedy'].predict(combinations)
#models_CEL['Comedy'].predict(data_CEL_sample.iloc[np.where(data_CEL_sample['Comedy']==1)[0],userinfo_index])
```

```python
values = np.zeros((5,1312))
i=0
for movie_genere in movie_generes:
    values[i,:] = models_CEL[movie_genere].predict(combinations)
    i=i+1
    #print(values)
```

```python
result_CEL_nonlinear = combinations.copy()
i=0
for movie_genere in movie_generes:
    #values = models_CEL[movie_genere].predict(combinations)
    result_CEL_nonlinear.insert(len(result_CEL_nonlinear.columns), movie_genere, values[i,:])
    i=i+1
```

```python
result_CEL_nonlinear
```

```python
# save the result to
result_CEL_nonlinear.to_csv('result_CEL_nonlinear.csv')
```

```python
# read the result file
result_CEL_nonlinear = pd.read_csv('result_CEL_nonlinear.csv')
result_CEL_nonlinear = result_CEL_nonlinear.drop(result_CEL_nonlinear.columns[0], axis=1)
result_CEL_nonlinear
```

#### 分析

```python
# calculate the expected reward of Comedy for female
TE_female=result_CEL_nonlinear.iloc[np.where(result_CEL_nonlinear['gender']==0)[0],6:11]/(41*(2**4))
TE_female=pd.DataFrame(TE_female.sum(axis=0))
TE_female.columns =['Expected Rating']
```

```python
TE_female
```

```python
# calculate the expected reward of Comedy for female
TE_male=result_CEL_nonlinear.iloc[np.where(result_CEL_nonlinear['gender']==1)[0],6:11]/(41*(2**4))
TE_male=pd.DataFrame(TE_male.sum(axis=0))
TE_male.columns =['Expected Rating']
```

```python
TE_male
```

**结论**：在选定的五种电影类型中，`Comedy` 最受欢迎，获得的期望评分最高；相反，无论男性还是女性，`Sci-Fi` 的估计评分都最低。此外，女性的期望评分总体略高于男性，唯一的例外是 `Drama` 类电影，男性的期望评分比女性高 0.02/5 分。

### 线性模型拟合

```python
models_CEL_linear = {}

# initialize the models we'll fit in Causal Effect Learning
for i in movie_generes:
    models_CEL_linear[i] = None   

from sklearn.linear_model import LinearRegression
for movie_genere in movie_generes: 
    models_CEL_linear[movie_genere] = LinearRegression()
    models_CEL_linear[movie_genere].fit(data_CEL_sample.iloc[np.where(data_CEL_sample[movie_genere]==1)[0],userinfo_index],data_CEL_sample.iloc[np.where(data_CEL_sample[movie_genere]==1)[0],2] )
```

```python
import itertools

gender = np.array([0,1])
occupation_college = np.array([0,1])
occupation_executive = np.array([0,1])
occupation_other  = np.array([0,1])
occupation_technician = np.array([0,1])

# result contains all possible combinations.
combinations = pd.DataFrame(itertools.product(age_range,gender,occupation_college,
                                              occupation_executive,occupation_other,occupation_technician))
combinations.columns =['age','gender','occupation_college', 'occupation_executive','occupation_other','occupation_technician']
```

```python
values = np.zeros((5,1312))
i=0
for movie_genere in movie_generes:
    values[i,:] = models_CEL_linear[movie_genere].predict(combinations)
    i=i+1
    #print(values)
```

```python
result_CEL_linear = combinations
i=0
for movie_genere in movie_generes:
    #values = models_CEL[movie_genere].predict(combinations)
    result_CEL_linear.insert(len(result_CEL_linear.columns), movie_genere, values[i,:])
    i=i+1
```

```python
# the result is saved to
result_CEL_linear.to_csv('result_CEL_linear.csv')
```

```python
# read the result file
result_CEL_linear = pd.read_csv('result_CEL_linear.csv')
result_CEL_linear = result_CEL_linear.drop(result_CEL_linear.columns[0], axis=1)
result_CEL_linear
```

#### 分析

```python
# calculate the expected reward of Comedy for female
TE_female_linear=result_CEL_linear.iloc[np.where(result_CEL_linear['gender']==0)[0],6:11]/(41*(2**4))
TE_female_linear=pd.DataFrame(TE_female_linear.sum(axis=0))
TE_female_linear.columns =['Expected Rating']
```

```python
TE_female_linear
```

```python
# calculate the expected reward of Comedy for female
TE_male_linear=result_CEL_linear.iloc[np.where(result_CEL_linear['gender']==1)[0],6:11]/(41*(2**4))
TE_male_linear=pd.DataFrame(TE_male_linear.sum(axis=0))
TE_male_linear.columns =['Expected Rating']
```

```python
TE_male_linear
```

**结论**：线性模型得到的期望评分与非线性模型结果总体上一致。

## 在线学习

本节实现上下文 TS 以在线学习最优策略。具体地，假设对每个臂 $i$，

$$
R_t(i)\sim \mathcal{N}(\boldsymbol{s}_i^T \boldsymbol{\gamma},\sigma^2).
$$

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from causaldm.learners.CPL4.CMAB import _env_realCMAB as _env
from causaldm.learners.CPL4.CMAB import LinTS
env = _env.Single_Contextual_Env(seed = 0, Binary = False)
K = env.K
p = env.p
logged_data, arms = env.get_logged_dat()
CEL_results = pd.read_csv('result_CEL_nonlinear.csv').iloc[:,1:]
```

### 估计 $\sigma$ 与 $\boldsymbol{\gamma}$

此处基于日志数据及因果效应学习（CEL）步骤所得结果估计 $\sigma$ 与 $\boldsymbol{\gamma}$。

```python
mean_error = []
for genere in arms:
    genere_dat = logged_data[genere][['age','gender_M',
           'occupation_college/grad student', 'occupation_executive/managerial',
           'occupation_other', 'occupation_technician/engineer','rating']] 
    model = LinearRegression().fit(CEL_results.iloc[:,:-5], CEL_results[genere])
    genere_error = genere_dat.rating.to_numpy() - model.predict(np.array(genere_dat.iloc[:,:-1]))
    mean_error += genere_error.tolist()
sigma = np.std(mean_error,ddof=1)

gamma = []
for genere in arms:
    model = LinearRegression().fit(CEL_results.iloc[:,:-5], CEL_results[genere])
    gamma+=[model.intercept_] + list(model.coef_)
```

### 运行有信息量的 TS

此处运行带信息量先验（包含估计得到的 $\sigma$ 与 $\gamma$）的 TS。具体地，采用 $\mathcal{N}(\hat{\boldsymbol{\gamma}},.05I)$ 作为 $\gamma$ 的先验分布。共运行 50 次重复，每次 5000 步，以获得在线学习的期望表现。

```python
T = 20000
S = 50
sigma1 = .3
cum_reward_informative = []
for seed in range(S):
    env = _env.Single_Contextual_Env(seed = seed, Binary = False)
    prior_theta_u = np.array(gamma)
    prior_theta_cov = sigma1*np.identity(p)
    informative_TS= LinTS.LinTS_Gaussian(sigma = sigma, prior_theta_u = prior_theta_u, 
                                                    prior_theta_cov = prior_theta_cov, 
                                                    K = K, p = p,seed = seed)
    cum_reward_informative_t = []
    rec_action_informative_t = []
    for t in range(T):
        X, feature_info= env.get_Phi(t)
        A = informative_TS.take_action(X)
        R = env.get_reward(t,A)
        informative_TS.receive_reward(t,A,R,X)
        cum_reward_informative_t.append(R)
        rec_action_informative_t.append(A)
    cum_reward_informative_t = np.cumsum(cum_reward_informative_t)/(np.array(range(T))+1)
    cum_reward_informative.append(cum_reward_informative_t)
```

### 运行无信息量的 TS

为进一步展示整合 CEL 步骤信息的优势，我们运行带无信息量先验的 TS，采用 $\mathcal{N}(\boldsymbol{0},1000I)$ 作为 $\gamma$ 的先验分布。共运行 50 次重复，每次 5000 步，以获得在线学习的期望表现。

```python
T = 20000
S = 50
cum_reward_uninformative = []
for seed in range(S):
    env = _env.Single_Contextual_Env(seed = seed, Binary = False)
    K = env.K
    p = env.p
    prior_theta_u = np.zeros(p)
    prior_theta_cov = 1000*np.identity(p)
    uninformative_TS= LinTS.LinTS_Gaussian(sigma = sigma, prior_theta_u = prior_theta_u, 
                                                    prior_theta_cov = prior_theta_cov, 
                                                    K = K, p = p,seed = seed)
    cum_reward_uninformative_t = []
    rec_action_uninformative_t = []
    for t in range(T):
        X, feature_info= env.get_Phi(t)
        A = uninformative_TS.take_action(X)
        R = env.get_reward(t,A)
        uninformative_TS.receive_reward(t,A,R,X)
        cum_reward_uninformative_t.append(R)
        rec_action_uninformative_t.append(A)
    cum_reward_uninformative_t = np.cumsum(cum_reward_uninformative_t)/(np.array(range(T))+1)
    cum_reward_uninformative.append(cum_reward_uninformative_t)
```

### 运行个性化贪心算法

我们还以 CEL-HTE 步骤的结果作为自然基线运行贪心算法：每一轮仅依据 CEL 步骤的估计结果计算各臂的期望奖励，然后拉动期望奖励最高的臂。

```python
T = 20000
S = 50
cum_reward_greedy = []
for seed in range(S):
    env = _env.Single_Contextual_Env(seed = seed, Binary = False)
    cum_reward_greedy_t = []
    rec_action_greedy_t = []
    for t in range(T):
        X, feature_info= env.get_Phi(t)
        A = np.argmax(X.dot(np.array(gamma)))
        R = env.get_reward(t,A)
        cum_reward_greedy_t.append(R)
        rec_action_greedy_t.append(A)
    cum_reward_greedy_t = np.cumsum(cum_reward_greedy_t)/(np.array(range(T))+1)
    cum_reward_greedy.append(cum_reward_greedy_t)
```

### 运行朴素贪心算法

我们还基于 CEL-ATE 结果运行贪心算法作为另一自然基线：每一轮都向用户推荐惊悚片，因为无论男性还是女性用户，它的期望平均奖励都最高。

```python
T = 20000
S = 50
cum_reward_nvgreedy = []
for seed in range(S):
    env = _env.Single_Contextual_Env(seed = seed, Binary = False)
    cum_reward_nvgreedy_t = []
    rec_action_nvgreedy_t = []
    for t in range(T):
        A = 3
        R = env.get_reward(t,A)
        cum_reward_nvgreedy_t.append(R)
        rec_action_nvgreedy_t.append(A)
    cum_reward_nvgreedy_t = np.cumsum(cum_reward_nvgreedy_t)/(np.array(range(T))+1)
    cum_reward_nvgreedy.append(cum_reward_nvgreedy_t)
```

### 结果

一方面，尽管贪心算法在早期阶段因 TS 算法存在额外探索而占优，但两种 TS 算法都会持续从环境中学习新信息，最终超过贪心算法。另一方面，比较无信息量 TS 与有信息量 TS 的结果可见，由于利用了 CEL 步骤获得的先验信息，带信息量先验的 TS 算法表现更优，在早期尤为明显。基于有信息量 TS 最后一次重复的估计结果，$\boldsymbol{\gamma}$ 后验分布的均值汇总如下（可通过 `informative_TS.u` 获取）：

|  | intercept | age | gender | college/grad student | executive/managerial | other | technician/engineer |
|----|----|----|----|----|----|----|----|
| Comedy | 3.426 | 0.001 | -0.045 | -0.191 | -0.062 | -0.223 | -0.149 |
| Drama | 3.884 | -0.010 | -0.029 | -0.161 | -0.011 | 0.039 | -0.117 |
| Action | 2.429 | 0.023 | -0.287 | 0.151 | 0.391 | -0.391 | -0.182 |
| Thriller | 3.674 | -0.008 | -0.040 | -0.267 | -0.028 | -0.000 | -0.061 |
| Sci-Fi | 3.114 | 0.004 | -0.041 | 0.088 | -.004 | -0.063 | -0.578 |

若要贪心地使用估计结果，可用估计得到的 $\boldsymbol{\gamma}$ 与新到用户的信息计算各电影类型的平均奖励，再推荐估计平均奖励最高的类型。

```python
import seaborn as sns
import matplotlib.pyplot as plt
result = pd.DataFrame({'rep':np.concatenate([np.ones(T)*rep for rep in range(S)]*4),
                       't':np.concatenate([range(T)]*4*S),
                       'Reward':np.concatenate(cum_reward_informative+cum_reward_uninformative+cum_reward_greedy+cum_reward_nvgreedy),
                       'Algo':['info_LinTS']*T*S+['uninfo_LinTS']*T*S+['personalized greedy']*T*S+['naive greedy']*T*S})
sns.lineplot(data=result[result.t>0], x='t', y="Reward", hue="Algo", ci = 95,
             n_boot = 20, linewidth = 1.0, markers = False)
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
plt.ylabel('Average Reward')
plt.ylim(3.35, 3.55)
plt.savefig('my_figure.pdf', bbox_inches='tight', dpi = 300)
```
