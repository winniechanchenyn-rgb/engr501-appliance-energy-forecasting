from pathlib import Path

import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
d=pd.read_csv(Path(__file__).resolve().parents[1]/'energy_data_set.csv',parse_dates=['date']).set_index('date')
assert (d.index.to_series().diff().dropna()==pd.Timedelta(minutes=10)).all()
y=d.Appliances
print(y.describe(),(y>175).sum())
# Each row is indexed by forecast target time. All measurements lag one step.
x=d['T1 RH_1 lights T_out RH_out Windspeed Visibility Press_mm_hg'.split()].shift()
t=d.index
x['hour']=t.hour
x['day']=t.dayofweek
x['weekend']=(t.dayofweek>=5).astype(int)
x['month']=t.month
x['dom']=t.day
x['indoor']=x.T1*x.RH_1
x['outdoor']=x.T_out*x.RH_out
for f in [np.sin,np.cos]: x[f.__name__]=f(t.hour*np.pi/12)
p=y.shift()
for k in [1,3,6]: x['lag'+str(k)]=y.shift(k)
x['delta']=p.diff()

idx=np.arange(17,len(y))
a,b=np.searchsorted(idx,[int(len(y)*.7),int(len(y)*.8)])
Y=y.values[idx]
import json
features={'A':x.copy()}
for k in [3,6,12]:
    x['mean'+str(k)]=p.rolling(k).mean()
    x['std'+str(k)]=p.rolling(k).std()
features['B']=x.copy()
small=x[['lag1','delta','sin','cos','weekend']].copy()
features['short']=small.copy()
for k in [2,3,4,5,6]:
    small['lag'+str(k)]=y.shift(k)
small['range']=p.rolling(6).max()-p.rolling(6).min()
small['above_mean']=p-p.rolling(6).mean()
small['rise']=p.diff().clip(lower=0).rolling(3).sum()
small['fall']=(-p.diff()).clip(lower=0).rolling(3).sum()
features['load']=small.copy()
# Compare a direct estimate to predicting the change from persistence.
rows=[]
models=[]
for key,f in features.items():
    X=f.values[idx]
    assert np.isfinite(X).all()
    for residual in [False,True]:
        offset=p.values[idx] if residual else np.zeros(len(idx))
        for depth in [2,4]:
            m=XGBRegressor(max_depth=depth,n_estimators=180,learning_rate=.05,n_jobs=2,random_state=42)
            m.fit(X[:a],(Y-offset)[:a])
            pred=m.predict(X[a:b])+offset[a:b]
            rows.append([key,residual,depth,np.mean((pred-Y[a:b])**2)**.5])
            models.append((m,X,offset))
df=pd.DataFrame(rows,columns=['features','residual','depth','val_rmse'])
df.to_csv('tree_validation.csv',index=False)
j=df.val_rmse.idxmin()
print(df.iloc[j])
m,X,off=models[j]
m.save_model('tree.json')
pred=m.predict(X[b:])+off[b:]
pd.DataFrame(dict(date=t[idx[b:]],actual=Y[b:],tree=pred)).to_csv('tree_predictions.csv',index=False)
print(np.mean((pred-Y[b:])**2)**.5,np.mean(abs(pred-Y[b:])),r2_score(Y[b:],pred))
