"""Run from a directory containing the original UCI energy_data_set.csv."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from tensorflow.keras import layers as L
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(1)
d=pd.read_csv('energy_data_set.csv',parse_dates=['date']).set_index('date')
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
from tensorflow.keras import Model
from pathlib import Path
import json
tf.config.experimental.enable_op_determinism()
for k in [3,6,12]:
    x['mean'+str(k)]=p.rolling(k).mean()
    x['std'+str(k)]=p.rolling(k).std()
compact=['lag1','delta','sin','cos','weekend']
configs={
 'original_B':(6,list(x),True,64,False),
 'no_pool':(6,list(x),False,64,False),
 'compact6':(6,compact,False,64,False),
 'compact12':(12,compact,False,64,False),
 'skip6':(6,compact,False,24,True),
 'skip12':(12,compact,False,24,True),
 'LSTM_A':(6,list(x)[:-6],False,64,False)}
mu,sd=Y[:a].mean(),Y[:a].std()
u=(Y-mu)/sd
records=[]
seeds=[42,17,91]
def run(name,seed):
    length,cols,pool,width,skip=configs[name]
    scaler=StandardScaler().fit(x[cols].values[idx[:a]])
    z=scaler.transform(x[cols].values).astype('float32')
    if skip: z[:,0]=(p.values-mu)/sd
    seq=z[idx[:,None]+np.arange(1-length,1)]
    assert np.isfinite(seq).all()
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    i=L.Input(shape=seq.shape[1:])
    if name=='LSTM_A': h=L.LSTM(width)(i)
    else:
        h=L.Conv1D(width,3,padding='same',activation='relu')(i)
        if pool: h=L.MaxPooling1D(2)(h)
        h=L.Bidirectional(L.LSTM(width))(h)
    out=L.Dense(1)(L.Dropout(.2)(h))
    if skip: out=L.Add()([out,i[:,-1,0:1]])
    m=Model(i,out)
    with np.load(f'reference/{name}_{seed}.npz') as data:
        m.set_weights([data[f'arr_{k}'] for k in range(len(data.files))])

    val=seq[a:b]
    def rmse(q):
        yh=m.predict(q,batch_size=512,verbose=0).ravel()*sd+mu
        return np.mean((yh-Y[a:b])**2)**.5
    baseline=rmse(val)
    assert abs(baseline-pd.read_csv('reference/neural_validation.csv').query("name=='compact12' and seed==@seed").val_rmse.iloc[0])<.001
    rng=np.random.default_rng(2026)
    for repeat in range(10):
        order=rng.permutation(len(val))
        for label,cols in [('Load history',[0,1]),('Last load',[0]),('Change',[1]),('Hour cycle',[2,3]),('Weekend',[4])]:
            q=val.copy()
            q[:,:,cols]=val[order][:,:,cols]
            records.append([seed,repeat,label,baseline,rmse(q)-baseline])
    pd.DataFrame(records,columns=['seed','repeat','group','base','increase']).to_csv('reference/importance.csv',index=False)
    print(seed,flush=True)
for seed in seeds: run('compact12',seed)
