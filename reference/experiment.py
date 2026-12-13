from pathlib import Path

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
rows=[]
idx=np.arange(17,len(y))
a,b=np.searchsorted(idx,[int(len(y)*.7),int(len(y)*.8)])
Y=y.values[idx]
print(a,b,len(idx),t[idx[b]],Y[b:].max())
def score(model,pred,epoch=0):
    # Predictions span validation and test
    for split,s in [('val',slice(None,b-a)),('test',slice(b-a,None))]:
        z=Y[a:][s]
        e=pred[s]-z
        rows.append([group,model,split,np.abs(e).mean(),np.sqrt((e**2).mean()),r2_score(z,pred[s]),np.abs(e[z>175]).mean(),epoch])
    print(rows[-1],flush=True)
    pd.DataFrame(rows,columns='features model split MAE RMSE R2 MAE_above175 epochs'.split()).to_csv('scores.csv',index=False)
group='reference'
score('Persistence',p.values[idx[a:]])
for group in ['A','B','C']:
    if group=='B':
        for k in [3,6,12]:
            x['mean'+str(k)]=p.rolling(k).mean()
            x['std'+str(k)]=p.rolling(k).std()
    if group=='C':
        for k in [2,4,5]: x['lag'+str(k)]=y.shift(k)
        x['trend']=p-x['mean6']
        x['range']=p.rolling(6).max()-p.rolling(6).min()
        x['ewm']=p.ewm(span=3,adjust=False).mean()
        for f in [np.sin,np.cos]: x['clock'+f.__name__]=f((t.hour+t.minute/60)*np.pi/12)
        for j in range(1,10): x['humidity_change'+str(j)]=d['RH_'+str(j)].shift().diff(3)
    assert x.iloc[12:].notna().all().all()
    X=x.values[idx]
    for name,m in [('Linear',LinearRegression()),('XGB',XGBRegressor(n_estimators=180,max_depth=4,learning_rate=.05,n_jobs=4,random_state=42)),('RF',RandomForestRegressor(n_estimators=80,min_samples_leaf=4,max_features=.7,n_jobs=4,random_state=42))]:
        score(name,m.fit(X[:a],Y[:a]).predict(X[a:]))
    scaled=StandardScaler().fit(X[:a]).transform(x.values).astype('float32')
    seq=scaled[idx[:,None]+np.arange(-5,1)]
    mu,sd=Y[:a].mean(),Y[:a].std()
    u=(Y-mu)/sd
    for name in ['CNN-BiLSTM','LSTM']:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        layers=[L.Conv1D(64,3,padding='same',activation='relu'),L.MaxPooling1D(2),L.Bidirectional(L.LSTM(64))] if name=='CNN-BiLSTM' else [L.LSTM(64)]
        m=tf.keras.Sequential([L.Input(shape=seq.shape[1:]),*layers,L.Dropout(.2),L.Dense(1)])
        m.compile('adam','mse')
        h=m.fit(seq[:a],u[:a],validation_data=(seq[a:b],u[a:b]),epochs=15,batch_size=128,verbose=0,callbacks=[tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)])
        score(name,m.predict(seq[a:],verbose=0).ravel()*sd+mu,1+np.argmin(h.history['val_loss']))
