"""Check the supplied reference run without retraining or editing it."""
from pathlib import Path
import sys,subprocess
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent
ref=base/'reference'
def read(key):
    return pd.read_csv(ref/(key+'.csv'))
raw=pd.read_csv(base/'energy_data_set.csv',parse_dates=['date'])
p=read('predictions')
q=read('tree_predictions')
test=raw.iloc[int(len(raw)*.8):]
assert len(p)==len(q)==len(test)==3947
for frame in (p,q):
    np.testing.assert_array_equal(pd.to_datetime(frame.date),test.date.values)
    np.testing.assert_array_equal(frame.actual,test.Appliances)
m=read('comparison').set_index('model')
s=read('scores')
n=read('final')
assert len(s)==32 and len(n)==9
assert len(read('importance'))==150 and len(read('controls'))==3
assert len(read('tree_validation'))==16 and len(read('neural_validation'))==13
y=p.actual.values
for name,src in [('Optimized CNN-BiLSTM','compact12'),('Reference CNN-BiLSTM','original_B'),('LSTM (A)','LSTM_A'),('Persistence','persistence'),('XGBoost','tree')]:
    z=q[['tree']] if src=='tree' else p.filter(regex='^'+src+'(_|$)')
    assert len(z.columns)==(1 if src in ('tree','persistence') else 3)
    e=z.values-y[:,None]
    values=[abs(e).mean(),np.sqrt((e**2).mean(axis=0)).mean(),1-(e**2).mean()/y.var(),abs(e[y>175]).mean()]
    np.testing.assert_allclose(values,m.loc[name,['test_MAE','test_RMSE','test_R2','peak_MAE']].to_numpy(float),atol=.001)
for key,label in [('Linear','Linear regression (C)'),('RF','Random forest (C)')]:
    sub=s[s.model==key]
    choice=sub[sub.split=='val'].sort_values('RMSE').iloc[0].features
    assert choice=='C'
    v=sub[(sub.features==choice)&(sub.split=='test')].iloc[0]
    np.testing.assert_allclose([v.MAE,v.RMSE,v.R2,v.MAE_above175],m.loc[label,['test_MAE','test_RMSE','test_R2','peak_MAE']].to_numpy(float))
print('PASS: test timestamps, targets, metrics and experiment counts.',flush=True)
if '--weights' in sys.argv:
    subprocess.run([sys.executable,'verify.py'],cwd=ref,check=True)
    print('PASS: nine neural checkpoints and XGBoost.')
