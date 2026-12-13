import pandas as pd,numpy as np
from pathlib import Path
r=Path('reference') if Path('reference').exists() else Path('.')
read=lambda f:pd.read_csv(r/(f+'.csv'))
s=read('scores')
m=read('summary').set_index('model')
for model in ['RF','Linear']:
    rows=s[s.model==model]
    v=rows[rows.split=='val'].sort_values('RMSE').iloc[0]
    t=rows[(rows.features==v.features)&(rows.split=='test')].iloc[0]
    m.loc[model]=[v.RMSE,t.MAE,t.RMSE,np.nan,t.R2,t.MAE_above175]
m=m.rename(index={'RF':'Random forest (C)','Linear':'Linear regression (C)','original_B':'Reference CNN-BiLSTM','LSTM_A':'LSTM (A)','compact12':'Optimized CNN-BiLSTM'}).sort_values('validation_RMSE')
m.to_csv(r/'comparison.csv')
print(m.round(3).to_string())
p=read('predictions')
q=read('tree_predictions')
assert p.date.equals(q.date) and p.actual.equals(q.actual)
y=p.actual.to_numpy()
h=pd.to_datetime(p.date).dt.hour.values
groups={'Optimized CNN-BiLSTM':'compact12','Reference CNN-BiLSTM':'original_B','LSTM (A)':'LSTM_A'}
errors={k:p.filter(regex='^'+v+'_').to_numpy()-y[:,None] for k,v in groups.items()}
errors.update(XGBoost=(q.tree.values-y)[:,None],Persistence=(p.persistence.values-y)[:,None])
rows=[]
for k,e in errors.items():
    np.testing.assert_allclose(np.sqrt((e**2).mean(0)).mean(),m.loc[k,'test_RMSE'],atol=.001)
    for name,mask in [('Peak',y>175),('Other',y<=175)]+[(str(j),h==j) for j in range(24)]:
        z=e[mask]
        rows.append([k,name,len(z),abs(z).mean(),z.mean(),np.sqrt((z**2).mean(0)).mean(),(z**2).sum()/(e**2).sum()])
tab=pd.DataFrame(rows,columns=['model','period','n','MAE','bias','RMSE','squared_error_share'])
tab.to_csv(r/'errors.csv',index=False)
print(tab[tab.model=='Optimized CNN-BiLSTM'].nlargest(5,'MAE').round(3))
