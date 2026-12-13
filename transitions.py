"""Reproduce the post hoc transition diagnostics reported in Section V."""
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
p=pd.read_csv(base/'reference'/'predictions.csv')
data=pd.read_csv(base/'energy_data_set.csv')
assert len(p)==3947
np.testing.assert_array_equal(p.persistence,data.Appliances.shift().tail(len(p)))
np.testing.assert_array_equal(p.actual,data.Appliances.tail(len(p)))
now=p.actual.to_numpy()>175
before=p.persistence.to_numpy()>175
rows=[]
for model in ['original_B','compact12','persistence']:
    e=p.filter(regex='^'+model).to_numpy()-p.actual.to_numpy()[:,None]
    for group,mask in [('Onset',now&~before),('Sustained',now&before),('Exit',~now&before),('Other',~now&~before)]:
        z=e[mask]
        rows.append([model,group,int(mask.sum()),abs(z).mean(),z.mean(),100*(z**2).sum()/(e**2).sum()])
summary=pd.DataFrame(rows,columns=['model','state','intervals','MAE_Wh','bias_Wh','squared_error_pct'])
assert (summary.groupby('model').intervals.sum()==3947).all()
print(summary.round(3).to_string(index=False))
summary.to_csv(base/'reference'/'transitions.csv',index=False)
