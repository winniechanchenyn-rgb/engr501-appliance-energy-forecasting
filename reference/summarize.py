import pandas as pd
import numpy as np
import json
from pathlib import Path
a=pd.read_csv('predictions.csv')
b=pd.read_csv('tree_predictions.csv')
assert a.date.equals(b.date) and a.actual.equals(b.actual)
assert len(a)==3947 and a.date.is_unique
df=pd.read_csv('final.csv')
sel=json.loads(Path('selection.json').read_text())
rows=[]
for name,group in df.groupby('name'):
    assert set(group.seed)=={42,17,91}
    for row in group.itertuples():
        e=a[f'{name}_{row.seed}']-a.actual
        assert abs(np.sqrt((e**2).mean())-row.RMSE)<.001
    rows.append([name,sel['validation'][name],group.MAE.mean(),group.RMSE.mean(),group.RMSE.std(),group.R2.mean(),group.peak_MAE.mean()])
for name,pred,val in [('XGBoost',b.tree,pd.read_csv('tree_validation.csv').val_rmse.min()),('Persistence',a.persistence,pd.read_csv('scores.csv').iloc[0].RMSE)]:
    e=pred-a.actual
    rows.append([name,val,e.abs().mean(),np.sqrt((e**2).mean()),np.nan,1-(e**2).sum()/((a.actual-a.actual.mean())**2).sum(),e[a.actual>175].abs().mean()])
table=pd.DataFrame(rows,columns='model validation_RMSE test_MAE test_RMSE seed_SD test_R2 peak_MAE'.split())
table.to_csv('summary.csv',index=False)
print(table.round(3).to_string(index=False))
print(df.round(3))
