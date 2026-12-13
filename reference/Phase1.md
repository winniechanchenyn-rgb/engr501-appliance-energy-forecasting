# Ten-minute appliance energy forecasting

How much does recent consumption history help each model forecast the next ten minutes in one home? This standalone follow-up reimplements the comparison. The course project extended linear regression, random forest and LSTM with XGBoost, CNN-BiLSTM and rolling statistics. The persistence benchmark repeats the last measurement.

## Reproduce

From the project root, enter the reference directory in a working copy. The scripts locate the supplied CSV in the parent directory. Use Python 3.11.

    python -m pip install -r requirements.txt
    python experiment.py

The script retrains every model and overwrites scores.csv. The included CSV records one run. Fixed seed 42 does not guarantee identical neural results across platforms. No checkpoint is required.

## Protocol

The original notebooks capped the target at 175 Wh and the sequence window excluded the last available lag. Do not compare their scores directly to this rerun. Here, the unmodified target is Wh per ten-minute interval. Assume the previous meter reading and sensor data are available before each prediction. Observed test history is updated after each step. This is a rolling one-step forecast, not a day-ahead simulation.

Use chronological 70/10/20 boundaries on the 19,735 raw rows. Drop the first 17 targets for common history, leaving 13,797 training, 1,974 validation and 3,947 test targets. Test starts 2016-04-30 08:20. Fit scalers on training rows alone. For target t the latest feature row is indexed t but contains measured values only through t-1. Neural networks use six such rows ending at t. Bidirectional processing stays inside this historical window. Neural early stopping monitors validation MSE. Use validation RMSE for feature choice within each model. Test columns describe all prespecified comparisons. This historical period was previously inspected in the course project, so independent confirmation would require new data.

## Feature sets

- A uses lagged sensors and lighting, calendar fields, temperature-humidity products, hourly cycle, consumption lags 1/3/6 and the last observed first difference.
- B adds rolling means and sample standard deviations over 3/6/12 past readings.
- C adds lags 2/4/5, deviation from the last hour's mean, hourly range, exponential mean, ten-minute clock encoding and 30-minute humidity changes for nine rooms. This tests the bundle jointly. No individual feature effect can be inferred.

MAE and RMSE are in Wh. R2 is dimensionless. MAE_above175 evaluates only actual targets over the old cap. Epochs gives the best validation epoch for neural models, zero otherwise. One residence and one seed limit generalization.

## Research basis

Candanedo, Feldheim & Deramaix (2017), https://doi.org/10.1016/j.enbuild.2017.01.083, motivates time-of-day and indoor sensor information. HousEEC (2020), https://doi.org/10.3390/en13102672, uses historical household loads in a day-ahead task. Our shorter lags, humidity differences and windows are design choices for ten-minute forecasting, not settings copied from those papers.

Upstream course-project starting point: Induwara049, https://github.com/Induwara049/energy-forecast . Its README already mentions rolling averages. Credit the extension as the controlled multi-window mean/std comparison, not the invention of rolling averages. This package includes the standalone rerun only.

## Findings from the included run

Test RMSE (Wh) for identical target timestamps. The last column selects features by minimum validation RMSE within each model.

|Model|A|B|C|Validation choice|
|---|---:|---:|---:|---|
|Linear|60.26|59.95|59.87|C|
|RF|63.90|61.62|60.68|C|
|LSTM|58.87|59.03|60.08|A|
|XGBoost|62.42|60.78|59.34|A|
|CNN-BiLSTM|59.46|59.66|60.28|B|

XGBoost reduced test RMSE by 4.93% from A to C. The CNN-BiLSTM already receives sequential inputs, so explicit summaries may duplicate information. This explanation remains a hypothesis. B reduced its MAE from 29.94 to 28.35 Wh while slightly increasing RMSE. LSTM A had the lowest observed test RMSE. XGBoost A led on validation RMSE (56.99 Wh). RF C scored 57.24 Wh on validation and had the lowest test MAE above 175 Wh (113.73 Wh). Persistence had lower overall test MAE (26.65 Wh) than all learned models but higher RMSE (66.44 Wh). Model choice therefore depends on how heavily large misses are penalized.
