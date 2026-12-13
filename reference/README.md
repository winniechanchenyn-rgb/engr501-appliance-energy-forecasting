# Appliance energy prediction | Model experiments

Forecast the next 10-minute Wh reading from observations available at the previous interval. This standalone extension of https://github.com/Induwara049/energy-forecast compares the project's XGBoost and CNN-BiLSTM additions against LSTM and persistence. See Phase1.md for the five-model feature study, original project attribution, research sources and preprocessing changes. XGBoost A won the phase-one validation comparison, while C had the lowest XGBoost test RMSE.

## Run in VS Code

From the project root, enter the reference directory in a working copy. The scripts locate the supplied CSV in the parent directory. Use Python 3.11.

    python -m pip install -r requirements.txt
    python verify.py
    python summarize.py

To retrain, run the following in a copy since retraining replaces the saved outputs:

    python experiment.py
    python tree.py
    python tune.py
    python summarize.py

The first step reproduces phase one. The other two training scripts run independently of it. verify.py is for the supplied checkpoint configuration. It reconstructs inputs from the original data, reloads weights, and checks predictions within floating-point tolerance. The NPZ files store Keras weights in get_weights order. They require the architecture and training scaler in verify.py. XGBoost uses tree.json.

## Model selection

All predictions use identical timestamps and uncapped targets as described in Phase1.md. Test data from this household had already been viewed during earlier iterations. Results are exploratory and should be validated on another period or home.

- tree.py screens 4 input sets, 2 tree depths and 2 prediction targets (direct or change from the previous observation). Choose minimum validation RMSE. The selected direct depth-4 model uses 180 trees and learning rate 0.05. Its five inputs are the last observation, first difference, sine and cosine of hour, and weekend flag.
- tune.py screens six CNN-BiLSTM variants and one LSTM at seed 42. original_B uses six rows of B, Conv1D with 64 filters, max pooling and 64 units per direction. no_pool removes pooling. compact6 and compact12 also reduce inputs to the five above, using 60 and 120 minutes of feature rows. skip6 and skip12 additionally reduce width to 24 and add the most recent load to the output. These last variants change two factors together. LSTM_A is the six-row LSTM reference.
- The best alternative CNN-BiLSTM on validation joins original_B and LSTM_A for seeds 17 and 91. The three-seed mean validation RMSE determines the neural choice before scoring this run on test. Each uses Adam, MSE, batch size 256, up to 12 epochs and patience 3. Phase one used 128 and 15, so compare within each phase. The saved epoch is the validation minimum. Keras 2.15 restores weights when early stopping triggers. A run reaching its epoch limit can retain the final weights.
- summary.csv shows mean test metrics across individual neural runs, not ensemble predictions. seed_SD is sample SD across three seeds, not uncertainty across homes. peak_MAE uses observations above 175 Wh. XGBoost and persistence are single results. See neural_validation.csv and tree_validation.csv for screening, selection.json for the neural decision, final.csv for each run, and both predictions files for all 3,947 test timestamps.

## Results

| Model | Validation RMSE | Test RMSE | Test MAE | Test R2 |
|---|---:|---:|---:|---:|
| Persistence |67.02|66.44|26.65|0.467|
| LSTM A |60.29|60.62|31.35|0.557|
| Reference CNN-BiLSTM B |59.98|60.14|28.98|0.564|
| Compact CNN-BiLSTM, 12 rows |57.54|57.85|27.09|0.596|
| XGBoost |56.43|60.40|26.45|0.560|

Compact12 was selected among neural models by mean validation RMSE. Across the three seeds its test RMSE was 3.81% lower on average than the reference CNN-BiLSTM. It also reduced peak MAE from 131.36 to 121.66 Wh. XGBoost led on validation RMSE and test MAE. These rankings depend on the metric and time period. Because pooling, feature selection and window length all changed, the entire improvement cannot be attributed to one factor.
