# Ten-minute appliance energy forecasting

Which inputs help forecast the next ten minutes of household appliance energy use? This project compares traditional regression, boosted trees and recurrent networks on the same 3,947 target timestamps. Measurements end one step before the target. Targets retain their original Wh values.

![Test metrics](figures/01_comparison.png)

## Review the project

**Winnie Chan · ENGR 501 · Individual project**

Start with [Notebook 07](07_Model_Diagnostics.ipynb) for the full comparison or [the results CSV](reference/comparison.csv) for the numbers. The notebooks include saved outputs.

| Test result | RMSE (Wh) | MAE (Wh) | R² |
|---|---:|---:|---:|
| Optimized CNN-BiLSTM | 57.85 | 27.09 | 0.596 |
| Linear regression (C) | 59.87 | 27.32 | 0.567 |
| Reference CNN-BiLSTM | 60.14 | 28.98 | 0.564 |
| XGBoost | 60.40 | 26.45 | 0.560 |
| LSTM (A) | 60.62 | 31.35 | 0.557 |
| Random forest (C) | 60.68 | 30.05 | 0.556 |
| Persistence | 66.44 | 26.65 | 0.467 |
 
Relative to my reference CNN-BiLSTM, the compact version reduced test RMSE by **3.81%** and MAE by **6.52%**. Three changes contributed to this comparison: five inputs instead of 27, twelve time steps instead of six, and no max pooling. The [matched controls](reference/controls.csv) compare the effects of input selection and pooling at a fixed window length. The compact network still had higher MAE at the [104 peak endings](reference/transitions.csv), 116.06 versus 86.31 Wh.

## Repository guide

| Location | Contents |
|---|---|
| [01](01_EDA.ipynb), [02](02_Feature_Engineering.ipynb), [03](03_Preprocessing.ipynb) | Data checks, feature definitions and chronological splits |
| [04](04_Model_Development.ipynb), [05](05_Model_Optimization.ipynb) | Feature comparisons and model selection |
| [06](06_Results_Visualization.ipynb), [07](07_Model_Diagnostics.ipynb) | Seed results, final comparison and error analysis |
| [reference](reference/) | [Phase one](reference/Phase1.md), [training instructions](reference/README.md), scripts, weights, predictions and metrics |
| [figures](figures/) | Comparison, sensitivity and error figures |
| [energy_data_set.csv](energy_data_set.csv), [requirements.txt](requirements.txt) | Source readings and Python dependencies |
| [check_results.py](check_results.py) | Recompute metrics and optionally verify saved models |

## Verify without training

From the repository root, using Python 3.11 in a fresh environment:

    python -m pip install -r requirements.txt
    python check_results.py
    python check_results.py --weights

The first check aligns the test timeline with the raw data, recomputes five summaries from predictions and checks the two classical baselines against the archived scores. The optional second check also reloads nine neural checkpoints and XGBoost.

## Findings

The optimized CNN-BiLSTM had the lowest observed test RMSE (57.85 Wh, seed SD 0.25), down 3.81% from the reference architecture. XGBoost led on validation RMSE (56.43 Wh) and test MAE (26.45 Wh). For deployment based strictly on validation RMSE, the choice would be XGBoost. The random forest had the lowest peak MAE (113.73 Wh). The test period was inspected during development. These results describe one home and one period and need independent confirmation.

- At a fixed 12-row history, the five-input network scored 57.06 Wh validation RMSE versus 58.94 with 27 inputs and 57.19 with five inputs and pooling. These three exploratory runs share seed 42 and start six targets later than the main training set to accommodate long rolling histories. Validation and test boundaries are unchanged. No additional test-based selection was performed.
- Jointly shuffling lagged consumption and its change across validation windows increased RMSE by 52.60 Wh. Shuffling the weekend flag changed RMSE by only 0.07 Wh. A small permutation effect does not establish that removing a feature would improve training.
- The optimized model underestimated demand by 85.07 Wh on average above 175 Wh. These 362 intervals accounted for 74.6% of squared error across seeds. The threshold comes from the original preprocessing cap. It is not an operational alarm threshold.

## Reproduce

Clone or extract the entire repository. Use Python 3.11 and run the following in its root in a fresh environment.

    python -m pip install -r requirements.txt

Open the notebooks in VS Code with the Jupyter extension. Run All reads archived results by default. Each notebook can run independently. The reference folder includes saved predictions, model weights, the original experiment scripts and a detailed protocol.

| Notebook | Question |
|---|---|
| 01 | How frequent are large loads? |
| 02 | How are A, B, C and the five compact features constructed? |
| 03 | What information is available at the forecast origin? |
| 04 | How does each feature set change five models? |
| 05 | Which configurations survive validation screening? |
| 06 | Do test rankings depend on metric and seed? |
| 07 | Which inputs matter, and when do large errors occur? |

For fresh training set TRAIN to True in 04 and 05. Each writes to a separate run folder. To visualize a new phase-two run, set RUN_FOLDER in 06 to the folder printed by 05. Notebook 07 always reads reference, including the extra controls. It exports three PNGs. In a working copy, reproduce archived diagnostics from the root with:

    python controls.py
    python importance.py
    python analyze.py
    python transitions.py

These commands replace the diagnostic CSVs in reference. The importance script reloads the supplied compact12 weights. The analysis script checks prediction alignment and recalculates error profiles. The complete phase-one and phase-two training procedures are documented in reference/README.md and reference/Phase1.md. The standalone scripts in reference automatically read the dataset from the project root. Run those scripts from inside reference only in a separate working copy. Results can vary with platform.

## How to interpret the comparisons

| Display name | Code | Inputs and selection |
|---|---|---|
| Persistence | persistence | Repeat the previous observed value |
| Linear regression and random forest | Linear, RF | C minimized validation RMSE for each in phase one |
| LSTM | LSTM_A | Fixed A reference in phase two |
| Reference CNN-BiLSTM | original_B | Six rows of B with pooling, a project control distinct from the upstream LSTM |
| Optimized CNN-BiLSTM | compact12 | Twelve rows of five inputs without pooling, selected among neural alternatives |
| XGBoost | short | Five inputs in a single row, depth four, direct target |

Compact inputs are lagged consumption, its first difference, two hour-of-day coordinates and the weekend flag. The first two span overlapping history, so their permutation scores should not be added. A 12-row window contains two hours of feature rows. The first difference also needs the observation preceding the oldest lag. This is a rolling one-step forecast, assuming meter readings are available after each interval.

The phase-two training schedule differs from phase one. The headline 3.81% comparison uses phase two only. The controls table uses a separate matched training start and a single seed. The three-seed results measure training variability, not the uncertainty of future performance. A future evaluation should freeze the design before observing another time period or household.

## Attribution and scope

The starting point was [Induwara049/energy-forecast](https://github.com/Induwara049/energy-forecast), including the linear regression, random forest and LSTM baseline approach. The upstream README already describes rolling averages. Project extensions include XGBoost, CNN-BiLSTM, multi-window comparisons, temporal alignment, validation screening, repeated seeds and model diagnostics. The revised protocol is a reimplementation. Scores on capped targets are not directly comparable.

Data: L. Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The input CSV was copied unchanged from the local project. Features and predictions are derived.

## Literature and design rationale

1. [Candanedo et al., Data driven prediction models of energy use of appliances in a low-energy house](https://doi.org/10.1016/j.enbuild.2017.01.083). Context for indoor sensing and daily routines in this dataset.
2. [HousEEC: Day-Ahead Household Electrical Energy Consumption Forecasting Using Deep Learning](https://doi.org/10.3390/en13102672). Historical household loads in a different forecast horizon.
3. [Yousaf et al., An Improved Residential Electricity Load Forecasting Using a Machine-Learning-Based Feature Selection Approach and a Proposed Integration Strategy](https://doi.org/10.3390/su13116199). Motivation for comparing feature subsets.
4. [Short-term load forecasting based on CNN-BiLSTM with Bayesian optimization and attention mechanism](https://doi.org/10.1002/cpe.6676). Related hybrid architecture. This project does not implement attention or Bayesian optimization.
5. [Fair Benchmarking in Short-Term Load Forecasting](https://doi.org/10.1049/aie2.70011). Context for sensitivity to history length and comparable protocols.
6. [Gregorutti et al., Grouped variable importance with random forests and application to multivariate functional data analysis](https://www.tse-fr.eu/sites/default/files/TSE/documents/sem2015/statistique/saint_pierre.pdf). Motivation for group permutation. The neural window perturbation here is an adaptation.

The last four references provide methodological context for follow-up analysis. They do not prescribe the selected five inputs or prove that the two-hour window is universally optimal.

## Post hoc peak-transition analysis

Run python transitions.py from the project root to regenerate reference/transitions.csv for Section V. The previous observed reading is the persistence forecast. A threshold crossing from at most 175 Wh to above 175 Wh is an onset. A crossing in the opposite direction is an exit. Remaining intervals are sustained peaks or other observations. The four categories cover every test timestamp once per model. Neural errors are pooled over three seeds. Labels use actual targets after prediction and never enter the model. These diagnostics did not drive model selection.
