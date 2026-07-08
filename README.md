# Cardiovascular ICU Mortality Prediction from MIMIC-IV

This project builds an end-to-end machine learning pipeline that predicts in-ICU mortality for cardiovascular patients using the MIMIC-IV electronic health record (EHR) dataset. Starting from the raw MIMIC-IV CSV tables, it filters admissions to cardiovascular diagnoses (ICD-10 codes for ischemic heart disease, heart failure, arrhythmias, stroke, hypertension, and peripheral vascular disease), engineers clinical labels (mortality, 30-day readmission, length of stay), assembles a time-stamped feature matrix of vital signs and lab measurements, and then trains and compares gradient-boosting classifiers under several feature-engineering and feature-selection strategies.

The problem it addresses is twofold. First, MIMIC-IV is very large and highly imbalanced (deaths vastly outnumber survivors), so the pipeline includes explicit steps for chunked loading and class rebalancing. Second, it treats feature engineering and feature selection as experiments in their own right: it compares automated feature construction (AutoFeat, Featuretools Deep Feature Synthesis) and different selection methods (XGBoost importance, a custom genetic algorithm) to see which combination gives the best predictive performance.

It is intended for data scientists and biomedical informatics researchers who have access to the credentialed MIMIC-IV dataset and want a reproducible starting point for ICU outcome modeling, or as a reference implementation of the "extract, label, rebalance, engineer, select, evaluate" workflow on clinical time-series data.

## Features

- **Cohort extraction from raw MIMIC-IV tables.** Reads `patients`, `admissions`, `icustays`, `diagnoses_icd`, and `chartevents`, and restricts the cohort to hospitalizations carrying cardiovascular ICD-10 codes.
- **Memory-aware event loading.** `chartevents.csv` is read in 100,000-row chunks and filtered on the fly to the cardiovascular `stay_id` set, so the full multi-gigabyte events table never needs to fit in memory.
- **Clinical label engineering.** Derives in-hospital mortality, in-unit mortality (the modeling target `Outcome`), 30-day readmission, and length of stay (converted from days to hours).
- **Physiological value formatting.** Normalizes clinical measurements: capillary refill rate to 0/1, Glasgow Coma Scale components plus a computed total, temperature Fahrenheit to Celsius, weight pounds to kilograms, and height to centimeters.
- **Categorical enrichment and encoding.** Joins in `admission_type`, `admission_location`, and `marital_status` and applies one-hot encoding with `adm_type`, `adm_loc`, and `marital` prefixes.
- **Class rebalancing via a shallow tree.** Uses a depth-2 decision tree to isolate misclassified majority instances plus correctly classified minority instances, producing a smaller, harder training sample.
- **Automated feature creation.** Two independent approaches: AutoFeat (algebraic transformations such as `1/x`, `exp`, `log`, `sqrt`, `^2`) and Featuretools Deep Feature Synthesis across six related MIMIC tables.
- **Feature selection.** Two independent approaches: XGBoost feature-importance ranking (top 20) and a from-scratch genetic algorithm.
- **Consistent evaluation.** Every experiment reports accuracy, precision, recall, F1, and AUC-ROC with 5-fold stratified cross-validation, plus confusion matrices and ROC curves, comparing XGBoost and LightGBM under class weights `{0: 3.0, 1: 5.0}`.

## Project Structure

The repository combines two standalone Python ETL scripts with a series of Jupyter notebooks that run in order. Each stage reads the output of the previous one.

### Data preparation scripts

- **`mimic_iv_ehr.py`** is the main ETL script. It reads the raw MIMIC-IV tables, filters to cardiovascular admissions, builds the labeled `stays` table, maps chart-event `itemid` values to clinical variables through `mimic4_item2var.csv`, pivots the events into a wide per-timestamp matrix, computes the Glasgow Coma Scale total, and selects the final feature groups defined in `config.toml`. It writes three Parquet files: `mimic4_formatted_icustays.parquet`, `mimic4_formatted_events.parquet`, and the merged `mimic4_formatted_ehr.parquet`.
- **`cardio_events.py`** is a lighter variant of the same extraction. It performs the cohort filtering and label engineering, saves `mimic4_formatted_icustays.parquet`, and exports the filtered raw chart events as `chartevents_cardio.csv` (used later as an input to the Deep Feature Synthesis notebook).

Both scripts share the same helper functions: `read_diagnoses_icd_table`, `filter_cardiovascular_patients`, `read_chartevents_cardiovascular_only`, `read_patients_table`, `read_admissions_table`, `read_icustays_table`, the label builders (`add_inhospital_mortality_to_icustays`, `add_inunit_mortality_to_icustays`, `add_inunit_readmission_to_icustays`), and the value formatters (`format_crr`, `format_gcs`, `format_temperature`, `format_weight`, `format_height`, `format_events`).

### Notebooks (run in this order)

1. **`data_prep.ipynb`** loads `mimic4_formatted_ehr.parquet`, enriches it with categorical admission fields from `admissions.csv`, casts numeric columns to `float64`, fills missing categories with `'UNKNOWN'`, one-hot encodes the categoricals, converts boolean columns to integers, and saves `full_ehr_final.parquet`. (It also contains an alternative `RandomUnderSampler` block that is present but marked as not used.)
2. **`decision_tree_undersampling.ipynb`** loads `full_ehr_final.parquet` (roughly 6,584,577 negative and 1,093,560 positive rows), fits a `DecisionTreeClassifier(max_depth=2, class_weight='balanced')`, keeps misclassified instances plus the correctly classified minority class, and saves the rebalanced sample as `finalno_uzorak.parquet`. This file is the shared input for all the modeling notebooks.
3. **`feature_creation_autofeat.ipynb`** applies `AutoFeatClassifier` (`feateng_steps=1`, transformations `1/`, `exp`, `log`, `abs`, `sqrt`, `^2`) and compares the generated features against the original ones using XGBoost and LightGBM.
4. **`feature_creation_dfs.ipynb`** builds a Featuretools `EntitySet` over six tables (`patients`, `admissions`, `events`, `icustays`, `hcpcsevents`, `procedures_icd`), defines their relationships, and runs Deep Feature Synthesis (`max_depth=2`, aggregation primitives such as `count`, `mean`, `std`, `trend`, and time primitives such as `hour` and `is_weekend`) to generate up to 200 features.
5. **`feature_selection_xgboost.ipynb`** trains XGBoost on all features, ranks them by importance, selects the top 20, and compares the reduced model against the full model.
6. **`feature_selection_gen.ipynb`** implements a genetic algorithm for feature selection from scratch (binary chromosomes, tournament selection, uniform crossover, flip mutation, fitness = XGBoost 3-fold cross-validated AUC), then benchmarks the selected subset against both the full feature set and a random subset of the same size.

### Expected input and output files

Inputs (not included, credentialed access required): the MIMIC-IV `hosp/` and `icu/` CSV tables, `mimic4_item2var.csv`, and `config.toml`.
Intermediate outputs produced by the pipeline: `mimic4_formatted_icustays.parquet`, `mimic4_formatted_events.parquet`, `mimic4_formatted_ehr.parquet`, `full_ehr_final.parquet`, `finalno_uzorak.parquet`, and the CSV result files written by the genetic-algorithm notebook (`genetic_algorithm_selected_features.csv`, `genetic_algorithm_results.csv`, `final_genetic_algorithm_convergence.csv`).

## Installation

The project targets Python 3.11. Install the dependencies with pip:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm autofeat featuretools imbalanced-learn matplotlib seaborn pyarrow tomli
```

`tomli` is used to parse `config.toml`. On Python 3.11+ you can also rely on the standard-library `tomllib`, but the scripts import `tomli as tomllib`, so installing `tomli` keeps them working across versions.

## Usage

### 1. Prepare the raw data layout

The scripts expect the MIMIC-IV files under a fixed directory tree (as set in the `__main__` block of `mimic_iv_ehr.py`):

```
mimic_datasets/mimic_iv/3.1/
├── hosp/
│   ├── patients.csv
│   ├── admissions.csv
│   └── diagnoses_icd.csv
├── icu/
│   ├── icustays.csv
│   └── chartevents.csv
├── mimic4_item2var.csv
└── config.toml
```

### 2. Run the ETL

```bash
python mimic_iv_ehr.py
```

This produces the formatted Parquet files in `mimic_datasets/mimic_iv/3.1/processed/`. If you only need the cohort table and the filtered raw events (for the DFS notebook), run the lighter script instead:

```bash
python cardio_events.py
```

### 3. Run the notebooks

Launch Jupyter and execute the notebooks in the order listed above:

```bash
jupyter lab
```

Run `data_prep.ipynb` first, then `decision_tree_undersampling.ipynb` to create `finalno_uzorak.parquet`, and finally any of the feature-creation or feature-selection notebooks, which all read that file. A typical modeling cell follows this pattern:

```python
X = df.drop(['Outcome', 'RecordTime'], axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

The genetic-algorithm search is invoked like this:

```python
selected_features_ga, best_fitness, fitness_history = genetic_algorithm_feature_selection(
    X_train, y_train,
    n_features_target=20,
    population_size=30,
    generations=30,
    crossover_rate=0.8,
    mutation_rate=0.1,
    tournament_size=3,
    random_state=42
)
```

## Configuration

The ETL scripts are configured through `config.toml`, read at the end of `mimic_iv_ehr.py`. It is expected to define four lists that control which columns end up in the final EHR table:

- `basic_features`: identifier and record-time columns.
- `label_features`: the outcome columns (for example `Outcome`, `LOS`, `Readmission`).
- `demographic_features`: patient demographics such as age and sex.
- `labtest_features`: the vital-sign and lab measurement columns pivoted from chart events (for example heart rate, blood pressure, glucose, pH, oxygen saturation).

The chart-event `itemid` to clinical-variable mapping is supplied separately through `mimic4_item2var.csv` (columns `ItemID` and `MimicLabel`), which `mimic_iv_ehr.py` merges against the raw events.

Key modeling parameters are set inline in the notebooks rather than in a config file: the class weights `{0: 3.0, 1: 5.0}` (translated into `scale_pos_weight` for XGBoost and `class_weight` for LightGBM), `random_state=42` throughout for reproducibility, an 80/20 stratified train/test split, and 5-fold stratified cross-validation on ROC-AUC.

## Technologies Used

- **Language:** Python 3.11
- **Data handling:** pandas, NumPy, PyArrow (Parquet I/O), tomli (TOML config)
- **Modeling:** scikit-learn (decision tree, train/test split, cross-validation, metrics), XGBoost, LightGBM
- **Feature engineering:** AutoFeat (automated algebraic features), Featuretools (Deep Feature Synthesis)
- **Class balancing:** imbalanced-learn (`RandomUnderSampler`, in the optional path), plus the custom decision-tree-based resampling
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook / JupyterLab

## Notes and Warnings

- Access to MIMIC-IV requires PhysioNet credentialing and completion of the required data-use training. The raw data is not part of this repository.
- Several notebooks contain exploratory or superseded cells (for example the unused `RandomUnderSampler` block in `data_prep.ipynb` and commented-out save calls). The active path is the one described in the Usage section.
- Some notebook cells reference intermediate variables produced in earlier cells of the same notebook (for example `final_dataset_with_outcome` in the DFS notebook), so notebooks should be run top to bottom.

## Author

*M. E. Petra Bošković*

## License

Note that any use of MIMIC-IV must comply with the PhysioNet Credentialed Health Data Use Agreement.
