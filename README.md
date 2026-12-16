# California House Price Prediction (CRMLS Sold Listings)

A machine learning project that predicts the sale price (`ClosePrice`) of California single-family homes using CRMLS sold-listing data. The project covers the full workflow: data exploration, leakage-safe preprocessing and feature engineering, a linear regression baseline, tree-based models, gradient boosting, and an evaluation of how each model performs across price bands.

> **Author:** Danielle Vykydal
>
> **Internship project at** IDX Exchange, Sep 17th, 2026 to Dec 17th, 2026

## Project at a glance

**The question.** Given what is known about a California single-family home (size, rooms, lot, age, location, school district), how close can a model get to the price it actually sells for?

**The data.** Sold listings from CRMLS, limited to residential single-family homes (`PropertyType = Residential` and `PropertySubType = SingleFamilyResidence`). Sales closed from December 2024 to September 2026, with each home placed on the map using its latitude and longitude and matched to its school districts.

**The approach.** Four models of increasing complexity (Linear Regression, Decision Tree, Random Forest, XGBoost) predict `ClosePrice`. They learn from the first 18 months, are tuned on the next 3, and are tested once on the final month (September 2026), so the test is on sales the model has never seen and that happened after its training data.

**How it is judged.** R², MAE, MAPE and MdAPE on the test month, plus a look at how errors change across price bands.

## Getting started

### 1. About the data (not included in this repository)

The raw data is **not included** in this repository. The listings come from CRMLS, the California Regional Multiple Listing Service. An MLS is a shared database where real estate agents and brokers record every property they list, along with its details (size, rooms, location, list price) and, once it sells, the closing date and final sale price. Because every sale is recorded the same way, it is a good source for modeling home prices. You need to get the CRMLS sold-listing files yourself.

**How much data you need:** at least **6 months** of sold listings, saved as one CSV file per month. More months give the models more to learn from and leave room for a proper train/validation/test split.

**Months used in this project:** 24 monthly files, from **October 2024 to September 2026**. Sales that closed from **December 2024 to September 2026** (22 months) are used for modeling, split by time:

| Set | Months | Number of months |
|:---|:---|---:|
| Training | Dec 2024 to May 2026 | 18 |
| Validation | Jun 2026 to Aug 2026 | 3 |
| Test | Sep 2026 | 1 |

> **If you have fewer months than this**, change `train_months` and `val_months` in the train/validation/test split cell of `02_preprocessing.ipynb`. The test set is always the latest month, the validation set is the months before it, and the training set is the months before that. With 6 months, something like 4 training months, 1 validation month and 1 test month works. The cell that compares candidate splits (for example 12 training months) should also be skipped or edited, since it needs more months than you will have.

### 2. Set up the environment

You need Python 3.10 or newer (check with `python3 --version` on Mac or Linux, or `python --version` on Windows). Open a terminal in the project folder and run the commands for your system.

**Mac or Linux:**

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (Command Prompt or PowerShell):**

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

What each command does:

| Command | What it does |
|:---|:---|
| `python3 -m venv .venv` (`python` on Windows) | Creates a virtual environment in a new folder called `.venv` |
| `source .venv/bin/activate` (`.venv\Scripts\activate` on Windows) | Turns the environment on, so the next commands use it. Your terminal prompt will start with `(.venv)` |
| `pip install -r requirements.txt` | Installs every package listed in `requirements.txt` into the environment |

You only create the environment once. Each time you come back to the project, run just the activate command. When you open the notebooks in VS Code or Jupyter, choose the `.venv` environment as the kernel (Python interpreter), or the packages won't be found.

The packages and the versions they were checked against are listed in [`requirements.txt`](requirements.txt). The static chart images in `04_model_comparison.ipynb` need the Chrome browser installed (a requirement of the `kaleido` package).

You can run the notebooks in VS Code, JupyterLab, or Google Colab. In Colab, mount your Drive, run `!pip install -q pyogrio`, and change `assets_directory` to your Drive folder.

### 3. Add the data

The school district boundaries are a free download: get the shapefile `.zip` from [CA School District Areas 2024-25](https://data.ca.gov/dataset/california-school-district-areas-2024-25/resource/7dfaf005-58eb-45db-93b1-7aff091b2172) and unzip it (keep all the files together, since the `.shp`, `.dbf`, `.shx` and `.prj` parts all work as one). Don't add the `.zip` itself.

Then create an `assets/` folder next to the notebooks and put these in it:

```
assets/
├── CRMLSSold202410.csv            one file per month, named CRMLSSoldYYYYMM.csv
├── CRMLSSold202411.csv
├── ...
├── CRMLSSold202609.csv
└── DistrictAreas2425/             California school district boundaries (2024-25 shapefile)
    └── DistrictAreas2425.shp      (plus the other shapefile parts: .dbf, .shx, .prj, ...)
```

`02_preprocessing.ipynb` reads every file in `assets/` that starts with `CRMLSSold` and ends in `.csv`, and keeps the latest 24. If you have fewer than 24 months, it simply reads the ones you have.

### 4. Run the notebooks in order

| Step | Notebook | Needs | Produces |
|:---|:---|:---|:---|
| 1 | `01_exploration.ipynb` (optional) | Raw CSV files | Charts and summaries only |
| 2 | `02_preprocessing.ipynb` | Raw CSV files and the shapefile | Preprocessed train, validation and test CSVs in `assets/` |
| 3 | `03_baseline_model.ipynb` | Preprocessed CSVs | `model_predictions/` and `model_results/` files for Linear Regression |
| 4 | `04_model_comparison.ipynb` | Preprocessed CSVs | `model_predictions/` and `model_results/` files for Decision Tree and Random Forest |
| 5 | `05_advanced_models.ipynb` | Preprocessed CSVs | `model_predictions/` and `model_results/` files for XGBoost |
| 6 | `06_evaluation.ipynb` | `model_predictions/` (and the preprocessed test CSV in `assets/`) | `metrics_summary.csv` and `price_band_metrics_summary.csv` |

Run each notebook from top to bottom, from the folder that contains `assets/`. Each model notebook saves its test set predictions to `model_predictions/` and its training, validation and test metrics to `model_results/` (both folders are created automatically). `06_evaluation.ipynb` reads from `model_predictions/`, so it does not retrain anything. Tuning the Random Forest and XGBoost takes the longest.

## Project structure

| File or folder | Description |
|:---|:---|
| [`01_exploration.ipynb`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/01_exploration.ipynb) | Exploratory data analysis of the raw data |
| [`02_preprocessing.ipynb`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/02_preprocessing.ipynb) | Cleaning, feature engineering, time-based train/validation/test split, encoding |
| [`03_baseline_model.ipynb`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/03_baseline_model.ipynb) | Linear regression baseline (no hyperparameter tuning) |
| [`04_model_comparison.ipynb`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/04_model_comparison.ipynb) | Decision Tree and Random Forest, tuned on the validation set |
| [`05_advanced_models.ipynb`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/05_advanced_models.ipynb) | XGBoost, tuned on the validation set |
| [`06_evaluation.ipynb`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/06_evaluation.ipynb) | MAPE and MdAPE beyond R², results by price band |
| [`requirements.txt`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/requirements.txt) | Python packages needed to run the notebooks |
| [`metrics_summary.csv`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/metrics_summary.csv) | Test set metrics for every model |
| [`price_band_metrics_summary.csv`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/price_band_metrics_summary.csv) | Test set MAPE, MdAPE and MAE for every model within each price band |
| `assets/` | Raw inputs (you add these) and the preprocessed CSV files (created) |
| [`model_predictions/`](https://github.com/vykydald/IDX-Exchange-Data-Science/tree/main/model_predictions) | Test set predictions of each model (`ClosePrice` and `Prediction`) |
| [`model_results/`](https://github.com/vykydald/IDX-Exchange-Data-Science/tree/main/model_results) | Training, validation and test metrics of each model |

## Data

- **Target:** `ClosePrice` (the final sale price).
- **Population:** only `PropertyType = Residential` and `PropertySubType = SingleFamilyResidence` listings are kept. Duplicates and records with impossible values (a missing or non-positive `ClosePrice`, a closing date before the listing date, a zero or negative lot size) are removed, and only records in California are kept.
- **Split:** a time-based split so models are always evaluated on later months than they were trained on (see the table above).
- **Size:** the final preprocessed data has 56 columns (55 features and the target), all numeric. After cleaning and outlier removal there are 187,451 training, 36,417 validation and 10,780 test properties.

## Preprocessing and feature engineering

- **Prevented data leakage.** Two steps keep information the model shouldn't have out of training. First, columns that reveal the outcome of the sale are dropped: post-close information (`CloseDate`, `DaysOnMarket`, `PurchaseContractDate`, `ContractStatusChangeDate` and `MlsStatus`) and the list prices (`ListPrice` and `OriginalListPrice`), which are known before the sale but are almost the final price. A `CloseMonth` column made from `CloseDate` is kept only to split the data by time, then dropped. Second, anything that learns from the data (median and mode imputation, `ClosePrice` outlier cutoffs, target encoding) is fit on the training set only and then applied to the validation and test sets.
- **Removed identifier and unneeded columns.** Listing IDs, agent, office and MLS fields, the address, and constant or duplicate columns (for example `PropertyType`, `PropertySubType` and the redundant lot size columns) are dropped, since they are deemed redundant or unnecessary.
- **Dropped columns and rows with too much missing data.** Columns with more than 50% missing values are removed, along with a few columns that were mostly empty or hard to use (`MainLevelBedrooms`, `Flooring`, `HighSchoolDistrict`). Rows with more than half their columns missing are dropped, as are the few rows missing a field that can't be reasonably filled in (`PostalCode`, `Latitude`, `Longitude`, `City` or `ListingContractDate`, each missing in under 5% of rows).
- **Removed outliers.** Extreme `ClosePrice` values are removed using the 0.5th and 99.5th percentile cutoffs from the training set.
- **Handled missing values.** Counts (stories, bedrooms, bathrooms, parking, garage spaces) are filled with the training mode, continuous measurements (living area, lot size) with the training median, and yes/no fields with 0. Missing text categories are filled with "missing". Missing-value flags are added for the columns where missingness may carry information.
- **Engineered new features.**
  - Ratio features such as living area per bedroom, per bathroom and per story, bathrooms per bedroom, garage spaces per bedroom, and living area to lot size.
  - `PropertyAge` and seasonality features (`ListingMonth_sin` and `ListingMonth_cos`).
  - School district codes (unified, elementary, high) from a spatial join of each property's latitude and longitude to the California school district boundaries, plus an `InUnifiedDistrict` flag.
- **Encoded categorical variables.** `Levels` is one-hot encoded, after sorting its values so that, for example, `One,Two` and `Two,One` count as the same category. High-cardinality location columns (city, ZIP code, county, MLS area, school districts) are target encoded with cross-fitting on the training set.

## Modeling

All models predict the raw `ClosePrice`. Hyperparameters were tuned on the validation set only, and the test set was used once for the final evaluation. Among near-ties (validation R² rounded to two decimals), the setting with the smaller gap between training and validation R² was chosen to limit overfitting.

| Model | Hyperparameters tried | Best setting |
|:---|:---|:---|
| Linear Regression | None | Default |
| Decision Tree | `max_depth` [5, 10, 15, 20], `min_samples_leaf` [1, 5, 10, 20] | `max_depth=15`, `min_samples_leaf=20` |
| Random Forest | `n_estimators` [100, 200], `max_depth` [10, 20], `min_samples_leaf` [2, 5] | `n_estimators=200`, `max_depth=20`, `min_samples_leaf=5` |
| XGBoost | `max_depth` [4, 6, 8], `learning_rate` [0.05, 0.1], `n_estimators` [200, 400, 600] | `max_depth=6`, `learning_rate=0.1`, `n_estimators=400` |

### Evaluation metrics

- **R²:** the share of price variation explained by the model.
- **MAPE:** mean absolute percentage error.
- **MdAPE:** median absolute percentage error, less affected by a few very large misses.
- **MAE:** mean absolute error in dollars.

Errors are also broken down by price band. R² is not reported within price bands, since it is not meaningful inside a narrow price range.

## Limitations

- The test set covers a single month (September 2026), so small differences between models (for example, XGBoost vs. the Random Forest) could change with a different month. No rolling-origin backtest was done: the metrics were not re-checked on at least two additional, earlier month cutoffs, only on the final month, so there is no check of how stable the results are over time.
- The price bands are based on the actual sale price. This means the cheapest band mostly contains homes that sold for less than their features would suggest (for example, because of poor condition), which the models can't see. The models therefore tend to look worse in that band than they would on cheap homes in general.
- Location carries most of the signal (the target-encoded ZIP code and living area account for most of the feature importance), so performance may differ in areas with little training data.
- Hyperparameter grids were kept small on purpose, so a wider search could improve the tree-based models slightly.

## Possible next steps

- Use wider hyperparameter ranges.
- Use cross-validation that respects time order, such as a rolling-origin backtest (re-running the evaluation with earlier months as the test set).
- Use features that describe property condition or renovations.
- Conduct evaluation on more months of data.

## Results

Test set performance (September 2026 sales, 10,780 properties), with all metrics calculated in dollars:

| Model | R² | MAPE | MdAPE | MAE |
|:---|---:|---:|---:|---:|
| Linear Regression (default) | 0.8030 | 23.52% | 17.56% | $258,585 |
| Decision Tree (tuned) | 0.8503 | 14.99% | 10.05% | $195,626 |
| Random Forest (tuned) | 0.8881 | 12.54% | **8.23%** | $164,382 |
| XGBoost (tuned) | **0.8966** | **12.43%** | 8.56% | **$161,244** |

- **XGBoost has a slight edge overall, but the Random Forest is close.** XGBoost leads on R², MAPE and MAE and has a smaller training-to-test gap than the Random Forest (0.046 vs. 0.062), while the Random Forest has the lower MdAPE (8.23% vs. 8.56%).
- **Both ensembles clearly beat the baseline and the single decision tree.** Median percentage error falls from 17.6% (linear regression) to about 8% to 9%.
- **Accuracy depends on price.** Percentage errors are lowest for mid-priced homes ($500K to $750K) and highest for the cheapest homes (under $300K). Dollar errors grow with price and are largest over $2M.

Test metrics are in [`metrics_summary.csv`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/metrics_summary.csv), and the price band results are in [`price_band_metrics_summary.csv`](https://github.com/vykydald/IDX-Exchange-Data-Science/blob/main/price_band_metrics_summary.csv).
