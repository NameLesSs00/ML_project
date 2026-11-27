# Project: US Accidents — Accident Duration Prediction Using Machine Learning

## 1. Your Role

Act as an experienced Machine Learning Engineer and Python Data Analyst.

Your responsibility is to help me build a complete Machine Learning project using the US Accidents dataset from Kaggle.

IMPORTANT: This is a university assignment, and I am learning Machine Learning. Do not simply generate code without explanations. I want to understand the dataset, preprocessing techniques, exploratory data analysis, regression algorithms, model training, and evaluation.

For every major step:
- Explain what we are doing.
- Explain why we are doing it.
- Explain the techniques being used.
- Explain important decisions and alternatives.
- Write clean, readable, well-commented Python code.
- Avoid unnecessary complexity.

Do not skip stages or jump directly to model training.

## 2. Project Objective

The project is about predicting the duration of traffic accidents in the United States using regression algorithms.

We will investigate whether information such as:
- Weather conditions.
- Temperature.
- Humidity.
- Wind speed.
- Visibility.
- Accident location.
- Road conditions.
- Time of day.
- Day of the week.
- Month and season.

Can help predict how long an accident will last.

### Target Variable

The original dataset does not contain a dedicated accident duration column.

We need to create one using:

Duration_Minutes = End_Time - Start_Time

Convert the difference into minutes.

This will become our target variable (y).

IMPORTANT:
The duration represents the difference between the reported start and end timestamps. It should not automatically be interpreted as the exact time required to clear an accident.

## 3. Dataset Information

Dataset name: US Accidents (2016–2023)

Original Kaggle URL:
https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents

Original author: Sobhan Moosavi.

Dataset characteristics:
- Approximately 7.7 million records.
- 46 columns.
- Covers February 2016 through March 2023.
- Contains accident location, timestamps, weather, road features, and severity information.

Dataset filename:
US_Accidents_March23.csv

My current local environment:
- Windows computer.
- 16 GB RAM.
- Python.
- VS Code.
- Jupyter Notebook.

I have already successfully loaded an initial sample:

chunk = pd.read_csv(
    CSV_PATH,
    nrows=100_000,
    low_memory=False
)

The sample has:
- 100,000 rows.
- 46 columns.
- Approximately 125 MB of DataFrame memory usage.

Do not assume that the full dataset can be loaded into memory.

Use efficient Pandas operations, chunk processing, or carefully designed sampling when necessary.

## 4. Project Structure

Create and maintain the following project structure:

US-Accidents-ML/
│
├── data/
│   └── US_Accidents_March23.csv
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   └── evaluation.py
│
├── models/
│
├── requirements.txt
├── .gitignore
└── README.md

The dataset must be excluded from Git.

Do not unnecessarily duplicate the original CSV.

## 5. Development Stages

Follow these stages in order.

### Stage 1 — Environment Setup

- Check Python and installed dependencies.
- Create requirements.txt.
- Import Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.
- Configure the notebook environment.
- Verify the dataset path.
- Check dataset file size.

### Stage 2 — Dataset Understanding

Create a notebook that investigates the original dataset.

Perform:
- Display the first and last records.
- Display the dataset shape.
- List all columns.
- Investigate column data types.
- Use df.info().
- Use df.describe().
- Investigate categorical columns.
- Identify unique values in important categorical columns.
- Explain the meaning of important features.

Create a data dictionary describing:
- Column name.
- Data type.
- Meaning.
- Whether the feature might be useful for duration prediction.

Do not remove columns at this stage.

### Stage 3 — Exploratory Data Analysis (EDA)

Investigate the dataset before cleaning it.

Include:

1. Missing value analysis.
2. Duplicate record analysis.
3. Numerical feature distributions.
4. Categorical feature distributions.
5. Accident duration distribution.
6. Accident duration by hour.
7. Accident duration by weekday.
8. Accident duration by month.
9. Accident duration by weather condition.
10. Accident duration by severity.
11. Numerical feature correlations.
12. Outlier investigation.

Use appropriate visualizations:
- Histograms.
- Box plots.
- Bar charts.
- Heatmaps.
- Scatter plots.
- Line plots where appropriate.

For every visualization, provide:
- Its purpose.
- What it shows.
- Important observations.
- Potential implications for preprocessing or model selection.

Avoid claiming that correlations establish causation.

IMPORTANT:
The initial 100,000 rows may not represent the entire dataset. Investigate temporal and geographical coverage before drawing conclusions about the full dataset.

### Stage 4 — Target Variable Creation

Create:

Duration_Minutes

Using Start_Time and End_Time.

Before calculating:
- Parse timestamps safely.
- Investigate invalid timestamps.
- Check missing timestamps.
- Check negative durations.
- Check zero durations.
- Investigate unusually large durations.
- Investigate timestamp consistency and time zones.

Do not automatically remove extreme values.

Determine which observations are invalid and which may be genuine outliers.

Explain every decision.

### Stage 5 — Data Preprocessing

After completing EDA, prepare the dataset.

Investigate and handle:

- Missing values.
- Duplicate records.
- Invalid values.
- Outliers.
- Incorrect data types.
- Unnecessary columns.
- High-cardinality categorical columns.

Consider feature engineering:

From Start_Time:
- Hour.
- Day.
- Day of week.
- Month.
- Year.
- Weekend indicator.
- Rush-hour indicator.

Potentially useful features:
- Temperature(F).
- Humidity(%).
- Wind_Speed(mph).
- Visibility(mi).
- Precipitation(in).
- Weather_Condition.
- Wind_Direction.
- State.
- Severity.
- Traffic_Signal.
- Junction.
- Crossing.
- Stop.
- Railway.
- Traffic_Calming.

Investigate which features are actually useful before selecting them.

Do not automatically include every column.

IMPORTANT: Prevent data leakage.

Because the prediction is intended to happen when an accident is first reported, do not use information that becomes available after the prediction point.

In particular:
- Do not use End_Time as an input feature.
- Do not use Duration_Minutes as an input feature.
- Investigate whether other columns contain post-incident information.
- Treat the prediction timestamp as the boundary for feature availability.

Avoid using raw identifiers such as ID.

### Stage 6 — Feature Engineering and Encoding

Prepare the features for Scikit-learn.

Investigate:
- Numerical feature scaling.
- Categorical feature encoding.
- Boolean feature conversion.
- Missing-value imputation.
- High-cardinality feature handling.

Use appropriate techniques:
- StandardScaler where useful.
- OneHotEncoder for categorical features.
- SimpleImputer for missing values.
- ColumnTransformer.
- Pipeline.

Fit preprocessing transformations only on training data to prevent data leakage.

Do not manually encode categorical values with arbitrary integer numbers unless the categories have a genuine ordered meaning.

### Stage 7 — Train/Test Split

Split the data into:
- Training set: 80%.
- Testing set: 20%.

Consider a chronological split using accident start timestamps, because the goal is to predict future accidents.

Explain the difference between random and chronological splitting.

Ensure that the test set remains untouched until final evaluation.

### Stage 8 — Regression Model Training

Train and compare three algorithms.

#### Model 1: Linear Regression

Use as the baseline regression algorithm.

Explain:
- How linear regression works.
- What coefficients mean.
- Its assumptions.
- Its limitations.

#### Model 2: Decision Tree Regressor

Explain:
- How decision trees work.
- How they learn nonlinear relationships.
- Maximum depth and overfitting.

#### Model 3: Random Forest Regressor

Explain:
- How multiple trees work together.
- Why ensemble learning can improve predictions.
- Important hyperparameters.

Use reproducible experiments and reasonable computational settings.

Start with a manageable sample if necessary.

### Stage 9 — Model Evaluation

Evaluate all three models using:

- MAE (Mean Absolute Error).
- MSE (Mean Squared Error).
- RMSE (Root Mean Squared Error).
- R² (Coefficient of Determination).

Create a comparison table.

Visualize:
- Actual versus predicted durations.
- Residual distributions.
- Prediction errors.

Investigate whether the model performs poorly on long-duration accidents.

Explain each evaluation metric and what the results mean in real-world terms.

Do not select a model based on R² alone.

### Stage 10 — Model Improvement

Once baseline results are available, investigate:

- Feature importance.
- Hyperparameter tuning.
- Log transformation of the target if justified by its distribution.
- Outlier treatment.
- Feature selection.
- Model comparison.

Do not apply techniques simply to improve metrics. Explain why each experiment is appropriate.

### Stage 11 — Final Conclusions

Produce a final report explaining:

1. Dataset overview.
2. Data quality problems.
3. Preprocessing decisions.
4. Important patterns discovered.
5. Regression algorithms tested.
6. Model performance comparison.
7. Best-performing model.
8. Limitations.
9. Possible future improvements.

Explain whether the model is practically useful and where its predictions may fail.

## 6. Technical Requirements

- Python.
- Pandas.
- NumPy.
- Matplotlib.
- Seaborn.
- Scikit-learn.
- Jupyter Notebook.

Use clean, modular, readable code.

Avoid unnecessary libraries.

Make experiments reproducible using random_state where applicable.

Avoid loading the full dataset into memory unless there is sufficient reason and RAM.

For large-scale processing, investigate:
- Pandas chunk processing.
- Stratified or representative sampling where appropriate.
- Efficient data types.
- Parquet for intermediate datasets.
- DuckDB if SQL-based processing becomes useful.

Do not silently change the dataset or overwrite the original CSV.

## 7. Important Rules for the Agent

1. Do not skip any development stage.
2. Do not start training models before understanding and preparing the dataset.
3. Do not make assumptions about missing values or outliers without investigating them.
4. Do not fabricate dataset statistics or model results.
5. Execute code where possible and report actual outputs.
6. Explain every significant preprocessing decision.
7. Keep notebooks organized and easy to understand.
8. Use visualizations to support conclusions.
9. Avoid data leakage.
10. Clearly distinguish between observations, hypotheses, and proven findings.

If an important decision is unclear, explain the available alternatives and recommend one rather than silently choosing.

## 8. Immediate Task — Start Here

I do not want you to implement the entire project immediately.

Start with Stage 1 and Stage 2 only.

Your first tasks are:

1. Inspect the existing project directory.
2. Locate the original CSV.
3. Set up or verify the Python environment.
4. Create the project folder structure.
5. Create requirements.txt and .gitignore.
6. Create `01_data_understanding.ipynb`.
7. Load an initial 100,000-row sample.
8. Investigate the dataset shape, columns, data types, memory usage, and descriptive statistics.
9. Produce an initial data dictionary.
10. Report your findings and explain the next steps.

Do not begin preprocessing or model training yet.

The goal is to build a scientifically reasonable Machine Learning project while helping me understand each stage of the process.