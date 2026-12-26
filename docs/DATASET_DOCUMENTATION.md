# ModelLab — Dataset Documentation

## 1. Purpose

This document defines how datasets should be selected, loaded, inspected, validated and documented in ModelLab.

## 2. Initial Dataset Scope

The initial focus is on structured, tabular datasets, especially CSV files.

Potential future formats may include Excel and Parquet, but they should be added only after their requirements and dependencies are defined.

## 3. Dataset Loading Requirements

A dataset loader should eventually:
- Accept a supported file path or uploaded file.
- Load data into a Pandas DataFrame.
- Detect empty datasets.
- Report loading errors clearly.
- Preserve column names and data types where possible.
- Avoid silently changing source data.

## 4. Dataset Validation

Recommended checks:

| Check | Purpose |
|---|---|
| File validity | Confirm that the file can be read |
| Empty data | Detect files with no usable records |
| Column presence | Confirm that columns exist |
| Duplicate columns | Detect ambiguous column names |
| Missing values | Measure null values by column |
| Duplicate rows | Identify repeated records |
| Data types | Identify numeric, categorical and other columns |
| Target validity | Confirm that the selected target exists |

Validation should report findings rather than automatically deleting data without user awareness.

## 5. Dataset Profile

A future dataset profile should include:
- Number of rows and columns.
- Column names and data types.
- Missing-value counts and percentages.
- Duplicate-row count.
- Numerical-column summary statistics.
- Categorical-column summaries.
- Memory usage where available.

## 6. Dataset Sources

Potential sources for learning and demonstration:
- Scikit-learn built-in datasets.
- UCI Machine Learning Repository.
- Kaggle datasets.

Always record the original source URL, dataset version or download date when available, license, and any required attribution.

## 7. Suggested Demonstration Datasets

| Problem type | Dataset | Example task |
|---|---|---|
| Regression | California Housing | Predict housing values |
| Classification | Adult Income | Predict income category |
| Imbalanced classification | Credit Card Fraud | Identify fraudulent transactions |

These are suggestions. They are not bundled datasets or verified project inputs.

## 8. Dataset Metadata Template

For each dataset used in an experiment, record:

```yaml
dataset_name: "<name>"
source: "<source URL or local origin>"
version: "<version or download date>"
file_format: "csv"
target_column: "<target column>"
problem_type: "<regression or classification>"
row_count: null
column_count: null
license: "<license or unknown>"
notes: "<important limitations or transformations>"
```

## 9. Data Privacy and Safety

- Do not commit private or sensitive datasets to GitHub.
- Do not upload personal information without a valid reason and permission.
- Review dataset licenses before redistribution.
- Keep large datasets and generated artifacts out of Git unless explicitly intended.

## 10. Implementation Status

Dataset management and validation are planned. The file `ml_engine/dataset/dataset.py` exists, but the available project context indicates that it does not yet contain implementation code.

---

**Document status:** Requirements and design  
**Last updated:** 2026-12-26
