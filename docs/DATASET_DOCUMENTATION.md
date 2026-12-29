# ModelLab — Dataset Documentation

## 1. Purpose

This document describes dataset handling in ModelLab.

## 2. Initial Dataset Scope

The initial focus is on structured, tabular datasets, especially CSV files.

Potential future formats may include Excel and Parquet, but they should be added only after their requirements and dependencies are defined.

## 3. Dataset Loading Requirements

The application accepts CSV uploads and loads saved CSVs into a Pandas DataFrame.
Uploads are content-addressed under `datasets/uploads/` and registered in SQLite by
relative path so re-uploading the same file does not create duplicate database rows.
Loading and validation errors are reported in the UI.

## 4. Dataset Validation

The current validator and analysis report cover:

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

The current dataset profile includes:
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

## 10. Local persistence and limits

SQLite stores dataset name, relative file path, dimensions, optional target, and
creation time. The upload page can reload a registered dataset across Streamlit
sessions. Dataset files are local workspace data and are not committed by default.
CSV is the currently supported upload format.

---

**Document status:** Implemented CSV workflow
**Last updated:** 2026-12-29
