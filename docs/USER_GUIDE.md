# ModelLab — User Guide

## 1. Overview

This guide covers the current local ModelLab application and its verified workflow.

## 2. Requirements

- Windows, macOS or Linux.
- Python 3.10 or newer.
- Git (recommended).
- A terminal.

Install dependencies from the repository's `requirements.txt`.

## 3. Get the Project

If you have access to the Git repository:

```powershell
git clone <repository-url>
cd ModelLab
```

If the project is already on your computer:

```powershell
cd D:\ModelLab
```

## 4. Create and Activate a Virtual Environment

```powershell
py -m venv .venv
```

Activate in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again.

## 5. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This installs the runtime packages and pytest used by the project test suite.

## 6. Run the Streamlit Interface

From the project root, with the virtual environment activated:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/main.py
```

If the `streamlit` command is not found, verify that the virtual environment is active and Streamlit is installed in that environment:

```powershell
python -m pip show streamlit
```

## 7. Workflow

1. Upload a CSV, or choose a previously saved dataset and load it.
2. Inspect its profile and quality checks in Data Analysis.
3. Choose a target, task, model and optional cross-validation/tuning settings.
4. Review metrics in Evaluate Model and compare compatible runs.
5. Open Saved Models to download an artifact or predict from one row/a feature-only CSV.
6. Review or remove experiment history in Settings.

Classification requires at least two examples per class for stratified splitting.
Regression requires a numeric target. Both tasks use a held-out split; cross-validation
and grid tuning are optional.

## 8. Local data

The application creates `database/model_lab.db` automatically. Uploaded CSV files
are stored under `datasets/uploads/`, model artifacts under `artifacts/models/`, and
JSON experiment history under `artifacts/experiments/`. These runtime data directories
are ignored by Git. Back up the database and artifact files together to preserve a
workspace.

## 9. Troubleshooting

### `ModuleNotFoundError`

The required package may not be installed in the active Python environment.

```powershell
python -m pip install <package-name>
```

### Streamlit command not found

Try:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/main.py
```

### Wrong Python environment

Check:

```powershell
python --version
python -m pip --version
```

Both should point to the intended virtual environment.

## 10. Reporting Issues

When reporting a bug, include:
- Operating system.
- Python version.
- Command used.
- Full error message.
- Steps to reproduce the problem.

Remove secrets and private dataset contents before sharing logs.

## 11. Development Note

Update this guide whenever installation steps, dependencies, commands or application workflows change.

---

**Document status:** Current local workflow
**Last updated:** 2026-12-29
