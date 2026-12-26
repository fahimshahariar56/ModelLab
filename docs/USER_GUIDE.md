# ModelLab — User Guide

## 1. Overview

This guide describes the intended way to set up and use ModelLab. Some ML workflow steps remain under development, so available functionality depends on the current codebase.

## 2. Requirements

- Windows, macOS or Linux.
- Python version compatible with the project's installed dependencies.
- Git (recommended).
- A terminal.

Use the Python version and package versions specified by the repository configuration when available.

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

If `requirements.txt` is present and up to date:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If dependencies are not yet fully defined, install only the packages required by the current application and update `requirements.txt` after verifying them.

## 6. Run the Streamlit Interface

From the project root, with the virtual environment activated:

```powershell
streamlit run frontend/streamlit_app.py
```

If the `streamlit` command is not found, verify that the virtual environment is active and Streamlit is installed in that environment:

```powershell
python -m pip show streamlit
```

## 7. Current Functionality

The Streamlit frontend has been reported as complete by the developer. The ML Engine is still being built. Therefore, do not assume that dataset upload, preprocessing, training or evaluation workflows are operational until those features are implemented and tested.

## 8. Troubleshooting

### `ModuleNotFoundError`

The required package may not be installed in the active Python environment.

```powershell
python -m pip install <package-name>
```

### Streamlit command not found

Try:

```powershell
python -m streamlit run frontend/streamlit_app.py
```

### Wrong Python environment

Check:

```powershell
python --version
python -m pip --version
```

Both should point to the intended virtual environment.

## 9. Reporting Issues

When reporting a bug, include:
- Operating system.
- Python version.
- Command used.
- Full error message.
- Steps to reproduce the problem.

Remove secrets and private dataset contents before sharing logs.

## 10. Development Note

Update this guide whenever installation steps, dependencies, commands or application workflows change.

---

**Document status:** Initial setup guide  
**Last updated:** 2026-12-26
