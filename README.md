# ModelLab — Premium Streamlit UI

A modular Streamlit interface for a Machine Learning Experimentation Platform.

## Run on Windows PowerShell

```powershell
cd D:\ModelLab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run frontend/streamlit_app.py
```

If you already have a virtual environment, activate it and install the requirements.

## Project structure

```text
ModelLab/
├── requirements.txt
└── frontend/
    ├── streamlit_app.py
    ├── styles.py
    ├── components/
    │   └── sidebar.py
    └── pages/
        ├── common.py
        ├── home.py
        ├── upload_dataset.py
        ├── data_analysis.py
        ├── train_model.py
        ├── evaluate.py
        ├── compare_models.py
        ├── saved_models.py
        ├── about.py
        └── settings.py
```

## Current functionality

- Separate Python module for every page
- Custom sidebar navigation without radio buttons
- CSV upload and session-level dataset state
- Dataset preview, statistics, missing values and duplicates
- UI placeholders for model training, evaluation and comparison

**Note:** Model training, evaluation, comparison and model persistence are UI placeholders in this version. They are not yet connected to a real Scikit-learn pipeline.
