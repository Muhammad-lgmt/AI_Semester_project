# Breast Cancer Malignancy Prediction System

**Course:** Artificial Intelligence (BSAI – Fall 2026) | **Section:** AI 3 1  
**Institution:** Faculty of Computing, Riphah International University, Islamabad  
**Instructor:** Anees Tariq  

## Project Structure
- `data_loader.py`: Loads the Wisconsin Diagnostic Breast Cancer dataset, audits missing and duplicate records, creates morphological ratio features (`radius_ratio`, `area_ratio`), and performs stratified splitting and feature scaling.
- `train_models.py`: Evaluates a simple clinical threshold baseline alongside Logistic Regression, Decision Tree, and Random Forest using 5-fold cross-validation and held-out test metrics.
- `main.py`: Executes the pipeline, prints evaluation results, saves `results_summary.csv`, and exports `eda_distribution.png`, `model_comparison.png`, and `confusion_matrix.png`.

## Setup and Execution
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
