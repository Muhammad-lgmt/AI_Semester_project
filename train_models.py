import time
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_models(X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test):
    results = []

    rule_pred = (X_test['worst radius'] >= 15.0).astype(int)
    results.append({
        'Model': 'Simple Threshold Rule',
        'CV Accuracy (%)': '-',
        'Test Accuracy (%)': round(accuracy_score(y_test, rule_pred) * 100, 2),
        'Precision (%)': round(precision_score(y_test, rule_pred) * 100, 2),
        'Recall (%)': round(recall_score(y_test, rule_pred) * 100, 2),
        'F1-Score (%)': round(f1_score(y_test, rule_pred) * 100, 2),
        'Train Time (ms)': 0.1
    })

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    }

    cms = {}

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')

        start = time.time()
        model.fit(X_train_scaled, y_train)
        train_ms = (time.time() - start) * 1000

        y_pred = model.predict(X_test_scaled)
        cms[name] = confusion_matrix(y_test, y_pred)

        results.append({
            'Model': name,
            'CV Accuracy (%)': round(cv_scores.mean() * 100, 2),
            'Test Accuracy (%)': round(accuracy_score(y_test, y_pred) * 100, 2),
            'Precision (%)': round(precision_score(y_test, y_pred) * 100, 2),
            'Recall (%)': round(recall_score(y_test, y_pred) * 100, 2),
            'F1-Score (%)': round(f1_score(y_test, y_pred) * 100, 2),
            'Train Time (ms)': round(train_ms, 2)
        })

    results_df = pd.DataFrame(results)
    return results_df, cms
    
