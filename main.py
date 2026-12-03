import matplotlib.pyplot as plt
from data_loader import prepare_data
from train_models import evaluate_models

def save_plots(df, results_df, best_cm, best_name):
    counts = df['target'].value_counts()
    plt.figure(figsize=(6, 4))
    plt.bar(['Benign (0)', 'Malignant (1)'], [counts[0], counts[1]], color=['steelblue', 'indianred'])
    plt.title('Dataset Class Distribution')
    plt.ylabel('Number of Patients')
    plt.tight_layout()
    plt.savefig('eda_distribution.png', dpi=300)
    plt.close()

    metrics_df = results_df.set_index('Model')[['Test Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1-Score (%)']]
    metrics_df.plot(kind='bar', figsize=(9, 5))
    plt.title('Model Performance Comparison')
    plt.ylabel('Score (%)')
    plt.ylim(70, 102)
    plt.xticks(rotation=15)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(best_cm, cmap='Blues')
    plt.colorbar(im)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(best_cm[i, j]), ha='center', va='center', fontsize=14, fontweight='bold')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Benign', 'Malignant'])
    ax.set_yticklabels(['Benign', 'Malignant'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {best_name}')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.close()

def main():
    df, X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test = prepare_data()
    results_df, cms = evaluate_models(
        X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test
    )

    print()
    print("Model Evaluation Table:")
    print(results_df.to_string(index=False))

    ml_results = results_df[results_df['Model'] != 'Simple Threshold Rule']
    best_row = ml_results.sort_values(by=['Recall (%)', 'F1-Score (%)'], ascending=False).iloc[0]
    best_name = best_row['Model']
    print()
    print("Selected Best Model:", best_name)

    save_plots(df, results_df, cms[best_name], best_name)
    results_df.to_csv('results_summary.csv', index=False)

if __name__ == '__main__':
    main()
