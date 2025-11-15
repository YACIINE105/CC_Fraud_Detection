from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from credit_fraud_train import logistic_regression, random_forest, load_data, neural_network, ensemble_model
from sklearn.preprocessing import StandardScaler
from credit_fraud_utils_data import over_sample, under_sample, under_over_sample
from sklearn.metrics import precision_recall_curve
import matplotlib.pyplot as plt
import numpy as np


def evaluate_model(y_pred, y_test):
    print("************************************************************************")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("#####################")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("#####################")
    print("F1 Score:", f1_score(y_test, y_pred))
    print("************************************************************************")



def pr_compute(precision, recall, threshold):
    # precision is increasing
    target_precision = 0.9
    best_threshold_idx = np.argmax(precision >= target_precision)
    best_threshold = threshold[best_threshold_idx]                              
    print(f'Threshold {best_threshold} has precision >= {target_precision} '
          f'has recall {recall[best_threshold_idx]}')
    # Threshold 0.8002828287526059 has precision >= 0.935 has recall 0.670020120724346

    # recall is decreasing
    target_recall = 0.8
    best_threshold_idx = np.argmin(recall >= target_recall)
    best_threshold = threshold[best_threshold_idx]
    print(f'Threshold {best_threshold} has recall >= {target_recall} '
          f'has precision {precision[best_threshold_idx]}')

    # Threshold 0.604938756634422 has recall >= 0.82 has precision 0.8790496760259179




if __name__ == "__main__":
    X_train_orig, y_train_orig = load_data('train.csv')
    X_test, y_test = load_data('val.csv')
    # X_train_orig, X_test, y_train_orig, y_test = train_test_split(X_train_orig, y_train_orig, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    columns_to_scale_indices = [0, X_train_orig.shape[1] - 1] 

    scaler.fit(X_train_orig[:, columns_to_scale_indices])

    X_train_scaled = X_train_orig.copy() 
    X_test_scaled = X_test.copy()
    
    X_train_scaled[:, columns_to_scale_indices] = scaler.transform(
        X_train_orig[:, columns_to_scale_indices]
    )
    X_test_scaled[:, columns_to_scale_indices] = scaler.transform(
        X_test[:, columns_to_scale_indices]
    )

    X_train_resampled, y_train_resampled = under_sample(X_train_scaled, y_train_orig)
    y_test, y_pred, y_pred_prob = logistic_regression(X_train_resampled, y_train_resampled, X_test_scaled, y_test)
    print("-------------    Logistic Regression Results:     ----------------------")
    evaluate_model(y_pred, y_test)
    precision, recall, threshold = precision_recall_curve(y_test, y_pred_prob)
    plt.plot(recall, precision, 'b-')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.show()
    print( precision[-1], recall[-1]) 
    pr_compute(precision, recall, threshold)
    # y_test, y_pred = random_forest(X_train_resampled, y_train_resampled, X_test_scaled, y_test)
    # print("-------------    Random Forest Results:     ----------------------")
    # evaluate_model(y_pred, y_test)
    # y_test, y_pred = neural_network(X_train_scaled, y_train_orig, X_test_scaled, y_test)
    # print("-------------    Neural Network Results:     ----------------------")
    # evaluate_model(y_pred, y_test)
    # y_test, y_pred = ensemble_model(X_train_resampled, y_train_resampled, X_test_scaled, y_test)
    # print("-------------    Ensemble Model Results:     ----------------------")
    # evaluate_model(y_pred, y_test)



