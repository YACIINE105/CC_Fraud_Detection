from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from credit_fraud_train import logistic_regression, load_data, random_forest, neural_network, ensemble_model, knn
from sklearn.preprocessing import StandardScaler
from credit_fraud_utils_data import under_sample
from sklearn.metrics import precision_recall_curve
import matplotlib.pyplot as plt
import numpy as np
import time as tm
from sklearn.decomposition import PCA


def evaluate_model(y_pred, y_test):
    """Prints a standard evaluation of a classification model."""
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
    """
    Computes and prints the best thresholds for target precision and recall levels.
    This version is corrected to be safe from IndexErrors and provide more useful metrics.
    """
    print("\n------------- Analyzing Precision-Recall Thresholds ------------------")

    


    target_precision = 0.90

    precision_mask = precision[:-1] >= target_precision

    if np.any(precision_mask):

        first_valid_idx = np.argmax(precision_mask)
        best_threshold = threshold[first_valid_idx]
        recall_at_target = recall[first_valid_idx]
        print(f'To achieve a precision of at least {target_precision:.0%}:')
        print(f'--> Set the threshold to: {best_threshold:.4f}')
        print(f'--> This will result in a recall of: {recall_at_target:.2%}\n')
    else:
        print(f'No threshold found that meets a precision of {target_precision:.0%}\n')


    target_recall = 0.80

    recall_mask = recall[:-1] >= target_recall

    if np.any(recall_mask):

        precision_at_target_recall = precision[:-1][recall_mask]
        best_precision_idx = np.argmax(precision_at_target_recall)
        

        original_indices = np.where(recall_mask)[0]
        final_idx = original_indices[best_precision_idx]

        best_threshold = threshold[final_idx]
        final_precision = precision[final_idx]

        print(f'To achieve a recall of at least {target_recall:.0%}:')
        print(f'--> The best threshold is: {best_threshold:.4f}')
        print(f'--> This maximizes precision at: {final_precision:.2%}')
    else:
        print(f'No threshold found that meets a recall of {target_recall:.0%}')
    print("----------------------------------------------------------------------")


if __name__ == "__main__":
    
    X_train_orig, y_train_orig = load_data('train.csv')
    X_test, y_test = load_data('val.csv')


    scaler = StandardScaler()
    columns_to_scale_indices = [0, X_train_orig.shape[1] - 1] 
    scaler.fit(X_train_orig[:, columns_to_scale_indices])
    
    X_train_scaled = X_train_orig.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[:, columns_to_scale_indices] = scaler.transform(X_train_orig[:, columns_to_scale_indices])
    X_test_scaled[:, columns_to_scale_indices] = scaler.transform(X_test[:, columns_to_scale_indices])

    # Resampling the data 
    X_train_resampled, y_train_resampled = under_sample(X_train_scaled, y_train_orig)
    
    # Trying different models
    models = ["PCA + KNN", "Nueral Network"]  
    for model in models:
        if model == "Logistic Regression":
            ini_time = tm.time()
            y_test, y_pred, y_pred_prob = logistic_regression(X_train_resampled, y_train_resampled, X_test_scaled, y_test) 
            
        elif model == "Random Forrest":
            ini_time = tm.time()
            y_test, y_pred, y_pred_prob = random_forest(X_train_resampled, y_train_resampled, X_test_scaled, y_test)
        
        elif model == "Nueral Network":
            ini_time = tm.time()
            y_test, y_pred, y_pred_prob = neural_network(X_train_resampled, y_train_resampled, X_test_scaled, y_test)
        
        elif model == "KNN":
            ini_time = tm.time()
            y_test, y_pred, y_pred_prob = knn(X_train_resampled, y_train_resampled, X_test_scaled, y_test)
        
        elif model == "PCA + KNN":
            ini_time = tm.time()
            pca = PCA(n_components=15)  
            X_train_pca = pca.fit_transform(X_train_resampled)
            X_test_pca = pca.transform(X_test_scaled)
            y_test, y_pred, y_pred_prob = knn(X_train_pca, y_train_resampled, X_test_pca, y_test)
        
        # elif model == "Ensamble":
        #     y_test, y_pred, y_pred_prob = ensemble_model(X_train_resampled, y_train_resampled, X_test_scaled, y_test)
            
        print(f"\n-------------   {model} Results:   ----------------------")
        evaluate_model(y_pred, y_test)
        last_tm = tm.time()

        precision, recall, threshold = precision_recall_curve(y_test, y_pred_prob)
    
     # plotting the PR curve
        # plt.figure(figsize=(8, 6))
        # plt.plot(recall, precision, 'b-', label=model)
        # plt.xlabel('Recall')
        # plt.ylabel('Precision')
        # plt.title('Precision-Recall Curve')
        # plt.grid(True)
        # plt.legend()
        # plt.show()


        pr_compute(precision, recall, threshold)
        print(f"Time taken for {model}: {last_tm - ini_time:.2f} seconds")
        print("----------------------------------------------------------------------")



