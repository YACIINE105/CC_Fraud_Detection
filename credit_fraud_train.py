import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from credit_fraud_utils_data import over_sample, under_sample, under_over_sample
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.neighbors import KNeighborsClassifier





# function to load data from a CSV file
def load_data(file_path):
    data = np.loadtxt(file_path, delimiter=',', skiprows=1)
    X = data[:, :-1]  
    y = data[:, -1]   
    return X, y



# Corrected By AI
# def data_preprocessing(X, y, method):
#     # Perform resampling (your existing logic is correct)
#     if method == 'over':
#         X_resampled, y_resampled = over_sample(X, y)
#     elif method == 'under':
#         X_resampled, y_resampled = under_sample(X, y)
#     elif method == 'under_over':
#         X_resampled, y_resampled = under_over_sample(X, y)
#     else:
#         # It's good practice to return something or handle the original data
#         # if no method is chosen, but raising an error is also fine.
#         X_resampled, y_resampled = X, y 
#         print("Warning: No sampling method chosen. Proceeding with original data.")

#     # # --- The Correction is Here ---
    
#     # # Initialize the scaler
#     # scaler = StandardScaler()
    
#     # # Identify the column indices to scale
#     # columns_to_scale_indices = [0, X_resampled.shape[1] - 1] # Time and Amount

#     # # Use fit_transform to learn and apply the scaling in one step
#     # X_resampled[:, columns_to_scale_indices] = scaler.fit_transform(
#     #     X_resampled[:, columns_to_scale_indices]
#     # )
#     test  = np.loadtxt('val.csv', skiprows=1, delimiter=',')
#     X_test, y_test =  test[:, :-1], test[:, -1]
#     # # Scale the test data using the same scaler
#     # X_test[:, columns_to_scale_indices] = scaler.transform(
#     #     X_test[:, columns_to_scale_indices]
#     # )
#     return X_resampled, y_resampled, X_test, y_test



def logistic_regression(X, y, X_test, y_test):
    

    model = LogisticRegression()

    model.fit(X, y)


    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]  

    # # Print evaluation metrics
    # print("--- Confusion Matrix ---")
    # print(confusion_matrix(y_test, y_pred))
    
    # print("\n--- Classification Report ---")
    # print(classification_report(y_test, y_pred))

    # # --- Calculate and Print F1-Score Separately ---
    
    # # Calculate F1-score for the positive class (fraud, labeled as 1)
    # # This is the most common one to look at for fraud detection.
    # f1 = f1_score(y_test, y_pred) 

    # print("********************************************************************")    
    # print(f"\nF1-Score (for the positive class): {f1:.4f}")
    # print("********************************************************************")
    return y_test , y_pred, y_pred_prob



def random_forest(X, y, X_test, y_test):

# Initialize the RandomForestClassifier instead of LogisticRegression
# n_estimators=100 means it will build 100 decision trees.
# random_state=42 ensures the results are reproducible.
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    # Train the model (this part is exactly the same)
    model.fit(X, y)

    # Make predictions (this part is also the same)
    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]  # Probability estimates for the positive class

    # # Print evaluation metrics (no changes here)
    # print("--- Confusion Matrix ---")
    # print(confusion_matrix(y_test, y_pred))

    # print("\n--- Classification Report ---")
    # print(classification_report(y_test, y_pred))

    # f1 = f1_score(y_test, y_pred) 

    # print("********************************************************************")    
    # print(f"\nF1-Score (for the positive class): {f1:.4f}")
    # print("********************************************************************")
    return y_test , y_pred, y_pred_prob



def neural_network(X, y, X_test, y_test):
    model = MLPClassifier(hidden_layer_sizes=(50, 30, 10), max_iter=1000, random_state=42)
    model.fit(X, y)
    y_pred= model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]  # Probability estimates for the positive class

    return y_test , y_pred, y_pred_prob



def ensemble_model(X, y, X_test, y_test):
    model = VotingClassifier(estimators=[
        ('lr', LogisticRegression()),
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ('nn', MLPClassifier(hidden_layer_sizes=(50, 30, 10), max_iter=1000, random_state=42))
    ], voting='hard')
    model.fit(X, y)
    y_pred= model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]  # Probability estimates for the positive class

    return y_test , y_pred, y_pred_prob


def knn(X, y, x_test, y_test):
    model = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    model.fit(X, y)
    y_pred= model.predict(x_test)
    y_pred_prob = model.predict_proba(x_test)[:, 1]  

    return y_test , y_pred, y_pred_prob



if __name__ == "__main__":
    # Step 1: Load the original, separate datasets
    X_train_orig, y_train_orig = load_data('train.csv')
    X_test, y_test = load_data('val.csv')
    # X_train_orig, X_test, y_train_orig, y_test = train_test_split(X_train_orig, y_train_orig, test_size=0.2, random_state=42)

    # Step 2: Scale the features
    scaler = StandardScaler()
    columns_to_scale_indices = [0, X_train_orig.shape[1] - 1] # Time and Amount

    # Fit the scaler ONLY on the original training data
    scaler.fit(X_train_orig[:, columns_to_scale_indices])

    # Transform BOTH the training and test sets using the fitted scaler
    X_train_scaled = X_train_orig.copy() # Make a copy to avoid modifying the original
    X_test_scaled = X_test.copy()
    
    X_train_scaled[:, columns_to_scale_indices] = scaler.transform(
        X_train_orig[:, columns_to_scale_indices]
    )
    X_test_scaled[:, columns_to_scale_indices] = scaler.transform(
        X_test[:, columns_to_scale_indices]
    )

    X_train_resampled, y_train_resampled = under_sample(X_train_scaled, y_train_orig)
    y_test, y_pred =logistic_regression(X_train_resampled, y_train_resampled, X_test_scaled, y_test)
    from credit_fraud_utils_eval import evaluate_model
    evaluate_model(y_test, y_pred)
    # random_forest(X_train_resampled, y_train_resampled, X_test_scaled, y_test)

    
