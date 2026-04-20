import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
import numpy as np
import matplotlib.pyplot as plt

def calculate_metrics_comprehensive(csv_file_path, optimal_method='f1'):
    """
    Calculate metrics for binary classification predictions.
    
    Parameters:
    csv_file_path (str): Path to the CSV file with predictions
    optimal_method (str): Method to determine optimal threshold ('f1' or 'youden')
    """
    # Read the CSV file
    df = pd.read_csv(csv_file_path)
    
    # True labels and predicted probabilities
    y_true = df['True_Label']
    y_prob = df['Predicted_Probability']
    
    # Convert probabilities to binary predictions (threshold = 0.5)
    y_pred = (y_prob >= 0.022).astype(int)
    
    # Calculate metrics with threshold = 0.022
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Calculate AUC
    try:
        auc = roc_auc_score(y_true, y_prob)
    except:
        auc = "Unable to calculate (only one class present in y_true)"
    
    # Display results
    print("Metrics Calculation Results (threshold = 0.022):")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"AUC: {auc}")
    
    # Display confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix (threshold = 0.022):")
    print(cm)
    
    # Find optimal threshold based on F1 score
    thresholds = np.arange(0.0, 1.01, 0.01)
    f1_scores = []
    
    for threshold in thresholds:
        y_pred_thresh = (y_prob >= threshold).astype(int)
        f1_scores.append(f1_score(y_true, y_pred_thresh, zero_division=0))
    
    f1_optimal_idx = np.argmax(f1_scores)
    f1_optimal_threshold = thresholds[f1_optimal_idx]
    f1_optimal_score = f1_scores[f1_optimal_idx]
    
    # Calculate metrics at F1-optimal threshold
    y_pred_f1_optimal = (y_prob >= f1_optimal_threshold).astype(int)
    f1_optimal_precision = precision_score(y_true, y_pred_f1_optimal, zero_division=0)
    f1_optimal_recall = recall_score(y_true, y_pred_f1_optimal, zero_division=0)
    f1_optimal_f1 = f1_score(y_true, y_pred_f1_optimal, zero_division=0)
    
    print(f"\nOptimal Threshold (F1 maximization): {f1_optimal_threshold:.4f}")
    print(f"Optimal F1 Score: {f1_optimal_score:.4f}")
    print(f"Precision at F1-optimal threshold: {f1_optimal_precision:.4f}")
    print(f"Recall at F1-optimal threshold: {f1_optimal_recall:.4f}")
    
    # Find optimal threshold based on Youden's J statistic
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    youden_j = tpr - fpr
    youden_idx = np.argmax(youden_j)
    youden_threshold = roc_thresholds[youden_idx]
    youden_j_max = youden_j[youden_idx]
    
    # Calculate metrics at Youden's threshold
    y_pred_youden = (y_prob >= youden_threshold).astype(int)
    youden_precision = precision_score(y_true, y_pred_youden, zero_division=0)
    youden_recall = recall_score(y_true, y_pred_youden, zero_division=0)
    youden_f1 = f1_score(y_true, y_pred_youden, zero_division=0)
    
    print(f"\nOptimal Threshold (Youden's J maximization): {youden_threshold:.4f}")
    print(f"Youden's J statistic: {youden_j_max:.4f}")
    print(f"Precision at Youden's threshold: {youden_precision:.4f}")
    print(f"Recall at Youden's threshold: {youden_recall:.4f}")
    print(f"F1 Score at Youden's threshold: {youden_f1:.4f}")
    
    # Use selected method for final metrics
    if optimal_method.lower() == 'youden':
        optimal_threshold = youden_threshold
        final_precision = youden_precision
        final_recall = youden_recall
        final_f1 = youden_f1
        method_name = "Youden's J maximization"
    else:  # default to F1
        optimal_threshold = f1_optimal_threshold
        final_precision = f1_optimal_precision
        final_recall = f1_optimal_recall
        final_f1 = f1_optimal_f1
        method_name = "F1 maximization"
    
    print(f"\nSelected Optimal Threshold Method: {method_name}")
    print(f"Selected Optimal Threshold: {optimal_threshold:.4f}")
    print(f"Precision (selected method): {final_precision:.4f}")
    print(f"Recall (selected method): {final_recall:.4f}")
    print(f"F1 Score (selected method): {final_f1:.4f}")
    
    # Additional information
    print(f"\nData Summary:")
    print(f"Total samples: {len(df)}")
    print(f"True positives: {y_true.sum()}")
    print(f"True negatives: {(y_true == 0).sum()}")
    print(f"Mean predicted probability: {y_prob.mean():.4f}")
    print(f"Min predicted probability: {y_prob.min():.4f}")
    print(f"Max predicted probability: {y_prob.max():.4f}")
    
    return precision, recall, f1

if __name__ == "__main__":
    csv_path = r"D:\pro\BC_RadiogenomicGAN\CNN\result\820_005_with_weight_real_alt5_3\TP53\inference_results.csv"
    # Change this to 'youden' to use Youden's J statistic method
    optimal_method = 'youden'  # or 'youden'
    calculate_metrics_comprehensive(csv_path, optimal_method)