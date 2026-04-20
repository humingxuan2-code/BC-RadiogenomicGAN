import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import os

def calculate_sample_auc_contribution(y_true, y_scores, index):
    """
    Calculate a sample's contribution to the AUC score.
    
    Parameters:
    y_true: array-like, true labels
    y_scores: array-like, predicted scores
    index: int, index of the sample to evaluate
    
    Returns:
    contribution: float, contribution of the sample to AUC
    """
    # Calculate AUC with all samples
    full_auc = roc_auc_score(y_true, y_scores)
    
    # Calculate AUC without the specified sample
    y_true_wo_sample = np.delete(y_true, index)
    y_scores_wo_sample = np.delete(y_scores, index)
    
    # Check if we still have both classes
    if len(np.unique(y_true_wo_sample)) < 2:
        # If removing the sample results in only one class, 
        # the AUC is undefined, so we'll treat it as 0.5 (random)
        reduced_auc = 0.5
    else:
        reduced_auc = roc_auc_score(y_true_wo_sample, y_scores_wo_sample)
    
    # The contribution is the difference
    contribution = full_auc - reduced_auc
    
    return contribution

def main():
    # Directory containing the CSV files
    data_dir = 'd:/pro/shuj'
    
    # Get all CSV files in the directory
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    # Dictionary to store dataframes
    dfs = {}
    
    # Read all CSV files
    for csv_file in csv_files:
        task_name = csv_file.replace('.csv', '')
        df = pd.read_csv(os.path.join(data_dir, csv_file))
        dfs[task_name] = df
    
    # Get all unique IDs from all dataframes
    all_ids = set()
    for df in dfs.values():
        all_ids.update(df['ID'].tolist())
    all_ids = sorted(list(all_ids))
    
    # Create the results dataframe
    results = pd.DataFrame({'ID': all_ids})
    
    # Calculate contributions for each task
    for task_name, df in dfs.items():
        print(f"Processing task: {task_name}")
        
        # Create a mapping from ID to index for this task
        id_to_index = {row['ID']: i for i, row in df.iterrows()}
        
        # Initialize contributions with '/' (unmatched)
        contributions = ['/' for _ in range(len(all_ids))]
        
        y_true = df['True_Label'].values
        y_scores = df['Predicted_Probability'].values
        
        # Calculate contribution for each sample that exists in this task
        for i, id_val in enumerate(all_ids):
            if id_val in id_to_index:
                index = id_to_index[id_val]
                contribution = calculate_sample_auc_contribution(y_true, y_scores, index)
                contributions[i] = contribution
        
        # Add contributions to results
        results[task_name] = contributions
    
    # Save results to CSV
    output_path = 'd:/pro/sample_auc_contributions.csv'
    results.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")
    
    # Display first few rows
    print("\nFirst 10 rows of results:")
    print(results.head(10))

if __name__ == "__main__":
    main()