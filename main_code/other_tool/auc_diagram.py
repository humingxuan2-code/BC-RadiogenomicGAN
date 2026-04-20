import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import os

# Read the CSV file
file_path = r'd:\pro\alt3.csv'
data = pd.read_csv(file_path)

# Filter out records with delete_status = 1
filtered_data = data[data['delete_status'] != 1]

# Define gene groups
genes = ['TP53', 'PIK3CK', 'TTN']

# Create figure with 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('ROC Curves for Gene Mutation Predictions')

# Store AUC values for display
auc_values = {}

# Process each gene
for i, gene in enumerate(genes):
    # Extract label and prediction columns
    label_col = f'{gene}_label'
    pred_col = f'{gene}_pre'
    
    # Get the data
    y_true = filtered_data[label_col]
    y_pred = filtered_data[pred_col]
    
    # Calculate ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    
    # Calculate AUC
    roc_auc = auc(fpr, tpr)
    auc_values[gene] = roc_auc
    
    # Plot ROC curve
    axes[i].plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC curve (AUC = {roc_auc:.2f})')
    axes[i].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                 label='Random classifier')
    axes[i].set_xlim([0.0, 1.0])
    axes[i].set_ylim([0.0, 1.05])
    axes[i].set_xlabel('False Positive Rate')
    axes[i].set_ylabel('True Positive Rate')
    axes[i].set_title(f'{gene} ROC Curve')
    axes[i].legend(loc="lower right")
    axes[i].grid(True)

# Adjust layout
plt.tight_layout()

# Save the figure
output_path = r'd:\pro\roc_curves.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')

# Print AUC values
print("AUC Values:")
for gene, auc_val in auc_values.items():
    print(f"{gene}: {auc_val:.4f}")

print(f"\nROC curves saved to: {output_path}")

# Show the plot
plt.show()