
import torch
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score,confusion_matrix

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Function to get the learning rate
def get_lr(opt):
    for param_group in opt.param_groups:
        return param_group['lr']


# Function to compute the loss value per batch of data
def loss_batch(loss_func, output, target, opt=None):

    loss = loss_func(output, target)  # get loss

    if opt is not None:
        opt.zero_grad()
        loss.backward()
        opt.step()

    return loss.item()


# Compute the loss value & performance metric for the entire dataset (epoch)
def loss_epoch(model, loss_function, dataset_dl, opt=None, num_classes=2):
    run_loss = 0.0
    
    # For metrics calculation
    all_y_true = []
    all_y_pred = []

    # Wrap the dataset_dl with tqdm for progress bar
    dataset_dl_with_progress = tqdm(dataset_dl, desc="Processing batches", leave=False)
    
    for xb, yb in dataset_dl_with_progress:
        # move batch to device
        xb = xb.to(device)
        yb = yb.to(device)
        
        # For multi-class, targets should be long type
        if num_classes > 2:
            yb = yb.long()
        else:
            yb = yb.unsqueeze(1).float()

        output = model(xb)  # get model output
        loss_b = loss_batch(loss_function, output, yb, opt)  # get loss per batch
        run_loss += loss_b  # update running loss

        # Collect predictions and true labels for metrics calculation
        all_y_true.extend(yb.cpu().detach().numpy())
        all_y_pred.extend(output.cpu().detach().numpy())
            
        dataset_dl_with_progress.set_postfix({
            'loss': f'{loss_b:.4f}'
        })

    loss = run_loss / float(len(dataset_dl))  # average loss per batch
    # print(all_y_pred)
    # Calculate AUC, sensitivity, and specificity
    metrics = calculate_metrics(all_y_true, all_y_pred, num_classes)
    
    return loss, metrics

def calculate_metrics(y_true, y_pred, num_classes=2):
    """
    Calculate AUC, sensitivity, and specificity for binary or multi-class classification
    """
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    if num_classes > 2:
        # Multi-class classification
        # Convert predictions to class labels (highest probability class)
        if y_pred.ndim > 1:
            y_pred_class = np.argmax(y_pred, axis=1)
        else:
            y_pred_class = (y_pred > 0.5).astype(int)
        
        # Flatten true labels if needed
        if y_true.ndim > 1:
            y_true = y_true.flatten()
            
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred_class)
        # For multi-class, we use macro averaging for sensitivity/recall and specificity approximation
        sensitivity = recall_score(y_true, y_pred_class, average='macro', zero_division=0)
        specificity = multiclass_specificity(y_true, y_pred_class,)
        precision = precision_score(y_true, y_pred_class, average='macro', zero_division=0)
        f1 = f1_score(y_true, y_pred_class, average='macro', zero_division=0)
        # AUC for multi-class
        try:
            auc = roc_auc_score(y_true, y_pred, multi_class='ovr') if len(np.unique(y_true)) > 1 else 0.0
        except:
            auc = 0.0
            
        return {
            'auc': auc,
            'sensitivity': sensitivity,
            'specificity': specificity, 
            'accuracy': accuracy, 
            'precision': precision,
            'f1': f1
        }
    else:
        # Binary classification
        # Flatten arrays if needed
        if y_true.ndim > 1:
            y_true = y_true.flatten()
        if y_pred.ndim > 1:
            y_pred = y_pred.flatten()
            
        # Convert predictions to binary labels
        y_pred_binary = (y_pred > 0.5).astype(int)
        
        # Calculate metrics using sklearn
        sensitivity = recall_score(y_true, y_pred_binary, zero_division=0)
        precision = precision_score(y_true, y_pred_binary, zero_division=0)
        f1 = f1_score(y_true, y_pred_binary, zero_division=0)
        specificity = recall_score(1 - y_true, 1 - y_pred_binary, zero_division=0)  # Specificity = recall of negative class
        
        # Calculate AUC
        try:
            auc = roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.0
        except:
            auc = 0.0
        
        return {
            'auc': auc,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision': precision,
            'f1': f1
        }
    



def multiclass_specificity(y_true, y_pred):
    """
    Compute specificity for multi-class classification.
    average: 'macro'
    """
    classes = np.unique(y_true)
    specificities = []
    
    for cls in classes:
        # Treat current class as positive, others as negative
        y_true_binary = (y_true == cls).astype(int)
        y_pred_binary = (y_pred == cls).astype(int)
        
        tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred_binary, labels=[0,1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificities.append(specificity)

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    
        # Print confusion matrix for each class
        print(f"Class {cls} Confusion Matrix:TN: {tn:4d}  FP: {fp:4d} FN: {fn:4d}  TP: {tp:4d} Specificity: {specificity:.4f} Sensitivity: {sensitivity:.4f}")

    return np.mean(specificities)