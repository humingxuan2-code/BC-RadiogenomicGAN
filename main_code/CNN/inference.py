import torch
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, ToTensor, Normalize
from torchsummary import summary
from helper import *
from tqdm import trange,tqdm
from ignite.engine import *
import os
from ignite.contrib.metrics import *
import seaborn as sns; sns.set(style='whitegrid')
from sklearn.metrics import precision_recall_curve, auc
from decimal import *
from model.ImageDataset import ImageDataset,transform
from model.CNN import CNN3D
import random
import argparse
import math
from sklearn.metrics import roc_auc_score

# Seed
seed = 123
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

def subtype(subtype):
    """
    将subtype字符串按逗号分割成数组，并返回一个字典，key为分割的subtype，值为索引
    """
    if not subtype:
        return {}
    
    subtypes = subtype.split(',')
    return {subtype.strip(): index for index, subtype in enumerate(subtypes)}

parser = argparse.ArgumentParser(description='CNN Inference')
parser.add_argument('--test_data', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\mutation\test_subtype_no_real_without_distortion2.csv',help='Path to the testing data CSV file')
parser.add_argument('--test_image', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\rmi_data_real_generate',help = 'Path to the directory of testing MRIs')
parser.add_argument('--gene', type=str, default='subtype',help='Name of the gene for analysis')
parser.add_argument('--weight_path', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\result2\real_and generated\subtype\weights.pt', help='Path to the trained model weights')
parser.add_argument('--result_save_dir', type=str, default=r'D:\pro\BC_RadiogenomicGAN\CNN\result2\real_and generated\subtype', help='Path to save results')
parser.add_argument('--num_classes', type=int, default=4, help='Number of classes for classification (default: 1 for binary)')
parser.add_argument('--subtype_mapping', type=subtype, default='Her2,Basal,LumA,LumB', help='num_classes>2时需要定义亚型对应关系')

args = parser.parse_args()

test_data = pd.read_csv(args.test_data)
test_dataset = ImageDataset(test_data, transform=transform, img_dir=args.test_image, gene=args.gene, mapping=args.subtype_mapping if args.gene == 'subtype' else None)

test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

''' inference '''
cnn = CNN3D(num_classes=args.num_classes)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = cnn.to(device)
cnn.load_state_dict(torch.load(args.weight_path))
os.makedirs(args.result_save_dir, exist_ok=True)

def inference(model, dataset, device, num_classes=1):
    len_data = len(dataset)
    y_out = torch.zeros(len_data, num_classes) if num_classes > 2 else torch.zeros(len_data, 1)  # initialize output tensor on CPU
    y_gt = np.zeros((len_data,1), dtype="uint8")  # initialize ground truth on CPU
    model = model.to(device)  # move model to device
    model.eval()

    with torch.no_grad():
        for i in tqdm(range(len_data)):
            x, y = dataset[i]
            y_gt[i][0] = y
            output = model(x.unsqueeze(0).to(device))
            if num_classes > 2:
                y_out[i] = torch.softmax(output, dim=1)
            else:
                y_out[i] = output

    return y_out.numpy(), y_gt

# inference_outputs = inference(cnn, test_dataset, device, num_classes=args.num_classes)
predictions, true = inference(cnn, test_dataset, device, num_classes=args.num_classes)

''' AUC_ROC IMPLEMENTATION'''

def eval_step (engine, batch):
    return batch

evaluator = Engine(eval_step)

# manual_seed(666)

if args.num_classes > 2:
    # For multi-class, we calculate AUC manually since ignite's ROC_AUC has issues with multi-class
    try:
        auc_score = roc_auc_score(true, predictions, multi_class='ovr')
        print(f'Multi-class AUC (OVR): {auc_score}')
    except Exception as e:
        print(f'Error calculating multi-class AUC: {e}')
        auc_score = 0.0
else:
    # For binary classification
    roc_auc = ROC_AUC()
    roc_auc.attach(evaluator, 'roc_auc')
    y_pred = torch.tensor(predictions)
    y_true = torch.tensor(true)
    state = evaluator.run([[y_pred, y_true]])
    print(f'auc:{state.metrics["roc_auc"]}')

def plot_roc_curve(y_true, y_score, num_classes=1, subtype_mapping=None):
    if num_classes > 2:
        # Multi-class ROC curve
        from sklearn.metrics import roc_curve, auc
        from itertools import cycle
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        n_classes = num_classes
        # Convert to one-hot encoding if needed
        y_true_onehot = np.eye(n_classes)[y_true.flatten()]
        
        # Create reverse mapping from index to subtype name
        if subtype_mapping:
            # subtype_mapping is a dict like {'Her2': 0, 'Basal': 1, 'LumA': 2, 'LumB': 3}
            # Create reverse mapping {0: 'Her2', 1: 'Basal', 2: 'LumA', 3: 'LumB'}
            reverse_mapping = {v: k for k, v in subtype_mapping.items()}
        else:
            reverse_mapping = {i: f"Class {i}" for i in range(n_classes)}
        
        # Compute ROC curve and ROC area for each class
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_onehot[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Compute micro-average ROC curve and ROC area
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true_onehot.ravel(), y_score.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Plot ROC curves
        plt.figure(figsize=(8, 6))
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red'])
        for i, color in zip(range(n_classes), colors):
            class_name = reverse_mapping.get(i, f"Class {i}")
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'{class_name} (AUC = {roc_auc[i]:.4f})')
        
        plt.plot(fpr["micro"], tpr["micro"],
                label=f'Micro-average (AUC = {roc_auc["micro"]:.4f})',
                color='deeppink', linestyle=':', linewidth=4)
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guess')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Multi-class ROC Curve')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(args.result_save_dir, "AUC.png"))
        plt.clf()
    else:
        # Binary classification ROC curve
        # Sort scores and labels by descending score
        scores, labels = zip(*sorted(zip(y_score.flatten(), y_true.flatten()), reverse=True))
        num_positives = sum(labels)
        num_negatives = len(labels) - num_positives

        # Calculate true positive rate (TPR) and false positive rate (FPR) at each threshold
        tpr_list = []
        fpr_list = []
        for i in range(len(scores)):
            tp = sum(labels[:i])
            fp = i - tp
            tpr_list.append(tp / num_positives)
            fpr_list.append(fp / num_negatives)

        # Plot ROC curve
        getcontext().prec = 1

        AUC = "{:.4f}".format(state.metrics['roc_auc'])

        plt.plot(fpr_list, tpr_list, label= 'ROC Curve (AUC = ' + AUC + ")")
        plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.savefig(os.path.join(args.result_save_dir,"AUC.png"))
        plt.clf()

if args.num_classes > 2:
    plot_roc_curve(true, predictions, num_classes=args.num_classes, subtype_mapping=args.subtype_mapping)
else:
    plot_roc_curve(true, predictions, num_classes=args.num_classes)

''' Precision AUC '''

if args.num_classes > 2:
    # For multi-class, we compute precision-recall for each class
    from sklearn.metrics import precision_recall_curve, auc
    from sklearn.preprocessing import label_binarize
    from itertools import cycle
    
    # Binarize the output
    y_true_bin = label_binarize(true, classes=[0, 1, 2, 3])
    n_classes = y_true_bin.shape[1]
    
    # Compute Precision-Recall and plot curve for each class
    precision = dict()
    recall = dict()
    average_precision = dict()
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i],
                                                            predictions[:, i])
        average_precision[i] = auc(recall[i], precision[i])
    
    # Compute micro-average PR curve and PR area
    precision["micro"], recall["micro"], _ = precision_recall_curve(y_true_bin.ravel(),
        predictions.ravel())
    average_precision["micro"] = auc(recall["micro"], precision["micro"])
    
    print(f"Average precision score, micro-averaged over all classes: {average_precision['micro']:.4f}")
    
    # Plot PR curve
    colors = cycle(['navy', 'turquoise', 'darkorange', 'cornflowerblue', 'red'])
    plt.figure(figsize=(7, 8))
    f_scores = np.linspace(0.2, 0.8, num=4)
    lines = []
    labels = []
    for f_score in f_scores:
        x = np.linspace(0.01, 1)
        y = f_score * x / (2 * x - f_score)
        l, = plt.plot(x[y >= 0], y[y >= 0], color='gray', alpha=0.2)
        plt.annotate('f1={0:0.1f}'.format(f_score), xy=(0.9, y[45] + 0.02))
    
    lines.append(l)
    labels.append('Iso-f1 curves')
    l, = plt.plot(recall["micro"], precision["micro"], color='gold', lw=2)
    lines.append(l)
    labels.append(f'Micro-average (AUC = {average_precision["micro"]:.4f})')
    
    # Create reverse mapping from index to subtype name for PR curve
    if args.subtype_mapping:
        reverse_mapping = {v: k for k, v in args.subtype_mapping.items()}
    else:
        reverse_mapping = {i: f"Class {i}" for i in range(n_classes)}
        
    for i, color in zip(range(n_classes), colors):
        class_name = reverse_mapping.get(i, f"Class {i}")
        l, = plt.plot(recall[i], precision[i], color=color, lw=2)
        lines.append(l)
        labels.append(f'{class_name} (AUC = {average_precision[i]:.4f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Multi-class Precision-Recall Curve')
    
    # Adjust legend position and size
    plt.legend(lines, labels, loc='lower right', bbox_to_anchor=(1.0, 0.0), prop=dict(size=10))
    
    # Adjust subplot parameters to prevent legend clipping
    plt.subplots_adjust(right=0.8)
    
    plt.savefig(os.path.join(args.result_save_dir,"AUPRC.png"), bbox_inches='tight')
    plt.clf()
else:
    # Binary classification
    from sklearn.metrics import precision_recall_curve, auc

    precision, recall, thresholds = precision_recall_curve(true, predictions)
    auprc = auc(recall, precision)
    print(f"AUPRC: {auprc:.4f}")

    plt.plot(recall, precision, label = f'Precision-Recall Curve (AUC = {auprc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.ylim(0.0, 1.05)
    plt.title(f'Precision-Recall Curve')
    plt.legend()
    plt.savefig(os.path.join(args.result_save_dir,"AUPRC.png"))
    plt.clf()

# 生成结果CSV文件
result_df = pd.DataFrame({
    'ID': test_data['ID'],
    'True_Label': test_data[args.gene],
})

# Add predicted probabilities for each class
if args.num_classes > 2:
    for i in range(args.num_classes):
        result_df[f'Predicted_Probability_Class_{i}'] = predictions[:, i]
else:
    result_df['Predicted_Probability'] = predictions.flatten()

# 保存结果到CSV文件
result_df.to_csv(os.path.join(args.result_save_dir,'inference_results.csv'), index=False)
print("Results saved to inference_results.csv")