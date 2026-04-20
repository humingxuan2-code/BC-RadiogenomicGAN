import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import precision_score, recall_score, f1_score, precision_recall_curve

# 中文支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows
plt.rcParams['axes.unicode_minus'] = False

def find_optimal_threshold_with_plots(csv_path):
    # 读取数据
    df = pd.read_csv(csv_path)
    y_true = df['True_Label'].values
    y_prob = df['Predicted_Probability'].values

    # 1. 搜索阈值 0~1（步长 0.001）
    thresholds = np.arange(0.0, 1.001, 0.001)
    f1s, precisions, recalls = [], [], []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1s.append(f1_score(y_true, y_pred, zero_division=0))
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))

    best_idx = np.argmax(f1s)
    best_thr = thresholds[best_idx]
    best_f1 = f1s[best_idx]
    best_pre = precisions[best_idx]
    best_rec = recalls[best_idx]

    print("=== 最优阈值（F1 最大）===")
    print(f"Threshold : {best_thr:.4f}")
    print(f"Precision : {best_pre:.4f}")
    print(f"Recall    : {best_rec:.4f}")
    print(f"F1        : {best_f1:.4f}")

    # 2. 保存目录
    save_dir = os.path.join(os.path.dirname(csv_path), "plots")
    os.makedirs(save_dir, exist_ok=True)

    # 3. 图1：F1-Threshold 曲线
    plt.figure(figsize=(6, 4))
    plt.plot(thresholds, f1s, label='F1', color='g')
    plt.axvline(best_thr, color='r', linestyle='--', label=f'Optimal Thr={best_thr:.3f}')
    plt.title("F1 Score vs Threshold")
    plt.xlabel("Threshold")
    plt.ylabel("F1")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "f1_vs_threshold.png"), dpi=300)
    plt.close()

    # 4. 图2：Precision-Recall 曲线（带最优阈值点）
    precision_pr, recall_pr, thr_pr = precision_recall_curve(y_true, y_prob)
    # 把最优阈值映射到 PR 曲线上
    # 找到最接近最优阈值的 thr_pr 索引
    closest_idx = np.argmin(np.abs(thr_pr - best_thr))
    plt.figure(figsize=(6, 4))
    plt.plot(recall_pr, precision_pr, label='PR Curve')
    plt.scatter(recall_pr[closest_idx], precision_pr[closest_idx],
                color='red', zorder=5, label=f'Optimal Thr={best_thr:.3f}')
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "pr_curve_optimal.png"), dpi=300)
    plt.close()

    # 5. 图3：三指标随阈值变化
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, precisions, label='Precision')
    plt.plot(thresholds, recalls, label='Recall')
    plt.plot(thresholds, f1s, label='F1')
    plt.axvline(best_thr, color='k', linestyle='--', alpha=0.5, label=f'Optimal Thr={best_thr:.3f}')
    plt.title("Threshold Search")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "threshold_search_all.png"), dpi=300)
    plt.close()

    print(f"📊 三幅图已保存至：{save_dir}")

# 示例入口
if __name__ == "__main__":
    csv_file = r"D:\pro\BC_RadiogenomicGAN\CNN\result\only_generated_rmi\PIK3CA - 副本\inference_results.csv"
    find_optimal_threshold_with_plots(csv_file)