
# 绘制混淆矩阵
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 原始标签和自定义标签的映射
label_mapping = {
    0: "C1",1: "C2",2: "C3",3: "C4",4: "C5"
}

if __name__=='__main__':

    # 加载保存的数组
    true_labels = np.load('true.npy')
    predicted_labels = np.load('pred.npy')
    # 混淆矩阵
    confusion_mat = confusion_matrix(true_labels, predicted_labels)

    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8), dpi=300)
    sns.heatmap(confusion_mat,  xticklabels=label_mapping.values(), yticklabels=label_mapping.values(),annot=True, fmt='d', cmap='viridis')
    # plt.xlabel('Predicted Labels')
    # plt.ylabel('True Labels')
    # plt.title('Confusion Matrix')
    plt.show()
