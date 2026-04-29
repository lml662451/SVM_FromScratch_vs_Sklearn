from sklearn import svm
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

iris = load_iris()
dataArr = iris.data[50:150,2:4]
labelArr = [1 if x == 1 else -1 for x in iris.target[50:150]]

train_data, test_data, train_labels, test_labels = train_test_split(dataArr,labelArr,test_size=0.2,random_state=23)

def SVM(kernel, ax=None, long_title=True, support_vectors=True):
    classifier = svm.SVC(kernel=kernel,gamma=2).fit(train_data,train_labels)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    x_min, x_max = train_data[:, 0].min() - 0.5, train_data[:, 0].max() + 0.5
    y_min, y_max = train_data[:, 1].min() - 0.5, train_data[:, 1].max() + 0.5
    ax.set(xlim=(x_min, x_max), ylim=(y_min, y_max))

    common_params = {'estimator': classifier, 'X': train_data, 'ax': ax,'grid_resolution': 300}
    DecisionBoundaryDisplay.from_estimator(
        **common_params,
        response_method="predict",
        plot_method="pcolormesh",
        alpha=0.3,
    )
    DecisionBoundaryDisplay.from_estimator(
        **common_params,
        response_method="decision_function",
        plot_method="contour",
        levels=[-1, 0, 1],
        colors=["k", "k", "k"],
        linestyles=["--", "--", "--"],
    )

    if support_vectors:
        ax.scatter(
            classifier.support_vectors_[:, 0],
            classifier.support_vectors_[:, 1],
            s=150,
            facecolors="none",
            edgecolors="k",
        )

    scatter = ax.scatter(train_data[:, 0], train_data[:, 1], c=train_labels, s=30, edgecolors='k')
    legend_elements = scatter.legend_elements()
    ax.legend(handles=legend_elements[0], labels=['Versicolor', 'Virginica'], loc='upper right')

    ax.set_xlabel('Sepal length')
    ax.set_ylabel('Sepal width')

    if long_title:
        ax.set_title(f" Decision boundaries of {kernel} kernel in SVC")
    else:
        ax.set_title(kernel)

    if ax is None:
        plt.show()

if __name__ == '__main__':
    SVM('rbf', long_title=True)
    plt.tight_layout()
    plt.show()

    classifier = svm.SVC(kernel='rbf', gamma=2).fit(train_data, train_labels)
    result = classifier.predict(test_data)
    confusion_matrix_SVM = confusion_matrix(test_labels, result)
    print(f'预测结果：{result}')
    print(f'混淆矩阵：{confusion_matrix_SVM}')
    print(f'精确率：{precision_score(test_labels, result)}')
    print(f'召回率：{recall_score(test_labels, result)}')
    print(f'F1值：{f1_score(test_labels, result)}')
