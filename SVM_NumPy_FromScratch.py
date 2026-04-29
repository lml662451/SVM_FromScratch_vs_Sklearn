import matplotlib
import numpy as np
from numpy import *
from time import sleep
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.base import BaseEstimator

def loadDataSet(fileName):
    datamat = [];labelmat = []
    fr = open(fileName)
    for line in fr:
        lineArr = line.strip().split('\t')
        datamat.append([float(lineArr[0]),float(lineArr[1])])
        labelmat.append(float(lineArr[2]))
    return datamat,labelmat

def selectJrand(i,m):
    j = i
    while (j == i):
        j = int(random.uniform(0,m))
    return j

def clipAlpha(aj,H,L):
    if aj > H:
        aj = H
    if L > aj:
        aj = L
    return aj

def K(x1,x2,kernel,gamma):
    if kernel == 'linear':
        return np.dot(x1,x2),kernel
    elif kernel == 'rbf':
        diff = x1 - x2
        return np.exp(-gamma * np.dot(diff,diff)),kernel,gamma
    else:
        raise ValueError('Invalid kernel specified')

class mySVM(BaseEstimator):
    def __init__(self,train_data,train_labels,b,alphas,kernel,gamma=10):
        self.train_data = train_data
        self.train_labels = train_labels
        self.b = b
        self.alphas = alphas
        self.kernel = kernel
        self.gamma = gamma
        self._estimator_type = 'classifier'

    def fit(self,X,y):
        self.train_data = X
        self.train_labels = y
        self.is_fitted_ = True
        return self

    def SMO(self,dataMatln, classLabels, C, toler, maxiter, kernel='rbf', gamma=10):
        datamat = mat(dataMatln);
        labelmat = mat(classLabels).transpose()
        b = 0;
        m, n = shape(datamat)
        alphas = mat(zeros((m, 1)))
        iter = 0

        kernel_matrix = mat(zeros((m, m)))
        for i in range(m):
            for j in range(m):
                if kernel == 'linear':
                    kernel_matrix[i, j] = datamat[i, :] * datamat[j, :].T
                elif kernel == 'rbf':
                    diff = datamat[i,:] - datamat[j,:]
                    kernel_matrix[i, j] = exp(-gamma * (diff * diff.T))

        while (iter < maxiter):
            alphapairschanged = 0
            for i in range(m):
                fxi = float(multiply(alphas, labelmat).T * kernel_matrix[:, i]) + b
                ei = fxi - float(labelmat[i])
                if ((labelmat[i] * ei < -toler) and (alphas[i] < C)) or (
                        (labelmat[i] * ei > toler) and (alphas[i] > 0)):
                    j = selectJrand(i, m)
                    fxj = float(multiply(alphas, labelmat).T * kernel_matrix[:, j]) + b
                    ej = fxj - float(labelmat[j])
                    alphaiold = alphas[i].copy();
                    alphajold = alphas[j].copy();
                    if (labelmat[i] != labelmat[j]):
                        L = max(0, alphas[j] - alphas[i])
                        H = min(C, C + alphas[j] - alphas[i])
                    else:
                        L = max(0, alphas[j] + alphas[i] - C)
                        H = min(C, alphas[j] + alphas[i])
                    if H == L:
                        print('H == L')
                        continue
                    eta = 2.0 * kernel_matrix[i, j] - kernel_matrix[i, i] - kernel_matrix[j, j]
                    if eta >= 0:
                        print('eta >= 0')
                        continue
                    alphas[j] -= labelmat[j] * (ei - ej) / eta
                    alphas[j] = clipAlpha(alphas[j], H, L)
                    if (abs(alphas[j] - alphajold) < 0.00001):
                        print('j not moving enough')
                        continue
                    alphas[i] += labelmat[i] * labelmat[j] * (alphajold - alphas[j])
                    b1 = b - ei - labelmat[i] * (alphas[i] - alphaiold) * kernel_matrix[i, i] - labelmat[j] \
                         * (alphas[j] - alphajold) * kernel_matrix[i, j]
                    b2 = b - ej - labelmat[i] * (alphas[i] - alphaiold) * kernel_matrix[i, j] - labelmat[j] \
                         * (alphas[j] - alphajold) * kernel_matrix[j, j]
                    if (0 < alphas[i] < C):
                        b = b1
                    elif (0 < alphas[j] < C):
                        b = b2
                    else:
                        b = (b1 + b2) / 2.0
                    alphapairschanged += 1
                    print('iter: %d i:%d, pairs changed %d' % (iter, i, alphapairschanged))

            if (alphapairschanged == 0):
                iter += 1
            else:
                iter = 0
            print('iteration number: %d' % iter)
        return b, alphas

    def predict(self,x):
        train_data = np.array(self.train_data)
        train_labels = np.array(self.train_labels).flatten()
        alphas = np.array(self.alphas).flatten()
        b = self.b
        x = np.array(x)
        result = []
        for x in x:
            if self.kernel == 'linear':
                kx = train_data @ x
            elif self.kernel == 'rbf':
                diff = train_data - x
                kx = np.exp(-self.gamma * np.sum(diff ** 2,axis=1))
            else:
                raise ValueError(f"Unknown kernel: {self.kernel}")
            fx = np.sum(alphas * train_labels * kx) + b
            result.append(1 if fx >= 0 else -1)
        return np.array(result)

    def decision_function(self,x):
        train_data = np.array(self.train_data)
        train_labels = np.array(self.train_labels).flatten()
        alphas = np.array(self.alphas).flatten()
        b = self.b
        x = np.array(x)
        result = []
        for x in x:
            if self.kernel == 'linear':
                kx = train_data @ x
            elif self.kernel == 'rbf':
                diff = train_data - x
                kx = np.exp(-self.gamma * np.sum(diff ** 2,axis=1))
            else:
                raise ValueError(f"Unknown kernel: {self.kernel}")
            fx = np.sum(alphas * train_labels * kx) + b
            result.append(fx)
        result = np.array(result).reshape(-1,1)
        return np.hstack([-result, result])

def plotSVM(classifier,X,y, ax=None, long_title=True, support_vectors=True):
    if ax is None:
        _,ax = plt.subplots(figsize=(6,5))
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    ax.set(xlim=(x_min, x_max), ylim=(y_min, y_max))

    common_params = {'estimator':classifier,'X':X,'ax':ax,'grid_resolution':300}
    DecisionBoundaryDisplay.from_estimator(
        ** common_params,
        response_method='predict',
        plot_method='pcolormesh',
        alpha=0.3,
        )

    DecisionBoundaryDisplay.from_estimator(
        **common_params,
        response_method='decision_function',
        plot_method='contour',
        levels=[-1,0,1],
        colors=['k','k','k'],
        linestyles=['--','--','--'],
        )

    idx = np.where(np.array(classifier.alphas).flatten() > 1e-5)[0]
    if len(idx) > 0:
        sv = np.array(classifier.train_data)[idx]
        ax.scatter(sv[:, 0], sv[:, 1], s=150, facecolors='none', edgecolors='k')

    ax.set_xlabel('Sepal length')
    ax.set_ylabel('Sepal width')

    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, s=30, edgecolors='k')
    legend_elements = scatter.legend_elements()
    ax.legend(handles=legend_elements[0],labels=['Versicolor','Virginica'],loc='upper right')

    if long_title:
        ax.set_title(f'Decision boundaries of {classifier.kernel} kernel in SVC')
    else:
        ax.set_title(classifier.kernel)
    if ax is None:
        plt.show()

if __name__ == '__main__':
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
    iris = load_iris()
    dataArr = iris.data[50:150,2:4]
    labelArr = [1 if x == 1 else -1 for x in iris.target[50:150]]

    train_data, test_data, train_labels, test_labels = train_test_split(dataArr,labelArr,test_size=0.2,random_state=23)

    estimator = mySVM(None,None,None,None,None)
    b, alphas = estimator.SMO(train_data,train_labels,C=5,toler=0.00001,maxiter=300)
    classifier = mySVM(
        np.array(train_data),
        np.array(train_labels),
        b,
        alphas,
        kernel='rbf'
    )
    classifier.is_fitted_ = True

    plotSVM(classifier,train_data,train_labels)
    plt.show()

    print(b)
    print(alphas)
    result = []
    for x in test_data:
        predict_SVM = classifier.predict([x])[0]
        result.append(predict_SVM)
    confusion_matrix_SVM = confusion_matrix(test_labels,result)
    print(result)
    print(f'混淆矩阵：{confusion_matrix_SVM}')
    print(f'精确率：{precision_score(test_labels,result)}')
    print(f'召回率：{recall_score(test_labels,result)}')
    print(f'F1值：{f1_score(test_labels,result)}')