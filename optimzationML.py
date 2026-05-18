import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, f1_score ,confusion_matrix,classification_report
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt
import seaborn as sns

X,y = make_classification(n_samples=1000,n_features=10,n_informative=5,n_redundant=2,random_state=42,n_classes=2)

xtrain,xtest,ytrain,ytest = train_test_split(X,y,test_size=0.33,random_state=42)

print(f'{xtrain.shape} // {xtest.shape}')

model = RandomForestClassifier(random_state=42)

model.fit(xtrain,ytrain)

ypred = model.predict(xtest)
yprob = model.predict_proba(xtest)[:,1]

auc_score = roc_auc_score(ytest,yprob)
print(f'{auc_score}')

fpr,tpr,i = roc_curve(ytest,yprob)
plt.plot(fpr,tpr,label=f'{auc_score}')
plt.xlabel('FP')
plt.ylabel('TP')
plt.legend()
plt.show()

cm = confusion_matrix(ytest,ypred)
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Class1','Class0'],yticklabels=['Class1','Class0'])
plt.xlabel('prev.')
plt.ylabel('real')
plt.show()

print(classification_report(ytest, ypred))

thresholds_test = [0.3, 0.5, 0.7]

for t in thresholds_test:

    ypred_t = (yprob >= t).astype(int)

    print(classification_report(ytest, ypred_t))

best_f1 = 0
best_threshold = 0

all_thresholds = np.arange(0.1,1.0,0.05)

for t in all_thresholds:

    ypred_t = (yprob >= t).astype(int)

    f1 = f1_score(ytest, ypred_t)

    if f1 > best_f1:

        best_f1 = f1
        best_threshold = t


print(f'Threshold -> {best_threshold}')
print(f'F1-score -> {best_f1}')