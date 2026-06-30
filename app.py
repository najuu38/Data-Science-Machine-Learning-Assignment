from matplotlib import pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=1
)

# Create models
models = []

models.append(('LR', LogisticRegression()))
models.append(('LDA', LinearDiscriminantAnalysis()))
models.append(('KNN', KNeighborsClassifier()))
models.append(('CART', DecisionTreeClassifier()))
models.append(('NB', GaussianNB()))
models.append(('SVM', SVC()))

# Evaluate models
results = []
names = []

for name, model in models:

    kfold = StratifiedKFold(
        n_splits=10,
        random_state=1,
        shuffle=True
    )

    cv_results = cross_val_score(
        model,
        X_train,
        y_train,
        cv=kfold,
        scoring='accuracy'
    )

    results.append(cv_results)
    names.append(name)

    print('%s: %f (%f)' % (
        name,
        cv_results.mean(),
        cv_results.std()
    ))

# Compare Algorithms
plt.boxplot(results, labels=names)

plt.title('Algorithm Comparison')

plt.xlabel('Algorithms')

plt.ylabel('Accuracy')

plt.show()