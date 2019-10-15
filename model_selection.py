from sklearn import metrics, model_selection, ensemble, naive_bayes, svm, manifold, preprocessing
from scipy import stats
import pandas as pd # provide sql-like data manipulation tools. very handy.
import numpy as np # high dimensional vector computing library.
#from six.moves import cPickle as pickle

def prec_recall_min_scorer(target_true, target_pred):
    """
    Has to be of type: score_func(target_true, target_pred, **kwargs)
    Calculates the overall minimum of both precision and recall
    :param target_true:
    :param target_pred:
    :return:
    """
    # type: score_func(target_true, target_pred, **kwargs)
    precision = metrics.precision_score(target_true, target_pred, average=None)
    recall = metrics.recall_score(target_true, target_pred, average=None)
    return min(min(precision), min(recall))

def custom_score():
    """
    Expects signature of score_func(target_true, target_pred, **kwargs)
    A custom scorer will be called, here overall minimum of both precision and recall.
    That minimum is maximized.
    This approach will avoid that a high accuracy hides either higher false positives or false negatives
    :return:
    """
    return metrics.make_scorer(prec_recall_min_scorer, greater_is_better=True)

def summary_metrics(target_true, target_pred):
    """
    Returns simple list of most common performance metrics for classification tasks
    :param target_true:
    :param target_pred:
    :return:
    """
    accuracy = metrics.accuracy_score(target_true, target_pred)
    precision = metrics.precision_score(target_true, target_pred, average='weighted')
    recall = metrics.recall_score(target_true, target_pred, average='weighted')
    f1_score = metrics.f1_score(target_true, target_pred, average='weighted')
    return [accuracy, precision, recall, f1_score]


def best_clf_params(X, y):

    from sklearn.model_selection import GridSearchCV
    from sklearn.ensemble import RandomForestClassifier
    classifier = RandomForestClassifier(n_jobs=-1,max_features= 'sqrt' ,n_estimators=50, oob_score = True) 

    param_grid = { 
        'n_estimators': [100, 200],
        'max_features': ['auto', 'sqrt', 'log2']
    }

    CV_rfc = GridSearchCV(estimator=classifier, param_grid=param_grid, cv= 5)
    CV_rfc.fit(X, y)
    print (CV_rfc.best_params_)
