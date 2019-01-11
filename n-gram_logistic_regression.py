###
# An N-gram (uni, bi) feature extractor (vectorizer) trained and tested with default logistic regression classifier
###

import time
import dataset_loader

import pandas as pd # provide sql-like data manipulation tools. very handy.
import numpy as np # high dimensional vector computing library.

print("Loading data " + time.ctime())

allData =dataset_loader.load_honeypot_2011_data(dropDuplicateUsers=True)

print("Finished Loading data " + time.ctime())

# examine the class distribution
print("Class distribution")
print(allData.label.value_counts())

X = allData.text
y = allData.label

# split X and y into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.6)

print("Feature Extraction " + time.ctime())
# instantiate the vectorizer
from sklearn.feature_extraction.text import CountVectorizer
vect = CountVectorizer(encoding='utf-8', ngram_range=(1, 2))

# learn training data vocabulary, then use it to create a document-term matrix
vect.fit(X_train)
X_train_dtm = vect.transform(X_train)
print("Finished Feature Extraction " + time.ctime())

# train the model using X_train_dtm
print("Training " + time.ctime())
from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(n_estimators=100)
classifier.fit(X_train_dtm, y_train)
print("Finished Training " + time.ctime())

# transform testing data (using fitted vocabulary) into a document-term matrix
X_test_dtm = vect.transform(X_test)

# make class predictions for X_test_dtm
print("Predecting " + time.ctime())
y_pred_class = classifier.predict(X_test_dtm)
print("Finished Predecting " + time.ctime())

# calculate accuracy
from sklearn import metrics
precision, recall, f_score, support = metrics.precision_recall_fscore_support(y_test, y_pred_class, average='weighted')
print({
        "precision": precision,
        "recall": recall,
        "f_measure": f_score,
        "support": support
    })

print(metrics.classification_report(y_test, y_pred_class, digits=4))
