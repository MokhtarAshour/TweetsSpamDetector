###
# An N-gram (uni, bi) feature extractor (vectorizer) trained and tested with default logistic regression classifier
###

import time
from dataset_loader import load_honeypot_2011_data

import pandas as pd # provide sql-like data manipulation tools. very handy.
import numpy as np # high dimensional vector computing library.

print("Loading data " + time.ctime())

allData = load_honeypot_2011_data(1000000)

print("Finished Loading data " + time.ctime())

# examine the class distribution
print("Class distribution")
print(allData.label.value_counts())

X = allData.text
y = allData.label

# split X and y into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print("Feature Extraction " + time.ctime())
# instantiate the vectorizer
from sklearn.feature_extraction.text import CountVectorizer
vect = CountVectorizer(encoding='utf-8', ngram_range=(1, 3), stop_words='english')

# learn training data vocabulary, then use it to create a document-term matrix
vect.fit(X_train)
X_train_dtm = vect.transform(X_train)
print("Finished Feature Extraction " + time.ctime())

# import and instantiate a logistic regression model
from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression()

# train the model using X_train_dtm
print("Training " + time.ctime())
logreg.fit(X_train_dtm, y_train)
print("Finished Training " + time.ctime())

# transform testing data (using fitted vocabulary) into a document-term matrix
X_test_dtm = vect.transform(X_test)

# make class predictions for X_test_dtm
print("Predecting " + time.ctime())
y_pred_class = logreg.predict(X_test_dtm)
print("Finished Predecting " + time.ctime())

# calculate accuracy
from sklearn import metrics
accu = metrics.accuracy_score(y_test, y_pred_class)
f1 = metrics.f1_score(y_test, y_pred_class)

print (accu)
print(f1)
