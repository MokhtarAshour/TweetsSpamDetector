import os
import sys
import time
import dataset_loader
import model_selection

import pandas as pd # provide sql-like data manipulation tools. very handy.
import numpy as np # high dimensional vector computing library.

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer

print("Loading data " + time.ctime())
allData = dataset_loader.load_honeypot_2011_data(dropDuplicateUsers=True)
print("Finished Loading data " + time.ctime())

# examine the class distribution
print("Class distribution")
print(allData.label.value_counts())


X = allData.text
y = allData.label

# split X and y into training and testing sets
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.6)

# vectorizer_word = TfidfVectorizer(max_features=40000, min_df=5, max_df=0.5, analyzer='word', stop_words='english', ngram_range=(1, 2))
# # vectorizer_word = CountVectorizer(min_df=5, max_df=0.5, analyzer='word', stop_words='english', ngram_range=(1, 2))

# vectorizer_word.fit(x_train)

# tfidf_matrix_word_train = vectorizer_word.transform(x_train)
# tfidf_matrix_word_test = vectorizer_word.transform(x_test)

results = []

#for r in range(1,21):
r=16
#vectorizer_char = TfidfVectorizer(max_features=400, min_df=5, max_df=0.5, analyzer='char', ngram_range=(1, r))
vectorizer_char = CountVectorizer(min_df=5, max_df=0.5, analyzer='char', ngram_range=(1, r))

vectorizer_char.fit(x_train)

tfidf_matrix_char_train = vectorizer_char.transform(x_train)

time_before_feature_extraction = time.time()
tfidf_matrix_char_test = vectorizer_char.transform(x_test)
extraction_time = (time.time() - time_before_feature_extraction)


# from scipy.sparse import hstack
# tfidf_matrix_word_char_train =  hstack((tfidf_matrix_word_train, tfidf_matrix_char_train))
# tfidf_matrix_word_char_test =  hstack((tfidf_matrix_word_test, tfidf_matrix_char_test))

from sklearn.linear_model import LogisticRegression
lr_char = LogisticRegression()

# from sklearn.ensemble import RandomForestClassifier
# lr_char = RandomForestClassifier(n_estimators=100)

# from sklearn.svm import LinearSVC
# lr_char = LinearSVC( C=1.0)

from yellowbrick.features.importances import FeatureImportances

# Create a new matplotlib figure
fig = plt.figure()
ax = fig.add_subplot()

viz = FeatureImportances(lr_char, ax=ax)
viz.fit(tfidf_matrix_char_train, y_train)
viz.poof()

#lr_char.fit(tfidf_matrix_char_train, y_train)

time_before = time.time()
y_pred_char = lr_char.predict(tfidf_matrix_char_test)
prediction_time = (time.time() - time_before)
total_detection_time = (extraction_time + prediction_time) / 24
print(total_detection_time)

# calculate accuracy
from sklearn import metrics
print(metrics.classification_report(y_test, y_pred_char, digits=4))

precision, recall, f_score, support = metrics.precision_recall_fscore_support(y_test, y_pred_char, average='weighted')
results.append({
                "n_gram": r,
                "precision": precision,
                "recall": recall,
                "f_measure": f_score,
                "support": support,
                "extraction_time": extraction_time,
                "prediction_time": prediction_time,
                "total_time": total_detection_time
            })

print(results)

# ngram_ranges = [x['n_gram'] for x in results]
# f_measures = [x['f_measure'] for x in results]
# total_times = [x['total_time'] for x in results]

# plt.plot(ngram_ranges, f_measures)
# plt.scatter(ngram_ranges, f_measures)
# plt.xticks(ngram_ranges)
# plt.ylabel ('F-Measure')
# plt.xlabel ('N-grams')
# plt.grid(True)
# plt.show()

# plt.plot(ngram_ranges, total_times)
# plt.scatter(ngram_ranges, total_times)
# plt.xticks(ngram_ranges)
# plt.ylabel ('Time (seconds)/1K tweet')
# plt.xlabel ('N-grams')
# plt.grid(True)
# plt.show()