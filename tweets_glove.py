import os
import sys
import time
import dataset_loader

import pandas as pd # provide sql-like data manipulation tools. very handy.
import numpy as np # high dimensional vector computing library.

from tqdm import tqdm
tqdm.pandas(desc="progress-bar", file=sys.stdout)

from gensim.models.word2vec import Word2Vec # the word2vec model gensim class


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

print("Loading data " + time.ctime())
allData = dataset_loader.load_die_free_live_hard_data(50000)
print("Finished Loading data " + time.ctime())

# examine the class distribution
print("Class distribution")
print(allData.label.value_counts())

print("Preprocessing data " + time.ctime())
import tweets_preprocessing
allData = tweets_preprocessing.tokenizeData(allData)

X = allData.tokens
y = allData.label

# split X and y into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

X_train = tweets_preprocessing.labelizeTweets(X_train, 'TRAIN')
X_test = tweets_preprocessing.labelizeTweets(X_test, 'TEST')
print("Finished Preprocessing data " + time.ctime())

# loading glove model for tweets
n_dim = 200
print("Loading glove model for tweets " + time.ctime())
from gensim.scripts.glove2word2vec import glove2word2vec
glove_input_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/glove.twitter.27B.{0}d.txt", n_dim)
word2vec_output_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/word2vec_glove.twitter.27B.{0}d.txt", n_dim)

if(os.path.isfile(word2vec_output_file) == False):
    glove2word2vec(glove_input_file, word2vec_output_file)

from gensim.models.keyedvectors import KeyedVectors
glove_model = KeyedVectors.load_word2vec_format(word2vec_output_file, binary=False)

# print(glove_model['good'])

tfidf = tweets_preprocessing.build_tfidf(X_train)

train_vecs_w2v = tweets_preprocessing.build_tweet_scaled_vec(X_train, glove_model, tfidf, n_dim)
test_vecs_w2v = tweets_preprocessing.build_tweet_scaled_vec(X_test, glove_model, tfidf, n_dim)

# import and instantiate a logistic regression model
from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression()

print("Training " + time.ctime())
logreg.fit(train_vecs_w2v, y_train)
print("Finished Training " + time.ctime())

print("Predecting " + time.ctime())
y_pred_class = logreg.predict(test_vecs_w2v)
print("Finished Predecting " + time.ctime())

# calculate accuracy
from sklearn import metrics
accu = metrics.accuracy_score(y_test, y_pred_class)
f1 = metrics.f1_score(y_test, y_pred_class)

print (accu)
print (f1)