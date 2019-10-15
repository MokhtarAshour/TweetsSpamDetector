import os
import sys
import time
import dataset_loader
import model_selection

import pandas as pd # provide sql-like data manipulation tools. very handy.
import numpy as np # high dimensional vector computing library.

from tqdm import tqdm
tqdm.pandas(desc="progress-bar", file=sys.stdout)

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

print("Loading data " + time.ctime())
allData = dataset_loader.load_honeypot_2011_data(dropDuplicateUsers=True)
print("Finished Loading data " + time.ctime())

# examine the class distribution
print("Class distribution")
print(allData.label.value_counts())

print("Preprocessing data " + time.ctime())
import tweets_preprocessing

X = allData
y = allData.label

# split X and y into training and testing sets
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.6)

x_train = tweets_preprocessing.tokenizeData(x_train)
x_test = tweets_preprocessing.tokenizeData(x_test)

x_train_tokens = x_train.tokens
x_test_tokens = x_test.tokens

# x_train_tokens = tweets_preprocessing.labelizeTweets(x_train_tokens, 'TRAIN')
# x_test_tokens = tweets_preprocessing.labelizeTweets(x_test_tokens, 'TEST')
tfidf = tweets_preprocessing.build_tfidf(x_train_tokens)

# loading glove model for tweets
n_dim = 300
print("Loading glove model for tweets " + time.ctime())
from gensim.scripts.glove2word2vec import glove2word2vec
#glove_input_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/glove.twitter.27B.{0}d.txt", n_dim)
#word2vec_output_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/word2vec_glove.twitter.27B.{0}d.txt", n_dim)
glove_input_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/glove.840B.{0}d.txt", n_dim)
word2vec_output_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/word2vec_glove.840B.{0}d.txt", n_dim)

if(os.path.isfile(word2vec_output_file) == False):
    glove2word2vec(glove_input_file, word2vec_output_file)

from gensim.models.keyedvectors import KeyedVectors
glove_model = KeyedVectors.load_word2vec_format(word2vec_output_file, binary=False)
print(glove_model.similar_by_word('good'))

import spam_in_tweets_pipeline
tweets_word2vec = spam_in_tweets_pipeline.TweetsWord2vec(glove_model, tfidf, n_dim)
tweets_containUrl = spam_in_tweets_pipeline.TweetContainsUrl()

from sklearn.pipeline import FeatureUnion
from sklearn.pipeline import Pipeline
combined_features = FeatureUnion([("word2vec", tweets_word2vec), ("containsUrl", tweets_containUrl)])

from sklearn.ensemble import RandomForestClassifier
rfc = RandomForestClassifier(n_estimators=100)
pipeline = Pipeline([("features", combined_features), ("clf", rfc)])

pipeline.fit(x_train, y_train)
y_pred_char = pipeline.predict(x_test)

# calculate accuracy
from sklearn import metrics
print(metrics.classification_report(y_test, y_pred_char))