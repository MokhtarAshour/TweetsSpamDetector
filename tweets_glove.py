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
allData = dataset_loader.load_honeypot_2011_data(dropDuplicateUsers=True)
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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.6)

X_train = tweets_preprocessing.labelizeTweets(X_train, 'TRAIN')
X_test = tweets_preprocessing.labelizeTweets(X_test, 'TEST')
print("Finished Preprocessing data " + time.ctime())

# loading glove model for tweets
n_dim = 25
print("Loading glove model for tweets " + time.ctime())
from gensim.scripts.glove2word2vec import glove2word2vec
#glove_input_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/glove.twitter.27B.{0}d.txt", n_dim)
#word2vec_output_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/word2vec_glove.twitter.27B.{0}d.txt", n_dim)
glove_input_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/glove.twitter.27B.{0}d.txt", n_dim)
word2vec_output_file = str.format("C:/Per/Study/MS Thesis/Datasets/glove.twitter.27B/word2vec_glove.840B.{0}d.txt", n_dim)

if(os.path.isfile(word2vec_output_file) == False):
    glove2word2vec(glove_input_file, word2vec_output_file)

from gensim.models.keyedvectors import KeyedVectors
glove_model = KeyedVectors.load_word2vec_format(word2vec_output_file, binary=False)

# print(glove_model['good'])
print(glove_model.similar_by_word('good'))

tfidf = tweets_preprocessing.build_tfidf(X_train)

train_vecs_w2v = tweets_preprocessing.build_tweet_scaled_vec(X_train, glove_model, tfidf, n_dim)
test_vecs_w2v = tweets_preprocessing.build_tweet_scaled_vec(X_test, glove_model, tfidf, n_dim)

# max_tweet_length = 15
# train_vecs_w2v = tweets_preprocessing.buildTweetsVector(X_train, glove_model, max_tweet_length, n_dim)
# test_vecs_w2v = tweets_preprocessing.buildTweetsVector(X_test, glove_model, max_tweet_length, n_dim)

print("Training " + time.ctime())
# from sklearn.ensemble import RandomForestClassifier
# classifier = RandomForestClassifier(n_estimators=100)
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression(solver='sag', verbose=2)
classifier.fit(train_vecs_w2v, y_train)
print("Finished Training " + time.ctime())

print("Predecting " + time.ctime())
y_pred_class = classifier.predict(test_vecs_w2v)
print("Finished Predecting " + time.ctime())

# #################################### CNN ###########################################

# from keras.callbacks import EarlyStopping
# from keras.models import Sequential
# from keras.layers.core import Dense, Dropout, Flatten
# from keras.layers.convolutional import Conv1D
# from keras.optimizers import Adam

# # Keras convolutional model
# batch_size = 32
# nb_epochs = 100

# model = Sequential()

# model.add(Conv1D(32, kernel_size=3, activation='elu', padding='same', input_shape=(max_tweet_length, n_dim)))
# model.add(Conv1D(32, kernel_size=3, activation='elu', padding='same'))
# model.add(Conv1D(32, kernel_size=3, activation='elu', padding='same'))
# model.add(Conv1D(32, kernel_size=3, activation='elu', padding='same'))
# model.add(Dropout(0.25))

# model.add(Conv1D(32, kernel_size=2, activation='elu', padding='same'))
# model.add(Conv1D(32, kernel_size=2, activation='elu', padding='same'))
# model.add(Conv1D(32, kernel_size=2, activation='elu', padding='same'))
# model.add(Conv1D(32, kernel_size=2, activation='elu', padding='same'))
# model.add(Dropout(0.25))

# model.add(Flatten())

# model.add(Dense(256, activation='tanh'))
# model.add(Dense(256, activation='tanh'))
# model.add(Dropout(0.5))

# model.add(Dense(1, activation='sigmoid'))

# # Compile the model
# model.compile(loss='binary_crossentropy',
#               optimizer=Adam(lr=0.0001, decay=1e-6),
#               metrics=['accuracy'])

# # Fit the model
# model.fit(train_vecs_w2v, y_train,
#           batch_size=batch_size,
#           shuffle=True,
#           epochs=nb_epochs)

# print("Predecting " + time.ctime())
# y_pred_class = model.predict_classes(test_vecs_w2v)
# print("Finished Predecting " + time.ctime())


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


