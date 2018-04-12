###
# word2vec feature extraction with logistic regression classifier
###
import sys
import time
import dataset_loader
import tweets_preprocessing

import gensim
from gensim.models.word2vec import Word2Vec # the word2vec model gensim class

from tqdm import tqdm
tqdm.pandas(desc="progress-bar", file=sys.stdout)

print("Loading data " + time.ctime())
allData = dataset_loader.load_mixed_data_pool()
print("Finished Loading data " + time.ctime())

# examine the class distribution
print("Class distribution")
print(allData.label.value_counts())

print("Preprocessing data " + time.ctime())
allData = tweets_preprocessing.tokenizeData(allData)

X = allData.tokens
y = allData.label

# split X and y into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

X_train = tweets_preprocessing.labelizeTweets(X_train, 'TRAIN')
X_test = tweets_preprocessing.labelizeTweets(X_test, 'TEST')
print("Finished Preprocessing data " + time.ctime())


# Training word2vec model
n_dim = 200 # dimension of the vector space
tweet_w2v = Word2Vec(size=n_dim, min_count=10)
print("Building vocab " + time.ctime())
tweet_w2v.build_vocab([x.words for x in X_train])
print("Training Word2Vec model " + time.ctime())
tweet_w2v.train([x.words for x in X_train], total_examples=tweet_w2v.corpus_count, epochs= tweet_w2v.iter)

# Testing a word vector
#print(tweet_w2v['good'])
print(tweet_w2v.most_similar('good'))

tfidf = tweets_preprocessing.build_tfidf(X_train)

# Building tweet vec from words vecs and scaling features
train_vecs_w2v = tweets_preprocessing.build_tweet_scaled_vec(X_train, tweet_w2v, tfidf, n_dim)
test_vecs_w2v = tweets_preprocessing.build_tweet_scaled_vec(X_test, tweet_w2v, tfidf, n_dim)

# Classification
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression()

# from sklearn.ensemble import RandomForestClassifier
# classifier = RandomForestClassifier()

print("Training " + time.ctime())
classifier.fit(train_vecs_w2v, y_train)
print("Finished Training " + time.ctime())

print("Predecting " + time.ctime())
y_pred_class = classifier.predict(test_vecs_w2v)
print("Finished Predecting " + time.ctime())


############################## seq2seq model ##################################
# import keras
# classifier = keras.Sequential()
# classifier.add(keras.layers.Dense(32, activation='relu', input_dim=200))
# classifier.add(keras.layers.Dense(1, activation='sigmoid'))
# classifier.compile(optimizer='rmsprop',
#               loss='binary_crossentropy',
#               metrics=['accuracy'])

# classifier.fit(train_vecs_w2v, y_train, epochs=30, batch_size=23, verbose=2)

# score = classifier.evaluate(test_vecs_w2v, y_test, batch_size=128, verbose=2)
# print(score)


# print("Predecting " + time.ctime())
# y_pred_class = classifier.predict_classes(test_vecs_w2v)
# print("Finished Predecting " + time.ctime())
###############################################################################


# calculate accuracy
from sklearn import metrics
accu = metrics.accuracy_score(y_test, y_pred_class)
f1 = metrics.f1_score(y_test, y_pred_class)

print (accu)
print (f1)