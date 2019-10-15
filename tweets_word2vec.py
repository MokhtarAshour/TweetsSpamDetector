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
allData = dataset_loader.load_die_free_live_hard_data(dropDuplicateUsers=True)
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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.8)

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
max_tweet_length = 15

train_vecs_w2v = tweets_preprocessing.build_tweet_scaled_vec(X_train, tweet_w2v, tfidf, n_dim)
test_vecs_w2v = tweets_preprocessing.build_tweet_scaled_vec(X_test, tweet_w2v, tfidf, n_dim)

# Classification
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression(solver='sag', verbose=2)

# from sklearn.ensemble import RandomForestClassifier
# classifier = RandomForestClassifier(n_estimators=100)

# from sklearn.ensemble import AdaBoostClassifier
# classifier = AdaBoostClassifier(algorithm='SAMME.R', base_estimator=None,
#           learning_rate=0.8, n_estimators=100, random_state=None)

print("Training " + time.ctime())
classifier.fit(train_vecs_w2v, y_train)
print("Finished Training " + time.ctime())

print("Predecting " + time.ctime())
y_pred_class = classifier.predict(test_vecs_w2v)
print("Finished Predecting " + time.ctime())


############################## seq2seq model ##################################
# import keras
# classifier = keras.Sequential()
# classifier.add(keras.layers.Dense(32, activation='relu', input_dim=3000))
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
# ###############################################################################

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
###############################################################################
# from keras.preprocessing import sequence
# from keras.models import Sequential
# from keras.layers import Dense, Dropout, Embedding, LSTM, Bidirectional

# nb_epochs = 4
# max_features = 20000
# # cut texts after this number of words
# # (among top max_features most common words)
# maxlen = 200
# batch_size = 32

# model = Sequential()
# model.add(Dense(32, activation='relu', input_dim=200))
# model.add(Embedding(50000, 128, input_length=maxlen))
# model.add(Bidirectional(LSTM(64)))
# model.add(Dropout(0.5))
# model.add(Dense(1, activation='sigmoid'))

# # try using different optimizers and different optimizer configs
# model.compile('adam', 'binary_crossentropy', metrics=['accuracy'])

# print('Train...')
# # Fit the model
# model.fit(train_vecs_w2v, y_train,
#           batch_size=batch_size,
#           shuffle=True,
#           epochs=nb_epochs)

# print("Predecting " + time.ctime())
# y_pred_class = model.predict_classes(test_vecs_w2v)
# print("Finished Predecting " + time.ctime())
###############################################################################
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