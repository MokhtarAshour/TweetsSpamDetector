import pandas
import numpy
import ast
import re

spam_tweets_file_path = '../Datasets/Twitter-1KS-10KN-data/Twitter-1KS-10KN-data/MalData/tweets.txt'
normal_tweets_file_path = '../Datasets/Twitter-1KS-10KN-data/Twitter-1KS-10KN-data/NormalData/tweets.txt'

def load_die_free_live_hard_data(filePath):
    data = []
    with open(spam_tweets_file_path) as f:
        for line in f:
            i = re.sub('(\d+)L', r'\1', line)       # remove L suffix
            j = re.sub('(?<=,\s)u(?=\')', '', i)    # remove u prefix
            data.append(ast.literal_eval(j))
    return data


spamData = load_die_free_live_hard_data(spam_tweets_file_path)
normalData = load_die_free_live_hard_data(normal_tweets_file_path)

spamDF = pandas.DataFrame(spamData, columns=['tweet_id', 'user_id', 'tweet creation time', 'favourited', 'in_reply_to_status_id', 'in_reply_to_user_id', 'in_reply_to_screen_name', 'latitude', 'longitude', 'source', 'retweet', 'truncated', 'text', 'retweet_count', 'hash_tag', 'mention_users'])
dataLength = len(spamDF['tweet_id'])
spamDF = spamDF.assign(label = pandas.Series(numpy.zeros((dataLength,), dtype=numpy.int)))

nomralDF = pandas.DataFrame(normalData, columns=['tweet_id', 'user_id', 'tweet creation time', 'favourited', 'in_reply_to_status_id', 'in_reply_to_user_id', 'in_reply_to_screen_name', 'latitude', 'longitude', 'source', 'retweet', 'truncated', 'text', 'retweet_count', 'hash_tag', 'mention_users'])
dataLength = len(nomralDF['tweet_id'])
nomralDF = nomralDF.assign(label = pandas.Series(numpy.ones((dataLength,), dtype=numpy.int)))

allData = pandas.concat([nomralDF.filter(['text','label'], axis=1), spamDF.filter(['text', 'label'], axis = 1)])

# examine the class distribution
allData.label.value_counts()

X = allData.text
y = allData.label

# split X and y into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# instantiate the vectorizer
from sklearn.feature_extraction.text import CountVectorizer
vect = CountVectorizer(encoding='utf-8', ngram_range=(1, 2), stop_words='english')

# learn training data vocabulary, then use it to create a document-term matrix
vect.fit(X_train)
X_train_dtm = vect.transform(X_train)

# transform testing data (using fitted vocabulary) into a document-term matrix
X_test_dtm = vect.transform(X_test)

# equivalently: combine fit and transform into a single step
X_train_dtm = vect.fit_transform(X_train)

# import and instantiate a logistic regression model
from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression()

# train the model using X_train_dtm
logreg.fit(X_train_dtm, y_train)

# make class predictions for X_test_dtm
y_pred_class = logreg.predict(X_test_dtm)

# calculate accuracy
from sklearn import metrics
accu = metrics.accuracy_score(y_test, y_pred_class)

print (accu)