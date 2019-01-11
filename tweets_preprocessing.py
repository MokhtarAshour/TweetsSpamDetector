import sys
import numpy
from itertools import chain

from tqdm import tqdm
tqdm.pandas(desc="progress-bar", file=sys.stdout)

from nltk.tokenize import TweetTokenizer
tokenizer = TweetTokenizer()

import gensim
LabeledSentence = gensim.models.doc2vec.LabeledSentence

#################################### Text processing Functions ########################################
def labelizeTweets(tweets, label_type):
    labelized = []

    for i,v in tqdm(enumerate(tweets)):
        label = '%s_%s'%(label_type,i)
        labelized.append(LabeledSentence(v, [label]))
    return labelized

def tokenizeData(data):
    data['tokens'] = data['text'].progress_map(tokenize)  ## progress_map is a variant of the map function plus a progress bar. Handy to monitor DataFrame creations.
    data = data[data.tokens != 'NC']
    data.reset_index(inplace=True)
    data.drop('index', inplace=True, axis=1)
    return data

def tokenize(tweet):
    try:
        tokens = tokenizer.tokenize(tweet)
        outTokens = []
        for token in tokens:
            if(token.startswith('@')):
                continue#outTokens.append("<user>")
            elif(token.startswith('#')):
                continue#outTokens.append("<hashtag>")
            elif(token.startswith('http')):
                continue#outTokens.append("<url>")
            else:
                outTokens.append(token)
        return outTokens
    except:
        return 'NC'

############################################################################################################

def build_tfidf(X_train):
    from sklearn.feature_extraction.text import TfidfVectorizer
    print ('building tf-idf matrix ...')
    vectorizer = TfidfVectorizer(analyzer=lambda x: x, min_df=10)
    matrix = vectorizer.fit_transform([x.words for x in X_train])
    tfidf = dict(zip(vectorizer.get_feature_names(), vectorizer.idf_))
    return tfidf

def buildWordVector(tokens, size, w2v_model, tfidf):
    vec = numpy.zeros(size).reshape((1, size))
    count = 0.
    for word in tokens:
        try:
            vec += w2v_model[word].reshape((1, size)) * tfidf[word]
            count += 1.
        except KeyError: # handling the case where the token is not
                         # in the corpus. useful for testing.
            continue
    if count != 0:
        vec /= count
    return vec

def buildTweetVector(tokens, vector_size, w2v_model, max_tweet_length = 15):
    size = vector_size * max_tweet_length
    tweet_vector = numpy.zeros((max_tweet_length, vector_size))

    for t, token in enumerate(tokens):
        if t >= max_tweet_length:
            break
        if token not in w2v_model:
            continue       
        tweet_vector[t, :] = w2v_model[token]

    flattened_vector = numpy.array(list(chain.from_iterable(tweet_vector)))
    return flattened_vector.reshape((1, size))

def buildTweetsVector(tweets, w2v_model, max_tweet_length = 15, vector_size = 200):
    samples_vecs_w2v = numpy.zeros((len(tweets), max_tweet_length, vector_size))
    i = 0
    for tokens in tqdm(map(lambda x: x.words, tweets)):
        for t, token in enumerate(tokens):
            if t >= max_tweet_length:
                break
            if token not in w2v_model:
                continue
            samples_vecs_w2v[i, t, :] = w2v_model[token]
        i = i + 1
    return samples_vecs_w2v


def build_tweet_scaled_vec(samples, w2v_model, tfidf, n_dim):
    from sklearn.preprocessing import scale
    samples_vecs_w2v = numpy.concatenate([buildWordVector(z, n_dim, w2v_model, tfidf) for z in tqdm(map(lambda x: x.words, samples))])
    #samples_vecs_w2v = numpy.concatenate([buildTweetVector(z, n_dim, w2v_model) for z in tqdm(map(lambda x: x.words, samples))])
    return scale(samples_vecs_w2v)