from __future__ import print_function

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
import tweets_preprocessing

class ItemSelector(BaseEstimator, TransformerMixin):
    """For data grouped by feature, select subset of data at a provided key.

    The data is expected to be stored in a 2D data structure, where the first
    index is over features and the second is over samples.  i.e.

    >> len(data[key]) == n_samples

    Please note that this is the opposite convention to scikit-learn feature
    matrixes (where the first index corresponds to sample).

    ItemSelector only requires that the collection implement getitem
    (data[key]).  Examples include: a dict of lists, 2D numpy array, Pandas
    DataFrame, numpy record array, etc.

    >> data = {'a': [1, 5, 2, 5, 2, 8],
               'b': [9, 4, 1, 4, 1, 3]}
    >> ds = ItemSelector(key='a')
    >> data['a'] == ds.transform(data)

    ItemSelector is not designed to handle data grouped by sample.  (e.g. a
    list of dicts).  If your data is structured this way, consider a
    transformer along the lines of `sklearn.feature_extraction.DictVectorizer`.

    Parameters
    ----------
    key : hashable, required
        The key corresponding to the desired value in a mappable.
    """
    def __init__(self, key):
        self.key = key

    def fit(self, x, y=None):
        return self

    def transform(self, data_dict):
        return data_dict[self.key]


class TweetContainsUrl(BaseEstimator, TransformerMixin):

    def fit(self, x, y=None):
        return self

    def transform(self, X):
        import re
        urlPattern = re.compile(r'(?:http|ftp|https)://(?:[\w_-]+(?:(?:\.[\w_-]+)+))(?:[\w.,@?^=%&:/~+#-]*[\w@?^=%&/~+#-])?')
        return X.text.progress_map(lambda t: len(urlPattern.findall(t)) > 0).values.reshape(-1, 1)

class TweetsWord2vec(BaseEstimator, TransformerMixin):

    def __init__(self, word2vec, tfidf, n_dim):
        self.word2vec = word2vec
        self.tfidf = tfidf
        self.n_dim = n_dim

    def fit(self, x, y=None):
        return self

    def transform(self, X):
        return tweets_preprocessing.build_tweet_scaled_vec(X.tokens, self.word2vec, self.tfidf, self.n_dim)
        