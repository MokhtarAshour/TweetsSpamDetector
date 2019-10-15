import pandas
import numpy
import ast
import re
import os
import csv

die_free_live_hard_spam_tweets_file_path = '../Datasets/Twitter-1KS-10KN-data/Twitter-1KS-10KN-data/MalData/tweets.txt'
die_free_live_hard_normal_tweets_file_path = '../Datasets/Twitter-1KS-10KN-data/Twitter-1KS-10KN-data/NormalData/tweets.txt'

die_free_live_hard_spam_tweets_DF_file = 'C:/Per/Study/MS Thesis/Code/die_free_live_hard_spamTweetsDF.tsv'
die_free_live_hard_normal_tweets_DF_file = 'C:/Per/Study/MS Thesis/Code/die_free_live_hard_normalTweetsDF.tsv'

honeypot_2011_spam_tweets_DF_file = 'C:/Per/Study/MS Thesis/Datasets/caverlee-2011/social_honeypot_icwsm_2011/content_polluters_tweets.txt'
honeypot_2011_normal_tweets_DF_file = 'C:/Per/Study/MS Thesis/Datasets/caverlee-2011/social_honeypot_icwsm_2011/legitimate_users_tweets.txt'

honeypot_2011_all_tweets_noDuplicates_file = 'C:/Per/Study/MS Thesis/Datasets/caverlee-2011/social_honeypot_icwsm_2011/all_tweets_no_duplicates.csv'
honeypot_2011_all_tweets_file = 'C:/Per/Study/MS Thesis/Datasets/caverlee-2011/social_honeypot_icwsm_2011/all_tweets.csv'

die_free_live_hard_all_tweets_noDuplicates_file = 'C:/Per/Study/MS Thesis/Datasets/Twitter-1KS-10KN-data/Twitter-1KS-10KN-data/all_tweets_no_duplicates.csv'
die_free_live_hard_all_tweets_file = 'C:/Per/Study/MS Thesis/Datasets/Twitter-1KS-10KN-data/Twitter-1KS-10KN-data/all_tweets.csv'

def read_die_free_live_hard_data(filePath):
    data = []
    with open(filePath, encoding='utf-8') as fi:
        for line in fi:
            line = line.replace('\\r', ' ').replace('\\n', ' ')
            i = re.sub('(\d+)L', r'\1', line)       # remove L suffix
            j = re.sub('(?<=,\s)u(?=\')', '', i)    # remove u prefix
            data.append(ast.literal_eval(j))
    return data

def load_die_free_live_hard_data(frac = 100000, dropDuplicateUsers = False):
    #loading spam data
    if(os.path.isfile(die_free_live_hard_spam_tweets_DF_file)):
        spamDF = pandas.read_csv(die_free_live_hard_spam_tweets_DF_file, sep='\t', header=0)
    else:
        spamData = read_die_free_live_hard_data(die_free_live_hard_spam_tweets_file_path)
        spamDF = pandas.DataFrame(spamData, columns=['tweet_id', 'user_id', 'tweet creation time', 'favourited', 'in_reply_to_status_id', 'in_reply_to_user_id', 'in_reply_to_screen_name', 'latitude', 'longitude', 'source', 'retweet', 'truncated', 'text', 'retweet_count', 'hash_tag', 'mention_users'])
        spamDF.to_csv(die_free_live_hard_spam_tweets_DF_file, sep='\t', encoding='utf-8')
    #adding a column for spam class
    dataLength = len(spamDF['tweet_id'])
    spamDF = spamDF.assign(label = pandas.Series(numpy.zeros((dataLength,), dtype=numpy.int)))


    #loading normal data
    if(os.path.isfile(die_free_live_hard_normal_tweets_DF_file)):
        nomralDF = pandas.read_csv(die_free_live_hard_normal_tweets_DF_file, sep='\t', header=0)
    else:    
        normalData = read_die_free_live_hard_data(die_free_live_hard_normal_tweets_file_path)
        nomralDF = pandas.DataFrame(normalData, columns=['tweet_id', 'user_id', 'tweet creation time', 'favourited', 'in_reply_to_status_id', 'in_reply_to_user_id', 'in_reply_to_screen_name', 'latitude', 'longitude', 'source', 'retweet', 'truncated', 'text'])
        nomralDF.to_csv(die_free_live_hard_normal_tweets_DF_file, sep='\t', encoding='utf-8')
    #adding class for normal data
    dataLength = len(nomralDF['tweet_id'])
    nomralDF = nomralDF.assign(label = pandas.Series(numpy.ones((dataLength,), dtype=numpy.int)))

    if(dropDuplicateUsers):
        from sklearn.utils import shuffle
        nomralDF = shuffle(nomralDF)
        spamDF = shuffle(spamDF)
        nomralDF.drop_duplicates('user_id', inplace=True)
        spamDF.drop_duplicates('user_id', inplace=True)

    #merging data in one DF
    allData = pandas.concat([nomralDF.filter(['text','label'], axis=1), spamDF.filter(['text', 'label'], axis = 1)])

    if(dropDuplicateUsers):
        if(os.path.isfile(die_free_live_hard_all_tweets_noDuplicates_file) == False):
            allData.to_csv(die_free_live_hard_all_tweets_noDuplicates_file)
    else:
        if(allData.shape[0] > frac):
            allData = allData.sample(n = frac)
        if(os.path.isfile(die_free_live_hard_all_tweets_file) == False):
            allData.to_csv(die_free_live_hard_all_tweets_file)

    return allData


def load_honeypot_2011_data(frac = 100000, dropDuplicateUsers = False):
    #loading spam data
    if(os.path.isfile(honeypot_2011_spam_tweets_DF_file)):
        spamDF = pandas.read_csv(honeypot_2011_spam_tweets_DF_file, sep='\t', quoting=csv.QUOTE_NONE, header=None, names = ['user_id', 'tweet_id', 'text', 'tweet_creation_time'])

    #adding a column for spam class
    dataLength = len(spamDF['tweet_id'])
    spamDF = spamDF.assign(label = pandas.Series(numpy.zeros((dataLength,), dtype=numpy.int)))


    #loading normal data
    if(os.path.isfile(honeypot_2011_normal_tweets_DF_file)):
        nomralDF = pandas.read_csv(honeypot_2011_normal_tweets_DF_file, sep='\t', quoting=csv.QUOTE_NONE, header=None, names = ['user_id', 'tweet_id', 'text', 'tweet_creation_time'])

    #adding class for normal data
    dataLength = len(nomralDF['tweet_id'])
    nomralDF = nomralDF.assign(label = pandas.Series(numpy.ones((dataLength,), dtype=numpy.int)))

    if(dropDuplicateUsers):
        from sklearn.utils import shuffle
        nomralDF = shuffle(nomralDF)
        spamDF = shuffle(spamDF)
        nomralDF.drop_duplicates('user_id', inplace=True)
        spamDF.drop_duplicates('user_id', inplace=True)

    #merging data in one DF
    allData = pandas.concat([nomralDF.filter(['text','label'], axis=1), spamDF.filter(['text', 'label'], axis = 1)])
    allData = allData[pandas.notnull(allData.text)]

    if(dropDuplicateUsers):
        if(os.path.isfile(honeypot_2011_all_tweets_noDuplicates_file) == False):
            allData.to_csv(honeypot_2011_all_tweets_noDuplicates_file)
    else:
        if(allData.shape[0] > frac):
            allData = allData.sample(n = frac)
        if(os.path.isfile(honeypot_2011_all_tweets_file) == False):
            allData.to_csv(honeypot_2011_all_tweets_file)

    return allData