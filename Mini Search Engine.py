import math
from collections import Counter, defaultdict
from articles import ARTICLES

def tokenize(text):
    chars = [ch if ch.isalnum() else " " for ch in text.lower()]
    return "".join(chars).split()

def build_index(articles):
    index = defaultdict(dict)
    lenghts = {}
    for doc_id, (title, text) in enumerate(articles):
        words = tokenize(title + " " + text)
        lenghts[doc_id] = len(words)
        for word in words:
            index[word][doc_id] = index[word].get(doc_id, 0) + 1
    return index, lenghts

INDEX, LENGTHS = build_index(ARTICLES)
N = len(ARTICLES)

def score_count(query):
    scores = Counter()
    for term in tokenize(query):
        for doc_id, count in INDEX.get(term, {}).items():
            scores[doc_id += count]
    return scores

def score_tf(query):
    scores = Counter()
    for term in tokenize(query):
        for doc_id, count in INDEX.get(term, {}).items():
            scores[doc_id] += count / LENGTHS[doc_id]

def idf(term):
    docs_with_term = len(INDEX.get(term, {}))
    if docs_with_term == 0:
        return 0
    return math.log(N / docs_with_term)