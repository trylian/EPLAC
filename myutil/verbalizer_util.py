
from nltk.corpus import wordnet

def expand_label_words(label):
    synonyms = set()
    for syn in wordnet.synsets(label):
        for lemma in syn.lemmas():
            synonyms.add(lemma.name())
    return list(synonyms)

label_words = {"supports": expand_label_words("supports"), "attacks": expand_label_words("attacks")}
