import re 
import nltk
import pymorphy3
from pymorphy3 import MorphAnalyzer

morph = MorphAnalyzer()

def tokenize(text):
    tokens = re.findall(r"[а-яёА-ЯЁ]+", text.lower())
    return tokens

def lemmatize(tokens):
    lemmas = [morph.parse(word)[0].normal_form for word in tokens]
    return lemmas
