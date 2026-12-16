import joblib
import pandas as pd
import re
try:
    from src.preprocessing import tokenize, lemmatize
    from src.features import lexical_features, get_pos_features, get_level_features
except ModuleNotFoundError:
    from preprocessing import tokenize, lemmatize
    from features import lexical_features, get_pos_features, get_level_features
from scipy.sparse import hstack

model = joblib.load("models/logreg_model.pkl")
tfidf = joblib.load("models/tfidf.pkl")
scaler = joblib.load("models/scaler.pkl")
level_sets = joblib.load("models/level_sets.pkl")

def extract_features(text):
    tokens = tokenize(text)
    lemmas = lemmatize(tokens)
    features = {}
    features["char_count"] = len(text)
    features["sentence_count"] = len(re.split(r'[.!?]+', text)) - 1
    features["word_count"] = len(text.split())

    if features["sentence_count"] > 0:
        features["avg_sent_len"] = features["word_count"] / features["sentence_count"]
    else:
        features["avg_sent_len"] = 0

    features.update(lexical_features(tokens, lemmas))
    features.update(get_pos_features(tokens))
    level_features = get_level_features(lemmas, level_sets)
    for level, value in level_features.items():
        features["level_" + level] = value
    return features

def predict_level(text):
    features = extract_features(text)
    X_num = pd.DataFrame([features])
    X_num = X_num[[
        "char_count", "sentence_count", "word_count", "avg_sent_len",
        "unique_lemmas", "lexical_variety",
        "nouns", "verbs", "adjectives", "adverbs", "pronouns",
        "gerunds", "participles",
        "level_A1", "level_A2", "level_B1", "level_B2", "level_C1"
    ]]
    X_num_scaled = scaler.transform(X_num)
    X_text = tfidf.transform([text])
    X_full = hstack([X_text, X_num_scaled])
    prediction = model.predict(X_full)
    probabilities = model.predict_proba(X_full)[0]
    return prediction[0], probabilities

#text = text = "Многие думают, что большой город — это только шум, пробки и вечная спешка. Но если пожить в нём хотя бы пару месяцев, привычный ритм начинает ощущаться иначе. В мегаполисе всегда есть выбор: можно утром выпить кофе в маленькой кофейне у метро, днём поработать в библиотеке или коворкинге, а вечером попасть на выставку или в кино, даже если решение пришло в последний момент. Правда, за это удобство приходится платить. В час пик дорога от дома до университета или офиса может занять в два раза больше времени, а в выходные хочется уехать подальше от асфальта — к лесу или реке. Поэтому идеальный вариант для многих — жить рядом с крупным центром, но не в самом его эпицентре: так и возможности под рукой, и воздух поспокойнее."
#level, probabilities = predict_level(text)
#print("Уровень:", level)
#for name, probability in zip(model.classes_, probabilities):
#   print(name, probability * 100, "%")