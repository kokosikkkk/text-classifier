import pymorphy3

def lexical_features(tokens, lemmas):

    word_count = len(tokens)
    unique_lemmas = len(set(lemmas))
    if word_count > 0:
        lexical_variety = unique_lemmas / word_count
    else:
        lexical_variety = 0
    return{
        "word_count": word_count,
        "unique_lemmas": unique_lemmas,
        "lexical_variety": lexical_variety
        
    }

morph = pymorphy3.MorphAnalyzer()

def get_pos_features(tokens):

    pos_tags = [morph.parse(word)[0].tag.POS for word in tokens]
    total_words = len(pos_tags)
    pos_counts = {
        "nouns": pos_tags.count("NOUN"),
        "verbs": pos_tags.count("VERB"),
        "adjectives": pos_tags.count("ADJF"),
        "adverbs": pos_tags.count("ADVB"),
        "pronouns": pos_tags.count("NPRO"),
        "gerunds": pos_tags.count("GRND"),
        "participles": pos_tags.count("PRTF") + pos_tags.count("PRTS")
    }
    pos_features = {}
    for pos, count in pos_counts.items():
        if total_words > 0:
            pos_features[pos] = count / total_words
        else:
            pos_features[pos] = 0
    return pos_features

def get_level_features(lemmas, level_words):

    total_words = len(lemmas)
    level_features ={}
    for level, words in level_words.items():
        count = sum(1 for word in lemmas if word in words)
        if total_words > 0:
            level_features[level] = count / total_words
        else:
            level_features[level] = 0
    return level_features


