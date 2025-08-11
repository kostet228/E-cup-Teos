import pymorphy3

morph = pymorphy3.MorphAnalyzer()

def lemmatization(words_to_lemmatize: list) -> list:
    lemmatized_words = []
    for word in words_to_lemmatize:
        p = morph.parse(word)[0]
        lemmatized_words.append(p.normal_form)
    return lemmatized_words