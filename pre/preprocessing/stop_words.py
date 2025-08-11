from nltk.corpus import stopwords


def stop_words(tokens_list: list) -> list:
    russian_stopwords = stopwords.words("russian")

    filtered_tokens = [
        word for word in tokens_list
        if word.isascii() or word.lower() not in russian_stopwords
    ]

    return filtered_tokens