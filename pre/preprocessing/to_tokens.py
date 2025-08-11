from nltk.tokenize import word_tokenize
def to_tokens(text_to_tokenize):
    words = word_tokenize(text_to_tokenize, language='russian')
    return words
