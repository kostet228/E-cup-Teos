import unicodedata

def unicode_normalize(mixed_text):
    normalized_text = unicodedata.normalize('NFKC', mixed_text)
    return normalized_text