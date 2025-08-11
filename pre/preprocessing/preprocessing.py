from .cleanHTML import cleanHTML
from .unicode_normalize import unicode_normalize
from .normalize_registr import text_to_lower
from .RegEx import clean_pattern
from .to_tokens import to_tokens
from .stop_words import stop_words
from .lemmatization import lemmatization
import nltk


def setup_nltk():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')


def text_processing(text):
    # setup_nltk()

    text_after_html = cleanHTML(text)

    text_after_unicode = unicode_normalize(text_after_html)

    text_after_lower = text_to_lower(text_after_unicode)

    text_after_regex = clean_pattern(text_after_lower)

    tokens = to_tokens(text_after_regex)

    tokens_without_stopwords = stop_words(tokens)

    final_result = lemmatization(tokens_without_stopwords)
    return final_result