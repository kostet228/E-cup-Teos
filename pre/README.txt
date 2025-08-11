Это директория для преобразования текста в обрабатываемый вид.

в директории find_some_suspicious мы проверяем изначальный текст на что-то подозрительное (на n-граммы и на уловки с юникодом)
в директории preprocessing мы предобрабатываем текст и разбиваем его на токены(пока что просто на отдельные слова потом мб поменяю)

// TODO: написать все нграммы, потестить

Библиотеки для запуска этой директории:
pip install beautifulsoup4
pip install nltk

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

try:
    stopwords.words("russian")
except LookupError:
    nltk.download('stopwords')
try:
    word_tokenize("проверка")
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

pip install pymorphy3
pip install torch transformers Pillow