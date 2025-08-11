import os
import re
import pymorphy3

# Создаем анализатор pymorphy3 один раз при загрузке модуля.
# Это гораздо эффективнее, чем создавать его при каждом вызове функции.
morph = pymorphy3.MorphAnalyzer()


def _lemmatize_phrase(phrase: str) -> str:
    """
    Вспомогательная функция, которая токенизирует, лемматизирует и
    соединяет обратно фразу в единую строку.
    Пример: "лучших реплик" -> "хороший реплика"
    """
    # Используем re.findall для надежного извлечения слов и приводим к нижнему регистру
    tokens = re.findall(r'\w+', phrase.lower())
    if not tokens:
        return ""

    # Лемматизируем каждый токен и соединяем их пробелом
    lemmatized_tokens = [morph.parse(token)[0].normal_form for token in tokens]
    return ' '.join(lemmatized_tokens)


def find_ngrams_in_text(text: str, ngrams_file_path: str = 'n-gramms.txt') -> list:
    if not os.path.exists(ngrams_file_path):
        print(f"Ошибка: Файл '{ngrams_file_path}' не найден.")
        return []

    try:
        with open(ngrams_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            original_ngrams = [ngram.strip() for ngram in content.split(',') if ngram.strip()]
    except Exception as e:
        print(f"Ошибка при чтении файла '{ngrams_file_path}': {e}")
        return []

    if not original_ngrams:
        print("Предупреждение: Файл с n-граммами пуст.")
        return []

    lemmatized_text = _lemmatize_phrase(text)

    ngrams_map = {
        _lemmatize_phrase(orig_ngram): orig_ngram
        for orig_ngram in original_ngrams
    }

    found_original_ngrams = []
    for lem_ngram, orig_ngram in ngrams_map.items():
        if lem_ngram and lem_ngram in lemmatized_text:
            found_original_ngrams.append(orig_ngram)

    return found_original_ngrams

