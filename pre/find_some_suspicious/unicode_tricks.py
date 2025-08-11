import unicodedata
import re

def calculate_meaningful_distance(s1: str, s2: str) -> int:
    distance = 0
    for char1, char2 in zip(s1, s2):
        if char1 != char2:
            if char1.isdigit() and char2.isdigit():
                continue
            distance += 1
    return distance

def contains_multiple_scripts(word: str) -> bool:
    if len(word) < 2:
        return False

    scripts = set()
    for char in word:
        if not char.isalpha():
            continue

        try:
            name = unicodedata.name(char)
            if 'CYRILLIC' in name:
                scripts.add('cyrillic')
            elif 'LATIN' in name:
                scripts.add('latin')

        except ValueError:

            continue

        if len(scripts) > 1:
            return True

    return False


def count_unicode_tricks(text: str) -> int:
    original_words = re.findall(r'\w+', text)
    suspicious_words_set = set()

    for original_word in original_words:
        if contains_multiple_scripts(original_word):
            suspicious_words_set.add(original_word)
            continue

        normalized_word = unicodedata.normalize('NFKC', original_word)

        if original_word != normalized_word:
            if len(original_word) != len(normalized_word):
                suspicious_words_set.add(original_word)
            else:
                distance = calculate_meaningful_distance(original_word, normalized_word)
                if 1 <= distance <= 2:
                    suspicious_words_set.add(original_word)

    return len(suspicious_words_set)
