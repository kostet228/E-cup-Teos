import os
import torch

from pre.find_some_suspicious.find_n_gramms import find_ngrams_in_text as find_ngrams_in_text
from pre.find_some_suspicious.unicode_tricks import count_unicode_tricks
from pre.preprocessing_picture.preprocessing_picture import CLIPEncoder
from pre.ocr.pytesseract_ocr import ocr_image_fast

if __name__ == '__main__':
    input_file_path = 'input.txt'
    picture_to_process = '2025-08-11 13.17.09.jpg'
    ngrams_file_path = os.path.join('pre', 'find_some_suspicious', 'n-gramms.txt')

    # Проверка существования входных файлов
    missing = []
    if not os.path.exists(input_file_path):
        missing.append(input_file_path)
    if not os.path.exists(picture_to_process):
        missing.append(picture_to_process)
    if not os.path.exists(ngrams_file_path):
        missing.append(ngrams_file_path)

    if missing:
        print(f"\nОшибка: Отсутствуют необходимые файлы: {missing}")
        print("Проверьте наличие input.txt, картинки и n-gramms.txt рядом со скриптом.")
    else:
        # --- Обработка текста из input.txt ---
        with open(input_file_path, 'r', encoding='utf-8') as f:
            source_text = f.read()

        found_ngrams = find_ngrams_in_text(source_text, ngrams_file_path)
        print("--- РЕЗУЛЬТАТ 1: Поиск N-грамм в input.txt ---")
        if found_ngrams:
            print(f"Найдены 'подозрительные' фразы: {found_ngrams}\n")
        else:
            print("'Подозрительны' фраз не найдено.\n")

        suspicious_words_count = count_unicode_tricks(source_text)
        print("--- РЕЗУЛЬТАТ 2: Анализ подозрительных слов в input.txt ---")
        print(f"Найдено подозрительных слов: {suspicious_words_count}\n")

        encoder = CLIPEncoder()

        print("--- РЕЗУЛЬТАТ 3: Перевод картинки в вектор ---")
        image_embedding = encoder.encode_images([picture_to_process])
        if image_embedding is not None:
            try:
                shape = image_embedding.shape
            except Exception:
                shape = (len(image_embedding),)
            print(f"✓ Вектор для '{picture_to_process}' получен, размер: {shape}\n")
        else:
            print(f"✗ Не удалось получить вектор для '{picture_to_process}'.\n")

        # --- Перевод исходного текста в вектор ---
        print("--- РЕЗУЛЬТАТ 4: Перевод текста из input.txt в вектор ---")
        text_embedding = encoder.encode_text(source_text)
        if text_embedding is not None:
            try:
                tshape = text_embedding.shape
            except Exception:
                tshape = (len(text_embedding),)
            print(f"Вектор для текста из 'input.txt' получен, размер: {tshape}\n")
        else:
            print(f"Не удалось получить вектор для текста.\n")

        # --- OCR: распознавание текста с картинки ---
        print("--- РЕЗУЛЬТАТ 5: OCR текста из картинки ---")
        try:
            ocr_text, ocr_conf, ocr_data = ocr_image_fast(picture_to_process)
        except Exception as e:
            print(f"Ошибка при OCR: {e}")
            ocr_text, ocr_conf, ocr_data = "", 0.0, None

        print(f"Средняя уверенность OCR: {ocr_conf:.2f}")
        if ocr_text.strip():
            print(f"Распознанный текст (фрагмент, первые 1000 символов):\n{ocr_text[:1000]}\n")
        else:
            print("Текст с картинки не распознан или пуст.\n")

        print("--- РЕЗУЛЬТАТ 6: Поиск N-грамм в тексте с картинки ---")
        found_ngrams_img = find_ngrams_in_text(ocr_text, ngrams_file_path) if ocr_text else []
        if found_ngrams_img:
            print(f"Найдены 'подозрительные' фразы в OCR: {found_ngrams_img}\n")
        else:
            print("'Подозрительны' фраз в OCR не найдено.\n")

        print("--- РЕЗУЛЬТАТ 7: Перевод распознанного текста в вектор ---")
        if ocr_text:
            ocr_text_embedding = encoder.encode_text(ocr_text)
            if ocr_text_embedding is not None:
                try:
                    oshape = ocr_text_embedding.shape
                except Exception:
                    oshape = (len(ocr_text_embedding),)
                print(f"Вектор для OCR-текста получен, размер: {oshape}\n")
            else:
                print("Не удалось получить вектор для OCR-текста.\n")
        else:
            print("Пропускаю перевод в вектор — текст отсутствует.\n")

        print("--- ГОТОВО: Все этапы выполнены. ---")