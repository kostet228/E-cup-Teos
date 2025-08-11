import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image, UnidentifiedImageError
import os
import glob
from tqdm import tqdm


class CLIPEncoder:  # Переименовали для универсальности
    def __init__(self, model_name="openai/clip-vit-base-patch32", batch_size=32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Используемое устройство для обработки: {self.device.upper()}")

        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.batch_size = batch_size
        print("✓ Модель CLIP и процессор успешно загружены.")

    # Старый метод для картинок, немного улучшен
    def encode_images(self, image_paths: list):
        # ... (код этого метода остается без изменений) ...
        all_embeddings = []
        # ... (вся остальная логика метода та же) ...
        for i in tqdm(range(0, len(image_paths), self.batch_size), desc="Обработка пачек изображений"):
            batch_paths = image_paths[i:i + self.batch_size]
            valid_images = []
            for path in batch_paths:
                try:
                    valid_images.append(Image.open(path))
                except (IOError, UnidentifiedImageError, ValueError) as e:
                    print(f"\n! Пропускаю поврежденный файл: {path} (Ошибка: {e})")
            if not valid_images: continue
            inputs = self.processor(images=valid_images, return_tensors="pt", padding=True)
            pixel_values = inputs.pixel_values.to(self.device)
            with torch.no_grad():
                batch_embeddings = self.model.get_image_features(pixel_values=pixel_values)
            all_embeddings.append(batch_embeddings.cpu())

        if not all_embeddings: return None
        return torch.cat(all_embeddings, dim=0)

    # ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼ НОВЫЙ МЕТОД ДЛЯ ТЕКСТА ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
    def encode_text(self, text: str):
        """
        Принимает текстовую строку и возвращает ее семантический эмбеддинг.
        """
        print("\nНачинаю обработку текста...")
        # Токенизируем и подготавливаем текст для модели
        inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True)

        # Перемещаем данные на GPU, если он используется
        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)

        # Получаем эмбеддинг для текста
        with torch.no_grad():
            text_features = self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)

        print("✓ Эмбеддинг текста успешно создан.")
        return text_features.cpu()
    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲