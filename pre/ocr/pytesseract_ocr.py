_GLOBAL_EASYOCR_READER = None

def get_easyocr_reader(lang_list=('en','ru'), use_gpu=False):
    global _GLOBAL_EASYOCR_READER
    if _GLOBAL_EASYOCR_READER is None:
        import easyocr
        _GLOBAL_EASYOCR_READER = easyocr.Reader(list(lang_list), gpu=use_gpu)
    return _GLOBAL_EASYOCR_READER


def ocr_image_fast(image_path: str,
                   lang_list=('en', 'ru'),
                   use_gpu: bool = False,
                   resize_max_width: int = 1200,
                   clahe: bool = True,
                   debug: bool = False):
    import numpy as np
    from PIL import Image
    import cv2

    reader = get_easyocr_reader(lang_list=lang_list, use_gpu=use_gpu)

    # загрузка и конвертация
    pil = Image.open(image_path).convert('RGB')
    img = np.array(pil)

    # ускоряющий ресайз: уменьшаем очень большие изображения (OPPOSITE to earlier upscales)
    # уменьшение часто даёт выигрыш по времени без сильной потери качества
    h, w = img.shape[:2]
    if w > resize_max_width:
        scale = resize_max_width / float(w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # лёгкая контрастная обработка (не дорогая)
    if clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l2 = clahe_op.apply(l)
        img = cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2RGB)

    # распознавание (detail=1 -> bbox, text, conf)
    results = reader.readtext(img, detail=1, paragraph=False)

    texts = [r[1].strip() for r in results if r[1] and r[1].strip()]
    confs = []
    for r in results:
        try:
            if r[2] is not None:
                confs.append(float(r[2]))
        except Exception:
            pass

    full_text = "\n".join(texts)
    avg_conf = float(np.mean(confs)) if confs else 0.0

    if debug:
        return full_text, avg_conf, results
    return full_text, avg_conf, results
