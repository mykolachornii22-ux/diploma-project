# -*- coding: utf-8 -*-
"""
image_processor.py — ядро обробки зображень.
Відповідає за завантаження, хешування та порівняння зображень.
Повністю незалежний від Flask — може використовуватись як окремий модуль.
"""

import os
import logging
import cv2
import numpy as np
from PIL import Image
import imagehash
import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List

from imagehash import ImageHash

# ── Логування ────────────────────────────────────────────────────
# basicConfig не викликається тут — конфігурація логування централізована в app.py
log = logging.getLogger(__name__)

# ── Константи ────────────────────────────────────────────────────
UPLOAD_FOLDER     = 'uploads'
HASH_SIZE         = 8                           # 8×8 = 64-бітний хеш
MAX_HASH_DISTANCE = HASH_SIZE ** 2              # 64
ALLOWED_EXT       = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')


# ── Завантаження зображень ────────────────────────────────────────

def load_image_cv(path: str) -> np.ndarray:
    """
    Завантажує зображення через OpenCV з підтримкою Unicode-шляхів.

    cv2.imread() не підтримує не-ASCII шляхи на Windows,
    тому використовуємо np.fromfile() + cv2.imdecode().

    Raises:
        ValueError: якщо файл не існує або не може бути декодований.
    """
    try:
        raw = np.fromfile(path, dtype=np.uint8)
    except (FileNotFoundError, OSError) as e:
        raise ValueError(f"Неможливо прочитати зображення: {path}") from e

    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Неможливо прочитати зображення: {path}")
    log.debug("Завантажено зображення: %s  розмір: %s", path, img.shape)
    return img


def _cv_to_pil(cv_image: np.ndarray) -> Image.Image:
    """Конвертує BGR-масив OpenCV у PIL Image (RGB)."""
    return Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))


# ── Алгоритми хешування ───────────────────────────────────────────

def get_dhash(cv_image: np.ndarray) -> ImageHash:
    """
    dHash (Difference Hash).
    Аналізує горизонтальні градієнти пікселів у 9×8 сітці.
    Швидкий, стійкий до малих змін яскравості.
    """
    return imagehash.dhash(_cv_to_pil(cv_image), hash_size=HASH_SIZE)


def get_phash(cv_image: np.ndarray) -> ImageHash:
    """
    pHash (Perceptual Hash) на основі DCT.
    Аналізує низькочастотні компоненти зображення.
    Стійкий до JPEG-стиснення та кольорових фільтрів.
    """
    return imagehash.phash(_cv_to_pil(cv_image), hash_size=HASH_SIZE)


def get_ahash(cv_image: np.ndarray) -> ImageHash:
    """
    aHash (Average Hash).
    Порівнює кожен піксель зменшеного зображення 8×8 із середнім значенням
    яскравості. Найпростіший та найшвидший алгоритм, однак найменш стійкий
    до змін яскравості та контрасту. Використовується для базового аналізу
    або попередньої фільтрації перед точнішими алгоритмами.
    """
    return imagehash.average_hash(_cv_to_pil(cv_image), hash_size=HASH_SIZE)


def _get_hash_func(method: str):
    """Повертає хеш-функцію за назвою методу ('dhash', 'phash', 'ahash')."""
    m = method.lower()
    if m == 'phash':
        return get_phash
    if m == 'ahash':
        return get_ahash
    return get_dhash  # dhash за замовчуванням


# ── Нормалізація схожості ─────────────────────────────────────────

def calculate_similarity(hash1: ImageHash, hash2: ImageHash) -> float:
    """
    Обчислює нормований показник схожості [0.0; 1.0].

    similarity = 1 - hamming_distance / max_distance
    Результат обмежується до діапазону [0; 1].
    """
    distance = hash1 - hash2
    score = 1.0 - (distance / MAX_HASH_DISTANCE)
    return round(max(0.0, min(1.0, score)), 4)


# ── Порівняння 1:1 ────────────────────────────────────────────────

def compare_images(
    filepath1: str,
    filepath2: str,
    method: str = 'dhash'
) -> Dict[str, Any]:
    """
    Порівнює два зображення за вибраним алгоритмом.

    Args:
        filepath1: шлях до першого зображення.
        filepath2: шлях до другого зображення.
        method: 'dhash' або 'phash'.

    Returns:
        Словник з ключами: method, score, hash1, hash2, distance.

    Raises:
        ValueError: якщо файл не вдалося завантажити.
    """
    method = method.lower()
    get_hash = _get_hash_func(method)

    img_a = load_image_cv(filepath1)
    img_b = load_image_cv(filepath2)

    hash_a = get_hash(img_a)
    hash_b = get_hash(img_b)

    distance = int(hash_a - hash_b)
    score    = calculate_similarity(hash_a, hash_b)

    log.info("Порівняння [%s]: score=%.4f  distance=%d", method.upper(), score, distance)

    return {
        'method'  : method.upper(),
        'score'   : score,
        'hash1'   : str(hash_a),
        'hash2'   : str(hash_b),
        'distance': distance,
    }


# ── Пошук у AWS S3 ────────────────────────────────────────────────

def compare_images_in_s3(
    reference_path: str,
    bucket_name:    str,
    s3_prefix:      str,
    threshold:      float = 0.8,
    method:         str   = 'dhash'
) -> List[Dict[str, Any]]:
    """
    Порівнює еталонне зображення з усіма зображеннями у S3-префіксі.

    Підтримує пагінацію AWS (list_objects_v2 повертає до 1000 об'єктів
    за запит), тому коректно працює з колекціями будь-якого розміру.
    Зображення завантажуються безпосередньо у пам'ять (без збереження
    на диск) через s3.get_object().

    Args:
        reference_path: шлях до еталонного зображення на диску.
        bucket_name:    назва S3-бакету.
        s3_prefix:      префікс шляху (напр. 'catalog/images/').
        threshold:      мінімальний поріг схожості [0.0; 1.0].
        method:         'dhash' або 'phash'.

    Returns:
        Список збігів, відсортованих за спаданням схожості.
        Кожен елемент: { filename, similarity, distance }.

    Raises:
        RuntimeError: при проблемах з AWS-автентифікацією або доступом.
    """
    method   = method.lower()
    get_hash = _get_hash_func(method)
    results: List[Dict[str, Any]] = []

    # ── Ініціалізація boto3 ──────────────────────────────────────
    s3 = boto3.client('s3')

    # ── Хеш еталону обчислюється ОДИН РАЗ ───────────────────────
    ref_img  = load_image_cv(reference_path)
    ref_hash = get_hash(ref_img)
    log.info("Еталонний хеш [%s]: %s", method.upper(), ref_hash)

    # ── Збір ключів зображень з пагінацією ───────────────────────
    keys: List[str] = []
    continuation_token = None

    while True:
        list_kwargs: Dict[str, Any] = {
            'Bucket': bucket_name,
            'Prefix': s3_prefix,
        }
        if continuation_token:
            list_kwargs['ContinuationToken'] = continuation_token

        try:
            response = s3.list_objects_v2(**list_kwargs)
        except NoCredentialsError:
            raise RuntimeError(
                "AWS-ключі не знайдено. Передайте їх через змінні середовища "
                "AWS_ACCESS_KEY_ID та AWS_SECRET_ACCESS_KEY."
            )
        except ClientError as e:
            code = e.response['Error']['Code']
            raise RuntimeError(f"Помилка доступу до S3 ({code}): {e}")

        for item in response.get('Contents', []):
            key = item['Key']
            if key.endswith('/'):
                continue
            if os.path.splitext(key)[1].lower() not in ALLOWED_EXT:
                continue
            keys.append(key)

        if response.get('IsTruncated'):
            continuation_token = response['NextContinuationToken']
        else:
            break

    log.info("Знайдено %d зображень у бакеті, починаємо паралельну обробку", len(keys))

    # ── Паралельне завантаження та порівняння ────────────────────
    def _process_key(key: str) -> Dict[str, Any] | None:
        try:
            body   = s3.get_object(Bucket=bucket_name, Key=key)['Body'].read()
            np_arr = np.frombuffer(body, np.uint8)
            img    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if img is None:
                log.warning("Пошкоджене зображення, пропускаємо: %s", key)
                return None

            img_hash = get_hash(img)
            score    = calculate_similarity(ref_hash, img_hash)
            distance = int(ref_hash - img_hash)

            if score >= threshold:
                log.debug("Збіг: %s  %.1f%%", key, score * 100)
                return {
                    'filename'  : key,
                    'similarity': round(score * 100, 2),
                    'distance'  : distance,
                }
        except ClientError as e:
            log.error("S3 ClientError для %s: %s", key, e)
        except Exception as e:
            log.error("Помилка при обробці %s: %s", key, e)
        return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_process_key, key): key for key in keys}
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                results.append(result)

    log.info(
        "Пошук завершено: переглянуто %d об'єктів, знайдено %d збігів",
        len(keys), len(results)
    )

    return sorted(results, key=lambda x: x['similarity'], reverse=True)


# ── Завантаження у AWS S3 ────────────────────────────────────────

def upload_images_to_s3(
    file_paths:     List[str],
    original_names: List[str],
    bucket_name:    str,
    session_prefix: str,
) -> Dict[str, Any]:
    """
    Завантажує список зображень у S3-бакет під унікальним session prefix.

    Args:
        file_paths:     тимчасові локальні шляхи до файлів.
        original_names: оригінальні імена файлів (для ключа в S3).
        bucket_name:    назва S3-бакету.
        session_prefix: унікальний префікс сесії (напр. 'uploads/uuid/').

    Returns:
        { uploaded: [s3_keys], failed: [filenames] }

    Raises:
        RuntimeError: при проблемах з AWS-автентифікацією або доступом.
    """
    s3: Any = boto3.client('s3')
    uploaded: List[str] = []
    failed:   List[str] = []

    for path, name in zip(file_paths, original_names):
        s3_key = f"{session_prefix}{name}"
        try:
            s3.upload_file(path, bucket_name, s3_key)
            uploaded.append(s3_key)
            log.info("Завантажено: %s → s3://%s/%s", name, bucket_name, s3_key)
        except NoCredentialsError:
            raise RuntimeError(
                "AWS-ключі не знайдено. Передайте їх через змінні середовища "
                "AWS_ACCESS_KEY_ID та AWS_SECRET_ACCESS_KEY."
            )
        except ClientError as e:
            log.error("Помилка завантаження %s: %s", name, e)
            failed.append(name)

    log.info("Завантаження завершено: %d успішно, %d помилок", len(uploaded), len(failed))
    return {'uploaded': uploaded, 'failed': failed}


# ── Управління тимчасовими файлами ────────────────────────────────

def clear_upload_folder() -> None:
    """Видаляє всі файли з тимчасової папки uploads/."""
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    removed = 0
    for fname in os.listdir(UPLOAD_FOLDER):
        fpath = os.path.join(UPLOAD_FOLDER, fname)
        try:
            if os.path.isfile(fpath) or os.path.islink(fpath):
                os.unlink(fpath)
                removed += 1
        except OSError as e:
            log.warning("Не вдалося видалити %s: %s", fpath, e)
    if removed:
        log.info("Очищено папку uploads/ (%d файл(ів))", removed)
