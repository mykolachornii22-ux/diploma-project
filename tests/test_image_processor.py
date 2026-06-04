# -*- coding: utf-8 -*-
"""
tests/test_image_processor.py — Unit-тести для image_processor.py
Запуск: pytest tests/ -v
"""

import sys
import os

# Додаємо кореневу директорію до PYTHONPATH,
# щоб pytest знаходив image_processor.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import cv2
import imagehash

from image_processor import (
    load_image_cv,
    get_dhash,
    get_phash,
    get_ahash,
    _get_hash_func,
    calculate_similarity,
    compare_images,
)


# ── Fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def black_image():
    """Чорне зображення 100×100 (всі пікселі = 0)."""
    return np.zeros((100, 100, 3), dtype=np.uint8)


@pytest.fixture
def white_image():
    """Біле зображення 100×100 (всі пікселі = 255)."""
    return np.full((100, 100, 3), 255, dtype=np.uint8)


@pytest.fixture
def gradient_image():
    """
    Зображення з горизонтальним градієнтом 0→255 (ліво→право).
    dHash аналізує горизонтальні градієнти, тому це зображення матиме
    унікальний хеш з усіма одиницями (піксель завжди зростає вправо).
    """
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    for col in range(100):
        img[:, col, :] = col * 255 // 99
    return img


@pytest.fixture
def reverse_gradient_image():
    """
    Зображення з горизонтальним градієнтом 255→0 (ліво→право).
    Протилежний градієнт → інший dHash (всі нулі замість одиниць).
    """
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    for col in range(100):
        img[:, col, :] = 255 - col * 255 // 99
    return img


@pytest.fixture
def saved_black(tmp_path, black_image):
    """Зберігає чорне зображення у tmp_path та повертає шлях."""
    path = str(tmp_path / "black.png")
    cv2.imwrite(path, black_image)
    return path


@pytest.fixture
def saved_gradient(tmp_path, gradient_image):
    """Зберігає градієнтне зображення у tmp_path та повертає шлях."""
    path = str(tmp_path / "gradient.png")
    cv2.imwrite(path, gradient_image)
    return path


@pytest.fixture
def saved_reverse(tmp_path, reverse_gradient_image):
    """Зберігає зворотно-градієнтне зображення у tmp_path та повертає шлях."""
    path = str(tmp_path / "reverse.png")
    cv2.imwrite(path, reverse_gradient_image)
    return path


# ── Тести: load_image_cv ──────────────────────────────────────────

class TestLoadImageCv:
    def test_valid_file_returns_ndarray(self, saved_black):
        """load_image_cv повертає numpy ndarray для валідного PNG."""
        img = load_image_cv(saved_black)
        assert isinstance(img, np.ndarray)
        assert img.ndim == 3          # H × W × C
        assert img.shape[2] == 3      # 3 канали BGR

    def test_image_shape_correct(self, saved_black):
        """load_image_cv зберігає оригінальний розмір зображення."""
        img = load_image_cv(saved_black)
        assert img.shape[0] == 100
        assert img.shape[1] == 100

    def test_invalid_path_raises_value_error(self):
        """load_image_cv піднімає ValueError для неіснуючого файлу."""
        with pytest.raises(ValueError, match="Неможливо прочитати"):
            load_image_cv("/non/existent/path/image.png")


# ── Тести: функції хешування ──────────────────────────────────────

class TestHashFunctions:
    def test_dhash_returns_imagehash(self, black_image):
        """get_dhash повертає об'єкт ImageHash."""
        result = get_dhash(black_image)
        assert isinstance(result, imagehash.ImageHash)

    def test_phash_returns_imagehash(self, black_image):
        """get_phash повертає об'єкт ImageHash."""
        result = get_phash(black_image)
        assert isinstance(result, imagehash.ImageHash)

    def test_ahash_returns_imagehash(self, black_image):
        """get_ahash повертає об'єкт ImageHash."""
        result = get_ahash(black_image)
        assert isinstance(result, imagehash.ImageHash)

    def test_same_image_same_dhash(self, black_image):
        """Одне і те ж зображення завжди дає однаковий dHash."""
        h1 = get_dhash(black_image)
        h2 = get_dhash(black_image)
        assert h1 == h2

    def test_different_images_different_dhash(self, gradient_image, reverse_gradient_image):
        """Зображення з протилежними градієнтами дають різні dHash."""
        h1 = get_dhash(gradient_image)
        h2 = get_dhash(reverse_gradient_image)
        assert h1 != h2


# ── Тести: _get_hash_func ─────────────────────────────────────────

class TestHashFuncSelector:
    def test_dhash_selector(self):
        """_get_hash_func('dhash') повертає функцію get_dhash."""
        assert _get_hash_func('dhash') is get_dhash

    def test_phash_selector(self):
        """_get_hash_func('phash') повертає функцію get_phash."""
        assert _get_hash_func('phash') is get_phash

    def test_ahash_selector(self):
        """_get_hash_func('ahash') повертає функцію get_ahash."""
        assert _get_hash_func('ahash') is get_ahash

    def test_unknown_method_defaults_to_dhash(self):
        """_get_hash_func з невідомим методом повертає get_dhash за замовчуванням."""
        assert _get_hash_func('unknown') is get_dhash

    def test_case_insensitive(self):
        """_get_hash_func ігнорує регістр."""
        assert _get_hash_func('PHASH') is get_phash
        assert _get_hash_func('AHash') is get_ahash


# ── Тести: calculate_similarity ──────────────────────────────────

class TestCalculateSimilarity:
    def test_identical_hashes_score_is_one(self, black_image):
        """Однакові хеші дають схожість 1.0."""
        h = get_dhash(black_image)
        score = calculate_similarity(h, h)
        assert score == 1.0

    def test_totally_different_score_less_than_one(self, gradient_image, reverse_gradient_image):
        """Зображення з протилежними градієнтами дають схожість < 1.0."""
        h1 = get_dhash(gradient_image)
        h2 = get_dhash(reverse_gradient_image)
        score = calculate_similarity(h1, h2)
        assert 0.0 <= score < 1.0

    def test_score_always_in_range(self, gradient_image, reverse_gradient_image):
        """Схожість завжди в діапазоні [0.0, 1.0] для будь-якого алгоритму."""
        for fn in [get_dhash, get_phash, get_ahash]:
            h1 = fn(gradient_image)
            h2 = fn(reverse_gradient_image)
            score = calculate_similarity(h1, h2)
            assert 0.0 <= score <= 1.0


# ── Тести: compare_images ─────────────────────────────────────────

class TestCompareImages:
    def test_returns_required_keys(self, saved_gradient, saved_reverse):
        """compare_images повертає словник з усіма необхідними ключами."""
        result = compare_images(saved_gradient, saved_reverse)
        assert {'method', 'score', 'hash1', 'hash2', 'distance'} <= result.keys()

    def test_same_image_score_one(self, saved_black):
        """Порівняння зображення з самим собою — схожість 1.0, відстань 0."""
        result = compare_images(saved_black, saved_black)
        assert result['score'] == 1.0
        assert result['distance'] == 0

    def test_dhash_method_label(self, saved_gradient, saved_reverse):
        """compare_images з dhash повертає method='DHASH'."""
        result = compare_images(saved_gradient, saved_reverse, method='dhash')
        assert result['method'] == 'DHASH'

    def test_phash_method_label(self, saved_gradient, saved_reverse):
        """compare_images з phash повертає method='PHASH'."""
        result = compare_images(saved_gradient, saved_reverse, method='phash')
        assert result['method'] == 'PHASH'

    def test_ahash_method_label(self, saved_gradient, saved_reverse):
        """compare_images з ahash повертає method='AHASH'."""
        result = compare_images(saved_gradient, saved_reverse, method='ahash')
        assert result['method'] == 'AHASH'

    def test_invalid_file_raises_value_error(self):
        """compare_images піднімає ValueError для неіснуючого файлу."""
        with pytest.raises(ValueError):
            compare_images("/invalid/path.png", "/another/invalid.png")

    def test_distance_is_non_negative_integer(self, saved_gradient, saved_reverse):
        """Відстань Хеммінга завжди є невід'ємним цілим числом."""
        result = compare_images(saved_gradient, saved_reverse)
        assert isinstance(result['distance'], int)
        assert result['distance'] >= 0
