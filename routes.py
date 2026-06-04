# -*- coding: utf-8 -*-
"""
routes.py — HTTP-маршрути Flask та валідація вхідних даних.
Є «тонким шаром» між HTTP-протоколом та бізнес-логікою image_processor.py.
"""

import os
import uuid
import logging

from flask import Blueprint, render_template, request, jsonify

from werkzeug.utils import secure_filename

from image_processor import (
    compare_images,
    compare_images_in_s3,
    upload_images_to_s3,
    UPLOAD_FOLDER,
)

log = logging.getLogger(__name__)
bp  = Blueprint('routes', __name__)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}
VALID_METHODS      = {'dhash', 'phash', 'ahash'}


# ── Хелпери ───────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    """Перевіряє, чи має файл дозволене розширення."""
    return (
        '.' in filename and
        filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def _save_temp(file_storage) -> str:
    """
    Зберігає файл під унікальним UUID-іменем у папці uploads/.
    Повертає повний шлях до збереженого файлу.
    """
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    ext      = os.path.splitext(file_storage.filename)[1]
    filename = str(uuid.uuid4()) + ext
    path     = os.path.join(UPLOAD_FOLDER, filename)
    file_storage.save(path)
    return path


def _remove(*paths: str) -> None:
    """Видаляє тимчасові файли (ігнорує відсутні)."""
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.unlink(p)
        except OSError as e:
            log.warning("Не вдалося видалити тимч. файл %s: %s", p, e)


# ── Маршрути ──────────────────────────────────────────────────────

@bp.route('/')
def index():
    """Головна сторінка (SPA)."""
    # Примітка: clear_upload_folder() НЕ викликається тут, щоб уникнути
    # race condition при паралельних запитах. Очистка відбувається
    # лише під час старту застосунку (app.py → if __name__ == '__main__').
    return render_template('index.html')


@bp.route('/compare', methods=['POST'])
def compare_api():
    """
    POST /compare
    Порівнює два завантажених зображення.

    Form-data:
        file1    — перший файл зображення
        file2    — другий файл зображення
        method   — 'dhash' або 'phash' (за замовчуванням 'dhash')

    Returns JSON:
        { method, score, hash1, hash2, distance, success }
    """
    # ── Валідація вхідних даних ──────────────────────────────────
    if 'file1' not in request.files or 'file2' not in request.files:
        return jsonify({'error': 'Потрібні обидва файли: file1 та file2.'}), 400

    file1 = request.files['file1']
    file2 = request.files['file2']

    if not file1.filename or not file2.filename:
        return jsonify({'error': 'Файли не вибрано.'}), 400

    if not allowed_file(file1.filename) or not allowed_file(file2.filename):
        return jsonify({
            'error': f'Непідтримуваний формат файлу. Дозволені: {", ".join(ALLOWED_EXTENSIONS)}.'
        }), 400

    method = request.form.get('method', 'dhash').lower()
    if method not in VALID_METHODS:
        method = 'dhash'

    # ── Збереження тимчасових файлів ────────────────────────────
    path1 = path2 = None
    try:
        path1 = _save_temp(file1)
        path2 = _save_temp(file2)

        result = compare_images(path1, path2, method=method)
        result['success'] = True
        return jsonify(result)

    except ValueError as e:
        log.error("Помилка при порівнянні: %s", e)
        return jsonify({'error': str(e)}), 422

    except Exception as e:
        log.exception("Неочікувана помилка при порівнянні")
        return jsonify({'error': 'Внутрішня помилка сервера при обробці зображень.'}), 500

    finally:
        _remove(path1, path2)


@bp.route('/search_folder', methods=['POST'])
def search_api():
    """
    POST /search_folder
    Шукає схожі зображення у вказаному S3-бакеті.

    Form-data:
        base_file     — еталонне зображення
        s3_bucket     — назва S3-бакету
        s3_prefix     — префікс шляху (напр. 'photos/')
        threshold     — поріг схожості у відсотках [0–100], за замовч. 80
        search_method — 'dhash' або 'phash', за замовч. 'dhash'

    Returns JSON:
        { success, results: [{ filename, similarity, distance }] }
    """
    # ── Валідація ────────────────────────────────────────────────
    if 'base_file' not in request.files:
        return jsonify({'error': 'Відсутній файл base_file.'}), 400

    ref_file    = request.files['base_file']
    bucket_name = request.form.get('s3_bucket', '').strip()
    s3_prefix   = request.form.get('s3_prefix', '').strip()

    if not ref_file.filename:
        return jsonify({'error': 'Еталонний файл не вибрано.'}), 400

    if not allowed_file(ref_file.filename):
        return jsonify({
            'error': f'Непідтримуваний формат файлу. Дозволені: {", ".join(ALLOWED_EXTENSIONS)}.'
        }), 400

    if not bucket_name:
        return jsonify({'error': 'Вкажіть назву S3 Bucket.'}), 400

    if not s3_prefix:
        return jsonify({'error': 'Вкажіть S3 Prefix (шлях до папки).'}), 400

    # Конвертація порогу з відсотків у дробове число
    try:
        threshold_pct = float(request.form.get('threshold', 80))
        if not (0 <= threshold_pct <= 100):
            raise ValueError
        threshold = threshold_pct / 100.0
    except ValueError:
        return jsonify({'error': 'Поріг схожості має бути числом від 0 до 100.'}), 400

    method = request.form.get('search_method', 'dhash').lower()
    if method not in VALID_METHODS:
        method = 'dhash'

    # ── Виконання пошуку ─────────────────────────────────────────
    ref_path = None
    try:
        ref_path = _save_temp(ref_file)

        results = compare_images_in_s3(
            reference_path=ref_path,
            bucket_name=bucket_name,
            s3_prefix=s3_prefix,
            threshold=threshold,
            method=method,
        )

        return jsonify({'success': True, 'results': results})

    except RuntimeError as e:
        # Помилки AWS (ключі, доступ, бакет)
        log.error("AWS помилка при пошуку: %s", e)
        return jsonify({'error': str(e)}), 502

    except Exception as e:
        log.exception("Неочікувана помилка при пошуку в S3")
        return jsonify({'error': 'Внутрішня помилка сервера при пошуку.'}), 500

    finally:
        _remove(ref_path)


@bp.route('/upload_to_s3', methods=['POST'])
def upload_to_s3_api():
    """
    POST /upload_to_s3
    Завантажує зображення користувача у S3-бакет під унікальним session prefix.

    Form-data:
        files[]        — масив файлів зображень
        s3_bucket      — назва S3-бакету
        session_prefix — (опційно) існуючий prefix сесії для дозавантаження

    Returns JSON:
        { success, session_prefix, uploaded_count, failed_count, failed }
    """
    files = request.files.getlist('files[]')
    bucket_name    = request.form.get('s3_bucket', '').strip()
    session_prefix = request.form.get('session_prefix', '').strip()

    if not files or all(f.filename == '' for f in files):
        return jsonify({'error': 'Файли не вибрано.'}), 400

    if not bucket_name:
        return jsonify({'error': 'Вкажіть назву S3 Bucket.'}), 400

    # Новий унікальний prefix якщо не передано існуючий
    if not session_prefix:
        session_prefix = f"uploads/{uuid.uuid4()}/"

    # Фільтрація та збереження валідних файлів
    saved: list[tuple[str, str]] = []   # (temp_path, original_name)
    for f in files:
        if not f.filename or not allowed_file(f.filename):
            continue
        safe_name = secure_filename(f.filename)
        if not safe_name:
            continue
        path = _save_temp(f)
        saved.append((path, safe_name))

    if not saved:
        return jsonify({'error': 'Жоден файл не пройшов валідацію формату.'}), 400

    try:
        result = upload_images_to_s3(
            file_paths=[p for p, _ in saved],
            original_names=[n for _, n in saved],
            bucket_name=bucket_name,
            session_prefix=session_prefix,
        )
        return jsonify({
            'success':        True,
            'session_prefix': session_prefix,
            'uploaded_count': len(result['uploaded']),
            'failed_count':   len(result['failed']),
            'failed':         result['failed'],
        })

    except RuntimeError as e:
        log.error("AWS помилка при завантаженні: %s", e)
        return jsonify({'error': str(e)}), 502

    except Exception:
        log.exception("Неочікувана помилка при завантаженні в S3")
        return jsonify({'error': 'Внутрішня помилка сервера при завантаженні.'}), 500

    finally:
        _remove(*[p for p, _ in saved])
