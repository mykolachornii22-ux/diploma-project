# -*- coding: utf-8 -*-
"""
app.py — фабрика Flask-застосунку.
Відповідає за ініціалізацію, конфігурацію та реєстрацію Blueprint.
"""

import os
import logging

import time
from flask import Flask, jsonify

from routes import bp as routes_bp
from image_processor import UPLOAD_FOLDER, clear_upload_folder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger(__name__)


def create_app() -> Flask:
    """
    Фабрична функція застосунку (Application Factory Pattern).
    Рекомендований підхід у Flask для кращої тестованості та масштабованості.
    """
    app = Flask(__name__)

    # ── Конфігурація ─────────────────────────────────────────────
    # Ліміт розміру файлу: 16 МБ — захист від DoS великими завантаженнями
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

    # Створення папки для тимчасових файлів при старті
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # ── Blueprint ─────────────────────────────────────────────────
    app.register_blueprint(routes_bp)

    # ── Обробники помилок ─────────────────────────────────────────

    @app.errorhandler(413)
    def too_large(error):
        """HTTP 413 — файл перевищує MAX_CONTENT_LENGTH."""
        return jsonify({'error': 'Розмір файлу перевищує ліміт (16 МБ).'}), 413

    @app.errorhandler(404)
    def not_found(error):
        """HTTP 404 — маршрут не знайдено."""
        return jsonify({'error': 'Маршрут не знайдено.'}), 404

    @app.errorhandler(405)
    def method_not_allowed(error):
        """HTTP 405 — метод не підтримується."""
        return jsonify({'error': 'Метод не підтримується для цього маршруту.'}), 405

    @app.errorhandler(500)
    def internal_error(error):
        """HTTP 500 — загальна внутрішня помилка."""
        log.exception("Необроблена серверна помилка")
        return jsonify({'error': 'Внутрішня помилка сервера.'}), 500

    # ── Health check ──────────────────────────────────────────────
    _start_time = time.time()

    @app.route('/health')
    def health():
        """GET /health — перевірка стану застосунку для Docker/AWS."""
        return jsonify({
            'status' : 'ok',
            'uptime' : round(time.time() - _start_time, 1),
        }), 200

    log.info("Flask-застосунок ініціалізовано")
    return app


if __name__ == '__main__':
    clear_upload_folder()
    app = create_app()
    # debug=True лише для локальної розробки;
    # у production використовується Gunicorn (Dockerfile)
    app.run(debug=True, host='0.0.0.0', port=5000)
