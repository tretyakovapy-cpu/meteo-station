import sqlite3
import pickle
import numpy as np

from pathlib import Path
from flask import Flask, jsonify, render_template
from sklearn.metrics import silhouette_score

from climate import climate_bp
from data_gen import generate_batch, random_batch_size

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def add_new_batch(n=None):
    if n is None:
        n = random_batch_size()

    rows = generate_batch(n)

    conn = get_db()
    conn.executemany(
        "INSERT INTO history (Temperature, Humidity) VALUES (?, ?)",
        rows
    )
    conn.commit()
    conn.close()

    return rows

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/train", methods=["POST"])
def train():
    conn = get_db()
    version = 1

    try:
        # Загружаем существующую модель
        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)

        model = payload["model"]

        # Увеличиваем версию
        last = conn.execute(
            "SELECT MAX(CAST(model_version AS INTEGER)) FROM training_logs"
        ).fetchone()[0]

        version = max(int(payload["version"]), last or 0) + 1

        # Генерируем новые данные
        add_new_batch()

        # Получаем данные из SQLite
        rows = conn.execute(
            "SELECT Temperature, Humidity FROM history"
        ).fetchall()

        X = np.array([tuple(row) for row in rows], dtype=float)

        # Дообучаем модель
        model.partial_fit(X)

        # Рассчитываем метрики
        labels = model.predict(X)
        inertia = float(-model.score(X))

        silhouette = None

        if 1 < len(set(labels)) < len(X):
            silhouette = float(silhouette_score(X, labels))

        # Сохраняем модель
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({
                "model": model,
                "version": version
            }, f)

        # Записываем результат в журнал
        conn.execute(
            """
            INSERT INTO training_logs
            (timestamp, model_version, status, inertia, silhouette)
            VALUES (datetime('now', 'localtime'), ?, ?, ?, ?)
            """,
            (str(version), "success", inertia, silhouette)
        )

        conn.commit()

        return jsonify({
            "status": "success",
            "model_version": version,
            "inertia": inertia,
            "silhouette": silhouette
        })

    except Exception as e:
        conn.rollback()

        try:
            conn.execute(
                """
                INSERT INTO training_logs
                (timestamp, model_version, status)
                VALUES (datetime('now', 'localtime'), ?, ?)
                """,
                (str(version), "error")
            )

            conn.commit()

        except sqlite3.Error:
            app.logger.exception("Ошибка записи журнала")

        return jsonify({
            "status": "error",
            "error": str(e)
        }), 500

    finally:
        conn.close()

@app.route("/api/training_logs", methods=["GET"])
def training_logs():
    conn = get_db()

    try:
        rows = conn.execute(
            "SELECT * FROM training_logs ORDER BY id DESC LIMIT 20"
        ).fetchall()

        return jsonify([dict(row) for row in rows])

    finally:
        conn.close()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)