import base64
import io
import json
import os
import sqlite3
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from face_rec import DEFAULT_THRESHOLD, MODEL_NAME, get_embedding


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", BASE_DIR / "face_users.db"))
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", BASE_DIR / "uploads"))
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png"}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "face-rec-local-dev")


def init_storage():
    UPLOAD_DIR.mkdir(exist_ok=True)

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                person_id TEXT NOT NULL UNIQUE,
                faculty TEXT NOT NULL,
                department TEXT NOT NULL,
                image_path TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def save_uploaded_image(file_storage, captured_image, prefix):
    if captured_image:
        header, encoded = captured_image.split(",", 1)
        extension = ".png" if "png" in header else ".jpg"
        file_bytes = base64.b64decode(encoded)
        filename = f"{prefix}_{uuid.uuid4().hex}{extension}"
        image_path = UPLOAD_DIR / filename
        image_path.write_bytes(file_bytes)
        return image_path

    if file_storage and file_storage.filename:
        if not allowed_file(file_storage.filename):
            raise ValueError("Use a .jpg, .jpeg, .jfif, or .png image.")

        original_name = secure_filename(file_storage.filename)
        filename = f"{prefix}_{uuid.uuid4().hex}_{original_name}"
        image_path = UPLOAD_DIR / filename
        file_storage.save(image_path)
        return image_path

    raise ValueError("Upload an image or capture one from the webcam.")


def serialize_embedding(embedding):
    return json.dumps(embedding.astype(float).tolist())


def deserialize_embedding(value):
    return np.array(json.loads(value))


def cosine_similarity(embedding_1, embedding_2):
    return np.dot(embedding_1, embedding_2) / (
        np.linalg.norm(embedding_1) * np.linalg.norm(embedding_2)
    )


def create_user(name, person_id, faculty, department, image_path, embedding):
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            INSERT INTO users (name, person_id, faculty, department, image_path, embedding)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                person_id,
                faculty,
                department,
                str(image_path),
                serialize_embedding(embedding),
            ),
        )


def get_all_users():
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        return connection.execute(
            """
            SELECT id, name, person_id, faculty, department, image_path, embedding, created_at
            FROM users
            ORDER BY created_at DESC
            """
        ).fetchall()


def find_best_match(probe_embedding):
    best_user = None
    best_similarity = -1.0

    for user in get_all_users():
        enrolled_embedding = deserialize_embedding(user["embedding"])
        similarity = cosine_similarity(probe_embedding, enrolled_embedding)

        if similarity > best_similarity:
            best_similarity = similarity
            best_user = user

    if best_user is None:
        return None

    return {
        "user": dict(best_user),
        "similarity": best_similarity,
        "is_match": best_similarity >= DEFAULT_THRESHOLD,
    }


init_storage()


@app.route("/")
def index():
    users = get_all_users()
    return render_template(
        "index.html",
        users=users,
        model_name=MODEL_NAME,
        threshold=DEFAULT_THRESHOLD,
    )


@app.post("/register")
def register():
    try:
        name = request.form["name"].strip()
        person_id = request.form["person_id"].strip()
        faculty = request.form["faculty"].strip()
        department = request.form["department"].strip()

        if not all([name, person_id, faculty, department]):
            raise ValueError("Complete all user information fields.")

        image_path = save_uploaded_image(
            request.files.get("register_image"),
            request.form.get("register_capture"),
            "enroll",
        )
        embedding = get_embedding(image_path)
        create_user(name, person_id, faculty, department, image_path, embedding)
        flash(f"{name} enrolled successfully.", "success")
    except sqlite3.IntegrityError:
        flash("This ID already exists in the database.", "error")
    except Exception as error:
        flash(f"Registration failed: {error}", "error")

    return redirect(url_for("index"))


@app.post("/verify")
def verify():
    users = get_all_users()
    result = None

    try:
        if not users:
            raise ValueError("Register at least one user first.")

        image_path = save_uploaded_image(
            request.files.get("verify_image"),
            request.form.get("verify_capture"),
            "verify",
        )
        probe_embedding = get_embedding(image_path)
        result = find_best_match(probe_embedding)
    except Exception as error:
        flash(f"Verification failed: {error}", "error")

    return render_template(
        "index.html",
        users=get_all_users(),
        result=result,
        model_name=MODEL_NAME,
        threshold=DEFAULT_THRESHOLD,
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
