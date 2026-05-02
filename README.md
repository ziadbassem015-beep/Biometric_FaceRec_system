# Biometric Face Recognition System

A local Flask web app for biometric-style face enrollment and verification using DeepFace.

## Features

- Register users with name, ID, faculty, and department
- Upload a face image or capture one from the webcam
- Store user details and face embeddings in SQLite
- Verify a new face image against enrolled users
- Uses DeepFace with the Facenet512 model

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

The app creates `face_users.db` and `uploads/` locally. They are ignored by git because they can contain private biometric data.
