# %%

import argparse
import sys
from pathlib import Path
import numpy as np
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "Facenet512"
DEFAULT_THRESHOLD = 0.70
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png"}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def find_default_images():
    images = sorted([
        path for path in Path.cwd().iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    if len(images) < 2:
        raise FileNotFoundError(
            "Please add at least two images (.jpg, .jpeg, .png)"
        )

    return str(images[0]), str(images[1])


def get_embedding(image_path):
    result = DeepFace.represent(
        img_path=str(image_path),
        model_name=MODEL_NAME,
        enforce_detection=True,
    )
    return np.array(result[0]["embedding"])


def compare_faces(image_1, image_2, threshold):
    for img in (image_1, image_2):
        if not Path(img).is_file():
            raise FileNotFoundError(f"Image not found: {img}")

    emb1 = get_embedding(image_1)
    emb2 = get_embedding(image_2)

    similarity = cosine_similarity([emb1], [emb2])[0][0]

    return {
        "model": MODEL_NAME,
        "image_1": image_1,
        "image_2": image_2,
        "similarity": similarity,
        "threshold": threshold,
        "same_person": similarity >= threshold,
    }


def main():
    default_img1, default_img2 = find_default_images()

    parser = argparse.ArgumentParser(
        description="Compare two face images using DeepFace"
    )

    parser.add_argument("image_1", nargs="?", default=default_img1)
    parser.add_argument("image_2", nargs="?", default=default_img2)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("-f", "--f", help=argparse.SUPPRESS)

    args, _ = parser.parse_known_args()

    try:
        result = compare_faces(args.image_1, args.image_2, args.threshold)

        print(f"Model: {result['model']}")
        print(f"Image 1: {result['image_1']}")
        print(f"Image 2: {result['image_2']}")
        print(f"Similarity: {result['similarity']:.4f}")
        print(f"Threshold: {result['threshold']:.2f}")

        if result["same_person"]:
            print("Result: MATCH - likely the same person")
        else:
            print("Result: NO MATCH - likely different people")

    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
