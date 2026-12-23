"""Face landmarks of a photo, for portrait.py.

Each photo goes through the MediaPipe face landmarker (478 points with depth). This module holds
the detector and the indices of the points the portrait builder uses.
"""
import os
import urllib.request

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
             "float16/1/face_landmarker.task")
MODEL = os.environ.get("SALTY_FACE_MODEL",
                       os.path.join(os.path.expanduser("~"), ".cache", "saltystadium", "face_landmarker.task"))

# landmark pairs: (image-left side, image-right side)
EYE_OUT, EYE_IN = (33, 263), (133, 362)
CHIN, FOREHEAD = 152, 10
SKIN_PTS = (205, 425, 50, 280, 151, 9, 108, 337)   # cheeks and forehead


def _model_path():
    if not os.path.exists(MODEL):
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    return MODEL


_landmarker = None


def _detect(rgb):
    """-> (478, 3) pixel coordinates (z in the same scale as x) or None."""
    global _landmarker
    import mediapipe as mp
    if _landmarker is None:
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=_model_path()), num_faces=1,
            min_face_detection_confidence=0.3)
        _landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
    h, w = rgb.shape[:2]
    res = _landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        return None
    return np.array([[p.x * w, p.y * h, p.z * w] for p in res.face_landmarks[0]])
