"""Person and face models behind one small interface.

Person segmenters return a float mask in [0, 1] of the size of their input.
Face detectors return boxes (x, y, w, h) in input pixels.
"""
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent.parent / 'models'
PERSON_CLASS = 0


def _need(name):
    path = MODELS / name
    if not path.exists():
        raise FileNotFoundError(f'{path} is missing: run scripts/download_assets.sh models')
    return str(path)


class SelfieSegmenter:
    """MediaPipe Selfie Segmentation (landscape variant), CPU."""

    name = 'selfie'

    def __init__(self, weights='selfie_segmenter_landscape.tflite'):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        import mediapipe as mp

        self._mp = mp
        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=_need(weights)),
            output_confidence_masks=True, output_category_mask=False)
        self.model = vision.ImageSegmenter.create_from_options(options)

    def __call__(self, bgr):
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        mask = self.model.segment(image).confidence_masks[-1].numpy_view()
        return np.asarray(mask, np.float32).reshape(mask.shape[0], mask.shape[1])


class YoloSegmenter:
    """Ultralytics instance segmentation; the union of the chosen classes."""

    def __init__(self, weights='yolo11n-seg.pt', imgsz=320, conf=0.3, classes=(PERSON_CLASS,),
                 device='cuda', half=True):
        from ultralytics import YOLO

        self.name = weights.split('.')[0]
        self.model = YOLO(_need(weights))
        self.args = dict(imgsz=imgsz, conf=conf, classes=list(classes), device=device, half=half,
                         verbose=False, retina_masks=False)

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        result = self.model.predict(bgr, **self.args)[0]
        if result.masks is None:
            return np.zeros((h, w), np.float32)
        union = result.masks.data.amax(dim=0).float().cpu().numpy()
        # remove the letterbox padding the predictor added
        mh, mw = union.shape
        gain = min(mh / h, mw / w)
        pad_x, pad_y = (mw - w * gain) / 2, (mh - h * gain) / 2
        union = union[int(round(pad_y - 0.1)):int(round(mh - pad_y + 0.1)),
                      int(round(pad_x - 0.1)):int(round(mw - pad_x + 0.1))]
        return cv2.resize(union, (w, h), interpolation=cv2.INTER_LINEAR)


class YuNetFaces:
    """OpenCV's YuNet face detector, CPU."""

    name = 'yunet'

    def __init__(self, score=0.6, weights='face_detection_yunet_2023mar.onnx'):
        self.model = cv2.FaceDetectorYN.create(_need(weights), '', (320, 320), score, 0.3, 5000)
        self._size = None

    def detect(self, bgr):
        """Full detector rows: box (4), five landmarks (10), score."""
        h, w = bgr.shape[:2]
        if self._size != (w, h):
            self.model.setInputSize((w, h))
            self._size = (w, h)
        faces = self.model.detect(bgr)[1]
        return np.zeros((0, 15), np.float32) if faces is None else faces

    def __call__(self, bgr):
        return [tuple(f[:4]) for f in self.detect(bgr)]


class MediaPipeFaces:
    """MediaPipe BlazeFace (short range: made for faces close to the camera)."""

    name = 'blazeface'

    def __init__(self, score=0.5, weights='blaze_face_short_range.tflite'):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        import mediapipe as mp

        self._mp = mp
        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=_need(weights)),
            min_detection_confidence=score)
        self.model = vision.FaceDetector.create_from_options(options)

    def __call__(self, bgr):
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        boxes = [d.bounding_box for d in self.model.detect(image).detections]
        return [(b.origin_x, b.origin_y, b.width, b.height) for b in boxes]


def make_person_model(name, imgsz=320):
    if name in (None, 'none'):
        return None
    if name == 'selfie':
        return SelfieSegmenter()
    if name.startswith('yolo'):
        return YoloSegmenter(f"{name.removesuffix('-seg')}-seg.pt", imgsz=imgsz)
    raise ValueError(f'unknown person model {name}')


def make_face_model(name):
    if name in (None, 'none'):
        return None
    return {'yunet': YuNetFaces, 'blazeface': MediaPipeFaces}[name]()
