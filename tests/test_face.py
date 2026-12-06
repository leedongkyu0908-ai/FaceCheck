"""얼굴 검출기 테스트."""

import numpy as np

from facecheck.face import FaceDetector


def test_detect_is_safe_from_two_threads():
    # 데모 앱에서 세션 두 개가 같은 검출기를 동시에, 서로 다른 해상도로 부를 수 있다
    from concurrent.futures import ThreadPoolExecutor
    det = FaceDetector()
    imgs = [np.zeros((480, 640, 3), np.uint8), np.zeros((720, 1280, 3), np.uint8)] * 20
    with ThreadPoolExecutor(4) as ex:
        assert all(r == [] for r in ex.map(det.detect, imgs))
