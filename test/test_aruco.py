"""Test ndelok.aruco on a synthetic camera image."""

import cv2
from ndelok.aruco import ArucoDetector, rotation_to_quaternion
import numpy as np
import pytest

MARKER = 0.1875
K = np.array([[432.5, 0.0, 320.0], [0.0, 432.5, 240.0], [0.0, 0.0, 1.0]])


def render(tag_id, position, size=(480, 640)):
    """Render a flat tag facing the camera at position (optical frame)."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'generateImageMarker'):  # OpenCV 4.7+
        tag = cv2.aruco.generateImageMarker(dictionary, tag_id, 240)
    else:
        tag = cv2.aruco.drawMarker(dictionary, tag_id, 240)
    # White border, so the marker is 3/4 of the image, as in sim/models.
    tag = cv2.copyMakeBorder(tag, 40, 40, 40, 40, cv2.BORDER_CONSTANT,
                             value=255)
    full = MARKER / 0.75
    h = full / 2.0
    corners_3d = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]])
    corners_3d = corners_3d + np.array(position)
    projected = (K @ corners_3d.T).T
    projected = (projected[:, :2] / projected[:, 2:]).astype(np.float32)
    src = np.array([[0, 0], [319, 0], [319, 319], [0, 319]], np.float32)
    warp = cv2.getPerspectiveTransform(src, projected)
    return cv2.warpPerspective(tag, warp, (size[1], size[0]),
                               borderValue=128)


@pytest.mark.parametrize('position', [
    [0.0, 0.0, 1.0], [0.2, -0.1, 1.5], [0.35, 0.0, 0.7], [-0.5, 0.3, 2.0]])
def test_detects_id_and_pose(position):
    detector = ArucoDetector('DICT_4X4_50', MARKER)
    image = render(7, position)
    detections, _, _ = detector.detect(image, K, np.zeros(5))
    assert [d['id'] for d in detections] == [7]
    # Corners are found to about a pixel: allow 3% of the distance.
    tolerance = 0.03 * np.linalg.norm(position)
    assert np.allclose(detections[0]['position'], position, atol=tolerance)
    # The tag faces the camera head-on: its z axis points at -z (optical),
    # its x axis along x: a 180 degree turn about x, q = (1, 0, 0, 0).
    q = np.array(detections[0]['orientation'])
    assert abs(np.linalg.norm(q) - 1.0) < 1e-6
    assert abs(q[0]) > 0.999


def test_no_pose_without_camera_info():
    detector = ArucoDetector()
    detections, _, _ = detector.detect(render(3, [0.0, 0.0, 1.0]))
    assert len(detections) == 1
    assert detections[0]['id'] == 3
    assert detections[0]['position'] is None
    assert detections[0]['orientation'] is None


def test_empty_image():
    detections, _, ids = ArucoDetector().detect(
        np.full((480, 640), 200, np.uint8), K)
    assert detections == [] and ids is None


def test_rotation_to_quaternion():
    for rvec in ([0, 0, 0], [np.pi, 0, 0], [0, np.pi, 0], [0, 0, np.pi],
                 [0.3, -1.2, 2.0]):
        m, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float64))
        x, y, z, w = rotation_to_quaternion(m)
        back = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        assert np.allclose(back, m, atol=1e-9)


def test_drops_small_markers():
    # At 1.5 m the marker is about 432.5 * 0.1875 / 1.5 = 54 px wide.
    image = render(7, [0.0, 0.0, 1.5])
    detections, corners, ids = ArucoDetector(
        min_marker_size_px=40).detect(image, K)
    assert [d['id'] for d in detections] == [7]
    assert 50 < detections[0]['size_px'] < 58
    assert len(corners) == 1 and ids.tolist() == [[7]]

    detections, corners, ids = ArucoDetector(
        min_marker_size_px=70).detect(image, K)
    assert detections == [] and corners == [] and ids is None


def test_pose_failure_keeps_id():
    detector = ArucoDetector()
    flat = np.array([[100, 100], [100, 100], [100, 100], [100, 100]],
                    dtype=np.float32)  # all corners on one pixel
    assert detector.estimate_pose(flat, K) is None


def test_detects_in_colour_image():
    grey = render(5, [0.1, 0.0, 1.2])
    colour = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    colour[:, :, 2] = np.clip(colour[:, :, 2].astype(int) + 40, 0, 255)
    from_grey, _, _ = ArucoDetector().detect(grey, K)
    from_colour, _, _ = ArucoDetector().detect(colour, K)
    assert [d['id'] for d in from_colour] == [5]
    assert np.allclose(from_colour[0]['position'], from_grey[0]['position'],
                       atol=0.01)
