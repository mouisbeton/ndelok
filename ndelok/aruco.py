"""
ArUco detection and pose estimation, without ROS.

Works with OpenCV 4.6 (Ubuntu 24.04's python3-opencv, old aruco API) and with
OpenCV 4.7+ (cv2.aruco.ArucoDetector).
"""

import cv2
import numpy as np


class ArucoDetector:
    """Find ArUco markers in an image and estimate their pose."""

    def __init__(self, dictionary_name='DICT_4X4_50', marker_size=0.1875,
                 min_marker_size_px=20.0, error_correction_rate=0.3):
        """
        Make a detector for one dictionary and one marker size (metres).

        min_marker_size_px: markers whose sides are shorter than this in the
            image are dropped. A 4x4 marker is 6x6 cells with its border, so
            a marker of a few pixels has about a pixel per cell and its id is
            easily misread (seen in the sim: tag 32 read as 37 from 12 m).
        error_correction_rate: share of the dictionary's correctable bits
            ArUco may flip to match an id (OpenCV default 0.6). Lower rejects
            doubtful reads instead of turning them into another id.
        """
        if not hasattr(cv2.aruco, dictionary_name):
            raise ValueError(f'unknown ArUco dictionary: {dictionary_name}')
        dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, dictionary_name))
        self.min_marker_size_px = float(min_marker_size_px)

        if hasattr(cv2.aruco, 'ArucoDetector'):
            params = cv2.aruco.DetectorParameters()
        else:
            params = cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.errorCorrectionRate = float(error_correction_rate)

        if hasattr(cv2.aruco, 'ArucoDetector'):
            detector = cv2.aruco.ArucoDetector(dictionary, params)
            self._detect = detector.detectMarkers
        else:
            self._detect = lambda image: cv2.aruco.detectMarkers(
                image, dictionary, parameters=params)

        # Marker corners in the marker's own frame, in the order ArUco
        # returns them (top-left, top-right, bottom-right, bottom-left), as
        # SOLVEPNP_IPPE_SQUARE requires. The marker's z axis points out of it.
        h = marker_size / 2.0
        self.object_points = np.array(
            [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]],
            dtype=np.float64)

    def detect(self, gray, camera_matrix=None, dist_coeffs=None):
        """
        Detect markers in a grayscale or BGR image.

        Return (detections, corners, ids). Each detection is a dict with
        'id', 'size_px' (mean side length in the image), and 'position'
        [x, y, z] and 'orientation' [x, y, z, w] of the marker in the
        camera's optical frame, or None for both when no camera_matrix is
        given or the pose could not be solved.
        Markers smaller than min_marker_size_px are left out.
        corners and ids are the kept markers, in OpenCV's format, for drawing.
        """
        corners, ids, _ = self._detect(gray)
        detections, kept_corners, kept_ids = [], [], []
        if ids is None:
            return detections, kept_corners, None

        for marker_corners, marker_id in zip(corners, ids.flatten()):
            points = marker_corners.reshape(4, 2)
            size_px = float(np.mean(np.linalg.norm(
                points - np.roll(points, 1, axis=0), axis=1)))
            if size_px < self.min_marker_size_px:
                continue
            detection = {'id': int(marker_id), 'size_px': round(size_px, 1),
                         'position': None, 'orientation': None}
            if camera_matrix is not None:
                pose = self.estimate_pose(points, camera_matrix, dist_coeffs)
                if pose is not None:
                    detection['position'], detection['orientation'] = pose
            detections.append(detection)
            kept_corners.append(marker_corners)
            kept_ids.append([marker_id])

        if not kept_ids:
            return detections, kept_corners, None
        return detections, kept_corners, np.array(kept_ids, dtype=np.int32)

    def estimate_pose(self, image_corners, camera_matrix, dist_coeffs=None):
        """Return ([x, y, z], [qx, qy, qz, qw]) of one marker, or None."""
        try:
            return self._estimate_pose(
                image_corners, camera_matrix, dist_coeffs)
        except cv2.error:
            return None  # degenerate corners: keep the id, drop the pose

    def _estimate_pose(self, image_corners, camera_matrix, dist_coeffs):
        if dist_coeffs is None:
            dist_coeffs = np.zeros(5)
        image_corners = image_corners.astype(np.float64)

        # IPPE_SQUARE gives the two possible poses of a square, but in
        # OpenCV 4.6 it can be several pixels off for a tag seen head-on.
        # So try it and ITERATIVE, refine every candidate, keep the best.
        candidates = []
        try:
            _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                self.object_points, image_corners, camera_matrix,
                dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            candidates += list(zip(rvecs, tvecs))
        except cv2.error:
            pass
        ok, rvec, tvec = cv2.solvePnP(
            self.object_points, image_corners, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            candidates.append((rvec, tvec))

        best, best_error = None, np.inf
        for rvec, tvec in candidates:
            rvec, tvec = cv2.solvePnPRefineLM(
                self.object_points, image_corners, camera_matrix,
                dist_coeffs, rvec.copy(), tvec.copy())
            if tvec[2, 0] <= 0.0:
                continue  # behind the camera
            projected, _ = cv2.projectPoints(
                self.object_points, rvec, tvec, camera_matrix, dist_coeffs)
            error = np.linalg.norm(
                projected.reshape(4, 2) - image_corners, axis=1).mean()
            if error < best_error:
                best, best_error = (rvec, tvec), error
        if best is None:
            return None
        rotation, _ = cv2.Rodrigues(best[0])
        return best[1].flatten().tolist(), rotation_to_quaternion(rotation)


def rotation_to_quaternion(m):
    """Convert a 3x3 rotation matrix to a quaternion [x, y, z, w]."""
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
             (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s,
             (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s,
             (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
             0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return [float(v) for v in q]
