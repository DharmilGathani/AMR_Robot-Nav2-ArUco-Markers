#!/usr/bin/env python3
"""
aruco_tools.py - shared ArUco helpers for my_amr_robot (no ROS inside).

  * works with OpenCV 4.5.x (old aruco API) and 4.7+ (new API)
  * converts ROS Image data to grayscale WITHOUT cv_bridge
  * marker pose with solvePnP IPPE_SQUARE (accurate for square markers)
  * marker position + facing direction in the ROBOT frame
  * docking controller (pure math, tested in simulation)

Frames
  camera (OpenCV): x right, y down, z forward
  robot base     : x forward, y left
"""
import math

import numpy as np
import cv2

DICT_NAMES = ['DICT_4X4_50', 'DICT_4X4_100', 'DICT_4X4_250', 'DICT_5X5_50', 'DICT_5X5_100',
              'DICT_6X6_50', 'DICT_6X6_250', 'DICT_7X7_50', 'DICT_ARUCO_ORIGINAL']

# Logitech C270 at 640x480 if no calibration is available (approx. 55 deg diagonal FOV)
DEFAULT_K = np.array([[770.0, 0.0, 320.0],
                      [0.0, 770.0, 240.0],
                      [0.0, 0.0, 1.0]])
DEFAULT_D = np.zeros(5)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# ── dictionary / detector (old + new OpenCV API) ──────────────
def get_dictionary(name):
    a = cv2.aruco
    const = getattr(a, name)
    if hasattr(a, 'getPredefinedDictionary'):
        return a.getPredefinedDictionary(const)
    return a.Dictionary_get(const)


class ArucoDetector:
    def __init__(self, dict_name='DICT_4X4_50'):
        a = cv2.aruco
        self.dict_name = dict_name
        self.dictionary = get_dictionary(dict_name)
        if hasattr(a, 'ArucoDetector'):                      # OpenCV >= 4.7
            params = a.DetectorParameters()
            params.cornerRefinementMethod = a.CORNER_REFINE_SUBPIX
            self.detector = a.ArucoDetector(self.dictionary, params)
            self.params = None
        else:                                                # OpenCV 4.5 / 4.6
            self.params = a.DetectorParameters_create()
            self.params.cornerRefinementMethod = a.CORNER_REFINE_SUBPIX
            self.detector = None

    def detect(self, gray):
        """Returns list of (id, corners 4x2 float32) - corner order TL, TR, BR, BL."""
        if self.detector is not None:
            corners, ids, _ = self.detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        out = []
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                out.append((int(i), c.reshape(4, 2).astype(np.float32)))
        return out


# ── ROS Image -> grayscale (no cv_bridge needed) ──────────────
def image_to_gray(msg):
    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    h, w, step = msg.height, msg.width, msg.step
    if enc in ('mono8', '8uc1'):
        return buf.reshape(h, step)[:, :w].copy()
    if enc in ('rgb8', 'bgr8', '8uc3'):
        img = buf.reshape(h, step)[:, :w * 3].reshape(h, w, 3)
        code = cv2.COLOR_RGB2GRAY if enc == 'rgb8' else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(img, code)
    if enc in ('rgba8', 'bgra8'):
        img = buf.reshape(h, step)[:, :w * 4].reshape(h, w, 4)
        code = cv2.COLOR_RGBA2GRAY if enc == 'rgba8' else cv2.COLOR_BGRA2GRAY
        return cv2.cvtColor(img, code)
    if enc in ('yuv422', 'yuyv', 'yuv422_yuy2', 'yuy2'):
        img = buf.reshape(h, step)[:, :w * 2].reshape(h, w, 2)
        return cv2.cvtColor(img, cv2.COLOR_YUV2GRAY_YUYV)
    if enc in ('uyvy',):
        img = buf.reshape(h, step)[:, :w * 2].reshape(h, w, 2)
        return cv2.cvtColor(img, cv2.COLOR_YUV2GRAY_UYVY)
    raise ValueError(f'unsupported image encoding "{msg.encoding}"')


def image_to_bgr(msg):
    """For debug pictures only."""
    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    h, w, step = msg.height, msg.width, msg.step
    if enc == 'bgr8':
        return buf.reshape(h, step)[:, :w * 3].reshape(h, w, 3).copy()
    if enc == 'rgb8':
        return cv2.cvtColor(buf.reshape(h, step)[:, :w * 3].reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if enc in ('yuv422', 'yuyv', 'yuv422_yuy2', 'yuy2'):
        return cv2.cvtColor(buf.reshape(h, step)[:, :w * 2].reshape(h, w, 2),
                            cv2.COLOR_YUV2BGR_YUYV)
    return cv2.cvtColor(image_to_gray(msg), cv2.COLOR_GRAY2BGR)


# ── pose ──────────────────────────────────────────────────────
def marker_pose(corners, size, K, D):
    """Returns (tvec[3], R[3x3]) of the marker in the camera frame, or None."""
    s = size / 2.0
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)
    flag = getattr(cv2, 'SOLVEPNP_IPPE_SQUARE', cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float32), K, D, flags=flag)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return tvec.flatten(), R


def marker_in_base(tvec, R, cam_x=0.0, cam_y=0.0, cam_yaw=0.0):
    """Marker centre (mx, my) and its outward normal (nx, ny) in the ROBOT frame.
    The outward normal points from the marker face toward the camera side."""
    x, _, z = float(tvec[0]), float(tvec[1]), float(tvec[2])
    # camera forward/right -> robot forward/left
    px, py = z, -x
    nzx, nzy = float(R[2, 2]), -float(R[0, 2])     # marker z axis (out of the face)
    c, s = math.cos(cam_yaw), math.sin(cam_yaw)
    mx = cam_x + c * px - s * py
    my = cam_y + s * px + c * py
    nx = c * nzx - s * nzy
    ny = s * nzx + c * nzy
    n = math.hypot(nx, ny) or 1.0
    nx, ny = nx / n, ny / n
    if nx * mx + ny * my > 0:      # normal must point back toward the robot
        nx, ny = -nx, -ny
    return mx, my, nx, ny


def dock_frame(mx, my, nx, ny):
    """Robot pose in the marker's 'dock frame' (origin = marker, x = out of the face).
    Returns (rx = distance of robot centre from the marker plane,
             ry = sideways offset from the marker centre line,
             th = robot heading in that frame; facing the marker = pi)."""
    rx = -(mx * nx + my * ny)
    ry = mx * ny - my * nx
    th = -math.atan2(ny, nx)
    return rx, ry, th


# ── robot body mask (same file format as simple_nav / self_mask_calibrate) ──
def load_self_mask(path):
    """[(min_deg, max_deg, max_range_m), ...] in the robot frame, or None."""
    try:
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        return [tuple(float(v) for v in sec) for sec in d.get('sectors', [])]
    except Exception:
        return None


def in_self_mask(bx, by, sectors):
    if not sectors:
        return False
    ang = math.degrees(math.atan2(by, bx))
    dist = math.hypot(bx, by)
    for a0, a1, rmax in sectors:
        if dist <= rmax and a0 <= ang <= a1:
            return True
    return False


# ── docking controller ────────────────────────────────────────
class DockController:
    """Drives along the marker's centre line until the CAMERA is dock_distance from it.
    Keeps the marker inside the camera view. Pure math - inputs are filtered measurements."""

    def __init__(self, dock_distance=0.25, cam_x=0.18, v_max=0.07, v_min=0.025,
                 w_max=0.35, k_lat=4.0, k_head=1.8, max_cut=math.radians(35),
                 pos_tol=0.008, lat_tol=0.025, yaw_tol=math.radians(2.0), fov_half=math.radians(26)):
        self.d_goal = dock_distance + cam_x     # robot centre -> marker plane at the end
        self.cam_x = cam_x
        self.v_max, self.v_min, self.w_max = v_max, v_min, w_max
        self.k_lat, self.k_head, self.max_cut = k_lat, k_head, max_cut
        self.pos_tol, self.lat_tol, self.yaw_tol = pos_tol, lat_tol, yaw_tol
        self.fov_half = fov_half
        self.phase = 'approach'

    def reset(self):
        self.phase = 'approach'

    def step(self, mx, my, nx, ny):
        """Returns (v, w, phase). phase: approach / final_turn / done / backoff."""
        rx, ry, th = dock_frame(mx, my, nx, ny)
        head_err_face = wrap(math.pi - th)            # >0 -> turn left to face the marker

        if self.phase == 'approach':
            remain = rx - self.d_goal
            if remain <= self.pos_tol:
                self.phase = 'final_turn'
            else:
                cut = max(-self.max_cut, min(self.max_cut, math.atan(self.k_lat * ry)))
                th_des = math.pi + cut
                err = wrap(th_des - th)
                w = max(-self.w_max, min(self.w_max, self.k_head * err))
                v = self.v_max * max(0.0, min(1.0, remain / 0.25))
                v *= 1.0 - 0.6 * min(1.0, abs(ry) / 0.15)    # big sideways error: drive slower,
                v = max(self.v_min, v) * max(0.0, math.cos(err))  # so the heading can correct it
                # keep the marker inside the camera view
                bearing = math.atan2(my, mx - self.cam_x)
                if abs(bearing) > self.fov_half:
                    v *= 0.3
                    w = max(-self.w_max, min(self.w_max, 1.5 * bearing))
                return v, w, 'approach'

        if self.phase == 'final_turn':
            if abs(head_err_face) <= self.yaw_tol:
                if abs(ry) <= self.lat_tol:
                    self.phase = 'done'
                    return 0.0, 0.0, 'done'
                self.phase = 'backoff'
                return 0.0, 0.0, 'backoff'
            w = 1.5 * head_err_face
            w = math.copysign(min(self.w_max, max(0.12, abs(w))), w)
            return 0.0, w, 'final_turn'

        return 0.0, 0.0, self.phase


class PoseFilter:
    """Median of the last n measurements (removes single bad frames / pose flips)."""

    def __init__(self, n=5):
        self.n = n
        self.buf = []

    def reset(self):
        self.buf = []

    def add(self, m):
        self.buf.append(m)
        if len(self.buf) > self.n:
            self.buf.pop(0)

    def value(self):
        if not self.buf:
            return None
        cols = list(zip(*self.buf))
        med = [sorted(c)[len(c) // 2] for c in cols]
        nx, ny = med[2], med[3]
        n = math.hypot(nx, ny) or 1.0
        return med[0], med[1], nx / n, ny / n
