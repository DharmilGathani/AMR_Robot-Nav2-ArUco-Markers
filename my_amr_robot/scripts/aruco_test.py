#!/usr/bin/env python3
"""
aruco_test.py - check the camera + ArUco markers BEFORE docking.

The camera node must be running (usb_cam, topic /image_raw).

  python3 aruco_test.py --size 0.10 --cam-x 0.18
      --size  : black square side of your printed marker in metres (measure it!)
      --cam-x : camera lens distance in FRONT of the wheel axle centre (metres)

What it does
  * finds which ArUco dictionary your printed markers use (tries all common ones)
  * prints for every visible marker: ID, distance, sideways offset, angle
  * saves a picture with the detections to ~/aruco_debug.jpg every 2 s
  * saves dictionary / size / camera offset to config/aruco_config.yaml
    (mission_manager.py reads it from there)
Ctrl+C to stop.
"""
import argparse
import math
import os
import sys
import time

import yaml
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aruco_tools as at  # noqa: E402

CONFIG = os.path.expanduser('~/ros2_ws/src/my_amr_robot/config/aruco_config.yaml')


def load_config():
    try:
        with open(CONFIG) as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}


class ArucoTest(Node):
    def __init__(self, a):
        super().__init__('aruco_test')
        self.a = a
        self.cfg = load_config()
        self.size = a.size or self.cfg.get('marker_size', 0.10)
        self.cam_x = a.cam_x if a.cam_x is not None else self.cfg.get('cam_x', 0.18)
        self.dict_name = a.dictionary or self.cfg.get('dictionary') or 'DICT_4X4_50'
        self.detectors = ({self.dict_name: at.ArucoDetector(self.dict_name)} if self.dict_name
                          else {n: at.ArucoDetector(n) for n in at.DICT_NAMES})
        self.K, self.D, self.k_src = at.DEFAULT_K.copy(), at.DEFAULT_D.copy(), 'default C270 values'
        if 'fx' in self.cfg:
            self.K = np.array([[self.cfg['fx'], 0, self.cfg['cx']], [0, self.cfg['fy'], self.cfg['cy']],
                               [0, 0, 1.0]])
            self.k_src = 'aruco_config.yaml'
        self.create_subscription(Image, a.image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, a.info_topic, self.on_info, qos_profile_sensor_data)
        self.frames = 0
        self.last_print = 0.0
        self.last_save = 0.0
        self.saved_cfg = False
        print(f'Marker size {self.size} m, camera {self.cam_x} m in front of the axle. '
              f'Waiting for images on {a.image_topic} ...')

    def on_info(self, m):
        if m.k[0] > 0 and self.k_src != 'camera_info':
            self.K = np.array(m.k, dtype=float).reshape(3, 3)
            self.D = np.array(m.d, dtype=float) if len(m.d) else np.zeros(5)
            self.k_src = 'camera_info (calibrated)'

    def on_image(self, msg):
        self.frames += 1
        try:
            gray = at.image_to_gray(msg)
        except ValueError as e:
            print(f'ERROR: {e}')
            return
        if self.frames == 1:
            print(f'Images OK: {msg.width}x{msg.height} "{msg.encoding}". Intrinsics: {self.k_src}')
            if msg.width != 640 and self.k_src.startswith('default'):
                s = msg.width / 640.0
                self.K[0, 0] *= s
                self.K[1, 1] *= s
                self.K[0, 2] = msg.width / 2
                self.K[1, 2] = msg.height / 2
        found = []
        for name, det in self.detectors.items():
            res = det.detect(gray)
            if res:
                found = [(name, i, c) for i, c in res]
                if not self.dict_name:
                    self.dict_name = name
                    self.detectors = {name: det}
                    print(f'\n>>> Your markers use dictionary {name}\n')
                break
        now = time.monotonic()
        if now - self.last_print > 0.5:
            self.last_print = now
            if not found:
                print('  no marker visible')
            for name, i, c in found:
                pose = at.marker_pose(c, self.size, self.K, self.D)
                if pose is None:
                    continue
                tv, R = pose
                mx, my, nx, ny = at.marker_in_base(tv, R, cam_x=self.cam_x)
                yaw = math.degrees(math.atan2(ny, -nx))
                print(f'  ID {i}:  distance {tv[2] * 100:5.1f} cm   sideways {tv[0] * 100:+5.1f} cm '
                      f'(+ = right)   marker angle {yaw:+5.1f} deg   size {np.linalg.norm(c[0] - c[1]):.0f} px')
            if found and not self.saved_cfg:
                cfg = load_config()
                cfg.update({'dictionary': self.dict_name, 'marker_size': float(self.size),
                            'cam_x': float(self.cam_x), 'cam_y': float(cfg.get('cam_y', 0.0)),
                            'cam_yaw': float(cfg.get('cam_yaw', 0.0))})
                os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
                with open(CONFIG, 'w') as f:
                    yaml.safe_dump(cfg, f)
                self.saved_cfg = True
                print(f'  (saved settings to {CONFIG})')
        if now - self.last_save > 2.0:
            self.last_save = now
            img = at.image_to_bgr(msg)
            for name, i, c in found:
                cv2.polylines(img, [c.astype(np.int32)], True, (0, 255, 0), 2)
                cv2.putText(img, f'ID {i}', tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 2)
            h, w = img.shape[:2]
            cv2.line(img, (w // 2, 0), (w // 2, h), (255, 0, 0), 1)     # image centre line
            cv2.imwrite(os.path.expanduser('~/aruco_debug.jpg'), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', type=float, help='marker black square side (m), e.g. 0.10')
    ap.add_argument('--cam-x', type=float, help='camera distance in front of the axle centre (m)')
    ap.add_argument('--dictionary', help='default DICT_4X4_50 (your printed marker ID 0)')
    ap.add_argument('--image-topic', default='/image_raw')
    ap.add_argument('--info-topic', default='/camera_info')
    a = ap.parse_args()
    rclpy.init()
    n = ArucoTest(a)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    if n.frames == 0:
        print('\nNo images received. Is usb_cam running? Check: ros2 topic hz /image_raw')
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
