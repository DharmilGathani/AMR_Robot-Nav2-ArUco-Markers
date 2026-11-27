#!/usr/bin/env python3
"""
nav_aruco.py - simple_nav + ArUco alignment combined (new file, changes nothing else).

Flow (repeats for every goal):
  1. You click "2D Goal Pose" in RViz somewhere near the marker.
  2. simple_nav drives there (its own planner + safety).
  3. On ARRIVED, the ArUco alignment starts automatically - the same logic as
     align_test.py: SEARCH (left/right sweeps) -> TURN -> FORWARD -> SQUARE -> DONE.
  4. Result is printed. Optional: wait, back out and drive back home.

Needs running: base controller, simple_nav.launch.py, usb_cam, RViz.
Uses (unchanged): align_test.py (AlignMachine), aruco_tools.py, config/aruco_config.yaml.

  python3 nav_aruco.py                         # align to marker ID 0 after every goal
  python3 nav_aruco.py --id 0 --stop 0.19
  python3 nav_aruco.py --return-home           # after aligning: Enter -> back out -> go home
  python3 nav_aruco.py --return-home --wait 10 # wait 10 s instead of Enter
Ctrl+C stops the robot.
"""
import argparse
import math
import os
import sys
import time

import yaml
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from rclpy.duration import Duration
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Empty, String
import tf2_ros

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aruco_tools as at                       # noqa: E402
from align_test import AlignMachine, wrap      # noqa: E402

CONFIG = os.path.expanduser('~/ros2_ws/src/my_amr_robot/config/aruco_config.yaml')
MASK = os.path.expanduser('~/.ros/amr_self_mask.yaml')
ACTIVE = ('planning', 'driving', 'turning', 'final_turn', 'BLOCKED')


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class NavAruco(Node):

    def __init__(self, a):
        super().__init__('nav_aruco')
        self.a = a
        try:
            with open(CONFIG) as f:
                cfg = yaml.safe_load(f) or {}
        except FileNotFoundError:
            cfg = {}
        self.det = at.ArucoDetector(cfg.get('dictionary', 'DICT_4X4_50'))
        self.size = float(cfg.get('marker_size', 0.066))
        self.cam = (float(cfg.get('cam_x', 0.18)), float(cfg.get('cam_y', 0.0)),
                    float(cfg.get('cam_yaw', 0.0)))
        self.K, self.D = at.DEFAULT_K.copy(), at.DEFAULT_D.copy()
        if 'fx' in cfg:
            self.K = np.array([[cfg['fx'], 0, cfg['cx']], [0, cfg['fy'], cfg['cy']], [0, 0, 1.0]])
        self.got_info = False
        self.mask = at.load_self_mask(MASK) if hasattr(at, 'load_self_mask') else None

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/simple_nav/goal', 10)
        self.cancel_pub = self.create_publisher(Empty, '/simple_nav/cancel', 10)
        self.create_subscription(String, '/simple_nav/status', self.on_status, latched)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_rviz_goal, 10)
        self.create_subscription(Image, '/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/camera_info', self.on_info, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.status = ''
        self.seen_active = False
        self.new_goal = False
        self.detect_on = False
        self.filt = at.PoseFilter(3)
        self.meas = None             # (dist, bearing, square, sideways, time)
        self.frames = 0
        self.scan = None
        self.laser_tf = None

    # ── helpers ──────────────────────────────────
    def log(self, t):
        print(f'[{time.strftime("%H:%M:%S")}] {t}', flush=True)

    def cmd(self, v, w):
        t = Twist()
        t.linear.x = float(v)
        t.angular.z = float(w)
        self.cmd_pub.publish(t)

    def stop(self):
        for _ in range(3):
            self.cmd(0.0, 0.0)
            time.sleep(0.03)

    def pose(self, frame, timeout=0.05):
        try:
            t = self.tf_buffer.lookup_transform(frame, 'base_footprint', Time(),
                                                timeout=Duration(seconds=timeout))
            return (t.transform.translation.x, t.transform.translation.y,
                    yaw_of(t.transform.rotation))
        except Exception:
            return None

    def fresh(self):
        if self.meas and time.monotonic() - self.meas[4] < 0.3:
            return self.meas
        return None

    # ── callbacks ────────────────────────────────
    def on_status(self, m):
        self.status = m.data
        if m.data.startswith(ACTIVE):
            self.seen_active = True

    def on_rviz_goal(self, _):
        self.seen_active = False      # ignore the old ARRIVED status
        self.new_goal = True          # simple_nav receives the same goal and starts driving

    def on_info(self, m):
        if m.k[0] > 0 and not self.got_info:
            self.K = np.array(m.k, dtype=float).reshape(3, 3)
            self.D = np.array(m.d, dtype=float) if len(m.d) else np.zeros(5)
            self.got_info = True

    def on_scan(self, s):
        self.scan = s

    def on_image(self, msg):
        self.frames += 1
        if not self.detect_on:
            return
        try:
            gray = at.image_to_gray(msg)
        except ValueError:
            return
        for i, c in self.det.detect(gray):
            if i != self.a.id:
                continue
            p = at.marker_pose(c, self.size, self.K, self.D)
            if p is None:
                continue
            self.filt.add(at.marker_in_base(p[0], p[1], *self.cam))
            mx, my, nx, ny = self.filt.value()
            rx, ry, th = at.dock_frame(mx, my, nx, ny)
            dist = math.hypot(mx - self.cam[0], my - self.cam[1])
            self.meas = (dist, math.atan2(my, mx), wrap(math.pi - th), ry, time.monotonic())

    # ── ArUco alignment (same state machine as align_test.py) ──
    def align(self):
        self.log(f'ALIGN: marker ID {self.a.id}, stop at {self.a.stop * 100:.0f} cm')
        sm = AlignMachine(stop=self.a.stop, speed=self.a.speed, turn=self.a.turn)
        self.filt.reset()
        self.meas = None
        self.detect_on = True
        start = self.pose('odom', 0.5)
        t0 = time.monotonic()
        last_state = None
        last_print = 0.0
        self.new_goal = False
        try:
            while time.monotonic() - t0 < self.a.timeout:
                rclpy.spin_once(self, timeout_sec=0.02)
                if self.new_goal:
                    self.log('  new RViz goal received - alignment cancelled')
                    return None
                p = self.pose('odom')
                m = self.fresh()
                v, w = sm.step(m[:3] if m else None, p[2] if p else None, time.monotonic())
                if sm.state != last_state:
                    extra = (f'  (distance {m[0] * 100:.1f} cm, pointing {math.degrees(m[1]):+.1f} deg, '
                             f'square {math.degrees(m[2]):+.1f} deg)') if m else ''
                    self.log(f'  >> {sm.state}{extra}')
                    last_state = sm.state
                elif m and time.monotonic() - last_print > 1.0 and sm.state in ('TURN', 'FORWARD', 'SQUARE'):
                    last_print = time.monotonic()
                    self.log(f'     {sm.state}: distance {m[0] * 100:.1f} cm, pointing '
                             f'{math.degrees(m[1]):+.1f} deg, square {math.degrees(m[2]):+.1f} deg')
                if sm.state in ('DONE', 'FAILED'):
                    break
                if p and start and math.hypot(p[0] - start[0], p[1] - start[1]) > self.a.max_travel:
                    self.log(f'  STOPPED: drove more than {self.a.max_travel} m while aligning')
                    break
                self.cmd(v, w)
            self.stop()
            if sm.state == 'DONE':
                end = time.monotonic() + 1.0
                while time.monotonic() < end:
                    rclpy.spin_once(self, timeout_sec=0.05)
                m = self.fresh()
                self.log('================ ALIGNED ================')
                if m:
                    self.log(f'distance (camera -> marker): {m[0] * 100:.1f} cm   (target {self.a.stop * 100:.0f} cm)')
                    self.log(f'sideways (robot centre line): {m[3] * 100:+.1f} cm')
                    self.log(f'angle to the marker face    : {math.degrees(m[2]):+.1f} deg')
                return True
            if sm.state == 'FAILED':
                self.log(f'ALIGN FAILED: marker ID {self.a.id} not found (searched left/right + full turn)')
            return False
        finally:
            self.detect_on = False
            self.stop()

    # ── back out with a rear check ───────────────
    def scan_points(self):
        s = self.scan
        if s is None:
            return []
        if self.laser_tf is None:
            try:
                t = self.tf_buffer.lookup_transform('base_footprint', s.header.frame_id, Time(),
                                                    timeout=Duration(seconds=0.1))
            except Exception:
                return []
            self.laser_tf = (t.transform.translation.x, t.transform.translation.y,
                             yaw_of(t.transform.rotation))
        lx, ly, lyaw = self.laser_tf
        pts = []
        a = s.angle_min
        for r in s.ranges:
            if math.isfinite(r) and s.range_min < r < 1.5:
                bx, by = lx + r * math.cos(a + lyaw), ly + r * math.sin(a + lyaw)
                if not (self.mask and at.in_self_mask(bx, by, self.mask)):
                    pts.append((bx, by))
            a += s.angle_increment
        return pts

    def backup(self, dist, speed=0.06):
        p0 = self.pose('odom', 0.5)
        if p0 is None:
            self.log('  no odometry: cannot back out')
            return False
        rr = self.a.robot_radius
        body = 0.0 if self.mask else rr + 0.02
        end = time.monotonic() + dist / speed + 5.0
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
            p = self.pose('odom')
            if p and math.hypot(p[0] - p0[0], p[1] - p0[1]) >= dist:
                break
            if any(x < 0 and -x < rr + 0.10 and abs(y) < rr + 0.02 and math.hypot(x, y) > body
                   for x, y in self.scan_points()):
                self.stop()
                self.log('  something behind the robot: stopped backing out')
                return False
            self.cmd(-speed, 0.0)
            time.sleep(0.05)
        self.stop()
        return True

    # ── drive with simple_nav and wait ───────────
    def wait_nav(self, timeout=300.0):
        end = time.monotonic() + timeout
        last = ''
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.status != last and not self.status.startswith(('driving', 'turning')):
                self.log(f'  nav: {self.status}')
            last = self.status
            if self.seen_active and self.status == 'ARRIVED':
                return True
            if self.seen_active and (self.status.startswith('FAILED') or self.status == 'canceled'):
                return False
        return False

    def go_home(self, home):
        g = PoseStamped()
        g.header.frame_id = 'map'
        g.header.stamp = self.get_clock().now().to_msg()
        g.pose.position.x, g.pose.position.y = home[0], home[1]
        g.pose.orientation.z, g.pose.orientation.w = math.sin(home[2] / 2), math.cos(home[2] / 2)
        self.seen_active = False
        self.goal_pub.publish(g)
        self.log(f'NAV -> HOME (x={home[0]:.2f} y={home[1]:.2f})')
        return self.wait_nav()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--id', type=int, default=0, help='marker ID to align to')
    ap.add_argument('--stop', type=float, default=0.19, help='final camera-to-marker distance (m)')
    ap.add_argument('--speed', type=float, default=0.05)
    ap.add_argument('--turn', type=float, default=0.25)
    ap.add_argument('--max-travel', type=float, default=2.0, help='safety limit while aligning (m)')
    ap.add_argument('--timeout', type=float, default=180.0, help='max time for one alignment (s)')
    ap.add_argument('--return-home', action='store_true', help='after aligning: wait, back out, go home')
    ap.add_argument('--wait', type=float, default=0.0, help='with --return-home: seconds (0 = Enter)')
    ap.add_argument('--undock', type=float, default=0.30, help='back out distance (m)')
    ap.add_argument('--robot-radius', type=float, default=0.22)
    a = ap.parse_args()

    rclpy.init()
    n = NavAruco(a)
    try:
        t0 = time.monotonic()
        home = None
        while time.monotonic() - t0 < 5.0 and (n.frames == 0 or home is None):
            rclpy.spin_once(n, timeout_sec=0.05)
            home = home or n.pose('map', 0.05)
        if n.frames == 0:
            n.log('WARNING: no camera images on /image_raw - start usb_cam (Terminal C).')
        if home is None:
            n.log('WARNING: robot not localized yet (no map -> base_footprint). Use 2D Pose Estimate.')
        else:
            n.log(f'HOME = x={home[0]:.2f} y={home[1]:.2f}')
        cycles = 0
        while True:
            n.log('READY: click "2D Goal Pose" in RViz near the marker (Ctrl+C to quit).')
            n.new_goal = False
            while not n.new_goal:
                rclpy.spin_once(n, timeout_sec=0.1)
                if home is None:
                    home = n.pose('map')
            while True:                        # handles a new goal clicked during alignment
                n.new_goal = False
                n.log('NAV: simple_nav is driving to your goal ...')
                if not n.wait_nav():
                    n.log('NAV did not reach the goal. Waiting for a new goal.')
                    break
                n.log('NAV: arrived. Starting ArUco alignment.')
                res = n.align()
                if res is None:                # new goal during alignment -> navigate again
                    continue
                if res and a.return_home:
                    cycles += 1
                    if a.wait <= 0:
                        input('>>> Aligned. Do the pick/drop, then press Enter to go home ... ')
                    else:
                        n.log(f'Waiting {a.wait:.0f} s ...')
                        end = time.monotonic() + a.wait
                        while time.monotonic() < end:
                            rclpy.spin_once(n, timeout_sec=0.05)
                    n.log(f'Backing out {a.undock:.2f} m ...')
                    n.backup(a.undock)
                    if home and n.go_home(home):
                        n.log(f'Back home. Completed: {cycles}')
                    else:
                        n.log('Could not return home.')
                break
    except KeyboardInterrupt:
        n.log('Ctrl+C: stopping.')
    finally:
        try:
            n.stop()
            n.cancel_pub.publish(Empty())
        except Exception:
            pass
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
