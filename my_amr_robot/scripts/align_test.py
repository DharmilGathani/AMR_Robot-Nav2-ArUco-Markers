#!/usr/bin/env python3
"""
align_test.py - fully dynamic ArUco alignment.

States (it switches automatically, as often as needed):
  SEARCH  : marker not visible -> look left and right in growing sweeps
            (+-30, +-60, +-90 deg), then one slow full turn. Starts on the side
            where the marker was last seen.
  TURN    : turn in place until the robot points at the marker
  FORWARD : drive toward the marker, keep it centred
            (marker lost -> stop -> SEARCH -> TURN -> FORWARD again)
  SQUARE  : at the stop distance, turn until square (90 deg) to the marker
  DONE    : print distance, sideways offset, angle

Needs: base controller + camera (usb_cam). Navigation may run but must be idle.

  python3 align_test.py --id 0
  python3 align_test.py --id 0 --stop 0.20 --speed 0.05
Ctrl+C stops the robot.
"""
import argparse
import math
import os
import sys
import time

INF = float('inf')


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# ══════════════════════════════════════════════════════════════
#  STATE MACHINE (pure python, tested in simulation)
# ══════════════════════════════════════════════════════════════
class AlignMachine:
    """step(meas, yaw, now) -> (v, w).
    meas = (dist, bearing, square_err) or None when the marker is not visible
      dist      : camera -> marker distance (m)
      bearing   : angle robot heading -> marker (rad, + = marker on the left)
      square_err: turn needed to be square to the marker face (rad, + = left)
    yaw = odometry heading (rad), used to steer the search sweeps."""

    SWEEP = [0.52, 1.05, 1.57]          # +-30, +-60, +-90 deg

    def __init__(self, stop=0.25, speed=0.05, turn=0.25, search_turn=0.30,
                 lost_time=0.7, found_frames=3, tol=math.radians(1.5)):
        self.stop_d = stop
        self.speed = speed
        self.turn = turn
        self.search_turn = search_turn
        self.lost_time = lost_time
        self.found_frames = found_frames
        self.tol = tol
        self.state = 'SEARCH'
        self.last_seen_t = None
        self.last_bearing = 0.0
        self.seen_count = 0
        self.result = None
        self._start_search(None)

    # search plan: list of absolute yaw targets around the search start heading
    def _start_search(self, yaw):
        self.search_yaw0 = yaw
        first = 1.0 if self.last_bearing >= 0 else -1.0     # last seen left -> look left first
        self.targets = []
        for amp in self.SWEEP:
            self.targets += [first * amp, -first * amp]
        self.targets += ['spin']
        self.target_i = 0
        self.spin_done = 0.0
        self.spin_prev = None

    def _search_step(self, yaw):
        if yaw is None:                       # no odometry: just turn slowly
            return 0.0, self.search_turn
        if self.search_yaw0 is None:
            self.search_yaw0 = yaw
        if self.target_i >= len(self.targets):
            self.state = 'FAILED'
            return 0.0, 0.0
        t = self.targets[self.target_i]
        if t == 'spin':
            if self.spin_prev is not None:
                self.spin_done += abs(wrap(yaw - self.spin_prev))
            self.spin_prev = yaw
            if self.spin_done >= 2 * math.pi:
                self.target_i += 1
                return 0.0, 0.0
            return 0.0, self.search_turn * 0.8
        err = wrap(self.search_yaw0 + t - yaw)
        if abs(err) < 0.05:
            self.target_i += 1
            return 0.0, 0.0
        return 0.0, math.copysign(self.search_turn, err)

    def _turn_cmd(self, angle, k=1.2, w_min=0.10):
        w = max(-self.turn, min(self.turn, k * angle))
        return math.copysign(max(w_min, abs(w)), w)

    def step(self, meas, yaw, now):
        if self.state in ('DONE', 'FAILED'):
            return 0.0, 0.0

        # ---- visibility bookkeeping
        if meas is not None:
            self.last_seen_t = now
            self.last_bearing = meas[1]
            self.seen_count += 1
        else:
            self.seen_count = 0

        lost = (self.last_seen_t is None or now - self.last_seen_t > self.lost_time)

        if self.state == 'SEARCH':
            if meas is not None and self.seen_count >= self.found_frames:
                self.state = 'TURN'
            else:
                return self._search_step(yaw)

        if lost:                                        # lost in any active state -> search
            self.state = 'SEARCH'
            self._start_search(yaw)
            return 0.0, 0.0
        if meas is None:                                # short gap: hold still
            return 0.0, 0.0

        dist, bearing, square = meas
        remain = dist - self.stop_d

        if self.state == 'TURN':
            if abs(bearing) < self.tol:
                self.state = 'FORWARD' if remain > 0.005 else 'SQUARE'
                return 0.0, 0.0
            return 0.0, self._turn_cmd(bearing)

        if self.state == 'FORWARD':
            if remain <= 0.005:
                self.state = 'SQUARE'
                return 0.0, 0.0
            if abs(bearing) > math.radians(20):
                self.state = 'TURN'
                return 0.0, 0.0
            v = self.speed * max(0.4, min(1.0, remain / 0.15))
            w = max(-self.turn, min(self.turn, 1.5 * bearing))
            return v, w

        if self.state == 'SQUARE':
            if abs(square) < self.tol:
                self.state = 'DONE'
                self.result = meas
                return 0.0, 0.0
            return 0.0, self._turn_cmd(square)

        return 0.0, 0.0


# ══════════════════════════════════════════════════════════════
#  ROS NODE
# ══════════════════════════════════════════════════════════════
def main():
    import yaml
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from rclpy.duration import Duration
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import CameraInfo, Image
    import tf2_ros

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import aruco_tools as at

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--id', type=int, default=0)
    ap.add_argument('--stop', type=float, default=0.25, help='final camera-to-marker distance (m)')
    ap.add_argument('--speed', type=float, default=0.05, help='forward speed (m/s)')
    ap.add_argument('--turn', type=float, default=0.25, help='max turn speed (rad/s)')
    ap.add_argument('--max-travel', type=float, default=2.0, help='safety limit for driving (m)')
    ap.add_argument('--timeout', type=float, default=180.0)
    a = ap.parse_args()

    cfg_path = os.path.expanduser('~/ros2_ws/src/my_amr_robot/config/aruco_config.yaml')
    try:
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
    except FileNotFoundError:
        cfg = {}

    class Node_(Node):
        def __init__(self):
            super().__init__('align_test')
            self.det = at.ArucoDetector(cfg.get('dictionary', 'DICT_4X4_50'))
            self.size = float(cfg.get('marker_size', 0.066))
            self.cam = (float(cfg.get('cam_x', 0.18)), float(cfg.get('cam_y', 0.0)),
                        float(cfg.get('cam_yaw', 0.0)))
            self.K, self.D = at.DEFAULT_K.copy(), at.DEFAULT_D.copy()
            if 'fx' in cfg:
                self.K = np.array([[cfg['fx'], 0, cfg['cx']], [0, cfg['fy'], cfg['cy']], [0, 0, 1.0]])
            self.got_info = False
            self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
            self.create_subscription(Image, '/image_raw', self.on_image, qos_profile_sensor_data)
            self.create_subscription(CameraInfo, '/camera_info', self.on_info, qos_profile_sensor_data)
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
            self.filt = at.PoseFilter(3)
            self.meas = None            # (dist, bearing, square, sideways, time)
            self.new_frame = False
            self.frames = 0

        def on_info(self, m):
            if m.k[0] > 0 and not self.got_info:
                self.K = np.array(m.k, dtype=float).reshape(3, 3)
                self.D = np.array(m.d, dtype=float) if len(m.d) else np.zeros(5)
                self.got_info = True

        def on_image(self, msg):
            self.frames += 1
            self.new_frame = True
            try:
                gray = at.image_to_gray(msg)
            except ValueError:
                return
            for i, c in self.det.detect(gray):
                if i != a.id:
                    continue
                p = at.marker_pose(c, self.size, self.K, self.D)
                if p is None:
                    continue
                self.filt.add(at.marker_in_base(p[0], p[1], *self.cam))
                mx, my, nx, ny = self.filt.value()
                rx, ry, th = at.dock_frame(mx, my, nx, ny)
                dist = math.hypot(mx - self.cam[0], my - self.cam[1])
                self.meas = (dist, math.atan2(my, mx), wrap(math.pi - th), ry, time.monotonic())

        def fresh(self):
            if self.meas and time.monotonic() - self.meas[4] < 0.3:
                return self.meas
            return None

        def yaw_xy(self):
            try:
                t = self.tf_buffer.lookup_transform('odom', 'base_footprint', Time(),
                                                    timeout=Duration(seconds=0.02))
                q = t.transform.rotation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                return yaw, (t.transform.translation.x, t.transform.translation.y)
            except Exception:
                return None, None

        def cmd(self, v, w):
            t = Twist()
            t.linear.x = float(v)
            t.angular.z = float(w)
            self.cmd_pub.publish(t)

        def stop(self):
            for _ in range(3):
                self.cmd(0.0, 0.0)
                time.sleep(0.03)

    rclpy.init()
    n = Node_()
    log = lambda t: print(f'[{time.strftime("%H:%M:%S")}] {t}', flush=True)
    sm = AlignMachine(stop=a.stop, speed=a.speed, turn=a.turn)
    code = 1
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3.0 and n.frames == 0:
            rclpy.spin_once(n, timeout_sec=0.05)
        if n.frames == 0:
            log('ERROR: no camera images. Is usb_cam running?')
            return 1
        log(f'Marker ID {a.id}, size {n.size} m, stop at {a.stop * 100:.0f} cm. Ctrl+C to stop.')
        start_xy = None
        last_state = None
        last_print = 0.0
        while time.monotonic() - t0 < a.timeout:
            rclpy.spin_once(n, timeout_sec=0.02)
            yaw, xy = n.yaw_xy()
            if start_xy is None and xy is not None:
                start_xy = xy
            m = n.fresh()
            v, w = sm.step(m[:3] if m else None, yaw, time.monotonic())

            if sm.state != last_state:
                extra = ''
                if m:
                    extra = (f'  (distance {m[0] * 100:.1f} cm, pointing {math.degrees(m[1]):+.1f} deg, '
                             f'square {math.degrees(m[2]):+.1f} deg)')
                log(f'>> {sm.state}{extra}')
                last_state = sm.state
            elif m and time.monotonic() - last_print > 1.0 and sm.state in ('TURN', 'FORWARD', 'SQUARE'):
                last_print = time.monotonic()
                log(f'   {sm.state}: distance {m[0] * 100:.1f} cm, pointing {math.degrees(m[1]):+.1f} deg, '
                    f'square {math.degrees(m[2]):+.1f} deg')

            if sm.state in ('DONE', 'FAILED'):
                break
            if xy and start_xy and math.hypot(xy[0] - start_xy[0], xy[1] - start_xy[1]) > a.max_travel:
                log(f'STOPPED: drove more than {a.max_travel} m (safety limit)')
                break
            n.cmd(v, w)
        n.stop()

        if sm.state == 'DONE':
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                rclpy.spin_once(n, timeout_sec=0.05)
            m = n.fresh() or (sm.result + (0.0, 0.0) if sm.result else None)
            log('================ RESULT ================')
            if m:
                log(f'distance (camera -> marker): {m[0] * 100:.1f} cm   (target {a.stop * 100:.0f} cm)')
                if len(m) > 3:
                    log(f'sideways (robot centre line): {m[3] * 100:+.1f} cm')
                log(f'angle to the marker face    : {math.degrees(m[2]):+.1f} deg')
            log('Check with a ruler: is the robot straight in front of the marker?')
            code = 0
        elif sm.state == 'FAILED':
            log(f'FAILED: marker ID {a.id} not found after searching left/right and a full turn')
        else:
            log('Stopped (timeout or safety limit).')
    except KeyboardInterrupt:
        log('Ctrl+C')
        code = 130
    finally:
        n.stop()
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
