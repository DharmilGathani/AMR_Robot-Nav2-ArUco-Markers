#!/usr/bin/env python3
"""
self_mask_calibrate.py - finds the directions where the LiDAR sees the robot's
OWN body (camera, mount, posts, wires) and saves them, so simple_nav ignores
exactly those directions - and still sees walls everywhere else.

  1. Put the robot in OPEN space: nothing (walls, boxes, people) within 0.7 m.
  2. simple_nav.launch.py must be running (it starts the LiDAR).
  3. python3 self_mask_calibrate.py
  4. Done: simple_nav loads the new mask automatically at the next goal.

Saved to ~/.ros/amr_self_mask.yaml
"""
import math
import os
import time

import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.duration import Duration
from sensor_msgs.msg import LaserScan
import tf2_ros

OUT = os.path.expanduser('~/.ros/amr_self_mask.yaml')
CHECK_RANGE = 0.60     # m: anything closer than this counts as "near"
SCANS = 40             # about 6-7 s with the X2
BIN_DEG = 2
MIN_FRACTION = 0.5     # bin is body if it is near in at least half of the scans
PAD_DEG = 4            # extra angle around each body sector
PAD_RANGE = 0.04       # extra range


class Calib(Node):
    def __init__(self):
        super().__init__('self_mask_calibrate')
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.laser_tf = None
        self.count = 0
        self.hits = {}        # bin -> number of scans with a near point
        self.maxr = {}        # bin -> max near distance seen
        self.minr_any = math.inf

    def on_scan(self, s):
        if self.count >= SCANS:
            return
        if self.laser_tf is None:
            try:
                t = self.tf_buffer.lookup_transform('base_footprint', s.header.frame_id, Time(),
                                                    timeout=Duration(seconds=0.2))
            except Exception:
                return
            q = t.transform.rotation
            self.laser_tf = (t.transform.translation.x, t.transform.translation.y,
                             math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        lx, ly, lyaw = self.laser_tf
        seen = set()
        a = s.angle_min
        for r in s.ranges:
            if math.isfinite(r) and s.range_min < r < CHECK_RANGE:
                bx, by = lx + r * math.cos(a + lyaw), ly + r * math.sin(a + lyaw)
                d = math.hypot(bx, by)
                if d < CHECK_RANGE:
                    b = int(math.floor(math.degrees(math.atan2(by, bx)) / BIN_DEG))
                    seen.add(b)
                    self.maxr[b] = max(self.maxr.get(b, 0.0), d)
                    self.minr_any = min(self.minr_any, d)
            a += s.angle_increment
        for b in seen:
            self.hits[b] = self.hits.get(b, 0) + 1
        self.count += 1
        print(f'\r  scans: {self.count}/{SCANS}', end='', flush=True)


def main():
    print(__doc__)
    input('Robot in open space (nothing within 0.7 m)? Press Enter to start ...')
    rclpy.init()
    n = Calib()
    end = time.monotonic() + 30.0
    while n.count < SCANS and time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    print()
    if n.count < 5:
        print('ERROR: no LiDAR scans. Is simple_nav.launch.py running? (ros2 topic hz /scan)')
        return 1

    body = sorted(b for b, c in n.hits.items() if c >= MIN_FRACTION * n.count)
    sectors = []
    for b in body:
        lo, hi = b * BIN_DEG, (b + 1) * BIN_DEG
        rmax = n.maxr[b]
        if sectors and lo <= sectors[-1][1] + BIN_DEG:
            sectors[-1][1] = hi
            sectors[-1][2] = max(sectors[-1][2], rmax)
        else:
            sectors.append([lo, hi, rmax])
    out = [[round(lo - PAD_DEG, 1), round(hi + PAD_DEG, 1), round(r + PAD_RANGE, 3)]
           for lo, hi, r in sectors]

    total = sum(s[1] - s[0] for s in out)
    print('\nBody directions found (angle 0 = robot front, + = left):')
    if not out:
        print('  none - the LiDAR does not see the robot itself. Good.')
    for lo, hi, r in out:
        print(f'  {lo:+6.1f} .. {hi:+6.1f} deg, up to {r:.2f} m')
    if total > 120:
        print('\nWARNING: more than 120 deg masked. Something near the robot was probably '
              'counted as body. Move to more open space and run again.')
        if input('Save anyway? [y/N]: ').strip().lower() != 'y':
            return 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        yaml.safe_dump({'sectors': out, 'saved': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
    print(f'\nSaved: {OUT}\nsimple_nav uses it from the next goal on (no restart needed).')
    n.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
