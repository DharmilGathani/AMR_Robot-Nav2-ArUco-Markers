#!/usr/bin/env python3
"""
pose_keeper.py - lets the robot remember where it is on the map.

Started automatically by navigation.launch.py.

  * While navigating it saves the AMCL pose every 2 s to
        ~/.ros/amr_last_pose_<mapname>.yaml
  * At the next start it waits until AMCL is active and sends that saved pose
    as the initial pose -> no "2D Pose Estimate" needed, as long as the robot
    was not moved while it was switched off.
  * global_localization:=true  (robot was moved / pose unknown):
        AMCL spreads its particles over the whole map and the robot turns
        slowly in place (1 turn) until the LiDAR recognises where it is.

Run by hand (normally not needed):
  python3 pose_keeper.py --ros-args -p map_yaml:=$HOME/maps/lab_v2.yaml
  python3 pose_keeper.py --ros-args -p map_yaml:=$HOME/maps/lab_v2.yaml -p global_localization:=true
"""
import math
import os
import time

import yaml
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from lifecycle_msgs.srv import GetState
from std_srvs.srv import Empty


class PoseKeeper(Node):

    def __init__(self):
        super().__init__('pose_keeper')

        self.declare_parameter('map_yaml', '')
        self.declare_parameter('pose_dir', os.path.expanduser('~/.ros'))
        self.declare_parameter('save_period', 2.0)
        self.declare_parameter('global_localization', False)
        self.declare_parameter('spin_speed', 0.35)   # rad/s, slow for the X2 LiDAR
        self.declare_parameter('spin_turns', 1.0)

        g = lambda n: self.get_parameter(n).value
        map_yaml = str(g('map_yaml'))
        name = os.path.splitext(os.path.basename(map_yaml))[0] or 'default'
        pose_dir = os.path.expanduser(str(g('pose_dir')))
        os.makedirs(pose_dir, exist_ok=True)
        self.pose_file = os.path.join(pose_dir, f'amr_last_pose_{name}.yaml')
        self.use_global = bool(g('global_localization'))
        self.spin_speed = float(g('spin_speed'))
        self.spin_time = float(g('spin_turns')) * 2.0 * math.pi / max(self.spin_speed, 0.05)

        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_pose, 10)
        self.state_client = self.create_client(GetState, '/amcl/get_state')
        self.global_client = self.create_client(Empty, '/reinitialize_global_localization')

        self.pose = None          # (x, y, yaw) from AMCL
        self.saved = None         # last pose written to file
        self.saving = False       # only after the start pose has been set
        self.state = 'wait_amcl'
        self.t_state = time.monotonic()
        self.pending = None       # running GetState call
        self.sent = 0

        self.create_timer(0.1, self.step)
        self.create_timer(float(g('save_period')), self.save)
        self.get_logger().info(f'Pose file: {self.pose_file}')

    # ── helpers ──────────────────────────────────────

    def set_state(self, s):
        self.state = s
        self.t_state = time.monotonic()

    def elapsed(self):
        return time.monotonic() - self.t_state

    def load_pose(self):
        try:
            with open(self.pose_file) as f:
                d = yaml.safe_load(f)
            return float(d['x']), float(d['y']), float(d['yaw'])
        except Exception:
            return None

    def publish_initial(self, x, y, yaw):
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.09      # 0.3 m std in x and y
        cov[35] = 0.05              # about 13 deg std in yaw
        msg.pose.covariance = cov
        self.init_pub.publish(msg)

    def stop_robot(self):
        self.cmd_pub.publish(Twist())

    # ── state machine ────────────────────────────────

    def step(self):
        if self.state == 'wait_amcl':
            # Ask AMCL every second whether it is active (lifecycle state 3)
            if self.pending is None and self.elapsed() > 1.0:
                if self.state_client.service_is_ready():
                    self.pending = self.state_client.call_async(GetState.Request())
                self.t_state = time.monotonic()
            elif self.pending is not None and self.pending.done():
                res = self.pending.result()
                self.pending = None
                if res is not None and res.current_state.id == 3:
                    self.get_logger().info('AMCL is active')
                    self.set_state('settle')

        elif self.state == 'settle':
            if self.elapsed() > 2.0:          # let AMCL load map + first scans
                if self.use_global:
                    self.start_global()
                else:
                    self.restore()

        elif self.state == 'restoring':
            # send the saved pose 3 times, 0.5 s apart (robust against lost messages)
            if self.elapsed() > 0.5:
                self.publish_initial(*self.restore_pose)
                self.sent += 1
                self.t_state = time.monotonic()
                if self.sent >= 3:
                    self.get_logger().info('Start pose restored. Check in RViz that the scan lies on the walls.')
                    self.set_state('wait_save')

        elif self.state == 'global_call':
            if self.global_future.done():
                self.get_logger().info(
                    f'Searching the whole map: turning slowly in place for {self.spin_time:.0f} s ...')
                self.set_state('spinning')

        elif self.state == 'spinning':
            if self.elapsed() < self.spin_time:
                t = Twist()
                t.angular.z = self.spin_speed
                self.cmd_pub.publish(t)
            else:
                self.stop_robot()
                self.get_logger().info('Search finished. Check in RViz that the scan lies on the walls.')
                self.set_state('wait_save')

        elif self.state == 'wait_save':
            # give AMCL time to apply the pose before we start overwriting the file
            if self.elapsed() > 3.0:
                self.saving = True
                self.set_state('done')

    def restore(self):
        p = self.load_pose()
        if p is None:
            self.get_logger().warn(
                'No saved pose yet: AMCL starts at the mapping start point. '
                'If the robot is elsewhere, use 2D Pose Estimate once '
                '(or start with global_localization:=true).')
            self.set_state('wait_save')
            return
        self.restore_pose = p
        self.sent = 0
        self.get_logger().info(
            f'Restoring last pose: x={p[0]:.2f} y={p[1]:.2f} yaw={math.degrees(p[2]):.0f} deg')
        self.set_state('restoring')

    def start_global(self):
        if not self.global_client.service_is_ready():
            self.get_logger().warn('Global localization service not ready, retrying ...')
            self.set_state('settle')
            return
        self.global_future = self.global_client.call_async(Empty.Request())
        self.set_state('global_call')

    # ── saving ───────────────────────────────────────

    def on_pose(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def save(self, force=False):
        if not self.saving or self.pose is None:
            return
        if not force and self.saved is not None:
            dx = self.pose[0] - self.saved[0]
            dy = self.pose[1] - self.saved[1]
            dyaw = abs(math.atan2(math.sin(self.pose[2] - self.saved[2]),
                                  math.cos(self.pose[2] - self.saved[2])))
            if math.hypot(dx, dy) < 0.02 and dyaw < 0.02:
                return
        tmp = self.pose_file + '.tmp'
        try:
            with open(tmp, 'w') as f:
                yaml.safe_dump({'x': float(self.pose[0]), 'y': float(self.pose[1]),
                                'yaw': float(self.pose[2]),
                                'saved': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
            os.replace(tmp, self.pose_file)   # never leaves a half-written file
            self.saved = self.pose
        except OSError as exc:
            self.get_logger().warn(f'Could not save pose: {exc}', throttle_duration_sec=10.0)


def main(args=None):
    rclpy.init(args=args)
    node = PoseKeeper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if node.state == 'spinning':
                node.stop_robot()
            node.save(force=True)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
