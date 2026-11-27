#!/usr/bin/env python3
"""
base_controller_straight.py - same as base_controller.py PLUS gyro HEADING HOLD:
when driving straight (no turn command) the robot keeps its heading using the gyro,
so it no longer drifts left/right. Turning commands work exactly as before.

ROS2 <-> ESP32 bridge for my_amr_robot (closed-loop RPM version)

  /cmd_vel (Twist)  ->  RPM,left,right  (ESP32 runs the wheel PID)
  ENC,left,right    ->  /odom + TF odom -> base_frame
  IMU,yaw,rate,ok   ->  rotation from the MPU6050 gyro (use_imu:=true),
                        distance from the wheels. Falls back to wheel yaw
                        if the gyro is missing. Also published on /imu/data.

Requires firmware pi_communication.ino v2, with directions fixed by
`pid_tune.py dirtest` so that forward travel makes BOTH encoder counts increase.

Run:
  python3 base_controller.py
  python3 base_controller.py --ros-args -p serial_port:=/dev/ttyUSB1 -p base_frame:=base_link
"""
import math
import time

import serial
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster


class BaseController(Node):

    def __init__(self):
        super().__init__('base_controller')

        # ── PARAMETERS ───────────────────────────────
        defaults = {
            'serial_port': '/dev/ttyUSB0',
            'baudrate': 115200,
            'wheel_diameter': 0.100,      # m
            'wheel_base': 0.355,          # m, calibrate with rotation test
            'left_cpr': 269.6,            # counts per wheel rev, calibrate
            'right_cpr': 268.4,
            'left_encoder_sign': 1.0,     # keep +1: firmware already fixes signs
            'right_encoder_sign': 1.0,
            'max_linear': 0.30,           # m/s
            'max_angular': 1.0,           # rad/s
            'max_wheel_rpm': 100.0,
            'cmd_timeout': 0.5,           # s without /cmd_vel -> stop
            'send_rate': 20.0,            # Hz command stream to ESP32
            'odom_frame': 'odom',
            'base_frame': 'base_footprint',
            'publish_tf': True,
            'use_imu': True,              # gyro for rotation (false = wheels only)
            'imu_timeout': 0.3,           # s, older gyro data -> wheel yaw
            # Normally false. true = flip forward/backward for commands AND odometry
            # (only if the robot's front is the ESP32's 'backward' side).
            'reverse_drive': True, 
            # Heading hold (drive straight): correction = kp * heading error
            'heading_hold': True,
            'heading_kp': 2.0,            # rad/s per rad of heading error
            'heading_max_corr': 0.35,     # rad/s, max correction
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        g = lambda n: self.get_parameter(n).value

        self.port = g('serial_port')
        self.baud = int(g('baudrate'))
        self.wheel_d = float(g('wheel_diameter'))
        self.wheel_base = float(g('wheel_base'))
        self.left_cpr = float(g('left_cpr'))
        self.right_cpr = float(g('right_cpr'))
        self.left_sign = float(g('left_encoder_sign'))
        self.right_sign = float(g('right_encoder_sign'))
        self.max_linear = float(g('max_linear'))
        self.max_angular = float(g('max_angular'))
        self.max_wheel_rpm = float(g('max_wheel_rpm'))
        self.cmd_timeout = float(g('cmd_timeout'))
        self.odom_frame = g('odom_frame')
        self.base_frame = g('base_frame')
        self.publish_tf = bool(g('publish_tf'))
        self.use_imu = bool(g('use_imu'))
        self.imu_timeout = float(g('imu_timeout'))
        self.reverse_drive = bool(g('reverse_drive'))
        self.heading_hold = bool(g('heading_hold'))
        self.heading_kp = float(g('heading_kp'))
        self.heading_max_corr = float(g('heading_max_corr'))
        self.cmd_v = 0.0
        self.cmd_w = 0.0
        self.heading_ref = None

        # gyro state (must exist before the serial port opens)
        self.imu_yaw = None
        self.imu_rate = 0.0
        self.imu_time = 0.0
        self.prev_imu_yaw = None

        # ── SERIAL ───────────────────────────────────
        self.ser = None
        self.rx_buf = b''
        self.last_reconnect = 0.0
        self.open_serial(initial=True)

        # ── STATE ────────────────────────────────────
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.v = 0.0
        self.w = 0.0
        self.prev_left = None
        self.prev_right = None
        self.prev_enc_time = None

        self.target_rpm = (0.0, 0.0)
        self.last_cmd_time = 0.0
        self.last_idle_send = 0.0

        # ── ROS ──────────────────────────────────────
        self.create_subscription(Twist, '/cmd_vel', self.cmd_vel_callback, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 10)
        self.create_timer(5.0, self.check_imu)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.create_timer(0.01, self.read_serial)
        self.create_timer(1.0 / float(g('send_rate')), self.send_loop)

        self.get_logger().info('======================================')
        self.get_logger().info(' Base Controller STRAIGHT (closed-loop RPM + heading hold)')
        self.get_logger().info(f' Port        : {self.port}')
        self.get_logger().info(f' Wheel base  : {self.wheel_base} m')
        self.get_logger().info(f' CPR L / R   : {self.left_cpr} / {self.right_cpr}')
        self.get_logger().info(f' Frames      : {self.odom_frame} -> {self.base_frame}')
        self.get_logger().info(f' Gyro yaw    : {"ON" if self.use_imu else "OFF (wheels only)"}')
        self.get_logger().info(f' Reverse drv : {"ON" if self.reverse_drive else "OFF"}')
        self.get_logger().info('======================================')

    # ── SERIAL HANDLING ──────────────────────────────

    def open_serial(self, initial=False):
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0, write_timeout=0.1)
            time.sleep(3.0)  # ESP32 reboots and calibrates the gyro (keep robot still)
            self.ser.reset_input_buffer()
            self.rx_buf = b''
            self.prev_left = None
            self.send_command('STOP')
            self.get_logger().info(f'Connected to ESP32 on {self.port}')
        except (serial.SerialException, OSError) as exc:
            self.ser = None
            if initial:
                self.get_logger().error(f'Could not open {self.port}: {exc}')
                raise
            self.get_logger().warn(f'Reconnect failed: {exc}', throttle_duration_sec=5.0)

    def handle_serial_error(self, exc):
        self.get_logger().error(f'Serial error: {exc}. Will try to reconnect.')
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser = None

    def send_command(self, command):
        if self.ser is None:
            return
        try:
            self.ser.write((command + '\n').encode())
        except (serial.SerialException, OSError) as exc:
            self.handle_serial_error(exc)

    def read_serial(self):
        if self.ser is None:
            now = time.monotonic()
            if now - self.last_reconnect > 2.0:
                self.last_reconnect = now
                self.open_serial()
            return
        try:
            n = self.ser.in_waiting
            if n:
                self.rx_buf += self.ser.read(n)
        except (serial.SerialException, OSError) as exc:
            self.handle_serial_error(exc)
            return

        # Only complete lines are parsed (partial lines stay in the buffer)
        while b'\n' in self.rx_buf:
            raw, self.rx_buf = self.rx_buf.split(b'\n', 1)
            self.handle_line(raw.decode('ascii', errors='ignore').strip())
        if len(self.rx_buf) > 4096:
            self.rx_buf = b''

    def handle_line(self, line):
        if line.startswith('ENC,'):
            parts = line.split(',')
            if len(parts) != 3:
                return
            try:
                self.update_odometry(int(parts[1]), int(parts[2]))
            except ValueError:
                pass
        elif line.startswith('IMU,'):
            parts = line.split(',')
            if len(parts) != 4:
                return
            try:
                yaw, rate, ok = float(parts[1]), float(parts[2]), int(parts[3])
            except ValueError:
                return
            if ok == 1:
                self.imu_yaw = yaw
                self.imu_rate = rate
                self.imu_time = time.monotonic()
                self.publish_imu()
        elif line.startswith('ESP32_AMR_PID_READY'):
            self.get_logger().warn('ESP32 restarted: encoder and gyro baseline reset')
            self.prev_left = None
            self.prev_imu_yaw = None
            self.imu_yaw = None
        elif line.startswith('WARN') or line.startswith('ERR'):
            self.get_logger().warn(f'ESP32: {line}', throttle_duration_sec=2.0)

    # ── COMMANDS ─────────────────────────────────────

    def cmd_vel_callback(self, msg):
        v = max(-self.max_linear, min(self.max_linear, msg.linear.x))
        w = max(-self.max_angular, min(self.max_angular, msg.angular.z))
        self.cmd_v = v
        self.cmd_w = w
        self.last_cmd_time = time.monotonic()

    def wheel_rpm(self, v, w):
        """Robot-frame (v, w) -> wheel RPM (left, right) for the ESP32."""
        if self.reverse_drive:
            v = -v   # robot frame rotated 180 deg vs ESP32 frame (w stays the same)

        # Standard differential drive (positive w = turn left = CCW)
        v_left = v - w * self.wheel_base / 2.0
        v_right = v + w * self.wheel_base / 2.0

        k = 60.0 / (math.pi * self.wheel_d)  # m/s -> RPM
        rpm_l = v_left * k
        rpm_r = v_right * k

        # Scale both wheels together so the curve shape is kept
        biggest = max(abs(rpm_l), abs(rpm_r))
        if biggest > self.max_wheel_rpm:
            s = self.max_wheel_rpm / biggest
            rpm_l *= s
            rpm_r *= s
        return rpm_l, rpm_r

    def heading_correction(self, v, w):
        """Extra w that keeps the heading while driving straight."""
        straight = abs(w) < 0.02 and abs(v) > 0.02
        if not (self.heading_hold and straight):
            self.heading_ref = None          # turning or stopped: forget the reference
            return 0.0
        if self.heading_ref is None:
            self.heading_ref = self.theta    # heading at the moment straight driving starts
            return 0.0
        err = math.atan2(math.sin(self.heading_ref - self.theta),
                         math.cos(self.heading_ref - self.theta))
        corr = self.heading_kp * err
        return max(-self.heading_max_corr, min(self.heading_max_corr, corr))

    def send_loop(self):
        now = time.monotonic()
        if now - self.last_cmd_time < self.cmd_timeout:
            w = self.cmd_w + self.heading_correction(self.cmd_v, self.cmd_w)
            l, r = self.wheel_rpm(self.cmd_v, w)
            self.target_rpm = (l, r)
            self.send_command(f'RPM,{l:.1f},{r:.1f}')
        elif now - self.last_idle_send > 0.2:
            self.heading_ref = None
            # No /cmd_vel: ramped stop, keeps the ESP32 watchdog fed
            self.last_idle_send = now
            self.send_command('RPM,0.0,0.0')

    # ── ODOMETRY ─────────────────────────────────────

    def update_odometry(self, left, right):
        now = time.monotonic()
        if self.prev_left is None:
            self.prev_left, self.prev_right, self.prev_enc_time = left, right, now
            return

        dl_counts = (left - self.prev_left) * self.left_sign
        dr_counts = (right - self.prev_right) * self.right_sign
        dt = now - self.prev_enc_time
        self.prev_left, self.prev_right, self.prev_enc_time = left, right, now

        # Reject impossible jumps (ESP reset, RESET command, corrupted line)
        if abs(dl_counts) > 3 * self.left_cpr or abs(dr_counts) > 3 * self.right_cpr:
            self.get_logger().warn('Encoder jump ignored')
            return

        dist_l = dl_counts / self.left_cpr * math.pi * self.wheel_d
        dist_r = dr_counts / self.right_cpr * math.pi * self.wheel_d
        ds = (dist_l + dist_r) / 2.0
        if self.reverse_drive:
            ds = -ds  # same 180 deg frame rotation as in cmd_vel_callback
        dth = (dist_r - dist_l) / self.wheel_base   # wheel yaw (fallback)

        gyro_used = False
        if self.use_imu and self.imu_fresh():
            if self.prev_imu_yaw is not None:
                d = self.imu_yaw - self.prev_imu_yaw
                if abs(d) < 1.0:          # ignore impossible jumps
                    dth = d
                    gyro_used = True
            self.prev_imu_yaw = self.imu_yaw
        else:
            self.prev_imu_yaw = None      # re-sync when the gyro comes back

        mid = self.theta + dth / 2.0
        self.x += ds * math.cos(mid)
        self.y += ds * math.sin(mid)
        self.theta = math.atan2(math.sin(self.theta + dth), math.cos(self.theta + dth))

        if dt > 1e-3:
            a = 0.5  # light smoothing of velocity
            self.v = a * (ds / dt) + (1 - a) * self.v
            if gyro_used:
                self.w = self.imu_rate
            else:
                self.w = a * (dth / dt) + (1 - a) * self.w

        self.publish_odometry()

    def publish_odometry(self):
        stamp = self.get_clock().now().to_msg()
        qz = math.sin(self.theta / 2.0)
        qw = math.cos(self.theta / 2.0)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = self.v
        odom.twist.twist.angular.z = self.w

        cov = [0.0] * 36
        cov[0] = cov[7] = 0.01
        cov[14] = cov[21] = cov[28] = 1e9
        cov[35] = 0.03
        odom.pose.covariance = cov
        odom.twist.covariance = cov
        self.odom_pub.publish(odom)

        if self.publish_tf:
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = self.odom_frame
            tf.child_frame_id = self.base_frame
            tf.transform.translation.x = self.x
            tf.transform.translation.y = self.y
            tf.transform.rotation.z = qz
            tf.transform.rotation.w = qw
            self.tf_broadcaster.sendTransform(tf)

        self.get_logger().info(
            f'Odom x={self.x:.3f} y={self.y:.3f} th={math.degrees(self.theta):.1f}deg '
            f'v={self.v:.2f} w={self.w:.2f}',
            throttle_duration_sec=2.0)

    # ── GYRO ─────────────────────────────────────────

    def imu_fresh(self):
        return (self.imu_yaw is not None and
                time.monotonic() - self.imu_time < self.imu_timeout)

    def check_imu(self):
        if self.use_imu and not self.imu_fresh():
            self.get_logger().warn(
                'No gyro data from ESP32: using WHEEL yaw (check MPU6050 wiring)')

    def publish_imu(self):
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.orientation.z = math.sin(self.imu_yaw / 2.0)
        msg.orientation.w = math.cos(self.imu_yaw / 2.0)
        msg.orientation_covariance = [1e6, 0.0, 0.0, 0.0, 1e6, 0.0, 0.0, 0.0, 0.01]
        msg.angular_velocity.z = self.imu_rate
        msg.angular_velocity_covariance = [1e6, 0.0, 0.0, 0.0, 1e6, 0.0, 0.0, 0.0, 0.001]
        msg.linear_acceleration_covariance[0] = -1.0   # not provided
        self.imu_pub.publish(msg)

    # ── CLEANUP ──────────────────────────────────────

    def destroy_node(self):
        try:
            self.send_command('STOP')
            if self.ser is not None:
                self.ser.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = BaseController()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
