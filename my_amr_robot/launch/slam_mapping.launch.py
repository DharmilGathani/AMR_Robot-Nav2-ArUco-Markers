"""
slam_mapping.launch.py - robot_state_publisher + LiDAR + slam_toolbox (mapping)

LiDAR orientation can be tested from the command line:
  ros2 launch my_amr_robot slam_mapping.launch.py lidar_inverted:=true laser_yaw:=3.14159
Verified on the robot: inverted=true, yaw=3.14159 (now the defaults).
"""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    pkg_path = get_package_share_directory('my_amr_robot')
    xacro_file = os.path.join(pkg_path, 'urdf', 'amr_robot.urdf.xacro')
    robot_description_content = xacro.process_file(xacro_file).toxml()
    slam_config = os.path.join(pkg_path, 'config', 'slam_config.yaml')

    lidar_port = LaunchConfiguration('lidar_port')
    lidar_inverted = LaunchConfiguration('lidar_inverted')
    laser_yaw = LaunchConfiguration('laser_yaw')
    lidar_range_min = LaunchConfiguration('lidar_range_min')

    declare_lidar_port = DeclareLaunchArgument(
        'lidar_port', default_value='/dev/ttyUSB1',
        description='Serial port of the YDLidar X2')
    declare_lidar_inverted = DeclareLaunchArgument(
        'lidar_inverted', default_value='true',
        description='YDLidar scan direction (fixes LEFT/RIGHT mirror)')
    declare_laser_yaw = DeclareLaunchArgument(
        'laser_yaw', default_value='3.14159',
        description='LiDAR yaw on the robot in rad (0.0 or 3.14159, fixes FRONT/BACK)')
    declare_lidar_range_min = DeclareLaunchArgument(
        'lidar_range_min', default_value='0.25',
        description='Ignore LiDAR points closer than this (m): keeps the robot body out of the map')

    # ── ROBOT STATE PUBLISHER ────────────────────────
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description_content,
            'use_sim_time': False
        }]
    )

    # ── JOINT STATES (wheel links for RobotModel) ────
    joint_state_publisher = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher',
        parameters=[{'use_sim_time': False}]
    )

    # ── STATIC TF base_link -> laser_frame ───────────
    # Arguments: x y z yaw pitch roll parent child
    static_tf_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_tf_base_to_laser',
        arguments=['0.0', '0.0', '0.115', laser_yaw, '0.0', '0.0',
                   'base_link', 'laser_frame'],
    )

    # ── YDLIDAR X2 ───────────────────────────────────
    ydlidar_node = Node(
        package='ydlidar_ros2_driver',
        executable='ydlidar_ros2_driver_node',
        name='ydlidar_ros2_driver_node',
        output='screen',
        parameters=[{
            'port':                 lidar_port,
            'frame_id':             'laser_frame',
            'baudrate':             115200,
            'lidar_type':           1,
            'device_type':          6,
            'sample_rate':          3,
            'abnormal_check_count': 4,
            'fixed_resolution':     False,
            'reversion':            False,
            'inverted':             ParameterValue(lidar_inverted, value_type=bool),
            'auto_reconnect':       True,
            'isSingleChannel':      True,
            'intensity':            False,
            'support_motor_dtr':    True,
            'angle_min':           -180.0,
            'angle_max':            180.0,
            'range_min':            ParameterValue(lidar_range_min, value_type=float),
            'range_max':            8.0,
            'frequency':            6.0,
            'invalid_range_is_inf': True
        }]
    )

    # ── SLAM TOOLBOX ─────────────────────────────────
    slam_node = Node(
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        output='screen',
        parameters=[slam_config, {'use_sim_time': False}]
    )

    return LaunchDescription([
        declare_lidar_port,
        declare_lidar_inverted,
        declare_laser_yaw,
        declare_lidar_range_min,
        robot_state_publisher,
        joint_state_publisher,
        static_tf_node,
        ydlidar_node,
        TimerAction(period=3.0, actions=[slam_node]),
    ])
