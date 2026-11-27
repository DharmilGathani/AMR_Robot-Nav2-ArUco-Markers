"""
simple_nav.launch.py - NEW simple navigation (no Nav2 planner/controller)

Starts: robot description, LiDAR, map_server + AMCL (localization only),
        pose_keeper (remembers the robot position) and simple_nav.py.
Does NOT start the base controller: run base_controller_straight.py first.
Do NOT run navigation.launch.py / slam_nav.launch.py at the same time.

Usage:
  ros2 launch my_amr_robot simple_nav.launch.py map:=$HOME/maps/lab_v3.yaml lidar_port:=/dev/ttyUSB1
  options: robot_radius:=0.22   max_speed:=0.15   global_localization:=true
           self_filter_radius:=0.32 (ignore robot body)   stop_distance:=0.40
"""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                            IncludeLaunchDescription, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_path = get_package_share_directory('my_amr_robot')
    nav2_bringup_dir = get_package_share_directory('nav2_bringup')
    scripts = os.path.join(os.path.expanduser('~'), 'ros2_ws', 'src', 'my_amr_robot', 'scripts')

    xacro_file = os.path.join(pkg_path, 'urdf', 'amr_robot.urdf.xacro')
    robot_description_content = xacro.process_file(xacro_file).toxml()

    map_file = LaunchConfiguration('map')
    params_file = LaunchConfiguration('params_file')
    lidar_port = LaunchConfiguration('lidar_port')
    lidar_inverted = LaunchConfiguration('lidar_inverted')
    laser_yaw = LaunchConfiguration('laser_yaw')
    lidar_range_min = LaunchConfiguration('lidar_range_min')
    robot_radius = LaunchConfiguration('robot_radius')
    max_speed = LaunchConfiguration('max_speed')
    global_localization = LaunchConfiguration('global_localization')
    self_filter_radius = LaunchConfiguration('self_filter_radius')
    stop_distance = LaunchConfiguration('stop_distance')

    args = [
        DeclareLaunchArgument('map', default_value=os.path.join(
            os.path.expanduser('~'), 'maps', 'lab_v3.yaml')),
        DeclareLaunchArgument('params_file', default_value=os.path.join(
            pkg_path, 'config', 'nav2_params.yaml'),
            description='only its amcl + map_server sections are used'),
        DeclareLaunchArgument('lidar_port', default_value='/dev/ttyUSB1'),
        DeclareLaunchArgument('lidar_inverted', default_value='true'),
        DeclareLaunchArgument('laser_yaw', default_value='3.14159'),
        DeclareLaunchArgument('lidar_range_min', default_value='0.25'),
        DeclareLaunchArgument('robot_radius', default_value='0.22',
                              description='half of the robot largest size (m)'),
        DeclareLaunchArgument('max_speed', default_value='0.15'),
        DeclareLaunchArgument('global_localization', default_value='false'),
        DeclareLaunchArgument('self_filter_radius', default_value='0.32',
                              description='ignore LiDAR points closer than this (robot body)'),
        DeclareLaunchArgument('stop_distance', default_value='0.40',
                              description='stop if an obstacle is closer than this in front'),
    ]

    robot_state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        name='robot_state_publisher', output='screen',
        parameters=[{'robot_description': robot_description_content, 'use_sim_time': False}])

    joint_state_publisher = Node(
        package='joint_state_publisher', executable='joint_state_publisher',
        name='joint_state_publisher', parameters=[{'use_sim_time': False}])

    static_tf_node = Node(
        package='tf2_ros', executable='static_transform_publisher',
        name='static_tf_base_to_laser',
        arguments=['0.0', '0.0', '0.115', laser_yaw, '0.0', '0.0', 'base_link', 'laser_frame'])

    ydlidar_node = Node(
        package='ydlidar_ros2_driver', executable='ydlidar_ros2_driver_node',
        name='ydlidar_ros2_driver_node', output='screen',
        parameters=[{
            'port': lidar_port, 'frame_id': 'laser_frame', 'baudrate': 115200,
            'lidar_type': 1, 'device_type': 6, 'sample_rate': 3,
            'abnormal_check_count': 4, 'fixed_resolution': False, 'reversion': False,
            'inverted': ParameterValue(lidar_inverted, value_type=bool),
            'auto_reconnect': True, 'isSingleChannel': True, 'intensity': False,
            'support_motor_dtr': True, 'angle_min': -180.0, 'angle_max': 180.0,
            'range_min': ParameterValue(lidar_range_min, value_type=float),
            'range_max': 8.0, 'frequency': 6.0, 'invalid_range_is_inf': True}])

    # map_server + AMCL only (no Nav2 planner/controller)
    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav2_bringup_dir, 'launch', 'localization_launch.py')),
        launch_arguments={
            'map': map_file, 'params_file': params_file, 'use_sim_time': 'false',
            'autostart': 'true', 'use_composition': 'False'}.items())

    pose_keeper = ExecuteProcess(
        cmd=['python3', os.path.join(scripts, 'pose_keeper.py'), '--ros-args',
             '-p', ['map_yaml:=', map_file],
             '-p', ['global_localization:=', global_localization]],
        output='screen')

    simple_nav = ExecuteProcess(
        cmd=['python3', os.path.join(scripts, 'simple_nav.py'), '--ros-args',
             '-p', ['robot_radius:=', robot_radius],
             '-p', ['max_speed:=', max_speed],
             '-p', ['self_filter_radius:=', self_filter_radius],
             '-p', ['stop_distance:=', stop_distance]],
        output='screen')

    return LaunchDescription(args + [
        robot_state_publisher, joint_state_publisher, static_tf_node, ydlidar_node,
        TimerAction(period=4.0, actions=[localization]),
        TimerAction(period=10.0, actions=[pose_keeper, simple_nav]),
    ])
