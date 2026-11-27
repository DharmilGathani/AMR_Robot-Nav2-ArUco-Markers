# Low-cost AMR: SLAM navigation + ArUco precision docking

An industrial autonomous mobile robot (AMR) built on a **Raspberry Pi 4 (ROS2 Humble)** and an **ESP32**.
It navigates on a SLAM map with a lightweight custom planner (`simple_nav`) and then docks
precisely at a pickup/drop table using an **ArUco marker**.

**Two-stage positioning**

| Stage | Method | Accuracy |
|---|---|---|
| 1. Navigation | SLAM map + AMCL + `simple_nav` (A* + pure pursuit) | goal tolerance 12 cm / 8.6° |
| 2. Docking | ArUco marker (ID 0, 6.6 cm) + state machine | stops at 19 cm, ~0.4 cm camera-measured error |

## Hardware

| Part | Used for |
|---|---|
| Raspberry Pi 4, Ubuntu 22.04, ROS2 Humble | high-level control |
| ESP32 + Cytron MDD10A | wheel PID speed control |
| 2 × DC motors with hall encoders | odometry |
| MPU6050 | gyro yaw for odometry |
| YDLidar X2 | mapping, localization, obstacles |
| Logitech C270 | ArUco marker detection |

## Repository layout

```
firmware/pi_communication/pi_communication.ino   ESP32 firmware (PID, encoders, gyro)
my_amr_robot/                                    ROS2 package
  launch/simple_nav.launch.py      LiDAR + map + AMCL localization + simple_nav
  launch/slam_mapping.launch.py    LiDAR + slam_toolbox, to make a new map
  config/nav2_params.yaml          AMCL / map server settings
  config/slam_config.yaml          slam_toolbox settings
  config/aruco_config.yaml         marker size, dictionary, camera position
  urdf/amr_robot.urdf.xacro        robot model (TF frames)
  scripts/base_controller_straight.py   serial link to ESP32, odometry, heading hold
  scripts/simple_nav.py            planner + follower + obstacle check
  scripts/pose_keeper.py           saves/restores the robot pose on the map
  scripts/nav_aruco.py             goal -> simple_nav -> ArUco alignment
  scripts/align_test.py            ArUco alignment state machine (SEARCH/TURN/FORWARD/SQUARE)
  scripts/aruco_tools.py           marker detection and pose maths
  scripts/aruco_test.py            tool: check marker detection, write aruco_config.yaml
  scripts/self_mask_calibrate.py   tool: learn which LiDAR beams hit the robot itself
maps/                              put your map (.yaml + .pgm) here
```

## Install

```bash
sudo apt install ros-humble-nav2-bringup ros-humble-slam-toolbox ros-humble-usb-cam \
                 ros-humble-xacro ros-humble-robot-state-publisher ros-humble-joint-state-publisher \
                 python3-opencv python3-numpy python3-serial python3-yaml
# YDLidar driver: https://github.com/YDLIDAR/ydlidar_ros2_driver (build in the same workspace)

mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/<your-username>/amr-simple-nav-aruco.git
cp -r amr-simple-nav-aruco/my_amr_robot .
cd ~/ros2_ws && colcon build --packages-select my_amr_robot
source install/setup.bash
```

Flash `firmware/pi_communication/pi_communication.ino` to the ESP32 (Arduino IDE, ESP32 core 3.x).

## Run

In every terminal: `source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash`

**Make a map (once)**
```bash
ros2 launch my_amr_robot slam_mapping.launch.py lidar_port:=/dev/ttyUSB1
python3 ~/ros2_ws/src/my_amr_robot/scripts/base_controller_straight.py --ros-args -p serial_port:=/dev/ttyUSB0
# drive the robot around, then:
ros2 run nav2_map_server map_saver_cli -f ~/maps/lab_v3
```

**Navigation + ArUco docking**

| Terminal | Command |
|---|---|
| 1 | `python3 ~/ros2_ws/src/my_amr_robot/scripts/base_controller_straight.py --ros-args -p serial_port:=/dev/ttyUSB0` |
| 2 | `ros2 launch my_amr_robot simple_nav.launch.py map:=$HOME/maps/lab_v3.yaml lidar_port:=/dev/ttyUSB1 robot_radius:=0.22` |
| 3 | `ros2 run usb_cam usb_cam_node_exe --ros-args -p video_device:=/dev/video2 -p image_width:=640 -p image_height:=480 -p framerate:=15.0 -p pixel_format:=yuyv` |
| 4 | `cd ~/ros2_ws/src/my_amr_robot/scripts && python3 nav_aruco.py --id 0` |
| 5 | `LIBGL_ALWAYS_SOFTWARE=1 QT_QPA_PLATFORM=xcb rviz2 -d /opt/ros/humble/share/nav2_bringup/rviz/nav2_default_view.rviz` |

In RViz: **2D Pose Estimate** first, then **2D Goal Pose** near the marker.
The robot drives there with `simple_nav`, then aligns to the marker and stops at 19 cm.

Camera and serial device numbers can change after replugging: check with
`v4l2-ctl --list-devices` and `ls /dev/ttyUSB*`.

## Key parameters

| Parameter | Value |
|---|---|
| robot radius | 0.22 m |
| max speed | 0.15 m/s |
| goal tolerance | 0.12 m, 0.15 rad |
| LiDAR | inverted, yaw 3.14159, range_min 0.25 m |
| ArUco | DICT_4X4_50, ID 0, 6.6 cm, camera 0.18 m in front of the axle, stop distance 0.19 m |
