cmake_minimum_required(VERSION 3.8)
project(my_amr_robot)

find_package(ament_cmake REQUIRED)

# Python scripts are run directly (python3 scripts/<file>.py) and are also
# installed to share/ so the launch files can find them.
install(DIRECTORY
  urdf
  launch
  config
  scripts
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
