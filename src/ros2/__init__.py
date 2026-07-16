"""ROS 2 deployment nodes for the RL goal-reaching robot.

These nodes are skeletons: rclpy is imported lazily so the module can be
imported and tested without ROS 2 installed. ROS 2 is NOT a pip dependency;
it is installed via apt/ros2 on the robot or a ROS 2 machine (see GUIDE.md).

Topics used:
    /odom            - robot odometry (position + heading), subscribed by policy node.
    /goal_pose       - current goal pose, subscribed by policy node.
    /cmd_vel         - policy velocity command, published by policy node,
                      subscribed by safety node.
    /cmd_vel_safe    - safety-checked velocity command, published by safety node.
    /emergency_stop  - bool flag, subscribed by both nodes; safety node zeroes output.
"""