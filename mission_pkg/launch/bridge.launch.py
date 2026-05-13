from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                '/camera_line/image_raw@sensor_msgs/msg/Image@gz.msgs.Image',
                '/camera_aruco/image_raw@sensor_msgs/msg/Image@gz.msgs.Image',
                '/lidar_down@sensor_msgs/msg/LaserScan@gz.msgs.LaserScan',
            ],
            output='screen'
        ),
    ])
