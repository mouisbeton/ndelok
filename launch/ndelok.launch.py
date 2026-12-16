"""Start tag_detector and inventory_counter."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Return the launch description."""
    args = [
        DeclareLaunchArgument('image_topic', default_value='/oakd/rgb/image_raw'),
        DeclareLaunchArgument('camera_info_topic',
                              default_value='/oakd/rgb/camera_info'),
        DeclareLaunchArgument(
            'inventory_file',
            default_value=os.path.expanduser(
                '~/fp_copter/sim/config/inventory.yaml')),
        DeclareLaunchArgument('min_sightings', default_value='5'),
        DeclareLaunchArgument('report_file', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
    ]
    use_sim_time = LaunchConfiguration('use_sim_time')
    return LaunchDescription(args + [
        Node(
            package='ndelok', executable='tag_detector', output='screen',
            parameters=[{
                'image_topic': LaunchConfiguration('image_topic'),
                'camera_info_topic': LaunchConfiguration('camera_info_topic'),
                'use_sim_time': use_sim_time,
            }]),
        Node(
            package='ndelok', executable='inventory_counter', output='screen',
            parameters=[{
                'inventory_file': LaunchConfiguration('inventory_file'),
                'min_sightings': LaunchConfiguration('min_sightings'),
                'report_file': LaunchConfiguration('report_file'),
                'use_sim_time': use_sim_time,
            }]),
    ])
