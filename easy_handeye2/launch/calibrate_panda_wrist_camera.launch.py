from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    easy_handeye_launch = os.path.join(
        get_package_share_directory("easy_handeye2"), "launch", "calibrate.launch.py"
    )

    return LaunchDescription(
        [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(easy_handeye_launch),
                launch_arguments={
                    "name": "ur_charuco",
                    "calibration_type": "eye_in_hand",
                    "tracking_base_frame": "camera_color_optical_frame",
                    "tracking_marker_frame": "charuco_board",
                    "robot_base_frame": "panda_link0",
                    "robot_effector_frame": "panda_hand_tcp",
                }.items(),
            )
        ]
    )
