"""
tag_detector: detect ArUco tags in the drone's camera images.

Subscribes:
    image_topic        sensor_msgs/Image       (default /oakd/rgb/image_raw)
    camera_info_topic  sensor_msgs/CameraInfo  (default /oakd/rgb/camera_info)

Publishes:
    /ndelok/detections   std_msgs/String  JSON, one message per image with tags:
        {"stamp": [sec, nanosec], "frame_id": "...",
         "tags": [{"id": 3, "size_px": 80.5, "position": [x, y, z],
                   "orientation": [x, y, z, w]}, ...]}
        Pose of each tag in the camera's optical frame (x right, y down,
        z forward), the tag's z axis pointing out of it. position and
        orientation are null until camera_info has been received.
    /ndelok/tag_poses    geometry_msgs/PoseArray  the same poses, for RViz
    /ndelok/debug_image  sensor_msgs/Image  the image with the tags drawn

Parameters (besides the topics):
    dictionary             ArUco dictionary (default DICT_4X4_50)
    marker_size            black square side in metres (default 0.1875)
    min_marker_size_px     drop tags smaller than this in the image (default
                           20): far-away tags are only a few pixels and their
                           ids get misread
    error_correction_rate  0..1, lower rejects doubtful reads (default 0.3)
    publish_debug_image    (default true)
"""

import json
import signal

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Pose, PoseArray
from ndelok.aruco import ArucoDetector
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String


class TagDetector(Node):
    """ROS node wrapping ndelok.aruco.ArucoDetector."""

    def __init__(self):
        """Read parameters and set up topics."""
        super().__init__('tag_detector')
        image_topic = self.declare_parameter(
            'image_topic', '/oakd/rgb/image_raw').value
        info_topic = self.declare_parameter(
            'camera_info_topic', '/oakd/rgb/camera_info').value
        dictionary = self.declare_parameter('dictionary', 'DICT_4X4_50').value
        marker_size = self.declare_parameter('marker_size', 0.1875).value
        min_size_px = self.declare_parameter(
            'min_marker_size_px', 20.0).value
        error_correction = self.declare_parameter(
            'error_correction_rate', 0.3).value
        self.publish_debug = self.declare_parameter(
            'publish_debug_image', True).value

        self.detector = ArucoDetector(
            dictionary, marker_size, min_size_px, error_correction)
        self.bridge = CvBridge()
        self.camera_matrix = None
        self.dist_coeffs = None

        self.create_subscription(
            Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(
            CameraInfo, info_topic, self.on_camera_info,
            qos_profile_sensor_data)
        self.detections_pub = self.create_publisher(
            String, '/ndelok/detections', 10)
        self.poses_pub = self.create_publisher(
            PoseArray, '/ndelok/tag_poses', 10)
        self.debug_pub = self.create_publisher(
            Image, '/ndelok/debug_image', qos_profile_sensor_data)

        self.get_logger().info(
            f'Detecting {dictionary} tags ({marker_size} m, at least '
            f'{min_size_px} px) on {image_topic}')

    def on_camera_info(self, msg):
        """Store the camera intrinsics (first message only)."""
        if self.camera_matrix is not None:
            return
        k = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if k[0, 0] == 0.0:
            return  # not calibrated
        self.camera_matrix = k
        d = np.array(msg.d, dtype=np.float64)
        self.dist_coeffs = d if d.size else np.zeros(5)
        self.get_logger().info(
            f'Got camera_info: fx={k[0, 0]:.1f} fy={k[1, 1]:.1f} '
            f'cx={k[0, 2]:.1f} cy={k[1, 2]:.1f}')

    def on_image(self, msg):
        """Detect tags in one image and publish them."""
        # ArUco takes the colour image as is (it converts to grey inside),
        # and the debug image keeps its colours. A mono camera comes out grey.
        try:
            image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            self.get_logger().error(
                f'Cannot convert image ({msg.encoding}): {e}',
                throttle_duration_sec=5.0)
            return

        detections, corners, ids = self.detector.detect(
            image, self.camera_matrix, self.dist_coeffs)

        if detections:
            out = String()
            out.data = json.dumps({
                'stamp': [msg.header.stamp.sec, msg.header.stamp.nanosec],
                'frame_id': msg.header.frame_id,
                'tags': detections,
            })
            self.detections_pub.publish(out)

            poses = PoseArray()
            poses.header = msg.header
            for d in detections:
                if d['position'] is None:
                    continue
                pose = Pose()
                (pose.position.x, pose.position.y,
                 pose.position.z) = d['position']
                (pose.orientation.x, pose.orientation.y,
                 pose.orientation.z, pose.orientation.w) = d['orientation']
                poses.poses.append(pose)
            if poses.poses:
                self.poses_pub.publish(poses)

        if self.publish_debug and self.debug_pub.get_subscription_count():
            debug = image.copy()
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(debug, corners, ids)
            debug_msg = self.bridge.cv2_to_imgmsg(debug, 'bgr8')
            debug_msg.header = msg.header
            self.debug_pub.publish(debug_msg)


def main(args=None):
    """Run the tag_detector node."""
    rclpy.init(args=args)
    node = TagDetector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ctrl-C under ros2 launch arrives twice (terminal + launch): don't
        # let the second one interrupt the cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
