#!/usr/bin/env python3

import cv2
import numpy as np
import faulthandler

faulthandler.enable()

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped

from cv_bridge import CvBridge
from tf2_ros import TransformBroadcaster


class CharucoTFPublisher(Node):
    def __init__(self):
        super().__init__("charuco_tf_publisher")

        self.declare_parameter("image_topic", "/camera/camera/color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/camera/color/camera_info")
        self.declare_parameter("debug_image_topic", "/charuco/debug_image")

        self.declare_parameter("camera_frame", "camera_color_optical_frame")
        self.declare_parameter("target_frame", "charuco_board")

        self.declare_parameter("squares_x", 5)
        self.declare_parameter("squares_y", 7)
        self.declare_parameter("square_length", 0.04)
        self.declare_parameter("marker_length", 0.03)
        self.declare_parameter("min_corners", 6)

        self.image_topic = self.get_parameter("image_topic").value
        self.camera_info_topic = self.get_parameter("camera_info_topic").value
        self.debug_image_topic = self.get_parameter("debug_image_topic").value

        self.camera_frame = self.get_parameter("camera_frame").value
        self.target_frame = self.get_parameter("target_frame").value

        self.squares_x = int(self.get_parameter("squares_x").value)
        self.squares_y = int(self.get_parameter("squares_y").value)
        self.square_length = float(self.get_parameter("square_length").value)
        self.marker_length = float(self.get_parameter("marker_length").value)
        self.min_corners = int(self.get_parameter("min_corners").value)

        self.bridge = CvBridge()
        self.tf_broadcaster = TransformBroadcaster(self)

        self.camera_matrix = None
        self.dist_coeffs = None
        self.got_camera_info = False
        self.image_count = 0
        self.info_count = 0

        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

        self.board = cv2.aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            self.square_length,
            self.marker_length,
            self.dictionary,
        )

        self.detector_params = cv2.aruco.DetectorParameters()

        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.camera_info_callback,
            10,
        )

        self.image_sub = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            10,
        )

        self.debug_image_pub = self.create_publisher(
            Image,
            self.debug_image_topic,
            10,
        )

        self.status_timer = self.create_timer(2.0, self.status_callback)

        self.get_logger().info("Started ChArUco TF publisher")
        self.get_logger().info(f"OpenCV version:      {cv2.__version__}")
        self.get_logger().info(f"Image topic:         {self.image_topic}")
        self.get_logger().info(f"Camera info topic:   {self.camera_info_topic}")
        self.get_logger().info(f"Debug image topic:   {self.debug_image_topic}")
        self.get_logger().info(
            f"TF:                  {self.camera_frame} -> {self.target_frame}"
        )

    def status_callback(self):
        self.get_logger().info(
            f"Status: images={self.image_count}, camera_info={self.info_count}, "
            f"image_publishers={self.count_publishers(self.image_topic)}, "
            f"camera_info_publishers={self.count_publishers(self.camera_info_topic)}, "
            f"debug_subscribers={self.count_subscribers(self.debug_image_topic)}"
        )

    def camera_info_callback(self, msg):
        self.info_count += 1

        self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape(-1, 1)
        self.got_camera_info = True

        if self.camera_frame == "":
            self.camera_frame = msg.header.frame_id

        self.get_logger().info(f"[camera_info] received #{self.info_count}")
        self.get_logger().info(f"[camera_info] frame_id={msg.header.frame_id}")
        self.get_logger().info("[camera_info] stored camera calibration")

    def image_callback(self, msg):
        self.image_count += 1

        if not self.got_camera_info:
            self.get_logger().warn("[image] Waiting for camera_info...")
            return

        try:
            if msg.encoding in ["rgb8", "bgr8"]:
                image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            else:
                image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")

                if len(image.shape) == 3 and msg.encoding == "rgb8":
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        except Exception as exc:
            self.get_logger().error(f"[image] cv_bridge failed: {exc}")
            return

        if len(image.shape) == 2:
            gray = image
            debug_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            debug_image = image.copy()

        try:
            marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
                gray,
                self.dictionary,
                parameters=self.detector_params,
            )
        except Exception as exc:
            self.get_logger().error(f"[opencv] detectMarkers exception: {exc}")
            self.publish_debug_image(msg.header, debug_image)
            return

        if marker_ids is None:
            self.get_logger().info("[detect] no ArUco markers found")
            self.publish_debug_image(msg.header, debug_image)
            return

        cv2.aruco.drawDetectedMarkers(debug_image, marker_corners, marker_ids)

        self.get_logger().info(f"[detect] marker count={len(marker_ids)}")
        self.get_logger().info(f"[detect] marker ids={marker_ids.flatten().tolist()}")

        try:
            _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                marker_corners,
                marker_ids,
                gray,
                self.board,
                self.camera_matrix,
                self.dist_coeffs,
            )
        except Exception as exc:
            self.get_logger().error(
                f"[opencv] interpolateCornersCharuco exception: {exc}"
            )
            self.publish_debug_image(msg.header, debug_image)
            return

        if charuco_ids is None:
            self.get_logger().info("[detect] no ChArUco corners found")
            self.publish_debug_image(msg.header, debug_image)
            return

        cv2.aruco.drawDetectedCornersCharuco(
            debug_image,
            charuco_corners,
            charuco_ids,
        )

        self.get_logger().info(f"[detect] charuco corner count={len(charuco_ids)}")

        if len(charuco_ids) < self.min_corners:
            self.get_logger().warn(
                f"[detect] only {len(charuco_ids)} corners; need {self.min_corners}"
            )
            self.publish_debug_image(msg.header, debug_image)
            return

        try:
            object_points, image_points = self.board.matchImagePoints(
                charuco_corners,
                charuco_ids,
            )
        except Exception as exc:
            self.get_logger().error(f"[opencv] matchImagePoints exception: {exc}")
            self.publish_debug_image(msg.header, debug_image)
            return

        object_points = np.asarray(object_points, dtype=np.float64)
        image_points = np.asarray(image_points, dtype=np.float64)

        try:
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except Exception as exc:
            self.get_logger().error(f"[opencv] solvePnP exception: {exc}")
            self.publish_debug_image(msg.header, debug_image)
            return

        if not success:
            self.get_logger().warn("[pnp] solvePnP failed")
            self.publish_debug_image(msg.header, debug_image)
            return

        cv2.drawFrameAxes(
            debug_image,
            self.camera_matrix,
            self.dist_coeffs,
            rvec,
            tvec,
            self.square_length,
        )

        self.publish_debug_image(msg.header, debug_image)
        self.publish_tf(msg.header.stamp, rvec, tvec)

    def publish_debug_image(self, header, debug_image):
        try:
            debug_msg = self.bridge.cv2_to_imgmsg(debug_image, encoding="bgr8")
            debug_msg.header = header
            self.debug_image_pub.publish(debug_msg)
        except Exception as exc:
            self.get_logger().error(f"[debug] failed to publish debug image: {exc}")

    def publish_tf(self, stamp, rvec, tvec):
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        quat = self.rotation_matrix_to_quaternion(rotation_matrix)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = self.camera_frame
        tf_msg.child_frame_id = self.target_frame

        tf_msg.transform.translation.x = float(tvec[0][0])
        tf_msg.transform.translation.y = float(tvec[1][0])
        tf_msg.transform.translation.z = float(tvec[2][0])

        tf_msg.transform.rotation.x = float(quat[0])
        tf_msg.transform.rotation.y = float(quat[1])
        tf_msg.transform.rotation.z = float(quat[2])
        tf_msg.transform.rotation.w = float(quat[3])

        self.tf_broadcaster.sendTransform(tf_msg)

    @staticmethod
    def rotation_matrix_to_quaternion(R):
        q = np.empty(4, dtype=np.float64)
        trace = np.trace(R)

        if trace > 0.0:
            s = np.sqrt(trace + 1.0) * 2.0
            q[3] = 0.25 * s
            q[0] = (R[2, 1] - R[1, 2]) / s
            q[1] = (R[0, 2] - R[2, 0]) / s
            q[2] = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            q[3] = (R[2, 1] - R[1, 2]) / s
            q[0] = 0.25 * s
            q[1] = (R[0, 1] + R[1, 0]) / s
            q[2] = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            q[3] = (R[0, 2] - R[2, 0]) / s
            q[0] = (R[0, 1] + R[1, 0]) / s
            q[1] = 0.25 * s
            q[2] = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            q[3] = (R[1, 0] - R[0, 1]) / s
            q[0] = (R[0, 2] + R[2, 0]) / s
            q[1] = (R[1, 2] + R[2, 1]) / s
            q[2] = 0.25 * s

        return q / np.linalg.norm(q)


def main(args=None):
    rclpy.init(args=args)
    node = CharucoTFPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
