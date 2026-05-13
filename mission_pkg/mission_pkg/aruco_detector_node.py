#!/usr/bin/env python3
"""
ArUco Detector Node
===================
/camera_aruco/image_raw 토픽에서 ArUco 마커를 인식하고
마커 ID와 드론 기준 위치를 퍼블리시합니다.

퍼블리시:
  /detected_markers  (std_msgs/String) : JSON 형태로 마커 정보 전달
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import cv2.aruco as aruco
import numpy as np
import json


# ── 카메라 내부 파라미터 (시뮬레이션 기준, 실기체는 캘리브레이션 필요) ──
# FOV 60도, 640x480 기준
FX = 554.0
FY = 554.0
CX = 320.0
CY = 240.0
CAMERA_MATRIX = np.array([[FX, 0, CX],
                           [0, FY, CY],
                           [0,  0,  1]], dtype=np.float64)
DIST_COEFFS = np.zeros((5, 1))  # 시뮬레이션에서는 왜곡 없음

ARUCO_SIZE = 0.5  # 마커 실제 크기 [m]
DRONE_HEIGHT = 2.0  # 목표 고도 [m]


class ArucoDetectorNode(Node):

    def __init__(self):
        super().__init__('aruco_detector_node')

        # ArUco 딕셔너리 (4x4 250개)
        self.aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_250)
        self.aruco_params = aruco.DetectorParameters()
        self.detector = aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

        self.bridge = CvBridge()

        # 인식된 마커 누적 저장 {id: (x, y) 드론 로컬 좌표}
        self.detected_markers = {}

        # 구독
        self.image_sub = self.create_subscription(
            Image,
            '/camera_aruco/image_raw',
            self.image_callback,
            10
        )

        # 퍼블리시
        self.marker_pub = self.create_publisher(String, '/detected_markers', 10)

        self.get_logger().info('ArUco Detector Node 시작')

    def image_callback(self, msg):
        # ROS Image → OpenCV
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ArUco 탐지
        corners, ids, _ = self.detector.detectMarkers(gray)

        if ids is not None:
            for i, marker_id in enumerate(ids.flatten()):
                # PnP로 마커 위치 추정
                obj_points = np.array([
                    [-ARUCO_SIZE/2,  ARUCO_SIZE/2, 0],
                    [ ARUCO_SIZE/2,  ARUCO_SIZE/2, 0],
                    [ ARUCO_SIZE/2, -ARUCO_SIZE/2, 0],
                    [-ARUCO_SIZE/2, -ARUCO_SIZE/2, 0]
                ], dtype=np.float32)
                _, rvec, tvec = cv2.solvePnP(
                    obj_points, corners[i].astype(np.float32),
                    CAMERA_MATRIX, DIST_COEFFS
                )
                tvec = tvec.reshape(1, 1, 3)
                # tvec: 카메라 기준 마커 위치 [x, y, z]
                # 하방 카메라이므로 z = 고도, x/y = 수평 오프셋
                tx, ty, tz = tvec[0][0]

                # 마커 ID 저장 (중복 인식 방지 - 처음 인식 위치 우선)
                if marker_id not in self.detected_markers:
                    self.detected_markers[marker_id] = {
                        'id': int(marker_id),
                        'cam_x': float(tx),   # 카메라 기준 x 오프셋
                        'cam_y': float(ty),   # 카메라 기준 y 오프셋
                        'dist': float(tz)     # 카메라 ~ 마커 거리
                    }
                    self.get_logger().info(
                        f'새 마커 발견! ID={marker_id}, '
                        f'오프셋=({tx:.2f}, {ty:.2f}), 거리={tz:.2f}m'
                    )

            # 퍼블리시
            out = String()
            out.data = json.dumps({
                'detected': list(self.detected_markers.values()),
                'total': len(self.detected_markers)
            })
            self.marker_pub.publish(out)

    def get_all_markers(self):
        """현재까지 인식된 모든 마커 반환"""
        return self.detected_markers


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
