#!/usr/bin/env python3
"""
Line Tracer Node - 대각선 분할 기반
=====================================
수정사항:
  - 교차점 중복 카운팅 방지 (쿨다운 강화)
  - 전방 없을 때 정지 후 회전
  - 4방향 감지 상태 로그 (전방/후방/좌측/우측)
  - 헤딩 최대한 고정 (교차점에서 yaw 0으로 유지)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
from enum import Enum, auto
import json

# ── 파라미터 ──────────────────────────────────────────────────
SPEED_FWD   = 1.5    # 직진 속도 [m/s]
SPEED_STEER = 0.3    # 조향 속도 [rad/s]

USE_OTSU       = True   # True: Otsu 자동 임계값
LINE_THRESHOLD = 60     # 고정 임계값 (USE_OTSU=False일 때)
MIN_LINE_AREA  = 200    # 최소 선 면적
ERROR_DEADZONE = 40     # 조향 데드존 [px]

# 삼각형 ROI 임계값
FRONT_THRESHOLD = 0.03
SIDE_THRESHOLD  = 0.02
REAR_THRESHOLD  = 0.02

# 회전 파라미터
TURN_SPEED    = 0.8   # 회전 속도 [rad/s]
TURN_DURATION = 35    # 90도 회전 프레임 수

# 쿨다운
COOLDOWN_FRAMES      = 80   # 회전 후 쿨다운 (4초) - 중복 감지 방지
INTERSECTION_COOLDOWN = 60  # 교차점 후 쿨다운 (3초) - 중복 카운팅 방지

# 교차점 통과 직진 프레임
INTERSECTION_PASS_FRAMES = 25

VERTIPORT_AXIS = 'x'
GRID_SPACING   = 4.0
# ────────────────────────────────────────────────────────────────


class TracerState(Enum):
    IDLE         = auto()
    FOLLOW       = auto()
    INTERSECTION = auto()
    TURN         = auto()
    STOP         = auto()   # 전방 없을 때 정지
    LOST         = auto()


class LineTracerNode(Node):

    def __init__(self):
        super().__init__('line_tracer_node')

        self.bridge = CvBridge()
        self.active = False
        self.state = TracerState.IDLE

        # 격자 위치
        self.gx = 0
        self.gy = 0
        self.row = 0

        # 회전 상태
        self.turn_counter = 0
        self.turn_dir = 'right'
        self.cooldown = 0
        self.intersection_cooldown = 0

        # 교차점 통과 카운터
        self.intersection_counter = 0

        # 정지 카운터 (전방 없을 때 잠깐 대기)
        self.stop_counter = 0
        self.STOP_FRAMES = 10  # 0.5초 대기 후 회전 결정

        # 로그
        self.log_counter = 0

        # 이미지 처리 결과
        self.front_ratio = 0.0
        self.rear_ratio  = 0.0
        self.left_ratio  = 0.0
        self.right_ratio = 0.0
        self.front_has_line = False
        self.rear_has_line  = False
        self.left_has_line  = False
        self.right_has_line = False
        self.line_error    = 0
        self.line_detected = False
        self.frame_w = 640
        self.frame_h = 480

        # 구독
        self.image_sub = self.create_subscription(
            Image, '/camera_line/image_raw',
            self.image_callback, 10)
        self.activate_sub = self.create_subscription(
            String, '/line_tracer/activate',
            self.activate_callback, 10)

        # 퍼블리시
        self.cmd_pub      = self.create_publisher(Twist,  '/line_tracer/cmd_vel',  10)
        self.status_pub   = self.create_publisher(String, '/line_tracer/status',   10)
        self.grid_pos_pub = self.create_publisher(String, '/line_tracer/grid_pos', 10)

        self.state_timer = self.create_timer(0.05, self.state_machine)
        self.get_logger().info('Line Tracer Node 시작')

    def activate_callback(self, msg):
        self.active = msg.data.lower() == 'true'
        if self.active:
            self.state = TracerState.FOLLOW
            self.gx = 0
            self.gy = 0
            self.row = 0
            self.cooldown = 0
            self.intersection_cooldown = 0
        else:
            self.state = TracerState.IDLE
        self.get_logger().info(f'라인트레이서 활성화: {self.active}')

    def image_callback(self, msg):
        if not self.active:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.process_image(frame)

    def process_image(self, frame):
        h, w = frame.shape[:2]
        self.frame_w = w
        self.frame_h = h

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if USE_OTSU:
            _, binary = cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(
                gray, LINE_THRESHOLD, 255,
                cv2.THRESH_BINARY_INV)

        kernel = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # ── 대각선 마스크 ────────────────────────────────────────
        cx, cy = w // 2, h // 2
        center       = np.array([cx, cy])
        top_left     = np.array([0, 0])
        top_right    = np.array([w, 0])
        bottom_left  = np.array([0, h])
        bottom_right = np.array([w, h])

        mask_front = np.zeros((h, w), dtype=np.uint8)
        mask_rear  = np.zeros((h, w), dtype=np.uint8)
        mask_left  = np.zeros((h, w), dtype=np.uint8)
        mask_right = np.zeros((h, w), dtype=np.uint8)

        cv2.fillPoly(mask_front, [np.array([top_left,    top_right,    center])], 255)
        cv2.fillPoly(mask_rear,  [np.array([bottom_left, bottom_right, center])], 255)
        cv2.fillPoly(mask_left,  [np.array([top_left,    bottom_left,  center])], 255)
        cv2.fillPoly(mask_right, [np.array([top_right,   bottom_right, center])], 255)

        # ── 각 방향 선 비율 ──────────────────────────────────────
        front_roi = cv2.bitwise_and(binary, binary, mask=mask_front)
        rear_roi  = cv2.bitwise_and(binary, binary, mask=mask_rear)
        left_roi  = cv2.bitwise_and(binary, binary, mask=mask_left)
        right_roi = cv2.bitwise_and(binary, binary, mask=mask_right)

        self.front_ratio = np.sum(front_roi > 0) / max(np.sum(mask_front > 0), 1)
        self.rear_ratio  = np.sum(rear_roi  > 0) / max(np.sum(mask_rear  > 0), 1)
        self.left_ratio  = np.sum(left_roi  > 0) / max(np.sum(mask_left  > 0), 1)
        self.right_ratio = np.sum(right_roi > 0) / max(np.sum(mask_right > 0), 1)

        self.front_has_line = self.front_ratio > FRONT_THRESHOLD
        self.rear_has_line  = self.rear_ratio  > REAR_THRESHOLD
        self.left_has_line  = self.left_ratio  > SIDE_THRESHOLD
        self.right_has_line = self.right_ratio > SIDE_THRESHOLD

        # ── 조향용 무게중심 (후방) ───────────────────────────────
        M = cv2.moments(rear_roi)
        if M['m00'] > MIN_LINE_AREA:
            self.line_error = int(M['m10'] / M['m00']) - cx
            self.line_detected = True
        else:
            self.line_error = 0
            self.line_detected = False

    def state_machine(self):
        self.log_counter += 1

        if not self.active:
            return

        cmd = Twist()
        status = String()

        # 쿨다운 감소
        if self.cooldown > 0:
            self.cooldown -= 1
        if self.intersection_cooldown > 0:
            self.intersection_cooldown -= 1

        if self.state == TracerState.FOLLOW:
            self._follow(cmd, status)
        elif self.state == TracerState.STOP:
            self._stop_and_decide(cmd, status)
        elif self.state == TracerState.INTERSECTION:
            self._pass_intersection(cmd, status)
        elif self.state == TracerState.TURN:
            self._turn(cmd, status)
        elif self.state == TracerState.LOST:
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            status.data = 'LOST'
            if self.line_detected:
                self.state = TracerState.FOLLOW

        self.cmd_pub.publish(cmd)
        self.status_pub.publish(status)

        # 1초마다 상태 로그
        if self.log_counter % 20 == 0:
            self._publish_grid_pos()
            f = 'O' if self.front_has_line else 'X'
            r = 'O' if self.rear_has_line  else 'X'
            l = 'O' if self.left_has_line  else 'X'
            ri = 'O' if self.right_has_line else 'X'
            self.get_logger().info(
                f'[{self.state.name}] 격자=({self.gx},{self.gy}) | '
                f'전방={f} 후방={r} 좌측={l} 우측={ri} | '
                f'err={self.line_error} | '
                f'cd={self.cooldown} icd={self.intersection_cooldown}'
            )

    def _follow(self, cmd, status):
        # 쿨다운 중 → 직진 유지 (헤딩 고정)
        if self.cooldown > 0:
            cmd.linear.x = SPEED_FWD * 0.6
            cmd.angular.z = 0.0
            status.data = f'COOLDOWN|{self.cooldown}'
            return

        # ── 교차점 감지 (쿨다운 없을 때만) ─────────────────────
        if (self.intersection_cooldown == 0 and
                self.front_has_line and
                (self.left_has_line or self.right_has_line)):

            # 교차점 종류 판단
            if self.left_has_line and self.right_has_line:
                kind = '+자'
            elif self.left_has_line:
                kind = 'ㅓ자'
            else:
                kind = 'ㅏ자'

            self.get_logger().info(
                f'교차점({kind}) 감지! '
                f'전방=O 좌측={"O" if self.left_has_line else "X"} '
                f'우측={"O" if self.right_has_line else "X"} | '
                f'격자=({self.gx},{self.gy})'
            )
            self._update_grid_on_intersection()
            self.intersection_counter = 0
            self.intersection_cooldown = INTERSECTION_COOLDOWN
            self.state = TracerState.INTERSECTION
            return

        # ── 전방 없음 → 정지 후 판단 ────────────────────────────
        if not self.front_has_line and self.intersection_cooldown == 0:
            self.stop_counter = 0
            self.state = TracerState.STOP
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            status.data = 'STOPPING'
            return

        # ── 선 추종 ─────────────────────────────────────────────
        if self.line_detected:
            self._steer(cmd, status)
        else:
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            status.data = 'LINE_LOST'
            self.state = TracerState.LOST
            self.get_logger().warn('선을 잃어버렸습니다!')

    def _stop_and_decide(self, cmd, status):
        """전방 없을 때 잠깐 정지 후 막다른 곳 판단"""
        self.stop_counter += 1
        cmd.linear.x = 0.0
        cmd.angular.z = 0.0
        status.data = f'STOP|{self.stop_counter}/{self.STOP_FRAMES}'

        # 대기 중 전방 다시 감지되면 복귀
        if self.front_has_line:
            self.state = TracerState.FOLLOW
            return

        # 충분히 대기했으면 막다른 곳으로 판단
        if self.stop_counter >= self.STOP_FRAMES:
            f = 'O' if self.front_has_line else 'X'
            r = 'O' if self.rear_has_line  else 'X'
            l = 'O' if self.left_has_line  else 'X'
            ri = 'O' if self.right_has_line else 'X'
            self.get_logger().info(
                f'막다른 곳! 전방={f} 후방={r} 좌측={l} 우측={ri} | '
                f'격자=({self.gx},{self.gy})'
            )
            self._decide_turn()

    def _steer(self, cmd, status):
        """조향 - angular.z만 사용 (헤딩 최소 변경)"""
        if abs(self.line_error) < ERROR_DEADZONE:
            cmd.linear.x = SPEED_FWD
            cmd.angular.z = 0.0
            status.data = f'STRAIGHT|err={self.line_error}'
        else:
            cmd.linear.x = SPEED_FWD * 0.7
            # 조향 강도 줄임 (헤딩 최소 변경)
            cmd.angular.z = (
                -float(self.line_error) / (self.frame_w / 2) * SPEED_STEER
            )
            status.data = f'STEERING|err={self.line_error}'

    def _pass_intersection(self, cmd, status):
        """교차점 직진 통과 - 헤딩 고정"""
        self.intersection_counter += 1
        cmd.linear.x = SPEED_FWD
        cmd.angular.z = 0.0  # 헤딩 고정
        status.data = f'INTERSECTION|{self.intersection_counter}/{INTERSECTION_PASS_FRAMES}'

        if self.intersection_counter >= INTERSECTION_PASS_FRAMES:
            self.get_logger().info('교차점 통과 완료 → 선 추종 재개')
            self.cooldown = COOLDOWN_FRAMES
            self.state = TracerState.FOLLOW

    def _update_grid_on_intersection(self):
        if VERTIPORT_AXIS == 'x':
            self.gx += 1
        else:
            self.gy += 1

    def _decide_turn(self):
        self.row += 1

        if VERTIPORT_AXIS == 'x':
            self.gx = 0
            self.gy += 1
        else:
            self.gy = 0
            self.gx += 1

        self.turn_dir = 'right' if self.row % 2 == 1 else 'left'
        self.turn_counter = 0

        self.get_logger().info(
            f'막다른 곳 → 행={self.row}, {self.turn_dir}회전 | '
            f'새 격자=({self.gx},{self.gy})'
        )
        self.state = TracerState.TURN

    def _turn(self, cmd, status):
        """90도 회전"""
        self.turn_counter += 1
        status.data = f'TURNING|{self.turn_counter}/{TURN_DURATION}'

        cmd.linear.x = 0.0
        cmd.angular.z = -TURN_SPEED if self.turn_dir == 'right' else TURN_SPEED

        if self.turn_counter >= TURN_DURATION:
            self.get_logger().info('회전 완료 → 선 추종 재개')
            self.cooldown = COOLDOWN_FRAMES
            self.intersection_cooldown = INTERSECTION_COOLDOWN
            self.state = TracerState.FOLLOW

    def _publish_grid_pos(self):
        msg = String()
        msg.data = json.dumps({
            'gx':   self.gx,
            'gy':   self.gy,
            'wx':   self.gx * GRID_SPACING,
            'wy':   self.gy * GRID_SPACING,
            'row':  self.row,
            'state': self.state.name
        })
        self.grid_pos_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LineTracerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
