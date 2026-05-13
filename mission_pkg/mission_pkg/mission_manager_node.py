#!/usr/bin/env python3
"""
Mission Manager Node
====================
Phase 1: 라인트레이싱으로 구역 전체 탐색 + 마커 수집
         → 마커 위치를 격자 인덱스(gx, gy)로 저장 (GPS 불필요)
Phase 2: 수집된 마커를 최단경로(ID 오름차순/내림차순)로 방문
Phase 3: 버티포트로 귀환 + 자동착륙
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
    VehicleLandDetected,
)
import json
import math
from enum import Enum, auto


# ── 임무 파라미터 ──────────────────────────────────────────────
TAKEOFF_HEIGHT  = -2.0   # PX4 NED: 위가 음수 [m]
HOVER_TIME      = 3.0    # 마커 위 호버링 시간 [s]
ARRIVAL_RADIUS  = 0.5    # 도착 판정 반경 [m]
VERTIPORT_PX4_X = 0.0    # 버티포트 PX4 좌표 (드론 스폰 = 원점)
VERTIPORT_PX4_Y = 0.0
GRID_SPACING    = 4.0    # 격자 간격 [m]
VERTIPORT_AXIS  = 'x'    # 'x' or 'y'
VERTIPORT_MARKER_ID = 23  # 버티포트 ArUco 마커 ID
# ────────────────────────────────────────────────────────────────


def grid_to_px4(gx, gy):
    """
    격자 인덱스 → PX4 NED 좌표 변환
    드론 스폰 위치가 원점이므로:
    Case x: PX4_Y 방향으로 주행 → vy = msg.linear.x
    """
    if VERTIPORT_AXIS == 'x':
        px4_x = gy * GRID_SPACING
        px4_y = (gx + 1) * GRID_SPACING  # 버티포트 오프셋 +1
    else:
        px4_x = (gy + 1) * GRID_SPACING
        px4_y = gx * GRID_SPACING
    return px4_x, px4_y


class MissionPhase(Enum):
    IDLE    = auto()
    TAKEOFF = auto()
    PHASE1  = auto()
    PHASE2  = auto()
    RETURN  = auto()
    LAND    = auto()


class MissionManagerNode(Node):

    def __init__(self):
        super().__init__('mission_manager_node')

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # ── 상태 변수 ──
        self.phase = MissionPhase.IDLE
        self.position = [0.0, 0.0, 0.0]
        self.heading = 0.0
        self.vehicle_status = None
        self.land_detected = False
        self.offboard_counter = 0
        self.hover_counter = 0
        self.detected_markers = {}  # {id: {id, gx, gy, px4_x, px4_y}}
        self.vertiport_position = None
        self.visit_order = []
        self.visit_index = 0
        self.setpoint = [0.0, 0.0, TAKEOFF_HEIGHT]

        # velocity 제어용 (Phase1)
        self.vx = 0.0
        self.vy = 0.0
        self.target_yaw = 0.0
        self.initial_heading_set = False
        self.use_velocity = False

        # 현재 격자 위치 (라인트레이서에서 수신)
        self.current_gx = 0
        self.current_gy = 0

        # 로그 카운터
        self.log_counter = 0

        # ── 구독 ──
        self.local_pos_sub = self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position_v1',
            self.local_pos_callback, px4_qos)
        self.status_sub = self.create_subscription(
            VehicleStatus,
            '/fmu/out/vehicle_status_v4',
            self.status_callback, px4_qos)
        self.land_sub = self.create_subscription(
            VehicleLandDetected,
            '/fmu/out/vehicle_land_detected',
            self.land_callback, px4_qos)
        self.marker_sub = self.create_subscription(
            String, '/detected_markers',
            self.marker_callback, 10)
        self.cmd_vel_sub = self.create_subscription(
            Twist, '/line_tracer/cmd_vel',
            self.cmd_vel_callback, 10)
        self.line_status_sub = self.create_subscription(
            String, '/line_tracer/status',
            self.line_status_callback, 10)
        # 격자 위치 수신 (라인트레이서에서)
        self.grid_pos_sub = self.create_subscription(
            String, '/line_tracer/grid_pos',
            self.grid_pos_callback, 10)

        # ── 퍼블리시 ──
        self.offboard_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', px4_qos)
        self.setpoint_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', px4_qos)
        self.command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', px4_qos)
        self.line_activate_pub = self.create_publisher(
            String, '/line_tracer/activate', 10)

        self.timer = self.create_timer(0.05, self.timer_callback)
        self.get_logger().info('Mission Manager Node 시작')

    # ── 콜백 ────────────────────────────────────────────────────

    def local_pos_callback(self, msg):
        self.position = [msg.x, msg.y, msg.z]
        self.heading = msg.heading
        # 초기 헤딩 저장
        if not self.initial_heading_set and msg.heading != 0.0:
            self.target_yaw = msg.heading
            self.initial_heading_set = True
            self.get_logger().info(f'초기 헤딩 저장: {math.degrees(msg.heading):.1f}도')
        if self.log_counter % 20 == 0:
            self.get_logger().info(
                f'위치: x={msg.x:.2f}, y={msg.y:.2f}, z={msg.z:.2f} | '
                f'격자=({self.current_gx},{self.current_gy}) | '
                f'phase={self.phase.name}'
            )

    def status_callback(self, msg):
        self.vehicle_status = msg

    def land_callback(self, msg):
        self.land_detected = msg.landed

    def grid_pos_callback(self, msg):
        """라인트레이서에서 현재 격자 위치 수신"""
        data = json.loads(msg.data)
        self.current_gx = data['gx']
        self.current_gy = data['gy']

    def marker_callback(self, msg):
        data = json.loads(msg.data)
        for m in data['detected']:
            mid = m['id']
        
            # 버티포트 마커 처리
            if mid == VERTIPORT_MARKER_ID:
                if self.vertiport_position is None:
                    self.vertiport_position = [self.position[0], self.position[1]]
                    self.get_logger().info(
                        f'버티포트 위치 저장! PX4=({self.position[0]:.2f},{self.position[1]:.2f})'
                    )
                return  # 버티포트는 탐색 마커에 저장 안 함
        
            # Phase1일 때만 탐색 마커 저장
        if self.phase != MissionPhase.PHASE1:
            return
            
        if mid not in self.detected_markers:
            px4_x, px4_y = grid_to_px4(self.current_gx, self.current_gy)
            self.detected_markers[mid] = {
                'id':    mid,
                'gx':    self.current_gx,
                'gy':    self.current_gy,
                'px4_x': px4_x,
                'px4_y': px4_y,
            }
            self.get_logger().info(
                f'[Phase1] 마커 발견! ID={mid} | '
                f'격자=({self.current_gx},{self.current_gy}) | '
                f'PX4=({px4_x:.1f},{px4_y:.1f}) | '
                f'총 {len(self.detected_markers)}개'
            )
    def cmd_vel_callback(self, msg):
        """라인트레이서 속도 명령 → PX4 velocity setpoint 변환"""
        if self.phase == MissionPhase.PHASE1:
            self.vx = 0.0
            self.vy = msg.linear.x   # 라인트레이서 전진 → PX4 Y축
            self.target_yaw += msg.angular.z * 0.05  # yaw 누적
            self.use_velocity = True

    def line_status_callback(self, msg):
        if self.phase == MissionPhase.PHASE1:
            status = msg.data.split('|')[0]
            if status in ('DEAD_END', 'TURNING', 'INTERSECTION', 'LOST'):
                self.get_logger().info(f'[라인트레이서] {msg.data}')

    # ── 메인 타이머 ─────────────────────────────────────────────

    def timer_callback(self):
        self.log_counter += 1
        self.publish_offboard_control_mode()
        self.offboard_counter += 1

        if self.offboard_counter == 10:
            self.setpoint = [self.position[0], self.position[1], self.position[2]]
            self.engage_offboard_mode()
            self.arm()
            self.phase = MissionPhase.TAKEOFF
            self.get_logger().info('이륙 시작!')

        self.run_mission()
        self.publish_setpoint()

    def run_mission(self):

        if self.phase == MissionPhase.TAKEOFF:
            self.use_velocity = False
            self.setpoint = [VERTIPORT_PX4_X, VERTIPORT_PX4_Y, TAKEOFF_HEIGHT]
            if abs(self.position[2] - TAKEOFF_HEIGHT) < 0.3:
                self.get_logger().info('이륙 완료 → Phase1 라인트레이싱 시작!')
                self.phase = MissionPhase.PHASE1
                self.activate_line_tracer(True)
                self.use_velocity = True

        elif self.phase == MissionPhase.PHASE1:
            # 라인트레이서가 cmd_vel로 제어
            # Phase2 전환은 외부에서 수동 또는 탐색 완료 조건으로
            pass

        elif self.phase == MissionPhase.PHASE2:
            self.use_velocity = False
            if self.visit_index >= len(self.visit_order):
                self.get_logger().info('모든 마커 방문 완료 → 귀환')
                self.phase = MissionPhase.RETURN
                return

            target = self.visit_order[self.visit_index]
            tx = target['px4_x']
            ty = target['px4_y']
            self.setpoint = [tx, ty, TAKEOFF_HEIGHT]

            if self.is_at_setpoint():
                self.hover_counter += 1
                if self.hover_counter >= int(HOVER_TIME / 0.05):
                    self.get_logger().info(
                        f'마커 ID={target["id"]} 방문 완료 '
                        f'(격자: {target["gx"]},{target["gy"]})'
                    )
                    self.visit_index += 1
                    self.hover_counter = 0

        elif self.phase == MissionPhase.RETURN:
            self.use_velocity = False
            self.setpoint = [VERTIPORT_PX4_X, VERTIPORT_PX4_Y, TAKEOFF_HEIGHT]
            if self.is_at_setpoint():
                self.get_logger().info('귀환 완료 → 착륙')
                self.phase = MissionPhase.LAND
                self.land()

        elif self.phase == MissionPhase.LAND:
            if self.land_detected:
                self.get_logger().info('착륙 완료! 임무 종료 🎉')
                self.disarm()

    # ── 경로 계획 ────────────────────────────────────────────────

    def plan_visit_order(self):
        """
        마커 ID 오름차순 vs 내림차순 중 총 이동거리 짧은 쪽 선택
        격자 좌표 기반으로 거리 계산 → 정확도 높음
        """
        markers = list(self.detected_markers.values())
        if not markers:
            self.get_logger().warn('발견된 마커 없음! 귀환합니다.')
            self.phase = MissionPhase.RETURN
            return

        asc  = sorted(markers, key=lambda m: m['id'])
        desc = sorted(markers, key=lambda m: m['id'], reverse=True)

        dist_asc  = self.calc_total_dist(asc)
        dist_desc = self.calc_total_dist(desc)

        if dist_asc <= dist_desc:
            self.visit_order = asc
            self.get_logger().info(
                f'방문 순서 (오름차순 {dist_asc:.1f}m): '
                f'{[m["id"] for m in asc]}'
            )
        else:
            self.visit_order = desc
            self.get_logger().info(
                f'방문 순서 (내림차순 {dist_desc:.1f}m): '
                f'{[m["id"] for m in desc]}'
            )

        self.visit_index = 0
        self.phase = MissionPhase.PHASE2
        self.activate_line_tracer(False)

    def calc_total_dist(self, order):
        """격자 좌표 기반 총 이동거리 계산"""
        total = 0.0
        prev = (self.position[0], self.position[1])
        for m in order:
            curr = (m['px4_x'], m['px4_y'])
            total += math.dist(prev, curr)
            prev = curr
        # 귀환 거리 포함
        total += math.dist(prev, (VERTIPORT_PX4_X, VERTIPORT_PX4_Y))
        return total

    # ── PX4 명령 헬퍼 ────────────────────────────────────────────

    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.position     = not self.use_velocity
        msg.velocity     = self.use_velocity
        msg.acceleration = False
        msg.attitude     = False
        msg.body_rate    = False
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        self.offboard_pub.publish(msg)

    def publish_setpoint(self):
        msg = TrajectorySetpoint()
        if self.use_velocity:
            msg.position = [float('nan'), float('nan'), TAKEOFF_HEIGHT]
            speed = self.vy
            vx_world = speed * math.sin(self.target_yaw)
            vy_world = speed * math.cos(self.target_yaw)
            msg.velocity = [float(vx_world), float(vy_world), 0.0]
            msg.yaw = self.target_yaw
        else:
            msg.position = [float(self.setpoint[0]),
                            float(self.setpoint[1]),
                            float(self.setpoint[2])]
            msg.velocity = [float('nan'), float('nan'), float('nan')]
            msg.yaw = self.target_yaw
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        self.setpoint_pub.publish(msg)

    def engage_offboard_mode(self):
        self._send_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

    def arm(self):
        self._send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)

    def disarm(self):
        self._send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0)

    def land(self):
        self._send_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)

    def _send_command(self, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = param1
        msg.param2 = param2
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        self.command_pub.publish(msg)

    def activate_line_tracer(self, active: bool):
        msg = String()
        msg.data = str(active)
        self.line_activate_pub.publish(msg)

    def is_at_setpoint(self, radius=ARRIVAL_RADIUS):
        dx = self.position[0] - self.setpoint[0]
        dy = self.position[1] - self.setpoint[1]
        dz = self.position[2] - self.setpoint[2]
        return math.sqrt(dx**2 + dy**2 + dz**2) < radius


def main(args=None):
    rclpy.init(args=args)
    node = MissionManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
