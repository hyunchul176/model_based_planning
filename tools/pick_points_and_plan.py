# save_as: pick_points_and_plan.py
import carla, time

HOST, PORT = "127.0.0.1", 2000  # 필요시 포트 조정

def snap_to_driving_waypoint(world, location):
    m = world.get_map()
    wp = m.get_waypoint(
        location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )
    return wp.transform.location, wp  # 스냅된 좌표와 웨이포인트 반환

def wait_and_capture(world, label):
    input(f"\n[{label}] 원하는 지점으로 스펙테이터 카메라를 옮긴 뒤 Enter를 누르세요...")
    loc = world.get_spectator().get_transform().location
    snapped_loc, wp = snap_to_driving_waypoint(world, loc)
    print(f"{label} (spectator): x={loc.x:.2f}, y={loc.y:.2f}, z={loc.z:.2f}")
    print(f"{label} (snapped to road): x={snapped_loc.x:.2f}, y={snapped_loc.y:.2f}, z={snapped_loc.z:.2f}, "
          f"road_id={wp.road_id}, section_id={wp.section_id}, lane_id={wp.lane_id}")
    # 화면에 표식 찍기
    world.debug.draw_string(snapped_loc, f"{label}", life_time=10.0, color=carla.Color(0,255,0))
    return snapped_loc

def main():
    client = carla.Client(HOST, PORT)
    client.set_timeout(5.0)
    world = client.get_world()

    # 시작/종점 찍기
    start = wait_and_capture(world, "START")
    end   = wait_and_capture(world, "END")

    # 글로벌 루트 생성
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO

    dao = GlobalRoutePlannerDAO(world.get_map(), sampling_resolution=2.0)  # 해상도 0.5~3.0 정도 조절 가능
    grp = GlobalRoutePlanner(dao)
    grp.setup()

    route = grp.trace_route(start, end)  # [(waypoint, RoadOption), ...]

    print(f"\nRoute length (segments): {len(route)}")
    # 경로를 월드에 시각화
    for i in range(len(route) - 1):
        a = route[i][0].transform.location
        b = route[i+1][0].transform.location
        world.debug.draw_line(a, b, thickness=0.2, life_time=15.0, color=carla.Color(0, 150, 255))
    print("경로가 화면에 파란 라인으로 그려졌습니다 (15초 간 표시).")

if __name__ == "__main__":
    main()
