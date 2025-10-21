# -*- coding: utf-8 -*-
"""
route_recorder:
- 현재 월드에서 첫 번째 차량(또는 에고)을 따라가며 위치/헤딩을 샘플링
- { "points": [[x,y,yaw_deg], ...] } JSON 저장
- 이후 checkpoints로 요약하여 네비게이터 입력으로 활용 가능
"""
import argparse, json, time, os

try:
    import carla  # type: ignore
except Exception:
    carla = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default=None)
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--out", default="routes/town04_highway.json")
    ap.add_argument("--fixed_delta", type=float, default=0.05)
    args = ap.parse_args()

    if carla is None:
        print("CARLA not installed")
        return

    client = carla.Client(args.host, args.port); client.set_timeout(5.0)
    world = client.get_world()
    if args.town:
        if world.get_map().name.split('/')[-1] != args.town:
            world = client.load_world(args.town)

    # sync on
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = float(args.fixed_delta)
    world.apply_settings(s)

    actors = world.get_actors().filter("vehicle.*")
    if not actors:
        print("No vehicle to follow; please spawn or drive manually, then rerun.")
        # sync off
        try:
            s = world.get_settings(); s.synchronous_mode = False; world.apply_settings(s)
        except Exception:
            pass
        return

    ego = actors[0]
    world.tick()

    t_end = time.time() + float(args.seconds)
    pts = []
    print("[recorder] recording ...")
    try:
        while time.time() < t_end:
            tf = ego.get_transform()
            pts.append([float(tf.location.x), float(tf.location.y), float(tf.rotation.yaw)])
            world.tick()
    finally:
        # sync off
        try:
            s = world.get_settings(); s.synchronous_mode = False; world.apply_settings(s)
        except Exception:
            pass

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"points": pts}, f, indent=2)
    print(f"[recorder] saved {len(pts)} points -> {args.out}")


if __name__ == "__main__":
    main()
