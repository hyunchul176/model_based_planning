# -*- coding: utf-8 -*-
import argparse
try:
    import carla  # type: ignore
except Exception:
    carla = None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default=None)
    args = ap.parse_args()

    if carla is None: 
        print("CARLA not installed")
        return
    client = carla.Client(args.host, args.port); client.set_timeout(5.0)
    world = client.get_world()
    if args.town:
        if world.get_map().name.split('/')[-1] != args.town:
            world = client.load_world(args.town)
    m = world.get_map()
    spawns = m.get_spawn_points()
    for i, tf in enumerate(spawns):
        print(f"idx:{i}  x={tf.location.x:.2f} y={tf.location.y:.2f} yaw={tf.rotation.yaw:.1f}")

if __name__ == "__main__":
    main()
