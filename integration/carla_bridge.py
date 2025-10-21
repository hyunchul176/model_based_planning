from __future__ import annotations
import math
from dataclasses import dataclass
try:
    import carla  # type: ignore
except Exception:
    carla = None

from core.types import EgoState
from integration.spawn_utils import resolve_spawn

@dataclass
class BridgeConfig:
    host: str = "127.0.0.1"
    port: int = 2000
    town: str | None = None
    tm_port: int = 8000
    spawn_spec: str | None = None
    fixed_delta: float = 0.05

class CarlaBridge:
    def __init__(self, cfg: BridgeConfig):
        self.cfg = cfg
        self.client = None
        self.world = None
        self.map = None
        self.ego = None
        self.spectator = None

    def connect(self):
        if carla is None: raise ImportError("CARLA not installed")
        self.client = carla.Client(self.cfg.host, self.cfg.port)
        self.client.set_timeout(5.0)
        self.world = self.client.get_world()
        if self.cfg.town:
            if self.world.get_map().name.split('/')[-1] != self.cfg.town:
                self.world = self.client.load_world(self.cfg.town)
        self.map = self.world.get_map()
        self.spectator = self.world.get_spectator()
        settings = self.world.get_settings()
        # settings.synchronous_mode = True
        # settings.fixed_delta_seconds = self.cfg.fixed_delta
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.cfg.fixed_delta  # e.g., 0.05 → 20Hz
        # (권장) 서브스텝 안정화: fixed_delta를 여러 substep으로 쪼갤 수 있게 허용
        settings.max_substeps = 10
        settings.max_substep_delta_time = 0.01
        self.world.apply_settings(settings)

    def ensure_ego(self):
        actors = self.world.get_actors().filter("vehicle.*")
        if actors:
            self.ego = actors[0]
            return
        bp = self.world.get_blueprint_library().filter("vehicle.*model3")[0]
        spawn_tf = None
        if self.cfg.spawn_spec:
            try:
                tf = resolve_spawn(self.world, self.cfg.spawn_spec)
                spawn_tf = tf
            except Exception:
                spawn_tf = None
        if spawn_tf is None:
            spawn_tf = self.map.get_spawn_points()[0]
        self.ego = self.world.try_spawn_actor(bp, spawn_tf)
        if self.ego is None:
            raise RuntimeError("Failed to spawn ego")

    def get_state(self) -> EgoState:
        tf = self.ego.get_transform()
        vel = self.ego.get_velocity()
        v = (vel.x**2 + vel.y**2 + vel.z**2)**0.5
        yaw = math.radians(tf.rotation.yaw)
        return EgoState(tf.location.x, tf.location.y, yaw, v)

    
    def apply_control(self, steer, throttle, brake):
        # 제어만 적용. tick은 메인 루프에서 1회만 호출
        self.ego.apply_control(
            carla.VehicleControl(
                steer=float(steer),
                throttle=float(throttle),
                brake=float(brake),
            )
        )

    def tick(self):
        self.world.tick()

    def set_spectator_follow(self, enabled=True):
        self._follow = enabled

    def update_spectator_follow(self):
        if not getattr(self, "_follow", False): return
        tf = self.ego.get_transform()
        yaw = tf.rotation.yaw
        tx = tf.location.x - 8.0 * math.cos(math.radians(yaw))
        ty = tf.location.y - 8.0 * math.sin(math.radians(yaw))
        loc = carla.Location(tx, ty, tf.location.z + 4.0)
        rot = carla.Rotation(pitch=-15.0, yaw=yaw)
        self.spectator.set_transform(carla.Transform(loc, rot))

    def teardown(self):
        try:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)
        except Exception:
            pass