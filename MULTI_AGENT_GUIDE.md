# Multi-Agent Model-Based Control Guide

## Overview

The `main_agent.py` now supports running multiple autonomous vehicles, all controlled by the same model-based planning, behavior, and control algorithms.

## New Features

### 1. Autonomous Vehicle Class
- **File**: `integration/autonomous_vehicle.py`
- Encapsulates planning + behavior + control for a single vehicle
- Can be used for both ego vehicle and surrounding vehicles
- Each vehicle runs the full stack:
  - Frenet frame projection
  - Lattice trajectory planning
  - IDM + MOBIL behavior planning
  - Stanley + PID control

### 2. Multi-Vehicle Support in main_agent.py
- Ego vehicle + N surrounding vehicles
- All vehicles use the same model-based algorithms
- Single synchronous loop: plan all → control all → tick once
- Vehicles interact with each other (collision avoidance, following, lane changes)

## Usage

### Basic Usage (Ego Only)
```bash
# Run with ego vehicle only (default behavior)
python -m integration.main_agent --town Town04 --seconds 60
```

### Multi-Vehicle Mode
```bash
# Run with ego + 3 surrounding vehicles
python -m integration.main_agent --town Town04 --seconds 60 --num_surrounding 3

# Run with ego + 6 surrounding vehicles
python -m integration.main_agent --town Town04 --seconds 60 --num_surrounding 6

# Maximum supported: 10 surrounding vehicles (limited by spawn configurations)
python -m integration.main_agent --town Town04 --seconds 60 --num_surrounding 10
```

### With Other Options
```bash
# Aggressive driving style with 5 surrounding vehicles
python -m integration.main_agent \
    --town Town04 \
    --seconds 120 \
    --num_surrounding 5 \
    --driving_style aggressive \
    --spectator_follow \
    --log_every 2.0

# Conservative driving with debug visualization
python -m integration.main_agent \
    --town Town04 \
    --num_surrounding 3 \
    --driving_style conservative \
    --draw_debug_lines
```

## CLI Arguments

### New Arguments
- `--num_surrounding N`: Number of surrounding vehicles to spawn with model-based control (default: 0)
  - Range: 0-10
  - Each vehicle runs the full planning/behavior/control stack

### Existing Arguments
- `--town`: CARLA map (e.g., Town04, Town05)
- `--seconds`: Simulation duration (-1 for infinite)
- `--driving_style`: conservative/normal/aggressive
- `--spectator_follow`: Camera follows ego vehicle
- `--spawn`: Ego spawn location ("idx:12" or "xy:x,y")
- `--log_every`: Logging interval in seconds
- `--draw_debug_lines`: Draw trajectory debug lines
- `--draw_lattice_debug`: Draw lattice candidates

## Architecture

### Before (Single Vehicle)
```
main_agent.py
    ├─ Ego Vehicle
    │   ├─ Planning
    │   ├─ Behavior
    │   └─ Control
    └─ Other vehicles (uncontrolled or Traffic Manager)
```

### After (Multi-Vehicle)
```
main_agent.py
    ├─ Ego Vehicle (AutonomousVehicle)
    │   ├─ Planning (Lattice)
    │   ├─ Behavior (IDM + MOBIL)
    │   └─ Control (Stanley + PID)
    │
    ├─ Surrounding Vehicle 1 (AutonomousVehicle)
    │   ├─ Planning (Lattice)
    │   ├─ Behavior (IDM + MOBIL)
    │   └─ Control (Stanley + PID)
    │
    ├─ Surrounding Vehicle 2 (AutonomousVehicle)
    │   └─ ... (same stack)
    │
    └─ ... (up to N surrounding vehicles)
```

### Control Loop (20Hz)

```python
for each_timestep:
    # Get all vehicle actors (for collision detection)
    all_vehicles = get_all_vehicle_actors()

    # Plan and control each autonomous vehicle
    for vehicle in [ego, surround_1, surround_2, ...]:
        # 1. Build reference centerline
        # 2. Project to Frenet frame
        # 3. Gather other vehicles
        # 4. Behavior planning (lane selection)
        # 5. Lattice planning (trajectory sampling)
        # 6. Control (steering, throttle, brake)
        result = vehicle.plan_and_control(all_vehicles)
        vehicle.apply_control(result['steer'], result['throttle'], result['brake'])

    # Single world tick (synchronous mode)
    world.tick()
```

## Spawn Configurations

Surrounding vehicles are spawned around the ego vehicle:

| Vehicle | Lane Delta | Distance Offset | Description |
|---------|------------|-----------------|-------------|
| 1 | 0 | +40m | Same lane, ahead |
| 2 | +1 | +50m | Left lane, ahead |
| 3 | -1 | +50m | Right lane, ahead |
| 4 | 0 | -30m | Same lane, behind |
| 5 | +1 | -40m | Left lane, behind |
| 6 | -1 | -40m | Right lane, behind |
| 7 | 0 | +80m | Same lane, far ahead |
| 8 | +1 | +90m | Left lane, far ahead |
| 9 | -1 | +90m | Right lane, far ahead |
| 10 | 0 | -60m | Same lane, far behind |

- **Lane Delta**: +1 = left, -1 = right, 0 = same lane
- **Distance Offset**: Positive = ahead, negative = behind

## Vehicle Interaction

All vehicles can:
- **Detect each other** in Frenet frame (±120m radius)
- **Avoid collisions** through lattice trajectory filtering
- **Follow leaders** using IDM car-following model
- **Change lanes** using MOBIL lane change decision
- **React to each other's behavior** in real-time

### Example Scenarios

**Scenario 1: Overtaking**
- Vehicle 1 (ahead, same lane) drives slowly
- Ego detects slow leader
- MOBIL evaluates left lane change
- Ego overtakes if safe

**Scenario 2: Merging**
- Vehicle 2 (left lane) wants to merge right
- Checks gap with ego vehicle
- Performs lane change if incentive > threshold and safe

**Scenario 3: Following**
- Vehicle 1 (ahead) brakes
- Ego detects reduced gap
- IDM computes braking acceleration
- Ego maintains safe following distance

## Performance

### Computational Load
- **Single vehicle**: ~20-30 FPS (depending on hardware)
- **+ 3 vehicles**: ~15-25 FPS
- **+ 6 vehicles**: ~10-20 FPS
- **+ 10 vehicles**: ~8-15 FPS

Each vehicle runs:
- Lattice sampling: 56 candidates (8 longitudinal × 7 lateral)
- Constraint filtering
- Collision checking against all other vehicles
- Cost evaluation
- Control computation

### Optimization Tips

1. **Reduce lattice samples**:
   - Edit `autonomous_vehicle.py:166`
   - Change `Ns=8, Nd=7` to `Ns=6, Nd=5` (30 candidates instead of 56)

2. **Reduce planning horizon**:
   - Edit `autonomous_vehicle.py:163`
   - Change `T=3.0` to `T=2.0`

3. **Increase time step** (less frequent updates):
   - Edit `carla_bridge.py:44`
   - Change `fixed_delta_seconds = 0.05` to `0.1` (10Hz instead of 20Hz)

## Logging

### Example Output
```
[spawn] Vehicle 1/3 spawned at lane_delta=0, offset=40.0m
[spawn] Vehicle 2/3 spawned at lane_delta=1, offset=50.0m
[spawn] Vehicle 3/3 spawned at lane_delta=-1, offset=50.0m
[spawn] Successfully spawned 3/3 surrounding vehicles
[main_agent] Running with 4 autonomous vehicles (1 ego + 3 surrounding)

[agent:normal] loop=20 total_vehicles=4 ego_v=12.34 ego_mode=lattice ego_lane=1 ego_empty_cnt=0
[agent:normal] loop=40 total_vehicles=4 ego_v=15.67 ego_mode=lattice ego_lane=2 ego_empty_cnt=0
[agent:normal] loop=60 total_vehicles=4 ego_v=18.23 ego_mode=lattice ego_lane=1 ego_empty_cnt=0
```

### Log Fields
- `loop`: Loop iteration count
- `total_vehicles`: Total autonomous vehicles (ego + surrounding)
- `ego_v`: Ego vehicle velocity (m/s)
- `ego_mode`: Planning mode (lattice / straight-fallback)
- `ego_lane`: Current lane index (0=right, 1=center, 2=left)
- `ego_empty_cnt`: Number of times lattice planner failed (should be 0)

## Troubleshooting

### Issue: Vehicles spawn but don't move
**Cause**: CARLA synchronous mode not properly set
**Solution**: Check `carla_bridge.py` line 43-44, ensure `synchronous_mode = True`

### Issue: Vehicles collide immediately after spawn
**Cause**: Spawn positions too close or overlapping
**Solution**:
- Spawn fewer vehicles
- Increase spawn distance offsets in `_spawn_surrounding_vehicles()`

### Issue: Low FPS / Simulation too slow
**Cause**: Too many vehicles running expensive planning
**Solution**:
- Reduce `--num_surrounding` count
- Apply optimization tips (see Performance section)
- Use faster hardware (GPU recommended)

### Issue: Vehicles get stuck or oscillate
**Cause**: Lattice planner failing or conflicting with other vehicles
**Solution**:
- Check `ego_empty_cnt` in logs (should be 0)
- Increase `proximity_threshold` in `autonomous_vehicle.py:173`
- Reduce vehicle density

## Examples

### Example 1: Highway Scenario
```bash
# Multiple vehicles on highway with aggressive driving
python -m integration.main_agent \
    --town Town04 \
    --spawn "idx:50" \
    --num_surrounding 8 \
    --driving_style aggressive \
    --seconds 120 \
    --spectator_follow
```

### Example 2: Urban Scenario
```bash
# Conservative driving in urban environment
python -m integration.main_agent \
    --town Town05 \
    --num_surrounding 4 \
    --driving_style conservative \
    --seconds 90
```

### Example 3: Testing Lane Changes
```bash
# Normal driving with debug visualization
python -m integration.main_agent \
    --town Town04 \
    --num_surrounding 6 \
    --driving_style normal \
    --draw_debug_lines \
    --log_every 0.5 \
    --seconds 60
```

## Technical Details

### Vehicle Models Used
- `vehicle.audi.a2`
- `vehicle.audi.tt`
- `vehicle.bmw.grandtourer`
- `vehicle.chevrolet.impala`
- `vehicle.dodge.charger_2020`
- `vehicle.toyota.prius`

Vehicles are assigned in round-robin fashion.

### Coordinate Systems
- **World Frame**: CARLA global coordinates (x, y, yaw)
- **Frenet Frame**: Curvilinear coordinates (s, d) relative to reference path
  - `s`: Arc length along path
  - `d`: Lateral offset (left is positive, right is negative)

### Control Parameters
All vehicles use the same parameters from `behavior_presets.py`:

**Normal Style**:
- v0 = 18.0 m/s
- a_max = 2.5 m/s²
- T (headway time) = 1.2s
- polite = 0.30
- a_thr (lane change threshold) = 0.10 m/s²

See `behavior/behavior_presets.py` for full parameter sets.

## Future Enhancements

Possible extensions:
1. **Per-vehicle driving styles**: Different behavior for each vehicle
2. **Dynamic spawning**: Add/remove vehicles during simulation
3. **Communication**: Vehicles share intent/trajectory predictions
4. **Formation control**: Maintain specific patterns or platoons
5. **Different planning methods**: Mix lattice + RRT + optimization-based planners

## References

- Main implementation: `integration/main_agent.py`
- Vehicle class: `integration/autonomous_vehicle.py`
- Planning: `planning/local_planner.py`
- Behavior: `behavior/behavior_planner.py`
- Control: `control/controller_node.py`
