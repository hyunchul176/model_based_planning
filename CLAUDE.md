# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a hierarchical autonomous driving stack for CARLA 0.9.14 simulator implementing a Frenet-frame based motion planning system with IDM/MOBIL behavioral planning and PID control.

**Architecture Flow:** Frenet/Lattice Planning → IDM/MOBIL Behavior → PID Control → CARLA Simulator

## Running the Code

### Installation
```bash
pip install -r requirements.txt
```

### Main Agent (Free-driving)
```bash
# Basic run with default spawn
python -m integration.main_agent --town Town04 --seconds -1 --spectator_follow --log_every 1

# Custom spawn by index
python -m integration.main_agent --spawn idx:12 --town Town04 --spectator_follow

# Custom spawn by coordinates (x,y or x,y,yaw)
python -m integration.main_agent --spawn "100.5,200.3" --town Town04 --spectator_follow
python -m integration.main_agent --spawn "100.5,200.3,90" --town Town04 --spectator_follow

# With debug visualization (lattice candidates and debug lines)
python -m integration.main_agent --town Town04 --spectator_follow --draw_lattice_debug --draw_debug_lines

# Different driving styles
python -m integration.main_agent --driving_style aggressive --town Town04
python -m integration.main_agent --driving_style conservative --town Town04
```

### Scenario Runner (Predefined test scenarios)
```bash
# Slow leader with free left lane (induces lane change left)
python -m integration.scenario_runner --name slow_leader_free_left --town Town04 --seconds 60

# Blocked left and right lanes (induces following behavior)
python -m integration.scenario_runner --name blocked_left_right --town Town04 --seconds 60
```

### Utility Tools
```bash
# Print available spawn points for a town
python -m tools.print_spawn_points --town Town04

# Interactive route planning tool
python -m tools.pick_points_and_plan --town Town04
```

### Testing
```bash
# Run smoke test
python -m tests.test_smoke
```

## Code Architecture

### Core Planning Pipeline (integration/main_agent.py)

The main loop executes at 20Hz (0.05s fixed delta) with the following stages:

1. **Reference Centerline Generation** (`core/frenet_geom.py:build_ref_centerline_ahead`)
   - Builds a reference path ahead of ego vehicle using CARLA waypoints
   - Stays within current lane (behavioral planner decides lane changes)
   - Returns path in Frenet frame: `{s, x, y, yaw}`

2. **Frenet Projection** (`core/frenet_geom.py:project_xy_to_ref_sd`)
   - Projects ego position onto reference centerline
   - Returns `(s_e, d_e)` where d_e is lateral offset (left is +, right is -)
   - This d_e becomes d0 for lattice planning (prevents lane wandering)

3. **Lattice Planning** (`planning/local_planner.py:plan_local`)
   - Samples trajectories in Frenet space (s,d)
   - Filters by kinematic constraints (v_max, a_max, j_max, kappa_max)
   - Collision checks with surrounding vehicles
   - Cost evaluation (smoothness, curvature, progress, lateral deviation)
   - Proximity cost to obstacles (configurable weight and threshold)
   - Converts best trajectory from (s,d) → (x,y,yaw)

4. **Behavior Planning** (`behavior/behavior_planner.py:plan_behavior`)
   - Uses IDM (Intelligent Driver Model) for longitudinal control
   - Uses MOBIL (Minimizing Overall Braking Induced by Lane changes) for lane change decisions
   - Evaluates KEEP, LCL (lane change left), LCR (lane change right)
   - Returns target_lane and v_ref (reference velocity)

5. **Supervisor** (`supervisor/supervisor.py:select_best_safe`)
   - Optional safety override layer
   - Currently performs internal scoring (placeholder for future safety checks)

6. **Control** (`control/controller_node.py`)
   - **Lateral:** Two-point Stanley controller (`control/lat_controller.py`)
   - **Longitudinal:** PID controller for velocity tracking (`control/lon_controller.py`)
   - Applies steering, throttle, brake commands to CARLA vehicle

### Key Coordinate Systems

**CARLA Coordinates:**
- Yaw increases clockwise (non-standard)
- Heading converted to radians: `math.radians(transform.rotation.yaw)`

**Frenet Frame:**
- `s`: arc-length along reference centerline (longitudinal)
- `d`: lateral offset from centerline (left is +, right is -)
- All trajectory planning happens in (s,d) space
- Final conversion to (x,y,yaw) world coordinates via `sd_to_xy()`

### Module Breakdown

**core/**
- `frenet_geom.py`: Frenet frame operations (centerline building, projection, coordinate transforms)
- `types.py`: EgoState and other data structures
- `utils_geom.py`: Geometric utilities

**planning/**
- `local_planner.py`: Main lattice planner entry point
- `lattices.py`: Trajectory sampling in Frenet space
- `constraints.py`: Hard constraint filtering (v_max, a_max, j_max, kappa_max)
- `cost.py`: Cost functions (smoothness, curvature, progress, lateral)
- `collision.py`: Collision detection in (s,d) space
- `corridors.py`: Corridor/boundary constraints
- `prediction.py`: Prediction of other vehicles

**behavior/**
- `behavior_planner.py`: High-level behavioral decisions (lane keeping/changing)
- `idm.py`: IDM longitudinal model (car-following)
- `mobil.py`: MOBIL lane change decision logic
- `behavior_presets.py`: Driving style presets (conservative/normal/aggressive)

**control/**
- `controller_node.py`: Main control interface
- `lat_controller.py`: Stanley lateral controller with two-point lookahead
- `lon_controller.py`: PID velocity controller

**integration/**
- `carla_bridge.py`: CARLA simulator interface (connection, ego spawning, control application)
- `spawn_utils.py`: Spawn point resolution (idx:N or xy:x,y[,yaw])
- `main_agent.py`: Main agent loop
- `scenario_runner.py`: Predefined scenario testing with Traffic Manager
- `surrounding_agents.py`: Detection and tracking of other vehicles
- `navigation.py`: (Legacy, mostly removed)

**supervisor/**
- `supervisor.py`: Safety supervisor layer (placeholder for future development)

**visualization/**
- `carla_viz.py`: Debug visualization for lattice candidates

**configs/**
- `behavior.yaml`: IDM/MOBIL parameters
- `planner.yaml`: Lattice planner configuration
- `vehicle.yaml`: Vehicle-specific parameters

## Important Implementation Details

### Synchronous Mode
- CARLA runs in synchronous mode with `fixed_delta_seconds=0.05` (20Hz)
- **Critical:** Call `bridge.tick()` exactly once per loop iteration
- Control is applied via `bridge.apply_control()`, then `bridge.tick()` steps simulation

### Spawn Point Resolution (integration/spawn_utils.py)
- `idx:N` format spawns at Nth spawn point
- `xy:x,y[,yaw]` format spawns at coordinates (yaw optional)
- If spawn fails, falls back to spawn_points[0]

### Frenet Frame Coordinate Sign Convention
- **Lateral offset d:** left is positive (+), right is negative (-)
- This matches the convention in `project_xy_to_ref_sd()` and `sd_to_xy()`
- Critical for preventing vehicles from drifting into adjacent lanes

### Lattice Planning Parameters (main_agent.py:163-169)
- `T`: planning horizon in seconds (default 3.0)
- `Ns`: number of longitudinal samples (default 8)
- `Nd`: number of lateral samples (default 7)
- `d_max`: maximum lateral deviation from d_center (default 1.2 * LANE_WIDTH)
- `d_center`: center of lateral sampling (biased toward target lane)
- `proximity_cost_weight`: penalty for being near obstacles (default 0.4)
- `proximity_threshold`: distance threshold for proximity cost (default 8.0m)

### Lane Indexing
- Lane indices: 0 (right), 1 (center), 2 (left)
- Lane center d-coordinate: `lane_idx * LANE_WIDTH` where `LANE_WIDTH = 3.5`
- Behavior planner outputs target_lane, which biases lateral sampling in lattice planner

### Debugging
- `--draw_debug_lines`: visualize planned path as lines in CARLA
- `--draw_lattice_debug`: visualize all lattice candidates and selected trajectory
- Both are OFF by default to reduce visual clutter
- Log output shows: mode (lattice/straight-fallback), v, v_ref, lane, kappa, empty_fallback_cnt

### Common Failure Modes
- **Empty lattice (straight-fallback):** All candidates filtered by constraints or collisions
  - Check `empty_local_cnt` in logs
  - Adjust constraint limits or cost weights if frequent
- **Lane wandering:** Incorrect d0 initialization or wrong sign convention in Frenet transforms
- **Spawn failures:** Occupied spawn point or invalid coordinates

### Traffic Manager (scenario_runner.py only)
- Used for spawning and controlling non-ego vehicles in scenarios
- Synchronized with world tick
- Seed fixed to 42 for reproducibility
- Speed difference set to 0% (TM vehicles follow speed limits)

## Development Notes

- This codebase is **Korean-commented** in some places (comments/logs in Korean)
- CARLA Python API must be installed separately (not in requirements.txt)
- Tested with CARLA 0.9.14
- All modules should be run with `-m` flag (e.g., `python -m integration.main_agent`)
