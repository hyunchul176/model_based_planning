# Frenet Stack (CARLA 0.9.14)

계층형 자율주행 스택 (Frenet/Lattice → IDM/MOBIL → PID → CARLA).

## 설치
```bash
pip install -r requirements.txt
```

## 실행
```bash
# 메인 에이전트
python -m integration.main_agent --town Town04 --seconds -1 --spectator_follow --log_every 1

# 시나리오
python -m integration.scenario_runner --name slow_leader_free_left --town Town04 --seconds 60
```