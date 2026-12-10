# Computer Vision Project

Oleksandr Minaiev and Taras-Mykola Fliorko

- Simulation code: [`swarm/`](swarm/)
- Real drone code: [`GNNSDenaiedDrone/controll/`](GNNSDenaiedDrone/controll/)

## Run the simulation

From this folder:

```bash
pip install -r swarm/requirements.txt
python -m swarm.main
```

## Run on the real drone

On the drone:

```bash
sudo systemctl start drone-stereo drone-rb3
source /opt/ros/<distro>/setup.bash
export ROS_DOMAIN_ID=42
cd GNNSDenaiedDrone/controll
python3 main.py
```

On the PC, to watch the drone:

```bash
cd drone_gui
python -m drone_gui --host <drone-ip> --open
```
