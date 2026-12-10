import os
import cv2
import numpy as np
import genesis as gs
from swarm.scene_builders.outdoorScene import OutdoorScene
from swarm.droneClasses.droneManualCTRL import DroneManualCTRL
from swarm.utilities.rtPlotter import LivePlotter

REPO_ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
DRONE_URDF = os.path.join(REPO_ROOT, "genesis_drones/robots/assets/drone_urdf/custom_racer.urdf")

dt = 0.01

CAM_WINDOWS = [("0", 40, 100), ("1", 620, 100)]


def main():
    gs.init(backend=gs.cpu)

    for name, x, y in CAM_WINDOWS:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, 500, 400)
        cv2.moveWindow(name, x, y)

    print("\n📍 Building outdoor obstacle-avoidance scene...")
    scene = OutdoorScene(
        dt=dt,
        gravity=(0, 0, -9.81),
        show_viewer=True,
        camera_pos=(3, 3, 2),
        camera_lookat=(0, 0, 0.5),
    )
    scene.populate_outdoor_obstacles(
        num_trees=14,
        num_buildings=5,
        area=(24.0, 24.0),
        clear_radius=3.0,
        seed=1,
    )

    drone = scene.add_drone(
        name="drone_1",
        urdf_path=DRONE_URDF,
        position=(0, 0, 0),
        orientation=(0, 0, 0),
    )

    controller = DroneManualCTRL(drone_entity=drone, dt=dt, start_z=1.2)

    scene.build()

    for kb_name in ("world_frame", "save_image", "camera_rotation", "wireframe", "record_video", "face_normals"):
        try:
            scene.scene.viewer.remove_keybind(kb_name)
        except Exception as exc:
            print(f"[warn] could not remove viewer keybind '{kb_name}': {exc}")

    plotter = LivePlotter(
        plots={
            'Accelerometer (m/s²)': ['ax', 'ay', 'az'],
            'Gyroscope (rad/s)':    ['gx', 'gy', 'gz'],
            'Actual pos (m)':       ['x', 'y', 'z'],
        },
        buffer_size=1000,
        title='IMU Live',
    )

    print("\n🎮 Manual control -- click into one of the camera windows (titled '0' or '1'), then use:")
    print("   w / s : move forward / backward")
    print("   a / d : strafe left / right")
    print("   r / f : ascend / descend")
    print("   q / e : yaw left / right")
    print("   ESC   : quit\n")

    printed_first_frame = False
    last_report_step = -100

    for step in range(100_000_000):
        controller.step(step)

        key = controller.drone.camera_show()

        if not printed_first_frame and controller.drone.postpocessed_frames:
            print(f"[camera] first frame(s) shown: {len(controller.drone.postpocessed_frames)} window(s)")
            printed_first_frame = True

        if key != -1:
            print(f"[key] raw={key}  char={chr(key & 0xFF)!r}")
        if key == 27:
            break
        reading = controller.drone.imu.read()
        acc = reading.lin_acc.numpy()
        gyro = reading.ang_vel.numpy()
        pos = controller.get_position()
        plotter.push('Accelerometer (m/s²)', acc)
        plotter.push('Gyroscope (rad/s)', gyro)
        plotter.push('Actual pos (m)', np.atleast_1d(pos))
        plotter.update()

        if controller.start(step) == 1:
            controller.handle_key(key)
            controller.fly()

            if step - last_report_step >= 100:
                print(f"[step {step}] pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})  setpoint={controller.setpoint.round(2)}  acc={acc.round(2)}")
                last_report_step = step

        scene.step()

    print("\n✅ Simulation ended.")
    scene.close()


if __name__ == "__main__":
    main()
