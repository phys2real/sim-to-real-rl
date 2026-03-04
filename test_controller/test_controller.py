import numpy as np
import time
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from interbotix_common_modules.common_robot.robot import robot_shutdown, robot_startup

def main():
    print("Moving robot in a square at 10 cm height...")

    bot = InterbotixManipulatorXS("vx300s", "arm", "gripper")
    robot_startup()

    square_points = [
        (0.30, 0.20, 0.05),
    ]

    bot.core.robot_set_motor_pid_gains(
        cmd_type="single", name="waist", kp_pos=2000, kd_pos=300)
    bot.core.robot_set_motor_pid_gains(
        cmd_type="single", name="shoulder", kp_pos=2000, kd_pos=300)
    bot.core.robot_set_motor_pid_gains(
        cmd_type="single", name="elbow", kp_pos=2000, kd_pos=300)
    bot.core.robot_set_motor_pid_gains(
        cmd_type="single", name="forearm_roll", kp_pos=900, kd_pos=20)
    bot.core.robot_set_motor_pid_gains(
        cmd_type="single", name="wrist_angle", kp_pos=900, kd_pos=20)

    # Move to each point in the square
    for i, (x, y, z) in enumerate(square_points):
        print(f"Moving to point {i+1}: x={x}, y={y}, z={z}")
        bot.arm.set_ee_pose_components(x=x, y=y, z=z, roll=0.0, pitch=1.57, yaw=0.0)
        # Sleep for 10 seconds to allow the robot to reach the position
        time.sleep(5)

    print("Returning to sleep pose.")
    bot.arm.go_to_sleep_pose()

    robot_shutdown()


if __name__ == "__main__":
    main()
