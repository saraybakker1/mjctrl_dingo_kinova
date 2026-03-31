import mujoco
import mujoco.viewer
import numpy as np
import time
import signal
import sys
import copy
import matplotlib.pyplot as plt
# Integration timestep in seconds. This corresponds to the amount of time the joint
# velocities will be integrated for to obtain the desired joint positions.
integration_dt: float = 0.1 #1.0

# Damping term for the pseudoinverse. This is used to prevent joint velocities from
# becoming too large when the Jacobian is close to singular.
damping: float = 1e-4

# Whether to enable gravity compensation.
gravity_compensation: bool = True

# Simulation timestep in seconds.
dt: float = 0.002

# Maximum allowable joint velocity in rad/s. Set to 0 to disable.
max_angvel = 3.0


def main() -> None:
    assert mujoco.__version__ >= "3.1.0", "Please upgrade to mujoco 3.1.0 or later."

    # Load the model and data.
    model = mujoco.MjModel.from_xml_path("gen3lite/arm_and_base.xml")
    data = mujoco.MjData(model)

    # Override the simulation timestep.
    model.opt.timestep = dt
    # scaling = np.array([2., 2., 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # End-effector site we wish to control, in this case a site attached to the last
    # link (wrist_3_link) of the robot.
    site_id = model.site("end_effector").id

    # Name of bodies we wish to apply gravity compensation to.
    body_names = [
        "BASE",
        "SHOULDER",
        "ARM",
        "FOREARM",
        "LOWER_WRIST",
        "UPPER_WRIST",
        "GRIPPER_FRAME",
    ]
    # body_names = []
    body_ids = [model.body(name).id for name in body_names]
    if gravity_compensation:
        model.body_gravcomp[body_ids] = 1.0

    # Get the dof and actuator ids for the joints we wish to control.
    joint_names = ["base_tx", "base_ty", "base_theta", 'Kinova_0', 'Kinova_1', 'Kinova_2', 'Kinova_3', 'Kinova_4', 'Kinova_5'] #[
        # 'Dingo_0', 'Dingo_1', 'Dingo_2', 'Dingo_3', 'Kinova_0', 'Kinova_1', 'Kinova_2', 'Kinova_3', 'Kinova_4', 'Kinova_5'
    # ]
    actuator_names = ["act_base_x", "act_base_y", "act_base_theta", 'Kinova_position_0', 'Kinova_position_1', 'Kinova_position_2', 'Kinova_position_3', 'Kinova_position_4', 'Kinova_position_5'] #'Dingo_position_0', 'Dingo_position_1', 'Dingo_position_2', 'Dingo_torque_3', 'Kinova_position_0', 'Kinova_position_1', 'Kinova_position_2', 'Kinova_position_3', 'Kinova_position_4', 'Kinova_position_5']
    dof_ids = np.array([model.joint(name).id for name in joint_names])
    # Note that actuator names are the same as joint names in this case.
    actuator_ids = np.array([model.actuator(name).id for name in actuator_names])

    # Initial joint configuration saved as a keyframe in the XML file.
    key_id = model.key("home").id

    # Mocap body we will control with our mouse.
    mocap_id = model.body("GRIPPER_FRAME").mocapid[0]

    # Pre-allocate numpy arrays.
    jac = np.zeros((6, model.nv))
    diag = damping * np.eye(6)
    error = np.zeros(6)
    error_pos = error[:3]
    error_ori = error[3:]
    site_quat = np.zeros(4)
    site_quat_conj = np.zeros(4)
    error_quat = np.zeros(4)
    orientation_desired = np.array([ 0.60734336, -0.35056862,  0.61743061,  0.35639182])  #np.array([0.80, 0.0525, 0.59, -0.06])

    key_name = "home"
    key_id = model.key(key_name).id
    q0 = model.key(key_name).qpos
    q = copy.deepcopy(q0)
    # Define a trajectory for the end-effector site to follow.
    def circle(t: float, r: float, h: float, k: float, f: float) -> np.ndarray:
        """Return the (x, y) coordinates of a circle with radius r centered at (h, k)
        as a function of time t and frequency f."""
        x = r * np.cos(2 * np.pi * f * t) + h
        y = r * np.sin(2 * np.pi * f * t) + k
        return np.array([x, y])

    with mujoco.viewer.launch_passive(
        model=model, data=data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        # Reset the simulation to the initial keyframe.
        mujoco.mj_resetDataKeyframe(model, data, key_id)

        # Initialize the camera view to that of the free camera.
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)

        # Toggle site frame visualization.
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
        q_vel_y = []
        q_y_desired = []

        try:
            while viewer.is_running():
                step_start = time.time()

                # Set the target position of the end-effector site.
                # data.mocap_pos[mocap_id, 0:2] = circle(data.time, 0.0, 0.5, 0.0, 0.5)

                # Position error.
                error_pos[:] = data.mocap_pos[mocap_id] - data.site(site_id).xpos

                # Orientation error.
                mujoco.mju_mat2Quat(site_quat, data.site(site_id).xmat)
                mujoco.mju_negQuat(site_quat_conj, site_quat)
                mujoco.mju_mulQuat(error_quat, orientation_desired, site_quat_conj) #data.mocap_quat[mocap_id]
                mujoco.mju_quat2Vel(error_ori, error_quat, 1.0)
                # error[3:] = 0.01*error[3:]

                # Get the Jacobian with respect to the end-effector site.
                mujoco.mj_jacSite(model, data, jac[:3], jac[3:], site_id)

                # Solve system of equations: J @ dq = error.
                dq = jac.T @ np.linalg.solve(jac @ jac.T + diag, error)

                # Scale down joint velocities if they exceed maximum.
                if max_angvel > 0:
                    dq_abs_max = np.abs(dq).max()
                    if dq_abs_max > max_angvel:
                        dq *= max_angvel / dq_abs_max
                        print("clipped!!")

                # Integrate joint velocities to obtain joint positions.
                # q = data.qpos.copy()
                # mujoco.mj_integratePos(model, q, dq, integration_dt)
                #
                # # Set the control signal.
                q_new = q + dq * dt
                np.clip(q_new, *model.jnt_range.T, out=q)

                data.qpos[:] = q_new  # or only assign indices you want: data.qpos[dof_ids] = targets
                data.qvel[:] = 0.0  # clear velocities so inertia doesn't carry motion
                mujoco.mj_forward(model, data)

                q = copy.deepcopy(q_new)

                # data.ctrl[actuator_ids] = q[dof_ids]
                #
                # # Step the simulation.
                # mujoco.mj_step(model, data)

                q_vel_y.append(data.qvel[1])
                q_y_desired.append(dq[1])

                viewer.sync()
                time_until_next_step = dt - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
        except KeyboardInterrupt:
            print("\nInterrupted")
        finally:
            plt.plot(q_vel_y, label="actual vel")
            plt.plot(q_y_desired, label="desired vel")
            plt.title("Collected data")
            plt.legend()
            plt.show()


if __name__ == "__main__":
    main()
