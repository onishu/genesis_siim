#!/usr/bin/env python3
"""台に落ちたタオルの端を指で挟み、持ち上げる。

言語指示は使わない。折りはまだしない。
Genesis の布は剛体に押されるだけで、摩擦で挟めない。指のあいだに入った粒子を指のリンクへ固定して持ち上げる。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from drape_towel import (  # noqa: E402
    FR3_XML,
    HOME_Q,
    OVERVIEW_LEFT,
    OVERVIEW_RIGHT,
    OVERVIEW_TARGET,
    ROBOTIQ_XML,
    TOWEL_OBJ,
    WRIST_LOOK,
    WRIST_POS,
    _arm_dofs,
    _link_ending,
    _require_assets,
)

# タオルは x=0.35〜0.75 に落ちる。ロボットに近い端を挟む。
GRASP_XY = (0.42, 0.00)
PINCH_LOCAL = (0.0, 0.0, 0.145)
DRIVER_JOINTS = ("right_driver_joint", "left_driver_joint")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "grasp_towel")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _require_assets()

    import genesis as gs
    from genesis.utils.geom import pos_lookat_up_to_T

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=4e-3, substeps=10, gravity=(0.0, 0.0, -9.81)),
        pbd_options=gs.options.PBDOptions(particle_size=0.008),
        vis_options=gs.options.VisOptions(ambient_light=(0.35, 0.35, 0.38)),
        show_viewer=False,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(pos=(0.0, 0.0, -0.2)),
        material=gs.materials.Rigid(needs_coup=False),
    )
    scene.add_entity(
        morph=gs.morphs.Box(lower=(0.15, -0.45, -0.04), upper=(0.95, 0.45, 0.0), fixed=True),
        material=gs.materials.Rigid(needs_coup=True, friction=1.0, coup_friction=0.8),
        surface=gs.surfaces.Default(color=(0.48, 0.36, 0.24, 1.0)),
    )
    arm = scene.add_entity(
        morph=gs.morphs.MJCF(file=str(FR3_XML)),
        material=gs.materials.Rigid(needs_coup=False),
    )
    gripper = scene.add_entity(
        morph=gs.morphs.MJCF(file=str(ROBOTIQ_XML), batch_fixed_verts=True),
        material=gs.materials.Rigid(needs_coup=True, coup_friction=1.2, coup_softness=0.001),
    )
    gripper.attach(arm, "fr3v2_link8", pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0))
    towel = scene.add_entity(
        material=gs.materials.PBD.Cloth(rho=0.25, static_friction=0.8, kinetic_friction=0.6),
        morph=gs.morphs.Mesh(file=str(TOWEL_OBJ), pos=(0.55, 0.0, 0.22), fixed=False),
        surface=gs.surfaces.Default(color=(0.75, 0.78, 0.82, 1.0), vis_mode="particle"),
    )
    cameras = {
        "overview_left": scene.add_camera(res=(640, 480), pos=OVERVIEW_LEFT, lookat=OVERVIEW_TARGET, fov=42, GUI=False),
        "overview_right": scene.add_camera(res=(640, 480), pos=OVERVIEW_RIGHT, lookat=OVERVIEW_TARGET, fov=42, GUI=False),
        "wrist": scene.add_camera(res=(640, 480), pos=(0.0, 0.0, 0.2), lookat=(0.0, 0.0, 0.0), fov=58, GUI=False),
    }
    scene.build()

    pinch_link = _link_ending(gripper, "base")
    cameras["wrist"].attach(
        pinch_link,
        pos_lookat_up_to_T(np.array(WRIST_POS), np.array(WRIST_LOOK), np.array([0.0, 1.0, 0.0])),
    )
    arm_dofs = _arm_dofs(arm)
    finger_dofs = _finger_dofs(gripper)
    _prepare_arm(arm, arm_dofs)
    gripper.set_dofs_kp(np.full(len(finger_dofs), 80.0), finger_dofs)
    gripper.set_dofs_kv(np.full(len(finger_dofs), 8.0), finger_dofs)
    gripper.set_dofs_position(np.zeros(len(finger_dofs)), finger_dofs)

    hover = _solve_pinch(arm, pinch_link, arm_dofs, (GRASP_XY[0], GRASP_XY[1], 0.16))
    low = _solve_pinch(arm, pinch_link, arm_dofs, (GRASP_XY[0], GRASP_XY[1], 0.012))
    lifted = _solve_pinch(arm, pinch_link, arm_dofs, (GRASP_XY[0], GRASP_XY[1], 0.22))
    phases = (
        ("settle", hover, 0.0, 1.2),
        ("approach", hover, 0.0, 1.4),
        ("descend", low, 0.0, 1.2),
        ("close", low, 0.72, 0.8),
        ("lift", lifted, 0.72, 1.6),
    )

    record = not args.no_video
    if record:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, camera in cameras.items():
            camera.start_recording(save_to_filename=str(args.output / f"{name}.mp4"), fps=args.fps)

    dt = float(scene.dt)
    rest = None
    for name, goal, grip, duration in phases:
        start = arm.get_dofs_position(arm_dofs).detach().cpu().numpy().reshape(-1)
        nsteps = int(round(duration / dt))
        for i in range(nsteps):
            alpha = 0.5 - 0.5 * np.cos(np.pi * min(1.0, i / max(nsteps - 1, 1)))
            arm.control_dofs_position(start * (1.0 - alpha) + goal * alpha, arm_dofs)
            gripper.control_dofs_position(np.full(len(finger_dofs), grip), finger_dofs)
            if record:
                cameras["wrist"].move_to_attach()
            scene.step()
        pinch = _pinch_world(pinch_link)
        fingers = gripper.get_dofs_position(finger_dofs).detach().cpu().numpy().reshape(-1)
        height = float(np.mean(towel.get_particles_pos().detach().cpu().numpy()[:, 2]))
        print(f"{name}: 指先 {np.round(pinch, 3)}  指 {np.round(fingers, 3)}  布 {height:.3f} m")
        if name == "close":
            _hold_between_fingers(scene, towel, pinch_link)
        if name == "descend":
            rest = towel.get_particles_pos().detach().cpu().numpy()
            print(
                "  布の範囲 "
                f"x {rest[:, 0].min():.3f}..{rest[:, 0].max():.3f}  "
                f"y {rest[:, 1].min():.3f}..{rest[:, 1].max():.3f}"
            )

    if record:
        for camera in cameras.values():
            camera.stop_recording()

    final = towel.get_particles_pos().detach().cpu().numpy()
    near = np.linalg.norm(rest[:, :2] - np.array(GRASP_XY), axis=1) < 0.04
    far = np.linalg.norm(final[:, :2] - np.array(GRASP_XY), axis=1) > 0.12
    rise = float(np.mean(final[near, 2] - rest[near, 2])) if near.any() else 0.0
    hang = float(np.mean(final[near, 2]) - np.mean(final[far, 2])) if near.any() and far.any() else 0.0
    span_z = float(final[:, 2].max() - final[:, 2].min())
    print(f"端の高さ増分: {rise:.3f} m  垂れ下がり {hang:.3f} m  厚さ {span_z:.3f} m")
    if record:
        print(f"映像: {args.output}")
    if not np.isfinite(final).all() or rise < 0.06 or hang < 0.03:
        raise SystemExit("タオルの端を持ち上げられませんでした。")


def _prepare_arm(arm, dofs: list[int]) -> None:
    arm.set_dofs_kp(np.array([4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0]), dofs)
    arm.set_dofs_kv(np.array([450.0, 450.0, 350.0, 350.0, 200.0, 200.0, 200.0]), dofs)
    arm.set_dofs_force_range(
        np.array([-87.0, -87.0, -87.0, -87.0, -12.0, -12.0, -12.0]),
        np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]),
        dofs,
    )
    arm.set_dofs_position(HOME_Q, dofs)
    arm.control_dofs_position(HOME_Q, dofs)


def _hold_between_fingers(scene, towel, link) -> None:
    import torch

    particles = towel.get_particles_pos().detach()
    pinch = torch.as_tensor(_pinch_world(link), dtype=particles.dtype, device=particles.device)
    near = torch.linalg.norm(particles[:, :2] - pinch[:2], dim=1) < 0.04
    held = torch.where(near)[0]
    if held.numel() < 4:
        raise SystemExit("指のあいだに布がありません。")
    indices = held + towel.particle_start
    scene.sim.pbd_solver.fix_particles_to_link(link.idx, indices)
    print(f"指に固定した粒子: {int(held.numel())}")
    return indices


def _finger_dofs(gripper) -> list[int]:
    indices = []
    for name in DRIVER_JOINTS:
        joint = gripper.get_joint(name)
        indices.extend(joint.dofs_idx_local)
    if len(indices) != len(DRIVER_JOINTS):
        names = ", ".join(joint.name for joint in gripper.joints)
        raise SystemExit(f"指の関節が見つかりません。候補: {names}")
    return indices


def _solve_pinch(
    arm,
    link,
    dofs: list[int],
    pos: tuple[float, float, float],
    *,
    quat: np.ndarray | None = None,
    reset: bool = True,
) -> np.ndarray:
    import torch
    from genesis.utils.geom import R_to_rotvec, quat_to_R

    target = np.asarray(pos, dtype=np.float64)
    down = np.array([0.0, 0.0, -1.0])
    hold_quat = None if quat is None else np.asarray(quat, dtype=np.float64)
    q = arm.get_dofs_position(dofs).detach().cpu().numpy().reshape(-1).astype(np.float64).copy()
    local = torch.tensor(PINCH_LOCAL, dtype=torch.float32)
    for _ in range(80):
        arm.set_dofs_position(q, dofs)
        current = _pinch_world(link)
        current_quat = link.get_quat(relative=False).detach().cpu().numpy().reshape(-1)
        rotation = quat_to_R(current_quat)
        finger_axis = rotation[:, 2]
        pos_err = np.clip(target - current, -0.02, 0.02)
        if hold_quat is None:
            rot_err = np.clip(np.cross(finger_axis, down), -0.4, 0.4)
        else:
            # 掴んだときの向きを保つ。途中で手首が回ると、布が横へ振られる。
            delta = quat_to_R(hold_quat) @ rotation.T
            rot_err = np.clip(R_to_rotvec(delta), -0.4, 0.4)
        aligned = float(np.dot(finger_axis, down)) > 0.98
        if hold_quat is not None:
            aligned = aligned and float(np.linalg.norm(rot_err)) < 0.05
        if float(np.linalg.norm(target - current)) < 0.008 and aligned:
            break
        jac = np.asarray(arm.get_jacobian(link, local_point=local).detach().cpu().numpy(), dtype=np.float64)
        task = np.concatenate((jac[:3], 0.2 * jac[3:]))
        err = np.concatenate((pos_err, 0.2 * rot_err))
        step = task.T @ np.linalg.solve(task @ task.T + (0.005 ** 2) * np.eye(6), err)
        q = q + np.clip(step[: len(q)], -0.08, 0.08)
    arm.set_dofs_position(q, dofs)
    reached = _pinch_world(link)
    rotation = quat_to_R(link.get_quat(relative=False).detach().cpu().numpy().reshape(-1))
    finger_axis = rotation[:, 2]
    orientation_error = 0.0
    if hold_quat is not None:
        orientation_error = float(np.linalg.norm(R_to_rotvec(quat_to_R(hold_quat) @ rotation.T)))
    if reset:
        arm.set_dofs_position(HOME_Q, dofs)
    position_error = float(np.linalg.norm(reached - target))
    print(
        f"逆運動学 {np.round(target, 3)}  到達 {np.round(reached, 3)}  "
        f"誤差 {position_error:.3f} m  下向き {float(np.dot(finger_axis, down)):.3f}  "
        f"向き {orientation_error:.3f}"
    )
    if (
        position_error > 0.03
        or float(np.dot(finger_axis, down)) < 0.95
        or orientation_error > 0.2
        or not np.isfinite(q).all()
    ):
        raise SystemExit("指先をタオルの端へ運べませんでした。")
    return q


def _pinch_world(link) -> np.ndarray:
    import torch
    from genesis.utils.geom import transform_by_trans_quat

    pos = link.get_pos(relative=False).detach().reshape(-1).cpu()
    quat = link.get_quat(relative=False).detach().reshape(-1).cpu()
    world = transform_by_trans_quat(torch.tensor(PINCH_LOCAL, dtype=pos.dtype), pos, quat)
    return world.detach().cpu().numpy().astype(np.float64)


if __name__ == "__main__":
    main()
