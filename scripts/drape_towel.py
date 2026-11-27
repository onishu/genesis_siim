#!/usr/bin/env python3
"""FR3 単腕の前で、タオルを台に落として布として変形させる。

言語指示は使わない。腕は関節目標で一度前へ出して戻る。
タオルを掴んだり畳んだりは、まだしない。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MENAGERIE = ROOT.parent / "mujoco_sim" / "third_party" / "mujoco_menagerie"
FR3_XML = MENAGERIE / "franka_fr3_v2" / "fr3v2.xml"
ROBOTIQ_XML = MENAGERIE / "robotiq_2f85" / "2f85.xml"
TOWEL_OBJ = ROOT / "assets" / "towel.obj"

# MuJoCo 側と同じ home。到達姿勢は作業台の上へ腕を出す。
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
# 台に触れないよう、肘を上げて腕を引く。
REACH_Q = np.array([0.4, -0.35, 0.2, -1.2, 0.3, 1.7, 0.2])
ARM_JOINTS = tuple(f"fr3v2_joint{i}" for i in range(1, 8))

OVERVIEW_TARGET = (0.45, 0.0, 0.28)
OVERVIEW_LEFT = (0.05, 0.90, 1.05)
OVERVIEW_RIGHT = (0.05, -0.90, 1.05)
WRIST_POS = (0.045, 0.0, 0.04)
WRIST_LOOK = (0.0, 0.0, 0.145)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "drape_towel")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--fps", type=int, default=20)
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
        morph=gs.morphs.Box(
            lower=(0.15, -0.45, -0.04),
            upper=(0.95, 0.45, 0.0),
            fixed=True,
        ),
        material=gs.materials.Rigid(needs_coup=True, friction=1.0, coup_friction=0.6),
        surface=gs.surfaces.Default(color=(0.48, 0.36, 0.24, 1.0)),
    )
    arm = scene.add_entity(
        morph=gs.morphs.MJCF(file=str(FR3_XML)),
        material=gs.materials.Rigid(needs_coup=False),
    )
    gripper = scene.add_entity(
        morph=gs.morphs.MJCF(file=str(ROBOTIQ_XML), batch_fixed_verts=True),
        material=gs.materials.Rigid(needs_coup=False),
    )
    gripper.attach(arm, "fr3v2_link8", pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0))
    towel = scene.add_entity(
        material=gs.materials.PBD.Cloth(rho=0.25, static_friction=0.6, kinetic_friction=0.4),
        morph=gs.morphs.Mesh(file=str(TOWEL_OBJ), pos=(0.55, 0.0, 0.22), fixed=False),
        surface=gs.surfaces.Default(color=(0.75, 0.78, 0.82, 1.0), vis_mode="particle"),
    )

    cameras = {
        "overview_left": scene.add_camera(res=(640, 480), pos=OVERVIEW_LEFT, lookat=OVERVIEW_TARGET, fov=42, GUI=False),
        "overview_right": scene.add_camera(res=(640, 480), pos=OVERVIEW_RIGHT, lookat=OVERVIEW_TARGET, fov=42, GUI=False),
        "wrist": scene.add_camera(res=(640, 480), pos=(0.0, 0.0, 0.2), lookat=(0.0, 0.0, 0.0), fov=58, GUI=False),
    }
    scene.build()

    wrist_link = _link_ending(gripper, "base")
    cameras["wrist"].attach(
        wrist_link,
        pos_lookat_up_to_T(np.array(WRIST_POS), np.array(WRIST_LOOK), np.array([0.0, 1.0, 0.0])),
    )
    dofs = _arm_dofs(arm)
    arm.set_dofs_kp(np.array([4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0]), dofs)
    arm.set_dofs_kv(np.array([450.0, 450.0, 350.0, 350.0, 200.0, 200.0, 200.0]), dofs)
    arm.set_dofs_force_range(
        np.array([-87.0, -87.0, -87.0, -87.0, -12.0, -12.0, -12.0]),
        np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]),
        dofs,
    )
    arm.set_dofs_position(HOME_Q, dofs)
    arm.control_dofs_position(HOME_Q, dofs)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, camera in cameras.items():
        camera.start_recording(save_to_filename=str(args.output / f"{name}.mp4"), fps=args.fps)

    dt = float(scene.dt)
    nsteps = int(round(args.seconds / dt))
    start_z = float(np.mean(towel.get_particles_pos().cpu().numpy()[:, 2]))
    peak_travel = 0.0
    for step in range(nsteps):
        target = _arm_target(step * dt)
        arm.control_dofs_position(target, dofs)
        cameras["wrist"].move_to_attach()
        scene.step()
        q_now = arm.get_dofs_position(dofs).cpu().numpy()
        peak_travel = max(peak_travel, float(np.linalg.norm(q_now - HOME_Q)))

    for camera in cameras.values():
        camera.stop_recording()

    particles = towel.get_particles_pos().cpu().numpy()
    end_z = float(np.mean(particles[:, 2]))
    span = particles.max(axis=0) - particles.min(axis=0)
    print(f"タオルの高さ: 開始 {start_z:.3f} m  終了 {end_z:.3f} m  広がり {np.round(span, 3)}")
    print(f"腕の最大関節移動量: {peak_travel:.3f} rad")
    print(f"映像: {args.output}")

    draped = 0.0 < end_z < 0.05 and start_z > 0.15 and span[0] > 0.25 and span[1] > 0.15
    if not draped or peak_travel < 0.4 or not np.isfinite(particles).all():
        raise SystemExit("タオルが台の上で布として落ち着きませんでした。")


def _require_assets() -> None:
    missing = [path for path in (FR3_XML, ROBOTIQ_XML, TOWEL_OBJ) if not path.is_file()]
    if missing:
        lines = "\n".join(str(path) for path in missing)
        raise SystemExit(
            "モデルが見つかりません。mujoco_sim で python scripts/fetch_assets.py を実行してください。\n" + lines
        )


def _link_ending(entity, suffix: str):
    matches = [link for link in entity.links if link.name == suffix or link.name.endswith("/" + suffix)]
    if len(matches) != 1:
        names = ", ".join(link.name for link in entity.links)
        raise SystemExit(f"リンク {suffix} が一つに定まりません。候補: {names}")
    return matches[0]


def _arm_dofs(arm) -> list[int]:
    indices = []
    for name in ARM_JOINTS:
        joint = arm.get_joint(name)
        indices.extend(joint.dofs_idx_local)
    return indices


def _arm_target(t: float) -> np.ndarray:
    # 1.6 秒で作業台の上へ出し、0.8 秒止めて、1.6 秒で戻す。
    if t < 1.6:
        alpha = 0.5 - 0.5 * np.cos(np.pi * t / 1.6)
        return HOME_Q * (1.0 - alpha) + REACH_Q * alpha
    if t < 2.4:
        return REACH_Q
    if t < 4.0:
        alpha = 0.5 - 0.5 * np.cos(np.pi * (t - 2.4) / 1.6)
        return REACH_Q * (1.0 - alpha) + HOME_Q * alpha
    return HOME_Q


if __name__ == "__main__":
    main()
