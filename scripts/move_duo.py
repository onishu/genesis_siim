#!/usr/bin/env python3
"""FR3 双腕を、公式の取り付け位置で一度前へ出して戻す。

布は置かない。指と布の接触計算も切ってある。
左右は同じ関節目標で、マウントが鏡像なので動きも鏡像になる。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MENAGERIE = ROOT.parent / "mujoco_sim" / "third_party" / "mujoco_menagerie"
FR3_XML = MENAGERIE / "franka_fr3_v2" / "fr3v2.xml"
ROBOTIQ_XML = MENAGERIE / "robotiq_2f85" / "2f85.xml"

# mujoco_sim/fr3_sim/duo.py と同じ。Menagerie franka_fr3_duo（franka_description v2.9.0）。
MOUNT_Z = 0.030814
ARM_POSE = {
    "left": ((0.037, 0.05018, 0.05 + MOUNT_Z), (0.865807, -0.436878, 0.0222879, -0.242939)),
    "right": ((0.037, -0.05018, 0.05 + MOUNT_Z), (0.865807, 0.436878, 0.0222879, 0.242939)),
}

HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
# 単腕のタオルスクリプトと同じ関節目標。このマウントでも腕同士と台には入らない。
REACH_Q = np.array([0.4, -0.35, 0.2, -1.2, 0.3, 1.7, 0.2])
ARM_JOINTS = tuple(f"fr3v2_joint{i}" for i in range(1, 8))

# mujoco_sim/fr3_sim/duo.py と同じ。頭部サイトの +X がレンズ前方。
HEAD_POS = (0.0424638, -0.014113, 0.030814 + 0.167 + 0.223526)
HEAD_LOOK = (0.35, -0.014, 0.15)
FRONT_POS = (2.20, 0.0, 1.20)
FRONT_LOOK = (0.40, 0.0, 0.45)
WRIST_POS = (0.045, 0.0, 0.04)
WRIST_LOOK = (0.0, 0.0, 0.145)

KP = np.array([4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0])
KV = np.array([450.0, 450.0, 350.0, 350.0, 200.0, 200.0, 200.0])
FORCE = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "move_duo")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    missing = [path for path in (FR3_XML, ROBOTIQ_XML) if not path.is_file()]
    if missing:
        lines = "\n".join(str(path) for path in missing)
        raise SystemExit(
            "モデルが見つかりません。mujoco_sim で python scripts/fetch_assets.py を実行してください。\n" + lines
        )

    import genesis as gs
    from genesis.utils.geom import pos_lookat_up_to_T

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=4e-3, substeps=4, gravity=(0.0, 0.0, -9.81)),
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
        material=gs.materials.Rigid(needs_coup=False, friction=1.0),
        surface=gs.surfaces.Default(color=(0.48, 0.36, 0.24, 1.0)),
    )

    arms = {}
    grippers = {}
    for name, (pos, quat) in ARM_POSE.items():
        arms[name] = scene.add_entity(
            morph=gs.morphs.MJCF(file=str(FR3_XML), pos=pos, quat=quat),
            material=gs.materials.Rigid(needs_coup=False),
        )
        grippers[name] = scene.add_entity(
            morph=gs.morphs.MJCF(file=str(ROBOTIQ_XML), batch_fixed_verts=True),
            material=gs.materials.Rigid(needs_coup=False),
        )
        grippers[name].attach(arms[name], "fr3v2_link8", pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0))

    cameras = {
        "head": scene.add_camera(res=(640, 480), pos=HEAD_POS, lookat=HEAD_LOOK, fov=57, GUI=False),
        "front": scene.add_camera(res=(640, 480), pos=FRONT_POS, lookat=FRONT_LOOK, fov=55, GUI=False),
        "left_wrist": scene.add_camera(
            res=(640, 480), pos=(0.0, 0.0, 0.2), lookat=(0.0, 0.0, 0.0), fov=58, GUI=False
        ),
        "right_wrist": scene.add_camera(
            res=(640, 480), pos=(0.0, 0.0, 0.2), lookat=(0.0, 0.0, 0.0), fov=58, GUI=False
        ),
    }
    scene.build()

    wrist_offset = pos_lookat_up_to_T(np.array(WRIST_POS), np.array(WRIST_LOOK), np.array([0.0, 1.0, 0.0]))
    for name, gripper in grippers.items():
        base = _link_ending(gripper, "base")
        cameras[f"{name}_wrist"].attach(base, wrist_offset)

    dofs = {}
    for name, arm in arms.items():
        idx = _arm_dofs(arm)
        dofs[name] = idx
        arm.set_dofs_kp(KP, idx)
        arm.set_dofs_kv(KV, idx)
        arm.set_dofs_force_range(-FORCE, FORCE, idx)
        arm.set_dofs_position(HOME_Q, idx)
        arm.control_dofs_position(HOME_Q, idx)

    if not args.no_video:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, camera in cameras.items():
            camera.start_recording(save_to_filename=str(args.output / f"{name}.mp4"), fps=args.fps)

    dt = float(scene.dt)
    nsteps = int(round(args.seconds / dt))
    peak = {name: 0.0 for name in arms}
    min_gap = np.inf
    min_z = np.inf
    for step in range(nsteps):
        target = _arm_target(step * dt)
        for name, arm in arms.items():
            arm.control_dofs_position(target, dofs[name])
        for name in arms:
            cameras[f"{name}_wrist"].move_to_attach()
        scene.step()
        positions = []
        for name, arm in arms.items():
            q_now = arm.get_dofs_position(dofs[name]).cpu().numpy()
            peak[name] = max(peak[name], float(np.linalg.norm(q_now - HOME_Q)))
            pos = _link_ending(grippers[name], "base").get_pos().cpu().numpy().reshape(-1)
            positions.append(pos[:3])
            min_z = min(min_z, float(pos[2]))
        min_gap = min(min_gap, float(np.linalg.norm(positions[0] - positions[1])))

    if not args.no_video:
        for camera in cameras.values():
            camera.stop_recording()

    print(f"左腕の最大関節移動量: {peak['left']:.3f} rad")
    print(f"右腕の最大関節移動量: {peak['right']:.3f} rad")
    print(f"グリッパ間隔の最小: {min_gap:.3f} m")
    print(f"グリッパの最低高さ: {min_z:.3f} m")
    if not args.no_video:
        print(f"映像: {args.output}")

    moved = peak["left"] > 0.4 and peak["right"] > 0.4
    apart = min_gap > 0.08
    above = min_z > 0.02
    finite = all(np.isfinite(peak[name]) for name in peak) and np.isfinite(min_gap) and np.isfinite(min_z)
    if not (moved and apart and above and finite):
        raise SystemExit("双腕がぶつからずに動けませんでした。")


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
