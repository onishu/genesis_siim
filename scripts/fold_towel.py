#!/usr/bin/env python3
"""台の上のタオルを、ロボット側の端から奥へ半分に折る。

言語指示は使わない。Genesis の布は剛体と摩擦せず、折り目を戻そうとする。
掴む端は指へ固定して運び、置いたら手だけ離す。奥の縁は台に残したままにする。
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
from grasp_towel import (  # noqa: E402
    _finger_dofs,
    _pinch_world,
    _prepare_arm,
    _solve_pinch,
)

# 落ちた布は x=0.35〜0.75。近い端を掴み、奥の半分の上へ置く。
# 指の開閉はリンクの Y。180 度回して下へ向けると、開閉が布の端に沿う。
GRASP_XY = (0.42, 0.00)
PLACE_XY = (0.68, 0.00)
FINGERS_DOWN = np.array([0.0, 1.0, 0.0, 0.0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "fold_towel")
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
        material=gs.materials.Rigid(needs_coup=True, friction=1.0, coup_friction=1.0),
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
        material=gs.materials.PBD.Cloth(
            rho=0.25,
            static_friction=1.0,
            kinetic_friction=0.8,
            bending_compliance=1e-3,
        ),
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

    hover = _solve_pinch(arm, pinch_link, arm_dofs, (GRASP_XY[0], GRASP_XY[1], 0.16), quat=FINGERS_DOWN)
    low = _solve_pinch(arm, pinch_link, arm_dofs, (GRASP_XY[0], GRASP_XY[1], 0.012), quat=FINGERS_DOWN, reset=False)
    lifted = _solve_pinch(arm, pinch_link, arm_dofs, (GRASP_XY[0], GRASP_XY[1], 0.12), quat=FINGERS_DOWN, reset=False)
    carry_goals = []
    for x in np.linspace(GRASP_XY[0], PLACE_XY[0], 5)[1:]:
        carry_goals.append(
            _solve_pinch(arm, pinch_link, arm_dofs, (float(x), 0.0, 0.12), quat=FINGERS_DOWN, reset=False)
        )
    placed = _solve_pinch(arm, pinch_link, arm_dofs, (PLACE_XY[0], PLACE_XY[1], 0.02), quat=FINGERS_DOWN, reset=False)
    clear = _solve_pinch(arm, pinch_link, arm_dofs, (PLACE_XY[0], PLACE_XY[1], 0.08), quat=FINGERS_DOWN, reset=False)
    away = _solve_pinch(arm, pinch_link, arm_dofs, (0.78, 0.0, 0.14), quat=FINGERS_DOWN)
    phases = (
        ("settle", hover, 0.0, 1.0),
        ("approach", hover, 0.0, 1.2),
        ("descend", low, 0.0, 1.0),
        ("close", low, 0.72, 0.6),
        ("lift", lifted, 0.72, 1.0),
        *[("carry", goal, 0.72, 0.7) for goal in carry_goals],
        ("lower", placed, 0.72, 1.2),
        ("press", placed, 0.72, 0.8),
        ("open", placed, 0.0, 0.4),
        ("settle_fold", placed, 0.0, 1.2),
        ("retreat", clear, 0.0, 0.8),
        ("leave", away, 0.0, 1.2),
    )

    record = not args.no_video
    if record:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, camera in cameras.items():
            camera.start_recording(save_to_filename=str(args.output / f"{name}.mp4"), fps=args.fps)

    dt = float(scene.dt)
    rest = None
    held = None
    for name, goal, grip, duration in phases:
        if name == "open" and held is not None:
            towel.set_velocity(0.0)
            scene.sim.pbd_solver.release_particles(held)
            print(f"指から離した粒子: {int(held.shape[0])}")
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
        particles = towel.get_particles_pos().detach().cpu().numpy()
        span = particles.max(axis=0) - particles.min(axis=0)
        marks = np.quantile(particles[:, :2], [0.1, 0.9], axis=0)
        print(f"{name}: 指先 {np.round(pinch, 3)}  広がり {np.round(span, 3)}  中央 {np.round(marks, 3)}")
        if name == "descend":
            rest = particles
            # 粒子間隔は 8 mm。手前と奥の縁を、それぞれ約 2 列分だけ使う。
            order = np.argsort(rest[:, 0])
            edge_local = order[:72]
            stay_local = order[-72:]
            print(
                f"  布の x {rest[:, 0].min():.3f}..{rest[:, 0].max():.3f}  粒子 {rest.shape[0]}  "
                f"端 {edge_local.size} 個  奥の縁 {stay_local.size} 個"
            )
        if name == "close":
            import torch

            offset = int(towel.particle_start)
            held = torch.tensor(edge_local + offset, dtype=torch.int64, device=gs.device)
            stayed = torch.tensor(stay_local + offset, dtype=torch.int64, device=gs.device)
            scene.sim.pbd_solver.fix_particles(stayed)
            scene.sim.pbd_solver.fix_particles_to_link(pinch_link.idx, held)
            print(f"指に固定した粒子: {int(held.shape[0])}")

    if record:
        for camera in cameras.values():
            camera.stop_recording()

    final = towel.get_particles_pos().detach().cpu().numpy()
    span = final.max(axis=0) - final.min(axis=0)
    central = np.quantile(final[:, :2], [0.1, 0.9], axis=0)
    width = central[1] - central[0]
    crossed = float(np.mean(final[edge_local, 0]))
    print(
        f"折り後: 広がり {np.round(span, 3)}  中央の幅 {np.round(width, 3)}  "
        f"掴んだ端の平均 x {crossed:.3f} m  平均高さ {float(np.mean(final[:, 2])):.3f} m"
    )
    if record:
        print(f"映像: {args.output}")
    folded = (
        np.isfinite(final).all()
        and 0.10 < width[0] < 0.22
        and 0.14 < width[1] < 0.32
        and abs(float(np.median(final[:, 1]))) < 0.08
        and float(np.mean(final[:, 2])) < 0.04
        and span[2] < 0.12
        and crossed > 0.55
        and span[0] < 0.50
        and span[1] < 0.55
    )
    if not folded:
        raise SystemExit("タオルを半分に折った状態で置けませんでした。")


if __name__ == "__main__":
    main()
