import taichi as ti
from config import *
from renderer import init_pos, init_vel, init_force, step_explicit, step_semi_implicit, step_implicit_iter, render_mesh

ti.init(arch=ti.cpu)
PI = 3.1415926535

pos = ti.Vector.field(3, ti.f32, shape=(GRID_W, GRID_H))
vel = ti.Vector.field(3, ti.f32, shape=(GRID_W, GRID_H))
force = ti.Vector.field(3, ti.f32, shape=(GRID_W, GRID_H))
quad_cnt = (GRID_W - 1) * (GRID_H - 1)
verts = ti.Vector.field(3, ti.f32, shape=quad_cnt * 4)
indices = ti.field(ti.i32, shape=quad_cnt * 6)

init_pos(pos)
init_vel(vel)
init_force(force)

integrate_mode = 0
paused = False

win = ti.ui.Window("Mass-Spring Cloth Simulation", res=(WIN_W, WIN_H))
canvas = win.get_canvas()
scene = win.get_scene()
camera = ti.ui.Camera()
camera.position(0, 1.2, 2.2)
camera.lookat(0, -0.3, 0)

while win.running:
    gui = win.get_gui()
    gui.text("=== Control Panel ===")
    if gui.button("Explicit Euler (Unstable)"):
        integrate_mode = 0
    if gui.button("Semi-Implicit Euler (Stable)"):
        integrate_mode = 1
    if gui.button("Implicit Iteration (Most Stable)"):
        integrate_mode = 2
    if gui.button("Pause / Resume"):
        paused = not paused
    if gui.button("Reset Cloth"):
        init_pos(pos)
        init_vel(vel)

    if not paused:
        if integrate_mode == 0:
            step_explicit(pos, vel, force)
        elif integrate_mode == 1:
            step_semi_implicit(pos, vel, force)
        else:
            step_implicit_iter(pos, vel, force)

    render_mesh(pos, verts, indices)
    scene.set_camera(camera)
    scene.mesh(verts, indices, color=(0.2, 0.6, 0.9))
    scene.point_light(pos=(1, 2, 2), color=(1.0, 1.0, 1.0))
    canvas.scene(scene)
    win.show()