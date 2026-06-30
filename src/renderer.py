import taichi as ti
from config import *
vec3 = ti.types.vector(3, ti.f32)

@ti.func
def compute_forces_on(i: ti.i32, j: ti.i32, pos: ti.template(), vel: ti.template(), force: ti.template()):
    f_grav = MASS * GRAVITY
    ti.atomic_add(force[i, j], f_grav)
    f_damp = -DAMPING * vel[i, j]
    ti.atomic_add(force[i, j], f_damp)

    # 结构弹簧
    ni, nj = i - 1, j
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = 0.05
        f_spring = -K_STRUCT * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)
    ni, nj = i + 1, j
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = 0.05
        f_spring = -K_STRUCT * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)
    ni, nj = i, j - 1
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = 0.05
        f_spring = -K_STRUCT * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)
    ni, nj = i, j + 1
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = 0.05
        f_spring = -K_STRUCT * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)

    # 剪切弹簧
    ni, nj = i - 1, j - 1
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = ti.sqrt(2) * 0.05
        f_spring = -K_SHEAR * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)
    ni, nj = i - 1, j + 1
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = ti.sqrt(2) * 0.05
        f_spring = -K_SHEAR * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)
    ni, nj = i + 1, j - 1
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = ti.sqrt(2) * 0.05
        f_spring = -K_SHEAR * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)
    ni, nj = i + 1, j + 1
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = ti.sqrt(2) * 0.05
        f_spring = -K_SHEAR * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)

    # 弯曲弹簧
    ni, nj = i - 2, j
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = 0.10
        f_spring = -K_BEND * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)
    ni, nj = i + 2, j
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = 0.10
        f_spring = -K_BEND * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)
    ni, nj = i, j - 2
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = 0.10
        f_spring = -K_BEND * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)
    ni, nj = i, j + 2
    if 0 <= ni < GRID_W and 0 <= nj < GRID_H:
        dist = pos[i,j] - pos[ni,nj]
        rest_len = 0.10
        f_spring = -K_BEND * (dist.norm() - rest_len) * dist.normalized()
        ti.atomic_add(force[i,j], f_spring)

@ti.func
def clamp_velocity(v: vec3) -> vec3:
    v_norm = v.norm()
    if v_norm > MAX_VEL:
        v = v / v_norm * MAX_VEL
    return v

@ti.kernel
def init_pos(pos: ti.template()):
    for i, j in pos:
        pos[i,j] = ti.Vector([i * 0.05 - 0.5, 0.8, j * 0.05 - 0.5])

@ti.kernel
def init_vel(vel: ti.template()):
    for i, j in vel:
        vel[i,j] = ti.Vector([0,0,0])

@ti.kernel
def init_force(force: ti.template()):
    for i, j in force:
        force[i,j] = ti.Vector([0,0,0])

# 显式欧拉
@ti.kernel
def step_explicit(pos: ti.template(), vel: ti.template(), force: ti.template()):
    for i, j in pos:
        force[i,j] = ti.Vector([0,0,0])
        compute_forces_on(i, j, pos, vel, force)
        # 固定顶部两行，完全锁死坐标，禁止漂移
        if j >= GRID_H - 2:
            vel[i,j] = ti.Vector([0,0,0])
            continue
        vel[i,j] += DT * force[i,j] / MASS
        vel[i,j] = clamp_velocity(vel[i,j])
        pos[i,j] += DT * vel[i,j]
        # 球体碰撞
        diff = pos[i,j] - SPHERE_CENTER
        diff_len = diff.norm()
        if diff_len < SPHERE_RADIUS:
            pos[i,j] = SPHERE_CENTER + diff / diff_len * SPHERE_RADIUS
        # 新增：位置硬边界，防止飞出视野爆炸
        pos[i,j].x = ti.max(-2.0, ti.min(2.0, pos[i,j].x))
        pos[i,j].y = ti.max(-2.0, ti.min(2.0, pos[i,j].y))
        pos[i,j].z = ti.max(-2.0, ti.min(2.0, pos[i,j].z))

# 半隐式欧拉（稳定性远高于显式，优先使用）
@ti.kernel
def step_semi_implicit(pos: ti.template(), vel: ti.template(), force: ti.template()):
    for i, j in pos:
        force[i,j] = ti.Vector([0,0,0])
        compute_forces_on(i, j, pos, vel, force)
        if j >= GRID_H - 2:
            vel[i,j] = ti.Vector([0,0,0])
            continue
        vel[i,j] += DT * force[i,j] / MASS
        vel[i,j] = clamp_velocity(vel[i,j])
        pos[i,j] += DT * vel[i,j]
        diff = pos[i,j] - SPHERE_CENTER
        diff_len = diff.norm()
        if diff_len < SPHERE_RADIUS:
            pos[i,j] = SPHERE_CENTER + diff / diff_len * SPHERE_RADIUS
        # 位置边界约束
        pos[i,j].x = ti.max(-2.0, ti.min(2.0, pos[i,j].x))
        pos[i,j].y = ti.max(-2.0, ti.min(2.0, pos[i,j].y))
        pos[i,j].z = ti.max(-2.0, ti.min(2.0, pos[i,j].z))

# 隐式迭代（最稳定，几乎不会抖动）
@ti.kernel
def step_implicit_iter(pos: ti.template(), vel: ti.template(), force: ti.template()):
    for i, j in pos:
        force[i,j] = ti.Vector([0,0,0])
        compute_forces_on(i, j, pos, vel, force)
        if j >= GRID_H - 2:
            vel[i,j] = ti.Vector([0,0,0])
            continue
        vel[i,j] = (vel[i,j] + DT * force[i,j] / MASS) / (1 + DAMPING * DT / MASS)
        vel[i,j] = clamp_velocity(vel[i,j])
        pos[i,j] += DT * vel[i,j]
        diff = pos[i,j] - SPHERE_CENTER
        diff_len = diff.norm()
        if diff_len < SPHERE_RADIUS:
            pos[i,j] = SPHERE_CENTER + diff / diff_len * SPHERE_RADIUS
        # 位置边界约束
        pos[i,j].x = ti.max(-2.0, ti.min(2.0, pos[i,j].x))
        pos[i,j].y = ti.max(-2.0, ti.min(2.0, pos[i,j].y))
        pos[i,j].z = ti.max(-2.0, ti.min(2.0, pos[i,j].z))

@ti.kernel
def render_mesh(pos: ti.template(), verts: ti.template(), indices: ti.template()):
    idx = 0
    for i in range(GRID_W - 1):
        for j in range(GRID_H - 1):
            verts[idx * 4 + 0] = pos[i, j]
            verts[idx * 4 + 1] = pos[i+1, j]
            verts[idx * 4 + 2] = pos[i+1, j+1]
            verts[idx * 4 + 3] = pos[i, j+1]
            indices[idx*6 + 0] = idx*4 + 0
            indices[idx*6 + 1] = idx*4 + 1
            indices[idx*6 + 2] = idx*4 + 2
            indices[idx*6 + 3] = idx*4 + 0
            indices[idx*6 + 4] = idx*4 + 2
            indices[idx*6 + 5] = idx*4 + 3
            idx += 1