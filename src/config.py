import taichi as ti
GRID_W = 20
GRID_H = 20
MASS = 1.0
GRAVITY = ti.Vector([0, -9.8, 0])
# 增大阻尼，抑制抖动
DAMPING = 5.0
MAX_VEL = 6.0
# 大幅降低弹簧刚度，避免力爆炸
K_STRUCT = 150.0
K_SHEAR = 100.0
K_BEND = 40.0
SPHERE_CENTER = ti.Vector([0.5, -0.8, 0.0])
SPHERE_RADIUS = 0.3
# 减小步长提升稳定性
DT = 1 / 120
WIN_W, WIN_H = 960, 720