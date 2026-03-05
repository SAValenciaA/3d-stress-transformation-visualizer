import numpy as np
from math import radians, sqrt
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
from scipy.spatial.transform import Rotation as Rot

# Definine stress tensor values
sigma_x = 1
sigma_y = 1.2
sigma_z = 1.7
tau_xy = -0.6
tau_yz = 0.4
tau_xz = 0.8

stress = np.array([
    [sigma_x, tau_xy , tau_xz],
    [tau_xy, sigma_y, tau_yz],
    [tau_xz, tau_yz, sigma_z],
])

arrows_pos = np.array([[1.2,0,0],[0,1.2,0],[0,0,1.2]])


def init_axes():
    for ax_i in [ax, ax_xy, ax_xz, ax_yz]:
        # set plot limits
        ax_i.clear()
        ax_i.set_xlim([-2, 2])
        ax_i.set_ylim([2, -2])
        ax_i.set_zlim([-2, 2])
        ax_i.set_axis_off()
        ax_i.grid(False)

    ax_yz.set_title("Front View (YZ)", y=-0.10, fontname="DejaVu Sans Mono", fontsize=11)
    ax_xy.set_title("Top View (XY)", y=-0.10, fontname="DejaVu Sans Mono", fontsize=11)
    ax_xz.set_title("Side View (XZ)", y=-0.10, fontname="DejaVu Sans Mono", fontsize=11)

# Drawing stress tensor's vectors in function of
# the rotated coordiantes
def draw_arrows(R = lambda T: T @ np.eye(3)):

    rotated_stress = R(stress)

    for ax_i in [ax, ax_xy, ax_xz, ax_yz]:
        for (x, y, z), (dx, dy, dz) in zip(arrows_pos, rotated_stress):
            ax_i.quiver(x, y, z, dx,dy,dz, color='red')
            ax_i.quiver(x, y, z, dx,0,0, color='blue')
            ax_i.quiver(x, y, z, 0,dy,0, color='blue')
            ax_i.quiver(x, y, z, 0,0,dz, color='blue')

def draw_cube():
    # define cube vertices
    vertices = np.array([[-1, -1, -1],
                         [1, -1, -1],
                         [1, 1, -1],
                         [-1, 1, -1],
                         [-1, -1, 1],
                         [1, -1, 1],
                         [1, 1, 1],
                         [-1, 1, 1]])

    # define edges joining the vertices
    edges = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]


    for ax_i in [ax, ax_xy, ax_xz, ax_yz]:
        for edge in edges:
            ax_i.plot3D(vertices[edge, 0], vertices[edge, 1], vertices[edge, 2], 'black')

def principal_stresses_finder(event):

    # Finding the principal stresses with the eigenvectors
    # Totally normal
    principal_stresses, principal_directions  = np.linalg.eigh(stress)

    # The previews function is not ordered, so it sorts them
    # here
    idx = np.argsort(principal_stresses)[::-1]
    principal_directions = principal_directions[:, idx]

    # the "principal_directions" variable could be pointing
    # in a left handed system, this detects it and flips it
    # because the next functions does not like it
    if np.linalg.det(principal_directions) < 0:
        principal_directions[:,2] *= -1

    # Throught the "principal_direction" variable, it is
    # induced the euler angles using scipy
    rotation = Rot.from_matrix(principal_directions.T)
    alpha, beta, gamma = rotation.as_euler('zyx', degrees=True)

    slider_z.set_val(alpha)
    slider_y.set_val(beta)
    slider_x.set_val(gamma)

def reset(event):
    slider_z.set_val(0)
    slider_y.set_val(0)
    slider_x.set_val(0)

# Stress tensor rotation function
def rotate(var):

    angle_x = np.deg2rad(slider_x.val)
    angle_y = np.deg2rad(slider_y.val)
    angle_z = np.deg2rad(slider_z.val)

    cx, sx = np.cos(angle_x), np.sin(angle_x)
    cy, sy = np.cos(angle_y), np.sin(angle_y)
    cz, sz = np.cos(angle_z), np.sin(angle_z)

    rotx = np.array([[1, 0, 0],
                     [0, cx, -sx],
                     [0, sx,  cx]])


    roty = np.array([[ cy, 0, sy],
                     [ 0, 1, 0],
                     [-sy, 0, cy]])

    rotz = np.array([[cz, -sz, 0],
                     [sz,  cz, 0],
                     [ 0,   0, 1]])
    
    R = lambda T: rotz @ roty @ rotx @ T @ rotx.T @ roty.T @ rotz.T
    init_axes()
    draw_cube()
    draw_arrows(R)

def update(val):
    Ax = slider_x.val
    Ay = slider_y.val
    Az = slider_z.val

    ax_xy.view_init(elev=90, azim=-90, roll=Az)
    ax_xz.view_init(azim=-90, elev=0, roll=Ay)
    ax_yz.view_init(elev=0, azim=0, roll=Ax)

    fig.canvas.draw_idle()

if __name__ == "__main__":

    fig = plt.figure(figsize=(12, 10))
    # fig.canvas.manager.set_window_title("floating")
    
    # ---- GRID LAYOUT ----
    gs = gridspec.GridSpec(
        9, 5,
        height_ratios=[5, 5, 5, 5, 0.5, 0.5, 0.5, 1, 1],
        hspace=0.4,
        wspace=0.1
    )


    # ---- TOP MINI 3D VIEWS ----
    ax_xy = fig.add_subplot(gs[0:2, 0:2], projection='3d')
    ax_yz = fig.add_subplot(gs[2:4, 0:2], projection='3d')
    ax_xz = fig.add_subplot(gs[2:4, 2:], projection='3d')

    for mini_ax in [ax_xy, ax_xz, ax_yz]:
        mini_ax.set_box_aspect([1,1,1])   # make cube proportional
        mini_ax.margins(0)
        mini_ax.set_xlim(-1,1)
        mini_ax.set_ylim(-1,1)
        mini_ax.set_zlim(-1,1)
        mini_ax.xaxis.pane.fill = False
        mini_ax.yaxis.pane.fill = False
        mini_ax.zaxis.pane.fill = False
        mini_ax.grid(False)
        mini_ax.set_proj_type('ortho')

    # ---- MAIN BIG 3D PLOT ----
    ax = fig.add_subplot(gs[0:2, 2:], projection='3d')
    ax.set_proj_type('ortho')

    # ---- SLIDERS (own rows) ----
    ax_x = fig.add_subplot(gs[4, :])
    ax_y = fig.add_subplot(gs[5, :])
    ax_z = fig.add_subplot(gs[6, :])

    slider_x = Slider(ax_x, 'Rotate X', -180, 180, valinit=0)
    slider_y = Slider(ax_y, 'Rotate Y', -180, 180, valinit=0)
    slider_z = Slider(ax_z, 'Rotate Z', -180, 180, valinit=0)

    slider_x.on_changed(update)
    slider_y.on_changed(update)
    slider_z.on_changed(update)

    # Principal Stresses Button
    ax_button_principal = fig.add_subplot(gs[7, :])
    button_principal = Button(ax_button_principal, "Principal Stresses")
    button_principal.on_clicked(principal_stresses_finder)

    # Reset Button
    ax_button_reset = fig.add_subplot(gs[8, :])
    button_reset = Button(ax_button_reset, "Reset")
    button_reset.on_clicked(reset)


    # ---- PINNED VIEWS ----
    ax_xy.view_init(elev=90, azim=-90)   # Top (XY)
    ax_xz.view_init(elev=0, azim=-90)    # Front (XZ)
    ax_yz.view_init(elev=0, azim=0)      # Side (YZ)

    ax_xy.set_title("Top View (XY)")
    ax_xz.set_title("Front View (XZ)")
    ax_yz.set_title("Side View (YZ)")

    # Optional: remove ticks from mini views
    for mini_ax in [ax_xy, ax_xz, ax_yz]:
        mini_ax.set_xticks([])
        mini_ax.set_yticks([])
        mini_ax.set_zticks([])

    init_axes()
    draw_cube()
    draw_arrows()

    anim = animation.FuncAnimation(
        fig,
        rotate,
        frames=np.linspace(0, 2*np.pi, 50),
        interval=50
    )

    plt.show()
