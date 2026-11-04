"""MuJoCo scene: a robot at the centre of a round table, with a head camera that can
face one of five directions. Builds the XML for a given list of items."""
from dataclasses import dataclass
import math

TABLE_TOP = 0.40
TABLE_RADIUS = 1.0
HEAD_Z = 0.95
GRIPPER_HOME = (0.0, -0.25, 0.85)
TRAVEL_Z = 0.70

# Camera directions (degrees, positive = to the robot's left). The horizontal field of
# view is about 34 deg, so small objects are seen from exactly one direction.
DIRECTIONS = {"far_left": 72.0, "left": 36.0, "center": 0.0, "right": -36.0, "far_right": -72.0}

COLORS = {
    "red": (0.85, 0.12, 0.12), "blue": (0.12, 0.30, 0.90), "yellow": (0.95, 0.85, 0.10),
    "orange": (1.00, 0.50, 0.05), "purple": (0.55, 0.20, 0.75), "cyan": (0.10, 0.80, 0.85),
    "pink": (1.00, 0.50, 0.75), "green": (0.15, 0.65, 0.20), "white": (0.95, 0.95, 0.95),
    "grey": (0.45, 0.45, 0.48),
    # only used as distractors in the out-of-distribution (OOD) split
    "magenta": (0.85, 0.10, 0.65), "lime": (0.60, 0.90, 0.15), "brown": (0.45, 0.28, 0.12),
    "navy": (0.10, 0.12, 0.45),
}

CUBE_HALF = 0.02
CYL_RADIUS, CYL_HALF = 0.02, 0.025
BOX_HALF = (0.03, 0.02, 0.015)  # flat box, OOD-only shape
COVER_HALF, COVER_H, COVER_T = 0.055, 0.075, 0.004
CONTAINERS = {  # inner half-width, wall height, colour
    "tray": (0.085, 0.030, "green"),
    "bin": (0.110, 0.045, "white"),
}
FOOTPRINT = {"cube": 0.03, "cylinder": 0.03, "box": 0.04, "cover": 0.07, "tray": 0.10, "bin": 0.125}


@dataclass
class Item:
    id: str        # MuJoCo body name and the id the agent uses, e.g. "o3", "c1", "tray"
    kind: str      # cube | cylinder | cover | tray | bin
    color: str
    xy: tuple

    @property
    def desc(self):
        return f"{self.color} {self.kind}"


def polar(r, deg):
    """Table position at distance r from the robot, at an angle (deg, positive = left)."""
    a = math.radians(deg)
    return (-r * math.sin(a), r * math.cos(a))


def azimuth(xy):
    return math.degrees(math.atan2(-xy[0], xy[1]))


def region_of(xy):
    az = azimuth(xy)
    return min(DIRECTIONS, key=lambda d: abs(DIRECTIONS[d] - az))


def _rgba(color, a=1.0):
    r, g, b = COLORS[color]
    return f"{r} {g} {b} {a}"


def _box_container(inner, wall_h, color, t=0.006):
    rgba = _rgba(color)
    o = inner + t / 2
    g = [f'<geom type="box" size="{inner + t} {inner + t} {t / 2}" pos="0 0 {t / 2}" rgba="{rgba}"/>']
    for s in (-1, 1):
        g.append(f'<geom type="box" size="{t / 2} {inner + t} {wall_h / 2}" pos="{s * o} 0 {wall_h / 2}" rgba="{rgba}"/>')
        g.append(f'<geom type="box" size="{inner} {t / 2} {wall_h / 2}" pos="0 {s * o} {wall_h / 2}" rgba="{rgba}"/>')
    return "\n".join(g)


def _cover():
    h, H, t = COVER_HALF, COVER_H, COVER_T
    rgba = _rgba("grey")
    wh = (H - t) / 2
    g = [f'<geom type="box" size="{h} {h} {t / 2}" pos="0 0 {H - t / 2}" rgba="{rgba}" mass="0.03"/>']
    for s in (-1, 1):
        g.append(f'<geom type="box" size="{t / 2} {h} {wh}" pos="{s * (h - t / 2)} 0 {wh}" rgba="{rgba}" mass="0.02"/>')
        g.append(f'<geom type="box" size="{h - t} {t / 2} {wh}" pos="0 {s * (h - t / 2)} {wh}" rgba="{rgba}" mass="0.02"/>')
    return "\n".join(g)


def item_xml(it: Item):
    x, y = it.xy
    if it.kind in CONTAINERS:
        inner, wall_h, _ = CONTAINERS[it.kind]
        return f'<body name="{it.id}" pos="{x} {y} {TABLE_TOP}">\n{_box_container(inner, wall_h, it.color)}\n</body>'
    if it.kind == "cover":
        return f'<body name="{it.id}" pos="{x} {y} {TABLE_TOP + 0.0005}"><freejoint/>\n{_cover()}\n</body>'
    if it.kind == "cube":
        geom = f'<geom type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" mass="0.05" rgba="{_rgba(it.color)}"/>'
        z = TABLE_TOP + CUBE_HALF + 0.0005
    elif it.kind == "cylinder":
        geom = f'<geom type="cylinder" size="{CYL_RADIUS} {CYL_HALF}" mass="0.05" rgba="{_rgba(it.color)}"/>'
        z = TABLE_TOP + CYL_HALF + 0.0005
    elif it.kind == "box":
        bx, by, bz = BOX_HALF
        geom = f'<geom type="box" size="{bx} {by} {bz}" mass="0.05" rgba="{_rgba(it.color)}"/>'
        z = TABLE_TOP + bz + 0.0005
    else:
        raise ValueError(it.kind)
    return f'<body name="{it.id}" pos="{x} {y} {z}"><freejoint/>{geom}</body>'


def build_xml(items):
    hx, hy, hz = GRIPPER_HOME
    finger = 'type="box" size="0.005 0.012 0.025" rgba=".2 .2 .22 1" contype="0" conaffinity="0"'
    return f"""
<mujoco model="look_remember_act">
  <compiler angle="degree"/>
  <option timestep="0.002"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048"/>
    <headlight ambient=".35 .35 .35" diffuse=".5 .5 .5"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".82 .82 .82" rgb2=".76 .76 .76" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="10 10"/>
  </asset>
  <worldbody>
    <light pos="0.5 -0.5 3" dir="-0.15 0.15 -1" diffuse=".6 .6 .6" castshadow="true"/>
    <geom name="floor" type="plane" size="5 5 .1" material="floor"/>
    <geom name="table" type="cylinder" pos="0 0 {TABLE_TOP / 2}" size="{TABLE_RADIUS} {TABLE_TOP / 2}" rgba=".62 .45 .32 1"/>
    <geom name="pillar" type="cylinder" pos="0 0 {(TABLE_TOP + HEAD_Z) / 2 - 0.03}" size="0.06 {(HEAD_Z - TABLE_TOP) / 2 - 0.03}" rgba=".3 .3 .35 1"/>
    <body name="head" pos="0 0 {HEAD_Z}">
      <joint name="pan" type="hinge" axis="0 0 1" range="-100 100" damping="5"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="1e-3 1e-3 1e-3"/>
      <geom type="box" size="0.07 0.05 0.04" rgba=".25 .25 .3 1" contype="0" conaffinity="0"/>
      <camera name="head_cam" pos="0 0.055 0" euler="50 0 0" fovy="25.8"/>
    </body>
    <camera name="overview" pos="0 -0.2 2.2" xyaxes="1 0 0 0 0.932 0.3625" fovy="45"/>
    <body name="gripper" mocap="true" pos="{hx} {hy} {hz}">
      <geom type="box" size="0.035 0.015 0.008" pos="0 0 0.033" rgba=".2 .2 .22 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.008 0.08" pos="0 0 0.12" rgba=".5 .5 .55 1" contype="0" conaffinity="0"/>
      <geom {finger} pos="0.03 0 0"/>
      <geom {finger} pos="-0.03 0 0"/>
    </body>
    {chr(10).join(item_xml(it) for it in items)}
  </worldbody>
</mujoco>"""
