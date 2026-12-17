"""SDF for VIVID 2 Gz missions: the world (map tiles, sun, people), the drone and the camera rig.

Frames: Gazebo x = east, y = north, z = up. A NED yaw (0 = north, clockwise) is Gazebo yaw pi/2 - yaw.
The drone flies with Gazebo's own MulticopterMotorModel (per rotor) and MulticopterVelocityControl systems;
VIVID 2's Python controller sends it velocity and yaw-rate commands (``vivid2.gz.world``).
The camera rig is a separate, weightless model that ``vivid2.gz.world`` puts at the drone's position with the
gimbal's orientation just before each photo: a perfectly stabilized gimbal, as VIVID 2's Payload camera.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DRONE = "vivid2"  # model name and the velocity controller's namespace
RIG = "vivid2_rig"
PHYSICS_STEP_S = 0.005  # 200 Hz: a 0.02 s control step = 4 steps, a 0.25 s photo = 50
ZOOM_FOVS = (80.0, 40.0, 20.0, 10.0)


def gz_yaw(ned_yaw_deg: float) -> float:
    return math.pi / 2.0 - math.radians(ned_yaw_deg)


def _f(x: float) -> str:
    return f"{x:.6g}"


def _pose(x: float, y: float, z: float, r: float = 0.0, p: float = 0.0, yw: float = 0.0) -> str:
    return f"<pose>{_f(x)} {_f(y)} {_f(z)} {_f(r)} {_f(p)} {_f(yw)}</pose>"


def _rgba(rgb: Sequence[float], a: float = 1.0) -> str:
    return " ".join(_f(c) for c in (*rgb, a))


def _material(rgb: Sequence[float], emissive: Optional[Sequence[float]] = None) -> str:
    em = f"<emissive>{_rgba(emissive)}</emissive>" if emissive else ""
    return (f"<material><ambient>{_rgba(rgb)}</ambient><diffuse>{_rgba(rgb)}</diffuse>"
            f"<specular>0.05 0.05 0.05 1</specular>{em}</material>")


# -- the drone -----------------------------------------------------------------------------------------------------
@dataclass
class DroneParams:
    """A 1.5 kg quadrotor (the mass, inertia and rotor constants of Gazebo's X3 example) with more thrust
    (rotor speed limit 1100 rad/s: about 2.8 times its weight), so it can fly VIVID 2's speeds and turns."""
    mass: float = 1.5
    inertia: Tuple[float, float, float] = (0.0347563, 0.07, 0.0977)
    arm_x: float = 0.13
    arm_y: float = 0.22
    motor_constant: float = 8.54858e-06
    moment_constant: float = 0.016
    max_rot_velocity: float = 1100.0
    # MulticopterVelocityControl gains (what students tune): velocity, attitude, angular rate
    velocity_gain: Tuple[float, float, float] = (2.7, 2.7, 2.7)
    attitude_gain: Tuple[float, float, float] = (2.0, 3.0, 0.15)
    angular_rate_gain: Tuple[float, float, float] = (0.4, 0.52, 0.18)
    max_accel: Tuple[float, float, float] = (5.0, 5.0, 4.0)
    max_velocity: Tuple[float, float, float] = (15.0, 15.0, 6.0)


def drone_sdf(x: float, y: float, z: float, yaw: float, p: DroneParams = DroneParams(), label: int = 0) -> str:
    rotors = [(p.arm_x, -p.arm_y, "ccw", 1), (-p.arm_x, p.arm_y, "ccw", 1), (p.arm_x, p.arm_y, "cw", -1),
              (-p.arm_x, -p.arm_y, "cw", -1)]
    ixx, iyy, izz = p.inertia
    links, joints, motors, cfg = [], [], [], []
    for k, (rx, ry, turn, direction) in enumerate(rotors):
        links.append(
            f"<link name='rotor_{k}'>{_pose(rx, ry, 0.023)}"
            "<inertial><mass>0.005</mass><inertia><ixx>9.75e-07</ixx><iyy>0.000273104</iyy><izz>0.000274004</izz>"
            "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
            "<visual name='v'><geometry><cylinder><radius>0.12</radius><length>0.006</length></cylinder></geometry>"
            f"{_material((0.15, 0.15, 0.15))}<transparency>0.5</transparency></visual></link>")
        joints.append(f"<joint name='rotor_{k}_joint' type='revolute'><child>rotor_{k}</child><parent>base_link</parent>"
                      "<axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>")
        motors.append(
            "<plugin filename='gz-sim-multicopter-motor-model-system' name='gz::sim::systems::MulticopterMotorModel'>"
            f"<robotNamespace>{DRONE}</robotNamespace><jointName>rotor_{k}_joint</jointName>"
            f"<linkName>rotor_{k}</linkName><turningDirection>{turn}</turningDirection>"
            "<timeConstantUp>0.0125</timeConstantUp><timeConstantDown>0.025</timeConstantDown>"
            f"<maxRotVelocity>{_f(p.max_rot_velocity)}</maxRotVelocity><motorConstant>{_f(p.motor_constant)}</motorConstant>"
            f"<momentConstant>{_f(p.moment_constant)}</momentConstant>"
            f"<commandSubTopic>gazebo/command/motor_speed</commandSubTopic><actuator_number>{k}</actuator_number>"
            "<rotorDragCoefficient>8.06428e-05</rotorDragCoefficient><rollingMomentCoefficient>1e-06</rollingMomentCoefficient>"
            f"<motorSpeedPubTopic>motor_speed/{k}</motorSpeedPubTopic><rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>"
            "<motorType>velocity</motorType></plugin>")
        cfg.append(f"<rotor><jointName>rotor_{k}_joint</jointName><forceConstant>{_f(p.motor_constant)}</forceConstant>"
                   f"<momentConstant>{_f(p.moment_constant)}</momentConstant><direction>{direction}</direction></rotor>")
    v3 = lambda t: " ".join(_f(c) for c in t)  # noqa: E731
    label_plugin = (f"<plugin filename='gz-sim-label-system' name='gz::sim::systems::Label'><label>{label}</label></plugin>"
                    if label else "")
    return (
        f"<model name='{DRONE}'>{_pose(x, y, z, 0, 0, yaw)}"
        "<link name='base_link'>"
        f"<inertial><mass>{_f(p.mass)}</mass><inertia><ixx>{_f(ixx)}</ixx><iyy>{_f(iyy)}</iyy><izz>{_f(izz)}</izz>"
        "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
        "<collision name='c'><geometry><box><size>0.47 0.47 0.11</size></box></geometry></collision>"
        f"<visual name='body'><geometry><box><size>0.22 0.12 0.08</size></box></geometry>{_material((0.85, 0.85, 0.85))}</visual>"
        f"<visual name='arm1'><pose>0 0 0 0 0 1.0304</pose><geometry><box><size>0.50 0.025 0.02</size></box></geometry>{_material((0.1, 0.1, 0.1))}</visual>"
        f"<visual name='arm2'><pose>0 0 0 0 0 -1.0304</pose><geometry><box><size>0.50 0.025 0.02</size></box></geometry>{_material((0.1, 0.1, 0.1))}</visual>"
        f"<visual name='nose'><pose>0.12 0 0 0 0 0</pose><geometry><box><size>0.04 0.10 0.05</size></box></geometry>{_material((0.9, 0.2, 0.1))}</visual>"
        "</link>" + "".join(links) + "".join(joints) + "".join(motors) +
        "<plugin filename='gz-sim-multicopter-control-system' name='gz::sim::systems::MulticopterVelocityControl'>"
        f"<robotNamespace>{DRONE}</robotNamespace><commandSubTopic>gazebo/command/twist</commandSubTopic>"
        "<enableSubTopic>enable</enableSubTopic><comLinkName>base_link</comLinkName>"
        f"<velocityGain>{v3(p.velocity_gain)}</velocityGain><attitudeGain>{v3(p.attitude_gain)}</attitudeGain>"
        f"<angularRateGain>{v3(p.angular_rate_gain)}</angularRateGain>"
        f"<maximumLinearAcceleration>{v3(p.max_accel)}</maximumLinearAcceleration>"
        f"<maximumLinearVelocity>{v3(p.max_velocity)}</maximumLinearVelocity>"
        f"<rotorConfiguration>{''.join(cfg)}</rotorConfiguration></plugin>" + label_plugin + "</model>")


# -- the camera rig ------------------------------------------------------------------------------------------------
@dataclass
class RigCamera:
    name: str  # topic suffix, e.g. rgb80
    kind: str  # camera | depth_camera | segmentation
    fov_deg: float
    width: int
    height: int
    trigger: str  # trigger topic suffix
    far_m: float = 2000.0


def rig_cameras(width: int, height: int, fovs: Sequence[float] = ZOOM_FOVS, far_m: float = 2000.0) -> List[RigCamera]:
    """An RGB, a depth and a segmentation camera for each zoom step; each zoom step has its own trigger."""
    cams = []
    for fov in fovs:
        k = f"{int(round(fov))}"
        cams += [RigCamera(f"rgb{k}", "camera", fov, width, height, f"z{k}", far_m),
                 RigCamera(f"depth{k}", "depth_camera", fov, width, height, f"z{k}", far_m),
                 RigCamera(f"seg{k}", "segmentation", fov, width, height, f"z{k}", far_m)]
    return cams


def camera_topic(cam: RigCamera) -> str:
    return f"/vivid2/cam/{cam.name}"


def trigger_topic(suffix: str) -> str:
    return f"/vivid2/trigger/{suffix}"


def rig_sdf(cams: Sequence[RigCamera], x: float = 0.0, y: float = 0.0, z: float = 0.0) -> str:
    sensors = []
    for c in cams:
        extra = "<segmentation_type>semantic</segmentation_type>" if c.kind == "segmentation" else ""
        fmt = "<format>R8G8B8</format>" if c.kind == "camera" else ""
        sensors.append(
            f"<sensor name='{c.name}' type='{c.kind}'><topic>{camera_topic(c)}</topic>"
            f"<camera><triggered>true</triggered><trigger_topic>{trigger_topic(c.trigger)}</trigger_topic>{extra}"
            f"<horizontal_fov>{_f(math.radians(c.fov_deg))}</horizontal_fov>"
            f"<image><width>{c.width}</width><height>{c.height}</height>{fmt}</image>"
            f"<clip><near>0.2</near><far>{_f(c.far_m)}</far></clip></camera>"
            "<always_on>1</always_on><update_rate>1000</update_rate><visualize>false</visualize></sensor>")
    return (f"<model name='{RIG}'>{_pose(x, y, z)}<link name='link'><gravity>false</gravity>"
            "<inertial><mass>0.01</mass><inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz>"
            "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
            + "".join(sensors) + "</link></model>")


# -- people and things ---------------------------------------------------------------------------------------------
JACKETS = {"red": (0.62, 0.06, 0.05), "yellow": (0.85, 0.66, 0.05), "blue": (0.06, 0.16, 0.50),
           "green": (0.10, 0.30, 0.10), "black": (0.05, 0.05, 0.06), "orange": (0.85, 0.30, 0.04)}


def person_proxy_sdf(name: str, x: float, y: float, z: float, yaw: float, pose: str, jacket: Sequence[float],
                     label: int) -> str:
    """A person made of boxes, the right size for each pose: for tools/gz/probe.py (missions use vivid2.gz.people)."""
    pants, skin = (0.12, 0.13, 0.18), (0.80, 0.62, 0.50)
    if pose in ("lying",):
        parts = [((0.0, 0.0, 0.13), (0.55, 0.38, 0.24), jacket), ((-0.70, 0.0, 0.10), (0.85, 0.30, 0.18), pants),
                 ((0.45, 0.0, 0.12), (0.22, 0.20, 0.22), skin)]
    elif pose in ("sitting", "crouching"):
        parts = [((0.0, 0.0, 0.55), (0.28, 0.40, 0.55), jacket), ((0.25, 0.0, 0.20), (0.50, 0.32, 0.30), pants),
                 ((0.0, 0.0, 0.95), (0.20, 0.18, 0.24), skin)]
    else:  # standing, waving
        parts = [((0.0, 0.0, 1.20), (0.26, 0.42, 0.62), jacket), ((0.0, 0.0, 0.45), (0.22, 0.32, 0.90), pants),
                 ((0.0, 0.0, 1.62), (0.20, 0.18, 0.24), skin)]
        if pose == "waving":
            parts.append(((0.0, 0.30, 1.80), (0.10, 0.10, 0.60), jacket))
    vis = "".join(f"<visual name='p{k}'>{_pose(*c)}<geometry><box><size>{_f(s[0])} {_f(s[1])} {_f(s[2])}</size></box>"
                  f"</geometry>{_material(rgb)}</visual>" for k, (c, s, rgb) in enumerate(parts))
    return (f"<model name='{name}'><static>true</static>{_pose(x, y, z, 0, 0, yaw)}<link name='link'>{vis}</link>"
            f"<plugin filename='gz-sim-label-system' name='gz::sim::systems::Label'><label>{label}</label></plugin></model>")


def mesh_model_sdf(name: str, obj_uri: str, label: int = 0, cast_shadows: bool = True) -> str:
    label_plugin = (f"<plugin filename='gz-sim-label-system' name='gz::sim::systems::Label'><label>{label}</label></plugin>"
                    if label else "")
    return (f"<model name='{name}'><static>true</static><link name='link'><visual name='v'>"
            f"<cast_shadows>{'true' if cast_shadows else 'false'}</cast_shadows>"
            f"<geometry><mesh><uri>{obj_uri}</uri></mesh></geometry></visual></link>{label_plugin}</model>")


def placed_mesh_sdf(name: str, uri: str, x: float, y: float, z: float, yaw: float, label: int = 0) -> str:
    """A static mesh model placed at (x, y, z) turned by ``yaw`` (a person), labelled for segmentation."""
    label_plugin = (f"<plugin filename='gz-sim-label-system' name='gz::sim::systems::Label'><label>{label}</label></plugin>"
                    if label else "")
    return (f"<model name='{name}'><static>true</static>{_pose(x, y, z, 0.0, 0.0, yaw)}<link name='link'>"
            f"<visual name='v'><geometry><mesh><uri>{uri}</uri></mesh></geometry></visual></link>{label_plugin}</model>")


def pad_sdf(x: float, y: float, z: float, size: float = 3.0) -> str:
    """The launch pad: the only collision in the world (with the drone's body), so the drone can sit and land."""
    return (f"<model name='pad'><static>true</static>{_pose(x, y, z - 0.05)}<link name='link'>"
            f"<collision name='c'><geometry><box><size>{_f(size)} {_f(size)} 0.1</size></box></geometry></collision>"
            f"<visual name='v'><geometry><box><size>{_f(size)} {_f(size)} 0.1</size></box></geometry>"
            f"{_material((0.35, 0.35, 0.37))}</visual></link></model>")


# -- light ---------------------------------------------------------------------------------------------------------
def sun_direction(elev_deg: float, azim_deg: float) -> Tuple[float, float, float]:
    """The direction sunlight travels (Gazebo frame) for the sun at ``elev`` above the horizon and ``azim``
    clockwise from north."""
    el, az = math.radians(elev_deg), math.radians(azim_deg)
    to_sun = (math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el))  # x east, y north, z up
    return (-to_sun[0], -to_sun[1], -to_sun[2])


def _daylight(elev_deg: float) -> float:
    """0 at the horizon to 1 from 35 degrees up."""
    return min(1.0, math.sin(math.radians(max(elev_deg, 1.0))) / math.sin(math.radians(35.0)))


def sky_rgb(elev_deg: float) -> Tuple[float, float, float]:
    """The sky's colour (also the fog's) for the sun at ``elev_deg``."""
    k = _daylight(elev_deg)
    return (0.45 + 0.25 * k, 0.55 + 0.25 * k, 0.70 + 0.2 * k)


def _light_levels(elev_deg: float) -> Tuple[Tuple[float, float, float], float]:
    """The sun's colour and the ambient level, before exposure: warm and dim near the horizon."""
    k = _daylight(max(elev_deg, 1.0))
    warm = (1.0, 0.80 + 0.15 * k, 0.62 + 0.33 * k)
    return tuple(min(1.0, (0.35 + 0.65 * k) * c) for c in warm), 0.18 + 0.27 * k


def exposure(elev_deg: float, sunlit_share: float = 0.5) -> float:
    """A camera's exposure for the sun at ``elev_deg``: the ground (half of it in the sun) is as bright as with
    the sun at 60 degrees, up to 3x. Like VIVID 2's auto exposure: a photo at 17:00 is not a dark photo (and
    a person's contrast, Lite's, does not depend on the time of day)."""

    def irradiance(el: float) -> float:
        sun, amb = _light_levels(el)
        return amb + sunlit_share * float(np.mean(sun)) * math.sin(math.radians(max(el, 1.0)))

    return float(np.clip(irradiance(60.0) / irradiance(elev_deg), 1.0, 3.0))


def camera_gain(elev_deg: float) -> float:
    """The rest of the exposure, applied to each photo's pixels: Gazebo's ambient light brightens a scene less
    than in proportion, so with a low sun ``exposure`` alone leaves the photo dark. Fitted on renders of a forest
    as dense as ForestTaiwan's (mean brightness at 9.6, 23, 42 and 58 degrees, 2026-12-16)."""
    return float(np.clip((math.sin(math.radians(58.0)) / math.sin(math.radians(max(elev_deg, 5.0)))) ** (1.0 / 3.0),
                         1.0, 2.0))


def light_sdf(elev_deg: float, azim_deg: float, shadows: bool = True) -> Tuple[str, str]:
    """(scene, light) SDF for the sun: warm and dim near the horizon, with the exposure (``exposure``) applied
    to the sun and the ambient light."""
    el = max(elev_deg, 1.0)
    diffuse, ambient = _light_levels(el)
    ex = exposure(el)
    ambient = min(0.95, ambient * ex)
    sky = sky_rgb(el)
    d = sun_direction(el, azim_deg)
    scene = (f"<scene><ambient>{_f(ambient)} {_f(ambient)} {_f(min(1.0, ambient * 1.05))} 1</ambient>"
             f"<background>{_rgba(sky)}</background><grid>false</grid><shadows>{'true' if shadows else 'false'}</shadows></scene>")
    light = (f"<light type='directional' name='sun'><cast_shadows>{'true' if shadows else 'false'}</cast_shadows>"
             f"<intensity>{_f(ex)}</intensity>"
             f"<pose>0 0 1000 0 0 0</pose><diffuse>{_rgba(diffuse)}</diffuse><specular>0.1 0.1 0.1 1</specular>"
             f"<direction>{_f(d[0])} {_f(d[1])} {_f(d[2])}</direction></light>")
    return scene, light


# -- the world -----------------------------------------------------------------------------------------------------
def world_sdf(name: str, models: Sequence[str], elev_deg: float = 55.0, azim_deg: float = 150.0, shadows: bool = True,
              render_engine: str = "ogre2", wind_ne: Tuple[float, float] = (0.0, 0.0)) -> str:
    scene, light = light_sdf(elev_deg, azim_deg, shadows)
    wind = ""
    if any(wind_ne):
        wind = (f"<wind><linear_velocity>{_f(wind_ne[1])} {_f(wind_ne[0])} 0</linear_velocity></wind>"
                "<plugin filename='gz-sim-wind-effects-system' name='gz::sim::systems::WindEffects'>"
                "<force_approximation_scaling_factor>0.3</force_approximation_scaling_factor></plugin>")
    return (
        "<?xml version='1.0'?><sdf version='1.9'>"
        f"<world name='{name}'>"
        f"<physics name='p' type='ignored'><max_step_size>{_f(PHYSICS_STEP_S)}</max_step_size>"
        "<real_time_factor>0</real_time_factor><real_time_update_rate>0</real_time_update_rate></physics>"
        "<plugin filename='gz-sim-physics-system' name='gz::sim::systems::Physics'></plugin>"
        "<plugin filename='gz-sim-scene-broadcaster-system' name='gz::sim::systems::SceneBroadcaster'></plugin>"
        f"<plugin filename='gz-sim-sensors-system' name='gz::sim::systems::Sensors'><render_engine>{render_engine}</render_engine></plugin>"
        f"{scene}{light}{wind}" + "".join(models) + "</world></sdf>")


def write_world(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
