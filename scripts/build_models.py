"""Generate MJCF from bilateral segment definitions. Coordinates in metres."""

from pathlib import Path
import xml.etree.ElementTree as ET


def build(full: bool):
    root = ET.fromstring("""<mujoco>
    <compiler angle="radian" inertiafromgeom="true" inertiagrouprange="0 0"/>
    <option timestep=".004" integrator="implicitfast" iterations="20" cone="elliptic"/>
    <visual>
    <global offwidth="1920" offheight="1080" fovy="38"/>
    <quality shadowsize="2048" offsamples="2"/>
    <rgba haze=".055 .078 .105 1"/>
    <map fogstart="2" fogend="7" znear=".01"/>
    <headlight ambient=".38 .4 .45" diffuse=".47 .47 .48" specular=".22 .22 .22"/>
    </visual>
    <default>
    <joint damping="1.5" armature=".052" axis="0 1 0"/>
    <geom group="0" rgba=".3 .6 1 .6" friction=".88 .005 .001" solref=".012 1" solimp=".9 .95 .002"/>
    <default class="shell"><geom group="1" contype="0" conaffinity="0" mass="0" material="ice"/></default>
    </default>
    <asset>
    <material name="ice" rgba=".84 .89 .94 1" specular=".34" shininess=".48"/>
    <material name="carbon" rgba=".085 .12 .16 1"/>
    <material name="jade" rgba=".13 .93 .72 1" emission=".4"/>
    <material name="floor" rgba=".12 .16 .20 1" reflectance=".09"/>
    <texture type="skybox" builtin="gradient" rgb1=".04 .058 .085" rgb2=".105 .14 .185" width="64" height="384"/>
    </asset>
    <worldbody>
    <light pos="-2 -3 5" dir=".4 .5 -1" type="directional" diffuse=".68 .67 .65"/>
    <light pos="1 3 3" dir="0 -1 -.6" type="directional" castshadow="false" diffuse=".26 .4 .5"/>
    <geom name="ground" type="plane" size="0 0 .1" material="floor" group="2" priority="1"/>
    </worldbody>
    <actuator/>
    </mujoco>""")
    world = root.find("worldbody")
    for i in range(12):
        ET.SubElement(
            world,
            "geom",
            name=f"block{i}",
            type="box",
            size=".16 2 .06",
            pos=f"{1 + i * 0.32} 0 -2",
            group="2",
            material="floor",
        )

    def body(parent, name, pos):
        return ET.SubElement(parent, "body", name=name, pos=pos)

    def geom(b, kind, size, pos, m=None, mat="ice", **extra):
        opts = {"mass": str(m)} if m else {"class": "shell", "material": mat}
        ET.SubElement(b, "geom", type=kind, size=size, pos=pos, **opts, **extra)

    def hinge(b, name, limits, kp, kd, limit, axis="0 1 0"):
        ET.SubElement(b, "joint", name=name, range=limits, axis=axis)
        ET.SubElement(
            root.find("actuator"),
            "position",
            name=name,
            joint=name,
            kp=str(kp),
            kv=str(kd),
            forcerange=f"-{limit} {limit}",
        )

    base = body(world, "pelvis", "0 0 .932")
    if full:
        ET.SubElement(base, "freejoint")
    else:
        for i, axis in enumerate(["1 0 0", "0 0 1", "0 1 0"]):
            ET.SubElement(
                base,
                "joint",
                name=("x", "z", "pitch")[i],
                type="slide" if i < 2 else "hinge",
                axis=axis,
                damping="0",
                armature="0",
            )
    geom(base, "ellipsoid", ".112 .177 .1", "0 0 .03", 10)
    geom(base, "ellipsoid", ".116 .18 .11", "0 0 .03", mat="carbon")
    geom(base, "ellipsoid", ".119 .176 .084", ".01 0 .046")
    chest = body(base, "chest", "0 0 .146")
    if full:
        hinge(chest, "spine", "-.52 .42", 300, 24, 130)
        hinge(chest, "bend", "-.45 .45", 260, 22, 110, "1 0 0")
        hinge(chest, "yaw", "-.62 .62", 150, 15, 85, "0 0 1")
    geom(chest, "capsule", ".126 .122", "0 0 .202", 25 if full else 32)
    for z in [0, 0.054, 0.108]:
        geom(chest, "ellipsoid", ".102 .119 .063", f"0 0 {z}", mat="carbon")
    geom(chest, "ellipsoid", ".132 .19 .194", "0 0 .233")
    geom(chest, "ellipsoid", ".129 .218 .116", ".013 0 .295")
    geom(chest, "box", ".009 .048 .009", ".143 0 .298", mat="jade")
    geom(chest, "capsule", ".056 .06", "0 0 .423", mat="carbon")
    geom(chest, "sphere", ".11", "0 0 .544", 5)
    geom(chest, "ellipsoid", ".118 .108 .145", ".01 0 .55")
    geom(chest, "ellipsoid", ".106 .109 .079", ".035 0 .56", mat="carbon")
    geom(chest, "ellipsoid", ".07 .092 .008", ".073 0 .568", mat="jade")
    for side, s in [("left", 1), ("right", -1)]:

        def hub(b, r):
            for scale, offset, mat in [(1, 0, "carbon"), (0.68, 0.81, "ice"), (0.36, 0.96, "jade")]:
                geom(
                    b,
                    "cylinder",
                    f"{r * scale} {r * (0.8 if offset == 0 else 0.09)}",
                    f"0 {s * r * offset} 0",
                    mat=mat,
                    euler="1.5708 0 0",
                )

        thigh = body(base, side + "_thigh", f"0 {s * 0.105} 0")
        hinge(thigh, side + "_hip", "-1.6 .8", 240, 17, 175)
        if full:
            hinge(thigh, side + "_abduction", "-.57 .57", 210, 15, 135, "1 0 0")
            hinge(thigh, side + "_twist", "-.65 .65", 130, 10, 95, "0 0 1")
        leg = body(thigh, side + "_shin", "0 0 -.43")
        hinge(leg, side + "_knee", "-.035 2.37", 205, 14, 145)
        for part, r, m in [(thigh, 0.078, 7.5), (leg, 0.061, 3.5)]:
            geom(part, "capsule", f"{r * 0.86} .14", "0 0 -.21", m)
            hub(part, r)
            geom(part, "capsule", f"{r * 0.71} .158", "0 0 -.217", mat="carbon")
            geom(part, "ellipsoid", f"{r} {r} .181", ".009 0 -.194")
        foot = body(leg, side + "_foot", "0 0 -.42")
        hinge(foot, side + "_ankle", "-.69 .65", 145, 9, 92)
        if full:
            hinge(foot, side + "_roll", "-.42 .42", 105, 8, 66, "1 0 0")
        geom(foot, "box", ".128 .054 .037", ".047 0 -.043", 1.25)
        hub(foot, 0.044)
        geom(foot, "box", ".127 .055 .013", ".047 0 -.067", mat="carbon")
        geom(foot, "ellipsoid", ".135 .058 .044", ".051 0 -.038")
        geom(foot, "box", ".024 .054 .005", "-.049 0 -.054", mat="jade")
        if full:
            arm = body(chest, side + "_arm", f"0 {s * 0.248} .295")
            hinge(arm, side + "_shoulder", "-2.6 1.45", 80, 8, 68)
            hinge(arm, side + "_raise", "-1.65 1.65", 80, 8, 65, "1 0 0")
            fore = body(arm, side + "_forearm", "0 0 -.3")
            hinge(fore, side + "_elbow", "-2.45 .03", 65, 6, 48)
            for part, m in [(arm, 2), (fore, 1.35)]:
                hub(part, 0.052)
                geom(part, "capsule", ".045 .094", "0 0 -.15", m)
                geom(part, "ellipsoid", ".057 .051 .141", "0 0 -.148")
            geom(fore, "sphere", ".055", "0 0 -.325", 0.4)
            geom(fore, "ellipsoid", ".056 .042 .083", "0 0 -.329", mat="carbon")
    ET.indent(root)
    ET.ElementTree(root).write(Path("assets/models") / ("humanoid.xml" if full else "planar.xml"))


if __name__ == "__main__":
    build(False)
    build(True)
