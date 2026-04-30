import open3d as o3d
import numpy as np
from body import *


def draw(args, dict):

    for i, esfera in enumerate (VectorHitbox.hitboxes_esf):
        print("Esfera de:", color_to_name[esfera[1].color], "radio:", esfera[1].radio)

    if args.vista == "esfera + PC":
        drawPC_esfera(VectorHitbox.hitboxes_esf)
    elif args.vista == "pc":
        drawPC()
    elif args.vista == "cilindro + PC":
        drawPC_cilindros(VectorHitbox.hitboxes_cil)
    elif args.vista == "mixta + PC":
        drawPC_figura(VectorHitbox.hitboxes_mxt, dict)
    else:
        #pass
        drawPC_esfera(VectorHitbox.hitboxes_esf)
        drawPC_cilindros(VectorHitbox.hitboxes_cil)
        

def _build_pointcloud() -> tuple[o3d.geometry.PointCloud, np.ndarray]:
    pcd = o3d.geometry.PointCloud()

    points = np.stack([
        Extremidad.data_pos['x'],
        Extremidad.data_pos['y'],
        Extremidad.data_pos['z'],
    ], axis=1).astype(np.float64)

    colors = np.stack([
        Extremidad.data_col['r'].astype(np.float64),
        Extremidad.data_col['g'].astype(np.float64),
        Extremidad.data_col['b'].astype(np.float64),
    ], axis=1) / 255.0

    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    colors = colors[valid]

    if points.size == 0:
        raise ValueError("No hay puntos validos para visualizar.")

    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    center = pcd.get_axis_aligned_bounding_box().get_center()
    return pcd, center

def drawPC():
    pcd, center = _build_pointcloud()

    geometries = [
        {"name": "pointcloud", "geometry": pcd},
    ]
    if hasattr(o3d.visualization, "draw"):
        try:
            o3d.visualization.draw(
                geometries,
                title="Joint Positioning",
                bg_color=(1.0, 1.0, 1.0, 1.0),
                point_size=3,
                lookat=tuple(center.tolist()),
                eye=(center[0], center[1], center[2] + 2.0),
                up=(0.0, -1.0, 0.0),
                show_skybox=False,
            )
            return
        except Exception as e:
            print(f"draw() moderno fallo ({e}), usando Visualizer clasico...")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Joint Positioning", width=1280, height=720)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.point_size = 2.5

    ctr = vis.get_view_control()
    ctr.set_lookat(center)
    ctr.set_front([0.0, 0.0, -1.0])
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_zoom(0.7)

    vis.update_geometry(pcd)
    vis.run()
    vis.destroy_window()

def drawES(lista: list[tuple[str,Esfera]]):
    if not lista:
        print("No hay esferas para dibujar.")
        return

    geometries = []
    centers = []

    for idx, sphere in lista:
        center = sphere.centro
        radius = sphere.radio
        color_rgb = sphere.color
        resolution = 24

        mesh, material = Esfera(centro=center,radio=radius,color = color_rgb,resolucion=resolution).get_mm()

        geometries.append({"name": f"sphere_{idx}", "geometry": mesh, "material": material})
        centers.append(np.asarray(center, dtype=np.float64))

    lookat = np.mean(centers, axis=0) if centers else np.array([0.0, 0.0, 0.0], dtype=np.float64)

    if hasattr(o3d.visualization, "draw"):
        try:
            o3d.visualization.draw(
                geometries,
                title="Spheres",
                bg_color=(0,0,0,1),
                point_size=3,
                lookat=tuple(lookat.tolist()),
                eye=(lookat[0], lookat[1], lookat[2] + 2.0),
                up=(0.0, -1.0, 0.0),
                show_skybox=False,
            )
            return
        except Exception as e:
            print(f"draw() moderno fallo ({e}), usando Visualizer clasico...")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Spheres", width=1280, height=720)

    for _, sphere in lista:
        mesh, _ = Esfera(centro=sphere.centro,radio=sphere.radio,color=(0.1, 0.9, 0.9, 0.35),resolucion=24).get_mm()
        mesh.paint_uniform_color(np.asarray(sphere.color, dtype=np.float64) / 255.0)
        vis.add_geometry(mesh)

    opt = vis.get_render_option()
    opt.background_color = np.array([0,0,0])

    ctr = vis.get_view_control()
    ctr.set_lookat(lookat)
    ctr.set_front([0.0, 0.0, -1.0])
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_zoom(0.7)

    vis.run()
    vis.destroy_window()

def drawPC_esfera(lista: list[tuple[str,Esfera]]):

    pcd, center_pc = _build_pointcloud()

    geometries = [
        {"name": "pointcloud", "geometry": pcd},
    ]
    centers = [np.asarray(center_pc, dtype=np.float64)]

    for idx, sphere in lista:
        color_rgb = np.asarray(sphere.color, dtype=np.float64)
        if np.max(color_rgb) > 1.0:
            color_rgb = color_rgb / 255.0

        mesh, material = Esfera(sphere.centro,sphere.radio,tuple(color_rgb.tolist()),resolucion=24).get_mm()
        geometries.append({"name": f"sphere_{idx}", "geometry": mesh, "material": material})
        centers.append(np.asarray(sphere.centro, dtype=np.float64))

    lookat = np.mean(centers, axis=0) if centers else np.array([0.0, 0.0, 0.0], dtype=np.float64)

    if hasattr(o3d.visualization, "draw"):
        try:
            o3d.visualization.draw(
                geometries,
                title="Pointcloud + Spheres",
                bg_color=(1.0, 1.0, 1.0, 1.0),
                point_size=3,
                lookat=tuple(lookat.tolist()),
                eye=(lookat[0], lookat[1], lookat[2] + 2.0),
                up=(0.0, -1.0, 0.0),
                show_skybox=False,
            )
            return
        except Exception as e:
            print(f"draw() moderno fallo ({e}), usando Visualizer clasico...")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Pointcloud + Spheres", width=1280, height=720)
    vis.add_geometry(pcd)

    for _, sphere in lista:
        color_rgb = np.asarray(sphere.color, dtype=np.float64)
        if np.max(color_rgb) > 1.0:
            color_rgb = color_rgb / 255.0

        mesh, _ = Esfera(
            centro=sphere.centro,
            radio=sphere.radio,
            color=tuple(color_rgb.tolist()),
            resolucion=24,
        )
        mesh.paint_uniform_color(color_rgb)
        vis.add_geometry(mesh)

    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.point_size = 2.5

    ctr = vis.get_view_control()
    ctr.set_lookat(lookat)
    ctr.set_front([0.0, 0.0, -1.0])
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_zoom(0.7)

    vis.run()
    vis.destroy_window()

def _build_cylinder_mesh(
    centro1: tuple[float, float, float],
    centro2: tuple[float, float, float],
    radio: float,
    color_rgb: tuple[int, int, int],
    resolucion: int,
) -> tuple[o3d.geometry.TriangleMesh, o3d.visualization.rendering.MaterialRecord, np.ndarray]:
    if radio <= 0:
        raise ValueError("El radio del cilindro debe ser mayor que cero.")

    base = np.asarray(centro1, dtype=np.float64)
    top = np.asarray(centro2, dtype=np.float64)
    eje_ref = top - base
    altura = np.linalg.norm(eje_ref)
    if altura <= 0:
        raise ValueError("centro2 debe ser distinto de centro1 para definir el cilindro.")

    eje_unitario = eje_ref / altura

    pcd, center_pc = _build_pointcloud()

    mesh = o3d.geometry.TriangleMesh.create_cylinder(
        radius=float(radio),
        height=float(altura),
        resolution=int(resolucion),
    )
    mesh.compute_vertex_normals()

    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(z_axis, eje_unitario), -1.0, 1.0))
    if np.isclose(dot, 1.0):
        rot = np.eye(3)
    elif np.isclose(dot, -1.0):
        rot = o3d.geometry.get_rotation_matrix_from_axis_angle(np.array([np.pi, 0.0, 0.0], dtype=np.float64))
    else:
        axis = np.cross(z_axis, eje_unitario)
        axis = axis / np.linalg.norm(axis)
        angle = np.arccos(dot)
        rot = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)

    mesh.rotate(rot, center=(0.0, 0.0, 0.0))

    centro_cilindro = (base + top) * 0.5
    mesh.translate(centro_cilindro)

    color = np.asarray(color_rgb, dtype=np.float64)
    if np.max(color) > 1.0:
        color = color / 255.0
    mesh.paint_uniform_color(color)

    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultLitTransparency"
    material.base_color = (float(color[0]), float(color[1]), float(color[2]), 0.45)
    material.base_roughness = 0.8
    material.base_metallic = 0.0

    return mesh, material, centro_cilindro

def drawPC_cilindro(
    centro1: tuple[float, float, float],
    centro2: tuple[float, float, float],
    radio: float,
    color_rgb: tuple[int, int, int] = (255, 80, 80),
    resolucion: int = 32,
):
    pcd, center_pc = _build_pointcloud()
    mesh, material, centro_cilindro = _build_cylinder_mesh(
        centro1,
        centro2,
        radio,
        color_rgb,
        resolucion,
    )

    lookat = np.mean(
        [np.asarray(center_pc, dtype=np.float64), centro_cilindro],
        axis=0,
    )

    if hasattr(o3d.visualization, "draw"):
        try:
            o3d.visualization.draw(
                [
                    {"name": "pointcloud", "geometry": pcd},
                    {"name": "cylinder", "geometry": mesh, "material": material},
                ],
                title="Pointcloud + Cylinder",
                bg_color=(1.0, 1.0, 1.0, 1.0),
                point_size=3,
                lookat=tuple(lookat.tolist()),
                eye=(lookat[0], lookat[1], lookat[2] + 2.0),
                up=(0.0, -1.0, 0.0),
                show_skybox=False,
            )
            return
        except Exception as e:
            print(f"draw() moderno fallo ({e}), usando Visualizer clasico...")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Pointcloud + Cylinder", width=1280, height=720)
    vis.add_geometry(pcd)
    vis.add_geometry(mesh)

    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.point_size = 2.5

    ctr = vis.get_view_control()
    ctr.set_lookat(lookat)
    ctr.set_front([0.0, 0.0, -1.0])
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_zoom(0.7)

    vis.run()
    vis.destroy_window()

def drawPC_figura(
    datos: list[tuple[str, object]],
    hitboxmap: dict[str, int],
    radio: float = 1.0,
    color_rgb: tuple[int, int, int] = (255, 80, 80),
    resolucion: int = 32,
):
    pcd, center_pc = _build_pointcloud()

    geometries = [{"name": "pointcloud", "geometry": pcd}]
    centers = [np.asarray(center_pc, dtype=np.float64)]

    for nombre, dato in datos:
        tipo = hitboxmap.get(nombre)
        if tipo is None:
            raise KeyError(f"No existe una entrada en hitboxmap para {nombre!r}.")

        if tipo == 0:
            if not hasattr(dato, "centro"):
                raise AttributeError(f"{nombre!r} está marcado como esfera pero no tiene atributo 'centro'.")

            centro = np.asarray(dato.centro, dtype=np.float64)
            mesh = o3d.geometry.TriangleMesh.create_sphere(radius=float(dato.radio), resolution=int(dato.resolucion))
            mesh.compute_vertex_normals()
            mesh.translate(centro)
            centro_figura = centro
            titulo = "Pointcloud + Sphere"
        elif tipo == 1:
            if not hasattr(dato, "centro1") or not hasattr(dato, "centro2"):
                raise AttributeError(f"{nombre!r} está marcado como cilindro pero no tiene 'centro1' y 'centro2'.")

            mesh, material, centro_figura = _build_cylinder_mesh(
                dato.centro1,
                dato.centro2,
                float(dato.radio),
                getattr(dato, "color", color_rgb),
                int(getattr(dato, "resolucion", resolucion)),
            )
            titulo = "Pointcloud + Cylinder"
        else:
            raise ValueError("hitboxmap solo admite 0 para esfera o 1 para cilindro.")

        color = np.asarray(getattr(dato, "color", color_rgb), dtype=np.float64)
        if np.max(color) > 1.0:
            color = color / 255.0
        mesh.paint_uniform_color(color)

        material = o3d.visualization.rendering.MaterialRecord()
        material.shader = "defaultLitTransparency"
        material.base_color = (float(color[0]), float(color[1]), float(color[2]), 0.45)
        material.base_roughness = 0.8
        material.base_metallic = 0.0

        geometries.append({"name": nombre, "geometry": mesh, "material": material})
        centers.append(np.asarray(centro_figura, dtype=np.float64))

    lookat = np.mean(
        centers,
        axis=0,
    )

    if hasattr(o3d.visualization, "draw"):
        try:
            o3d.visualization.draw(
                geometries,
                title="Pointcloud + Hitboxes",
                bg_color=(1.0, 1.0, 1.0, 1.0),
                point_size=3,
                lookat=tuple(lookat.tolist()),
                eye=(lookat[0], lookat[1], lookat[2] + 2.0),
                up=(0.0, -1.0, 0.0),
                show_skybox=False,
            )
            return
        except Exception as e:
            print(f"draw() moderno fallo ({e}), usando Visualizer clasico...")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Pointcloud + Hitboxes", width=1280, height=720)
    vis.add_geometry(pcd)

    for item in geometries[1:]:
        vis.add_geometry(item["geometry"])

    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.point_size = 2.5

    ctr = vis.get_view_control()
    ctr.set_lookat(lookat)
    ctr.set_front([0.0, 0.0, -1.0])
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_zoom(0.7)

    vis.run()
    vis.destroy_window()

def drawPC_cilindros(lista: list[tuple[str, object]]):
    if not lista:
        print("No hay cilindros para dibujar.")
        return

    pcd, center_pc = _build_pointcloud()
    geometries = [{"name": "pointcloud", "geometry": pcd}]
    centers = [np.asarray(center_pc, dtype=np.float64)]

    for idx, (nombre, cilindro) in enumerate(lista):
        color_rgb = colormap.get(nombre, (255, 80, 80))
        mesh, material, centro_cilindro = _build_cylinder_mesh(
            cilindro.centro1,
            cilindro.centro2,
            cilindro.radio,
            color_rgb,
            32,
        )
        geometries.append({"name": f"cylinder_{idx}", "geometry": mesh, "material": material})
        centers.append(np.asarray(centro_cilindro, dtype=np.float64))

    lookat = np.mean(centers, axis=0)

    if hasattr(o3d.visualization, "draw"):
        try:
            o3d.visualization.draw(
                geometries,
                title="Pointcloud + Cylinders",
                bg_color=(1.0, 1.0, 1.0, 1.0),
                point_size=3,
                lookat=tuple(lookat.tolist()),
                eye=(lookat[0], lookat[1], lookat[2] + 2.0),
                up=(0.0, -1.0, 0.0),
                show_skybox=False,
            )
            return
        except Exception as e:
            print(f"draw() moderno fallo ({e}), usando Visualizer clasico...")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Pointcloud + Cylinders", width=1280, height=720)
    vis.add_geometry(pcd)

    for _, cilindro in lista:
        mesh, _, _ = _build_cylinder_mesh(
            cilindro.centro1,
            cilindro.centro2,
            cilindro.radio,
            colormap.get(_, (255, 80, 80)),
            32,
        )
        vis.add_geometry(mesh)

    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.point_size = 2.5

    ctr = vis.get_view_control()
    ctr.set_lookat(lookat)
    ctr.set_front([0.0, 0.0, -1.0])
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_zoom(0.7)

    vis.run()
    vis.destroy_window()