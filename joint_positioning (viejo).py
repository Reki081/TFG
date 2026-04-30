import numpy as np
import json
from dataclasses import dataclass, field, InitVar
from typing import ClassVar
from pathlib import Path 
import re
import os
import open3d as o3d
import logging
import argparse as arg

# Workaround for Linux setups where Open3D windows appear transparent due to GPU/compositor issues.
if os.name == "posix":
    os.environ.setdefault("OPEN3D_CPU_RENDERING", "true")

 
ptype = np.dtype ([('x', np.float32), ('y', np.float32),('z', np.float32)])

ntype = np.dtype ([('nx', np.float32),('ny', np.float32),('nz', np.float32)])

ctype = np.dtype ([('r', np.uint8), ('g', np.uint8), ('b', np.uint8)])

pntype = np.dtype(ptype.descr + ntype.descr)

dtype = np.dtype(ptype.descr+ ntype.descr + ctype.descr)

alfa = 0.35

colormap: dict[str,tuple[np.uint8,np.uint8,np.uint8]]= {

    "pie izq":(76,134,26),
    "pie der":(129,0,50),
    "gemelo izq":(152,78,163),
    "gemelo der":(149,192,228),
    "quad izq":(152,200,156),
    "quad der":(243,115,68),
    "cadera":(129,103,106),
    "pecho":(100,143,255),
    "bic izq":(255,176,0),
    "bic der":(158,143,20),
    "ant izq":(243,232,88),
    "ant der":(90,64,210),
    "mano izq":(192,100,119) ,
    "mano der":(228,162,227),
    "cabeza":(210,78,142),
}

color_to_name: dict[tuple[int, int, int], str] = {v: k for k, v in colormap.items()}


def crear_esfera(centro: tuple[float, float, float], radio: float, colorin: tuple[float, float, float] = (0.1, 0.9, 0.9), resolucion: int = 24, alfa = 0.35) -> tuple[o3d.geometry.TriangleMesh, o3d.visualization.rendering.MaterialRecord]:
    if radio <= 0:
        ValueError("El radio de la esfera debe ser mayor que cero.")
    

    buffer = list(colorin)
    
    for i, color in enumerate(buffer):
        buffer[i] = color/255
    buffer.append(alfa)
    color = tuple(buffer)

    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radio, resolution=resolucion)
    mesh.compute_vertex_normals()
    mesh.translate(centro)

    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultLitTransparency"
    material.base_color = color
    material.base_roughness = 0.8
    material.base_metallic = 0.0

    return mesh, material

@dataclass
class cilindro:
    centro: tuple[np.float32,np.float32,np.float32] #centro de la base inferior

@dataclass
class Esfera:
    centro: tuple[np.float32,np.float32,np.float32]
    radio: np.float32
    color: tuple[np.uint8,np.uint8,np.uint8]

    mesh: o3d.geometry.TriangleMesh
    material: o3d.visualization.rendering

    def __post_init__(self):
        if self.radio <= 0:
            print("No se ha podido crear la esfera de ", color_to_name[self.color])
        else:
            self.mesh, self.material = crear_esfera(centro=self.centro, radio=self.radio, colorin=self.color)

@dataclass
class VectorEsferas:
    hitboxes: ClassVar[list[tuple[str,Esfera]]] = []
    articulaciones: ClassVar[list[tuple[str,Esfera]]] = []

@dataclass
class Extremidad:
    n: InitVar[int]
    mask: InitVar[Path]

    data_pos: ClassVar[np.array] = np.empty(0, dtype= ptype)
    data_nor: ClassVar[np.array] = np.empty(0, dtype = ntype)
    data_col: ClassVar[np.array] = np.empty(0, dtype = ctype)

    nombre: str
    posicion: np.ndarray = field(default_factory=lambda: np.empty((0,1),dtype = ptype))
    normales: np.ndarray = field(default_factory=lambda: np.empty((0,1),dtype = ntype))

    hitbox: Esfera = field(init=False)
    hitbox2: object = field(init=False)

    def __post_init__(self, n:int, mask:Path):

        print("Creando", self.nombre)
        
        if (Extremidad.data_col.size == 0):  
            Extremidad.data_col = np.fromfile(mask, dtype= ctype, offset= n * pntype.itemsize)
            print("Creating data_col, size:", self.data_col.size)

        if (Extremidad.data_pos.size == 0):
            Extremidad.data_pos = np.fromfile(mask, dtype= ptype, offset= 0, count = n)
            print("Creating data_pos, size:", self.data_pos.size)

        if (Extremidad.data_nor.size == 0):
            Extremidad.data_nor = np.fromfile(mask, dtype= ntype, offset= n * ptype.itemsize, count = n)
            print("Creating data_nom, size:", self.data_nor.size)
        
        color = colormap[self.nombre]
        indexes = np.where((Extremidad.data_col['r'] == color[0]) & (Extremidad.data_col['g'] == color[1]) & (Extremidad.data_col['b'] == color[2]))[0]
    
        self.positions = Extremidad.data_pos[indexes]
        self.normals = Extremidad.data_nor[indexes]

        centroide = np.array([
            self.positions['x'].mean(),
            self.positions['y'].mean(),
            self.positions['z'].mean(),
        ], dtype=np.float32)
        points = np.stack([
            self.positions['x'],
            self.positions['y'],
            self.positions['z'],
        ], axis=1)
        distances = np.linalg.norm(points - centroide, axis=1)
        radio = np.percentile(distances, 95)

        self.hitbox = Esfera(tuple(centroide.tolist()), radio, colormap[self.nombre], 0, 0)

        VectorEsferas.hitboxes.append((self.nombre, self.hitbox))

        #print("Position",self.positions)
        #print("Normals",self.normals)
    
    def draw(self):
        pass

@dataclass
class Body:
    n: InitVar[int]
    mask: InitVar[Path]
    present: InitVar[list[str]]
    partes: list[Extremidad] = field(default_factory=list)

    def __post_init__(self, n:int, mask:Path, present: list[str]):
        for extremidad in present:
            self.partes.append(Extremidad(n,mask,extremidad))
        print("Instancias de extremidades creadas",len(self.partes))

    def draw(self):
        for extr in self.partes:
            extr.draw()

def extract_colors(n: int, mask: Path) -> list[str]:
    datos = np.fromfile(mask, dtype = ctype, offset = n * pntype.itemsize)
    unique = np.unique(datos)
    present = []

    for color in unique:
        key = tuple(color)
        if key in color_to_name:
            present.append(color_to_name[key])

    return present
        
def locate_joints():
    pass  

def get_bin(path: Path) -> tuple[Path, Path, Path]:

    if not path.exists():
        raise FileNotFoundError(f"Path no existe: {path}")
            
    preds = list(path.glob("*_pred_mhbps_score_*.bin"))  # sin espacio
    mejor = max(preds, key=lambda f: float(re.search(r"score_([\d.]+)\.bin", f.name).group(1)))

    pca   = path / "PCA.bin"

    input = path / "Input (no colors).bin"

    return mejor, pca, input

def parser():
    parser = arg.ArgumentParser(description = "Punto de entrada")
    parser.add_argument ("--dir_in", type = Path, required = True, help = "dir de entrada")
    parser.add_argument ("--dir_out", type = Path, required = False, help = "dir de salida")
    parser.add_argument("--vista",choices=["pc", "esferas", "cilindro + PC", "esferas + PC"], default="ambos", help="Modo de visualizacion: PC, esferas, PC + esferas, PC + cilindros")
    
    args = parser.parse_args()

    return args

def _build_pointcloud() -> tuple[o3d.geometry.PointCloud, np.ndarray]:

    print("data_pos size:", Extremidad.data_pos.size)
    print("data_pos shape:", Extremidad.data_pos.shape)
    print("data_pos[:3]:", Extremidad.data_pos[:3])
    print("data_col size:", Extremidad.data_col.size)

    pcd = o3d.geometry.PointCloud()
    print(Extremidad.data_pos.dtype)
    print(Extremidad.data_pos.shape)

    points = np.stack([
        Extremidad.data_pos['x'],
        Extremidad.data_pos['y'],
        Extremidad.data_pos['z']
    ], axis=1).astype(np.float64)
    colors = np.stack([
        Extremidad.data_col['r'].astype(np.float64),
        Extremidad.data_col['g'].astype(np.float64),
        Extremidad.data_col['b'].astype(np.float64)
    ], axis=1) / 255.0

    valid = np.isfinite(points).all(axis=1) #devuelve una mascara binaria sobre que valores del array es NaN +Inf y -Inf (filtrado de valores correctos)
    points = points[valid]
    colors = colors[valid]

    if points.size == 0:
        raise ValueError("No hay puntos validos para visualizar.")

    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    bbox = pcd.get_axis_aligned_bounding_box()
    center = bbox.get_center()

    return pcd, center

def limpiar_esferas(lista: list[tuple[str, Esfera]]) -> list[tuple[str, Esfera]]:
    lista[:] = [item for item in lista if item[1].radio > 0]
    return lista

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

        mesh, material = crear_esfera(
            centro=center,
            radio=radius,
            colorin=color_rgb,
            resolucion=resolution,
        )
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
        mesh, _ = crear_esfera(
            centro=sphere.centro,
            radio=sphere.radio,
            color=(0.1, 0.9, 0.9, 0.35),
            resolucion=24,
        )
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

def drawPCES(listain: list[tuple[str,Esfera]]):

    lista = limpiar_esferas(listain)

    pcd, center_pc = _build_pointcloud()

    geometries = [
        {"name": "pointcloud", "geometry": pcd},
    ]
    centers = [np.asarray(center_pc, dtype=np.float64)]

    for idx, sphere in lista:
        color_rgb = np.asarray(sphere.color, dtype=np.float64)
        if np.max(color_rgb) > 1.0:
            color_rgb = color_rgb / 255.0

        mesh, material = crear_esfera(
            centro=sphere.centro,
            radio=sphere.radio,
            colorin=tuple(color_rgb.tolist()),
            resolucion=24,
        )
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

        mesh, _ = crear_esfera(
            centro=sphere.centro,
            radio=sphere.radio,
            colorin=tuple(color_rgb.tolist()),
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

def drawPC_Cylinder(
    base_inferior: tuple[float, float, float],
    punto_eje: tuple[float, float, float],
    distancia_bases: float,
    radio: float,
    color_rgb: tuple[int, int, int] = (255, 80, 80),
    resolucion: int = 32,
):
    if radio <= 0 or distancia_bases <= 0:
        raise ValueError("El radio y la distancia entre bases deben ser mayores que cero.")

    base = np.asarray(base_inferior, dtype=np.float64)
    eje_ref = np.asarray(punto_eje, dtype=np.float64) - base
    norm_eje = np.linalg.norm(eje_ref)
    if norm_eje == 0:
        raise ValueError("punto_eje debe ser distinto de base_inferior para definir la direccion del eje.")
    eje_unitario = eje_ref / norm_eje

    pcd, center_pc = _build_pointcloud()

    mesh = o3d.geometry.TriangleMesh.create_cylinder(
        radius=float(radio),
        height=float(distancia_bases),
        resolution=resolucion,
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

    centro_cilindro = base + eje_unitario * (float(distancia_bases) * 0.5)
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

def draw(args):

    for i, esfera in enumerate (VectorEsferas.hitboxes):
        print("Esfera de:", color_to_name[esfera[1].color], "radio:", esfera[1].radio)

    if args.vista == "esferas":
        drawES(VectorEsferas.hitboxes)
    elif args.vista == "pc":
        drawPC()
    elif args.vista == "cilindro":
        drawPC_Cylinder
    else:
        #pass
        drawPCES(VectorEsferas.hitboxes)

def main():
    args = parser()
    mask, pca, input_bin = get_bin(args.dir_in)

    n = int( mask.stat().st_size / dtype.itemsize)
    
    extr_presentes = extract_colors(n,mask)

    print("N puntos en la PC:",n)
    print("Extremidades en extraccion de colores:",len(extr_presentes))

    body = Body(n, mask, extr_presentes)

    limpiar_esferas(VectorEsferas.hitboxes)
    #print ("Esferas:", VectorEsferas.hitboxes)

    draw(args)
        


if __name__ == "__main__":
    main()


