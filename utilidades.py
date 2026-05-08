import numpy as np
import open3d as o3d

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

hitboxmap: dict[str, bool]={ #0->hitbox de esfera 1-> hitbox cilindro

    "pie izq":0,
    "pie der":0,
    "gemelo izq":1,
    "gemelo der":1,
    "quad izq":1,
    "quad der":1,
    "cadera":0,
    "pecho":0, 
    "bic izq":1,
    "bic der":1,
    "ant izq":1,
    "ant der":1,
    "mano izq":0,
    "mano der":0,
    "cabeza":0,
}

adyacentes: dict[str, list[str]] ={

    "pie izq": ["gemelo izq"],
    "pie der": ["gemelo der"],
    "gemelo izq": ["pie izq", "quad izq"],
    "gemelo der": ["pie der", "quad der"],
    "quad izq": ["gemelo izq", "cadera"],
    "quad der": ["gemelo der", "cadera"],
    "cadera": ["gemelo der","gemelo izq", "pecho"],
    "pecho": ["cadera","bic izq", "bic der", "cabeza"], 
    "bic izq": ["pecho","ant izq"],
    "bic der": ["pecho","ant der"],
    "ant izq": ["bic izq","mano izq"],
    "ant der": ["bic der","mano der"],
    "mano izq": ["ant izq"],
    "mano der": ["ant der"],
    "cabeza": ["pecho"],
}

color_to_name: dict[tuple[int, int, int], str] = {v: k for k, v in colormap.items()}
 
ptype = np.dtype ([('x', np.float32), ('y', np.float32),('z', np.float32)])

ntype = np.dtype ([('nx', np.float32),('ny', np.float32),('nz', np.float32)])

ctype = np.dtype ([('r', np.uint8), ('g', np.uint8), ('b', np.uint8)])

pntype = np.dtype(ptype.descr + ntype.descr)

dtype = np.dtype(ptype.descr+ ntype.descr + ctype.descr)

alfa = 0.9

def heatmap()

def PCA(puntos_centrados: np.array):
    cov = np.cov(puntos_centrados.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    axis_direction = eigenvectors[:, -1]  # autovector mayor

    eje_longitudinal = eigenvectors[:, -1]  # mayor autovalor
    eje_ancho        = eigenvectors[:, -2]
    eje_profundidad  = eigenvectors[:,  0]  # menor autovalor

    #print (eigenvalues,eigenvectors)

    return eigenvalues, (eje_longitudinal, eje_ancho, eje_profundidad)

def extremos_eje(centro3d:tuple[np.float32,np.float32,np.float32], longitud:np.float32, media: tuple[np.float32,np.float32,np.float32], direccion: tuple[np.float32,np.float32,np.float32]):
    centro1, centro2 =  media + centro3d + longitud * direccion / 2, media + centro3d - longitud * direccion / 2
    if (centro1[1] > centro2[1]):
        return centro1, centro2
    else:
        return centro2, centro1
    
def estructurado_a_xyz(array_in: np.ndarray) -> np.ndarray:
    return np.stack((array_in['x'].ravel(), array_in['y'].ravel(), array_in['z'].ravel()), axis=1).astype(np.float32, copy=False)

def xyz_a_estructurado(array_in: np.ndarray) -> np.ndarray:
    """Convierte un array (N, 3) de floats a array estructurado con campos x, y, z."""
    array_in = np.asarray(array_in, dtype=np.float32)
    if array_in.ndim != 2 or array_in.shape[1] != 3:
        raise ValueError("array_in debe tener forma (N, 3).")
    
    result = np.empty(len(array_in), dtype=ptype)
    result['x'] = array_in[:, 0]
    result['y'] = array_in[:, 1]
    result['z'] = array_in[:, 2]
    return result

def draw_point_cloud(points: np.ndarray, title: str = "Point Cloud"):
    """Dibuja una nube de puntos en Open3D. Acepta arrays (N, 2) o (N, 3)."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("points debe tener forma (N, 2) o (N, 3).")

    if points.shape[1] == 2:
        zeros = np.zeros((points.shape[0], 1), dtype=np.float32)
        points = np.hstack((points, zeros))

    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    if points.size == 0:
        raise ValueError("No hay puntos validos para visualizar.")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64, copy=False))

    center = pcd.get_axis_aligned_bounding_box().get_center()

    if hasattr(o3d.visualization, "draw"):
        try:
            o3d.visualization.draw(
                [{"name": "pointcloud", "geometry": pcd}],
                title=title,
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
    vis.create_window(window_name=title, width=1280, height=720)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.point_size = 2.5

    ctr = vis.get_view_control()
    ctr.set_lookat(center)
    ctr.set_front([0.0, 0.0, -1.0])
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_zoom(0.7)

    vis.run()
    vis.destroy_window()

def draw_solo_pointcloud(points: np.ndarray, title: str = "Point Cloud"):
    """Dibuja una nube de puntos aceptando arrays (N, 2) o (N, 3)."""
    draw_point_cloud(points, title=title)

def añadir_hitbox():
    pass

def circulo_3p(p1, p2, p3):
    """Círculo que pasa por 3 puntos 2D."""
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    
    D = 2 * (ax*(by - cy) + bx*(cy - ay) + cx*(ay - by))
    if abs(D) < 1e-10:
        return None, None  # puntos colineales
    
    ux = ((ax**2 + ay**2)*(by - cy) + (bx**2 + by**2)*(cy - ay) + (cx**2 + cy**2)*(ay - by)) / D
    uy = ((ax**2 + ay**2)*(cx - bx) + (bx**2 + by**2)*(ax - cx) + (cx**2 + cy**2)*(bx - ax)) / D
    
    centro = np.array([ux, uy])
    radio = np.linalg.norm(p1 - centro)
    return centro, radio

def ransac_cilindro(points, n_iter=500, tolerancia=0.01, visualize: bool = False):

    """
    points: np.array (N, 3) centrados en su media
    Devuelve: centro_3d, radio, inliers
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points debe tener forma (N, 3)")

    N = len(points)
    if N < 3:
        print("ransac_cilindro: no hay suficientes puntos (N<3)")
        return None, None, np.array([], dtype=int)

    # 1. PCA para eje longitudinal
    cov = np.cov(points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    eje = eigenvectors[:, -1]  # dirección longitudinal

    # 2. Base ortonormal del plano transversal (con comprobaciones)
    if abs(eje[0]) < 0.9:
        v_aux = np.array([1.0, 0.0, 0.0])
    else:
        v_aux = np.array([0.0, 1.0, 0.0])

    u1 = np.cross(eje, v_aux)
    norm_u1 = np.linalg.norm(u1)
    if norm_u1 < 1e-8:
        # intentar con otro vector auxiliar
        v_aux = np.array([0.0, 0.0, 1.0])
        u1 = np.cross(eje, v_aux)
        norm_u1 = np.linalg.norm(u1)
        if norm_u1 < 1e-8:
            print("ransac_cilindro: no se pudo construir una base ortonormal.")
            return None, None, np.array([], dtype=int)

    u1 /= norm_u1
    u2 = np.cross(eje, u1)
    u2 /= np.linalg.norm(u2)

    # 3. Proyectar todos los puntos al plano 2D
    pts_2d = np.column_stack([points @ u1, points @ u2])  # (N, 2)

    if visualize:
        try:
            draw_solo_pointcloud(pts_2d, title="RANSAC 2D projection")
        except Exception:
            pass

    print("Points2D", pts_2d)

    # 4. RANSAC en 2D
    mejor_inliers = np.array([], dtype=int)
    mejor_centro = None
    mejor_radio = None

    for _ in range(n_iter):
        # Samplear 3 puntos aleatorios
        idx = np.random.choice(N, 3, replace=False)
        p1, p2, p3 = pts_2d[idx[0]], pts_2d[idx[1]], pts_2d[idx[2]]

        centro, radio = circulo_3p(p1, p2, p3)
        if centro is None:
            continue

        # Contar inliers
        dists = np.abs(np.linalg.norm(pts_2d - centro, axis=1) - radio)
        inliers = np.where(dists < tolerancia)[0]

        if inliers.size > mejor_inliers.size:
            mejor_inliers = inliers
            mejor_centro = centro
            mejor_radio = radio

    if mejor_centro is None:
        print("ransac_cilindro: no se encontró ningún círculo candidato.")
        return None, None, mejor_inliers

    # 5. Reconstruir centro en 3D (coordenadas relativas a la media)
    centro_3d = mejor_centro[0] * u1 + mejor_centro[1] * u2

    return centro_3d, float(mejor_radio), mejor_inliers
