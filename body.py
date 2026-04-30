import numpy as np
from dataclasses import dataclass, field, InitVar
from typing import ClassVar
from pathlib import Path 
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

color_to_name: dict[tuple[int, int, int], str] = {v: k for k, v in colormap.items()}
 
ptype = np.dtype ([('x', np.float32), ('y', np.float32),('z', np.float32)])

ntype = np.dtype ([('nx', np.float32),('ny', np.float32),('nz', np.float32)])

ctype = np.dtype ([('r', np.uint8), ('g', np.uint8), ('b', np.uint8)])

pntype = np.dtype(ptype.descr + ntype.descr)

dtype = np.dtype(ptype.descr+ ntype.descr + ctype.descr)

alfa = 0.9

def PCA(puntos_centrados: np.array):
    cov = np.cov(puntos_centrados.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    axis_direction = eigenvectors[:, -1]  # autovector mayor

    eje_longitudinal = eigenvectors[:, -1]  # mayor autovalor
    eje_ancho        = eigenvectors[:, -2]
    eje_profundidad  = eigenvectors[:,  0]  # menor autovalor

    print (eigenvalues,eigenvectors)

    return eigenvalues, (eje_longitudinal, eje_ancho, eje_profundidad)

def extremos_eje(longitud:np.float32, media: tuple[np.float32,np.float32,np.float32], direccion: tuple[np.float32,np.float32,np.float32]):
    centro1, centro2 =  media + longitud * direccion / 2, media - longitud * direccion / 2
    if (centro1[1] > centro2[1]):
        return centro1, centro2
    else:
        return centro2, centro1

def añadir_hitbox():
    pass

@dataclass
class Hitbox:
    resolucion = 24 
    pass

@dataclass
class Cilindro(Hitbox):
    centro1: np.float32 = field(init=False) #centro abajo
    centro2: np.float32 = field(init=False) #centro arriba
    radio: np.float32 = field(init=False)
    color: tuple[np.uint8,np.uint8,np.uint8] = field(init=False)
    resolucion: int = field(init=False, default=32)

    puntos: InitVar[np.array]
    eigen: InitVar[np.array]
    color_input: InitVar[tuple[np.uint8,np.uint8,np.uint8]]
    def __post_init__(self, puntos, eigen, color_input):
        media = puntos.mean(axis=0)
        puntos_centrados = puntos - media

        axis = np.asarray(eigen[0]) 
        projs = puntos_centrados @ axis       
        longitud = projs.max() - projs.min()  

        # distancias orthogonales al eje
        closest = np.outer(projs, axis)       
        dists = np.linalg.norm(puntos_centrados - closest, axis=1)
        self.radio = np.percentile(dists, 95)

        self.centro1, self.centro2 = extremos_eje(longitud, media, axis)
        self.color = color_input
        print ("Centros:",self.centro1,self.centro2,"Radio:", self.radio)

@dataclass
class Esfera (Hitbox):
    centro: tuple[np.float32,np.float32,np.float32]
    radio: np.float32
    color: tuple[np.uint8,np.uint8,np.uint8]

    mesh: o3d.geometry.TriangleMesh = field(init=False)
    material: o3d.visualization.rendering = field(init=False)

    resolucion: InitVar[np.uint16] = 24

    def __post_init__(self, resolucion: np.uint16):
        if self.radio <= 0:
            print("No se ha podido crear la esfera de ", color_to_name[self.color])
          
        buffer = list(self.color)
        
        for i, color in enumerate(buffer):
            buffer[i] = color/255
        buffer.append(alfa)
        color = tuple(buffer)

        self.mesh = o3d.geometry.TriangleMesh.create_sphere(radius=self.radio, resolution= resolucion)
        self.mesh.compute_vertex_normals()
        self.mesh.translate(self.centro)

        self.material = o3d.visualization.rendering.MaterialRecord()
        self.material.shader = "defaultLitTransparency"
        self.material.base_color = color
        self.material.base_roughness = 0.8
        self.material.base_metallic = 0.0

    def get_mm(self): #returns mesh and material
        return self.mesh, self.material

@dataclass
class VectorHitbox:
    hitboxes_esf: ClassVar[list[tuple[str,Esfera]]] = []
    hitboxes_cil: ClassVar[list[tuple[str,Cilindro]]] = []
    hitboxes_mxt: ClassVar[list[Hitbox]] = []
    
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
    hitbox2: Cilindro = field(init=False)

    eigenvectores: tuple[np.array,np.array,np.array] = field(init=False)#longitudinal, ancho, profundidad
    eigenvalores: tuple[np.float32,np.float32,np.float32] = field(init=False)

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
        indices = np.where((Extremidad.data_col['r'] == color[0]) & (Extremidad.data_col['g'] == color[1]) & (Extremidad.data_col['b'] == color[2]))[0]
    
        self.positions = Extremidad.data_pos[indices]
        self.normals = Extremidad.data_nor[indices]

        centro = np.array([
            self.positions['x'].mean(),
            self.positions['y'].mean(),
            self.positions['z'].mean(),
        ], dtype=np.float32)
        puntos = np.stack([
            self.positions['x'],
            self.positions['y'],
            self.positions['z'],
        ], axis=1)
        puntos_centrados = puntos - centro
        distancia = np.linalg.norm(puntos - centro, axis=1)
        radio = np.percentile(distancia, 95)

        self.eigenvalores,self.eigenvectores = PCA(puntos_centrados)

        self.hitbox = Esfera(tuple(centro.tolist()), radio, colormap[self.nombre])
        self.hitbox2 = Cilindro(puntos, self.eigenvectores, colormap[self.nombre])

        #print("Eigenvalores:", self.eigenvalores, "Eigenvectores:", self.eigenvectores)

        if (hitboxmap[self.nombre]):
            VectorHitbox.hitboxes_mxt.append((self.nombre, self.hitbox2))
        else:
            VectorHitbox.hitboxes_mxt.append((self.nombre, self.hitbox))


        VectorHitbox.hitboxes_esf.append((self.nombre, self.hitbox))
        VectorHitbox.hitboxes_cil.append((self.nombre, self.hitbox2))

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
        #self.partes.append(Extremidad(n,mask,present[5]))
        for extremidad in present:
            self.partes.append(Extremidad(n,mask,extremidad))
        print("Instancias de extremidades creadas",len(self.partes))

    def draw(self):
        for extr in self.partes:
            extr.draw()