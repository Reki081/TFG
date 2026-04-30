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
from body import *
from draw import *

# Workaround for Linux setups where Open3D windows appear transparent due to GPU/compositor issues.
if os.name == "posix":
    os.environ.setdefault("OPEN3D_CPU_RENDERING", "true")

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
    parser.add_argument("--vista",choices=["pc", "esfera", "cilindro + PC", "esfera + PC", "mixta + PC"], default="mixta + PC", help="Modo de visualizacion: PC, esferas, PC + esferas, PC + cilindros, PC + esf/cil")
    
    args = parser.parse_args()

    return args

def limpiar_esferas(lista: list[tuple[str, Esfera]]) -> list[tuple[str, Esfera]]:
    lista[:] = [item for item in lista if item[1].radio > 0]
    return lista

def limpiar_cilindros(lista: list[tuple[str, Cilindro]]):
    def _valid(item):
        cilindro = item[1]
        # asegurar que existan los centros
        if not hasattr(cilindro, "centro1") or not hasattr(cilindro, "centro2"):
            return False
        try:
            c1 = np.asarray(cilindro.centro1, dtype=np.float64)
            c2 = np.asarray(cilindro.centro2, dtype=np.float64)
        except Exception:
            return False

        if np.linalg.norm(c1 - c2) <= 0.0: 
            return False

        try:
            r = float(getattr(cilindro, "radio", 0.0))
        except Exception:
            r = 0.0

        return r > 0.0

    lista[:] = [item for item in lista if _valid(item)]
    return lista

def main():
    args = parser()
    mask, pca, input_bin = get_bin(args.dir_in)

    n = int( mask.stat().st_size / dtype.itemsize)
    
    extr_presentes = extract_colors(n,mask)

    print("N puntos en la PC:",n)
    print("Extremidades en extraccion de colores:",len(extr_presentes))

    body = Body(n, mask, extr_presentes)

    for nombre, a in VectorHitbox.hitboxes_mxt:
        print(nombre, hitboxmap[nombre])

    limpiar_esferas(VectorHitbox.hitboxes_esf)
    limpiar_cilindros(VectorHitbox.hitboxes_cil)
    #print ("Esferas:", VectorEsferas.hitboxes)

    print(VectorHitbox.hitboxes_mxt)

    draw(args, hitboxmap)
        


if __name__ == "__main__":
    main()


