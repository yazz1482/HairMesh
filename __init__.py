from . import hairmesh


bl_info = {
    "name": "HairMesh",
    "author": "YAZZ",
    "version": (0, 1, 0),
    "blender": (4, 5, 0),
    "location": "View3D > Edit Mode",
    "description": "Custom stroke and strip solver for hair mesh generation",
    "category": "Mesh",
}


def register():
    hairmesh.register()


def unregister():
    hairmesh.unregister()


if __name__ == "__main__":
    register()
