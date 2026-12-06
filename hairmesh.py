import math
import bpy
from bpy.types import ( Menu, Operator, PropertyGroup,)
from mathutils import Quaternion, Vector
import bmesh
import gpu
from gpu_extras.presets import draw_circle_2d
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from bpy.props import (BoolProperty, CollectionProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty,)

from dataclasses import dataclass, field
# Retopology mesh helper
def get_retopo_mesh(context):
    """Return the active mesh object currently in Edit Mode, or None."""
    if context.mode != "EDIT_MESH":
        return None
    mesh = context.edit_object or context.active_object
    if mesh is None or mesh.type != "MESH" or mesh.mode != "EDIT":
        return None
    return mesh

@dataclass
class RetopoGuideSpline:
    points: list[Vector] = field(default_factory=list)
    radii: list[float] = field(default_factory=list)
    twists: list[float] = field(default_factory=list)


@dataclass
class RetopoGuide:
    source: str = "ADD_STROKE"
    splines: list[RetopoGuideSpline] = field(default_factory=list)


class RetopoGuidePoint(PropertyGroup):
    co: FloatVectorProperty(size=3, subtype='XYZ')
    tilt: FloatProperty(default=0.0)
    radius: FloatProperty(name="Radius", default=1.0, min=0.01, max=10.0)
    twist: FloatProperty(name="Twist", default=0.0, subtype='ANGLE')


class RetopoGuideSplineState(PropertyGroup):
    points: CollectionProperty(type=RetopoGuidePoint)


class RetopoIntItem(PropertyGroup):
    value: IntProperty()


def store_strip_state(settings, points):
    settings.strip_points.clear()
    for point in points:
        point_state = settings.strip_points.add()
        point_state.co = (point.x, point.y, 0.0)


def load_strip_state(settings):
    return [
        Vector((point_state.co.x, point_state.co.y))
        for point_state in settings.strip_points
    ]


def _resample_world_points(points, count):
    count = max(2, int(count))
    if len(points) < 2:
        return [Vector(p) for p in points]
    return _resample_polyline([Vector(p) for p in points], count)


def store_strip_guide_state(settings, world_points, radius, along_count, across_cuts, snap_to_mesh, snap_distance, control_count=3, resample=True, point_radii=None, point_twists=None):
    """Store an editable 3D centerline for a strip."""
    points = [Vector(p) for p in world_points]
    sgp = getattr(settings, "strip_guide_points", None)
    if not points:
        if sgp is not None:
            sgp.clear()
        settings.guide_splines.clear()
        settings.guide_source = "ADD_STRIP"
        return
    if resample:
        ctrl_n = max(2, int(control_count))
        points = _resample_world_points(points, ctrl_n)
        point_radii = None
        point_twists = None
    # Store in both places for compatibility with existing code paths.
    if sgp is not None:
        sgp.clear()
    settings.guide_splines.clear()
    settings.guide_source = "ADD_STRIP"
    spline_state = settings.guide_splines.add()
    for i, p in enumerate(points):
        radius_v = max(0.01, float(point_radii[i])) if point_radii and i < len(point_radii) else 1.0
        twist_v = float(point_twists[i]) if point_twists and i < len(point_twists) else 0.0
        if sgp is not None:
            item = sgp.add()
            item.co = p
            item.radius = radius_v
            item.twist = twist_v
        sp = spline_state.points.add()
        sp.co = p
        sp.radius = radius_v
        sp.twist = twist_v
    settings.strip_radius = radius
    settings.strip_along_count = along_count
    settings.strip_across_cuts = across_cuts
    settings.snap_to_mesh = snap_to_mesh
    settings.snap_distance = snap_distance


def load_strip_guide_state(settings):
    data = load_strip_guide_data(settings)
    if data is None:
        return None
    return [p for p, _r, _t in data]


def load_strip_guide_data(settings):
    # Preferred: dedicated strip guide point collection.
    sgp = getattr(settings, "strip_guide_points", None)
    if sgp is not None and len(sgp) >= 2:
        return [(Vector(p.co), float(getattr(p, "radius", 1.0)), float(getattr(p, "twist", 0.0))) for p in sgp]
    # Back-compat: older guide_splines storage.
    if settings.guide_source != "ADD_STRIP" or not settings.guide_splines:
        return None
    spline = settings.guide_splines[0]
    data = [(Vector(p.co), float(getattr(p, "radius", 1.0)), float(getattr(p, "twist", 0.0))) for p in spline.points]
    if len(data) < 2:
        return None
    return data


def store_created_verts(settings, obj_name, vert_indices):
    settings.created_object_name = obj_name or ""
    settings.created_vert_indices.clear()
    for idx in vert_indices:
        item = settings.created_vert_indices.add()
        item.value = int(idx)


def load_created_verts(settings):
    return settings.created_object_name, [item.value for item in settings.created_vert_indices]


def tag_created_verts(mesh, vert_indices, tag):
    """Mark generated verts with a persistent BMesh custom-data tag."""
    bm = bmesh.from_edit_mesh(mesh.data)
    bm.verts.ensure_lookup_table()
    layer = bm.verts.layers.int.get("hairmesh_shape_id")
    if layer is None:
        layer = bm.verts.layers.int.new("hairmesh_shape_id")
    for index in vert_indices:
        if 0 <= index < len(bm.verts):
            bm.verts[index][layer] = tag
    bmesh.update_edit_mesh(mesh.data, loop_triangles=False, destructive=False)


def store_created_shape(settings, mesh, vert_indices):
    settings.created_shape_tag += 1
    if settings.created_shape_tag < 1:
        settings.created_shape_tag = 1
    store_created_verts(settings, mesh.name, vert_indices)
    tag_created_verts(mesh, vert_indices, settings.created_shape_tag)

def store_guide_state(settings, guide):
    settings.guide_source = guide.source if guide else ""
    settings.guide_splines.clear()
    if guide is None:
        return
    for spline in guide.splines:
        state = settings.guide_splines.add()
        radii = list(getattr(spline, "radii", []) or [])
        twists = list(getattr(spline, "twists", []) or [])
        for i, point in enumerate(spline.points):
            point_state = state.points.add()
            point_state.co = tuple(point)
            point_state.radius = float(radii[i]) if i < len(radii) else 1.0
            point_state.twist = float(twists[i]) if i < len(twists) else 0.0


def load_guide_state(settings):
    if not settings.guide_splines:
        return None
    guide = RetopoGuide(source=settings.guide_source or "ADD_STROKE")
    for spline_state in settings.guide_splines:
        points = [Vector(point_state.co) for point_state in spline_state.points]
        radii = [float(getattr(point_state, "radius", 1.0)) for point_state in spline_state.points]
        twists = [float(getattr(point_state, "twist", 0.0)) for point_state in spline_state.points]
        if len(points) >= 2:
            guide.splines.append(RetopoGuideSpline(points=points, radii=radii, twists=twists))
    return guide if guide.splines else None


def is_retopo_edit_context(context):
    """Return True when a mesh object is currently in Edit Mode."""
    return get_retopo_mesh(context) is not None


# Retopo tool exit
def _retopo_switch_to_tweak():
    """Switch the 3D View back to Blender's default Tweak tool."""
    try:
        bpy.ops.wm.tool_set_by_id( name="builtin.select", space_type="VIEW_3D",)
    except RuntimeError:
        pass


def _retopo_is_view_navigation_event(event):
    """Return True when Blender's native View3D navigation should handle the event."""
    return ( event.type == "MIDDLEMOUSE" or ( event.type == "LEFTMOUSE" and event.alt))


def _retopo_draw_2d_lines(positions, color, width=2.0):
    """Draw 2D line segments using the standard retopo viewport style."""
    if not positions:
        return

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINES", {"pos": positions})

    gpu.state.blend_set("ALPHA")

    try:
        gpu.state.line_width_set(width)
    except Exception:
        pass

    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)

    try:
        gpu.state.line_width_set(1.0)
    except Exception:
        pass

    gpu.state.blend_set("NONE")


# Guide analysis
@dataclass
class GuideSplineAnalysis:
    points: list[Vector] = field(default_factory=list)
    cumulative_lengths: list[float] = field(default_factory=list)
    length: float = 0.0


@dataclass
class GuideAnalysis:
    splines: list[GuideSplineAnalysis] = field(default_factory=list)

@dataclass
class SurfaceGenerationSettings:
    along_count: int
    across_count: int = 0


@dataclass
class SurfacePatch:
    vertices: list[Vector]
    faces: list[tuple[int, ...]]


EPSILON = 1e-6


def _clean_guide_points(points):
    """Remove consecutive duplicate points and duplicate closed endpoints."""
    cleaned = []
    for point in points:
        point = Vector(point)
        if not cleaned or (point - cleaned[-1]).length > EPSILON:
            cleaned.append(point)

    if len(cleaned) > 1 and (cleaned[0] - cleaned[-1]).length <= EPSILON:
        cleaned.pop()

    return cleaned


def analyze_guide(guide):
    """Convert raw guide splines into arc-length-aware solver data."""
    analysis = GuideAnalysis()
    if guide is None:
        return analysis

    for spline in guide.splines:
        points = _clean_guide_points(spline.points)
        if len(points) < 2:
            continue

        cumulative = [0.0]
        for index in range(1, len(points)):
            cumulative.append( cumulative[-1] + (points[index] - points[index - 1]).length)

        total_length = cumulative[-1]
        if total_length <= EPSILON:
            continue

        analysis.splines.append(
            GuideSplineAnalysis( points=points, cumulative_lengths=cumulative, length=total_length,)
        )

    return analysis


def _resample_polyline(points, sample_count, cumulative_lengths=None):
    """Uniformly resample an open polyline by arc length."""
    sample_count = max(2, int(sample_count))
    if cumulative_lengths is None:
        cumulative_lengths = [0.0]
        for index in range(1, len(points)):
            cumulative_lengths.append(cumulative_lengths[-1] + (points[index] - points[index - 1]).length)

    total_length = cumulative_lengths[-1]
    if total_length <= EPSILON:
        return []

    samples = []
    for sample_index in range(sample_count):
        distance = total_length * sample_index / (sample_count - 1)
        segment_index = 0

        while segment_index < len(points) - 2 and distance > cumulative_lengths[segment_index + 1]:
            segment_index += 1

        start = points[segment_index]
        end = points[segment_index + 1]
        start_distance = cumulative_lengths[segment_index]
        end_distance = cumulative_lengths[segment_index + 1]
        span = end_distance - start_distance
        factor = 0.0 if span <= EPSILON else (distance - start_distance) / span
        samples.append(start.lerp(end, factor))

    return samples


def _point_tangent(points, index):
    """Return a normalized tangent vector for a point in a polyline, or None."""
    if index <= 0:
        tangent = points[1] - points[0]
    elif index >= len(points) - 1:
        tangent = points[-1] - points[-2]
    else:
        tangent = points[index + 1] - points[index - 1]

    if tangent.length <= EPSILON:
        return None
    return tangent.normalized()


def sample_guide_spline(spline, count):
    """Uniformly sample one open guide spline by arc length."""
    return _resample_polyline(spline.points, count, spline.cumulative_lengths)


def interpolate_rows(row_a, row_b, factor):
    return [a.lerp(b, factor) for a, b in zip(row_a, row_b)]


def build_surface_patch(rows):
    """Convert a regular guide grid directly into quad topology."""
    if not rows or not rows[0]:
        return SurfacePatch(vertices=[], faces=[])

    column_count = len(rows[0])
    row_count = len(rows)
    if any(len(row) != column_count for row in rows):
        return SurfacePatch(vertices=[], faces=[])

    vertices = [Vector(point) for row in rows for point in row]
    faces = []

    for row_index in range(row_count - 1):
        next_row = row_index + 1
        for column_index in range(column_count - 1):
            next_column = column_index + 1

            a = row_index * column_count + column_index
            b = row_index * column_count + next_column
            c = next_row * column_count + next_column
            d = next_row * column_count + column_index
            faces.append((a, b, c, d))

    return SurfacePatch(vertices=vertices, faces=faces)


def _sample_scalar_along_spline(spline, sample_count, values, default=1.0):
    n = max(2, int(sample_count))
    pts = spline.points
    if not pts:
        return [default] * n
    if not values or len(values) != len(pts):
        return [default] * n
    # Use same arc-length sampling domain as sample_guide_spline.
    samples = sample_guide_spline(spline, n)
    if len(samples) < 2:
        return [float(values[0])] * n
    # Map by proportional index (good enough; points are already arc-length resampled).
    out = []
    for i in range(n):
        t = i / max(1, n - 1)
        src = t * (len(values) - 1)
        j = min(int(src), len(values) - 2)
        f = src - j
        out.append(float(values[j]) * (1 - f) + float(values[j + 1]) * f)
    return out


def _build_single_stroke_rows(spline, sample_count, width, view_direction, point_radii=None, point_twists=None):
    """Build two outer boundary rows from a single 3D guide spline."""
    center_points = sample_guide_spline(spline, sample_count)
    if len(center_points) < 2:
        return []

    if view_direction is None or view_direction.length <= EPSILON:
        view_dir = Vector((0.0, 0.0, -1.0))
    else:
        view_dir = view_direction.normalized()

    half_width = max(EPSILON, width * 0.5)
    radii = point_radii if point_radii and len(point_radii) == len(spline.points) else list(getattr(spline, "radii", []) or [])
    twists = point_twists if point_twists and len(point_twists) == len(spline.points) else list(getattr(spline, "twists", []) or [])
    sample_radii = _sample_scalar_along_spline(spline, len(center_points), radii, default=1.0)
    sample_twists = _sample_scalar_along_spline(spline, len(center_points), twists, default=0.0)

    left_row = []
    right_row = []

    for index, point in enumerate(center_points):
        tangent = _point_tangent(center_points, index)

        if tangent is None:
            side = Vector((1.0, 0.0, 0.0))
        else:
            side = tangent.cross(view_dir)
            if side.length <= EPSILON:
                side = tangent.cross(Vector((0.0, 1.0, 0.0)))
            if side.length <= EPSILON:
                side = Vector((1.0, 0.0, 0.0))
            else:
                side.normalize()

        twist = sample_twists[index] if index < len(sample_twists) else 0.0
        if abs(twist) > EPSILON and tangent is not None:
            side = (Quaternion(tangent.normalized(), twist) @ side).normalized()

        hw = half_width * max(0.01, sample_radii[index] if index < len(sample_radii) else 1.0)
        left_row.append(point - side * hw)
        right_row.append(point + side * hw)

    return [left_row, right_row]


def generate_surface(guide_analysis, settings, single_stroke_width=0.1, view_direction=None, point_radii=None, point_twists=None):
    """Generate a regular quad grid from 1 or more guide strokes."""
    if not guide_analysis.splines:
        return None

    # Along is the number of internal cuts, not the number of segments.
    # Every stroke needs the two end samples plus the requested internal cuts.
    along_cuts = max(0, int(settings.along_count))
    sample_count = along_cuts + 2

    if len(guide_analysis.splines) == 1:
        spline = guide_analysis.splines[0]
        radii = point_radii if point_radii and len(point_radii) == len(spline.points) else (spline.radii if getattr(spline, "radii", None) else None)
        twists = point_twists if point_twists and len(point_twists) == len(spline.points) else (spline.twists if getattr(spline, "twists", None) else None)
        base_rows = _build_single_stroke_rows(
            spline,
            sample_count,
            single_stroke_width,
            view_direction,
            point_radii=radii,
            point_twists=twists,
        )
    else:
        base_rows = [
            sample_guide_spline(spline, sample_count)
            for spline in guide_analysis.splines
        ]

    if len(base_rows) < 2:
        return None

    across_cuts = max(0, int(settings.across_count))
    if across_cuts > 0:
        rows = [base_rows[0]]
        segments = across_cuts + 1
        for i in range(len(base_rows) - 1):
            row_a = base_rows[i]
            row_b = base_rows[i + 1]
            for step in range(1, segments):
                rows.append(interpolate_rows(row_a, row_b, step / segments))
            rows.append(row_b)
    else:
        rows = base_rows

    patch = build_surface_patch(rows)
    return patch if patch.faces else None


def commit_surface(context, main_object, patch):
    """Commit a generated patch and orient it toward the current viewport."""
    if not patch.vertices or not patch.faces:
        return False, []

    bm = bmesh.from_edit_mesh(main_object.data)
    world_to_local = main_object.matrix_world.inverted()

    new_vertices = [ bm.verts.new(world_to_local @ coordinate)
        for coordinate in patch.vertices
    ]

    for vertex in new_vertices:
        vertex.select = True

    new_faces = []
    for face_indices in patch.faces:
        try:
            new_faces.append( bm.faces.new([new_vertices[index] for index in face_indices]))
        except ValueError:
            continue

    if not new_faces:
        return False

    # Establish a consistent face-normal field first.
    bmesh.ops.recalc_face_normals(bm, faces=new_faces)
    bm.normal_update()

    # The guide winding depends on the direction the user drew the strokes.
    # For a retopo surface created from screen-space guides, orient the
    # new patch toward the current viewport so the visible side is front-facing.
    view_3d = context.space_data
    rv3d = getattr(view_3d, "region_3d", None) if view_3d else None
    if rv3d is not None:
        normal_matrix = main_object.matrix_world.to_3x3().inverted().transposed()
        average_normal = Vector((0.0, 0.0, 0.0))
        for face in new_faces:
            average_normal += normal_matrix @ face.normal

        if average_normal.length > EPSILON:
            average_normal.normalize()
            view_direction = ( rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))).normalized()

            # Positive dot means the face normal points into the scene,
            # i.e. away from the user. Flip the patch in that case.
            if average_normal.dot(view_direction) > 0.0:
                bmesh.ops.reverse_faces(bm, faces=new_faces)

    bm.normal_update()
    bm.verts.ensure_lookup_table()
    new_vertex_indices = [vertex.index for vertex in new_vertices]
    bmesh.update_edit_mesh( main_object.data, loop_triangles=True, destructive=True,)
    return True, new_vertex_indices


def _add_stroke_bridge_reference_edges(context, mesh, reference_edge_indices, new_vertex_indices):
    """Bridge the generated strip to the originally selected boundary edge loop."""
    if not reference_edge_indices:
        return True

    bm = bmesh.from_edit_mesh(mesh.data)
    bm.edges.ensure_lookup_table()

    reference_edges = []
    for edge_index in reference_edge_indices:
        if edge_index < 0 or edge_index >= len(bm.edges):
            return False
        edge = bm.edges[edge_index]
        if not edge.is_valid:
            return False
        reference_edges.append(edge)

    # The generated strip has two long boundary rows. Each row contains
    # exactly the number of edges represented by the selected reference.
    boundary_edge_count = len(reference_edges)
    expected_columns = boundary_edge_count + 1

    if expected_columns < 2 or len(new_vertex_indices) < expected_columns * 2:
        return False

    # Reacquire the current BMesh vertices by index. commit_surface already
    # called update_edit_mesh(), so the old BMVert references are invalid.
    bm.verts.ensure_lookup_table()

    unique_vertex_rows = max(2, len(new_vertex_indices) // expected_columns)
    if unique_vertex_rows * expected_columns != len(new_vertex_indices):
        return False

    candidate_edges = []
    for row_index in (0, unique_vertex_rows - 1):
        start = row_index * expected_columns
        row_edges = []
        for column_index in range(expected_columns - 1):
            v0 = bm.verts[new_vertex_indices[start + column_index]]
            v1 = bm.verts[new_vertex_indices[start + column_index + 1]]
            edge = next((
                linked_edge
                for linked_edge in v0.link_edges
                if linked_edge.is_valid and linked_edge.other_vert(v0) == v1
            ), None)
            if edge is None or not edge.is_valid:
                row_edges = []
                break
            row_edges.append(edge)
        if len(row_edges) == boundary_edge_count:
            candidate_edges.append(row_edges)

    if not candidate_edges:
        return False

    reference_center = sum((edge.verts[0].co + edge.verts[1].co for edge in reference_edges), Vector((0.0, 0.0, 0.0)))
    reference_center /= max(1, boundary_edge_count * 2)

    def row_score(edges):
        center = sum((edge.verts[0].co + edge.verts[1].co for edge in edges), Vector((0.0, 0.0, 0.0)))
        center /= max(1, len(edges) * 2)
        return (center - reference_center).length_squared

    generated_edges = min(candidate_edges, key=row_score)

    for vert in bm.verts:
        if vert.is_valid:
            vert.select = False

    for edge in bm.edges:
        if edge.is_valid:
            edge.select = False

    for face in bm.faces:
        if face.is_valid:
            face.select = False

    for edge in reference_edges:
        edge.select = True
        edge.verts[0].select = True
        edge.verts[1].select = True

    for edge in generated_edges:
        edge.select = True
        edge.verts[0].select = True
        edge.verts[1].select = True

    bmesh.update_edit_mesh(mesh.data, loop_triangles=False, destructive=False,)

    previous_select_mode = context.scene.tool_settings.mesh_select_mode[:]
    context.scene.tool_settings.mesh_select_mode = (False, True, False)

    try:
        bpy.ops.mesh.bridge_edge_loops()
    except RuntimeError:
        context.scene.tool_settings.mesh_select_mode = previous_select_mode
        bmesh.update_edit_mesh(mesh.data, loop_triangles=False, destructive=False,)
        return False

    context.scene.tool_settings.mesh_select_mode = previous_select_mode
    bmesh.update_edit_mesh(mesh.data, loop_triangles=True, destructive=True,)
    return True


# RETOPO GUIDE / STRIP HELPERS
RETOPO_STRIP_EPSILON = 1e-5
RETOPO_GUIDE_MIN_POINT_DISTANCE = 2.0
RETOPO_STRIP_DEFAULT_RADIUS = 18.0
RETOPO_STRIP_COLOR = (1.0, 1.0, 1.0, 0.9)
ADD_STROKE_DEFAULT_ALONG = 3


def _retopo_strip_ray_cast(context, screen_position):
    """Ray cast from the 3D View onto visible mesh objects except the retopo mesh."""
    region = context.region
    rv3d = context.space_data.region_3d

    if region is None or rv3d is None:
        return None

    origin = view3d_utils.region_2d_to_origin_3d( region, rv3d, screen_position,)
    direction = view3d_utils.region_2d_to_vector_3d( region, rv3d, screen_position,).normalized()
    depsgraph = context.evaluated_depsgraph_get()
    retopo_mesh = get_retopo_mesh(context)

    best_distance = float("inf")
    best_hit = None

    for object in context.visible_objects:

        if object == retopo_mesh:
            continue

        if object.type != "MESH":
            continue

        try:
            evaluated = object.evaluated_get(depsgraph)
            inverse = evaluated.matrix_world.inverted()
            local_origin = inverse @ origin
            local_direction = (inverse.to_3x3() @ direction).normalized()
            hit, location, normal, face_index = evaluated.ray_cast(
                local_origin,
                local_direction,
                depsgraph=depsgraph,
            )
        except (AttributeError, RuntimeError, TypeError):
            continue

        if not hit:
            continue

        world_location = evaluated.matrix_world @ location
        distance = (world_location - origin).length

        if distance >= best_distance:
            continue

        world_normal = evaluated.matrix_world.to_3x3().inverted().transposed() @ normal

        if world_normal.length <= RETOPO_STRIP_EPSILON:
            continue

        world_normal.normalize()
        best_distance = distance
        best_hit = (world_location, world_normal)

    return best_hit


def _retopo_snap_point_to_mesh(context, world_point, snap_distance=0.0):
    """Snap a 3D world-space point to the closest surface on visible reference meshes."""
    depsgraph = context.evaluated_depsgraph_get()
    retopo_mesh = get_retopo_mesh(context)

    best_distance = float("inf")
    best_location = None
    best_normal = None

    for obj in context.visible_objects:
        if obj == retopo_mesh or obj.type != "MESH":
            continue

        try:
            evaluated = obj.evaluated_get(depsgraph)
            inverse = evaluated.matrix_world.inverted()
            local_point = inverse @ world_point
            hit, location, normal, _face_index = evaluated.closest_point_on_mesh(
                local_point, depsgraph=depsgraph,
            )
        except (AttributeError, RuntimeError, TypeError):
            continue

        if not hit:
            continue

        world_location = evaluated.matrix_world @ location
        distance = (world_location - world_point).length
        if distance < best_distance:
            best_distance = distance
            best_location = world_location
            world_normal = evaluated.matrix_world.to_3x3().inverted().transposed() @ normal
            best_normal = world_normal.normalized() if world_normal.length > RETOPO_STRIP_EPSILON else None

    if best_location is None:
        return world_point

    if snap_distance != 0.0 and best_normal is not None:
        return best_location + best_normal * snap_distance
    return best_location


def _retopo_snap_normal_at_point(context, world_point):
    """Return the closest reference mesh surface normal at world_point, or None."""
    depsgraph = context.evaluated_depsgraph_get()
    retopo_mesh = get_retopo_mesh(context)
    best_distance = float("inf")
    best_normal = None

    for obj in context.visible_objects:
        if obj == retopo_mesh or obj.type != "MESH":
            continue
        try:
            evaluated = obj.evaluated_get(depsgraph)
            inverse = evaluated.matrix_world.inverted()
            hit, location, normal, _face_index = evaluated.closest_point_on_mesh(
                inverse @ world_point, depsgraph=depsgraph,
            )
        except (AttributeError, RuntimeError, TypeError):
            continue
        if not hit:
            continue
        world_location = evaluated.matrix_world @ location
        distance = (world_location - world_point).length
        if distance < best_distance:
            world_normal = evaluated.matrix_world.to_3x3().inverted().transposed() @ normal
            if world_normal.length > RETOPO_STRIP_EPSILON:
                best_distance = distance
                best_normal = world_normal.normalized()
    return best_normal





def _retopo_project_point(context, screen_position, fallback_depth=None, snap_to_mesh=True, snap_distance=0.0):
    """Ray cast onto visible reference meshes, or project onto a view-aligned depth plane."""
    if snap_to_mesh:
        hit = _retopo_strip_ray_cast(context, screen_position)
        if hit is not None:
            hit_location, hit_normal = hit
            if snap_distance != 0.0 and hit_normal.length > RETOPO_STRIP_EPSILON:
                hit_location = hit_location + hit_normal * snap_distance
            return (hit_location, hit_normal)

    region = context.region
    rv3d = context.space_data.region_3d
    if region is None or rv3d is None:
        return None

    if fallback_depth is None:
        retopo_mesh = get_retopo_mesh(context)
        fallback_depth = (
            retopo_mesh.matrix_world.translation
            if retopo_mesh is not None
            else context.scene.cursor.location
        )

    world_location = view3d_utils.region_2d_to_location_3d(
        region, rv3d, screen_position, fallback_depth,
    )
    view_normal = (rv3d.view_rotation @ Vector((0.0, 0.0, 1.0))).normalized()
    return (world_location, view_normal)


def _retopo_strip_add_screen_point(points, point):
    """Append a mouse point only when it moved far enough to matter."""
    point = Vector(point)

    if not points:
        points.append(point)
        return

    if (point - points[-1]).length < RETOPO_GUIDE_MIN_POINT_DISTANCE:
        return

    points.append(point)


def _retopo_strip_build_preview(context, screen_points, radius, along_count, across_cuts=0, snap_to_mesh=True, snap_distance=0.0):
    """Build a snapped quad strip from a screen-space stroke."""
    if len(screen_points) < 2:
        return None

    along_count = max(1, int(along_count))
    across_cuts = max(0, int(across_cuts))
    samples = _resample_polyline(screen_points, along_count + 1)
    if not samples:
        return None

    across_segments = across_cuts + 1
    row_offsets = [
        -radius + (2.0 * radius) * (row_index / across_segments)
        for row_index in range(across_segments + 1)
    ]
    screen_rows = [[] for _ in row_offsets]
    world_rows = [[] for _ in row_offsets]
    centerline_world = []

    for row_index, row_offset in enumerate(row_offsets):
        for along_index, point in enumerate(samples):
            tangent = _point_tangent(samples, along_index)
            if tangent is None:
                return None

            normal_2d = Vector((-tangent.y, tangent.x))
            screen_position = point + normal_2d * row_offset
            center_hit = _retopo_project_point(
                context, point, snap_to_mesh=snap_to_mesh, snap_distance=snap_distance,
            )
            fallback_depth = center_hit[0] if center_hit is not None else None
            if row_index == 0 and center_hit is not None:
                centerline_world.append(center_hit[0].copy())
            hit = _retopo_project_point(
                context, screen_position, fallback_depth=fallback_depth,
                snap_to_mesh=snap_to_mesh, snap_distance=snap_distance,
            )

            if hit is None:
                return None

            screen_rows[row_index].append(screen_position)
            world_rows[row_index].append(hit[0])

    vertices = [coordinate for row in world_rows for coordinate in row]
    faces = []
    columns = along_count + 1

    for row_index in range(len(world_rows) - 1):
        row_start = row_index * columns
        next_row_start = (row_index + 1) * columns
        for column_index in range(columns - 1):
            next_column = column_index + 1

            a = row_start + column_index
            b = row_start + next_column
            c = next_row_start + next_column
            d = next_row_start + column_index
            faces.append((a, b, c, d))

    return vertices, faces, screen_rows, centerline_world


def _retopo_strip_build_from_world_points(
    context,
    world_points,
    radius,
    along_count,
    across_cuts=0,
    snap_to_mesh=True,
    snap_distance=0.0,
    view_direction=None,
    world_half_width=None,
    point_tilts=None,
    point_radii=None,
    point_twists=None,
):
    """Build a quad strip in 3D world space from world-space guide points."""
    if len(world_points) < 2:
        return None

    along_count = max(1, int(along_count))
    across_cuts = max(0, int(across_cuts))
    pts_vec = [Vector(p) for p in world_points]
    samples = _resample_polyline(pts_vec, along_count + 1)
    if not samples:
        return None

    sample_tilts = [0.0] * len(samples)
    sample_radii = [1.0] * len(samples)
    if point_tilts and len(point_tilts) == len(pts_vec):
        # Interpolate per-control-point tilt along the resampled centerline.
        ctrl_dists = [0.0]
        for i in range(1, len(pts_vec)):
            ctrl_dists.append(ctrl_dists[-1] + (pts_vec[i] - pts_vec[i - 1]).length)
        total_ctrl_len = ctrl_dists[-1]
        if total_ctrl_len > EPSILON:
            sample_dists = [0.0]
            for i in range(1, len(samples)):
                sample_dists.append(sample_dists[-1] + (samples[i] - samples[i - 1]).length)
            total_sample_len = max(EPSILON, sample_dists[-1])
            for s_idx, sd in enumerate(sample_dists):
                target_d = (sd / total_sample_len) * total_ctrl_len
                seg = 0
                while seg < len(ctrl_dists) - 2 and ctrl_dists[seg + 1] < target_d:
                    seg += 1
                seg_len = ctrl_dists[seg + 1] - ctrl_dists[seg]
                t = (target_d - ctrl_dists[seg]) / seg_len if seg_len > EPSILON else 0.0
                t = max(0.0, min(1.0, t))
                sample_tilts[s_idx] = point_tilts[seg] * (1.0 - t) + point_tilts[seg + 1] * t
    if point_twists and len(point_twists) == len(pts_vec):
        ctrl_dists = [0.0]
        for i in range(1, len(pts_vec)):
            ctrl_dists.append(ctrl_dists[-1] + (pts_vec[i] - pts_vec[i - 1]).length)
        total_ctrl_len = ctrl_dists[-1]
        if total_ctrl_len > EPSILON:
            sample_dists = [0.0]
            for i in range(1, len(samples)):
                sample_dists.append(sample_dists[-1] + (samples[i] - samples[i - 1]).length)
            total_sample_len = max(EPSILON, sample_dists[-1])
            for s_idx, sd in enumerate(sample_dists):
                target_d = (sd / total_sample_len) * total_ctrl_len
                seg = 0
                while seg < len(ctrl_dists) - 2 and ctrl_dists[seg + 1] < target_d:
                    seg += 1
                seg_len = ctrl_dists[seg + 1] - ctrl_dists[seg]
                t = (target_d - ctrl_dists[seg]) / seg_len if seg_len > EPSILON else 0.0
                t = max(0.0, min(1.0, t))
                sample_tilts[s_idx] += point_twists[seg] * (1.0 - t) + point_twists[seg + 1] * t
    if point_radii and len(point_radii) == len(pts_vec):
        ctrl_dists = [0.0]
        for i in range(1, len(pts_vec)):
            ctrl_dists.append(ctrl_dists[-1] + (pts_vec[i] - pts_vec[i - 1]).length)
        total_ctrl_len = ctrl_dists[-1]
        if total_ctrl_len > EPSILON:
            sample_dists = [0.0]
            for i in range(1, len(samples)):
                sample_dists.append(sample_dists[-1] + (samples[i] - samples[i - 1]).length)
            total_sample_len = max(EPSILON, sample_dists[-1])
            for s_idx, sd in enumerate(sample_dists):
                target_d = (sd / total_sample_len) * total_ctrl_len
                seg = 0
                while seg < len(ctrl_dists) - 2 and ctrl_dists[seg + 1] < target_d:
                    seg += 1
                seg_len = ctrl_dists[seg + 1] - ctrl_dists[seg]
                t = (target_d - ctrl_dists[seg]) / seg_len if seg_len > EPSILON else 0.0
                t = max(0.0, min(1.0, t))
                sample_radii[s_idx] = max(0.01, point_radii[seg] * (1.0 - t) + point_radii[seg + 1] * t)

    if view_direction is None or Vector(view_direction).length <= EPSILON:
        view_dir = Vector((0.0, 0.0, -1.0))
    else:
        view_dir = Vector(view_direction).normalized()

    if world_half_width is None or world_half_width <= EPSILON:
        # Fallback if no stored world scale: convert pixel radius at midpoint.
        world_half_width = max(EPSILON, float(radius) * 0.002)
        rv3d = getattr(context.space_data, "region_3d", None) if context.space_data else None
        region = context.region
        if rv3d is not None and region is not None:
            mid = samples[len(samples) // 2]
            sp = view3d_utils.location_3d_to_region_2d(region, rv3d, mid)
            if sp is not None:
                p0 = view3d_utils.region_2d_to_location_3d(region, rv3d, sp, mid)
                p1 = view3d_utils.region_2d_to_location_3d(region, rv3d, Vector((sp.x + radius, sp.y)), mid)
                if p0 is not None and p1 is not None:
                    dist = (p1 - p0).length
                    if dist > EPSILON:
                        world_half_width = dist

    across_segments = across_cuts + 1
    row_fractions = [
        -1.0 + 2.0 * (row_index / across_segments)
        for row_index in range(across_segments + 1)
    ]
    world_rows = [[] for _ in row_fractions]

    for along_index, point in enumerate(samples):
        tangent = _point_tangent(samples, along_index)
        if tangent is None:
            return None

        frame_dir = view_dir
        if snap_to_mesh:
            surf_normal = _retopo_snap_normal_at_point(context, point)
            if surf_normal is not None:
                if surf_normal.dot(-view_dir) < 0.0:
                    surf_normal = -surf_normal
                frame_dir = -surf_normal

        binormal = tangent.cross(frame_dir)
        if binormal.length <= EPSILON:
            binormal = tangent.cross(view_dir)
        if binormal.length <= EPSILON:
            fallback_up = Vector((1.0, 0.0, 0.0)) if abs(tangent.x) < 0.9 else Vector((0.0, 1.0, 0.0))
            binormal = tangent.cross(fallback_up)
        binormal.normalize()
        tilt = sample_tilts[along_index]
        if abs(tilt) > EPSILON:
            binormal = (Quaternion(tangent, tilt) @ binormal).normalized()

        local_half_width = world_half_width * (sample_radii[along_index] if along_index < len(sample_radii) else 1.0)
        for row_index, frac in enumerate(row_fractions):
            world_pos = point + binormal * (local_half_width * frac)
            if snap_to_mesh:
                world_pos = _retopo_snap_point_to_mesh(context, world_pos, snap_distance=snap_distance)
            world_rows[row_index].append(world_pos)

    vertices = [coordinate for row in world_rows for coordinate in row]
    faces = []
    columns = along_count + 1
    for row_index in range(len(world_rows) - 1):
        row_start = row_index * columns
        next_row_start = (row_index + 1) * columns
        for column_index in range(columns - 1):
            next_column = column_index + 1
            faces.append((
                row_start + column_index,
                row_start + next_column,
                next_row_start + next_column,
                next_row_start + column_index,
            ))

    return vertices, faces, samples


def _retopo_strip_commit(mesh, vertices, faces):
    """Commit a generated quad strip to the registered retopo mesh."""
    if not vertices or not faces:
        return False, []

    bm = bmesh.from_edit_mesh(mesh.data)
    world_to_local = mesh.matrix_world.inverted()

    new_vertices = [ bm.verts.new(world_to_local @ coordinate) for coordinate in vertices ]

    new_faces = []

    for face_indices in faces:
        try:
            new_faces.append( bm.faces.new([new_vertices[index] for index in face_indices]))
        except ValueError:
            continue

    if not new_faces:
        return False, []

    bmesh.ops.recalc_face_normals(bm, faces=new_faces)
    bm.normal_update()

    for vertex in new_vertices:
        vertex.select = True

    for face in new_faces:
        face.select = True
        for edge in face.edges:
            edge.select = True

    bm.verts.ensure_lookup_table()
    new_vertex_indices = [vertex.index for vertex in new_vertices]
    bmesh.update_edit_mesh( mesh.data, loop_triangles=True, destructive=True,)
    return True, new_vertex_indices


def _draw_retopo_strip(operator):
    """Draw the current strip preview grid in screen space."""
    if not operator.preview_screen_rows:
        return

    positions = []

    rows = operator.preview_screen_rows
    columns = len(rows[0]) if rows else 0

    for row in rows:
        for index in range(columns - 1):
            positions.extend([
                (row[index].x, row[index].y),
                (row[index + 1].x, row[index + 1].y),
            ])

    for column in range(columns):
        for row in range(len(rows) - 1):
            positions.extend([
                (rows[row][column].x, rows[row][column].y),
                (rows[row + 1][column].x, rows[row + 1][column].y),
            ])

    if not positions:
        return

    _retopo_draw_2d_lines(positions, RETOPO_STRIP_COLOR, width=2.0)


def _retopo_draw_brush_cursor(operator):
    """Draw the standard retopo brush radius and center marker."""
    center = ( operator.resize_center
        if operator.resize_active
        else operator.cursor
    )
    radius = operator.radius

    gpu.state.blend_set("ALPHA")

    draw_circle_2d( center, (1.0, 1.0, 1.0, 0.9), radius, segments=64,)
    draw_circle_2d( center, (1.0, 1.0, 1.0, 0.9), 2.0, segments=16,)

    gpu.state.blend_set("NONE")


def _draw_add_strips_brush(operator):
    """Draw the strip preview and Blender-style brush radius indicator."""
    _draw_retopo_strip(operator)
    _retopo_draw_brush_cursor(operator)


# Add strips operator
class HairMesh_OT_AddStrips(Operator):
    bl_idname = "cop.add_strips"
    bl_label = "Add Strips"
    bl_description = "Draw a stroke to create a snapped strip of quads"
    bl_options = {"REGISTER", "UNDO"}

    radius: FloatProperty(
        name="Radius", description="Half-width of the strip in screen pixels",
        default=RETOPO_STRIP_DEFAULT_RADIUS, min=2.0, max=200.0,
    )
    along_count: IntProperty(
        name="Along", description="Number of quad segments along the strip",
        default=6, min=1, max=200,
    )
    across_cuts: IntProperty(
        name="Cuts", description="Number of internal cuts across the strip",
        default=0, min=0, max=50,
    )
    snap_to_mesh: BoolProperty(
        name="Snap to Mesh", description="Project strip vertices onto visible reference meshes",
        default=True,
    )
    snap_distance: FloatProperty(
        name="Snap Offset", description="Offset snapped vertices along the surface normal",
        default=0.0, min=-10.0, max=10.0, step=0.1, subtype='DISTANCE',
    )

    @classmethod
    def poll(cls, context):
        return is_retopo_edit_context(context)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "radius")
        layout.prop(self, "along_count")
        layout.prop(self, "across_cuts")
        layout.prop(self, "snap_to_mesh")
        if self.snap_to_mesh:
            layout.prop(self, "snap_distance")

    def _preview(self, context):
        result = _retopo_strip_build_preview(
            context, self.screen_points, self.radius, self.along_count,
            across_cuts=self.across_cuts, snap_to_mesh=self.snap_to_mesh,
            snap_distance=self.snap_distance,
        )

        if result is None:
            self.preview_vertices = []
            self.preview_faces = []
            self.preview_screen_rows = []
            self.preview_centerline = []
            return False

        vertices, faces, screen_rows, centerline_world = result
        self.preview_vertices = vertices
        self.preview_faces = faces
        self.preview_screen_rows = screen_rows
        self.preview_centerline = centerline_world

        return True

    def execute(self, context):
        mesh = get_retopo_mesh(context)
        if mesh is None:
            self.report({'WARNING'}, "Enter Edit Mode on a mesh")
            return {'CANCELLED'}

        settings = context.scene.retopo
        use_initial_preview = getattr(self, "_initial_commit", False)
        self._initial_commit = False
        if not use_initial_preview or not getattr(self, "preview_vertices", None) or not getattr(self, "preview_faces", None):
            self.preview_vertices = []
            self.preview_faces = []
            self.preview_screen_rows = []
            self.preview_centerline = []

            world_pts = load_strip_guide_state(settings)
            if world_pts and len(world_pts) >= 2:
                view_dir = Vector(settings.guide_view_direction)
                world_half_width = (
                    settings.strip_world_per_px * self.radius
                    if settings.strip_world_per_px > EPSILON
                    else None
                )
                result = _retopo_strip_build_from_world_points(
                    context,
                    world_pts,
                    self.radius,
                    self.along_count,
                    across_cuts=self.across_cuts,
                    snap_to_mesh=self.snap_to_mesh,
                    snap_distance=self.snap_distance,
                    view_direction=view_dir,
                    world_half_width=world_half_width,
                )
                if result is None:
                    self.report({'WARNING'}, "Unable to generate a strip from the stroke")
                    return {'CANCELLED'}
                vertices, faces, _centerline_world = result
                self.preview_vertices = vertices
                self.preview_faces = faces
                self.preview_centerline = world_pts
            else:
                self.screen_points = load_strip_state(settings)
                if len(self.screen_points) < 2:
                    self.report({'WARNING'}, "Draw a strip stroke")
                    return {'CANCELLED'}
                if not self._preview(context):
                    self.report({'WARNING'}, "Unable to generate a strip from the stroke")
                    return {'CANCELLED'}

        # Redo/adjust: replace previously created shape instead of adding another.
        # Only on redo/rebuild (not the initial modal commit) to avoid deleting older strips.
        if not use_initial_preview:
            obj_name, vert_indices = load_created_verts(settings)
            if obj_name == mesh.name and (vert_indices or settings.created_shape_tag):
                _delete_created_strip_verts(mesh, vert_indices, settings.created_shape_tag)

        ok, new_vertex_indices = _retopo_strip_commit(mesh, self.preview_vertices, self.preview_faces)
        if not ok:
            self.report({'WARNING'}, "Generated strip is empty")
            return {'CANCELLED'}

        settings.strip_radius = self.radius
        settings.strip_along_count = self.along_count
        settings.strip_across_cuts = self.across_cuts
        settings.snap_to_mesh = self.snap_to_mesh
        settings.snap_distance = self.snap_distance
        if settings.strip_world_per_px <= EPSILON:
            columns = max(1, int(self.along_count)) + 1
            if len(self.preview_vertices) >= columns * 2 and self.radius > EPSILON:
                mid_col = columns // 2
                p_left = Vector(self.preview_vertices[mid_col])
                p_right = Vector(self.preview_vertices[len(self.preview_vertices) - columns + mid_col])
                settings.strip_world_per_px = max(EPSILON, (0.5 * (p_right - p_left).length) / float(self.radius))
        guide_points = self.preview_centerline if self.preview_centerline else [Vector((0, 0, 0)), Vector((0, 0, 0))]
        # Preserve per-point radius/twist when redoing with the same guide point count.
        prev = load_strip_guide_data(settings)
        prev_radii = [r for _p, r, _t in prev] if prev and len(prev) == len(guide_points) else None
        prev_twists = [t for _p, _r, t in prev] if prev and len(prev) == len(guide_points) else None
        store_strip_guide_state(
            settings,
            guide_points,
            self.radius, self.along_count, self.across_cuts, self.snap_to_mesh, self.snap_distance,
            control_count=_compute_adaptive_control_points(guide_points),
            point_radii=prev_radii,
            point_twists=prev_twists,
        )
        store_created_shape(settings, mesh, new_vertex_indices)

        return {'FINISHED'}

    def _cleanup(self, context=None):
        if getattr(self, "draw_handler", None) is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self.draw_handler, "WINDOW")
            except Exception:
                pass
            self.draw_handler = None
        if context is not None and getattr(context, "area", None) is not None:
            context.area.tag_redraw()

    def _cancel_stroke(self):
        self.screen_points.clear()
        self.preview_vertices.clear()
        self.preview_faces.clear()
        self.preview_screen_rows.clear()

    def invoke(self, context, event):
        if not self.poll(context):
            self.report({'WARNING'}, "Enter Edit Mode on a mesh")
            return {'CANCELLED'}

        settings = context.scene.retopo
        self.snap_to_mesh = True
        self.snap_distance = settings.snap_distance
        self.radius = settings.strip_radius
        self.along_count = settings.strip_along_count
        self.across_cuts = settings.strip_across_cuts

        self.region = context.region
        self.rv3d = context.space_data.region_3d
        self.screen_points = []
        self.preview_vertices = []
        self.preview_faces = []
        self.preview_screen_rows = []
        self.drawing = False
        self.resize_active = False
        self.cursor = Vector((event.mouse_region_x, event.mouse_region_y))
        self.resize_center = self.cursor.copy()
        self.draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            _draw_add_strips_brush, (self,), "WINDOW", "POST_PIXEL",
            )

        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if not self.poll(context):
            self._cleanup(context)
            return {'CANCELLED'}

        # Blender-style F brush radius control.
        if event.type == 'F' and event.value == 'PRESS' and not self.drawing:
            self.resize_active = True
            self.resize_center = Vector((event.mouse_region_x, event.mouse_region_y))
            self.resize_start_radius = self.radius
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if self.resize_active:
            if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
                delta_x = event.mouse_region_x - self.resize_center.x
                self.radius = max(2.0, min(200.0, self.resize_start_radius + delta_x))
                self._preview(context)
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}

            if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                self.resize_active = False
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}

            if event.type == 'ESC':
                self.radius = self.resize_start_radius
                self.resize_active = False
                self._cleanup()
                _retopo_switch_to_tweak()
                return {'CANCELLED'}

            if event.type == 'RIGHTMOUSE':
                self.radius = self.resize_start_radius
                self.resize_active = False
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}

            return {'RUNNING_MODAL'}

        # Viewport navigation. Pass these events through to Blender's
        # native View3D navigation, matching the other retopo brushes.
        if _retopo_is_view_navigation_event(event):
            return {'PASS_THROUGH'}

        # ESC exits the tool and returns to Tweak.
        if event.type == 'ESC':
            self._cancel_stroke()
            self._cleanup()
            _retopo_switch_to_tweak()
            return {'CANCELLED'}

        # RIGHT MOUSE cancels the current action or exits the tool.
        if event.type == 'RIGHTMOUSE' and event.value == 'PRESS':
            if self.drawing:
                self.drawing = False
                self._cancel_stroke()
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}

            self._cleanup()
            return {'CANCELLED'}

        if event.type == 'WHEELUPMOUSE' and event.value == 'PRESS':
            if event.ctrl:
                self.along_count = min(200, self.along_count + 1)
            else:
                self.radius = min(200.0, self.radius * 1.1)

            self._preview(context)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'WHEELDOWNMOUSE' and event.value == 'PRESS':
            if event.ctrl:
                self.along_count = max(1, self.along_count - 1)
            else:
                self.radius = max(2.0, self.radius / 1.1)

            self._preview(context)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            point = Vector((event.mouse_region_x, event.mouse_region_y))
            self.cursor = point

            if _retopo_project_point(context, point) is None:
                return {'RUNNING_MODAL'}

            self._cancel_stroke()
            self.screen_points.append(point)
            self.drawing = True
            return {'RUNNING_MODAL'}

        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            point = Vector((event.mouse_region_x, event.mouse_region_y))
            self.cursor = point

            if self.drawing and _retopo_project_point(context, point) is not None:
                _retopo_strip_add_screen_point(self.screen_points, point)
                self._preview(context)

            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if not self.drawing:
                return {'RUNNING_MODAL'}

            self.drawing = False

            if len(self.screen_points) >= 2 and self._preview(context):
                settings = context.scene.retopo
                store_strip_state(settings, self.screen_points)
                rv3d = getattr(context.space_data, "region_3d", None) if context.space_data else None
                if rv3d is not None:
                    settings.guide_view_direction = tuple((rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))).normalized())
                columns = max(1, int(self.along_count)) + 1
                if len(self.preview_vertices) >= columns * 2 and self.radius > EPSILON:
                    mid_col = columns // 2
                    p_left = Vector(self.preview_vertices[mid_col])
                    p_right = Vector(self.preview_vertices[len(self.preview_vertices) - columns + mid_col])
                    settings.strip_world_per_px = max(EPSILON, (0.5 * (p_right - p_left).length) / float(self.radius))
                if self.preview_centerline:
                    store_strip_guide_state(
                        settings,
                        self.preview_centerline,
                        self.radius, self.along_count, self.across_cuts,
                        self.snap_to_mesh, self.snap_distance,
                        control_count=_compute_adaptive_control_points(self.preview_centerline),
                    )
                self._cleanup()
                self._initial_commit = True
                bpy.ops.ed.undo_push(message="Before Add Strips")
                result = self.execute(context)

                if 'FINISHED' in result:
                    _retopo_switch_to_tweak()

                context.area.tag_redraw()
                return result

            self._cancel_stroke()
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        return {'RUNNING_MODAL'}

    def cancel(self, context):
        self._cleanup()


# ADD STROKE GUIDE TOOL
def _draw_retopo_guides(operator):
    """Draw stored and current retopology guide strokes in screen space."""
    positions = []

    strokes = list(operator.completed_strokes)
    if operator.current_world_points:
        strokes.append(operator.current_world_points)

    region = operator.region
    rv3d = operator.rv3d

    if region is None or rv3d is None:
        return

    for stroke in strokes:
        if len(stroke) < 2:
            continue

        previous = view3d_utils.location_3d_to_region_2d( region, rv3d, stroke[0],)

        if previous is None:
            continue

        for point in stroke[1:]:
            current = view3d_utils.location_3d_to_region_2d( region, rv3d, point,)

            if current is None:
                previous = None
                continue

            if previous is None:
                previous = current
                continue

            positions.extend([ (previous.x, previous.y), (current.x, current.y), ])

            previous = current

    if not positions:
        return

    _retopo_draw_2d_lines(positions, RETOPO_STRIP_COLOR, width=2.0)


class HairMesh_OT_AddStroke(Operator):
    bl_idname = "cop.add_stroke"
    bl_label = "Add Stroke"
    bl_description = "Draw multiple retopology guide strokes"
    bl_options = {"REGISTER", "UNDO"}

    cuts: IntProperty(
        name="Along Cuts", description="Number of internal cuts along each stroke",
        default=ADD_STROKE_DEFAULT_ALONG, min=0, max=200,
    )
    across_cuts: IntProperty(
        name="Across Cuts", description="Number of internal cuts across the strip",
        default=0, min=0, max=64,
    )
    strip_width: FloatProperty(
        name="Strip Width", description="Width of the strip when using a single stroke",
        default=0.1, min=0.001, max=10.0,
    )
    snap_to_mesh: BoolProperty(
        name="Snap to Mesh", description="Project generated surface vertices onto visible reference meshes",
        default=True,
    )
    snap_distance: FloatProperty(
        name="Snap Offset", description="Offset snapped vertices along the surface normal",
        default=0.0, min=-10.0, max=10.0, step=0.1, subtype='DISTANCE',
    )

    @classmethod
    def poll(cls, context):
        return is_retopo_edit_context(context)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "cuts")
        layout.prop(self, "across_cuts")
        layout.prop(self, "strip_width")
        layout.prop(self, "snap_to_mesh")
        if self.snap_to_mesh:
            layout.prop(self, "snap_distance")



    def _cleanup(self, context):
        if getattr(self, "draw_handler", None) is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove( self.draw_handler, "WINDOW",)
            except Exception:
                pass

            self.draw_handler = None

        if self.area is not None:
            self.area.tag_redraw()

    def _cancel_current_stroke(self):
        self.current_screen_points.clear()
        self.current_world_points.clear()
        self.drawing = False

    def _load_existing_guides(self, settings):
        self.completed_strokes = []

        if settings.guide_source != "ADD_STROKE":
            return

        guide = load_guide_state(settings)

        if guide is None:
            return

        for spline in guide.splines:
            self.completed_strokes.append([ point.copy() for point in spline.points ])

    def _get_reference_cuts(self, mesh):
        bm = bmesh.from_edit_mesh(mesh.data)
        selected_edge_count = sum(
            1 for edge in bm.edges
            if edge.is_valid and edge.select
        )

        if selected_edge_count <= 0:
            return ADD_STROKE_DEFAULT_ALONG

        # Selected reference edges define the number of internal cuts
        # between the two end boundaries of the generated surface.
        return max(0, selected_edge_count - 1)

    def _store_guides(self, context):
        guide = RetopoGuide(source="ADD_STROKE")

        for stroke in self.completed_strokes:
            if len(stroke) < 2:
                continue

            guide.splines.append( RetopoGuideSpline( points=[point.copy() for point in stroke]))

        store_guide_state(
            context.scene.retopo,
            guide if guide.splines else None,
        )

    def execute(self, context):
        mesh = get_retopo_mesh(context)

        if mesh is None:
            self.report( {'WARNING'}, "Enter Edit Mode on a mesh",)
            return {'CANCELLED'}

        settings = context.scene.retopo
        guide = load_guide_state(settings)

        if guide is None:
            self.report( {'WARNING'}, "Draw a retopology guide",)
            return {'CANCELLED'}

        guide_analysis = analyze_guide(guide)

        if len(guide_analysis.splines) < 1:
            self.report( {'WARNING'}, "At least one guide stroke is required",)
            return {'CANCELLED'}

        surface_settings = SurfaceGenerationSettings(
            along_count=self.cuts,
            across_count=self.across_cuts,
        )

        view_3d = context.space_data
        rv3d = getattr(view_3d, "region_3d", None) if view_3d else None
        view_direction = (
            (rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))).normalized()
            if rv3d is not None
            else None
        )
        if view_direction is not None:
            settings.guide_view_direction = tuple(view_direction)

        patch = generate_surface(
            guide_analysis,
            surface_settings,
            single_stroke_width=self.strip_width,
            view_direction=view_direction,
        )

        if patch is None:
            self.report( {'WARNING'}, "Unable to generate a surface from the guides",)
            return {'CANCELLED'}

        if self.snap_to_mesh:
            patch = SurfacePatch(
                vertices=[
                    _retopo_snap_point_to_mesh(context, v, snap_distance=self.snap_distance)
                    for v in patch.vertices
                ],
                faces=patch.faces,
            )

        settings.snap_to_mesh = self.snap_to_mesh
        settings.snap_distance = self.snap_distance

        # Redo/adjust: replace previously created shape instead of adding another.
        # Only for redo/rebuild (operator was not run via modal creation path).
        is_redo = not bool(getattr(self, "completed_strokes", []))
        if is_redo:
            obj_name, vert_indices = load_created_verts(settings)
            if obj_name == mesh.name and (vert_indices or settings.created_shape_tag):
                _delete_created_strip_verts(mesh, vert_indices, settings.created_shape_tag)

        ok, new_vertex_indices = commit_surface(context, mesh, patch)
        if not ok:
            self.report({'WARNING'}, "Generated surface is empty")
            return {'CANCELLED'}

        # Keep guide data available for F9/regeneration and for the Edit Shape tool.
        settings.guide_source = "ADD_STROKE"
        store_created_shape(settings, mesh, new_vertex_indices)

        return {'FINISHED'}

    def _add_surface(self, context):
        if len(self.completed_strokes) < 1:
            self.report( {'WARNING'}, "At least one guide stroke is required",)
            return {'RUNNING_MODAL'}

        # Simplify drawn strokes to a few editable control points.
        simplified = []
        for stroke in self.completed_strokes:
            if len(stroke) < 2:
                continue
            simplified.append(_resample_world_points(stroke, 3))
        self.completed_strokes = simplified
        self._store_guides(context)

        result = self.execute(context)

        if 'FINISHED' not in result:
            return {'RUNNING_MODAL'}

        self._cleanup(context)
        _retopo_switch_to_tweak()

        return result

    def invoke(self, context, event):
        if not self.poll(context):
            self.report( {'WARNING'}, "Enter Edit Mode on a mesh",)
            return {'CANCELLED'}

        self.area = context.area
        self.region = context.region
        self.rv3d = context.space_data.region_3d
        self.cursor = Vector(( event.mouse_region_x, event.mouse_region_y,))

        settings = context.scene.retopo
        self.snap_to_mesh = True
        self.snap_distance = settings.snap_distance

        # Selected retopo edges are used only as a topology-density reference.
        # Selected edges define internal cuts; with no edge selection,
        # fall back to the default cut count.
        self.reference_edge_indices = [
            edge.index
            for edge in bmesh.from_edit_mesh(context.edit_object.data).edges
            if edge.is_valid and edge.select
        ]
        self.cuts = self._get_reference_cuts(context.edit_object)

        self.current_screen_points = []
        self.current_world_points = []
        self.completed_strokes = []
        self.drawing = False

        self._load_existing_guides(settings)

        self.draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            _draw_retopo_guides, (self,), "WINDOW", "POST_PIXEL",
        )

        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()

        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if not self.poll(context):
            self._cleanup(context)
            return {'CANCELLED'}

        # F builds a surface from the completed guide strokes.
        # The Add Stroke operator owns the surface generation so Blender
        # gets one normal undo/F9 operation instead of a nested operator.
        if ( event.type == 'F' and event.value == 'PRESS' and not self.drawing):
            return self._add_surface(context)

        # Undo the most recently completed guide stroke.
        # Add Stroke keeps its own guide history so Ctrl+Z cannot undo
        # unrelated mesh edits while this modal tool is active.
        if ( event.type == 'Z' and event.value == 'PRESS' and event.ctrl):
            if self.drawing:
                self._cancel_current_stroke()
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}

            if self.completed_strokes:
                self.completed_strokes.pop()
                self._store_guides(context)
                context.area.tag_redraw()

            return {'RUNNING_MODAL'}

        # ESC exits the guide tool and returns to Tweak.
        if event.type == 'ESC':
            self._cancel_current_stroke()
            self._cleanup(context)
            _retopo_switch_to_tweak()
            return {'CANCELLED'}

        # RMB cancels only the current stroke while drawing.
        # When idle, RMB exits the guide tool but preserves completed guides.
        if event.type == 'RIGHTMOUSE' and event.value == 'PRESS':
            if self.drawing:
                self._cancel_current_stroke()
                context.area.tag_redraw()
                return {'RUNNING_MODAL'}

            self._cleanup(context)
            return {'CANCELLED'}

        # Viewport navigation.
        if _retopo_is_view_navigation_event(event):
            return {'PASS_THROUGH'}

        # Mouse movement.
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            point = Vector(( event.mouse_region_x, event.mouse_region_y,))

            self.cursor = point

            if self.drawing:
                delta = ( point - self.current_screen_points[-1]
                    if self.current_screen_points
                    else point
                )

                if delta.length >= RETOPO_GUIDE_MIN_POINT_DISTANCE:
                    fallback_depth = (
                        self.current_world_points[-1]
                        if self.current_world_points
                        else None
                    )
                    hit = _retopo_project_point(
                        context, point, fallback_depth=fallback_depth, snap_to_mesh=self.snap_to_mesh,
                    )

                    if hit is not None:
                        self.current_screen_points.append(point)
                        self.current_world_points.append(hit[0])

            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        # Start a new guide stroke.
        if ( event.type == 'LEFTMOUSE' and event.value == 'PRESS'):
            point = Vector(( event.mouse_region_x, event.mouse_region_y,))

            hit = _retopo_project_point(context, point, snap_to_mesh=self.snap_to_mesh)

            if hit is None:
                return {'RUNNING_MODAL'}

            self.current_screen_points = [point]
            self.current_world_points = [hit[0]]
            self.drawing = True

            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        # Finish the current guide stroke.
        if ( event.type == 'LEFTMOUSE' and event.value == 'RELEASE'):
            if not self.drawing:
                return {'RUNNING_MODAL'}

            self.drawing = False

            if len(self.current_world_points) >= 2:
                self.completed_strokes.append([ point.copy() for point in self.current_world_points ])
                self._store_guides(context)

            self.current_screen_points.clear()
            self.current_world_points.clear()

            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        return {'RUNNING_MODAL'}

    def cancel(self, context):
        self._cleanup(context)


# Retopology properties
class RetopoSettings(PropertyGroup):
    strip_radius: FloatProperty(
        name="Strip Radius", description="Half-width of Add Strips in screen pixels",
        default=RETOPO_STRIP_DEFAULT_RADIUS, min=2.0, max=200.0,
    )
    strip_world_per_px: FloatProperty(
        name="Strip World Scale", description="World units per pixel at strip creation time",
        default=0.0, options={'HIDDEN'},
    )
    strip_along_count: IntProperty(
        name="Strip Along", description="Number of quad segments along Add Strips",
        default=6, min=1, max=200,
    )
    strip_across_cuts: IntProperty(
        name="Strip Cuts", description="Number of internal cuts across Add Strips",
        default=0, min=0, max=50,
    )
    snap_to_mesh: BoolProperty(
        name="Snap to Mesh", description="Project generated vertices onto visible reference meshes",
        default=True,
    )
    snap_distance: FloatProperty(
        name="Snap Offset", description="Offset snapped vertices along the surface normal",
        default=0.0, min=-10.0, max=10.0, step=0.1, subtype='DISTANCE',
    )
    strip_points: CollectionProperty(type=RetopoGuidePoint)
    strip_guide_points: CollectionProperty(type=RetopoGuidePoint)
    guide_source: StringProperty(options={'HIDDEN'})
    guide_splines: CollectionProperty(type=RetopoGuideSplineState)
    guide_view_direction: FloatVectorProperty(
        name="Guide Frame",
        description="Stable orientation used when generating a single-stroke surface",
        size=3,
        default=(0.0, 0.0, -1.0),
        options={'HIDDEN'},
    )
    created_vert_indices: CollectionProperty(type=RetopoIntItem)
    created_object_name: StringProperty(options={'HIDDEN'})
    created_shape_tag: IntProperty(default=0, options={'HIDDEN'})


# EDIT SHAPE TOOL (post-creation editing for strips/strokes)
def _compute_adaptive_control_points(points, min_points=3, max_points=6, angle_step_deg=30.0):
    """Choose a minimal control-point count that preserves the polyline's curvature."""
    if len(points) <= min_points:
        return max(2, len(points))
    total_angle = 0.0
    for i in range(1, len(points) - 1):
        v1 = points[i] - points[i - 1]
        v2 = points[i + 1] - points[i]
        if v1.length > EPSILON and v2.length > EPSILON:
            total_angle += math.degrees(v1.angle(v2, 0.0))
    needed = int(round(total_angle / angle_step_deg)) + min_points
    return max(min_points, min(max_points, needed))


def _retopo_find_point_under_mouse(context, world_points, mouse_x, mouse_y, radius=14.0):
    region = context.region
    rv3d = context.space_data.region_3d
    if region is None or rv3d is None:
        return -1
    best = -1
    best_dist = radius
    for i, co in enumerate(world_points):
        screen = view3d_utils.location_3d_to_region_2d(region, rv3d, co)
        if screen is None:
            continue
        d = (Vector((screen.x, screen.y)) - Vector((mouse_x, mouse_y))).length
        if d < best_dist:
            best_dist = d
            best = i
    return best


def _retopo_find_segment_under_mouse(context, world_points, mouse_x, mouse_y, max_dist=24.0):
    region = context.region
    rv3d = context.space_data.region_3d
    if region is None or rv3d is None or len(world_points) < 2:
        return -1
    mouse = Vector((mouse_x, mouse_y))
    best = -1
    best_dist = max_dist
    for i in range(len(world_points) - 1):
        a = view3d_utils.location_3d_to_region_2d(region, rv3d, world_points[i])
        b = view3d_utils.location_3d_to_region_2d(region, rv3d, world_points[i + 1])
        if a is None or b is None:
            continue
        ab = Vector((b.x - a.x, b.y - a.y))
        ab_len_sq = ab.length_squared
        if ab_len_sq <= EPSILON:
            continue
        t = max(0.0, min(1.0, (mouse - Vector((a.x, a.y))).dot(ab) / ab_len_sq))
        proj = Vector((a.x, a.y)) + ab * t
        d = (mouse - proj).length
        if d < best_dist:
            best_dist = d
            best = i
    return best


def _subdivide_longest_segment(points, target_count):
    """Add points by subdividing the longest segments so the polyline shape stays identical."""
    pts = [Vector(p) for p in points]
    while len(pts) < target_count and len(pts) >= 2:
        best_idx = 0
        best_len = -1.0
        for i in range(len(pts) - 1):
            seg_len = (pts[i + 1] - pts[i]).length_squared
            if seg_len > best_len:
                best_len = seg_len
                best_idx = i
        mid = (pts[best_idx] + pts[best_idx + 1]) * 0.5
        pts.insert(best_idx + 1, mid)
    return pts


def _retopo_draw_edit_points(context, world_points, active_index=-1, point_radii=None):
    region = context.region
    rv3d = context.space_data.region_3d
    if region is None or rv3d is None:
        return
    positions = []
    for i in range(len(world_points) - 1):
        a = view3d_utils.location_3d_to_region_2d(region, rv3d, world_points[i])
        b = view3d_utils.location_3d_to_region_2d(region, rv3d, world_points[i + 1])
        if a is None or b is None:
            continue
        positions.extend([(a.x, a.y), (b.x, b.y)])
    if positions:
        _retopo_draw_2d_lines(positions, (1.0, 0.55, 0.1, 0.9), width=2.0)

    gpu.state.blend_set("ALPHA")
    for i, co in enumerate(world_points):
        screen = view3d_utils.location_3d_to_region_2d(region, rv3d, co)
        if screen is None:
            continue
        color = (1.0, 0.9, 0.2, 1.0) if i == active_index else (1.0, 0.45, 0.08, 1.0)
        draw_circle_2d((screen.x, screen.y), (0.05, 0.05, 0.05, 1.0), 10.0, segments=24)
        draw_circle_2d((screen.x, screen.y), color, 6.5, segments=24)
        if point_radii and i < len(point_radii):
            r = 10.0 + max(0.0, float(point_radii[i]) - 1.0) * 10.0
            draw_circle_2d((screen.x, screen.y), (1.0, 0.6, 0.2, 0.25), r, segments=32)
    gpu.state.blend_set("NONE")


def _draw_edit_shape(operator):
    context = bpy.context
    radii = getattr(operator, "point_radii", None)
    _retopo_draw_edit_points(context, operator.points, operator.active_index, point_radii=radii)

    mode = getattr(operator, "gizmo_mode", "OFF")
    if mode == "OFF":
        return
    if operator.active_index < 0 or operator.active_index >= len(operator.points):
        return

    region = context.region
    rv3d = context.space_data.region_3d
    pivot = operator.points[operator.active_index]
    center = view3d_utils.location_3d_to_region_2d(region, rv3d, pivot)
    if center is None:
        return

    radius = 42.0
    gpu.state.blend_set("ALPHA")

    if mode == "RADIUS":
        # Orange radius handle (Nomad-style per-point radius).
        pr = 1.0
        if radii and operator.active_index < len(radii):
            pr = float(radii[operator.active_index])
        handle_len = 28.0 + max(0.0, pr) * 18.0
        hx, hy = center.x + handle_len, center.y
        _retopo_draw_2d_lines([(center.x, center.y), (hx, hy)], (1.0, 0.55, 0.1, 0.95), width=2.0)
        _retopo_draw_2d_lines([(hx, hy - 6), (hx, hy + 6)], (1.0, 0.55, 0.1, 0.95), width=2.0)
        draw_circle_2d((hx, hy), (1.0, 0.55, 0.1, 1.0), 6.0, segments=20)
        # faint preview ring
        draw_circle_2d((center.x, center.y), (1.0, 0.55, 0.1, 0.25), max(8.0, handle_len), segments=48)

    elif mode == "TWIST":
        # Pink twist handle (Nomad-style per-point twist).
        tw = 0.0
        twists = getattr(operator, "point_twists", None)
        if twists and operator.active_index < len(twists):
            tw = float(twists[operator.active_index])
        draw_circle_2d((center.x, center.y), (0.95, 0.35, 0.85, 0.9), radius, segments=64)
        tip = (center.x + math.cos(tw) * radius, center.y + math.sin(tw) * radius)
        _retopo_draw_2d_lines([(center.x, center.y), tip], (0.95, 0.35, 0.85, 1.0), width=2.5)
        draw_circle_2d(tip, (0.95, 0.35, 0.85, 1.0), 6.0, segments=20)
        _retopo_draw_2d_lines([(center.x - radius, center.y), (center.x + radius, center.y)], (0.95, 0.35, 0.85, 0.2), width=1.0)

    gpu.state.blend_set("NONE")


def _retopo_radius_handle_hit(context, world_point, mouse_x, mouse_y, point_radius=1.0):
    region = context.region
    rv3d = context.space_data.region_3d
    center = view3d_utils.location_3d_to_region_2d(region, rv3d, world_point)
    if center is None:
        return False
    handle_len = 28.0 + max(0.0, float(point_radius)) * 18.0
    hx, hy = center.x + handle_len, center.y
    return (Vector((mouse_x, mouse_y)) - Vector((hx, hy))).length <= 10.0


def _retopo_twist_handle_hit(context, world_point, mouse_x, mouse_y, twist=0.0, radius=42.0):
    region = context.region
    rv3d = context.space_data.region_3d
    center = view3d_utils.location_3d_to_region_2d(region, rv3d, world_point)
    if center is None:
        return False
    tip = Vector((center.x + math.cos(twist) * radius, center.y + math.sin(twist) * radius))
    return (Vector((mouse_x, mouse_y)) - tip).length <= 10.0


def _insert_guide_point(context, points, mouse_x, mouse_y, threshold=12.0):
    region = context.region
    rv3d = context.space_data.region_3d
    if region is None or rv3d is None or len(points) < 2:
        return None
    mouse = Vector((mouse_x, mouse_y))
    best_index = None
    best_distance = threshold
    best_co = None
    for i in range(len(points) - 1):
        a = view3d_utils.location_3d_to_region_2d(region, rv3d, points[i])
        b = view3d_utils.location_3d_to_region_2d(region, rv3d, points[i + 1])
        if a is None or b is None:
            continue
        a2 = Vector((a.x, a.y))
        b2 = Vector((b.x, b.y))
        ab = b2 - a2
        denom = ab.length_squared
        if denom <= 1e-8:
            t = 0.0
            proj = a2
        else:
            t = max(0.0, min(1.0, (mouse - a2).dot(ab) / denom))
            proj = a2 + ab * t
        distance = (mouse - proj).length
        if distance < best_distance:
            best_distance = distance
            best_index = i + 1
            best_co = points[i].lerp(points[i + 1], t)
    if best_index is None:
        return None
    return points[:best_index] + [best_co] + points[best_index:]


def _delete_created_strip_verts(mesh, vert_indices, tag=0):
    bm = bmesh.from_edit_mesh(mesh.data)
    bm.verts.ensure_lookup_table()
    to_delete = []
    if tag:
        layer = bm.verts.layers.int.get("hairmesh_shape_id")
        if layer is not None:
            to_delete = [vert for vert in bm.verts if vert.is_valid and vert[layer] == tag]
    if not to_delete and not vert_indices:
        return False
    seen = set()
    if not to_delete:
        for idx in vert_indices:
            if idx < 0 or idx >= len(bm.verts):
                continue
            v = bm.verts[idx]
            if v.is_valid and idx not in seen:
                to_delete.append(v)
                seen.add(idx)
    if not to_delete:
        return False
    bmesh.ops.delete(bm, geom=to_delete, context='VERTS')
    bmesh.update_edit_mesh(mesh.data, loop_triangles=True, destructive=True)
    return True


class HairMesh_OT_EditShape(Operator):
    bl_idname = "cop.edit_shape"
    bl_label = "Edit Shape"
    bl_description = "Edit the last created strip/stroke guide and regenerate the mesh"
    bl_options = {"REGISTER", "UNDO"}

    control_points: IntProperty(
        name="Points",
        description="Number of editable control points for the guide",
        default=3, min=2, max=32,
    )
    radius: FloatProperty(
        name="Radius",
        description="Half-width of the strip in pixels",
        default=20.0, min=1.0, max=200.0,
    )
    along_count: IntProperty(
        name="Along",
        description="Number of quad segments along the strip/stroke",
        default=8, min=1, max=64,
    )
    across_cuts: IntProperty(
        name="Across",
        description="Number of subdivisions across the strip",
        default=0, min=0, max=16,
    )
    snap_to_mesh: BoolProperty(
        name="Snap",
        description="Snap generated vertices to visible meshes",
        default=True,
    )
    snap_distance: FloatProperty(
        name="Snap Distance",
        description="Offset distance along the surface normal",
        default=0.0, min=-1.0, max=1.0,
    )
    points_data: CollectionProperty(type=RetopoGuidePoint, options={'HIDDEN'})
    source_mode: StringProperty(default="", options={'HIDDEN'})

    def _sync_points_data(self):
        self.points_data.clear()
        radii = getattr(self, "point_radii", None) or [1.0] * len(self.points)
        twists = getattr(self, "point_twists", None) or [0.0] * len(self.points)
        for i, p in enumerate(self.points):
            item = self.points_data.add()
            item.co = (p.x, p.y, p.z)
            item.radius = float(radii[i]) if i < len(radii) else 1.0
            item.twist = float(twists[i]) if i < len(twists) else 0.0
        self.source_mode = self.source

    @classmethod
    def poll(cls, context):
        return is_retopo_edit_context(context)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "control_points")
        if getattr(self, "source", context.scene.retopo.guide_source) == "ADD_STRIP":
            layout.prop(self, "radius")
            layout.prop(self, "along_count")
            layout.prop(self, "across_cuts")
        else:
            layout.prop(self, "along_count")
        layout.prop(self, "snap_to_mesh")
        if self.snap_to_mesh:
            layout.prop(self, "snap_distance")

    def _cleanup(self, context=None):
        if getattr(self, "draw_handler", None) is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self.draw_handler, "WINDOW")
            except Exception:
                pass
            self.draw_handler = None
        if context is not None and getattr(context, "area", None) is not None:
            context.area.tag_redraw()

    def _load_points(self, context):
        settings = context.scene.retopo
        source = settings.guide_source
        radii = None
        twists = None
        if source == "ADD_STRIP":
            data = load_strip_guide_data(settings)
            if data:
                pts = [p for p, _r, _t in data]
                radii = [r for _p, r, _t in data]
                twists = [t for _p, _r, t in data]
            else:
                pts = None
        else:
            guide = load_guide_state(settings)
            if guide and guide.splines:
                spline = guide.splines[0]
                pts = [Vector(p) for p in spline.points]
                radii = list(spline.radii) if getattr(spline, "radii", None) and len(spline.radii) == len(pts) else [1.0] * len(pts)
                twists = list(spline.twists) if getattr(spline, "twists", None) and len(spline.twists) == len(pts) else [0.0] * len(pts)
            else:
                pts = None
        if not pts or len(pts) < 2:
            return None, None, None, source
        pts = [Vector(p) for p in pts]
        if radii is None or len(radii) != len(pts):
            radii = [1.0] * len(pts)
        if twists is None or len(twists) != len(pts):
            twists = [0.0] * len(pts)
        if len(pts) != self.control_points:
            # Resample positions and interpolate attrs by index proportion.
            old_pts, old_radii, old_twists = pts, radii, twists
            pts = _resample_world_points(old_pts, self.control_points)
            radii = []
            twists = []
            for i in range(len(pts)):
                t = i / max(1, len(pts) - 1)
                src = t * (len(old_pts) - 1)
                j = min(int(src), len(old_pts) - 2)
                f = src - j
                radii.append(old_radii[j] * (1 - f) + old_radii[j + 1] * f)
                twists.append(old_twists[j] * (1 - f) + old_twists[j + 1] * f)
        return pts, radii, twists, ("ADD_STRIP" if source == "ADD_STRIP" else "ADD_STROKE")

    def invoke(self, context, event):
        if not self.poll(context):
            self.report({'WARNING'}, "Enter Edit Mode on a mesh")
            return {'CANCELLED'}

        settings = context.scene.retopo
        source = settings.guide_source
        if source == "ADD_STRIP":
            raw_pts = load_strip_guide_state(settings)
        else:
            guide = load_guide_state(settings)
            raw_pts = guide.splines[0].points if guide and guide.splines else None
        if not raw_pts or len(raw_pts) < 2:
            self.report({'WARNING'}, "No strip/stroke guide to edit. Create a strip or stroke first")
            return {'CANCELLED'}

        self.control_points = _compute_adaptive_control_points([Vector(p) for p in raw_pts])
        self.radius = settings.strip_radius
        self.along_count = settings.strip_along_count
        self.across_cuts = settings.strip_across_cuts
        self.snap_to_mesh = settings.snap_to_mesh
        self.snap_distance = settings.snap_distance
        pts, radii, twists, source = self._load_points(context)
        if not pts:
            self.report({'WARNING'}, "No strip/stroke guide to edit. Create a strip or stroke first")
            return {'CANCELLED'}

        self.points = [p.copy() for p in pts]
        self.point_radii = list(radii) if radii else [1.0] * len(self.points)
        self.point_twists = list(twists) if twists else [0.0] * len(self.points)
        self.undo_stack = []
        self.source = source
        self._sync_points_data()
        self.active_index = -1
        self.dragging = False
        self.rotating = False
        self.rotation_current_angle = None
        self.gizmo_mode = "OFF"  # OFF, ROTATE, RADIUS, TWIST
        self.handle_drag = None
        self.area = context.area
        self.region = context.region
        self.rv3d = context.space_data.region_3d
        self.draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            _draw_edit_shape, (self,), "WINDOW", "POST_PIXEL",
        )
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        self.report({'INFO'}, "Drag points, Enter to apply, RMB/Esc to cancel, +/- to change points")
        return {'RUNNING_MODAL'}

    def execute(self, context):
        # Redo/execute path: use preserved edited points (if any) and current Redo properties.
        settings = context.scene.retopo
        settings.strip_radius = self.radius
        settings.strip_along_count = self.along_count
        settings.strip_across_cuts = self.across_cuts
        settings.snap_to_mesh = self.snap_to_mesh
        settings.snap_distance = self.snap_distance

        pts = [Vector(item.co) for item in self.points_data] if len(self.points_data) >= 2 else None
        radii = [float(item.radius) for item in self.points_data] if len(self.points_data) >= 2 else None
        twists = [float(item.twist) for item in self.points_data] if len(self.points_data) >= 2 else None
        source = self.source_mode or ("ADD_STRIP" if settings.guide_source == "ADD_STRIP" else "ADD_STROKE")

        if pts and len(pts) >= 2:
            if radii is None or len(radii) != len(pts):
                radii = [1.0] * len(pts)
            if twists is None or len(twists) != len(pts):
                twists = [0.0] * len(pts)
            if self.control_points != len(pts):
                old_pts, old_radii, old_twists = pts, radii, twists
                pts = _resample_world_points(old_pts, self.control_points)
                radii = []
                twists = []
                for i in range(len(pts)):
                    t = i / max(1, len(pts) - 1)
                    src = t * (len(old_pts) - 1)
                    j = min(int(src), len(old_pts) - 2)
                    f = src - j
                    radii.append(old_radii[j] * (1 - f) + old_radii[j + 1] * f)
                    twists.append(old_twists[j] * (1 - f) + old_twists[j + 1] * f)
            self.points = pts
            self.point_radii = radii
            self.point_twists = twists
            self.source = source
            self._sync_points_data()
        else:
            pts, radii, twists, source = self._load_points(context)
            if not pts:
                return {'CANCELLED'}
            self.points = pts
            self.point_radii = radii
            self.point_twists = twists
            self.source = source
            self._sync_points_data()

        return {'FINISHED'} if self._apply(context) else {'CANCELLED'}

    def _apply(self, context):
        mesh = get_retopo_mesh(context)
        if mesh is None:
            return False
        settings = context.scene.retopo
        obj_name, vert_indices = load_created_verts(settings)
        def remove_previous_shape():
            if obj_name == mesh.name and (vert_indices or settings.created_shape_tag):
                _delete_created_strip_verts(mesh, vert_indices, settings.created_shape_tag)

        if self.source == "ADD_STRIP":
            view_3d = context.space_data
            rv3d = getattr(view_3d, "region_3d", None) if view_3d else None
            view_direction = Vector(settings.guide_view_direction)
            if view_direction.length <= EPSILON:
                view_direction = (
                    (rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))).normalized()
                    if rv3d is not None
                    else Vector((0.0, 0.0, -1.0))
                )

            stored_world_half_width = (
                settings.strip_world_per_px * settings.strip_radius
                if settings.strip_world_per_px > EPSILON
                else None
            )
            result = _retopo_strip_build_from_world_points(
                context,
                self.points,
                settings.strip_radius,
                settings.strip_along_count,
                across_cuts=settings.strip_across_cuts,
                snap_to_mesh=settings.snap_to_mesh,
                snap_distance=settings.snap_distance,
                view_direction=view_direction,
                world_half_width=stored_world_half_width,
                point_radii=getattr(self, "point_radii", None),
                point_twists=getattr(self, "point_twists", None),
            )
            if result is None:
                return False
            vertices, faces, centerline_world = result
            remove_previous_shape()
            ok, new_vert_indices = _retopo_strip_commit(mesh, vertices, faces)
            if not ok:
                return False
            store_strip_guide_state(
                settings, self.points,
                settings.strip_radius, settings.strip_along_count, settings.strip_across_cuts,
                settings.snap_to_mesh, settings.snap_distance,
                control_count=len(self.points),
                resample=False,
                point_radii=getattr(self, "point_radii", None),
                point_twists=getattr(self, "point_twists", None),
            )
            store_created_shape(settings, mesh, new_vert_indices)
            return True
        else:
            guide = load_guide_state(settings)
            if guide is None or not guide.splines:
                return False
            spline_idx = min(getattr(self, "spline_index", 0), len(guide.splines) - 1)
            guide.splines[spline_idx].points = [p.copy() for p in self.points]
            guide.splines[spline_idx].radii = list(getattr(self, "point_radii", [1.0] * len(self.points)))
            guide.splines[spline_idx].twists = list(getattr(self, "point_twists", [0.0] * len(self.points)))
            store_guide_state(settings, guide)
            guide_analysis = analyze_guide(guide)
            along_count = max(0, settings.strip_along_count)
            surface_settings = SurfaceGenerationSettings(along_count=along_count, across_count=0)
            view_3d = context.space_data
            rv3d = getattr(view_3d, "region_3d", None) if view_3d else None
            view_direction = Vector(settings.guide_view_direction)
            if view_direction.length <= EPSILON:
                view_direction = (
                    (rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))).normalized()
                    if rv3d is not None
                    else Vector((0.0, 0.0, -1.0))
                )
            patch = generate_surface(
                guide_analysis, surface_settings, single_stroke_width=0.1, view_direction=view_direction,
                point_radii=getattr(self, "point_radii", None), point_twists=getattr(self, "point_twists", None),
            )
            if patch is None:
                return False
            if settings.snap_to_mesh:
                patch = SurfacePatch(vertices=[_retopo_snap_point_to_mesh(context, v, snap_distance=settings.snap_distance) for v in patch.vertices], faces=patch.faces)
            remove_previous_shape()
            ok, new_vert_indices = commit_surface(context, mesh, patch)
            if not ok:
                return False
            store_created_shape(settings, mesh, new_vert_indices)
            return True

    def modal(self, context, event):
        if not is_retopo_edit_context(context):
            self._cleanup(context)
            return {'CANCELLED'}

        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} or (event.type == 'LEFTMOUSE' and event.alt):
            return {'PASS_THROUGH'}

        if event.type == 'Z' and event.value == 'PRESS' and event.ctrl and not event.shift:
            if getattr(self, "undo_stack", None):
                state = self.undo_stack.pop()
                if isinstance(state, tuple) and len(state) == 3:
                    self.points, self.point_radii, self.point_twists = [p.copy() for p in state[0]], list(state[1]), list(state[2])
                else:
                    self.points = [p.copy() for p in state]
                    self.point_radii = [1.0] * len(self.points)
                    self.point_twists = [0.0] * len(self.points)
                self.control_points = len(self.points)
                self.active_index = -1
                self.dragging = False
                self.handle_drag = None
                self._sync_points_data()
                self._apply(context)
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type in {'NUMPAD_PLUS', 'EQUAL'} and event.value == 'PRESS':
            self.undo_stack.append(([p.copy() for p in self.points], list(getattr(self,'point_radii',[])), list(getattr(self,'point_twists',[]))))
            old_pts = [p.copy() for p in self.points]
            old_radii = list(getattr(self,'point_radii',[1.0]*len(old_pts)))
            old_twists = list(getattr(self,'point_twists',[0.0]*len(old_pts)))
            self.control_points = min(32, self.control_points + 1)
            self.points = _subdivide_longest_segment(self.points, self.control_points)
            # Reinterpolate attrs to match new point count/order.
            new_radii, new_twists = [], []
            for i in range(len(self.points)):
                t = i / max(1, len(self.points) - 1)
                src = t * (len(old_pts) - 1)
                j = min(int(src), len(old_pts) - 2)
                f = src - j
                new_radii.append(old_radii[j] * (1 - f) + old_radii[j + 1] * f)
                new_twists.append(old_twists[j] * (1 - f) + old_twists[j + 1] * f)
            self.point_radii, self.point_twists = new_radii, new_twists
            self._sync_points_data()
            self._apply(context)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type in {'NUMPAD_MINUS', 'MINUS'} and event.value == 'PRESS':
            self.undo_stack.append(([p.copy() for p in self.points], list(getattr(self,'point_radii',[])), list(getattr(self,'point_twists',[]))))
            old_pts = [p.copy() for p in self.points]
            old_radii = list(getattr(self,'point_radii',[1.0]*len(old_pts)))
            old_twists = list(getattr(self,'point_twists',[0.0]*len(old_pts)))
            self.control_points = max(2, self.control_points - 1)
            self.points = _resample_world_points(self.points, self.control_points)
            new_radii, new_twists = [], []
            for i in range(len(self.points)):
                t = i / max(1, len(self.points) - 1)
                src = t * (len(old_pts) - 1)
                j = min(int(src), len(old_pts) - 2)
                f = src - j
                new_radii.append(old_radii[j] * (1 - f) + old_radii[j + 1] * f)
                new_twists.append(old_twists[j] * (1 - f) + old_twists[j + 1] * f)
            self.point_radii, self.point_twists = new_radii, new_twists
            self._sync_points_data()
            self._apply(context)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'R' and event.value == 'PRESS':
            if self.active_index >= 0:
                modes = ["OFF", "RADIUS", "TWIST"]
                cur = getattr(self, "gizmo_mode", "OFF")
                if cur not in modes:
                    cur = "OFF"
                self.gizmo_mode = modes[(modes.index(cur) + 1) % len(modes)]
                self.report({'INFO'}, f"Gizmo: {self.gizmo_mode} (R cycles: Radius/Twist)")
                context.area.tag_redraw()
            else:
                self.report({'INFO'}, "Select a point first, then press R for gizmo")
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            mode = getattr(self, "gizmo_mode", "OFF")
            if mode != "OFF" and self.active_index >= 0:
                pivot = self.points[self.active_index]
                if mode == "RADIUS":
                    pr = self.point_radii[self.active_index] if self.active_index < len(self.point_radii) else 1.0
                    if _retopo_radius_handle_hit(context, pivot, event.mouse_region_x, event.mouse_region_y, pr):
                        self.undo_stack.append(([p.copy() for p in self.points], list(getattr(self,'point_radii',[])), list(getattr(self,'point_twists',[]))))
                        self.handle_drag = "RADIUS"
                        self.drag_start_mouse_x = event.mouse_region_x
                        self.drag_start_radius = float(pr)
                        return {'RUNNING_MODAL'}
                elif mode == "TWIST":
                    tw = self.point_twists[self.active_index] if self.active_index < len(self.point_twists) else 0.0
                    if _retopo_twist_handle_hit(context, pivot, event.mouse_region_x, event.mouse_region_y, tw):
                        self.undo_stack.append(([p.copy() for p in self.points], list(getattr(self,'point_radii',[])), list(getattr(self,'point_twists',[]))))
                        self.handle_drag = "TWIST"
                        self.rotation_pivot = pivot.copy()
                        center = view3d_utils.location_3d_to_region_2d(
                            context.region, context.space_data.region_3d, self.rotation_pivot,
                        )
                        self.twist_start_angle = math.atan2(
                            event.mouse_region_y - center.y,
                            event.mouse_region_x - center.x,
                        ) if center is not None else 0.0
                        self.twist_start_value = float(tw)
                        return {'RUNNING_MODAL'}

            if event.ctrl and event.shift:
                idx = _retopo_find_point_under_mouse(context, self.points, event.mouse_region_x, event.mouse_region_y)
                if idx >= 0 and len(self.points) > 2:
                    self.undo_stack.append(([p.copy() for p in self.points], list(getattr(self,'point_radii',[])), list(getattr(self,'point_twists',[]))))
                    del self.points[idx]
                    if idx < len(getattr(self,'point_radii',[])):
                        del self.point_radii[idx]
                    if idx < len(getattr(self,'point_twists',[])):
                        del self.point_twists[idx]
                    self.control_points = len(self.points)
                    self.active_index = -1
                    self._sync_points_data()
                    self._apply(context)
                    context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            if event.ctrl:
                seg_idx = _retopo_find_segment_under_mouse(context, self.points, event.mouse_region_x, event.mouse_region_y)
                if seg_idx >= 0 and len(self.points) < 32:
                    self.undo_stack.append(([p.copy() for p in self.points], list(getattr(self,'point_radii',[])), list(getattr(self,'point_twists',[]))))
                    # Insert on the existing guide segment without changing its path.
                    # Use screen-space interpolation so the new point lands under
                    # the click and perspective doesn't kink the projected guide.
                    region = context.region
                    rv3d = context.space_data.region_3d
                    a = view3d_utils.location_3d_to_region_2d(region, rv3d, self.points[seg_idx])
                    b = view3d_utils.location_3d_to_region_2d(region, rv3d, self.points[seg_idx + 1])
                    t = 0.5
                    if a is not None and b is not None:
                        ab = Vector((b.x - a.x, b.y - a.y))
                        denom = ab.length_squared
                        if denom > 1e-8:
                            mouse = Vector((event.mouse_region_x, event.mouse_region_y))
                            t = max(0.0, min(1.0, (mouse - Vector((a.x, a.y))).dot(ab) / denom))
                    new_point = self.points[seg_idx].lerp(self.points[seg_idx + 1], t)
                    self.points.insert(seg_idx + 1, new_point)
                    if len(getattr(self, 'point_radii', [])) == len(self.points) - 1:
                        r0 = self.point_radii[seg_idx]; r1 = self.point_radii[seg_idx + 1]
                        self.point_radii.insert(seg_idx + 1, r0 * (1 - t) + r1 * t)
                    else:
                        self.point_radii = (getattr(self,'point_radii',[]) or []) + [1.0]
                        self.point_radii = (self.point_radii + [1.0] * len(self.points))[:len(self.points)]
                    if len(getattr(self, 'point_twists', [])) == len(self.points) - 1:
                        t0 = self.point_twists[seg_idx]; t1v = self.point_twists[seg_idx + 1]
                        self.point_twists.insert(seg_idx + 1, t0 * (1 - t) + t1v * t)
                    else:
                        self.point_twists = (getattr(self,'point_twists',[]) or []) + [0.0]
                        self.point_twists = (self.point_twists + [0.0] * len(self.points))[:len(self.points)]
                    self.control_points = len(self.points)
                    self.active_index = seg_idx + 1
                    self._sync_points_data()
                    self._apply(context)
                    context.area.tag_redraw()
                return {'RUNNING_MODAL'}
            idx = _retopo_find_point_under_mouse(context, self.points, event.mouse_region_x, event.mouse_region_y)
            if idx >= 0:
                self.undo_stack.append(([p.copy() for p in self.points], list(getattr(self,'point_radii',[])), list(getattr(self,'point_twists',[]))))
                self.active_index = idx
                self.dragging = True
                self.drag_start_co = self.points[idx].copy()
                self.drag_start_mouse = Vector((event.mouse_region_x, event.mouse_region_y))
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'} and getattr(self, "handle_drag", None) == "RADIUS":
            idx_pt = self.active_index
            if 0 <= idx_pt < len(getattr(self, "point_radii", [])):
                delta = (event.mouse_region_x - self.drag_start_mouse_x) / 60.0
                self.point_radii[idx_pt] = max(0.05, self.drag_start_radius + delta)
                self._sync_points_data()
                self._apply(context)
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'} and getattr(self, "handle_drag", None) == "TWIST":
            idx_pt = self.active_index
            if 0 <= idx_pt < len(getattr(self, "point_twists", [])):
                center = view3d_utils.location_3d_to_region_2d(
                    context.region, context.space_data.region_3d, self.rotation_pivot,
                )
                if center is not None:
                    current_angle = math.atan2(event.mouse_region_y - center.y, event.mouse_region_x - center.x)
                    delta = current_angle - self.twist_start_angle
                    self.point_twists[idx_pt] = self.twist_start_value + delta
                    self.rotation_current_angle = current_angle
                    self._sync_points_data()
                    self._apply(context)
                    context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'} and self.dragging and self.active_index >= 0:
            region = context.region
            rv3d = context.space_data.region_3d
            if region is not None and rv3d is not None:
                mouse = Vector((event.mouse_region_x, event.mouse_region_y))
                settings = context.scene.retopo
                hit = _retopo_project_point(
                    context,
                    mouse,
                    fallback_depth=self.drag_start_co,
                    snap_to_mesh=settings.snap_to_mesh,
                    snap_distance=settings.snap_distance,
                )
                if hit is not None:
                    self.points[self.active_index] = hit[0]
                # Regenerate the actual mesh as the handle moves, not just
                # the overlay. _apply replaces the previously tagged patch.
                self._apply(context)
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self.dragging:
            self.dragging = False
            self.drag_start_co = None
            self.drag_start_mouse = None
            self._sync_points_data()
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and getattr(self, "handle_drag", None):
            self.rotating = False
            self.handle_drag = None
            self.rotation_current_angle = None
            self._sync_points_data()
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            self._sync_points_data()
            # Store edited points before applying so redo/execute has the right guide.
            settings = context.scene.retopo
            if self.source == "ADD_STRIP":
                store_strip_guide_state(
                    settings, self.points, settings.strip_radius, settings.strip_along_count,
                    settings.strip_across_cuts, settings.snap_to_mesh, settings.snap_distance,
                    control_count=self.control_points, resample=False,
                )
            else:
                guide = load_guide_state(settings) or RetopoGuide(source="ADD_STROKE")
                if not guide.splines:
                    guide.splines.append(RetopoGuideSpline(points=[]))
                spline_idx = min(getattr(self, "spline_index", 0), len(guide.splines) - 1)
                guide.splines[spline_idx].points = [p.copy() for p in self.points]
                store_guide_state(settings, guide)
            if not self._apply(context):
                self.report({'WARNING'}, "Could not regenerate shape")
                self._cleanup(context)
                return {'CANCELLED'}
            self._cleanup(context)
            return {'FINISHED'}

        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            self._sync_points_data()
            settings = context.scene.retopo
            if self.source == "ADD_STRIP":
                store_strip_guide_state(
                    settings, self.points, settings.strip_radius, settings.strip_along_count,
                    settings.strip_across_cuts, settings.snap_to_mesh, settings.snap_distance,
                    control_count=self.control_points, resample=False,
                )
            else:
                guide = load_guide_state(settings) or RetopoGuide(source="ADD_STROKE")
                if not guide.splines:
                    guide.splines.append(RetopoGuideSpline(points=[]))
                spline_idx = min(getattr(self, "spline_index", 0), len(guide.splines) - 1)
                guide.splines[spline_idx].points = [p.copy() for p in self.points]
                store_guide_state(settings, guide)
            self._cleanup(context)
            return {'FINISHED'}

        return {'RUNNING_MODAL'}

    def cancel(self, context):
        self._cleanup(context)


class VIEW3D_MT_hairmesh_pie(Menu):
    bl_label = "HairMesh"
    bl_idname = "VIEW3D_MT_hairmesh_pie"

    def draw(self, context):
        layout = self.layout
        pie = layout.menu_pie()
        pie.operator("cop.add_strips", text="Add Strips", icon='CURVE_PATH')
        pie.operator("cop.add_stroke", text="Add Stroke", icon='GP_SELECT_STROKES')
        pie.operator("cop.edit_shape", text="Edit Shape", icon='HANDLE_FREE')


# ============================================================
classes = (
    RetopoGuidePoint,
    RetopoGuideSplineState,
    RetopoIntItem,
    RetopoSettings,
    HairMesh_OT_AddStrips,
    HairMesh_OT_AddStroke,
    HairMesh_OT_EditShape,
    VIEW3D_MT_hairmesh_pie,
)

addon_keymaps = []


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.retopo = PointerProperty(type=RetopoSettings)

    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name='Mesh', space_type='EMPTY')
        kmi = km.keymap_items.new('wm.call_menu_pie', 'FOUR', 'PRESS')
        kmi.properties.name = VIEW3D_MT_hairmesh_pie.bl_idname
        addon_keymaps.append((km, kmi))


def unregister():
    for km, kmi in addon_keymaps:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    addon_keymaps.clear()

    if hasattr(bpy.types.Scene, "retopo"):
        del bpy.types.Scene.retopo

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

if __name__ == "__main__":
    register()
