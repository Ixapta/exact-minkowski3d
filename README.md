<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# exact-minkowski3d

Exact 3D Minkowski sums of non-convex polyhedra, for robotics configuration spaces, CAD and
collision checking. The engine is C++20 behind a C11 ABI and needs no GMP, MPFR, CGAL or Boost.
The Python layer needs only NumPy. MIT license.

- **Exact.** Every decision is made in exact rational arithmetic. Output coordinates are rounded
  once, to the nearest double.
- **Topology-preserving.** Internal cavities, through holes and exact-fit contacts are kept.
  Results are closed, consistently oriented triangle meshes.
- **Deterministic.** Vertices, faces and `canonical_hash` are bit-identical for any thread count.

## Architecture

1. **Arithmetic:** compact 32-byte integers, inline in `__int128` and on the heap beyond 124 bits.
2. **Culling:** AVX2 4-wide FP64 edge-edge tests with a certified error bound. Pairs that the
   bound cannot reject are kept.
3. **Two-Phase Minimal Union Arrangement:** facets are first united within each plane, then only
   the boundaries of those unions are intersected with other planes. Segments meet in a 64-byte
   cache-packed V-band bitmask sweep.
4. **Dual-BVH witness oracle:** exact overlap tests, pruned by descending the BVHs of both meshes
   together, classify each cell. This finds both the outer shell and the cavity shells.
5. **Facet merging:** coplanar facets are merged after classification, preserving topology.
6. **Scheduling:** a reusable ThreadPool takes the planes longest job first (LJF).

## Recorded comparison with CGAL 5.5.1

**Provenance: Recorded reference benchmark.**
AMD EPYC Zen 3 8-core, GCC 12.2, Debian 12 `libcgal-dev` 5.5.1 + GMP 6.2.1 + MPFR 4.2.0,
`CGAL::minkowski_sum_3` on EPECK `Nef_polyhedron_3`.

| Case | CGAL ms | 1T ms | 8T ms | 1T speedup | 8T speedup | Euler | Volume rel. error | Hausdorff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1_lbracket_x_lbracket | 66.17 | 3.36 | 4.14 | 19.7x | 16.0x | 2 | 0 | 0 |
| C2_star_x_fork | 929.24 | 28.31 | 29.77 | 32.8x | 31.2x | 2 | 0 | 5.024e-15 |
| C3_torus_ring_x_octahedron | 219.99 | 5.02 | 3.12 | 43.8x | 70.4x | 0 (genus 1) | 0 | 1.776e-15 |
| C3b_hollow_cube_cavity | 114.04 | 5.42 | 5.20 | 21.0x | 21.9x | 4 (1 cavity) | 0 | 0 |
| C3c_hollow_exact_fit | 116.05 | 3.52 | 5.27 | 33.0x | 22.0x | 2 | 0 | 0 |
| C4_gear12_x_chamfered_peg | 17880.16 | 77.78 | 58.48 | 229.9x | 305.8x | 0 (genus 1) | 1.585e-16 | 5.102e-15 |
| C5_maze3d_x_gripper | 1149.84 | 156.67 | 103.52 | 7.3x | 11.1x | 2 | 0 | 2.220e-15 |
| C6_genus2_housing_x_probe | 1261.04 | 53.13 | 54.14 | 23.7x | 23.3x | -2 (genus 2) | 0 | 7.944e-15 |
| C7_gear24_x_bevel_fork | 13113.82 | 301.78 | 319.76 | 43.5x | 41.0x | 0 (genus 1) | 8.359e-16 | 2.930e-14 |
| **Total** | 34850.35 | 634.99 | 583.40 | 54.9x | 59.7x | | | |

At 8 threads the recorded speedup is 11.1x-305.8x per case. The geometric mean is 31.9x at one
thread, 33.6x at eight and 36.5x for the better of the two. All 9 results were watertight without
self-intersections, bit-exact between 1T and 8T, and clean under ASan and UBSan. Peak RSS was
lower than CGAL's on 7 of 9 cases.

`native/v4` has the V-band bitmask sweep, the Dual-BVH witness oracle and the LJF ThreadPool of the
recorded build. **The table is still a record, not a measurement of the packaged source:** the nine
reference benchmark inputs are not packaged, and timings depend on the machine and compiler. To measure this
source on the packaged fixtures, use the scripts below.

## Reproduce

From a source checkout, with NumPy and a C++20 compiler:

```sh
PYTHONPATH=src python benchmarks/repro_vs_cgal.py
PYTHONPATH=src python benchmarks/verify_package_regression.py
```

The first prints a timing table for the packaged fixtures. The second is the release gate. It
checks watertightness, Euler characteristic, cavities, volume (relative error at most 1e-12) and
surface against exact references, then thread determinism, the robotics API and CAD files. Both
exit 0 only on success. Both accept `--threads`, `--library-path` and `--json-out`; the JSON has a
`replay_sha256` that ignores timings.

`--mode live_cgal --cgal-prefix PREFIX` also builds and times CGAL on the same inputs. It needs
CGAL **6.3** exactly, not the 5.5.1 of the table. Without it the scripts report
`comparator_unavailable`, give no CGAL numbers and exit 1.

## Quickstart

```sh
pip install .
```

The installed package carries the C++ sources of `native/v4`. The first call compiles the engine
and caches it in the temporary directory. To run from the checkout instead, set `PYTHONPATH=src`.

### Robotics C-space

```python
from exact_minkowski3d import Box, check_cspace_collision_free, compute_cspace_obstacle

obstacle = Box((0, 0, 0), (4, 1, 1)).mesh()
robot_link = Box((0, 0, 0), (1, 1, 1)).mesh()
cspace = compute_cspace_obstacle(obstacle, robot_link)
print(check_cspace_collision_free(cspace, (6, 0, 0)))  # True: the link is clear at this offset
print(check_cspace_collision_free(cspace, (4, 0, 0)))  # False: touching counts as collision
```

`robot_rotation` and `robot_translation` pose the link first. A general rotation needs
`quantization=QuantizationMode.FIXED_SCALE`.

### MoveIt / ROS 2 URDF

```python
from exact_minkowski3d import (
    UrdfGeometryKind, compute_cspace_obstacle, extract_urdf_collision_refs, urdf_box_to_mesh,
)

def link_obstacles(urdf_path, obstacle):
    """One C-space obstacle for each collision box, in the frame of its link."""
    return [(ref.link_name, compute_cspace_obstacle(obstacle, urdf_box_to_mesh(ref)))
            for ref in extract_urdf_collision_refs(urdf_path)
            if ref.geometry_kind is UrdfGeometryKind.BOX]
```

This reads the URDF of a MoveIt setup without importing ROS. For mesh elements, resolve
`ref.mesh_filename`, load it with `read_cad_mesh`, and apply `ref.origin_xyz` and `ref.origin_rpy`.
A URDF with any sphere, cylinder or scaled mesh among its collision shapes raises `ValueError`.

### trimesh, NumPy and FCL

`minkowski_sum_3(mesh_a, mesh_b)` is named after the CGAL function and returns the container type
of `mesh_a`:

```python
import trimesh
from exact_minkowski3d import minkowski_sum_3

part = trimesh.creation.box(extents=(2, 1, 1))
tool = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
total = minkowski_sum_3(part, tool, threads=4)  # a trimesh.Trimesh
vertices, faces = minkowski_sum_3((part.vertices, part.faces), (tool.vertices, tool.faces))
```

Open3D meshes work too, as do FCL `BVHModel` objects that expose their vertices and triangles.
None of these packages is required.

### Command line

```sh
python -m exact_minkowski3d.minkowski_cli sum \
    --mesh-a a.obj --mesh-b b.obj --format obj --output sum.obj
python -m exact_minkowski3d.minkowski_cli cspace \
    --obstacle shelf.off --robot link.off --format off --output cspace.off
python -m exact_minkowski3d.minkowski_cli info
```

Formats are `stl_ascii`, `stl_binary`, `obj` and `off`.

### Standalone C++20 / C11 ABI build with CMake

```sh
cmake -S native/v4 -B build && cmake --build build
```

This builds a shared and a static library. The C interface is
`native/v4/ixapta_minkowski3_cabi.h`. In a CMake project, use `add_subdirectory(native/v4)` and
link `ixapta_minkowski3`.

## Engineering caveats

- **Thread scaling is limited by large planes.** Each plane is one task. In the recorded
  C7_gear24 case, about 93% of the work lay in 2 horizontal cap planes, and 8T (319.8 ms) was
  slower than 1T (301.8 ms). A tile-parallel sweep within a plane is noted for v1.1.
- **Inputs must be valid.** Meshes must be closed, watertight, outward-oriented triangle meshes.
  Coordinates must be integer or dyadic values that fit int64 once scaled, or be quantized
  explicitly with `FIXED_SCALE`, which rounds them.
- **Cost grows with distinct intersecting facet planes.** Dense curved organic meshes with
  thousands of unique facet normals can be slow.
- **A C++20 compiler is required** until prebuilt binary wheels ship.
