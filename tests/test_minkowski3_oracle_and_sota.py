from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json

import exact_minkowski3d.cgal_bench as cgal
import exact_minkowski3d.exact_mesh as mesh
import exact_minkowski3d.exact_oracle as oracle
import exact_minkowski3d.fixture_catalog as fixtures


def _catalog_witness():
    catalog = fixtures.build_fixture_catalog()
    second = fixtures.build_fixture_catalog()
    canonical = catalog.canonical_bytes()
    assert canonical == second.canonical_bytes()
    digest = catalog.sha256()
    assert digest == second.sha256() == sha256(canonical).hexdigest()
    canonical_families = {p.family for p in catalog
                          if p.provenance == fixtures.Provenance.PROCEDURAL_RECONSTRUCTION}
    assert canonical_families == {"peg_in_hole", "clutch", "grate", "star", "fork", "l_bracket"}
    assert {p.requested_triangles for p in catalog if p.requested_triangles} == {200, 10_000}
    assert any(p.coplanar for p in catalog)
    assert any(p.collinear for p in catalog)
    gripper = fixtures.procedural_gripper_pair(200, seed=13)
    assert gripper.provenance == fixtures.Provenance.SYNTHETIC_STAND_IN
    assert gripper == next(p for p in catalog if p.seed == gripper.seed)
    assert gripper != fixtures.procedural_gripper_pair(200, seed=17)
    audits = []
    for pair in catalog:
        if pair.requested_triangles is not None:
            assert all(abs(n - pair.requested_triangles) * 20 <= pair.requested_triangles
                       for n in pair.triangle_counts)
        for solid in (pair.a, pair.b):
            result = mesh.audit_watertight_mesh(solid)
            assert result.status == mesh.MeshStatus.VALID
            assert result.shells
            assert all(s.euler <= 2 and s.euler % 2 == 0 for s in result.shells)
            assert all(s.signed_volume * (-1) ** s.depth > 0 for s in result.shells)
            audits.append(result.status)
    invalid = [mesh.audit_watertight_mesh(item.mesh).status
               for item in fixtures.build_invalid_mesh_fixtures()]
    assert invalid == [mesh.MeshStatus.OPEN_BOUNDARY, mesh.MeshStatus.NON_MANIFOLD_EDGE,
                       mesh.MeshStatus.INVERTED_ORIENTATION, mesh.MeshStatus.NON_FINITE]
    return catalog, {
        "build_fixture_catalog": {"sha256": digest, "pairs": len(catalog)},
        "procedural_gripper_pair": gripper.triangle_counts,
        "audit_watertight_mesh": {"valid_meshes": len(audits), "invalid_statuses": invalid},
        "build_invalid_mesh_fixtures": invalid,
    }


def _geometry_witness(catalog):
    hollow = {p.cavity_regime: p for p in catalog if p.cavity_regime is not None}
    expected = {
        fixtures.CavityRegime.SMALLER: (1664, 960, 1),
        fixtures.CavityRegime.EXACT_FIT: (4096, 1536, 0),
        fixtures.CavityRegime.LARGER: (4913, 1734, 0),
    }
    results = {}
    for regime, closed_form in expected.items():
        pair = hollow[regime]
        result = oracle.box_union_reference(pair.parts_a, pair.parts_b)
        assert (result.volume, result.area, result.cavity_count) == closed_form
        assert mesh.exact_signed_volume(result.boundary) == result.volume
        assert mesh.audit_watertight_mesh(result.boundary).cavity_count == pair.expected_cavity_count
        results[regime] = list(map(str, closed_form))

    a = fixtures.Box((0, 0, 0), (1, 2, 4))
    b = fixtures.Box((-1, 0, 0), (1, 1, 1))
    convex = oracle.convex_pair_reference(a.mesh(), b.mesh())
    compressed = oracle.box_union_reference((a,), (b,))
    assert convex.volume == compressed.volume == 45
    assert convex.area_signature == compressed.area_signature
    assert mesh.compare_surfaces_exact(convex.boundary, compressed.boundary)

    tetra = mesh.Mesh(((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
                      ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)))
    other = _transform(tetra, Fraction(1, 2), (0, 0, 0))
    base = oracle.convex_pair_reference(tetra, other)
    assert mesh.audit_watertight_mesh(base.boundary).status == mesh.MeshStatus.VALID
    assert base.volume == Fraction(9, 16)
    assert base.area_signature.lower < base.area_signature.upper
    commuted = oracle.convex_pair_reference(other, tetra)
    assert mesh.compare_surfaces_exact(base.boundary, commuted.boundary)
    shift = (Fraction(3, 4), -1, 2)
    translated = oracle.convex_pair_reference(_transform(tetra, 1, shift), other)
    assert translated.volume == base.volume
    assert mesh.compare_surfaces_exact(translated.boundary, _transform(base.boundary, 1, shift))
    scale = Fraction(1, 4)
    scaled = oracle.convex_pair_reference(_transform(tetra, scale, (0, 0, 0)),
                                          _transform(other, scale, (0, 0, 0)))
    assert scaled.volume == base.volume * scale ** 3
    assert mesh.compare_surfaces_exact(scaled.boundary, _transform(base.boundary, scale, (0, 0, 0)))
    assert sorted(s for _, s in scaled.area_signature.squared_by_plane) == sorted(
        s * scale ** 4 for _, s in base.area_signature.squared_by_plane
    )

    cube = a.mesh()
    first, second, *rest = cube.faces
    u, v, w = first
    _, _, x = second
    other_diagonal = replace(cube, faces=((u, v, x), (v, w, x), *rest))
    assert mesh.compare_surfaces_exact(cube, other_diagonal)
    signed_volume = mesh.exact_signed_volume(cube)
    assert signed_volume == 8
    assert mesh.exact_area_signature(cube) == mesh.exact_area_signature(other_diagonal)
    moved = replace(cube, vertices=((cube.vertices[0][0] + Fraction(1, 256),
                                     *cube.vertices[0][1:]), *cube.vertices[1:]))
    assert not mesh.compare_surfaces_exact(cube, moved)
    hollow_surface = hollow[fixtures.CavityRegime.SMALLER].a
    shell_audit = mesh.audit_watertight_mesh(hollow_surface)
    outer_faces = [i for shell in shell_audit.shells if not shell.depth for i in shell.faces]
    missing_cavity = replace(hollow_surface, faces=tuple(hollow_surface.faces[i] for i in outer_faces))
    assert not mesh.compare_surfaces_exact(hollow_surface, missing_cavity)
    return convex, tetra, {
        "exact_signed_volume": str(signed_volume),
        "exact_area_signature": str(mesh.exact_area_signature(cube).lower),
        "compare_surfaces_exact": {
            "different_diagonal": True, "dyadic_perturbation": False, "missing_cavity": False,
        },
        "convex_pair_reference": {"box_volume": str(convex.volume), "tetra_volume": str(base.volume)},
        "box_union_reference": results,
    }


def _transform(solid, scale, offset):
    return replace(solid, vertices=tuple(
        tuple(x * scale + d for x, d in zip(p, offset)) for p in solid.vertices
    ))


def _membership_witness(catalog, tetra):
    nonconvex = next(p for p in catalog if not p.convexity[0] and p.expected_cavity_count is None)
    exact_fit = next(p for p in catalog if p.cavity_regime == fixtures.CavityRegime.EXACT_FIT)
    smaller = next(p for p in catalog if p.cavity_regime == fixtures.CavityRegime.SMALLER)
    face = next(p for p in catalog if p.coplanar)
    edge = next(p for p in catalog if p.collinear)
    cases = (
        (tetra, tetra, tetra, tetra, (Fraction(1, 4),) * 3, oracle.Membership.INTERIOR),
        (tetra, tetra, tetra, tetra, (1, 1, 1), oracle.Membership.OUTSIDE),
        (nonconvex.a, nonconvex.b, nonconvex.parts_a, nonconvex.parts_b,
         (Fraction(1, 2),) * 3, oracle.Membership.INTERIOR),
        (smaller.a, smaller.b, smaller.parts_a, smaller.parts_b, (0, 0, 0),
         oracle.Membership.OUTSIDE),
        (exact_fit.a, exact_fit.b, exact_fit.parts_a, exact_fit.parts_b, exact_fit.contact_query,
         oracle.Membership.CONTACT),
        (face.a, face.b, face.parts_a, face.parts_b, face.contact_query, oracle.Membership.CONTACT),
        (edge.a, edge.b, edge.parts_a, edge.parts_b, edge.contact_query, oracle.Membership.CONTACT),
    )
    mesh_states = []
    parts_states = []
    for a, b, parts_a, parts_b, q, expected in cases:
        via_mesh = oracle.classify_membership_by_mesh(a, b, q)
        via_parts = oracle.classify_membership_by_parts(parts_a, parts_b, q)
        assert via_parts == expected
        if via_mesh == oracle.Membership.UNDETERMINED_CONTACT:
            assert via_parts in (oracle.Membership.CONTACT, oracle.Membership.INTERIOR)
        else:
            assert via_mesh == via_parts
        mesh_states.append(via_mesh)
        parts_states.append(via_parts)
    assert {oracle.Membership.INTERIOR, oracle.Membership.OUTSIDE,
            oracle.Membership.CONTACT} <= set(mesh_states)
    return {
        "classify_membership_by_mesh": {
            "states": mesh_states,
            "undetermined": mesh_states.count(oracle.Membership.UNDETERMINED_CONTACT),
        },
        "classify_membership_by_parts": parts_states,
    }


def _record(reference, **overrides):
    fields = {
        "origin": cgal.RecordOrigin.SYNTHETIC_TEST,
        "version": "6.3",
        "exit_code": 0,
        "nef_ns": 100,
        "minkowski_ns": 200,
        "boundary_ns": 300,
        "volume": reference.volume,
        "outer_shells": 1,
        "cavity_shells": reference.cavity_count,
        "vertices": ";".join(",".join(map(str, p)) for p in reference.boundary.vertices),
        "faces": ";".join(",".join(map(str, f)) for f in reference.boundary.faces),
    }
    fields.update(overrides)
    return "".join(f"{key}={value}\n" for key, value in fields.items() if value is not None)


def _cgal_witness(tmp_path, pair, reference):
    first = cgal.export_cgal_bundle(pair, tmp_path / "bundle ; $ inputs")
    second = cgal.export_cgal_bundle(pair, tmp_path / "second bundle")
    assert first.read_bytes() == second.read_bytes()
    manifest = json.loads(first.read_bytes())
    assert {"a.off", "b.off", "a.obj", "b.obj", "driver.cpp", "CMakeLists.txt"} <= set(
        manifest["sha256"]
    )
    for name, digest in manifest["sha256"].items():
        data = (first.parent / name).read_bytes()
        assert data == (second.parent / name).read_bytes()
        assert sha256(data).hexdigest() == digest
    for path, solid in ((first.parent / "a.off", pair.a), (first.parent / "b.off", pair.b)):
        header, counts, *rows = path.read_text().splitlines()
        count, _, _ = map(int, counts.split())
        assert header == "OFF"
        assert tuple(tuple(map(Fraction, row.split())) for row in rows[:count]) == solid.vertices
        assert tuple(tuple(map(int, row.split()[1:])) for row in rows[count:]) == solid.faces
    assert "CGAL::minkowski_sum_3(a, b)" in (first.parent / "driver.cpp").read_text()
    build_dir = tmp_path / "build & output"
    configure, compile_argv, execute = cgal.build_cgal_argv(first.parent, build_dir)
    assert all(isinstance(argv, list) and all(isinstance(arg, str) for arg in argv)
               for argv in (configure, compile_argv, execute))
    assert str(first.parent) in configure and str(build_dir) in compile_argv
    assert Path(execute[1]).parent == first.parent

    empty = tmp_path / "empty"
    empty.mkdir()
    unavailable = cgal.probe_cgal(empty)
    headers = tmp_path / "old" / "include" / "CGAL"
    headers.mkdir(parents=True)
    (headers / "version.h").write_text("#define CGAL_VERSION 6.2\n")
    mismatch = cgal.probe_cgal(tmp_path / "old")
    assert unavailable.status == cgal.ProbeStatus.UNAVAILABLE
    assert mismatch.status == cgal.ProbeStatus.VERSION_MISMATCH and mismatch.version == "6.2"

    valid = _record(reference)
    record = cgal.parse_cgal_record(valid)
    assert isinstance(record, cgal.CgalRecord) and record.volume == reference.volume
    # A box of volume 45 with distinct side lengths and area.
    alternate = fixtures.Box((0, 0, 0), (1, 3, 15)).mesh()
    altered_area = replace(reference, boundary=alternate,
                           area_signature=mesh.exact_area_signature(alternate))
    translated = replace(reference, boundary=_transform(reference.boundary, 1, (1, 0, 0)))
    statuses = cgal.RecordStatus
    checks = (
        (valid, statuses.SYNTHETIC_ORIGIN),
        (_record(reference, origin="measured_cgal"), statuses.UNVERIFIED_ORIGIN),
        (_record(reference, version="6.2"), statuses.VERSION_MISMATCH),
        (_record(reference, exit_code=1), statuses.NONZERO_EXIT),
        (_record(reference, nef_ns="NaN"), statuses.NAN_TIMING),
        (_record(reference, nef_ns="+Infinity"), statuses.INFINITE_TIMING),
        (_record(reference, nef_ns=0), statuses.ZERO_TIMING),
        (_record(reference, nef_ns=-1), statuses.NEGATIVE_TIMING),
        (valid + "volume=45\n", statuses.DUPLICATE_FIELD),
        (_record(reference, cavity_shells=None), statuses.MISSING_FIELD),
        (valid + "extra=1\n", statuses.UNKNOWN_FIELD),
        (_record(reference, nef_ns="1.2f"), statuses.INVALID_SYNTAX),
        (_record(reference, volume=46), statuses.VOLUME_MISMATCH),
        (_record(altered_area), statuses.AREA_MISMATCH),
        (_record(translated), statuses.HAUSDORFF_MISMATCH),
        (_record(reference, cavity_shells=1), statuses.CAVITY_PARITY_MISMATCH),
    )
    outcomes = [cgal.judge_cgal_record(text, reference).status for text, _ in checks]
    assert outcomes == [expected for _, expected in checks]
    assert len(set(outcomes)) == len(outcomes)
    assert cgal.judge_cgal_record(valid, reference, exit_code=2).status == statuses.NONZERO_EXIT
    return {
        "export_cgal_bundle": manifest,
        "build_cgal_argv": [len(configure), len(compile_argv), len(execute)],
        "probe_cgal": [unavailable.status, mismatch.status],
        "parse_cgal_record": {"origin": record.origin, "volume": str(record.volume)},
        "judge_cgal_record": outcomes,
    }


def test_oracle_and_sota_witness(tmp_path):
    catalog, witness = _catalog_witness()
    reference, tetra, geometry = _geometry_witness(catalog)
    witness.update(geometry)
    witness.update(_membership_witness(catalog, tetra))
    hollow = next(p for p in catalog if p.cavity_regime == fixtures.CavityRegime.LARGER)
    witness.update(_cgal_witness(tmp_path, hollow, reference))
    (tmp_path / "minkowski3_oracle_witness.json").write_text(
        json.dumps(witness, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
