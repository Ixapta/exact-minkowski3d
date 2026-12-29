import cmath
import json
import math
import platform
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import product

import pytest

from exact_minkowski3d import v4_engine
from exact_minkowski3d.exact_mesh import Mesh
from exact_minkowski3d.exact_oracle import box_union_reference, classify_membership_by_parts, convex_pair_reference
from exact_minkowski3d.fixture_catalog import Box, build_fixture_catalog, build_invalid_mesh_fixtures

NATIVE, LEVEL = v4_engine.NATIVE_DIR, 1
HEADERS = tuple(f"minkowski3_w4_{part}.hpp" for part in "arith core solid poly2d arr2d pred3d oracle phase12".split())
STRICT = ["-Wall", "-Wextra", "-Werror"]
CXX = ["c++", "-std=c++20", *STRICT, "-ffp-contract=off", "-pthread", "-I", NATIVE]
SIMD = [[], ["-mavx2"]] if platform.machine().lower() in ("x86_64", "amd64") else [[]]
PROBE = r"""
#include "minkowski3_w4_core.hpp"
#include <cstdlib>
#include <iostream>
using namespace mnk_w4;
static void need(bool ok, const char* what) {
	if (!ok) std::cerr << what << "\n", std::exit(1);
}
static ExactInt integer() {
	std::string s;
	std::cin >> s;
	ExactInt r;
	for (size_t i = s[0] == '-'; i < s.size(); i += 18) {
		const std::string part = s.substr(i, 18);
		r = r * std::stoll("1" + std::string(part.size(), '0')) + std::stoll(part);
	}
	return s[0] == '-' ? -r : r;
}
static ExactRat rational() {
	ExactInt n = integer();
	return ExactRat(n, integer());
}
static Vec2Q point() {
	ExactRat u = rational();
	return Vec2Q(u, rational());
}
int main() {
	uint64_t fb = 0;
	for (std::string kind; std::cin >> kind;) {
		if (kind == "int") {
			ExactInt a = integer(), b = integer();
			need(a + b == integer(), "sum");
			need(a - b == integer(), "difference");
			need(a * b == integer(), "product");
			need(a / b == integer(), "quotient");
			need(ExactInt::gcd(a, b) == integer(), "gcd");
			need((a + b - b).hash() == a.hash() && a.cmp(b) == (a - b).sgn(), "order");
			need(a.is_small() == (a < SMALL_ADD_LIMIT && a > -SMALL_ADD_LIMIT), "inline range");
			std::string real;
			std::cin >> real;
			need(a.to_double() == std::strtod(real.c_str(), nullptr), "double");
		} else {
			Vec2Q a = point(), b = point(), c = point(), d = point(), hit = a;
			int turn, meets;
			std::cin >> turn >> meets;
			need(orient2d_fast(a, b, c, &fb) == turn, "orientation");
			need(cross2d_exact(a, b, c).sgn() == turn, "cross product");
			need(turn * orient2d_fp64_only(a.du, a.dv, b.du, b.dv, c.du, c.dv) >= 0, "filter");
			need(intersect_2d_exact_fast(a, b, c, d, hit, &fb) == (meets == 1), "intersection");
			need(hit == (meets < 0 ? a : point()), "crossing point");
			need(kind != "small" || fb == 0, "fast path");
		}
	}
	need(fb > 0, "fallback");
	ThreadPool& pool = global_pool(2);
	need(pool.size() >= 8 && &pool == &global_pool(3), "pool");
	for (int n = 1; n < 200; ++n) {
		std::vector<int> calls(n % 40 + 1);
		pool.parallel_run(int(calls.size()), [&](int id) { pool.parallel_run(2, [&](int) { ++calls[id]; }); });
		need(calls == std::vector<int>(calls.size(), 2), "tasks");
	}
	int caught = 0;
	try {
		pool.parallel_run(4, [](int id) { if (id == 3) throw std::runtime_error("task"); });
	} catch (const std::runtime_error&) {
		++caught;
	}
	need(caught == 1 && pool.size() == 8, "exception");
	const I128_3 n = normalize_prim(cross128(I3{4, 0, 0}, I3{0, -6, 0}));
	need(n == I128_3{0, 0, -1} && dot128(n, I3{1, 2, 3}) == -3, "vectors");
}
"""
GEOMETRY_PROBE = PROBE.split("int main()")[0].replace("w4_core", "w4_poly2d") + r"""
static void solid() {
	ShellMesh m;
	int64_t scale;
	size_t nv, nt;
	std::cin >> scale >> nv >> nt;
	m.verts.resize(nv);
	m.tris.resize(nt);
	for (Vec3i& v : m.verts) std::cin >> v.x >> v.y >> v.z;
	for (Tri& t : m.tris) std::cin >> t.a >> t.b >> t.c;
	SolidData s;
	try {
		s.init(m, scale);
	} catch (const std::invalid_argument& e) {
		return void(std::cout << e.what() << "\n");
	}
	size_t rim = 0;
	for (const FlatFace& f : s.faces) {
		rim += f.bnd_edges.size();
		PlaneGroup g{{f.normal.x, f.normal.y, f.normal.z}, f.plane_d};
		init_plane_axes(g);
		const auto flat = [&](int32_t i) { return project_i3(g, s.verts[i]); };
		ExactRat area;
		for (const int32_t t : f.tri_ids) {
			const Vec2Q a = flat(s.tris[t].a), b = flat(s.tris[t].b), c = flat(s.tris[t].c);
			need(orient2d_fast(a, b, c, nullptr) == 1, "projection");
			const Vec3Q up = lift_2d_to_3d(g, a);
			const I3 p = s.verts[s.tris[t].a];
			need(up == Vec3Q(p.x, p.y, p.z) && project_v3q(g, up) == a, "lift");
			area = area + cross2d_exact(a, b, c);
		}
		for (const IdPair& e : f.bnd_edges) area = area - cross2d_exact(Vec2Q(0, 0), flat(e.first), flat(e.second));
		need(area.is_zero(), "face boundary");
	}
	const size_t n = s.convex_edges.size(), lanes = s.ee_dx.size();
	need(lanes % 4 == 0 && lanes >= n && lanes < n + 4 && s.ee_mag_n2.size() == lanes, "padding");
	for (size_t i = 0; i < n; ++i) {
		const ConvexEdge& e = s.convex_edges[i];
		need(e.d == s.verts[e.v] - s.verts[e.u] && dot128(cross128(e.n1, e.n2), e.d) > 0, "convex edge");
		need(s.ee_dx[i] == double(e.d.x) && s.ee_n1y[i] == double(e.n1.y) && s.ee_n2z[i] == double(e.n2.z)
			&& s.ee_mag_d[i] == std::fabs(s.ee_dx[i]) + std::fabs(s.ee_dy[i]) + std::fabs(s.ee_dz[i]), "lanes");
	}
	std::map<int, Box3d> boxes;
	for (const BVH::Node& node : s.bvh.nodes) boxes[node.tri] = node.box;
	for (int t = 0; t < int(nt); t += 7) {
		const Box3d& box = boxes[t];
		const double dir[3] = {double(t % 3 - 1), double(t % 5 - 2), 1};
		std::vector<int> hits(nt), rays(nt);
		s.bvh.query_box(box, [&](int i) { ++hits[i]; });
		s.bvh.query_ray(box.lo, dir, [&](int i) { ++rays[i]; });
		for (int i = 0; i < int(nt); ++i) {
			need(hits[i] == boxes[i].overlaps(box) && rays[i] == boxes[i].ray_hit(box.lo, dir), "tree query");
		}
		need(rays[t] && s.bvh.query_box(box, [&](int i) { return i == t; }), "early exit");
	}
	for (const std::vector<int32_t>& shell : s.shell_tris) nt -= shell.size();
	need(nt == 0, "shells");
	std::cout << s.faces.size() << " " << rim << " " << s.active_verts.size() << " " << n << " "
		<< s.shell_tris.size() << "\n";
}
static void face() {
	size_t np, walks, expected, len;
	std::cin >> np >> walks >> expected;
	std::vector<Vec2Q> pts(np);
	for (Vec2Q& p : pts) p = point();
	std::vector<Loop2D> holes;
	Loop2D outer;
	ExactRat area;
	std::map<IdPair, int> chain;  // boundary minus triangle edges, signed by direction
	const auto add = [&](int32_t a, int32_t b, int n) { chain[std::minmax(a, b)] += a < b ? n : -n; };
	for (; walks > 0; --walks) {
		std::cin >> len;
		Loop2D walk(len);
		for (int32_t& i : walk) std::cin >> i;
		for (const Loop2D& loop : decompose_cycle_drop_bridges(walk)) {
			const ExactRat twice = poly_area2(pts, loop);
			need(twice.sgn() == loop_turn(pts, loop) && (twice.sgn() < 0 || outer.empty()), "loop turn");
			area = area + twice;
			for (size_t i = 0; i < loop.size(); ++i) add(loop[i], loop[(i + 1) % loop.size()], 1);
			twice.sgn() < 0 ? holes.push_back(loop) : void(outer = loop);
		}
	}
	need(holes.size() + 1 == expected, "loop count");
	const auto inside = [&](const Vec2Q& p) {
		for (const Loop2D& hole : holes) if (pt_in_poly_2d_strict(p, pts, hole)) return false;
		for (const std::pair<const IdPair, int>& e : chain) {
			const Vec2Q &x = pts[e.first.first], &y = pts[e.first.second];
			if ((x < p) != (y < p) && orient2d_fast(x, y, p, nullptr) == 0) return false;
		}
		return pt_in_poly_2d_strict(p, pts, outer);
	};
	Vec2Q witness;
	need(find_face_witness_2d(pts, outer, holes, witness) && inside(witness), "witness");
	need(!pt_in_poly_2d_strict(pts[outer[0]], pts, outer), "strict");
	std::vector<Tri> tris;
	triangulate_face_2d(pts, outer, holes, tris);
	for (const Tri& t : tris) {
		const Vec2Q &a = pts[t.a], &b = pts[t.b], &c = pts[t.c];
		const ExactRat twice = cross2d_exact(a, b, c), third(ExactInt(1), ExactInt(3));
		const Vec2Q mid((a.u + b.u + c.u) * third, (a.v + b.v + c.v) * third);
		need(twice.sgn() > 0 && inside(mid) && pt_in_tri_2d(mid, a, c, b), "triangle inside");
		area = area - twice;
		add(t.a, t.b, -1), add(t.b, t.c, -1), add(t.c, t.a, -1);
	}
	need(area.is_zero(), "triangulated area");
	for (const std::pair<const IdPair, int>& e : chain) need(e.second == 0, "matching edges");
}
int main() {
	for (std::string s; std::cin >> s;) s == "solid" ? solid() : face();
}
"""

ARRANGEMENT_PROBE = PROBE.split("int main()")[0].replace("w4_core", "w4_arr2d") + r"""
#include "minkowski3_w4_pred3d.hpp"
static void plane() {
	size_t n, points, samples;
	bool merge;
	std::cin >> merge >> n >> points >> samples;
	std::vector<RawSeg2D> raw(n);
	std::vector<Vec2Q> pins(points);
	for (RawSeg2D& s : raw) {
		s.a = point(), s.b = point();
		std::cin >> s.w >> s.is_cutter;
	}
	for (Vec2Q& p : pins) p = point();
	Arrangement2DResult r;
	try {
		r = run_2d_arrangement(raw, pins, merge, nullptr);
	} catch (const std::runtime_error& e) {
		return void(std::cout << e.what() << "\n");
	}
	const std::vector<Vec2Q>& v = r.verts;
	const auto on = [&](const RawSeg2D& s, const Vec2Q& p) {
		return !(p < s.a) && !(s.b < p) && orient2d_fast(s.a, s.b, p, nullptr) == 0;
	};
	std::set<IdPair> edges;
	std::vector<int> corners(v.size()), straight;
	size_t holes = 0;
	for (const Face2DOut& f : r.faces) {
		std::vector<Loop2D> loops = f.holes;
		std::vector<Tri> tris;
		ExactRat area;
		holes += loops.size();
		loops.push_back(f.outer);
		for (const Loop2D& loop : loops) {
			area = area + poly_area2(v, loop);
			need(loop_turn(v, loop) == (&loop == &loops.back() ? 1 : -1), "loop turn");
			for (size_t i = 0, k = loop.size(); i < k; ++i) {
				const Vec2Q &a = v[loop[i]], &b = v[loop[(i + 1) % k]], &c = v[loop[(i + 2) % k]];
				need(edges.emplace(loop[i], loop[(i + 1) % k]).second, "one face on each side");
				bool pinned = !merge || std::binary_search(pins.begin(), pins.end(), b);
				for (const RawSeg2D& s : raw) {  // a cutter ends at b or crosses there
					pinned |= s.is_cutter && on(s, b) && (b == s.a || b == s.b || orient2d_fast(s.a, s.b, c, nullptr));
				}
				if (!pinned && orient2d_fast(a, b, c, nullptr) == 0) straight.push_back(loop[(i + 1) % k]);
				++corners[loop[i]];
				for (const Vec2Q& p : pins) need(!on({std::min(a, b), std::max(a, b)}, p) || p == a || p == b, "pin");
			}
		}
		triangulate_face_2d(v, f.outer, f.holes, tris);
		for (const Tri& t : tris) area = area - cross2d_exact(v[t.a], v[t.b], v[t.c]);
		need(area.is_zero(), "face area");
	}
	for (const int i : straight) need(corners[i] > 1, "straight corner");
	for (const IdPair& e : edges) {
		bool cut = !merge || !edges.count({e.second, e.first});
		for (const RawSeg2D& s : raw) cut |= s.is_cutter && on(s, v[e.first]) && on(s, v[e.second]);
		need(cut, "edge inside the union");
	}
	for (; samples > 0; --samples) {
		const Vec2Q p = point();
		int covered, found = 0;
		std::cin >> covered;
		for (const Face2DOut& f : r.faces) {
			bool in = pt_in_poly_2d_strict(p, v, f.outer);
			for (const Loop2D& hole : f.holes) in = in && !pt_in_poly_2d_strict(p, v, hole);
			found += in;
		}
		need(found == covered, "covered point");
	}
	std::cout << r.faces.size() << " " << holes << " " << v.size() << "\n";
}
static ExactVec3 vec() {
	ExactInt x = integer(), y = integer();
	return {x, y, integer()};
}
static Vec3Q vec_q() {
	ExactRat x = rational(), y = rational();
	return Vec3Q(x, y, rational());
}
int main() {
	SolidData m;
	int expected;
	for (std::string s; std::cin >> s;) {
		if (s == "plane") plane();
		else if (s == "solid") {
			ShellMesh in;
			size_t nv, nt;
			std::cin >> in.denom >> nv >> nt;
			in.verts.resize(nv), in.tris.resize(nt);
			for (Vec3i& v : in.verts) std::cin >> v.x >> v.y >> v.z;
			for (Tri& t : in.tris) std::cin >> t.a >> t.b >> t.c;
			m.init(in, in.denom);
		} else if (s == "at") {
			const Vec3Q p = vec_q();
			std::cin >> expected;
			need(point_in_solid_exact(p, m, nullptr) == expected, "point in solid");
		} else if (s == "enter") {
			const Vec3Q p = vec_q(), q = vec_q();
			std::cin >> expected;
			need(segment_enters_solid(p, q, m, nullptr) == expected, "segment enters");
			need(segment_enters_solid(q, p, m, nullptr) == expected, "reversed segment");
		} else {
			std::vector<ExactVec3> p;
			while (p.size() < (s == "pierce" ? 5 : 6)) p.push_back(vec());
			std::cin >> expected;
			if (s == "pierce") need(exact_seg_pierces_tri_mode(p[0], p[1], p[2], p[3], p[4]) == expected, "pierce");
			else need(exact_coplanar_tris_overlap_pos_area(p[0], p[1], p[2], p[3], p[4], p[5]) == expected, "overlap");
		}
	}
}
"""
SUM_PROBE = PROBE.split("int main()")[0].replace("w4_core", "w4_phase12") + r"""
#include "minkowski3_w4_oracle.hpp"
static SolidData solid() {
	ShellMesh m;
	size_t nv, nt;
	std::cin >> m.denom >> nv >> nt;
	m.verts.resize(nv), m.tris.resize(nt);
	for (Vec3i& v : m.verts) std::cin >> v.x >> v.y >> v.z;
	for (Tri& t : m.tris) std::cin >> t.a >> t.b >> t.c;
	SolidData s;
	s.init(m, m.denom);
	return s;
}
// The patches with the sum on one side only must form a closed surface around vol6 / 6.
static std::string sum(const SolidData& a, const SolidData& b, const ExactRat& vol6, ThreadPool* pool, int threads) {
	Telemetry st;
	std::vector<PlaneGroup> planes;
	std::vector<std::vector<LocalPatch>> patches;
	run_phase12_conv_and_planes(a, b, pool, threads, st, planes, patches);
	need(st.planes_count == planes.size() && patches.size() == planes.size(), "planes");
	const ExactRat small(1, __int128(1) << 100), tiny = small * small;
	std::map<std::pair<Vec3Q, Vec3Q>, int> rim;
	ExactRat total;
	size_t hash = 0;
	for (size_t i = 0; i < planes.size(); ++i) {
		const PlaneGroup& g = planes[i];
		for (const LocalPatch& p : patches[i]) {
			const Vec3Q& w = p.witness_3d;
			const auto inside = [&](const ExactRat& r) {
				return solids_overlap_interior(a, b, Vec3Q(w.x + r * g.n.x, w.y + r * g.n.y, w.z + r * g.n.z), nullptr);
			};
			const int side = inside(-tiny) - inside(tiny);
			std::vector<Loop2D> loops = p.local_holes;
			loops.push_back(p.local_outer);
			ExactRat area;
			for (const Loop2D& loop : loops) {
				area = area + poly_area2(p.local_verts, loop);
				for (size_t k = 0; k < loop.size(); ++k) {
					const Vec3Q &v = p.local_verts_3d[loop[k]], &to = p.local_verts_3d[loop[(k + 1) % loop.size()]];
					rim[std::minmax(v, to)] += v < to ? side : -side;
					hash = hash_mix(hash, Vec3QHash()(v));
				}
			}
			need(p.plane_id == int(i) && area.sgn() > 0, "patch");
			const __int128 across = coord_of(g.n, g.w);
			total = total + area * side * g.d / (across < 0 ? -across : across);
			hash = hash_mix(hash, Vec3QHash()(w));
		}
	}
	for (const std::pair<const std::pair<Vec3Q, Vec3Q>, int>& e : rim) need(e.second == 0, "open surface");
	need(total == vol6, "volume");
	std::string out;
	for (const uint64_t x : {st.vf_cand, st.vf_kept, st.fv_cand, st.fv_kept, st.ee_cand, st.ee_kept, st.avx2_culled,
		st.exact_fallbacks, st.planes_count, uint64_t(hash)}) out += std::to_string(x) + " ";
	return out;
}
int main() {
#ifdef __AVX2__
	if (!__builtin_cpu_supports("avx2")) return 3;
#endif
	SolidData a, b;
	uint64_t fb = 0;
	for (std::string s; std::cin >> s;) {
		if (s == "solid") {
			std::swap(a, b);
			b = solid();
		} else if (s == "sum") {
			const ExactRat vol6 = rational();
			const std::string serial = sum(a, b, vol6, nullptr, 1);
			need(serial == sum(a, b, vol6, &global_pool(4), 4), "threads");
			std::cout << serial << "\n";
		} else {
			const Vec2Q p = point();
			const Vec3Q q(p.u, p.v, rational());
			bool expected;
			std::cin >> expected;
			need(solids_overlap_interior(a, b, q, &fb) == expected, "a, q - b");
			need(solids_overlap_interior(b, a, q, &fb) == expected, "b, q - a");
		}
	}
	need(fb > 0, "exact pairs");
}
"""


@pytest.fixture(scope="module", autouse=True)
def jobs(tmp_path_factory):
    """Starts the slowest work, to run beside the first tests."""
    temp = tmp_path_factory.mktemp
    with ThreadPoolExecutor() as pool:
        checks = [pool.submit(f, temp("early")) for f in (check_arithmetic, check_arrangements, check_sums)]
        yield [*checks, pool.submit(v4_engine.build_v4_library)]


def integer_case(rng):
    a, b = (rng.randrange(-(1 << k), 1 << k) for k in rng.choices((3, 40, 61, 64, 124, 130, 300, 600), k=2))
    common = rng.randrange(1, 1 << rng.choice((1, 32, 90)))
    a, b = a * common, (b or 1) * common
    quotient = abs(a) // abs(b) * (1 if a * b >= 0 else -1)
    return " ".join(map(str, ("int", a, b, a + b, a - b, a * b, quotient, math.gcd(a, b), repr(float(a)))))


def plane_case(rng):
    kind, bits, den = rng.choice([("small", 24, 1), ("small", 10, 9), ("mixed", 50, 1 << 20), ("mixed", 200, 1 << 90)])
    a, b, c, d = ([Fraction(rng.randint(-(1 << bits), 1 << bits), rng.randint(1, den)) for _ in "uv"] for _ in "abcd")
    if rng.random() < 0.5:  # c on, or next to, the line through a and b
        t = Fraction(rng.randint(-4, 8), 4)
        c = [p + t * (q - p) for p, q in zip(a, b)]
        c[0] += (kind == "mixed") * rng.choice((0, 1, -1)) * Fraction(1, 1 << 60)
    if rng.random() < 0.1:
        d = [r + q - p for p, q, r in zip(a, b, c)]
    (ru, rv), (su, sv), (wu, wv) = ([q - p for p, q in zip(*ends)] for ends in ((a, b), (c, d), (a, c)))
    turn, det, meets, hit = ru * wv - rv * wu, ru * sv - rv * su, -1, []
    if det:
        k = (wu * sv - wv * su) / det
        meets, hit = int(0 <= k <= 1), [a[0] + k * ru, a[1] + k * rv]
    row = [f"{x.numerator} {x.denominator}" for x in (*a, *b, *c, *d)]
    row += [(turn > 0) - (turn < 0), meets if det else -1, *(f"{x.numerator} {x.denominator}" for x in hit)]
    return " ".join(map(str, (kind, *row)))


def test_headers_are_portable(tmp_path):
    text = {name: (NATIVE / name).read_text() for name in HEADERS}
    for source in text.values():
        assert "#include <utility>" in source
        assert not re.search(r"\bauto\s*(const\s*)?[&*]", source)
    for name in "ExactInt ExactRat Vec2Q Vec3Q ThreadPool I128_3".split():
        assert re.search(rf"^(struct|class) {name} ", "\n".join(text.values()), re.M), name
    for name in "global_pool orient2d_fp64_only orient2d_fast intersect_2d_exact_fast".split():
        assert re.search(rf"^inline .*\b{name}\(", text[HEADERS[1]], re.M), name
    solid, poly = text[HEADERS[2]], text[HEADERS[3]]
    for name in "Box3d BVH PlaneKey PlaneKeyHash FlatFace ConvexEdge SolidData PlaneGroup lift_2d_to_3d".split():
        assert re.search(rf"^(struct|inline .*) {name}\b", solid, re.M), name
    for name in "decompose_cycle_drop_bridges find_face_witness_2d triangulate_face_2d".split():
        assert re.search(rf"^inline .* {name}\(", poly, re.M), name
    assert "void init(const ShellMesh& m, int64_t scale)" in solid
    assert solid.count("throw std::invalid_argument(") >= 4
    assert {"ee_dx", "ee_n1x", "ee_n2x", "ee_mag_d", "ee_mag_n2"} <= set(re.findall(r"\w+", solid))
    planar, spatial = text[HEADERS[4]], text[HEADERS[5]]
    hot = re.search(r"^struct alignas\(64\) SegHot \{(.*?)^\};\nstatic_assert\(sizeof\(SegHot\) == 64\);", planar, re.M | re.S)
    assert "uint32_t vmask;" in hot[1]
    assert "if (!(sh_i.vmask & sh_j.vmask)) continue;" in planar
    assert re.search(r"^inline Arrangement2DResult run_2d_arrangement\(", planar, re.M)
    for name in "point_in_solid_exact exact_seg_pierces_tri_mode exact_coplanar_tris_overlap_pos_area segment_enters_solid orient3d_E".split():
        assert re.search(rf"^inline (int|bool) {name}\(", spatial, re.M), name
    assert re.search(r"#ifdef __AVX2__\n#include <immintrin.h>\n#endif", text[HEADERS[1]])
    overlap, phases = text[HEADERS[6]], text[HEADERS[7]]
    assert re.search(r"^inline bool solids_overlap_interior\(", overlap, re.M)
    assert re.search(r"struct Pair \{\s*int na, nb;\s*\};", overlap)
    assert re.search(r"^#ifdef __AVX2__$.*_mm256_.*^#else$(?!.*_mm256_).*^#endif$.*dot128\(", phases, re.M | re.S)
    assert "constexpr double EPS = 1e-11;" in phases
    for name in ("run_planes(work_order_2a, pool,", "run_planes(work_order_2b, pool,", "pool->parallel_run(", "plane_bvh.query_box(pg.bbox,"):
        assert name in phases, name
    unit = tmp_path / "unit.cpp"
    unit.write_text("".join(f'#include "{name}"\n' for name in HEADERS[4:]))
    for probe in [subprocess.Popen([*CXX, *simd, "-fsyntax-only", unit]) for simd in SIMD]:
        assert probe.wait() == 0
    cabi = NATIVE / "ixapta_minkowski3_cabi.h"
    subprocess.run(["cc", "-std=c11", *STRICT, "-fsyntax-only", "-x", "c", cabi], check=True)


def test_arithmetic_predicates_and_pool(jobs):
    jobs[0].result()


def check_arithmetic(tmp_path):
    rng, unit, probe = random.Random(1), tmp_path / "probe.cpp", tmp_path / "probe"
    unit.write_text(PROBE)
    subprocess.run([*CXX, f"-O{LEVEL}", unit, "-o", probe], check=True)
    # "small" rows come first: they must not reach the rational fallback.
    planes = sorted((plane_case(rng) for _ in range(3000)), reverse=True)
    rows = "\n".join([*planes, *(integer_case(rng) for _ in range(3000))])
    done = subprocess.run([probe], input=rows, capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stderr) == (0, "")


def solid_case(mesh, scale):
    points, faces, _ = v4_engine.mesh_to_scaled_int64(mesh)
    return " ".join(map(str, ("solid", scale, len(points), len(faces), *points.flat, *faces.flat)))


# A hole at the tip of an ear, two holes with the same largest vertex, three holes around
# a triangle, and a hole that is bridged to the next one.
FACES = (
    ("0 2 5 0 10 2 10 10 0 10 6 5 4 5", "12340", "516"),
    ("10 -10 10 10 -10 10 -10 -2 -2 -2 -2 -10 0 0 -2 1 -1 2 -1 -2 -2 -1", "012345", "678", "694a"),
    ("-9 -9 9 -9 9 9 -9 9 0 0 4 0 2 3 2 -3 6 3 -2 3", "0123", "457", "568", "649"),
    ("-9 -9 9 -9 9 9 -9 9 -1 3 -3 3 -2 4 0 0 -2 -1 -2 1", "0123", "456", "789"),
)


def face_row(values, walks, loops):
    row = ["face", len(values) // 2, len(walks), loops, *(f"{v.numerator} {v.denominator}" for v in values)]
    return " ".join(map(str, row + [i for w in walks for i in (len(w), *w)]))


def face_case(rng):
    """Connected grid triangles under an affine map, with holes, pinches and bridges."""
    size, tiles, edges, follow, walks = rng.randint(1, 7), [], set(), {}, []
    for i in range(size * size):
        corners = rng.choice(((0, 1, 1 + 1j, 1j), (1, 1 + 1j, 1j, 0)))
        a, b, c, d = (complex(i % size, i // size) + z for z in corners)
        tiles += [{(a, b), (b, c), (c, a)}, {(c, d), (d, a), (a, c)}]
    for tile in rng.choices(tiles, k=rng.randint(1, 20 * size * size)):
        if not edges or not tile & edges and any((q, p) in edges for p, q in tile):
            edges |= tile
    edges = [(p, q) for p, q in edges if (q, p) not in edges]
    for p, q in edges:  # the leftmost turn stays in the same tile
        ends = [b for a, b in edges if a == q]
        follow[p, q] = q, min(ends, key=lambda b: cmath.phase((p - q) / (b - q)) % math.tau)
    while follow:
        edge, walk = rng.choice(list(follow)), []
        while edge in follow:
            walk.append(edge[0])
            edge = follow.pop(edge)
        walks.append(walk)
    loops = sum(len(w) - len(set(w)) + 1 for w in walks)
    while len(walks) > 1 and rng.random() < 0.5 and not set(walks[0]) & set(walks[1]):
        a, b = walks[:2]
        walks[:2] = [[*a, a[0], *b, b[0]]]
    ids = [*{p for w in walks for p in w}]
    rng.shuffle(ids)
    bits, den = rng.choice(((3, 1), (20, 3), (50, 1 << 45), (90, 3**50)))
    a, b, c, d, e, f = (Fraction(rng.randint(-(1 << bits), 1 << bits), rng.randint(1, den)) for _ in range(6))
    if a * d <= b * c:
        a, b, c, d = 1, 0, 0, 1
    grid = [(int(z.real), int(z.imag)) for z in ids]
    values = [v for x, y in grid for v in (a * x + b * y + e, c * x + d * y + f)]
    return face_row(values, [[*map(ids.index, w)] for w in walks], loops)


def test_solids_and_polygons(tmp_path):
    rng, unit, probe = random.Random(2), tmp_path / "probe.cpp", tmp_path / "probe"
    unit.write_text(GEOMETRY_PROBE)
    subprocess.run([*CXX, f"-O{LEVEL}", unit, "-o", probe], check=True)
    pairs = {pair.family: pair for pair in reversed(build_fixture_catalog())}
    cube = pairs["star"].b
    far = Mesh(tuple(tuple(x + 2**31 for x in p) for p in cube.vertices), cube.faces)
    flat = Mesh(cube.vertices, (*cube.faces, (0, 1, 1)))
    opened, doubled, inverted = (bad.mesh for bad in build_invalid_mesh_fixtures()[:3])
    overflow, edge = "scaled coordinate overflows", "edge is not manifold and consistently oriented"
    solids = [  # faces, boundary edges, active vertices, convex edges and shells, or the error
        (cube, 3, "6 24 8 12 1"), (far, 2**29, "6 24 8 12 1"), (pairs["hollow_cube"].a, 1, "12 48 40 12 2"),
        (pairs["l_bracket"].a, 1, "8 36 24 17 1"), (pairs["gripper"].a, 1, "9 48 24 22 1"),
        (cube, 0, "scale must be positive"), (cube, 2**61, overflow), (far, 2**33, overflow),
        (flat, 1, "degenerate triangle"), (inverted, 1, "volume is not positive"),
        (opened, 1, edge), (doubled, 1, edge),
    ]
    rows = [solid_case(mesh, scale) for mesh, scale, _ in solids]
    for values, *loops in FACES:
        rows.append(face_row([*map(int, values.split())], [[int(i, 16) for i in w] for w in loops], len(loops)))
    rows += ["solid 1 1 1 0 0 0 0 0 1", *(face_case(rng) for _ in range(400))]
    done = subprocess.run([probe], input="\n".join(rows), capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout.splitlines() == [*(line for *_, line in solids), "vertex index out of range"]


def cross(a, b, o=(0, 0)):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b))


def ratios(*points):
    return " ".join(f"{Fraction(x).numerator} {Fraction(x).denominator}" for p in points for x in p)


def plane_row(merge, polygons, cutters=(), pins=(), samples=()):
    """Weighted polygons, and how many faces must contain each sample point."""
    raw = [(a, b, w, 0) for w, p in polygons for a, b in zip(p, p[1:] + p[:1])]
    row = [f"plane {merge} {len(raw) + len(cutters)} {len(pins)} {len(samples)}"]
    row += [f"{ratios(a, b)} {w} {c}" for a, b, w, c in [*raw, *((a, b, 0, 1) for a, b in cutters)]]
    row.append(ratios(*pins))
    for p in samples:
        up = [((a[1] > p[1]) - (b[1] > p[1])) * w * (cross(b, p, a) * (b[1] - a[1]) > 0)
              for a, b, w, _ in raw if (a[1] > p[1]) != (b[1] > p[1])]
        row.append(f"{ratios(p)} {int(-sum(up) > 0)}")
    return " ".join(row)


def arrangement_case(rng):
    size, scale, shift = rng.choice((3, 6, 40)), *rng.choice(((1, 0), (Fraction(1, 3), 5), (3**50, Fraction(1, 7**30))))
    spot = lambda: tuple(rng.randint(0, size) * scale + shift for _ in "uv")
    polygons = [(rng.choice((1, 1, 1, -1, 2)), [spot() for _ in range(rng.randint(3, 5))]) for _ in range(rng.randint(1, 7))]
    cutters, pins = [(spot(), spot()) for _ in range(rng.choice((0, 0, 3, 8)))], [spot() for _ in range(rng.choice((0, 5)))]
    samples = [tuple(Fraction(rng.randrange(size * 10**9), 10**9 + 7) * scale + shift for _ in "uv") for _ in range(12)]
    return [plane_row(merge, polygons, cutters, pins, samples) for merge in (0, 1)]


def square(x, y, side, w=1):
    return w, [(x, y), (x + side, y), (x + side, y + side), (x, y + side)]


def pierce_mode(p, q, a, b, c):
    """Clips the segment by the barycentric coordinates a triangle has in a projection."""
    det = lambda *m: sum(m[0][i] * (m[1][i - 2] * m[2][i - 1] - m[1][i - 1] * m[2][i - 2]) for i in range(3))
    u, v, o, d = minus(b, a), minus(c, a), minus(p, a), minus(q, p)
    if full := det(u, v, d):
        t, x, y = Fraction(-det(u, v, o), full), Fraction(det(o, v, d), full), Fraction(det(u, o, d), full)
        gaps = (t, 1 - t, x, y, 1 - x - y)
        return (min(gaps) >= 0) + (min(gaps) > 0)
    if det(u, v, o):
        return 0
    n = next(e for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1)) if det(u, v, e))
    low, high = Fraction(0), Fraction(1)
    ends = [[Fraction(k, det(u, v, n)) for k in (det(z, v, n), det(u, z, n))] for z in (o, minus(q, a))]
    for f, g in zip(*([x, y, 1 - x - y] for x, y in ends)):
        if f == g:
            high = high if f >= 0 else Fraction(-1)
        else:
            low, high = (max(low, f / (f - g)), high) if g > f else (low, min(high, f / (f - g)))
    return int(low <= high)


def overlap(s, t):
    """Area of the intersection of two triangles, by clipping."""
    if cross(*t) < 0:
        t = t[::-1]
    for a, b in zip(t, t[1:] + t[:1]):
        kept = []
        for p, q in zip(s, s[1:] + s[:1]):
            f, g = cross(b, p, a), cross(b, q, a)
            kept += [p] * (f >= 0)
            if f * g < 0:
                kept.append(tuple(x + Fraction(f, f - g) * (y - x) for x, y in zip(p, q)))
        s = kept
    return cross(*t) != 0 and sum(cross(p, q) for p, q in zip(s, s[1:] + s[:1])) != 0


def triangle_cases(rng):
    for _ in range(3000):
        flat, big = rng.random() < 0.5, rng.choice((1, 1 << 80))
        p = [tuple(rng.randint(-3, 3) for _ in "uv") for _ in range(6)]
        lift = [(x, y, 2 * x - y + (0 if flat else rng.randint(-2, 2))) for x, y in p]
        turn = rng.randrange(3)
        lift = [v[turn:] + v[:turn] for v in lift]
        text = [" ".join(str(x * big) for x in v) for v in lift]
        if cross(*p[2:5]):
            yield f"pierce {' '.join(text[:5])} {pierce_mode(*lift[:5])}"
        if flat:
            yield f"overlap {' '.join(text)} {int(overlap(p[:3], p[3:]))}"


def solid_cases(rng, pair):
    """Sheared unions of boxes, with coordinates in quarters of a box unit."""
    boxes = [([4 * x for x in b.lower], [4 * x for x in b.upper]) for b in pair.parts_a]
    top = max(x for _, upper in boxes for x in upper)
    shear = rng.choice((lambda x, y, z: (x, y, z), lambda x, y, z: (x + y, y + 2 * z, 3 * z - x)))

    def locate(p):  # from the octants around p that can differ
        seen = [any(all((x, s) > (lo, 0) and (x, s) < (hi, 0) for x, s, lo, hi in zip(p, o, *b)) for b in boxes)
                for o in product(*((0,) if x % 4 else (-1, 1) for x in p))]
        return all(seen) - (not any(seen))

    def place(*p):  # in units of the mesh
        return shear(*(unit * x for x in p))

    mesh, unit = pair.a, v4_engine.mesh_to_scaled_int64(pair.a)[2]
    yield solid_case(Mesh(tuple(shear(*v) for v in mesh.vertices), mesh.faces), 4)
    for _ in range(300):
        den = rng.choice((1, 1, 2, 3**40))
        p, q = ([Fraction(rng.randint(-den, (top + 1) * den), den) for _ in range(3)] for _ in "pq")
        if rng.random() < 0.5:
            i = rng.randrange(3)
            q[i] = p[i] = 4 * round(p[i] / 4)
        yield f"at {ratios(place(*p))} {locate(p)}"
        stops = sorted({0, 1, *(t for x, y in zip(p, q) if x != y for k in range(0, top + 1, 4)
                                if 0 < (t := (k - x) / (y - x)) < 1)})
        mids = [[x + (s + t) / 2 * (y - x) for x, y in zip(p, q)] for s, t in zip(stops, stops[1:])]
        yield f"enter {ratios(place(*p), place(*q))} {int(p != q and any(locate(m) > 0 for m in mids))}"


def check_arrangements(tmp_path):
    rng, unit, probe = random.Random(3), tmp_path / "probe.cpp", tmp_path / "probe"
    unit.write_text(ARRANGEMENT_PROBE)
    build = subprocess.Popen([*CXX, f"-O{LEVEL}", unit, "-o", probe])
    two, ring = [square(0, 0, 4), square(2, 2, 4)], [square(0, 0, 9), square(1, 1, 7, -1), square(2, 2, 2), square(5, 2, 2)]
    bars = [((3, -1), (3, 9)), ((-1, 3), (9, 3))]
    known = [  # faces, holes and vertices
        (plane_row(0, two), "3 0 10"), (plane_row(1, two), "1 0 8"), (plane_row(1, two, bars), "4 0 13"),
        (plane_row(1, two, [((1, 1), (3, 3))], [(1, 0), (4, 1), (5, 5)]), "1 0 10"),
        (plane_row(1, [square(0, 0, 2), square(2, 0, 2)]), "1 0 4"),
        (plane_row(1, ring), "3 1 16"), (plane_row(1, [square(0, 0, 4, -1)]), "0 0 0"),
        ("plane 1 1 0 0 0 1 0 1 1 1 0 1 1 0", "weighted segments are not closed"), ("plane 0 0 0 0", "0 0 0"),
    ]
    pairs = [p for p in build_fixture_catalog() if p.family in ("star", "hollow_cube", "l_bracket", "gripper") and p.parts_a]
    rows = [row for row, _ in known] + [row for _ in range(300) for row in arrangement_case(rng)]
    rows += [*triangle_cases(rng), *(row for pair in pairs for _ in "ab" for row in solid_cases(rng, pair))]
    assert build.wait() == 0
    done = subprocess.run([probe], input="\n".join(rows), capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout.splitlines()[:len(known)] == [line for _, line in known]


def volume6(points):
    (a, b, c), (d, e, f), (g, h, i) = (minus(p, points[0]) for p in points[1:])
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def tetrahedron(points):
    turn = 1 if volume6(points) > 0 else -1
    return Mesh(tuple(points), tuple(f[::turn] for f in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))))


def sum_cases(rng, tetrahedra=12, samples=120):
    """Pairs of box unions and of convex solids, some sheared without a change in volume."""
    pairs = [(p.a, p.b, p.parts_a, p.parts_b, box_union_reference) for p in build_fixture_catalog()
             if p.parts_a and len(p.a.faces) < 1000]
    cube = Box((-1,) * 3, (1,) * 3).mesh()
    inner = tetrahedron([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)])  # with edges on the cube
    slab = Box((0,) * 3, (1, Fraction(1, 2), 1))  # leaves a slit in the hole of the first pair
    pairs.append((pairs[0][0], slab.mesh(), pairs[0][2], (slab,), box_union_reference))
    needle = [(0, 0, 0), (3**28, 5**20, 0), (1, 0, 0), (0, 0, 1)]  # for normals beyond 64 bits
    needles = [tetrahedron(needle), tetrahedron([p[1:] + p[:1] for p in needle])]
    pairs += [(*solids, *solids, convex_pair_reference) for solids in ((cube, inner), needles)]
    for _ in range(tetrahedra):
        solids = []
        while len(solids) < 2:
            points = [tuple(rng.randint(-2, 2) for _ in "xyz") for _ in range(4)]
            if volume6(points):
                solids.append(tetrahedron(points))
        pairs.append((*solids, *solids, convex_pair_reference))
    for a, b, parts_a, parts_b, reference in pairs:
        shear = rng.choice((lambda x, y, z: (x, y, z), lambda x, y, z: (x + y, y + 2 * z, 3 * z - x)))
        a, b = (Mesh(tuple(shear(*v) for v in m.vertices), m.faces) for m in (a, b))
        units = [v4_engine.mesh_to_scaled_int64(m)[2] for m in (a, b)]
        unit = math.lcm(*units)
        yield from (solid_case(m, unit // u) for m, u in zip((a, b), units))
        whole = reference(parts_a, parts_b)
        yield f"sum {ratios((6 * unit**3 * whole.volume,))}"
        spans = [(min(c), max(c)) for c in zip(*whole.boundary.vertices)]
        for _ in range(samples):
            den = rng.choice((1, 2, 2, 3**40))
            q = [Fraction(rng.randint(math.floor(lo * den), math.ceil(hi * den)), den) for lo, hi in spans]
            inside = classify_membership_by_parts(parts_a, parts_b, q) == "interior"
            yield f"at {ratios([unit * x for x in shear(*q)])} {int(inside)}"


def check_sums(tmp_path):
    unit, probes = tmp_path / "probe.cpp", [tmp_path / f"probe{i}" for i in range(len(SIMD))]
    unit.write_text(SUM_PROBE)
    builds = [subprocess.Popen([*CXX, *simd, f"-O{LEVEL}", unit, "-o", probe]) for simd, probe in zip(SIMD, probes)]
    rows = "\n".join(sum_cases(random.Random(2)))
    assert [build.wait() for build in builds] == [0] * len(builds)
    done = [subprocess.run([probe], input=rows, capture_output=True, text=True, timeout=60) for probe in probes]
    done = [run for run in done if run.returncode != 3]  # no AVX2 here
    assert {(run.returncode, run.stderr) for run in done} == {(0, "")}
    assert len({run.stdout for run in done}) == 1  # with and without AVX2


def test_arrangements_and_solid_predicates(jobs):
    for job in jobs:
        job.result()


def write_tree(target, skip=None):
    """Write the native files with fresh modes, since the checkout may be read-only."""
    target.mkdir()
    for path in NATIVE.iterdir():
        if path.is_file() and path.name != skip:
            (target / path.name).write_bytes(path.read_bytes())
    return target


def test_build_requires_every_header(tmp_path):
    for name in v4_engine._REQUIRED_V4_HEADERS:
        partial = write_tree(tmp_path / name, skip=name)
        with pytest.raises(FileNotFoundError, match=f"missing native header: {name}"):
            v4_engine.build_v4_library(native_dir=partial)
    whole, witness = write_tree(tmp_path / "whole"), tmp_path / "witness.json"
    (whole / "nested").mkdir()
    library = v4_engine.build_v4_library()
    assert v4_engine.build_v4_library(native_dir=whole) == library
    witness.write_text(json.dumps(v4_engine.v4_abi_info()))
    assert json.loads(witness.read_text())["library_path"] == str(library.resolve())
