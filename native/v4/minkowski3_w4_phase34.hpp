// Phases 3 and 4 of the Minkowski sum A + B: classifies the cells between the patches, and
// merges the patches with the sum on one side only into the facets of a closed mesh.
#ifndef IXAPTA_MNK3_V4_PHASE34_HPP
#define IXAPTA_MNK3_V4_PHASE34_HPP
#include <utility>

#include "minkowski3_w4_oracle.hpp"
#include "minkowski3_w4_phase12.hpp"

namespace mnk_w4 {

using Ints = std::vector<int>;
using Flags = std::vector<char>;
using IdLists = std::map<IdPair, Ints>;
using Planes = std::vector<PlaneGroup>;
using Patches = std::vector<LocalPatch>;

[[noreturn]] inline void fail(const char* what) { throw std::runtime_error(what); }

struct HalfEdge3D {  // starts at global vertex from, with the patch on the left
	int from, next, prev, patch;
};
struct Patch3D {  // sides 2p and 2p + 1 of patch p look along the normal and against it
	int plane_id;
	const LocalPatch* src;
	int first, last;  // range of its half-edges
};
// Where a patch leaves an edge lo -> hi. Its half-edge runs that way if sign is 1, or else
// against it. A patch that contains the edge inside has two spokes with half = -1.
struct Spoke {
	int half, patch, sign;
	int ccw_side() const { return 2 * patch + int(sign < 0); }  // seen from hi
};
using Ring = std::vector<Spoke>;  // counter-clockwise around an edge, seen from hi
struct PatchComplex {
	std::vector<Vec3Q> global_verts;  // sorted, so ids compare like points
	std::vector<Patch3D> patches;
	std::vector<HalfEdge3D> halves;
	std::vector<Ring> rings;
};

// Like cut_into_patches, but always finds a witness: it tries points on a conic inside a
// triangle of the patch, which a cutter meets at most twice.
inline void cut_with_safe_witnesses(const std::vector<PlaneWork>& work, int id, const BVH& plane_bvh,
	Patches& patches, uint64_t* fb) {
	const PlaneWork& pg = work[id];
	std::vector<RawSeg2D> segs;
	std::vector<Vec2Q> points;
	for (const Loop2D& loop : pg.union_loops) {
		for (size_t k = 0; k < loop.size(); ++k) {
			segs.push_back({pg.union_verts_2d[loop[k]], pg.union_verts_2d[loop[(k + 1) % loop.size()]], 1, false});
		}
	}
	Ints signs;
	plane_bvh.query_box(pg.bbox, [&](int other) {
		const PlaneWork& o = work[other];
		if (o.n == pg.n || !plane_signs(o, pg.union_verts_3d, signs, fb)) return;
		if (plane_signs(pg, o.union_verts_3d, signs, fb)) cut_by_plane(pg, o, signs, segs, points);
	});
	const Arrangement2DResult cut = run_2d_arrangement(segs, points, false, fb);
	for (const Vec2Q& p : points) segs.push_back({p, p, 0, true});
	for (const Face2DOut& face : cut.faces) {
		std::vector<Tri> tris;
		triangulate_face_2d(cut.verts, face.outer, face.holes, tris, fb);
		const Vec2Q &a = cut.verts[tris[0].a], &b = cut.verts[tris[0].b], &c = cut.verts[tris[0].c];
		Vec2Q w;
		const auto on_w = [&](const RawSeg2D& s) {
			const auto [lo, hi] = std::minmax(s.a, s.b);
			return !(w < lo) && !(hi < w) && orient2d_fast(lo, hi, w, fb) == 0;
		};
		for (__int128 k = 1; k == 1 || std::any_of(segs.begin(), segs.end(), on_w); ++k) {
			const ExactRat r(k), t(ExactInt(1), ExactInt(1 + k + k * k));
			w = Vec2Q((a.u + r * (b.u + r * c.u)) * t, (a.v + r * (b.v + r * c.v)) * t);
		}
		LocalPatch patch{id, lift_2d_to_3d(pg, w), {}, {}, face.outer, face.holes};
		std::unordered_map<int, int> local;
		const auto renumber = [&](Ints& loop) {
			for (int& v : loop) {
				const auto at = local.try_emplace(v, int(local.size()));
				if (at.second) patch.local_verts.push_back(cut.verts[v]);
				v = at.first->second;
			}
		};
		renumber(patch.local_outer);
		for (Ints& hole : patch.local_holes) renumber(hole);
		for (const Vec2Q& p : patch.local_verts) patch.local_verts_3d.push_back(lift_2d_to_3d(pg, p));
		patches.push_back(std::move(patch));
	}
}

// Phases 1 and 2. run_phase12_conv_and_planes throws if cutters that bound no face hide the
// inside of a patch. Then all planes are cut again.
inline void cut_planes(const SolidData& A, const SolidData& B, ThreadPool* pool, int threads, Telemetry& st,
	Planes& planes, std::vector<Patches>& raw) {
	const Telemetry before = st;
	try {
		run_phase12_conv_and_planes(A, B, pool, threads, st, planes, raw);
		return;
	} catch (const std::runtime_error&) {
		st = before;
	}
	PlaneCollector facets;
	convolve_faces(B, A, facets, st.vf_cand, st.vf_kept);
	convolve_faces(A, B, facets, st.fv_cand, st.fv_kept);
	convolve_edges(A, B, facets, st);
	std::vector<PlaneWork> work = facets.sorted();
	st.planes_count = work.size();
	Ints order(work.size());
	std::iota(order.begin(), order.end(), 0);
	run_planes(order, pool, threads, st.exact_fallbacks, [&](int i, uint64_t* fb) { unite_facets(work[i], fb); });
	std::vector<Box3d> boxes;
	for (const PlaneWork& pg : work) boxes.push_back(pg.bbox);
	BVH plane_bvh;
	plane_bvh.build_from(std::move(boxes));
	raw.assign(work.size(), {});
	run_planes(order, pool, threads, st.exact_fallbacks, [&](int i, uint64_t* fb) {
		cut_with_safe_witnesses(work, i, plane_bvh, raw[i], fb);
	});
	planes.assign(work.begin(), work.end());
}

// Numbers the patches plane by plane, whatever the threads of phase 2 did.
inline void merge_patches(const std::vector<Patches>& raw, PatchComplex& c, uint64_t* fb) {
	std::map<Vec3Q, int> ids;
	for (int pid = 0; pid < int(raw.size()); ++pid) {
		for (const LocalPatch& p : raw[pid]) {
			const int id = int(c.patches.size()), first = int(c.halves.size());
			Ints global;
			for (const Vec3Q& v : p.local_verts_3d) global.push_back(ids.try_emplace(v, int(ids.size())).first->second);
			std::vector<Ints> at(global.size());  // half-edges by local vertex
			Ints local;
			const auto add = [&](const Ints& loop) {
				const int base = int(c.halves.size()), n = int(loop.size());
				for (int k = 0; k < n; ++k) {
					at[loop[k]].push_back(base + k);
					local.push_back(loop[k]);
					c.halves.push_back({global[loop[k]], base + (k + 1) % n, base + (k + n - 1) % n, id});
				}
			};
			add(p.local_outer);
			for (const Ints& hole : p.local_holes) add(hole);
			// Where loops touch, relink them so that next goes around one corner of the patch.
			const auto pt = [&](int h) -> const Vec2Q& { return p.local_verts[local[h - first]]; };
			const auto left = [&](int i, int j, int k) { return orient2d_fast(pt(i), pt(j), pt(k), fb) > 0; };
			for (const Ints& same : at) {
				for (size_t x = 0; x < same.size(); ++x) {
					for (size_t y = x + 1; y < same.size(); ++y) {
						HalfEdge3D &h = c.halves[same[x]], &g = c.halves[same[y]];
						const bool s = left(h.prev, same[x], g.next), t = left(same[x], h.next, g.next);
						if (left(h.prev, same[x], h.next) ? !(s && t) : !(s || t)) continue;
						std::swap(c.halves[h.next].prev, c.halves[g.next].prev);
						std::swap(h.next, g.next);
					}
				}
			}
			c.patches.push_back({pid, &p, first, int(c.halves.size())});
		}
	}
	Ints rank(ids.size());
	for (const std::pair<const Vec3Q, int>& e : ids) {
		rank[e.second] = int(c.global_verts.size());
		c.global_verts.push_back(e.first);
	}
	for (HalfEdge3D& h : c.halves) h.from = rank[h.from];
}

inline Vec3Q midpoint(const Vec3Q& a, const Vec3Q& b) {
	const ExactRat half(ExactInt(1), ExactInt(2));
	return Vec3Q((a.x + b.x) * half, (a.y + b.y) * half, (a.z + b.z) * half);
}

// Is the edge a b inside the patch? No patch edge is there, so the middle is enough.
inline bool patch_contains_edge(const PlaneGroup& g, const LocalPatch& p, const Vec3Q& a, const Vec3Q& b, uint64_t* fb) {
	Ints signs;
	if (!plane_signs(g, {a, b}, signs, fb) || signs[0] != 0 || signs[1] != 0) return false;
	const Vec2Q mid = project_v3q(g, midpoint(a, b));
	const auto in = [&](const Ints& loop) { return pt_in_poly_2d_strict(mid, p.local_verts, loop, fb); };
	return in(p.local_outer) && std::none_of(p.local_holes.begin(), p.local_holes.end(), in);
}

// The patches around every edge, sorted by angle.
inline void build_rings(const Planes& planes, PatchComplex& c, uint64_t* fb) {
	std::map<IdPair, Ring> edges;
	for (int i = 0; i < int(c.halves.size()); ++i) {
		const int a = c.halves[i].from, b = c.halves[c.halves[i].next].from;
		edges[std::minmax(a, b)].push_back({i, c.halves[i].patch, a < b ? 1 : -1});
	}
	std::vector<Box3d> boxes(c.patches.size());
	for (const HalfEdge3D& h : c.halves) expand_around(boxes[h.patch], c.global_verts[h.from]);
	BVH patch_bvh;
	patch_bvh.build_from(std::move(boxes));

	for (std::pair<const IdPair, Ring>& edge : edges) {
		Ring& ring = edge.second;
		const Vec3Q &a = c.global_verts[edge.first.first], &b = c.global_verts[edge.first.second];
		// A cut that ends inside a patch is not an edge of it, but still separates its cells.
		Box3d box;
		expand_around(box, a);
		expand_around(box, b);
		patch_bvh.query_box(box, [&](int p) {
			const int plane = c.patches[p].plane_id;
			for (const Spoke& s : ring) {
				if (c.patches[s.patch].plane_id == plane) return;
			}
			if (!patch_contains_edge(planes[plane], *c.patches[p].src, a, b, fb)) return;
			for (const int sign : {1, -1}) ring.push_back({-1, p, sign});
		});
		// The normals times sign are the spokes turned by 90 degrees. Leaving out the axis keeps
		// their order.
		const int axis = a.x != b.x ? 0 : a.y != b.y ? 1 : 2;
		const auto part = [&](const Spoke& s, int k) { return s.sign * coord_of(planes[c.patches[s.patch].plane_id].n, (axis + k) % 3); };
		std::sort(ring.begin(), ring.end(), [&](const Spoke& s, const Spoke& t) {
			const __int128 su = part(s, 1), sv = part(s, 2), tu = part(t, 1), tv = part(t, 2);
			const bool s_low = sv < 0 || (sv == 0 && su < 0), t_low = tv < 0 || (tv == 0 && tu < 0);
			if (s_low != t_low) return t_low;
			return ExactInt(su) * tv > ExactInt(sv) * tu;
		});
		c.rings.push_back(std::move(ring));
	}
}

inline void join_sets(Ints& up, int i, int j) {
	i = find_root(up, i);
	j = find_root(up, j);
	up[std::max(i, j)] = std::min(i, j);
}

struct PlaneApprox {
	double x, y, z, d;
};

// A point in the cell next to one side of a patch: from its witness along the normal, at most
// half of the way to the next plane. Planes through the witness have no patch there.
inline Vec3Q cell_witness(const Planes& planes, const std::vector<PlaneApprox>& approx,
	const Patch3D& patch, int side, uint64_t* fb) {
	const PlaneApprox& own = approx[patch.plane_id];
	const Vec3Q& w = patch.src->witness_3d;
	double reach = 1;
	for (int i = 0; i < int(planes.size()); ++i) {
		if (i == patch.plane_id) continue;
		const PlaneApprox& g = approx[i];
		const double x = g.x * w.dx, y = g.y * w.dy, z = g.z * w.dz;
		const double err = 0x1p-48 * (std::fabs(x) + std::fabs(y) + std::fabs(z) + std::fabs(g.d));
		double gap = std::fabs(x + y + z - g.d);
		if (gap <= 2 * err) {
			++*fb;
			const ExactRat value = plane_value(planes[i], w);
			if (value.is_zero()) continue;
			gap = 2 * std::fabs(value.to_double());
		}
		reach = std::min(reach, gap / 2 / (std::fabs(g.x * own.x) + std::fabs(g.y * own.y) + std::fabs(g.z * own.z)));
	}
	if (reach <= 0) fail("a cell is too thin");
	ExactInt power = side % 2 == 0 ? 1 : -1;
	for (int k = 1 - std::ilogb(reach); k > 0; k -= 60) power = power * (__int128(1) << std::min(k, 60));
	const ExactRat step(ExactInt(1), power);
	const I128_3& n = planes[patch.plane_id].n;
	return Vec3Q(w.x + step * n.x, w.y + step * n.y, w.z + step * n.z);
}

// Phase 3: which sides of the patches are inside the sum? Sides that face each other around
// an edge are in one cell, and one point decides for it.
inline Flags classify_cells(const SolidData& A, const SolidData& B, const Planes& planes,
	const PatchComplex& c, ThreadPool* pool, int threads, Telemetry& st) {
	Ints cell(2 * c.patches.size()), roots;
	std::iota(cell.begin(), cell.end(), 0);
	for (const Ring& ring : c.rings) {
		for (size_t i = 0; i < ring.size(); ++i) join_sets(cell, ring[i].ccw_side(), ring[(i + 1) % ring.size()].ccw_side() ^ 1);
	}
	for (int s = 0; s < int(cell.size()); ++s) {
		if (find_root(cell, s) == s) roots.push_back(s);
	}
	std::vector<PlaneApprox> approx;
	for (const PlaneGroup& g : planes) approx.push_back({double(g.n.x), double(g.n.y), double(g.n.z), g.d.to_double()});
	Flags cov(cell.size());
	run_planes(roots, pool, threads, st.exact_fallbacks, [&](int side, uint64_t* lfb) {
		cov[side] = solids_overlap_interior(A, B, cell_witness(planes, approx, c.patches[side / 2], side, lfb), lfb);
	});
	for (int s = 0; s < int(cell.size()); ++s) cov[s] = cov[find_root(cell, s)];
	return cov;
}

// The surviving half-edges with the sum below them.
struct Shell {
	std::vector<HalfEdge3D> halves;
	Ints mate, group;  // across the edge; by patch, or -1
	Ints corner;  // union-find of half-edges that start at the same output vertex
};

// Pairs the survivors around one edge. Where more than two meet, a pair has the sum between
// its patches, or the outside if swapped, so that parts that only touch are not connected.
// First come the spokes of a patch that contains the edge, or else two patches in one plane.
inline void pair_ring(const Ring& ring, const Flags& cov, bool swapped, Shell& shell) {
	Ring live;
	for (const Spoke& s : ring) {
		if (shell.group[s.patch] >= 0) live.push_back(s);
	}
	const size_t n = live.size();
	if (n % 2 != 0) fail("open surface");
	if (n == 0) return;
	size_t start = (cov[live[0].ccw_side()] != 0) != swapped ? 0 : 1, skip = n;
	for (size_t i = 0; i < n; ++i) {
		for (size_t j = i + 1; j < n; ++j) {
			if (shell.group[live[i].patch] != shell.group[live[j].patch]) continue;
			if (skip == n || (live[i].half < 0 && live[start].half >= 0)) start = i, skip = j;
		}
	}
	if (skip < n) std::rotate(live.begin() + start + 1, live.begin() + skip, live.begin() + skip + 1);
	std::rotate(live.begin(), live.begin() + start, live.end());
	for (size_t i = 0; i < n; i += 2) {
		const int x = live[i].half, y = live[i + 1].half;
		if (x < 0 && y < 0) continue;
		if (x < 0 || y < 0) fail("open surface");
		shell.mate[x] = y;
		shell.mate[y] = x;
	}
}

inline Shell build_shell(const PatchComplex& c, const Flags& cov, const Ints& group) {
	Shell shell{c.halves, Ints(c.halves.size(), -1), group, {}};
	const int n = int(c.halves.size());
	for (int i = 0; i < n; ++i) {
		HalfEdge3D& h = shell.halves[i];
		if (!cov[2 * h.patch]) continue;
		h.from = c.halves[h.next].from;  // turned around, to be seen from outside
		std::swap(h.next, h.prev);
	}
	Flags swapped(c.rings.size());
	for (bool again = true; again;) {
		again = false;
		for (size_t r = 0; r < c.rings.size(); ++r) pair_ring(c.rings[r], cov, swapped[r], shell);
		shell.corner.resize(n);
		std::iota(shell.corner.begin(), shell.corner.end(), 0);
		for (int i = 0; i < n; ++i) {
			if (shell.mate[i] >= 0) join_sets(shell.corner, i, shell.halves[shell.mate[i]].next);
		}
		// Two pairs must not share both end vertices. The other pairing separates one of them.
		for (size_t r = 0; r < c.rings.size(); ++r) {
			std::vector<IdPair> ends;
			for (const Spoke& s : c.rings[r]) {
				if (s.half < 0 || shell.mate[s.half] < s.half) continue;
				ends.push_back(std::minmax(find_root(shell.corner, s.half), find_root(shell.corner, shell.halves[s.half].next)));
			}
			std::sort(ends.begin(), ends.end());
			if (std::adjacent_find(ends.begin(), ends.end()) == ends.end() || swapped[r]) continue;
			swapped[r] = 1;
			again = true;
		}
	}
	return shell;
}

// Triangulates the loops in one plane. Holes go to the smallest loop around them.
inline void triangulate_loops(const std::vector<Vec2Q>& pts, std::vector<Loop2D>& loops, std::vector<Tri>& tris, uint64_t* fb) {
	std::vector<Loop2D> outer, holes;
	std::vector<ExactRat> area;
	for (Loop2D& loop : loops) {
		const ExactRat a = poly_area2(pts, loop);
		if (a.sgn() > 0) area.push_back(a);
		(a.sgn() > 0 ? outer : holes).push_back(std::move(loop));
	}
	std::vector<std::vector<Loop2D>> inside(outer.size());
	for (Loop2D& hole : holes) {
		int best = -1;
		Vec2Q w;
		if (!find_face_witness_2d(pts, hole, {}, w)) fail("a hole has no area");
		const ExactRat least = -poly_area2(pts, hole);
		for (int i = 0; i < int(outer.size()); ++i) {  // smaller ones are islands in the hole
			if (area[i] <= least || (best >= 0 && area[best] <= area[i])) continue;
			if (pt_in_poly_2d_strict(w, pts, outer[i], fb)) best = i;
		}
		if (best < 0) fail("a hole is outside");
		inside[best].push_back(std::move(hole));
	}
	for (size_t i = 0; i < outer.size(); ++i) triangulate_face_2d(pts, outer[i], inside[i], tris, fb);
}

// 64-bit FNV-1a over the reduced fractions and the triangles.
inline uint64_t canonical_mesh_hash(const std::vector<Vec3Q>& verts, const std::vector<Tri>& tris) {
	uint64_t h = 14695981039346656037ull;
	const auto add = [&](uint64_t x) {
		for (int k = 0; k < 64; k += 8) h = (h ^ (x >> k & 255)) * 1099511628211ull;
	};
	const ExactInt base = __int128(1) << 64;
	add(verts.size());
	for (const Vec3Q& v : verts) {
		for (const ExactInt* x : {&v.x.num, &v.x.den, &v.y.num, &v.y.den, &v.z.num, &v.z.den}) {
			add(x->sgn());
			for (ExactInt rest = x->sgn() < 0 ? -*x : *x, high; !rest.is_zero(); rest = high) {
				high = rest / base;
				add((rest - high * base).small_val());
			}
		}
	}
	for (const Tri& t : tris) {
		for (const int i : {t.a, t.b, t.c}) add(i);
	}
	return h;
}

// A diagonal of a facet may join the ends of an edge that touches the facet. It is split in the
// middle, so that no edge has four triangles.
inline void split_shared_diagonals(OutputMesh& m, Ints& facet) {
	IdLists uses;  // triangles by edge
	for (int i = 0; i < int(m.tris.size()); ++i) {
		Tri t = m.tris[i];
		for (int k = 0; k < 3; ++k, t = {t.b, t.c, t.a}) uses[std::minmax(t.a, t.b)].push_back(i);
	}
	for (const IdLists::value_type& use : uses) {
		const Ints& all = use.second;  // the two sides of a diagonal are neighbors
		const int u = use.first.first, v = use.first.second;
		for (size_t x = 1; x < all.size() && all.size() > 2; ++x) {
			if (facet[all[x - 1]] != facet[all[x]]) continue;
			const Vec3Q mid = midpoint(m.exact_verts[u], m.exact_verts[v]);
			const int id = int(m.verts.size());
			m.exact_verts.push_back(mid);
			m.verts.push_back({mid.dx, mid.dy, mid.dz});
			for (const int i : {all[x - 1], all[x]}) {
				Tri t = m.tris[i];
				while (t.c == u || t.c == v) t = {t.b, t.c, t.a};
				Ints& moved = uses[std::minmax(t.b, t.c)];
				std::replace(moved.begin(), moved.end(), i, int(m.tris.size()));
				m.tris[i] = {t.a, id, t.c};
				m.tris.push_back({id, t.b, t.c});
				facet.push_back(facet[i]);
			}
		}
	}
}

// Phase 4: merges the survivors of each oriented plane, triangulates the facets, divides by
// the scale D, and sorts the result.
inline void merge_facets(const Planes& planes, const PatchComplex& c, const Flags& cov,
	const ExactInt& D, OutputMesh& result) {
	IdLists groups;  // by (plane_id, flip)
	Ints group(c.patches.size(), -1);
	for (int p = 0; p < int(c.patches.size()); ++p) {
		const bool cov_plus = cov[2 * p], cov_minus = cov[2 * p + 1];
		if (cov_plus == cov_minus) continue;
		groups[{c.patches[p].plane_id, int(cov_plus)}].push_back(p);
		group[p] = 2 * c.patches[p].plane_id + int(cov_plus);
		++result.stats.patches_kept;
	}
	if (groups.empty()) fail("no surface");
	Shell shell = build_shell(c, cov, group);
	const std::vector<HalfEdge3D>& halves = shell.halves;
	const int n = int(halves.size());
	const auto inner = [&](int i) { return group[halves[i].patch] == group[halves[shell.mate[i]].patch]; };

	// A vertex on two oriented planes is pinned, so no facet can drop it alone.
	Ints seen_in(n, -1), leaving(n);
	Flags v_pinned(n), done(n);
	for (int i = 0; i < n; ++i) {
		const int g = group[halves[i].patch], v = find_root(shell.corner, i);
		if (g < 0) continue;
		if (seen_in[v] >= 0 && seen_in[v] != g) v_pinned[v] = 1;
		seen_in[v] = g;
		leaving[v] += int(!inner(i));
	}

	struct Sector {  // a corner of a facet
		int prev, next, vertex;
	};
	std::vector<Vec2Q> pts(c.global_verts.size());
	std::vector<Tri> tris;  // with roots of shell.corner
	Ints facet;  // by triangle
	uint64_t* const fb = &result.stats.exact_fallbacks;
	for (const IdLists::value_type& entry : groups) {
		PlaneGroup g = planes[entry.first.first];
		if (entry.first.second != 0) {
			g.n = -g.n;
			g.d = -g.d;
			init_plane_axes(g);
		}
		std::vector<Loop2D> loops;
		std::unordered_map<int, std::vector<Sector>> sectors;  // by global vertex
		for (const int p : entry.second) {
			for (int h = c.patches[p].first; h < c.patches[p].last; ++h) {
				if (done[h] || inner(h)) continue;
				Ints walk;
				for (int i = h; !done[i];) {
					done[i] = 1;
					walk.push_back(i);
					pts[halves[i].from] = project_v3q(g, c.global_verts[halves[i].from]);
					for (i = halves[i].next; inner(i);) i = halves[shell.mate[i]].next;
				}
				Loop2D loop;
				bool slit = false;  // other facets end there
				for (size_t k = 0; k < walk.size(); ++k) {
					const int prev = halves[walk[(k + walk.size() - 1) % walk.size()]].from, at = halves[walk[k]].from;
					const int next = halves[walk[(k + 1) % walk.size()]].from, v = find_root(shell.corner, walk[k]);
					if (!v_pinned[v] && leaving[v] == 1 && orient2d_fast(pts[prev], pts[at], pts[next], fb) == 0) continue;
					slit |= prev == next;
					loop.push_back(at);
					sectors[at].push_back({prev, next, v});
				}
				if (slit) loops.push_back(loop);
				else for (Loop2D& simple : decompose_cycle_drop_bridges(loop)) loops.push_back(std::move(simple));
			}
		}
		const size_t begin = tris.size();
		result.stats.coplanar_merged_patches += entry.second.size() - 1;
		triangulate_loops(pts, loops, tris, fb);
		facet.resize(tris.size(), entry.second[0]);
		// Where parts of a facet touch, the sector around a triangle tells which vertex it uses.
		const auto vertex_of = [&](int at, int next, int prev) {
			const std::vector<Sector>& all = sectors.at(at);
			if (all.size() == 1) return all[0].vertex;
			const Vec2Q &o = pts[at], &x = pts[next], &y = pts[prev], mid(x.u + y.u - o.u, x.v + y.v - o.v);
			const auto left = [&](const Vec2Q& p, const Vec2Q& q) { return orient2d_fast(o, p, q, fb) > 0; };
			for (const Sector& s : all) {
				const Vec2Q &p = pts[s.next], &q = pts[s.prev];
				const bool t = left(p, mid), u = left(mid, q);
				if (left(p, q) ? t && u : t || u) return s.vertex;
			}
			fail("no such corner");
		};
		for (size_t i = begin; i < tris.size(); ++i) {
			const Tri t = tris[i];
			tris[i] = {vertex_of(t.a, t.b, t.c), vertex_of(t.b, t.c, t.a), vertex_of(t.c, t.a, t.b)};
		}
	}

	std::vector<IdPair> order;  // global vertex and root
	for (const Tri& t : tris) {
		for (const int v : {t.a, t.b, t.c}) order.emplace_back(halves[v].from, v);
	}
	std::sort(order.begin(), order.end());
	order.erase(std::unique(order.begin(), order.end()), order.end());
	const ExactRat invD(ExactInt(1), ExactInt(D));
	Ints index(n);
	for (const IdPair& o : order) {
		const Vec3Q &v = c.global_verts[o.first], r(v.x * invD, v.y * invD, v.z * invD);
		index[o.second] = int(result.verts.size());
		result.exact_verts.push_back(r);
		result.verts.push_back({r.dx, r.dy, r.dz});
	}
	for (const Tri& t : tris) result.tris.push_back({index[t.a], index[t.b], index[t.c]});
	split_shared_diagonals(result, facet);
	for (Tri& t : result.tris) {
		while (t.a > std::min(t.b, t.c)) t = {t.b, t.c, t.a};
	}
	std::sort(result.tris.begin(), result.tris.end(), [](const Tri& s, const Tri& t) {
		return s.a != t.a ? s.a < t.a : s.b != t.b ? s.b < t.b : s.c < t.c;
	});
	result.canonical_hash = canonical_mesh_hash(result.exact_verts, result.tris);
}

inline __int128 lcm128(__int128 a, __int128 b) {
	__int128 r;
	if (__builtin_mul_overflow(a / __int128(ExactInt::gcd128(u128(a), u128(b))), b, &r)) {
		throw std::invalid_argument("common denominator overflows");
	}
	return r;
}

// The regularized sum as a closed mesh, or std::invalid_argument for bad input.
inline OutputMesh compute_minkowski_w4(const ShellMesh& meshA, const ShellMesh& meshB, int num_threads = 1) {
	const auto start = std::chrono::steady_clock::now();
	const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
	if (meshA.denom <= 0 || meshB.denom <= 0) throw std::invalid_argument("denominators must be positive");
	const __int128 D = lcm128(meshA.denom, meshB.denom);
	ThreadPool* const pool = num_threads > 1 ? &global_pool(num_threads) : nullptr;
	OutputMesh result;
	Telemetry& st = result.stats;
	SolidData A, B;
	const auto init = [&](int id) {
		if (id == 0) A.init(meshA, int64_t(D / meshA.denom));
		else B.init(meshB, int64_t(D / meshB.denom));
	};
	if (pool && meshA.tris.size() + meshB.tris.size() >= 150) pool->parallel_run(2, init);
	else init(0), init(1);
	st.t_prep_ms = ms();

	Planes planes;
	std::vector<Patches> raw;
	cut_planes(A, B, pool, num_threads, st, planes, raw);

	st.t_cell_ms -= ms();
	PatchComplex complex;
	merge_patches(raw, complex, &st.exact_fallbacks);
	build_rings(planes, complex, &st.exact_fallbacks);
	const Flags cov = classify_cells(A, B, planes, complex, pool, num_threads, st);
	st.t_cell_ms += ms();
	st.t_tri_ms -= ms();
	merge_facets(planes, complex, cov, D, result);
	st.t_tri_ms += ms();
	st.t_total_ms = std::max(ms(), 1e-9);
	return result;
}

}  // namespace mnk_w4
#endif
