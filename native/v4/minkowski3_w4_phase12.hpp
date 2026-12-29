// Phases 1 and 2 of the Minkowski sum A + B: the facets that can be part of its boundary,
// joined in each plane and cut into patches where the facets of other planes meet them.
#ifndef IXAPTA_MNK3_V4_PHASE12_HPP
#define IXAPTA_MNK3_V4_PHASE12_HPP
#include <utility>

#include "minkowski3_w4_arr2d.hpp"
#include "minkowski3_w4_pred3d.hpp"

namespace mnk_w4 {

// A part of a plane that is inside, outside or on the boundary of the sum as a whole. The
// loops index local_verts and keep the patch on their left, seen from the tip of the normal.
struct LocalPatch {
	int plane_id;
	Vec3Q witness_3d;  // strictly inside the patch
	std::vector<Vec2Q> local_verts;
	std::vector<Vec3Q> local_verts_3d;
	std::vector<int> local_outer;
	std::vector<std::vector<int>> local_holes;
};

struct SrcEdge {  // boundary edge of a facet, with the weight of RawSeg2D
	I3 a, b;
	int w;
};
struct PlaneWork : PlaneGroup {
	std::vector<SrcEdge> src_bnd_edges;
	// Phase 2A: the union of the facets, with its loops as in LocalPatch.
	std::vector<Vec2Q> union_verts_2d;
	std::vector<Vec3Q> union_verts_3d;
	std::vector<Loop2D> union_loops;
	Box3d bbox;
	double u_lo = 0, u_hi = 0, v_lo = 0, v_hi = 0;
};

// Collects facets by plane. The key (n, d) sorts like a PlaneKey but has wider numbers, because
// the normal of two edges can need more than 64 bits. Its normal is primitive and its first
// component that is not zero is positive, so both sides of a plane share a group.
class PlaneCollector {
	std::map<std::pair<I128_3, ExactInt>, std::vector<SrcEdge>> groups_;

public:
	// Adds the edges of a facet, which turn counter-clockwise around the primitive normal n.
	void add(I128_3 n, std::vector<SrcEdge> edges) {
		if (n < I128_3{0, 0, 0}) {
			n = -n;
			for (SrcEdge& e : edges) e.w = -e.w;
		}
		const I3& p = edges[0].a;
		ExactInt d = ExactInt(n.x) * p.x + ExactInt(n.y) * p.y + ExactInt(n.z) * p.z;
		std::vector<SrcEdge>& all = groups_[{n, std::move(d)}];
		all.insert(all.end(), edges.begin(), edges.end());
	}
	std::vector<PlaneWork> sorted() {  // moves the edges out
		std::vector<PlaneWork> planes;
		for (std::pair<const std::pair<I128_3, ExactInt>, std::vector<SrcEdge>>& g : groups_) {
			PlaneWork& pg = planes.emplace_back();
			pg.n = g.first.first;
			pg.d = g.first.second;
			init_plane_axes(pg);
			pg.src_bnd_edges = std::move(g.second);
		}
		return planes;
	}
};

// Faces of X moved to the vertices of Y where no neighbour is further out along the normal.
// Elsewhere the moved face is inside the sum.
inline void convolve_faces(const SolidData& X, const SolidData& Y, PlaneCollector& out, uint64_t& cand, uint64_t& kept) {
	std::vector<std::vector<int32_t>> star(Y.verts.size());
	for (const Tri& t : Y.tris) {
		star[t.a].push_back(t.b);
		star[t.b].push_back(t.c);
		star[t.c].push_back(t.a);
	}
	cand += uint64_t(X.faces.size()) * Y.active_verts.size();
	for (const FlatFace& face : X.faces) {
		const I3& n = face.normal;
		for (const int32_t v : Y.active_verts) {
			const I3& p = Y.verts[v];
			const auto above = [&](int32_t w) { return dot128(n, Y.verts[w] - p) > 0; };
			if (std::any_of(star[v].begin(), star[v].end(), above)) continue;
			++kept;
			std::vector<SrcEdge> edges;
			for (const IdPair& e : face.bnd_edges) edges.push_back({X.verts[e.first] + p, X.verts[e.second] + p, 1});
			out.add({n.x, n.y, n.z}, std::move(edges));
		}
	}
}

// Four products per pair of edges tell on which side of the plane of both edges the faces next
// to them go down. If two products have opposite signs, the facet is inside the sum.
struct SideTerm {  // the row value (x, y, z) times column j
	double x, y, z, bound;
	const double *cx, *cy, *cz, *mag;
};

// Bit k is set if rounding cannot hide that column j + k has products of opposite signs. Both
// versions do the same double operations, and 1e-11 is far above their relative error.
#ifdef __AVX2__
inline int certified_culls(const SideTerm (&terms)[4], size_t j) {
	__m256d above = _mm256_setzero_pd(), below = _mm256_setzero_pd();
	for (const SideTerm& t : terms) {
		const __m256d x = _mm256_mul_pd(_mm256_set1_pd(t.x), _mm256_loadu_pd(t.cx + j));
		const __m256d y = _mm256_mul_pd(_mm256_set1_pd(t.y), _mm256_loadu_pd(t.cy + j));
		const __m256d z = _mm256_mul_pd(_mm256_set1_pd(t.z), _mm256_loadu_pd(t.cz + j));
		const __m256d s = _mm256_add_pd(_mm256_add_pd(x, y), z);
		const __m256d err = _mm256_mul_pd(_mm256_set1_pd(t.bound), _mm256_loadu_pd(t.mag + j));
		above = _mm256_or_pd(above, _mm256_cmp_pd(s, err, _CMP_GT_OQ));
		below = _mm256_or_pd(below, _mm256_cmp_pd(s, _mm256_sub_pd(_mm256_setzero_pd(), err), _CMP_LT_OQ));
	}
	return _mm256_movemask_pd(_mm256_and_pd(above, below));
}
#else
inline int certified_culls(const SideTerm (&terms)[4], size_t j) {
	int culled = 0;
	for (int k = 0; k < 4; ++k) {
		bool above = false, below = false;
		for (const SideTerm& t : terms) {
			const double x = t.x * t.cx[j + k], y = t.y * t.cy[j + k], z = t.z * t.cz[j + k];
			const double s = (x + y) + z, err = t.bound * t.mag[j + k];
			above |= s > err;
			below |= s < -err;
		}
		culled |= int(above && below) << k;
	}
	return culled;
}
#endif

// Parallelograms spanned by a convex edge of A and one of B.
inline void convolve_edges(const SolidData& A, const SolidData& B, PlaneCollector& out, Telemetry& st) {
	constexpr double EPS = 1e-11;
	const size_t n_a = A.convex_edges.size(), n_b = B.convex_edges.size();
	st.ee_cand += uint64_t(n_a) * n_b;
	for (size_t i = 0; i < n_a; ++i) {
		const ConvexEdge& e = A.convex_edges[i];
		const double *bx = B.ee_dx.data(), *by = B.ee_dy.data(), *bz = B.ee_dz.data(), *bm = B.ee_mag_d.data();
		const SideTerm terms[4] = {
			{A.ee_n1x[i], A.ee_n1y[i], A.ee_n1z[i], EPS * A.ee_mag_n1[i], bx, by, bz, bm},
			{-A.ee_n2x[i], -A.ee_n2y[i], -A.ee_n2z[i], EPS * A.ee_mag_n2[i], bx, by, bz, bm},
			{-A.ee_dx[i], -A.ee_dy[i], -A.ee_dz[i], EPS * A.ee_mag_d[i],
				B.ee_n1x.data(), B.ee_n1y.data(), B.ee_n1z.data(), B.ee_mag_n1.data()},
			{A.ee_dx[i], A.ee_dy[i], A.ee_dz[i], EPS * A.ee_mag_d[i],
				B.ee_n2x.data(), B.ee_n2y.data(), B.ee_n2z.data(), B.ee_mag_n2.data()},
		};
		int culled = 0;
		for (size_t j = 0; j < n_b; ++j) {
			if (j % 4 == 0) culled = certified_culls(terms, j);
			if (culled >> (j % 4) & 1) {
				++st.avx2_culled;  // the same number without AVX2
				continue;
			}
			const ConvexEdge& f = B.convex_edges[j];
			const __int128 s[4] = {dot128(e.n1, f.d), -dot128(e.n2, f.d), -dot128(f.n1, e.d), dot128(f.n2, e.d)};
			if (*std::min_element(s, s + 4) < 0 && *std::max_element(s, s + 4) > 0) continue;
			const I128_3 n = normalize_prim(cross128(e.d, f.d));
			if (n == I128_3{0, 0, 0}) continue;
			++st.ee_kept;
			const I3 p = A.verts[e.u] + B.verts[f.u], q = p + e.d, r = q + f.d, t = p + f.d;
			out.add(n, {{p, q, 1}, {q, r, 1}, {r, t, 1}, {t, p, 1}});
		}
	}
}

// Calls fn(plane, fallbacks) for each plane, in this order as far as the threads allow.
// Long jobs go first, so that none of them is left alone at the end.
template <class Fn> inline void run_planes(const std::vector<int>& work_order, ThreadPool* pool, int num_threads,
	uint64_t& fallbacks, const Fn& fn) {
	const int n_planes = int(work_order.size());
	std::atomic<int> next_k{0};
	std::atomic<uint64_t> total{0};
	const auto worker = [&](int) {
		uint64_t lfb = 0;
		for (int k = next_k++; k < n_planes; k = next_k++) fn(work_order[k], &lfb);
		total += lfb;
	};
	if (pool && n_planes >= 8) {
		pool->parallel_run(num_threads, worker);
	} else {
		worker(0);
	}
	fallbacks += total;
}
template <class Size> inline std::vector<int> longest_first(size_t n_planes, const Size& size) {
	std::vector<int> order(n_planes);
	std::iota(order.begin(), order.end(), 0);
	std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return size(i) > size(j); });
	return order;
}

// Phase 2A: joins the facets of a plane.
inline void unite_facets(PlaneWork& pg, uint64_t* fb) {
	std::vector<RawSeg2D> segs;
	for (const SrcEdge& e : pg.src_bnd_edges) segs.push_back({project_i3(pg, e.a), project_i3(pg, e.b), e.w, false});
	std::vector<Vec2Q> no_points;
	Arrangement2DResult joined = run_2d_arrangement(segs, no_points, true, fb);
	pg.union_verts_2d = std::move(joined.verts);
	for (const Vec2Q& p : pg.union_verts_2d) {
		pg.union_verts_3d.push_back(lift_2d_to_3d(pg, p));
		expand_around(pg.bbox, pg.union_verts_3d.back());
	}
	for (Face2DOut& face : joined.faces) {
		pg.union_loops.push_back(std::move(face.outer));
		for (std::vector<int>& hole : face.holes) pg.union_loops.push_back(std::move(hole));
	}
	pg.u_lo = pg.bbox.lo[pg.u];
	pg.u_hi = pg.bbox.hi[pg.u];
	pg.v_lo = pg.bbox.lo[pg.v];
	pg.v_hi = pg.bbox.hi[pg.v];
}

inline ExactRat plane_value(const PlaneGroup& g, const Vec3Q& p) {  // n . p - d
	return ExactRat(g.n.x) * p.x + ExactRat(g.n.y) * p.y + ExactRat(g.n.z) * p.z - ExactRat(g.d);
}
// The signs of plane_value at pts. False if all are 1 or all are -1.
inline bool plane_signs(const PlaneGroup& g, const std::vector<Vec3Q>& pts, std::vector<int>& signs, uint64_t* fb) {
	const double nx = double(g.n.x), ny = double(g.n.y), nz = double(g.n.z), d = g.d.to_double();
	signs.clear();
	int lo = 1, hi = -1;
	for (const Vec3Q& p : pts) {
		const double x = nx * p.dx, y = ny * p.dy, z = nz * p.dz, s = x + y + z - d;
		const double err = 0x1p-48 * (std::fabs(x) + std::fabs(y) + std::fabs(z) + std::fabs(d)) + std::numeric_limits<double>::min();
		int sign = (s > err) - (s < -err);
		if (sign == 0) {
			++*fb;
			sign = plane_value(g, p).sgn();
		}
		signs.push_back(sign);
		lo = std::min(lo, sign);
		hi = std::max(hi, sign);
	}
	return lo <= 0 && hi >= 0;
}

// Adds the points and segments that the union in another plane shares with the plane pg.
// signs are those of the vertices of other. Along the line of both planes, the union changes
// just above and just below pg only at the hits; it covers the line where it covers either.
inline void cut_by_plane(const PlaneWork& pg, const PlaneWork& other, const std::vector<int>& signs,
	std::vector<RawSeg2D>& segs, std::vector<Vec2Q>& cutter_pts) {
	std::vector<std::pair<Vec2Q, int>> hits;  // with bit 0 for a change above and bit 1 below
	for (const Loop2D& loop : other.union_loops) {
		for (size_t k = 0; k < loop.size(); ++k) {
			const int i = loop[k], j = loop[k + 1 < loop.size() ? k + 1 : 0], x = signs[i], y = signs[j];
			if (x == y) continue;
			const int change = int((x > 0) != (y > 0)) | int((x < 0) != (y < 0)) << 1;
			const Vec3Q &p = other.union_verts_3d[i], &q = other.union_verts_3d[j];
			if (x == 0 || y == 0) {
				hits.emplace_back(project_v3q(pg, x == 0 ? p : q), change);
				continue;
			}
			const ExactRat f = plane_value(pg, p), r = f / (f - plane_value(pg, q));
			const Vec2Q a = project_v3q(pg, p), b = project_v3q(pg, q);
			hits.emplace_back(Vec2Q(a.u + (b.u - a.u) * r, a.v + (b.v - a.v) * r), change);
		}
	}
	std::sort(hits.begin(), hits.end());
	const auto off = [&](const Vec2Q& a, const Vec2Q& b) {  // a segment beyond the union of pg
		return std::max(a.du, b.du) < pg.u_lo || std::min(a.du, b.du) > pg.u_hi || std::max(a.dv, b.dv) < pg.v_lo
			|| std::min(a.dv, b.dv) > pg.v_hi;
	};
	int covered = 0;
	for (size_t i = 0, next = 0; i < hits.size(); i = next) {
		const int before = covered;
		for (next = i; next < hits.size() && hits[next].first == hits[i].first; ++next) covered ^= hits[next].second;
		const Vec2Q& a = hits[i].first;
		if (covered != 0 && next < hits.size()) {
			if (!off(a, hits[next].first)) segs.push_back({a, hits[next].first, 0, true});
		} else if (before == 0 && !off(a, a)) {
			cutter_pts.push_back(a);
		}
	}
	if (covered != 0) throw std::runtime_error("a plane section is not closed");
}

// Phase 2B: cuts the union in plane id where the unions in other planes meet it.
inline void cut_into_patches(const std::vector<PlaneWork>& work, int id, const BVH& plane_bvh,
	std::vector<LocalPatch>& patches, uint64_t* lfb) {
	const PlaneWork& pg = work[id];
	std::vector<RawSeg2D> segs;
	std::vector<Vec2Q> cutter_pts;
	for (const Loop2D& loop : pg.union_loops) {
		for (size_t k = 0; k < loop.size(); ++k) {
			const int next = loop[k + 1 < loop.size() ? k + 1 : 0];
			segs.push_back({pg.union_verts_2d[loop[k]], pg.union_verts_2d[next], 1, false});
		}
	}
	std::vector<int> signs;
	plane_bvh.query_box(pg.bbox, [&](int other) {
		const PlaneWork& o = work[other];
		if (o.n == pg.n) return;  // the same plane or a parallel one
		if (!plane_signs(o, pg.union_verts_3d, signs, lfb)) return;
		if (plane_signs(pg, o.union_verts_3d, signs, lfb)) cut_by_plane(pg, o, signs, segs, cutter_pts);
	});
	const Arrangement2DResult cut = run_2d_arrangement(segs, cutter_pts, false, lfb);
	// Cutters that bound no face are not in cut, for example around a hole without width. The
	// sum can differ there from the rest of the patch, so no witness may be on one.
	for (const Vec2Q& p : cutter_pts) segs.push_back({p, p, 0, true});
	const auto on_cutter = [&](const Vec2Q& p) {
		return std::any_of(segs.begin(), segs.end(), [&](const RawSeg2D& s) {
			return !(p < s.a) && !(s.b < p) && orient2d_fast(s.a, s.b, p, lfb) == 0;
		});
	};
	std::vector<Vec3Q> lifted;
	for (const Vec2Q& p : cut.verts) lifted.push_back(lift_2d_to_3d(pg, p));
	std::vector<int> local(cut.verts.size(), -1);
	for (const Face2DOut& face : cut.faces) {
		LocalPatch patch{id, {}, {}, {}, face.outer, face.holes};
		std::vector<int> used;
		const auto renumber = [&](std::vector<int>& loop) {
			for (int& v : loop) {
				if (local[v] < 0) {
					local[v] = int(used.size());
					used.push_back(v);
					patch.local_verts.push_back(cut.verts[v]);
					patch.local_verts_3d.push_back(lifted[v]);
				}
				v = local[v];
			}
		};
		renumber(patch.local_outer);
		for (std::vector<int>& hole : patch.local_holes) renumber(hole);
		for (const int v : used) local[v] = -1;
		Vec2Q witness;
		std::vector<Vec2Q> pts = patch.local_verts;
		std::vector<Loop2D> holes = patch.local_holes;
		bool found = find_face_witness_2d(pts, patch.local_outer, holes, witness);
		if (found && on_cutter(witness)) {  // go around all of them, as holes with two corners
			for (const RawSeg2D& s : segs) {
				holes.push_back({int(pts.size()), int(pts.size()) + 1});
				pts.insert(pts.end(), {s.a, s.b});
			}
			found = find_face_witness_2d(pts, patch.local_outer, holes, witness);
		}
		if (!found) throw std::runtime_error("a patch has no area");
		patch.witness_3d = lift_2d_to_3d(pg, witness);
		patches.push_back(std::move(patch));
	}
}

// planes gets the planes of all facets in the order of their keys, and plane_raw_patches the
// patches of each. The result does not depend on the number of threads or on AVX2.
inline void run_phase12_conv_and_planes(const SolidData& A, const SolidData& B, ThreadPool* pool, int num_threads,
	Telemetry& st, std::vector<PlaneGroup>& planes, std::vector<std::vector<LocalPatch>>& plane_raw_patches) {
	using Clock = std::chrono::steady_clock;
	const Clock::time_point start = Clock::now();
	PlaneCollector facets;
	convolve_faces(B, A, facets, st.vf_cand, st.vf_kept);
	convolve_faces(A, B, facets, st.fv_cand, st.fv_kept);
	convolve_edges(A, B, facets, st);
	std::vector<PlaneWork> work = facets.sorted();
	const size_t n_planes = work.size();
	st.planes_count = n_planes;
	const Clock::time_point convolved = Clock::now();

	const std::vector<int> work_order_2a = longest_first(n_planes, [&](int i) { return work[i].src_bnd_edges.size(); });
	run_planes(work_order_2a, pool, num_threads, st.exact_fallbacks, [&](int i, uint64_t* lfb) { unite_facets(work[i], lfb); });
	std::vector<Box3d> boxes;
	for (const PlaneWork& pg : work) boxes.push_back(pg.bbox);
	BVH plane_bvh;
	plane_bvh.build_from(std::move(boxes));

	plane_raw_patches.assign(n_planes, {});
	const std::vector<int> work_order_2b = longest_first(n_planes, [&](int i) { return work[i].union_verts_2d.size(); });
	run_planes(work_order_2b, pool, num_threads, st.exact_fallbacks, [&](int i, uint64_t* lfb) {
		cut_into_patches(work, i, plane_bvh, plane_raw_patches[i], lfb);
	});
	planes.assign(work.begin(), work.end());  // keeps the PlaneGroup part
	st.t_conv_ms += std::chrono::duration<double, std::milli>(convolved - start).count();
	st.t_arr_ms += std::chrono::duration<double, std::milli>(Clock::now() - convolved).count();
}

}  // namespace mnk_w4
#endif
