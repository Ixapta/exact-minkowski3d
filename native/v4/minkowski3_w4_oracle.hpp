// Exact test whether the interiors of A and q - B share a point, so that q is inside A + B.
#ifndef IXAPTA_MNK3_V4_ORACLE_HPP
#define IXAPTA_MNK3_V4_ORACLE_HPP
#include <utility>

#include "minkowski3_w4_pred3d.hpp"

namespace mnk_w4 {

// The point reflection x -> q - x swaps A and q - B with q - A and B, so every test below works
// in the integer frame of one solid Y, with the other solid X reflected into it.
inline Vec3Q reflect(const Vec3Q& q, const I3& p) {
	return Vec3Q(q.x - ExactRat(p.x), q.y - ExactRat(p.y), q.z - ExactRat(p.z));
}

// Does one of the 11 directions that can separate two triangles separate them? A rounded
// direction still proves it. eps is well above the rounding error of every coordinate.
using Corners = std::array<std::array<double, 3>, 3>;
inline bool certainly_apart(const Corners& a, const Corners& b, const I3& na, const I3& nb, double eps) {
	const auto apart = [&](double x, double y, double z) {
		double lo[2], hi[2];
		for (int k = 0; k < 2; ++k) {
			const Corners& p = k == 0 ? a : b;
			double s[3];
			for (int i = 0; i < 3; ++i) s[i] = x * p[i][0] + y * p[i][1] + z * p[i][2];
			lo[k] = std::min(s[0], std::min(s[1], s[2]));
			hi[k] = std::max(s[0], std::max(s[1], s[2]));
		}
		const double err = 4 * eps * (std::fabs(x) + std::fabs(y) + std::fabs(z));
		return hi[0] + err < lo[1] || hi[1] + err < lo[0];
	};
	if (apart(double(na.x), double(na.y), double(na.z)) || apart(double(nb.x), double(nb.y), double(nb.z))) return true;
	for (int i = 0; i < 3; ++i) {
		const std::array<double, 3> &p = a[i], &q = a[(i + 1) % 3];
		const double ux = q[0] - p[0], uy = q[1] - p[1], uz = q[2] - p[2];
		for (int j = 0; j < 3; ++j) {
			const std::array<double, 3> &r = b[j], &s = b[(j + 1) % 3];
			const double vx = s[0] - r[0], vy = s[1] - r[1], vz = s[2] - r[2];
			if (apart(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)) return true;
		}
	}
	return false;
}

// Does the inside of triangle t of X, reflected, enter Y? near lists the triangles of Y that
// touch it. They meet it in points and segments, which cut it into regions that are inside
// Y or outside. Seen from corner 0, each region with an area covers a range of directions
// between two corners of the cut, so one segment per gap between those directions finds it.
inline bool face_enters_solid(const SolidData& X, int t, const Vec3Q& q, const SolidData& Y,
	const std::vector<std::pair<int, int>>& near, uint64_t* fb) {
	const I3& n = X.tri_normals[t];
	const Tri& tri = X.tris[t];
	const Vec3Q c0 = reflect(q, X.verts[tri.a]), c1 = reflect(q, X.verts[tri.b]), c2 = reflect(q, X.verts[tri.c]);
	PlaneGroup g{{n.x, n.y, n.z}, 0};
	init_plane_axes(g);
	const Vec2Q t0 = project_v3q(g, c0), t1 = project_v3q(g, c1), t2 = project_v3q(g, c2);
	const ExactRat level = ExactRat(n.x) * c0.x + ExactRat(n.y) * c0.y + ExactRat(n.z) * c0.z;

	std::vector<ExactRat> cuts{ExactRat(0), ExactRat(1)};  // directions, by where they meet the side t1 t2
	const auto cut_between = [&](const ExactRat& f1, const ExactRat& f2) {  // zero of a function that is f1 at t1, f2 at t2
		if (f1.sgn() * f2.sgn() < 0) cuts.push_back(f1 / (f1 - f2));
	};
	const auto first = std::lower_bound(near.begin(), near.end(), std::pair<int, int>(t, -1));
	for (auto it = first; it != near.end() && it->first == t; ++it) {
		const Tri& s = Y.tris[it->second];
		const I3 p[3] = {Y.verts[s.a], Y.verts[s.b], Y.verts[s.c]};
		ExactRat f[3];
		for (int k = 0; k < 3; ++k) f[k] = ExactRat(dot128(n, p[k])) - level;
		std::vector<Vec2Q> on;  // corners of the part of s in the plane of t
		for (int k = 0; k < 3; ++k) {
			const int m = (k + 1) % 3;
			const Vec2Q a = project_i3(g, p[k]), b = project_i3(g, p[m]);
			if (f[k].is_zero()) on.push_back(a);
			if (f[k].sgn() * f[m].sgn() >= 0) continue;
			const ExactRat r = f[k] / (f[k] - f[m]);
			on.emplace_back(a.u + (b.u - a.u) * r, a.v + (b.v - a.v) * r);
		}
		for (size_t i = 0; i < on.size(); ++i) {
			cut_between(cross2d_exact(t0, on[i], t1), cross2d_exact(t0, on[i], t2));
			for (size_t j = 0; j < i; ++j) cut_between(cross2d_exact(on[j], on[i], t1), cross2d_exact(on[j], on[i], t2));
		}
	}
	std::sort(cuts.begin(), cuts.end());
	cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
	for (size_t i = 1; i < cuts.size(); ++i) {
		const ExactRat m = simple_between(cuts[i - 1], cuts[i]);
		const Vec3Q end(c1.x + (c2.x - c1.x) * m, c1.y + (c2.y - c1.y) * m, c1.z + (c2.z - c1.z) * m);
		if (segment_enters_solid(c0, end, Y, fb)) return true;
	}
	return false;
}

// Boundaries that cross show up in a pair of triangles, or in an edge or face of one solid that
// enters the other. Without a contact, a shell is inside the other solid or outside as a whole.
// *fb counts the triangle pairs and predicate calls that needed exact arithmetic.
inline bool solids_overlap_interior(const SolidData& A, const SolidData& B, const Vec3Q& q, uint64_t* fb) {
	if (A.bvh.nodes.empty() || B.bvh.nodes.empty()) return false;
	const double at[3] = {q.dx, q.dy, q.dz};
	const Box3d &bbox_a = A.bvh.nodes[0].box, &bbox_b = B.bvh.nodes[0].box;
	double eps = std::numeric_limits<double>::min();  // more than the rounding of any coordinate below
	for (int k = 0; k < 3; ++k) {
		eps += 0x1p-49 * std::fabs(at[k]);
		for (const Box3d* b : {&bbox_a, &bbox_b}) eps += 0x1p-49 * std::max(std::fabs(b->lo[k]), std::fabs(b->hi[k]));
	}
	const auto shifted = [&](const Box3d& b) {  // the box of q - b
		Box3d r;
		for (int k = 0; k < 3; ++k) {
			r.lo[k] = at[k] - b.hi[k];
			r.hi[k] = at[k] - b.lo[k];
		}
		return r;
	};
	if (!bbox_a.overlaps(shifted(bbox_b), eps)) return false;

	ExactInt w = 1;  // makes w * A and w * (q - B) integral
	for (const ExactRat* r : {&q.x, &q.y, &q.z}) w = w / ExactInt::gcd(w, r->den) * r->den;
	const ExactVec3 qw = scaled_E(q, w);
	const auto corner = [&](const I3& p) { return ExactVec3{w * p.x, w * p.y, w * p.z}; };

	std::vector<IdPair> edges_a, edges_b;  // edges that touch the other solid
	std::vector<std::pair<int, int>> near_a, near_b;  // touching triangles, by the one in A or in B
	std::map<IdPair, bool> planes;  // which pairs of parallel faces are in one plane
	std::map<IdPair, bool>::iterator known = planes.end();
	const auto coplanar = [&](const IdPair& f, bool agree) {
		if (known != planes.end() && known->first == f) return known->second;
		known = planes.try_emplace(f, false).first;
		const FlatFace &a = A.faces[f.first], &b = B.faces[f.second];
		const ExactRat at_q = ExactRat(a.normal.x) * q.x + ExactRat(a.normal.y) * q.y + ExactRat(a.normal.z) * q.z;
		known->second = at_q == ExactRat((__int128)a.plane_d + (agree ? -(__int128)b.plane_d : b.plane_d));
		return known->second;
	};
	const auto crosses = [&](int ta, int tb) {  // true if this pair shows an overlap
		// Reflecting B turns its outward normals around. If they then agree in a shared part of
		// one plane, both solids lie on the same side of it. Other contacts in one plane end at
		// edges that also belong to triangles in other planes, so those pairs find them.
		const bool agree = A.tri_normals[ta] == -B.tri_normals[tb], flat = agree || A.tri_normals[ta] == B.tri_normals[tb];
		if (flat && (!coplanar({A.tri_face[ta], B.tri_face[tb]}, agree) || !agree)) return false;
		const int32_t ia[3] = {A.tris[ta].a, A.tris[ta].b, A.tris[ta].c}, ib[3] = {B.tris[tb].a, B.tris[tb].b, B.tris[tb].c};
		Corners da, db;
		for (int k = 0; k < 3; ++k) {
			const I3 &p = A.verts[ia[k]], &r = B.verts[ib[k]];
			da[k] = {double(p.x), double(p.y), double(p.z)};
			db[k] = {at[0] - double(r.x), at[1] - double(r.y), at[2] - double(r.z)};
		}
		if (certainly_apart(da, db, A.tri_normals[ta], B.tri_normals[tb], eps)) return false;
		if (fb) ++*fb;
		ExactVec3 a[3], b[3];
		for (int k = 0; k < 3; ++k) {
			a[k] = corner(A.verts[ia[k]]);
			b[k] = qw - corner(B.verts[ib[k]]);
		}
		if (flat) return exact_coplanar_tris_overlap_pos_area(a[0], a[1], a[2], b[0], b[1], b[2]);
		bool touch = false;
		for (int k = 0; k < 3; ++k) {
			const int m = (k + 1) % 3;
			const int mode_a = exact_seg_pierces_tri_mode(a[k], a[m], b[0], b[1], b[2]);
			const int mode_b = exact_seg_pierces_tri_mode(b[k], b[m], a[0], a[1], a[2]);
			if (mode_a == 2 || mode_b == 2) return true;
			if (mode_a == 1) edges_a.push_back(std::minmax(ia[k], ia[m]));
			if (mode_b == 1) edges_b.push_back(std::minmax(ib[k], ib[m]));
			touch |= mode_a + mode_b > 0;
		}
		if (touch) {
			near_a.emplace_back(ta, tb);
			near_b.emplace_back(tb, ta);
		}
		return false;
	};

	struct Pair {
		int na, nb;
	};
	std::vector<Pair> stack{{0, 0}};
	while (!stack.empty()) {
		const Pair top = stack.back();
		stack.pop_back();
		const BVH::Node &a = A.bvh.nodes[top.na], &b = B.bvh.nodes[top.nb];
		if (!a.box.overlaps(shifted(b.box), eps)) continue;
		if (a.tri >= 0 && b.tri >= 0) {
			if (crosses(a.tri, b.tri)) return true;
			continue;
		}
		double size_a = 0, size_b = 0;
		for (int k = 0; k < 3; ++k) {
			size_a += a.box.hi[k] - a.box.lo[k];
			size_b += b.box.hi[k] - b.box.lo[k];
		}
		if (b.tri >= 0 || (a.tri < 0 && size_a >= size_b)) {
			stack.push_back({a.right, top.nb});
			stack.push_back({a.left, top.nb});
		} else {
			stack.push_back({top.na, b.right});
			stack.push_back({top.na, b.left});
		}
	}

	const auto enters = [&](const SolidData& X, std::vector<IdPair>& edges, std::vector<std::pair<int, int>>& near,
		const SolidData& Y) {
		std::sort(edges.begin(), edges.end());
		edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
		for (const IdPair& e : edges) {
			if (segment_enters_solid(reflect(q, X.verts[e.first]), reflect(q, X.verts[e.second]), Y, fb)) return true;
		}
		std::sort(near.begin(), near.end());
		for (size_t i = 0; i < near.size(); ++i) {
			if (i > 0 && near[i].first == near[i - 1].first) continue;
			if (face_enters_solid(X, near[i].first, q, Y, near, fb)) return true;
		}
		for (const std::vector<int32_t>& shell : X.shell_tris) {
			if (point_in_solid_exact(reflect(q, X.verts[X.tris[shell[0]].a]), Y, fb) > 0) return true;
		}
		return false;
	};
	return enters(A, edges_a, near_a, B) || enters(B, edges_b, near_b, A);
}

}  // namespace mnk_w4
#endif
