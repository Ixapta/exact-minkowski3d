// Exact 3D predicates: points and segments against triangles and solids.
#ifndef IXAPTA_MNK3_V4_PRED3D_HPP
#define IXAPTA_MNK3_V4_PRED3D_HPP
#include <utility>

#include "minkowski3_w4_poly2d.hpp"

namespace mnk_w4 {

struct ExactVec3 {
	ExactInt x, y, z;
	ExactVec3 operator+(const ExactVec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
	ExactVec3 operator-(const ExactVec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
	ExactVec3 operator-() const { return {-x, -y, -z}; }
};

inline ExactInt dotE(const ExactVec3& a, const ExactVec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline ExactVec3 crossE(const ExactVec3& a, const ExactVec3& b) {
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
// Sign of (b - a) x (c - a) . (d - a): positive when a, b, c turn counter-clockwise seen from d.
inline int orient3d_E(const ExactVec3& a, const ExactVec3& b, const ExactVec3& c, const ExactVec3& d) {
	return dotE(crossE(b - a, c - a), d - a).sgn();
}

// Sign of the component of (b - a) x (c - a) along an axis.
inline int turn_E(const ExactVec3& a, const ExactVec3& b, const ExactVec3& c, int axis) {
	const int u = (axis + 1) % 3, v = (axis + 2) % 3;
	const ExactInt au = coord_of(a, u), av = coord_of(a, v);
	return ((coord_of(b, u) - au) * (coord_of(c, v) - av)).cmp((coord_of(b, v) - av) * (coord_of(c, u) - au));
}
inline int nonzero_axis(const ExactVec3& n) { return !n.x.is_zero() ? 0 : !n.y.is_zero() ? 1 : 2; }

// Is there an edge of the triangle t, which turns by the sign s along the axis, with all of
// pts beyond its line? Points on the line count as beyond if touching is set.
template <size_t N> inline bool edge_separates(const std::array<const ExactVec3*, 3>& t, int s,
	const std::array<const ExactVec3*, N>& pts, int axis, bool touching) {
	for (int k = 0; k < 3; ++k) {
		const auto beyond = [&](const ExactVec3* p) { return s * turn_E(*t[k], *t[(k + 1) % 3], *p, axis) < int(touching); };
		if (std::all_of(pts.begin(), pts.end(), beyond)) return true;
	}
	return false;
}

// 0 if the closed segment misses the closed triangle, 2 if they cross at an inner point of
// both, 1 for any other contact. The triangle has an area.
inline int exact_seg_pierces_tri_mode(const ExactVec3& p0, const ExactVec3& p1, const ExactVec3& t0,
	const ExactVec3& t1, const ExactVec3& t2) {
	const ExactVec3 n = crossE(t1 - t0, t2 - t0);
	const int s0 = dotE(n, p0 - t0).sgn(), s1 = dotE(n, p1 - t0).sgn();
	if (s0 * s1 > 0) return 0;
	if (s0 == 0 && s1 == 0) {
		const int axis = nonzero_axis(n), s = coord_of(n, axis).sgn();
		const int a = turn_E(p0, p1, t0, axis), b = turn_E(p0, p1, t1, axis), c = turn_E(p0, p1, t2, axis);
		if (a != 0 && a == b && b == c) return 0;
		return edge_separates<2>({&t0, &t1, &t2}, s, {&p0, &p1}, axis, false) ? 0 : 1;
	}
	const int a = orient3d_E(p0, p1, t0, t1), b = orient3d_E(p0, p1, t1, t2);
	if (a * b < 0) return 0;
	const int c = orient3d_E(p0, p1, t2, t0);
	if (a * c < 0 || b * c < 0) return 0;
	return s0 * s1 * a * b * c != 0 ? 2 : 1;
}

// Do the triangles lie in one plane and share a positive area? Either may turn either way.
inline bool exact_coplanar_tris_overlap_pos_area(const ExactVec3& a0, const ExactVec3& a1, const ExactVec3& a2,
	const ExactVec3& b0, const ExactVec3& b1, const ExactVec3& b2) {
	const ExactVec3 n = crossE(a1 - a0, a2 - a0);
	for (const ExactVec3* p : {&b0, &b1, &b2}) {
		if (!dotE(n, *p - a0).is_zero()) return false;
	}
	const int axis = nonzero_axis(n), sa = coord_of(n, axis).sgn(), sb = turn_E(b0, b1, b2, axis);
	const std::array<const ExactVec3*, 3> a{&a0, &a1, &a2}, b{&b0, &b1, &b2};
	return sa * sb != 0 && !edge_separates(a, sa, b, axis, true) && !edge_separates(b, sb, a, axis, true);
}

// Sign of n . p - d. *fb counts the calls that needed exact arithmetic.
inline int plane_side(const I3& n, int64_t d, const Vec3Q& p, uint64_t* fb) {
	const double x = double(n.x) * p.dx, y = double(n.y) * p.dy, z = double(n.z) * p.dz, w = double(d);
	const double s = x + y + z - w, err = 0x1p-48 * (std::fabs(x) + std::fabs(y) + std::fabs(z) + std::fabs(w));
	if (std::fabs(s) > err + std::numeric_limits<double>::min()) return s > 0 ? 1 : -1;
	if (fb) ++*fb;
	return (ExactRat(n.x) * p.x + ExactRat(n.y) * p.y + ExactRat(n.z) * p.z).cmp(ExactRat(d));
}

// Grows the box to contain p despite its rounding.
inline void expand_around(Box3d& box, const Vec3Q& p) {
	for (const double k : {1 - 0x1p-50, 1 + 0x1p-50}) box.expand(p.dx * k, p.dy * k, p.dz * k);
}

// 1 if p is strictly inside M, 0 on its surface, -1 outside.
// Off the surface, moving p by (0, e, e^2) for a tiny e > 0 changes nothing. The ray from
// there along x meets no edge and no triangle parallel to x, so its crossings can be counted.
inline int point_in_solid_exact(const Vec3Q& p, const SolidData& M, uint64_t* fb) {
	Box3d box;
	expand_around(box, p);
	if (M.bvh.nodes.empty() || !M.bvh.nodes[0].box.overlaps(box)) return -1;
	const std::array<Vec2Q, 3> flat{Vec2Q(p.y, p.z), Vec2Q(p.z, p.x), Vec2Q(p.x, p.y)};  // by dropped axis
	bool inside = false;
	const auto visit = [&](int t) {  // true if p is on triangle t
		const I3& n = M.tri_normals[t];
		const int axis = n.x != 0 ? 0 : n.y != 0 ? 1 : 2, s = coord_of(n, axis) > 0 ? 1 : -1;
		const int side = plane_side(n, M.faces[M.tri_face[t]].plane_d, p, fb);
		if (side != 0 && (axis != 0 || side == s)) return false;  // off the plane, and no crossing ahead
		const int u = (axis + 1) % 3, v = (axis + 2) % 3;
		const I3 c[3] = {M.verts[M.tris[t].a], M.verts[M.tris[t].b], M.verts[M.tris[t].c]};
		bool crossed = true;
		for (int k = 0; k < 3; ++k) {
			const I3 &a = c[k], &b = c[(k + 1) % 3];
			const int64_t du = coord_of(b, u) - coord_of(a, u), dv = coord_of(b, v) - coord_of(a, v);
			const int turn = s * orient2d_fast(Vec2Q(coord_of(a, u), coord_of(a, v)),
				Vec2Q(coord_of(b, u), coord_of(b, v)), flat[axis], fb);
			if (turn < 0) return false;
			// On the line, the move adds du * e^2 - dv * e to the determinant.
			if (turn == 0 && (dv != 0 ? dv > 0 : du < 0) == (s > 0)) crossed = false;
		}
		if (side == 0) return true;
		inside ^= crossed;
		return false;
	};
	const double orig[3] = {p.dx, p.dy, p.dz}, dir[3] = {1, 0, 0};
	if (M.bvh.query_ray(orig, dir, visit)) return 0;
	return inside ? 1 : -1;
}

// p times w, a common multiple of its denominators.
inline ExactVec3 scaled_E(const Vec3Q& p, const ExactInt& w) {
	return {p.x.num * (w / p.x.den), p.y.num * (w / p.y.den), p.z.num * (w / p.z.den)};
}

// Is any point strictly between p0 and p1 strictly inside M?
// If the segment pierces no triangle, it changes between inside, outside and surface only
// where it meets the edge of a triangle, so one point between two such places is enough.
inline bool segment_enters_solid(const Vec3Q& p0, const Vec3Q& p1, const SolidData& M, uint64_t* fb) {
	if (p0 == p1) return false;
	const ExactRat half(ExactInt(1), ExactInt(2));
	const auto mid_inside = [&](const Vec3Q& a, const Vec3Q& b) {
		return point_in_solid_exact(Vec3Q((a.x + b.x) * half, (a.y + b.y) * half, (a.z + b.z) * half), M, fb) > 0;
	};
	if (mid_inside(p0, p1)) return true;

	ExactInt w = 1;
	for (const ExactRat* q : {&p0.x, &p0.y, &p0.z, &p1.x, &p1.y, &p1.z}) w = w / ExactInt::gcd(w, q->den) * q->den;
	const ExactVec3 e0 = scaled_E(p0, w), e1 = scaled_E(p1, w);
	const auto corner = [&](int32_t i) { return ExactVec3{w * M.verts[i].x, w * M.verts[i].y, w * M.verts[i].z}; };
	std::vector<Vec3Q> stops{p0, p1};
	// Adds the place where a linear function with the values f0 at p0 and f1 at p1 is zero.
	const auto stop_at = [&](const ExactInt& f0, const ExactInt& f1) {
		if (f0.sgn() * f1.sgn() >= 0) return;
		const ExactRat k(f0, f0 - f1);
		stops.emplace_back(p0.x + (p1.x - p0.x) * k, p0.y + (p1.y - p0.y) * k, p0.z + (p1.z - p0.z) * k);
	};
	const auto visit = [&](int t) {  // true if the segment pierces triangle t
		const I3& m = M.tri_normals[t];
		const int64_t d = M.faces[M.tri_face[t]].plane_d;
		const int s0 = plane_side(m, d, p0, fb), s1 = plane_side(m, d, p1, fb);
		if (s0 * s1 > 0 || (s0 == 0) != (s1 == 0)) return false;
		const ExactVec3 n{m.x, m.y, m.z}, c[3] = {corner(M.tris[t].a), corner(M.tris[t].b), corner(M.tris[t].c)};
		const int mode = exact_seg_pierces_tri_mode(e0, e1, c[0], c[1], c[2]);
		if (mode != 1) return mode == 2;
		if (s0 != 0) {
			stop_at(dotE(n, e0 - c[0]), dotE(n, e1 - c[0]));
			return false;
		}
		for (int k = 0; k < 3; ++k) {  // in the plane of the triangle
			const ExactVec3 out = crossE(c[(k + 1) % 3] - c[k], n);
			stop_at(dotE(out, e0 - c[k]), dotE(out, e1 - c[k]));
		}
		return false;
	};
	Box3d box;
	expand_around(box, p0);
	expand_around(box, p1);
	if (M.bvh.query_box(box, visit)) return true;
	std::sort(stops.begin(), stops.end());
	for (size_t i = 1; stops.size() > 2 && i < stops.size(); ++i) {
		if (stops[i - 1] != stops[i] && mid_inside(stops[i - 1], stops[i])) return true;
	}
	return false;
}

}  // namespace mnk_w4
#endif
