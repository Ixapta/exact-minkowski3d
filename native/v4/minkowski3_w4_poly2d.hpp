// Exact predicates, interior points and triangulation for 2D polygons.
#ifndef IXAPTA_MNK3_V4_POLY2D_HPP
#define IXAPTA_MNK3_V4_POLY2D_HPP
#include <utility>

#include "minkowski3_w4_solid.hpp"

namespace mnk_w4 {

// A closed polygon as indices into a point array. fb is passed on to orient2d_fast.
using Loop2D = std::vector<int32_t>;

inline int cmp_u(const Vec2Q& a, const Vec2Q& b) { return cmp_filtered(a.u, a.du, b.u, b.du); }
inline int cmp_v(const Vec2Q& a, const Vec2Q& b) { return cmp_filtered(a.v, a.dv, b.v, b.dv); }

// Is p in the closed triangle a b c of either orientation?
inline bool pt_in_tri_2d(const Vec2Q& p, const Vec2Q& a, const Vec2Q& b, const Vec2Q& c, uint64_t* fb = nullptr) {
	const int s = orient2d_fast(a, b, p, fb), t = orient2d_fast(b, c, p, fb);
	if (s * t < 0) return false;
	const int r = orient2d_fast(c, a, p, fb);
	return s * r >= 0 && t * r >= 0;
}

// Is p strictly inside the polygon?
inline bool pt_in_poly_2d_strict(const Vec2Q& p, const std::vector<Vec2Q>& pts, const Loop2D& loop,
	uint64_t* fb = nullptr) {
	bool inside = false;
	for (size_t i = 0, j = loop.size() - 1; i < loop.size(); j = i++) {
		const Vec2Q &a = pts[loop[j]], &b = pts[loop[i]];
		const int va = cmp_v(a, p), vb = cmp_v(b, p);
		if (va == 0 && vb == 0 && cmp_u(a, p) * cmp_u(b, p) <= 0) return false;
		if (vb == 0 && cmp_u(b, p) == 0) return false;
		if ((va <= 0) == (vb <= 0)) continue;
		const int s = orient2d_fast(a, b, p, fb);
		if (s == 0) return false;
		if ((s > 0) == (va < vb)) inside = !inside;
	}
	return inside;
}

// Twice the signed area, positive for counter-clockwise loops.
inline ExactRat poly_area2(const std::vector<Vec2Q>& pts, const Loop2D& loop) {
	ExactRat area;
	for (size_t i = 2; i < loop.size(); ++i) {
		area = area + cross2d_exact(pts[loop[0]], pts[loop[i - 1]], pts[loop[i]]);
	}
	return area;
}

inline size_t max_corner(const std::vector<Vec2Q>& pts, const Loop2D& loop) {
	const auto less = [&](int32_t i, int32_t j) { return pts[i] < pts[j]; };
	return std::max_element(loop.begin(), loop.end(), less) - loop.begin();
}
// 1 for counter-clockwise simple loops, -1 for clockwise ones, 0 for degenerate ones.
inline int loop_turn(const std::vector<Vec2Q>& pts, const Loop2D& loop, uint64_t* fb = nullptr) {
	const size_t n = loop.size();
	if (n < 3) return 0;
	const size_t i = max_corner(pts, loop);
	return orient2d_fast(pts[loop[(i + n - 1) % n]], pts[loop[i]], pts[loop[(i + 1) % n]], fb);
}

// Splits the boundary walk of a planar face at repeated vertices. A bridge is walked once
// in each direction, which leaves a cycle of two vertices, and those are dropped.
inline std::vector<Loop2D> decompose_cycle_drop_bridges(const Loop2D& cycle) {
	std::vector<Loop2D> simple;
	Loop2D path;
	std::unordered_map<int32_t, size_t> at;  // position in path
	const auto cut = [&](size_t from) {
		if (path.size() - from >= 3) simple.emplace_back(path.begin() + from, path.end());
		for (size_t i = from; i < path.size(); ++i) at.erase(path[i]);
		path.resize(from);
	};
	for (const int32_t v : cycle) {
		const auto seen = at.find(v);
		if (seen != at.end()) cut(seen->second);
		at[v] = path.size();
		path.push_back(v);
	}
	cut(0);
	return simple;
}

// A number strictly between lo and hi, with few bits if possible.
inline ExactRat simple_between(const ExactRat& lo, const ExactRat& hi) {
	const double a = lo.to_double(), b = hi.to_double();
	int e = 0;
	std::frexp(b - a, &e);
	e -= 2;  // the grid 2^e is at most half of the gap
	const double k = std::nearbyint(std::ldexp(a / 2 + b / 2, -e));
	if (std::fabs(k) < 0x1p62 && std::abs(e) <= 60) {
		const __int128 n = __int128(k), unit = __int128(1) << std::abs(e);
		ExactRat m = e >= 0 ? ExactRat(n * unit) : ExactRat(ExactInt(n), ExactInt(unit));
		if (lo < m && m < hi) return m;
	}
	return (lo + hi) * ExactRat(ExactInt(1), ExactInt(2));
}

// Finds a point strictly inside outer and outside every hole. Loops may touch at vertices.
// A horizontal line that avoids all vertices enters the face at every odd crossing and
// leaves it at the next one. False if the face has no area.
inline bool find_face_witness_2d(const std::vector<Vec2Q>& pts, const Loop2D& outer,
	const std::vector<Loop2D>& holes, Vec2Q& out) {
	std::vector<const Loop2D*> loops{&outer};
	for (const Loop2D& hole : holes) loops.push_back(&hole);
	Loop2D order;
	for (const Loop2D* loop : loops) order.insert(order.end(), loop->begin(), loop->end());
	std::sort(order.begin(), order.end(), [&](int32_t i, int32_t j) { return cmp_v(pts[i], pts[j]) < 0; });
	size_t top = 0;  // of the tallest band without vertices
	double height = -1, width = -1;
	for (size_t i = 1; i < order.size(); ++i) {
		const Vec2Q &p = pts[order[i - 1]], &q = pts[order[i]];
		if (q.dv - p.dv <= height || cmp_v(p, q) == 0) continue;
		height = q.dv - p.dv;
		top = i;
	}
	if (top == 0) return false;
	const ExactRat y = simple_between(pts[order[top - 1]].v, pts[order[top]].v);
	std::vector<ExactRat> hits;
	for (const Loop2D* loop : loops) {
		for (size_t i = 0, j = loop->size() - 1; i < loop->size(); j = i++) {
			const Vec2Q &p = pts[(*loop)[j]], &q = pts[(*loop)[i]];
			if ((p.v < y) != (q.v < y)) hits.push_back(p.u + (q.u - p.u) * (y - p.v) / (q.v - p.v));
		}
	}
	std::sort(hits.begin(), hits.end());
	size_t best = hits.size();
	for (size_t i = 0; i + 1 < hits.size(); i += 2) {
		const double w = hits[i + 1].to_double() - hits[i].to_double();
		if (w <= width || hits[i] == hits[i + 1]) continue;
		width = w;
		best = i;
	}
	if (best == hits.size()) return false;
	out = Vec2Q(simple_between(hits[best], hits[best + 1]), y);
	return true;
}

// Appends counter-clockwise triangles that cover outer minus the holes and use every
// vertex. The loops must be simple, in either orientation, and may touch at vertices only.
// Throws std::runtime_error when no triangulation is found.
inline void triangulate_face_2d(const std::vector<Vec2Q>& pts, const Loop2D& outer,
	const std::vector<Loop2D>& holes, std::vector<Tri>& tris, uint64_t* fb = nullptr) {
	// Corners in linked rings, with the face on the left.
	Loop2D at;
	std::vector<size_t> prev, next;
	const auto same = [&](size_t i, size_t j) { return at[i] == at[j] || pts[at[i]] == pts[at[j]]; };
	const auto less = [&](size_t i, size_t j) { return pts[at[i]] < pts[at[j]]; };
	const auto turn = [&](size_t i, size_t j, size_t k) { return orient2d_fast(pts[at[i]], pts[at[j]], pts[at[k]], fb); };
	const auto link = [&](size_t i, size_t j) {
		next[i] = j;
		prev[j] = i;
	};
	const auto add = [&](const Loop2D& loop, int wanted) {
		const int s = loop_turn(pts, loop, fb);
		if (s == 0) throw std::runtime_error("degenerate polygon");
		const size_t base = at.size(), n = loop.size();
		at.insert(at.end(), loop.begin(), loop.end());
		if (s != wanted) std::reverse(at.begin() + base, at.end());
		prev.resize(at.size());
		next.resize(at.size());
		for (size_t i = 0; i < n; ++i) link(base + i, base + (i + 1) % n);
	};
	// Does the direction from corner i to x enter the face there?
	const auto opens = [&](size_t i, size_t x) {
		const bool s = turn(prev[i], i, x) > 0, t = turn(i, next[i], x) > 0;
		return turn(prev[i], i, next[i]) > 0 ? s && t : s || t;
	};
	// Does an edge touch the inside of the segment i j?
	const auto blocked = [&](size_t i, size_t j) {
		for (size_t x = 0; x < at.size(); ++x) {
			const size_t y = next[x];
			if (same(x, i) || same(x, j)) continue;
			const int s = turn(i, j, x);
			if (s == 0 && less(i, x) == less(i, j) && less(x, j) == less(i, j)) return true;
			if (same(y, i) || same(y, j)) continue;
			if (s * turn(i, j, y) < 0 && turn(x, y, i) * turn(x, y, j) <= 0) return true;
		}
		return false;
	};

	add(outer, 1);
	for (const Loop2D& hole : holes) add(hole, -1);
	// Where loops touch, relink them so that no edge lies inside the angle of another corner.
	for (size_t i = 0; i < at.size(); ++i) {
		for (size_t k = i + 1; k < at.size(); ++k) {
			if (!same(i, k) || !opens(i, next[k])) continue;
			const size_t j = next[i];
			link(i, next[k]);
			link(k, j);
		}
	}
	// The largest corner of a ring is reflex only in a hole. Bridge it to a larger corner.
	for (size_t i = 0; i < at.size(); ++i) {  // also the corners added here
		if (turn(prev[i], i, next[i]) >= 0) continue;
		size_t k = next[i];
		while (k != i && !less(i, k)) k = next[k];
		if (k != i) continue;
		std::set<std::pair<double, size_t>> near;
		for (k = 0; k < at.size(); ++k) {
			const Vec2Q &p = pts[at[i]], &q = pts[at[k]];
			if (less(i, k)) near.emplace(std::hypot(p.du - q.du, p.dv - q.dv), k);
		}
		size_t j = i;
		for (auto c = near.begin(); j == i && c != near.end(); ++c) {
			k = c->second;
			if (opens(i, k) && opens(k, i) && !blocked(i, k)) j = k;
		}
		if (j == i) throw std::runtime_error("no bridge to a hole");
		const size_t i2 = at.size(), j2 = i2 + 1;
		at.insert(at.end(), {at[i], at[j]});
		prev.resize(at.size());
		next.resize(at.size());
		link(prev[i], i2);
		link(i2, j2);
		link(j2, next[j]);
		link(j, i);
	}

	// Clip ears from each ring. Only corners that are not strictly convex can block one.
	std::vector<char> seen(at.size()), convex(at.size());
	const auto refresh = [&](size_t i) { convex[i] = turn(prev[i], i, next[i]) > 0; };
	const auto is_ear = [&](size_t i) {
		if (!convex[i]) return false;
		const size_t a = prev[i], b = next[i];
		for (size_t k = next[b]; k != a; k = next[k]) {
			if (!convex[k] && !same(k, a) && !same(k, b) && !same(k, i)
				&& pt_in_tri_2d(pts[at[k]], pts[at[a]], pts[at[i]], pts[at[b]], fb)) return false;
		}
		return true;
	};
	for (size_t first = 0; first < at.size(); ++first) {
		size_t left = 0;
		for (size_t k = first; !seen[k]; k = next[k]) {
			seen[k] = 1;
			++left;
			refresh(k);
		}
		for (size_t i = first, tries = 0; left >= 3; i = next[i]) {
			if (tries++ > left) throw std::runtime_error("no ear to clip");
			if (!is_ear(i)) continue;
			tris.push_back({at[prev[i]], at[i], at[next[i]]});
			tries = 0;
			--left;
			link(prev[i], next[i]);
			refresh(prev[i]);
			refresh(next[i]);
			i = prev[i];
		}
	}
}

}  // namespace mnk_w4
#endif
