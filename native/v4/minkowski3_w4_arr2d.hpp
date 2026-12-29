// Exact planar arrangement of weighted segments, reported as the faces it covers.
#ifndef IXAPTA_MNK3_V4_ARR2D_HPP
#define IXAPTA_MNK3_V4_ARR2D_HPP
#include <utility>

#include "minkowski3_w4_poly2d.hpp"

namespace mnk_w4 {

// The winding number on the left of a -> b is w more than on the right. Cutters have w = 0
// and separate faces even where both sides are covered.
struct RawSeg2D {
	Vec2Q a, b;
	int w = 0;
	bool is_cutter = false;
};
struct Face2DOut {  // simple loops with the face on their left, which may touch at vertices
	std::vector<int> outer;
	std::vector<std::vector<int>> holes;
};
struct Arrangement2DResult {
	std::vector<Vec2Q> verts;  // sorted, each one on a face
	std::vector<Face2DOut> faces;
};

// What the sweep reads of a segment: one cache line. The ends are (u_lo, a_dv) and (u_hi, b_dv).
struct alignas(64) SegHot {
	double u_lo, u_hi, v_lo, v_hi, a_dv, b_dv;
	uint32_t vmask;  // the V-bands that the segment may touch
	int32_t seg;
};
static_assert(sizeof(SegHot) == 64);

// Segments a < b, or a == b for a point that splits the segments through it.
using SegEnds = std::pair<const Vec2Q*, const Vec2Q*>;

// Calls split(i, p) for every point p strictly inside segment i that is an end of another
// segment or a crossing with one.
template <class Fn> inline void sweep_splits(const std::vector<SegEnds>& ends, Fn&& split, uint64_t* fb) {
	std::vector<std::pair<double, int32_t>> order;  // by u_lo
	for (const SegEnds& e : ends) order.emplace_back(e.first->du, int32_t(order.size()));
	std::sort(order.begin(), order.end());
	std::vector<SegHot> hot;
	hot.reserve(ends.size());
	double v_min = std::numeric_limits<double>::infinity(), v_max = -v_min, size = 0;
	for (const std::pair<double, int32_t>& o : order) {
		const Vec2Q &a = *ends[o.second].first, &b = *ends[o.second].second;
		const double au = a.du, av = a.dv, bu = b.du, bv = b.dv;
		hot.push_back({au, bu, std::min(av, bv), std::max(av, bv), av, bv, 0, o.second});
		v_min = std::min(v_min, hot.back().v_lo);
		v_max = std::max(v_max, hot.back().v_hi);
		size = std::max({size, std::fabs(au), std::fabs(av), std::fabs(bu), std::fabs(bv)});
	}
	// Exact coordinates that are equal differ by less than eps as doubles.
	const double eps = 0x1p-49 * size + std::numeric_limits<double>::min();
	const double scale = v_max - v_min > eps ? 32 / (v_max - v_min) : 0;
	const auto band = [&](double v) { return int(std::clamp((v - v_min) * scale, 0.0, 31.0)); };
	for (SegHot& s : hot) s.vmask = ~0u << band(s.v_lo - eps) & ~0u >> (31 - band(s.v_hi + eps));
	// Are both ends of t certainly on the same side of the line through s?
	const auto apart = [](const SegHot& s, const SegHot& t) {
		const int side = orient2d_fp64_only(s.u_lo, s.a_dv, s.u_hi, s.b_dv, t.u_lo, t.a_dv);
		return side != 0 && side == orient2d_fp64_only(s.u_lo, s.a_dv, s.u_hi, s.b_dv, t.u_hi, t.b_dv);
	};
	Vec2Q x;
	for (size_t i = 0; i < hot.size(); ++i) {
		const SegHot& sh_i = hot[i];
		for (size_t j = i + 1; j < hot.size() && hot[j].u_lo <= sh_i.u_hi + eps; ++j) {
			const SegHot& sh_j = hot[j];
			if (!(sh_i.vmask & sh_j.vmask)) continue;
			if (sh_i.v_lo > sh_j.v_hi + eps || sh_j.v_lo > sh_i.v_hi + eps) continue;
			if (apart(sh_i, sh_j) || apart(sh_j, sh_i)) continue;
			const Vec2Q &a = *ends[sh_i.seg].first, &b = *ends[sh_i.seg].second;
			const Vec2Q &c = *ends[sh_j.seg].first, &d = *ends[sh_j.seg].second;
			const int oc = orient2d_fast(a, b, c, fb), od = orient2d_fast(a, b, d, fb);
			if (oc * od > 0) continue;
			const int oa = orient2d_fast(c, d, a, fb), ob = orient2d_fast(c, d, b, fb);
			if (oa * ob > 0) continue;
			if (oa * ob < 0 && oc * od < 0) {
				intersect_2d_exact_fast(a, b, c, d, x, fb);
				split(sh_i.seg, x);
				split(sh_j.seg, x);
				continue;
			}
			if (oa == 0 && c < a && a < d) split(sh_j.seg, a);
			if (ob == 0 && c < b && b < d) split(sh_j.seg, b);
			if (oc == 0 && a < c && c < b) split(sh_i.seg, c);
			if (od == 0 && a < d && d < b) split(sh_i.seg, d);
		}
	}
}

// Representative of i in a union-find forest.
inline int find_root(std::vector<int>& up, int i) {
	while (up[i] != i) i = up[i] = up[up[i]];
	return i;
}

// Elementary edges a < b as twin half-edges 2e: a -> b and 2e + 1: b -> a.
struct PlanarDcel {
	struct Edge {
		int a, b, w = 0;
		bool cutter = false;
	};
	std::vector<Vec2Q> verts;  // sorted, so vertex ids compare like points
	std::vector<Edge> edges;
	std::vector<int> star;  // half-edges by origin, counter-clockwise from straight down
	std::vector<int> first;  // start of each origin in star
	std::vector<int> next;  // along the face on the left

	int origin(int h) const { return h & 1 ? edges[h >> 1].b : edges[h >> 1].a; }

	void build_stars(uint64_t* fb) {
		star.resize(2 * edges.size());
		std::iota(star.begin(), star.end(), 0);
		std::sort(star.begin(), star.end(), [&](int g, int h) {
			const int o = origin(g), p = origin(g ^ 1), q = origin(h ^ 1);
			if (o != origin(h)) return o < origin(h);
			if ((p < o) != (q < o)) return q < o;  // the right half comes first
			return p != q && orient2d_fast(verts[o], verts[p], verts[q], fb) > 0;
		});
		first.assign(verts.size() + 1, 0);
		for (const int h : star) ++first[origin(h) + 1];
		std::partial_sum(first.begin(), first.end(), first.begin());
	}
	// Sets next as if only the edges in keep were there.
	void link(const std::vector<char>& keep) {
		next.assign(star.size(), -1);
		for (size_t v = 0; v < verts.size(); ++v) {
			const int k = first[v + 1] - first[v];
			for (int i = 0, last = -1; i < 2 * k; ++i) {  // the second round closes the cycle
				const int h = star[first[v] + i % k];
				if (keep[h >> 1]) next[h ^ 1] = std::exchange(last, h);
			}
		}
	}
	// The edge directly below vertex p, or -1.
	int edge_below(int p, uint64_t* fb) const {
		const auto side = [&](const Edge& e, int v) { return orient2d_fast(verts[e.a], verts[e.b], verts[v], fb); };
		int best = -1;
		for (int i = 0; i < int(edges.size()) && edges[i].a < p; ++i) {
			const Edge& e = edges[i];
			if (e.b <= p || side(e, p) <= 0) continue;
			// Edges only meet at ends, so the later start tells which one is higher.
			if (best < 0 || side(edges[best], e.a == edges[best].a ? e.b : e.a) > 0) best = i;
		}
		return best;
	}
};

// Splits the segments where they meet, also at cutter_pts, and returns the faces with a
// positive winding number. With merge_non_cutter, faces join across edges without a cutter,
// and vertices inside a straight edge go too unless a cutter or cutter point is there.
// Sorts both inputs and joins equal entries. Throws std::runtime_error if the weighted
// segments do not form closed curves.
inline Arrangement2DResult run_2d_arrangement(std::vector<RawSeg2D>& raw_segs, std::vector<Vec2Q>& cutter_pts,
	bool merge_non_cutter, uint64_t* fb) {
	for (RawSeg2D& s : raw_segs) {
		if (!(s.b < s.a)) continue;
		std::swap(s.a, s.b);
		s.w = -s.w;
	}
	std::sort(raw_segs.begin(), raw_segs.end(), [](const RawSeg2D& s, const RawSeg2D& t) {
		return s.a != t.a ? s.a < t.a : s.b < t.b;
	});
	size_t n = 0;
	for (size_t i = 0; i < raw_segs.size(); ++i) {
		RawSeg2D& s = raw_segs[i];
		if (s.a == s.b) continue;
		if (n > 0 && raw_segs[n - 1].a == s.a && raw_segs[n - 1].b == s.b) {
			raw_segs[n - 1].w += s.w;
			raw_segs[n - 1].is_cutter |= s.is_cutter;
			continue;
		}
		if (n != i) raw_segs[n] = std::move(s);
		++n;
	}
	raw_segs.resize(n);
	std::sort(cutter_pts.begin(), cutter_pts.end());
	cutter_pts.erase(std::unique(cutter_pts.begin(), cutter_pts.end()), cutter_pts.end());
	Arrangement2DResult out;
	if (n == 0) return out;

	// Vertices, and which segments they are on.
	std::vector<SegEnds> ends;
	for (const RawSeg2D& s : raw_segs) ends.emplace_back(&s.a, &s.b);
	for (const Vec2Q& p : cutter_pts) ends.emplace_back(&p, &p);
	std::unordered_map<Vec2Q, int, Vec2QHash> ids;
	std::vector<std::pair<int, int>> on;
	const auto split = [&](int seg, const Vec2Q& p) { on.emplace_back(seg, ids.try_emplace(p, int(ids.size())).first->second); };
	for (size_t i = 0; i < n; ++i) split(int(i), raw_segs[i].a), split(int(i), raw_segs[i].b);
	sweep_splits(ends, split, fb);

	PlanarDcel g;
	using Entry = std::pair<const Vec2Q, int>;
	std::vector<const Entry*> order;
	for (const Entry& e : ids) order.push_back(&e);
	std::sort(order.begin(), order.end(), [](const Entry* x, const Entry* y) { return x->first < y->first; });
	std::vector<int> rank(order.size());
	for (const Entry* e : order) {
		rank[e->second] = int(g.verts.size());
		g.verts.push_back(e->first);
	}
	const int nv = int(g.verts.size());
	std::vector<char> pinned(nv);  // stays on a straight edge
	const auto pin = [&](const Vec2Q& p) {
		const auto it = ids.find(p);
		if (it != ids.end()) pinned[rank[it->second]] = 1;
	};
	for (const Vec2Q& p : cutter_pts) pin(p);
	for (const RawSeg2D& s : raw_segs) {
		if (s.is_cutter) pin(s.a), pin(s.b);
	}

	// Elementary edges, with overlapping ones joined.
	for (std::pair<int, int>& o : on) o.second = rank[o.second];
	std::sort(on.begin(), on.end());
	using Edge = PlanarDcel::Edge;
	std::vector<Edge> parts;
	for (size_t i = 1; i < on.size(); ++i) {
		const RawSeg2D& s = raw_segs[on[i].first];
		if (on[i - 1].first != on[i].first || on[i - 1].second == on[i].second) continue;
		parts.push_back({on[i - 1].second, on[i].second, s.w, s.is_cutter});
	}
	std::sort(parts.begin(), parts.end(), [](const Edge& e, const Edge& f) { return e.a != f.a ? e.a < f.a : e.b < f.b; });
	for (const Edge& e : parts) {
		if (g.edges.empty() || g.edges.back().a != e.a || g.edges.back().b != e.b) g.edges.push_back({e.a, e.b});
		g.edges.back().w += e.w;
		g.edges.back().cutter |= e.cutter;
	}
	const int ne = int(g.edges.size()), nh = 2 * ne;
	g.build_stars(fb);
	std::vector<char> keep(ne, 1);
	g.link(keep);

	// Cycles, then faces as sets of cycles. The first vertex of a component sees the face
	// around it on its left, between its last and first edge.
	std::vector<int> face(nh, -1), up, comp(nv);
	for (int h = 0; h < nh; ++h) {
		if (face[h] >= 0) continue;
		for (int i = h; face[i] < 0; i = g.next[i]) face[i] = int(up.size());
		up.push_back(int(up.size()));
	}
	std::iota(comp.begin(), comp.end(), 0);
	for (const Edge& e : g.edges) {
		const int a = find_root(comp, e.a), b = find_root(comp, e.b);
		comp[std::max(a, b)] = std::min(a, b);
	}
	const auto around = [&](int v) { return find_root(up, face[g.star[g.first[v + 1] - 1]]); };
	for (int v = 1; v < nv; ++v) {
		if (comp[v] != v) continue;
		const int below = g.edge_below(v, fb), inner = around(v);
		up[inner] = below < 0 ? around(0) : find_root(up, face[2 * below]);
	}
	std::vector<std::vector<int>> rim(up.size());
	for (int h = 0; h < nh; ++h) {
		face[h] = find_root(up, face[h]);
		rim[face[h]].push_back(h);
	}

	// Winding numbers, breadth first from the unbounded face.
	std::vector<int> wind(up.size()), todo{around(0)};
	std::vector<char> seen(up.size());
	seen[todo[0]] = 1;
	for (size_t i = 0; i < todo.size(); ++i) {
		const int f = todo[i];
		for (const int h : rim[f]) {
			const int t = face[h ^ 1], w = g.edges[h >> 1].w, there = wind[f] + (h & 1 ? w : -w);
			if (!seen[t]) {
				seen[t] = 1;
				wind[t] = there;
				todo.push_back(t);
			}
			if (wind[t] != there) throw std::runtime_error("weighted segments are not closed");
		}
	}

	// Drop edges that bound no covered face, or that two covered faces merge across.
	for (int e = 0; e < ne; ++e) {
		const int l = face[2 * e], r = face[2 * e + 1];
		if ((wind[l] > 0) != (wind[r] > 0)) continue;
		keep[e] = wind[l] > 0 && (g.edges[e].cutter || !merge_non_cutter);
		if (wind[l] > 0 && !keep[e]) up[find_root(up, l)] = find_root(up, r);
	}
	g.link(keep);
	std::vector<char> straight(nv);
	for (int v = 0; merge_non_cutter && v < nv; ++v) {
		if (pinned[v]) continue;
		std::vector<int> to;
		for (int i = g.first[v]; i < g.first[v + 1]; ++i) {
			if (keep[g.star[i] >> 1]) to.push_back(g.origin(g.star[i] ^ 1));
		}
		straight[v] = to.size() == 2 && orient2d_fast(g.verts[to[0]], g.verts[v], g.verts[to[1]], fb) == 0;
	}

	// Trace the boundary walks that are left and cut them into loops.
	std::vector<int> slot(up.size(), -1), id(nv, -1);
	seen.assign(nh, 0);
	for (int h = 0; h < nh; ++h) {
		if (seen[h] || !keep[h >> 1] || wind[face[h]] <= 0) continue;
		std::vector<int> walk;
		for (int i = h; !seen[i]; i = g.next[i]) {
			seen[i] = 1;
			if (!straight[g.origin(i)]) walk.push_back(g.origin(i));
		}
		int& f = slot[find_root(up, face[h])];
		for (std::vector<int>& loop : decompose_cycle_drop_bridges(walk)) {
			if (f < 0) f = int(out.faces.size()), out.faces.emplace_back();
			for (const int v : loop) id[v] = 0;
			Face2DOut& to = out.faces[f];
			(loop_turn(g.verts, loop, fb) < 0 ? to.holes.emplace_back() : to.outer) = std::move(loop);
		}
	}
	for (int v = 0; v < nv; ++v) {
		if (id[v] < 0) continue;
		id[v] = int(out.verts.size());
		out.verts.push_back(std::move(g.verts[v]));
	}
	for (Face2DOut& f : out.faces) {
		for (int& v : f.outer) v = id[v];
		for (std::vector<int>& hole : f.holes) for (int& v : hole) v = id[v];
	}
	return out;
}

}  // namespace mnk_w4
#endif
