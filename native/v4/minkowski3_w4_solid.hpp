// Bounding boxes, a triangle BVH, validated input solids and exact plane coordinates.
#ifndef IXAPTA_MNK3_V4_SOLID_HPP
#define IXAPTA_MNK3_V4_SOLID_HPP
#include <map>
#include <queue>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "minkowski3_w4_core.hpp"

namespace mnk_w4 {

struct Box3d {  // empty until expanded
	static constexpr double INF = std::numeric_limits<double>::infinity();
	double lo[3] = {INF, INF, INF}, hi[3] = {-INF, -INF, -INF};

	void expand(double x, double y, double z) {
		const double p[3] = {x, y, z};
		for (int k = 0; k < 3; ++k) {
			lo[k] = std::min(lo[k], p[k]);
			hi[k] = std::max(hi[k], p[k]);
		}
	}
	void expand(const Box3d& b) {
		for (int k = 0; k < 3; ++k) {
			lo[k] = std::min(lo[k], b.lo[k]);
			hi[k] = std::max(hi[k], b.hi[k]);
		}
	}
	bool overlaps(const Box3d& b, double eps = 0.0) const {
		for (int k = 0; k < 3; ++k) {
			if (lo[k] > b.hi[k] + eps || b.lo[k] > hi[k] + eps) return false;
		}
		return true;
	}
	// Does orig + t * dir with t >= 0 meet the box grown by eps? Rounding never hides a hit.
	bool ray_hit(const double orig[3], const double dir[3], double eps = 1e-7) const {
		if (lo[0] > hi[0]) return false;
		double enter = 0, leave = INF;
		for (int k = 0; k < 3; ++k) {
			const double grow = eps + 0x1p-50 * (std::fabs(lo[k]) + std::fabs(hi[k]) + std::fabs(orig[k]));
			const double a = lo[k] - orig[k] - grow, b = hi[k] - orig[k] + grow;
			if (dir[k] == 0) {
				if (a > 0 || b < 0) return false;
				continue;
			}
			enter = std::max(enter, std::min(a / dir[k], b / dir[k]));
			leave = std::min(leave, std::max(a / dir[k], b / dir[k]));
		}
		return enter * (1 - 0x1p-50) <= leave;
	}
};

// Median-split tree, one box per leaf, root first. Inner nodes have tri = -1.
struct BVH {
	struct Node {
		Box3d box;
		int left = -1, right = -1, tri = -1;
	};
	std::vector<Node> nodes;

	void build_from(std::vector<Box3d> boxes) {
		nodes.clear();
		nodes.reserve(2 * boxes.size());
		std::vector<int> ids(boxes.size());
		std::iota(ids.begin(), ids.end(), 0);
		if (!ids.empty()) build(boxes, ids.data(), ids.data() + ids.size());
	}

	// Both call fn(tri) for every leaf hit. If fn returns true, the query stops and does too.
	template <class Fn> bool query_box(const Box3d& box, Fn&& fn) const {
		return visit([&](const Box3d& b) { return b.overlaps(box); }, fn);
	}
	template <class Fn> bool query_ray(const double orig[3], const double dir[3], Fn&& fn) const {
		return visit([&](const Box3d& b) { return b.ray_hit(orig, dir); }, fn);
	}

private:
	int build(const std::vector<Box3d>& boxes, int* first, int* last) {
		const int id = int(nodes.size());
		Node node;
		for (const int* i = first; i != last; ++i) node.box.expand(boxes[*i]);
		nodes.push_back(node);
		if (last - first == 1) {
			nodes[id].tri = *first;
			return id;
		}
		int axis = 0;
		for (int k = 1; k < 3; ++k) {
			if (node.box.hi[k] - node.box.lo[k] > node.box.hi[axis] - node.box.lo[axis]) axis = k;
		}
		int* const mid = first + (last - first) / 2;
		std::nth_element(first, mid, last, [&](int i, int j) {
			const double x = boxes[i].lo[axis] + boxes[i].hi[axis], y = boxes[j].lo[axis] + boxes[j].hi[axis];
			return x != y ? x < y : i < j;
		});
		const int left = build(boxes, first, mid), right = build(boxes, mid, last);
		nodes[id].left = left;
		nodes[id].right = right;
		return id;
	}
	template <class Hit, class Fn> bool visit(const Hit& hit, Fn& fn) const {
		int stack[64], top = 0;  // the median split keeps the depth below 33
		if (!nodes.empty()) stack[top++] = 0;
		while (top > 0) {
			const Node& node = nodes[stack[--top]];
			if (!hit(node.box)) continue;
			if (node.tri < 0) {
				stack[top++] = node.right;
				stack[top++] = node.left;
			} else if constexpr (std::is_same_v<decltype(fn(0)), bool>) {
				if (fn(node.tri)) return true;
			} else {
				fn(node.tri);
			}
		}
		return false;
	}
};

struct PlaneKey {  // oriented plane a x + b y + c z = d with a primitive normal
	int64_t a, b, c, d;
	bool operator==(const PlaneKey& o) const = default;
	bool operator<(const PlaneKey& o) const {
		return a != o.a ? a < o.a : b != o.b ? b < o.b : c != o.c ? c < o.c : d < o.d;
	}
};
struct PlaneKeyHash {
	size_t operator()(const PlaneKey& k) const {
		return hash_mix(hash_mix(hash_mix(hash_mix(0, uint64_t(k.a)), uint64_t(k.b)), uint64_t(k.c)), uint64_t(k.d));
	}
};

using IdPair = std::pair<int32_t, int32_t>;

// All triangles in one oriented plane, connected or not. Boundary edges keep it on their left.
struct FlatFace {
	I3 normal;
	int64_t plane_d;
	std::vector<int32_t> tri_ids;
	std::vector<IdPair> bnd_edges;
};
struct ConvexEdge {  // n1 is the normal on the left of u -> v, n2 the one on the right
	int32_t u, v;
	I3 d, n1, n2;  // d = v - u
};

// Joins collinear directed segments at vertices where exactly one ends and one starts.
inline void join_collinear(const std::vector<I3>& p, std::vector<IdPair>& segs) {
	struct Joint {
		int in = -1, out = -1, count = 0;
	};
	std::unordered_map<int32_t, Joint> joints;
	for (int i = 0; i < int(segs.size()); ++i) {
		Joint &tail = joints[segs[i].first], &head = joints[segs[i].second];
		tail.out = head.in = i;
		++tail.count;
		++head.count;
	}
	const auto straight = [&](int32_t v) {
		const Joint& j = joints.at(v);
		if (j.count != 2 || j.in < 0 || j.out < 0) return false;
		const I3 a = p[v] - p[segs[j.in].first], b = p[segs[j.out].second] - p[v];
		return cross128(a, b) == I128_3{0, 0, 0} && dot128(a, b) > 0;
	};
	std::vector<IdPair> joined;
	for (const IdPair& s : segs) {
		if (straight(s.first)) continue;
		int32_t end = s.second;
		while (straight(end)) end = segs[joints.at(end).out].second;
		joined.emplace_back(s.first, end);
	}
	segs = std::move(joined);
}

struct SolidData {
	// Bounds that keep cross128 and dot128 exact for edge vectors and for normals.
	static constexpr int64_t COORD_LIMIT = int64_t(1) << 61, NORMAL_LIMIT = int64_t(1) << 62;

	std::vector<I3> verts;  // input coordinates times the scale
	std::vector<Tri> tris;
	std::vector<I3> tri_normals;  // primitive, outward
	std::vector<int32_t> tri_face;
	std::vector<FlatFace> faces;
	std::vector<int32_t> active_verts;  // incident to at least two distinct normals
	std::vector<ConvexEdge> convex_edges;
	// convex_edges as doubles, padded with zeros to a multiple of 4. ee_mag_* are L1 norms.
	std::vector<double> ee_dx, ee_dy, ee_dz, ee_n1x, ee_n1y, ee_n1z, ee_n2x, ee_n2y, ee_n2z;
	std::vector<double> ee_mag_d, ee_mag_n1, ee_mag_n2;
	std::vector<std::vector<int32_t>> shell_tris;  // triangles connected through edges
	BVH bvh;  // over tris

	// Throws std::invalid_argument unless m is a closed, consistently oriented surface with
	// positive volume that fits the exact ranges.
	void init(const ShellMesh& m, int64_t scale) {
		*this = SolidData();
		if (scale <= 0) throw std::invalid_argument("scale must be positive");
		for (const Vec3i& v : m.verts) verts.push_back({scaled(v.x, scale), scaled(v.y, scale), scaled(v.z, scale)});
		tris = m.tris;
		init_faces();
		init_edges();
		init_active_verts();
		init_bvh();
	}

private:
	struct EdgeUse {
		int32_t tri;
		bool forward;  // the triangle runs from the smaller to the larger vertex id
	};

	static int64_t scaled(int64_t x, int64_t scale) {
		int64_t r;
		if (__builtin_mul_overflow(x, scale, &r) || r <= -COORD_LIMIT || r >= COORD_LIMIT) {
			throw std::invalid_argument("scaled coordinate overflows");
		}
		return r;
	}
	static I3 narrow(const I128_3& n) {
		for (const __int128 x : {n.x, n.y, n.z}) {
			if (x <= -NORMAL_LIMIT || x >= NORMAL_LIMIT) throw std::invalid_argument("face normal overflows");
		}
		return {int64_t(n.x), int64_t(n.y), int64_t(n.z)};
	}

	void init_faces() {
		std::unordered_map<PlaneKey, int32_t, PlaneKeyHash> index;
		ExactInt vol6;
		for (int32_t t = 0; t < int32_t(tris.size()); ++t) {
			for (const int32_t i : {tris[t].a, tris[t].b, tris[t].c}) {
				if (i < 0 || size_t(i) >= verts.size()) throw std::invalid_argument("vertex index out of range");
			}
			const I3 a = verts[tris[t].a], b = verts[tris[t].b], c = verts[tris[t].c];
			const I128_3 cr = cross128(b - a, c - a), bc = cross128(b, c);
			if (cr.x == 0 && cr.y == 0 && cr.z == 0) throw std::invalid_argument("degenerate triangle");
			vol6 = vol6 + ExactInt(bc.x) * a.x + ExactInt(bc.y) * a.y + ExactInt(bc.z) * a.z;
			const I3 n = narrow(normalize_prim(cr));
			const __int128 d = dot128(n, a);
			if (d != int64_t(d)) throw std::invalid_argument("plane offset overflows");
			const int32_t f = index.try_emplace(PlaneKey{n.x, n.y, n.z, int64_t(d)}, int32_t(faces.size())).first->second;
			if (f == int32_t(faces.size())) faces.push_back({n, int64_t(d), {}, {}});
			faces[f].tri_ids.push_back(t);
			tri_normals.push_back(n);
			tri_face.push_back(f);
		}
		if (vol6.sgn() <= 0) throw std::invalid_argument("volume is not positive");
	}

	void init_edges() {
		std::map<IdPair, std::vector<EdgeUse>> edges;
		for (int32_t t = 0; t < int32_t(tris.size()); ++t) {
			const int32_t v[4] = {tris[t].a, tris[t].b, tris[t].c, tris[t].a};
			for (int k = 0; k < 3; ++k) edges[std::minmax(v[k], v[k + 1])].push_back({t, v[k] < v[k + 1]});
		}
		std::vector<std::vector<int32_t>> adjacent(tris.size());
		std::map<std::array<I3, 3>, std::vector<IdPair>> convex;  // by direction, n1 and n2
		for (const std::pair<const IdPair, std::vector<EdgeUse>>& edge : edges) {
			const std::vector<EdgeUse>& uses = edge.second;
			if (uses.size() != 2 || uses[0].forward == uses[1].forward) {
				throw std::invalid_argument("edge is not manifold and consistently oriented");
			}
			int32_t u = edge.first.first, v = edge.first.second;
			int32_t left = uses[0].tri, right = uses[1].tri;
			if (!uses[0].forward) std::swap(left, right);
			adjacent[left].push_back(right);
			adjacent[right].push_back(left);
			if (tri_face[left] == tri_face[right]) continue;
			faces[tri_face[left]].bnd_edges.emplace_back(u, v);
			faces[tri_face[right]].bnd_edges.emplace_back(v, u);
			// Convex when the third vertex on the right lies below the plane on the left.
			const int32_t apex = tris[right].a ^ tris[right].b ^ tris[right].c ^ u ^ v;
			if (dot128(tri_normals[left], verts[apex] - verts[u]) >= 0) continue;
			I3 d = verts[v] - verts[u];
			if (d < I3{0, 0, 0}) {  // collinear neighbours must agree on the direction
				d = -d;
				std::swap(u, v);
				std::swap(left, right);
			}
			const I3 dir = narrow(normalize_prim({d.x, d.y, d.z}));
			convex[{dir, tri_normals[left], tri_normals[right]}].emplace_back(u, v);
		}
		for (FlatFace& face : faces) join_collinear(verts, face.bnd_edges);
		for (std::pair<const std::array<I3, 3>, std::vector<IdPair>>& group : convex) {
			join_collinear(verts, group.second);
			for (const IdPair& e : group.second) {
				convex_edges.push_back({e.first, e.second, verts[e.second] - verts[e.first], group.first[1], group.first[2]});
			}
		}
		fill_soa(&ConvexEdge::d, ee_dx, ee_dy, ee_dz, ee_mag_d);
		fill_soa(&ConvexEdge::n1, ee_n1x, ee_n1y, ee_n1z, ee_mag_n1);
		fill_soa(&ConvexEdge::n2, ee_n2x, ee_n2y, ee_n2z, ee_mag_n2);
		init_shells(adjacent);
	}
	void fill_soa(const I3 ConvexEdge::*field, std::vector<double>& x, std::vector<double>& y,
		std::vector<double>& z, std::vector<double>& mag) const {
		for (std::vector<double>* out : {&x, &y, &z, &mag}) out->assign((convex_edges.size() + 3) / 4 * 4, 0.0);
		for (size_t i = 0; i < convex_edges.size(); ++i) {
			const I3& q = convex_edges[i].*field;
			x[i] = double(q.x);
			y[i] = double(q.y);
			z[i] = double(q.z);
			mag[i] = std::fabs(x[i]) + std::fabs(y[i]) + std::fabs(z[i]);
		}
	}
	void init_shells(const std::vector<std::vector<int32_t>>& adjacent) {
		std::vector<bool> seen(tris.size());
		for (int32_t start = 0; start < int32_t(tris.size()); ++start) {
			if (seen[start]) continue;
			std::vector<int32_t> shell;
			std::queue<int32_t> todo;
			seen[start] = true;
			for (todo.push(start); !todo.empty(); todo.pop()) {
				shell.push_back(todo.front());
				for (const int32_t t : adjacent[todo.front()]) {
					if (seen[t]) continue;
					seen[t] = true;
					todo.push(t);
				}
			}
			shell_tris.push_back(std::move(shell));
		}
	}
	void init_active_verts() {
		std::vector<std::set<I3>> normals(verts.size());
		for (size_t t = 0; t < tris.size(); ++t) {
			for (const int32_t v : {tris[t].a, tris[t].b, tris[t].c}) normals[v].insert(tri_normals[t]);
		}
		for (size_t v = 0; v < verts.size(); ++v) {
			if (normals[v].size() >= 2) active_verts.push_back(int32_t(v));
		}
	}
	void init_bvh() {
		std::vector<Box3d> tboxes(tris.size());
		// Integers beyond 2^53 are widened by more than their rounding error.
		const auto wide = [](int64_t x, double e) { return std::fabs(double(x)) < 0x1p53 ? x : double(x) * (1 + e); };
		for (size_t t = 0; t < tris.size(); ++t) {
			for (const int32_t i : {tris[t].a, tris[t].b, tris[t].c}) {
				const I3 p = verts[i];
				for (const double e : {-0x1p-52, 0x1p-52}) tboxes[t].expand(wide(p.x, e), wide(p.y, e), wide(p.z, e));
			}
		}
		bvh.build_from(std::move(tboxes));
	}
};

// The plane n . x = d with 2D axes u and v, ordered to keep the orientation seen from the tip of n.
struct PlaneGroup {
	I128_3 n;  // not zero
	ExactInt d;
	int u = 0, v = 1, w = 2;  // w is the dropped axis
};

template <class P> inline auto coord_of(const P& p, int axis) { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; }
inline const ExactRat& coord_of_q(const Vec3Q& p, int axis) { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; }

// Drops the axis with the largest normal component. Call it after setting n.
inline void init_plane_axes(PlaneGroup& g) {
	g.w = 0;
	for (int k = 1; k < 3; ++k) {
		if (ExactInt::uabs128(coord_of(g.n, k)) > ExactInt::uabs128(coord_of(g.n, g.w))) g.w = k;
	}
	if (coord_of(g.n, g.w) == 0) throw std::invalid_argument("plane normal is zero");
	g.u = (g.w + 1) % 3;
	g.v = (g.w + 2) % 3;
	if (coord_of(g.n, g.w) < 0) std::swap(g.u, g.v);
}
inline Vec2Q project_i3(const PlaneGroup& g, const I3& p) {
	return Vec2Q(ExactRat(coord_of(p, g.u)), ExactRat(coord_of(p, g.v)));
}
inline Vec2Q project_v3q(const PlaneGroup& g, const Vec3Q& p) {
	return Vec2Q(coord_of_q(p, g.u), coord_of_q(p, g.v));
}
inline Vec3Q lift_2d_to_3d(const PlaneGroup& g, const Vec2Q& p) {
	ExactRat c[3];
	c[g.w] = (ExactRat(g.d) - ExactRat(coord_of(g.n, g.u)) * p.u - ExactRat(coord_of(g.n, g.v)) * p.v)
		/ ExactRat(coord_of(g.n, g.w));
	c[g.u] = p.u;
	c[g.v] = p.v;
	return Vec3Q(std::move(c[0]), std::move(c[1]), std::move(c[2]));
}

}  // namespace mnk_w4
#endif
