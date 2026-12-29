// Mesh types, persistent thread pool, integer 3D vectors and filtered exact 2D predicates.
#ifndef IXAPTA_MNK3_V4_CORE_HPP
#define IXAPTA_MNK3_V4_CORE_HPP
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "minkowski3_w4_arith.hpp"

namespace mnk_w4 {

using namespace mnk_exact;

struct Vec3i {
	int64_t x, y, z;
	bool operator==(const Vec3i& o) const { return x == o.x && y == o.y && z == o.z; }
	bool operator<(const Vec3i& o) const { return x != o.x ? x < o.x : y != o.y ? y < o.y : z < o.z; }
};
struct Tri {
	int32_t a, b, c;
};
struct ShellMesh {  // coordinates are verts / denom
	int64_t denom = 1;
	std::vector<Vec3i> verts;
	std::vector<Tri> tris;
};

// Workers sleep between phases. Each parallel_run opens a new generation, whose task
// ids are claimed by the workers and the caller until none are left.
class ThreadPool {
	std::mutex run_mu_, mu_;  // run_mu_ admits one phase at a time, mu_ guards the rest
	std::condition_variable wake_, done_;
	std::vector<std::thread> workers_;
	std::function<void(int)> job_;
	std::exception_ptr error_;
	uint64_t generation_ = 0;
	int next_ = 0, count_ = 0, pending_ = 0;
	bool stop_ = false;

	static bool& in_task() {
		thread_local bool flag = false;
		return flag;
	}
	void drain(std::unique_lock<std::mutex>& lock) {
		while (next_ < count_) {
			const int id = next_++;
			std::exception_ptr error;
			lock.unlock();
			in_task() = true;
			try {
				job_(id);
			} catch (...) {
				error = std::current_exception();
			}
			in_task() = false;
			lock.lock();
			if (error && !error_) error_ = error;
			if (--pending_ == 0) done_.notify_all();
		}
	}
	void work() {
		std::unique_lock<std::mutex> lock(mu_);
		for (uint64_t seen = 0;;) {
			wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
			if (stop_) return;
			seen = generation_;
			drain(lock);
		}
	}
	void shutdown() {
		{
			const std::lock_guard<std::mutex> lock(mu_);
			stop_ = true;
		}
		wake_.notify_all();
		for (std::thread& t : workers_) t.join();
	}

public:
	explicit ThreadPool(int n_threads) {
		try {
			reserve(n_threads);
		} catch (...) {
			shutdown();
			throw;
		}
	}
	ThreadPool(const ThreadPool&) = delete;
	ThreadPool& operator=(const ThreadPool&) = delete;
	~ThreadPool() { shutdown(); }

	int size() {
		const std::lock_guard<std::mutex> lock(mu_);
		return int(workers_.size());
	}
	void reserve(int n_threads) {  // grows only
		const std::lock_guard<std::mutex> lock(mu_);
		while (int(workers_.size()) < n_threads) workers_.emplace_back([this] { work(); });
	}

	// Calls fn(id) once for each id in [0, n_threads), waits for all of them and rethrows
	// the first exception. The calls must not wait for each other; nested runs are serial.
	template <class Fn> void parallel_run(int n_threads, Fn&& fn) {
		if (n_threads <= 1 || in_task()) {
			for (int id = 0; id < std::max(n_threads, 1); ++id) fn(id);
			return;
		}
		const std::lock_guard<std::mutex> phase(run_mu_);
		std::unique_lock<std::mutex> lock(mu_);
		job_ = std::ref(fn);
		error_ = nullptr;
		next_ = 0;
		count_ = pending_ = n_threads;
		++generation_;
		for (int i = std::min(n_threads - 1, int(workers_.size())); i > 0; --i) wake_.notify_one();
		drain(lock);
		done_.wait(lock, [&] { return pending_ == 0; });
		job_ = nullptr;
		if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
	}
};

inline ThreadPool& global_pool(int min_threads) {
	static ThreadPool pool(std::max(min_threads, 8));
	pool.reserve(min_threads);
	return pool;
}

struct Telemetry {
	uint64_t vf_cand = 0, vf_kept = 0, fv_cand = 0, fv_kept = 0, ee_cand = 0, ee_kept = 0;
	uint64_t avx2_culled = 0, planes_count = 0, patches_kept = 0, coplanar_merged_patches = 0;
	uint64_t exact_fallbacks = 0;
	double t_prep_ms = 0, t_conv_ms = 0, t_arr_ms = 0, t_cell_ms = 0, t_tri_ms = 0, t_total_ms = 0;
};
struct OutputMesh {
	std::vector<std::array<double, 3>> verts;
	std::vector<Vec3Q> exact_verts;
	std::vector<Tri> tris;
	uint64_t canonical_hash = 0;
	Telemetry stats;
};

struct I3 {
	int64_t x, y, z;
	I3 operator+(const I3& o) const { return {x + o.x, y + o.y, z + o.z}; }
	I3 operator-(const I3& o) const { return {x - o.x, y - o.y, z - o.z}; }
	I3 operator-() const { return {-x, -y, -z}; }
	bool operator==(const I3& o) const { return x == o.x && y == o.y && z == o.z; }
	bool operator<(const I3& o) const { return x != o.x ? x < o.x : y != o.y ? y < o.y : z < o.z; }
};
struct I128_3 {
	__int128 x, y, z;
	I128_3 operator-() const { return {-x, -y, -z}; }
	bool operator==(const I128_3& o) const { return x == o.x && y == o.y && z == o.z; }
	bool operator<(const I128_3& o) const { return x != o.x ? x < o.x : y != o.y ? y < o.y : z < o.z; }
};

// Exact for components below 2^62 in magnitude.
inline I128_3 cross128(const I3& a, const I3& b) {
	return {(__int128)a.y * b.z - (__int128)a.z * b.y, (__int128)a.z * b.x - (__int128)a.x * b.z,
		(__int128)a.x * b.y - (__int128)a.y * b.x};
}
inline __int128 dot128(const I3& a, const I3& b) {
	return (__int128)a.x * b.x + (__int128)a.y * b.y + (__int128)a.z * b.z;
}
// Exact when every |a_i * b_i| is below 2^125, as for a = cross128 of components below 2^41.
inline __int128 dot128(const I128_3& a, const I3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Divides by the gcd of the components, keeping the direction. Zero stays zero.
inline I128_3 normalize_prim(const I128_3& n) {
	const u128 xy = ExactInt::gcd128(ExactInt::uabs128(n.x), ExactInt::uabs128(n.y));
	const __int128 g = __int128(ExactInt::gcd128(xy, ExactInt::uabs128(n.z)));
	if (g == 0 || g == 1) return n;
	return {n.x / g, n.y / g, n.z / g};
}

// Sign of (b - a) x (c - a), or 0 when rounding could change it. The bound also covers
// arguments that approximate exact coordinates as ExactRat::to_double does.
inline int orient2d_fp64_only(double ax, double ay, double bx, double by, double cx, double cy) {
	constexpr double tiny = std::numeric_limits<double>::min();
	const double l = (bx - ax) * (cy - ay), r = (by - ay) * (cx - ax), det = l - r;
	const double mx = std::fabs(ax) + tiny, my = std::fabs(ay) + tiny;
	const double size = (std::fabs(bx) + mx) * (std::fabs(cy) + my) + (std::fabs(by) + my) * (std::fabs(cx) + mx);
	const double err = 0x1p-49 * size + tiny;
	return (det > err) - (det < -err);
}

// Overflow-checked __int128 steps: each returns false when the result does not fit.
inline bool det2_128(__int128 a, __int128 b, __int128 c, __int128 d, __int128& r) {  // a * b - c * d
	__int128 x, y;
	return !__builtin_mul_overflow(a, b, &x) && !__builtin_mul_overflow(c, d, &y) && !__builtin_sub_overflow(x, y, &r);
}
inline bool diff_128(const ExactRat& a, const ExactRat& b, __int128& n, __int128& d) {  // a - b = n / d
	if (!a.num.is_small() || !a.den.is_small() || !b.num.is_small() || !b.den.is_small()) return false;
	const __int128 ad = a.den.small_val(), bd = b.den.small_val();
	if (ad == bd) {
		n = a.num.small_val() - b.num.small_val();
		d = ad;
		return true;
	}
	return det2_128(a.num.small_val(), bd, b.num.small_val(), ad, n) && !__builtin_mul_overflow(ad, bd, &d);
}
inline std::pair<u128, u128> mul256(u128 a, u128 b) {  // high and low half
	const u128 mask = ~uint64_t(0), a0 = a & mask, a1 = a >> 64, b0 = b & mask, b1 = b >> 64;
	const u128 low = a0 * b0, p = a0 * b1, q = a1 * b0, mid = (low >> 64) + (p & mask) + (q & mask);
	return {a1 * b1 + (p >> 64) + (q >> 64) + (mid >> 64), mid << 64 | (low & mask)};
}

// Sign of (b - a) x (c - a). *fb counts the calls that needed ExactRat arithmetic.
inline int orient2d_fast(const Vec2Q& a, const Vec2Q& b, const Vec2Q& c, uint64_t* fb) {
	if (const int s = orient2d_fp64_only(a.du, a.dv, b.du, b.dv, c.du, c.dv)) return s;
	__int128 bu, bv, cu, cv, dbu, dbv, dcu, dcv, l, r, dl, dr;
	if (diff_128(b.u, a.u, bu, dbu) && diff_128(b.v, a.v, bv, dbv) && diff_128(c.u, a.u, cu, dcu)
		&& diff_128(c.v, a.v, cv, dcv) && !__builtin_mul_overflow(bu, cv, &l) && !__builtin_mul_overflow(bv, cu, &r)
		&& !__builtin_mul_overflow(dbu, dcv, &dl) && !__builtin_mul_overflow(dbv, dcu, &dr)) {
		const int sl = (l > 0) - (l < 0), sr = (r > 0) - (r < 0);  // compare l / dl with r / dr
		if (sl != sr) return sl > sr ? 1 : -1;
		const std::pair<u128, u128> x = mul256(ExactInt::uabs128(l), u128(dr));
		const std::pair<u128, u128> y = mul256(ExactInt::uabs128(r), u128(dl));
		return x == y ? 0 : x > y ? sl : -sl;
	}
	if (fb) ++*fb;
	return cross2d_exact(a, b, c).sgn();
}

// Homogeneous integer point (x / w, y / w) with w > 0.
inline bool homogeneous_128(const Vec2Q& p, I128_3& h) {
	if (!p.u.num.is_small() || !p.u.den.is_small() || !p.v.num.is_small() || !p.v.den.is_small()) return false;
	const __int128 du = p.u.den.small_val(), dv = p.v.den.small_val();
	const __int128 g = du == dv ? du : __int128(ExactInt::gcd128(u128(du), u128(dv)));
	return !__builtin_mul_overflow(p.u.num.small_val(), dv / g, &h.x)
		&& !__builtin_mul_overflow(p.v.num.small_val(), du / g, &h.y) && !__builtin_mul_overflow(du, dv / g, &h.z);
}
inline bool dot_128(const I128_3& a, const I128_3& b, __int128& r) {
	__int128 x, y, z;
	return !__builtin_mul_overflow(a.x, b.x, &x) && !__builtin_mul_overflow(a.y, b.y, &y)
		&& !__builtin_mul_overflow(a.z, b.z, &z) && !__builtin_add_overflow(x, y, &x) && !__builtin_add_overflow(x, z, &r);
}

// Meets segment a1 b1 with the line through a2 and b2. Unless they are parallel, which
// returns false and keeps out, out is the exact point where the two lines cross, and the
// result tells whether it lies on the closed segment. *fb counts as in orient2d_fast.
inline bool intersect_2d_exact_fast(const Vec2Q& a1, const Vec2Q& b1, const Vec2Q& a2, const Vec2Q& b2,
	Vec2Q& out, uint64_t* fb) {
	I128_3 p, q, s, t, line, x;
	__int128 dp, dq;  // signed distances of p and q from the line, up to positive factors
	if (homogeneous_128(a1, p) && homogeneous_128(b1, q) && homogeneous_128(a2, s) && homogeneous_128(b2, t)
		&& det2_128(s.y, t.z, s.z, t.y, line.x) && det2_128(s.z, t.x, s.x, t.z, line.y)
		&& det2_128(s.x, t.y, s.y, t.x, line.z) && dot_128(line, p, dp) && dot_128(line, q, dq)
		&& det2_128(p.x, dq, q.x, dp, x.x) && det2_128(p.y, dq, q.y, dp, x.y) && det2_128(p.z, dq, q.z, dp, x.z)) {
		if (x.z == 0) return false;
		out = Vec2Q(ExactRat(x.x, x.z), ExactRat(x.y, x.z));
		return dp == 0 || dq == 0 || (dp < 0) != (dq < 0);
	}
	if (fb) ++*fb;
	const ExactRat ru = b1.u - a1.u, rv = b1.v - a1.v, su = b2.u - a2.u, sv = b2.v - a2.v;
	const ExactRat den = ru * sv - rv * su;
	if (den.is_zero()) return false;
	const ExactRat k = ((a2.u - a1.u) * sv - (a2.v - a1.v) * su) / den;
	out = Vec2Q(a1.u + ru * k, a1.v + rv * k);
	return k.sgn() >= 0 && k <= ExactRat(1);
}

}  // namespace mnk_w4
#endif
