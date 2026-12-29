// Exact integers (inline below 2^124, heap limbs beyond), reduced rationals and
// 2D/3D points that carry a double approximation of every exact coordinate.
#ifndef IXAPTA_MNK3_V4_ARITH_HPP
#define IXAPTA_MNK3_V4_ARITH_HPP
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mnk_exact {

using u128 = unsigned __int128;
using Limbs = std::vector<uint32_t>;  // base 2^32, least significant first, no leading zeros

inline constexpr __int128 SMALL_ADD_LIMIT = (__int128)1 << 124;
inline constexpr __int128 SMALL_MUL_LIMIT = (__int128)1 << 61;

inline size_t hash_mix(size_t seed, uint64_t x) {
	x += 0x9e3779b97f4a7c15ull + (uint64_t(seed) << 6) + (uint64_t(seed) >> 2);
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
	return size_t(uint64_t(seed) ^ x ^ (x >> 31));
}

struct BigPayload {
	int sign;  // 1 or -1
	Limbs limbs;
};

// Canonical: big_ is set exactly when the magnitude is at least 2^124, and then v_ is 0.
class ExactInt {
	__int128 v_ = 0;
	BigPayload* big_ = nullptr;

	static bool fits_small(__int128 x) { return x > -SMALL_ADD_LIMIT && x < SMALL_ADD_LIMIT; }
	static bool fits_mul(__int128 x) { return x > -SMALL_MUL_LIMIT && x < SMALL_MUL_LIMIT; }
	static void trim(Limbs& a) {
		while (!a.empty() && a.back() == 0) a.pop_back();
	}
	static Limbs to_limbs(u128 x) {
		Limbs r;
		for (; x != 0; x >>= 32) r.push_back(uint32_t(x));
		return r;
	}
	static u128 low128(const Limbs& a) {
		u128 r = 0;
		for (size_t i = std::min<size_t>(a.size(), 4); i-- > 0;) r = r << 32 | a[i];
		return r;
	}
	static int ctz128(u128 x) {
		const uint64_t lo = uint64_t(x);
		return lo != 0 ? __builtin_ctzll(lo) : 64 + __builtin_ctzll(uint64_t(x >> 64));
	}
	// Runs the Euclidean steps on x >= y that their leading 62 bits determine (Lehmer; Knuth
	// 4.5.2 L), in place. False when there are none. Needs at least three limbs in x.
	static bool lehmer_step(Limbs& x, Limbs& y) {
		constexpr int64_t limit = int64_t(1) << 30;
		const size_t n = x.size();
		const int shift = 32 + __builtin_clz(x.back());
		u128 hx = 0, hy = 0;
		for (size_t i = n; i-- > n - 3;) {
			hx = hx << 32 | x[i];
			hy = hy << 32 | (i < y.size() ? y[i] : 0);
		}
		int64_t p = int64_t(hx << shift >> 66), q = int64_t(hy << shift >> 66);
		int64_t a = 1, b = 0, c = 0, d = 1;  // the pair is (a x + b y, c x + d y)
		while (q + c != 0 && q + d != 0) {
			const int64_t k = (p + a) / (q + c);
			if (k != (p + b) / (q + d) || k >= limit) break;
			const int64_t e = a - k * c, f = b - k * d;
			if (std::max(std::abs(e), std::abs(f)) >= limit) break;
			a = std::exchange(c, e);
			b = std::exchange(d, f);
			p = std::exchange(q, p - k * q);
		}
		if (b == 0) return false;
		y.resize(n);
		int64_t s = 0, t = 0;
		for (size_t i = 0; i < n; ++i) {
			const int64_t u = x[i], v = y[i];
			s += a * u + b * v;
			t += c * u + d * v;
			x[i] = uint32_t(s);
			y[i] = uint32_t(t);
			s >>= 32;
			t >>= 32;
		}
		trim(x);
		trim(y);
		return true;
	}
	Limbs magnitude() const { return big_ ? big_->limbs : to_limbs(uabs128(v_)); }

	// a + b_sign * b through limbs
	static ExactInt add_big(const ExactInt& a, const ExactInt& b, int b_sign) {
		const int sa = a.sgn(), sb = b.sgn() * b_sign;
		const Limbs x = a.magnitude(), y = b.magnitude();
		if (sa * sb >= 0) return from_limbs(sa != 0 ? sa : sb, add_abs(x, y));
		const int c = cmp_abs(x, y);
		if (c == 0) return ExactInt();
		return c > 0 ? from_limbs(sa, sub_abs(x, y)) : from_limbs(sb, sub_abs(y, x));
	}

public:
	ExactInt(__int128 x = 0) : v_(x) {
		if (!fits_small(x)) {
			big_ = new BigPayload{x < 0 ? -1 : 1, to_limbs(uabs128(x))};
			v_ = 0;
		}
	}
	ExactInt(const ExactInt& o) : v_(o.v_), big_(o.big_ ? new BigPayload(*o.big_) : nullptr) {}
	ExactInt(ExactInt&& o) noexcept : v_(std::exchange(o.v_, 0)), big_(std::exchange(o.big_, nullptr)) {}
	ExactInt& operator=(const ExactInt& o) {
		if (!big_ && !o.big_) v_ = o.v_;
		else if (this != &o) *this = ExactInt(o);
		return *this;
	}
	ExactInt& operator=(ExactInt&& o) noexcept {
		if (this != &o) {
			delete big_;
			v_ = std::exchange(o.v_, 0);
			big_ = std::exchange(o.big_, nullptr);
		}
		return *this;
	}
	~ExactInt() { delete big_; }

	static u128 uabs128(__int128 x) { return x < 0 ? -u128(x) : u128(x); }

	static ExactInt from_limbs(int sign, Limbs limbs) {
		trim(limbs);
		ExactInt r;
		if (limbs.size() <= 4 && low128(limbs) < u128(SMALL_ADD_LIMIT)) {
			const __int128 x = __int128(low128(limbs));
			r.v_ = sign < 0 ? -x : x;
		} else {
			r.big_ = new BigPayload{sign < 0 ? -1 : 1, std::move(limbs)};
		}
		return r;
	}

	static int cmp_abs(const Limbs& a, const Limbs& b) {
		if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
		for (size_t i = a.size(); i-- > 0;) {
			if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
		}
		return 0;
	}

	static Limbs add_abs(const Limbs& a, const Limbs& b) {
		Limbs r(std::max(a.size(), b.size()) + 1);
		uint64_t carry = 0;
		for (size_t i = 0; i < r.size(); ++i) {
			carry += (i < a.size() ? a[i] : 0ull) + (i < b.size() ? b[i] : 0ull);
			r[i] = uint32_t(carry);
			carry >>= 32;
		}
		trim(r);
		return r;
	}

	// Requires a >= b.
	static Limbs sub_abs(const Limbs& a, const Limbs& b) {
		Limbs r(a.size());
		int64_t borrow = 0;
		for (size_t i = 0; i < a.size(); ++i) {
			const int64_t t = int64_t(a[i]) - (i < b.size() ? int64_t(b[i]) : 0) - borrow;
			r[i] = uint32_t(t);
			borrow = t < 0;
		}
		trim(r);
		return r;
	}

	static Limbs mul_abs(const Limbs& a, const Limbs& b) {
		Limbs r(a.size() + b.size());
		for (size_t i = 0; i < a.size(); ++i) {
			uint64_t carry = 0;
			for (size_t j = 0; j < b.size(); ++j) {
				carry += uint64_t(a[i]) * b[j] + r[i + j];
				r[i + j] = uint32_t(carry);
				carry >>= 32;
			}
			r[i + b.size()] = uint32_t(carry);
		}
		trim(r);
		return r;
	}

	static void shl1(Limbs& a) {
		uint32_t carry = 0;
		for (uint32_t& limb : a) carry = std::exchange(limb, limb << 1 | carry) >> 31;
		if (carry != 0) a.push_back(carry);
	}

	// a = q * b + r with r < b, by schoolbook long division on 32-bit digits.
	static void divmod_abs(Limbs a, Limbs b, Limbs& q, Limbs& r) {
		if (b.empty()) throw std::domain_error("exact division by zero");
		q.clear();
		if (cmp_abs(a, b) < 0) {
			r = std::move(a);
			return;
		}
		if (b.size() == 1) {
			uint64_t rem = 0;
			for (size_t i = a.size(); i-- > 0;) {
				rem = rem << 32 | a[i];
				a[i] = uint32_t(rem / b[0]);
				rem %= b[0];
			}
			trim(a);
			q = std::move(a);
			r = to_limbs(rem);
			return;
		}
		int shift = 0;
		for (; b.back() >> 31 == 0; ++shift) {
			shl1(a);
			shl1(b);
		}
		a.push_back(0);
		const size_t n = b.size();
		q.assign(a.size() - n, 0);
		for (size_t j = q.size(); j-- > 0;) {
			const uint64_t head = uint64_t(a[j + n]) << 32 | a[j + n - 1];
			uint64_t digit = head / b[n - 1], rem = head % b[n - 1];
			while (digit >> 32 != 0 || digit * b[n - 2] > (rem << 32 | a[j + n - 2])) {
				--digit;
				rem += b[n - 1];
				if (rem >> 32 != 0) break;
			}
			uint64_t carry = 0;
			int64_t borrow = 0;
			for (size_t i = 0; i < n; ++i) {
				carry += digit * b[i];
				const int64_t t = int64_t(a[i + j]) - int64_t(uint32_t(carry)) - borrow;
				a[i + j] = uint32_t(t);
				borrow = t < 0;
				carry >>= 32;
			}
			const int64_t top = int64_t(a[j + n]) - int64_t(carry) - borrow;
			a[j + n] = uint32_t(top);
			if (top < 0) {  // digit was one too large
				--digit;
				carry = 0;
				for (size_t i = 0; i < n; ++i) {
					carry += uint64_t(a[i + j]) + b[i];
					a[i + j] = uint32_t(carry);
					carry >>= 32;
				}
				a[j + n] += uint32_t(carry);
			}
			q[j] = uint32_t(digit);
		}
		a.resize(n + 1);
		for (size_t i = 0; i < n; ++i) a[i] = uint32_t((uint64_t(a[i + 1]) << 32 | a[i]) >> shift);
		a.pop_back();
		trim(a);
		trim(q);
		r = std::move(a);
	}

	// Stein's binary algorithm, on 64-bit words as soon as both values fit.
	static u128 gcd128(u128 a, u128 b) {
		if (a == 0) return b;
		if (b == 0) return a;
		const int shift = ctz128(a | b);
		a >>= ctz128(a);
		b >>= ctz128(b);
		while ((a | b) >> 64 != 0) {
			if (a == b) return a << shift;
			if (a < b) std::swap(a, b);
			a -= b;
			a >>= ctz128(a);
		}
		uint64_t x = uint64_t(a), y = uint64_t(b);
		while (x != y) {
			if (x < y) std::swap(x, y);
			x -= y;
			x >>= __builtin_ctzll(x);
		}
		return u128(x) << shift;
	}

	static ExactInt gcd(const ExactInt& a, const ExactInt& b) {
		if (!a.big_ && !b.big_) return ExactInt(__int128(gcd128(uabs128(a.v_), uabs128(b.v_))));
		Limbs x = a.magnitude(), y = b.magnitude(), q, r;
		if (cmp_abs(x, y) < 0) std::swap(x, y);
		while (!y.empty()) {
			if (x.size() <= 4) return from_limbs(1, to_limbs(gcd128(low128(x), low128(y))));
			if (!lehmer_step(x, y)) {
				divmod_abs(std::move(x), y, q, r);
				x = std::exchange(y, std::move(r));
			}
		}
		return from_limbs(1, std::move(x));
	}

	bool is_small() const { return !big_; }
	__int128 small_val() const { return v_; }
	bool is_zero() const { return !big_ && v_ == 0; }
	bool is_one() const { return v_ == 1; }
	int sgn() const { return big_ ? big_->sign : (v_ > 0) - (v_ < 0); }

	ExactInt operator-() const {
		ExactInt r(*this);
		if (r.big_) r.big_->sign = -r.big_->sign;
		else r.v_ = -r.v_;
		return r;
	}
	friend ExactInt operator+(const ExactInt& a, const ExactInt& b) {
		if (!a.big_ && !b.big_) return ExactInt(a.v_ + b.v_);
		return add_big(a, b, 1);
	}
	friend ExactInt operator-(const ExactInt& a, const ExactInt& b) {
		if (!a.big_ && !b.big_) return ExactInt(a.v_ - b.v_);
		return add_big(a, b, -1);
	}
	friend ExactInt operator*(const ExactInt& a, const ExactInt& b) {
		if (!a.big_ && !b.big_) {
			if (fits_mul(a.v_) && fits_mul(b.v_)) return ExactInt(a.v_ * b.v_);
			__int128 r;
			if (!__builtin_mul_overflow(a.v_, b.v_, &r)) return ExactInt(r);
		}
		return from_limbs(a.sgn() * b.sgn(), mul_abs(a.magnitude(), b.magnitude()));
	}
	// Truncates toward zero, like the built-in integers.
	friend ExactInt operator/(const ExactInt& a, const ExactInt& b) {
		if (b.is_zero()) throw std::domain_error("exact division by zero");
		if (!a.big_ && !b.big_) return ExactInt(a.v_ / b.v_);
		Limbs q, r;
		divmod_abs(a.magnitude(), b.magnitude(), q, r);
		return from_limbs(a.sgn() * b.sgn(), std::move(q));
	}

	int cmp(const ExactInt& o) const {
		if (!big_ && !o.big_) return (v_ > o.v_) - (v_ < o.v_);
		if (!o.big_) return big_->sign;
		if (!big_) return -o.big_->sign;
		if (big_->sign != o.big_->sign) return big_->sign;
		return big_->sign * cmp_abs(big_->limbs, o.big_->limbs);
	}
	friend bool operator==(const ExactInt& a, const ExactInt& b) { return a.cmp(b) == 0; }
	friend bool operator!=(const ExactInt& a, const ExactInt& b) { return a.cmp(b) != 0; }
	friend bool operator<(const ExactInt& a, const ExactInt& b) { return a.cmp(b) < 0; }
	friend bool operator<=(const ExactInt& a, const ExactInt& b) { return a.cmp(b) <= 0; }
	friend bool operator>(const ExactInt& a, const ExactInt& b) { return a.cmp(b) > 0; }
	friend bool operator>=(const ExactInt& a, const ExactInt& b) { return a.cmp(b) >= 0; }

	size_t hash() const {
		if (!big_) return hash_mix(hash_mix(0, uint64_t(v_)), uint64_t(u128(v_) >> 64));
		size_t h = size_t(big_->sign);
		for (const uint32_t limb : big_->limbs) h = hash_mix(h, limb);
		return h;
	}

	// The value is the correctly rounded result times 2^exponent.
	double scaled_double(int& exponent) const {
		exponent = 0;
		if (!big_) return v_ == int64_t(v_) ? double(int64_t(v_)) : double(v_);
		const Limbs& a = big_->limbs;
		const size_t skip = a.size() - 4;
		u128 top = 0;
		for (size_t i = a.size(); i-- > skip;) top = top << 32 | a[i];
		for (size_t i = 0; i < skip; ++i) top |= u128(a[i] != 0);  // sticky bit
		exponent = int(32 * skip);
		return big_->sign * double(top);
	}
	double to_double() const {
		int exponent;
		const double m = scaled_double(exponent);
		return std::ldexp(m, exponent);
	}
};
static_assert(sizeof(ExactInt) == 32);

// Reduced fraction with den > 0, so equal values have equal parts.
struct ExactRat {
	ExactInt num, den = 1;

	ExactRat(__int128 n = 0) : num(n) {}
	ExactRat(ExactInt n) : num(std::move(n)) {}
	ExactRat(ExactInt n, ExactInt d) : num(std::move(n)), den(std::move(d)) { normalize(); }

	int sgn() const { return num.sgn(); }
	bool is_zero() const { return num.is_zero(); }
	// Three roundings: relative error below 2^-51 unless the result underflows.
	double to_double() const {
		int en, ed;
		const double n = num.scaled_double(en);
		if (den.is_one()) return std::ldexp(n, en);
		const double d = den.scaled_double(ed);
		return en == ed ? n / d : std::ldexp(n / d, en - ed);
	}

	ExactRat operator-() const {
		ExactRat r(*this);
		r.num = -r.num;
		return r;
	}
	friend ExactRat operator+(const ExactRat& a, const ExactRat& b) {
		if (a.den == b.den) return ExactRat(a.num + b.num, a.den);
		return ExactRat(a.num * b.den + b.num * a.den, a.den * b.den);
	}
	friend ExactRat operator-(const ExactRat& a, const ExactRat& b) {
		if (a.den == b.den) return ExactRat(a.num - b.num, a.den);
		return ExactRat(a.num * b.den - b.num * a.den, a.den * b.den);
	}
	friend ExactRat operator*(const ExactRat& a, const ExactRat& b) {
		return ExactRat(a.num * b.num, a.den * b.den);
	}
	friend ExactRat operator/(const ExactRat& a, const ExactRat& b) {
		return ExactRat(a.num * b.den, a.den * b.num);
	}

	int cmp(const ExactRat& o) const {
		if (den == o.den) return num.cmp(o.num);
		if (sgn() != o.sgn()) return sgn() < o.sgn() ? -1 : 1;
		return (num * o.den).cmp(o.num * den);
	}
	friend bool operator==(const ExactRat& a, const ExactRat& b) { return a.num == b.num && a.den == b.den; }
	friend bool operator!=(const ExactRat& a, const ExactRat& b) { return !(a == b); }
	friend bool operator<(const ExactRat& a, const ExactRat& b) { return a.cmp(b) < 0; }
	friend bool operator<=(const ExactRat& a, const ExactRat& b) { return a.cmp(b) <= 0; }
	friend bool operator>(const ExactRat& a, const ExactRat& b) { return a.cmp(b) > 0; }
	friend bool operator>=(const ExactRat& a, const ExactRat& b) { return a.cmp(b) >= 0; }

	size_t hash() const { return hash_mix(num.hash(), den.hash()); }

private:
	void normalize() {
		if (den.is_one()) return;
		if (den.is_zero()) throw std::domain_error("exact rational with zero denominator");
		if (num.is_zero()) {
			den = 1;
			return;
		}
		if (den.sgn() < 0) {
			num = -num;
			den = -den;
		}
		const ExactInt g = ExactInt::gcd(num, den);
		if (!g.is_one()) {
			num = num / g;
			den = den / g;
		}
	}
};

// Three-way comparison that settles clearly separated values on their approximations.
inline int cmp_filtered(const ExactRat& a, double da, const ExactRat& b, double db) {
	const double err = 0x1p-50 * (std::fabs(da) + std::fabs(db)) + std::numeric_limits<double>::min();
	if (da - db > err) return 1;
	if (db - da > err) return -1;
	return a.cmp(b);
}

// The cached doubles are a function of the exact value: different doubles, different points.
struct Vec2Q {
	ExactRat u, v;
	double du = 0, dv = 0;

	Vec2Q() = default;
	Vec2Q(ExactRat u_, ExactRat v_) : u(std::move(u_)), v(std::move(v_)), du(u.to_double()), dv(v.to_double()) {}

	friend bool operator==(const Vec2Q& a, const Vec2Q& b) {
		return a.du == b.du && a.dv == b.dv && a.u == b.u && a.v == b.v;
	}
	friend bool operator!=(const Vec2Q& a, const Vec2Q& b) { return !(a == b); }
	friend bool operator<(const Vec2Q& a, const Vec2Q& b) {
		const int c = cmp_filtered(a.u, a.du, b.u, b.du);
		return c != 0 ? c < 0 : cmp_filtered(a.v, a.dv, b.v, b.dv) < 0;
	}
};
struct Vec2QHash {
	size_t operator()(const Vec2Q& p) const { return hash_mix(p.u.hash(), p.v.hash()); }
};

struct Vec3Q {
	ExactRat x, y, z;
	double dx = 0, dy = 0, dz = 0;

	Vec3Q() = default;
	Vec3Q(ExactRat x_, ExactRat y_, ExactRat z_)
		: x(std::move(x_)), y(std::move(y_)), z(std::move(z_)),
		  dx(x.to_double()), dy(y.to_double()), dz(z.to_double()) {}

	friend bool operator==(const Vec3Q& a, const Vec3Q& b) {
		return a.dx == b.dx && a.dy == b.dy && a.dz == b.dz && a.x == b.x && a.y == b.y && a.z == b.z;
	}
	friend bool operator!=(const Vec3Q& a, const Vec3Q& b) { return !(a == b); }
	friend bool operator<(const Vec3Q& a, const Vec3Q& b) {
		int c = cmp_filtered(a.x, a.dx, b.x, b.dx);
		if (c == 0) c = cmp_filtered(a.y, a.dy, b.y, b.dy);
		return c != 0 ? c < 0 : cmp_filtered(a.z, a.dz, b.z, b.dz) < 0;
	}
};
struct Vec3QHash {
	size_t operator()(const Vec3Q& p) const { return hash_mix(hash_mix(p.x.hash(), p.y.hash()), p.z.hash()); }
};

// (b - a) x (c - a): positive when a, b, c turn counter-clockwise.
inline ExactRat cross2d_exact(const Vec2Q& a, const Vec2Q& b, const Vec2Q& c) {
	return (b.u - a.u) * (c.v - a.v) - (b.v - a.v) * (c.u - a.u);
}

}  // namespace mnk_exact
#endif
