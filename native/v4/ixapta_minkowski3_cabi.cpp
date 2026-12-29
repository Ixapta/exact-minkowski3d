#include "ixapta_minkowski3_cabi.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "minkowski3_w4_phase34.hpp"

using namespace mnk_w4;

struct ixapta_mnk3_result {
	std::vector<double> verts;
	std::vector<int32_t> tris;
	uint64_t canonical_hash;
	double total_ms;
};

template <typename T> static ixapta_mnk3_status_t check_header(const T* s) {
	if (!s || s->struct_size != sizeof(T)) return IXAPTA_MNK3_ERR_INVALID_ARGS;
	return s->version == IXAPTA_MNK3_ABI_VERSION ? IXAPTA_MNK3_OK : IXAPTA_MNK3_ERR_BAD_VERSION;
}

// The engine checks the other values.
static ShellMesh load_mesh(const ixapta_mnk3_mesh_in_t& in) {
	if (!in.verts_xyz || !in.tris_abc || in.num_verts == 0 || in.num_tris == 0
		|| std::max(in.num_verts, in.num_tris) > size_t(INT32_MAX / 3)) {
		throw std::invalid_argument("mesh size");
	}
	ShellMesh m;
	m.denom = in.denom;
	for (const int64_t* v = in.verts_xyz; m.verts.size() < in.num_verts; v += 3) m.verts.push_back({v[0], v[1], v[2]});
	for (const int32_t* t = in.tris_abc; m.tris.size() < in.num_tris; t += 3) m.tris.push_back({t[0], t[1], t[2]});
	return m;
}

ixapta_mnk3_status_t ixapta_mnk3_compute(const ixapta_mnk3_mesh_in_t* a, const ixapta_mnk3_mesh_in_t* b,
		const ixapta_mnk3_config_t* config, ixapta_mnk3_result_t** out) {
	if (!out) return IXAPTA_MNK3_ERR_INVALID_ARGS;
	*out = nullptr;
	for (const auto s : {check_header(a), check_header(b), check_header(config)}) {
		if (s != IXAPTA_MNK3_OK) return s;
	}
	if (config->num_threads < 1 || config->num_threads > 64) return IXAPTA_MNK3_ERR_INVALID_ARGS;
	try {
		const OutputMesh res = mnk_w4::compute_minkowski_w4(load_mesh(*a), load_mesh(*b), config->num_threads);
		auto r = std::make_unique<ixapta_mnk3_result>();
		for (const std::array<double, 3>& v : res.verts) r->verts.insert(r->verts.end(), v.begin(), v.end());
		for (const Tri& t : res.tris) r->tris.insert(r->tris.end(), {t.a, t.b, t.c});
		r->canonical_hash = res.canonical_hash;
		r->total_ms = res.stats.t_total_ms;
		*out = r.release();
		return IXAPTA_MNK3_OK;
	} catch (const std::logic_error&) {
		return IXAPTA_MNK3_ERR_INVALID_ARGS;
	} catch (...) {
		return IXAPTA_MNK3_ERR_RUNTIME;
	}
}

ixapta_mnk3_status_t ixapta_mnk3_view(const ixapta_mnk3_result_t* r, ixapta_mnk3_view_t* view) {
	const auto s = r ? check_header(view) : IXAPTA_MNK3_ERR_INVALID_ARGS;
	if (s != IXAPTA_MNK3_OK) return s;
	*view = {sizeof *view, IXAPTA_MNK3_ABI_VERSION, r->verts.size() / 3, r->verts.data(), r->tris.size() / 3, r->tris.data(),
		r->canonical_hash, r->total_ms};
	return IXAPTA_MNK3_OK;
}

void ixapta_mnk3_release(ixapta_mnk3_result_t* r) { delete r; }
uint32_t ixapta_mnk3_abi_version(void) { return IXAPTA_MNK3_ABI_VERSION; }
int32_t ixapta_mnk3_has_avx2(void) {
#ifdef __AVX2__
	return 1;
#endif
	return 0;
}
