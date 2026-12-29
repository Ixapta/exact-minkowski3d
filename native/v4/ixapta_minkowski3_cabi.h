/* Exact Minkowski sums. Set struct_size and version in every struct. */
#ifndef IXAPTA_MNK3_CABI_H
#define IXAPTA_MNK3_CABI_H
#include <stddef.h>
#include <stdint.h>

#define IXAPTA_MNK3_ABI_VERSION 1u
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
	IXAPTA_MNK3_OK, IXAPTA_MNK3_ERR_INVALID_ARGS, IXAPTA_MNK3_ERR_BAD_VERSION, IXAPTA_MNK3_ERR_RUNTIME
} ixapta_mnk3_status_t;

typedef struct { /* closed, outward-oriented, scaled by denom */
	uint32_t struct_size, version;
	int64_t denom;
	size_t num_verts;
	const int64_t* verts_xyz;
	size_t num_tris;
	const int32_t* tris_abc;
} ixapta_mnk3_mesh_in_t;

typedef struct {
	uint32_t struct_size, version;
	int32_t num_threads; /* 1 to 64 */
} ixapta_mnk3_config_t;

typedef struct { /* pointers live until ixapta_mnk3_release */
	uint32_t struct_size, version;
	size_t num_verts;
	const double* verts_xyz;
	size_t num_tris;
	const int32_t* tris_abc;
	uint64_t canonical_hash;
	double total_ms;
} ixapta_mnk3_view_t;

typedef struct ixapta_mnk3_result ixapta_mnk3_result_t;

ixapta_mnk3_status_t ixapta_mnk3_compute(const ixapta_mnk3_mesh_in_t* a, const ixapta_mnk3_mesh_in_t* b,
	const ixapta_mnk3_config_t* config, ixapta_mnk3_result_t** out);
ixapta_mnk3_status_t ixapta_mnk3_view(const ixapta_mnk3_result_t* result, ixapta_mnk3_view_t* view);
void ixapta_mnk3_release(ixapta_mnk3_result_t* result);
uint32_t ixapta_mnk3_abi_version(void);
int32_t ixapta_mnk3_has_avx2(void);

#ifdef __cplusplus
}
#endif
#endif
