// The singlets among the symmetric layout's vectors: a vector rewritten from
// its pivot determinants. fb_ci::singlets has the method and builds the
// tables; singlets.cu defines the launch, fb_ci.h includes this, and
// devtools/rust-bindings.py reads it into fb-ci. Plain C: no templates, no
// vendor types.
//
// The tables, one uint64_t a word:
//
//   rows     a triangle element's: its spatial configuration's first pivot in
//            bits 0-31, its spin word's pattern in 32-47, bit 63 set for a
//            parity of -1
//   pivots   a pivot's triangle element in bits 0-31, bit 63 as above; a
//            configuration's are one run
//   patterns a spin word's first entry in bits 0-31 and their count in 32-63
//   entries  a pivot of the configuration's run in bits 0-31, and its
//            integer coefficient, an int32_t, in 32-63
#pragma once

#include <stdint.h>

// wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen).
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Each of the k vectors of x, n_rows doubles side by side in the symmetric
/// layout, rewritten in place from its elements at the pivots, on stream:
/// element i becomes the sum over its pattern's entries of the coefficient
/// times the pivot's element, times the two parities. One thread an element,
/// which reads pivots alone and leaves a pivot as it is, so nothing is atomic
/// and no thread reads what another writes. Every pointer is a device
/// pointer, and x overlaps none of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative
/// count, k vectors past 2^31 - 1 rows, or a null pointer; nothing for no
/// rows; otherwise the launch's status. An index outside its table is
/// skipped. Launch errors only: a fault inside the kernel surfaces at the
/// next synchronization.
fb_launch_status fb_ci_put_back(wwr_stream stream, int32_t n_rows, const uint64_t *rows,
                                int32_t n_pivots, const uint64_t *pivots, int32_t n_patterns,
                                const uint64_t *patterns, int32_t n_entries,
                                const uint64_t *entries, int32_t k, double *x);

#ifdef __cplusplus
}
#endif
