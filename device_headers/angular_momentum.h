/// @file
/// @brief The angular-momentum limit of the Gaussian basis description:
/// @ref free_breakfast::kMaxAngularMomentum.
///
/// Forked from cpp-final:src/basis/angular_momentum.h, its value raised from 3
/// to 4 (below); the module re-export it documents has no counterpart here.
/// fb_basis's MAX_ANGULAR_MOMENTUM is asserted equal to it by a test that reads
/// this file, so the two cannot drift apart.

#pragma once

#include "integral_types.h"

namespace free_breakfast {

/// @brief The largest angular momentum of an orbital shell the workspace's GPU
/// kernels support (g).
///
/// The density-fitting energy's three-center kernels and its screen cover L in
/// [0, @ref kMaxAngularMomentum]; the derivative kernels stop lower, at f
/// (FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM), and refuse a basis past it.
/// Changed from the C++ tree's 3 when the energy reached g. @ref Shell itself
/// imposes no such cap -- the host engines evaluate arbitrary L -- so this is
/// the GPU-kernel limit, not a basis-wide invariant.
inline constexpr int32_t kMaxAngularMomentum = 4;

} // namespace free_breakfast
