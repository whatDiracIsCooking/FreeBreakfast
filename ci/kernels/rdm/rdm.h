/* The determinant CI's state-averaged 2-RDM: the gather of the one-replacement
 * intermediate D, unpacked over the orbital pairs, and Gamma's assembly from
 * M = sum w D^T D and gamma, forked from cpp-final:src/ci/rdm/ci_rdm.cu; and
 * one vector's 3-RDM and contracted 4-RDMs, and two vectors' transition
 * 3-RDM: the gather of R and L2 (between a bra and a ket), the
 * consume's copy of (tu|vw), fdm2 and the wedge, and their adjoints, of
 * one vector and between two, forked from cpp-final:src/nevpt2/rdm/nevpt2_rdm.cu. rdm.cu
 * defines them, fb_ci.h includes this, and devtools/rust-bindings.py reads
 * it into fb-ci. Plain C: no templates, no vendor types.
 *
 * The layout and the link tables are the sigma's (sigma/sigma.h), but for
 * the pairs: D's column of the pair (p, q) is p n + q, every ordered pair, as
 * Gamma's q and v are not symmetric in a contraction with integrals. */
#pragma once

#include <stdbool.h>
#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

/* fb_ci_space, a restricted space's tables (docs/rasscf.md, "The space"). */
#include "sigma/sigma.h"

#ifdef __cplusplus
extern "C" {
#endif

/// D of rows row_begin to row_begin + rows - 1 of the vector c, on stream,
/// in doubles: for row K, D_K(p n + q) = <c| E_pq |K> = sum s c_J over K's
/// alpha links (its beta string held) and its beta links (its alpha string
/// held), each a+_p a_q |K> = s |J>. d is rows x n^2, column-major at leading
/// dimension rows, and is added to: it is zero on entry for D alone. c is
/// n_alpha n_beta doubles, or m (m + 1) / 2 with symmetric, where a link to a
/// determinant below the triangle reads its mirror, divided by sqrt(2) off
/// the diagonal, and each off-diagonal row is multiplied by sqrt(2), so that
/// a sum over the triangle's rows of D_K D_K^T, or of D_K times the packed
/// c, gives each the weight of itself and its mirror. One thread a row,
/// writing its own row alone. alpha_links holds n_alpha alpha_per words and
/// beta_links n_beta beta_per; every pointer is a device pointer, and d
/// overlaps none of the others.
///
/// With a space (sigma/sigma.h's fb_ci_space), the rows are the space's
/// row_pairs run over (the extended space's rows for Gamma's M, the space's
/// own for gamma), c is over its read space, read_dimension doubles, a link
/// to a determinant the read space does not hold reads zero, and symmetric
/// is refused.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64, an n_alpha or n_beta below 1, a symmetric layout over
/// n_alpha other than n_beta or over a space, a space whose counts are out
/// of their ranges, a negative alpha_per, beta_per, row_begin or rows, rows
/// that end past the vector's, or a null pointer but space; nothing for no
/// rows; otherwise the launch's status. Launch errors only: a fault inside
/// the kernel surfaces at the next synchronization.
fb_launch_status fb_ci_rdm_gather_d(wwr_stream stream, bool symmetric, int32_t n, int32_t n_alpha,
                                    int32_t n_beta, const uint64_t *alpha_links, int32_t alpha_per,
                                    const uint64_t *beta_links, int32_t beta_per,
                                    const fb_ci_space *space, int32_t row_begin, int32_t rows,
                                    const double *c, double *d);

/// Gamma_tuvw = M(tu, wv) - delta_uv gamma_tw into gamma2, n^4 row-major
/// (t, u, v, w), on stream, in doubles: m is n^2 x n^2, column-major, its
/// lower triangle alone read (a syrk's), M(tu, wv) taken across the diagonal
/// where wv > tu; gamma is n x n row-major. One thread an element. Every
/// pointer is a device pointer, and gamma2 overlaps neither of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64 or a null pointer; otherwise the launch's status. Launch
/// errors only.
fb_launch_status fb_ci_rdm_assemble(wwr_stream stream, int32_t n, const double *m,
                                    const double *gamma, double *gamma2);

/// R and L2 of determinants begin to begin + width - 1 between the
/// full-layout vectors bra <I| and ket |J>, on stream, in doubles: for
/// determinant K, R[tu, K] = <K| E_tu |J> and L2[pqrs, K] = <I| E_pq E_rs |K>,
/// over K's alpha links (its beta string held) and its beta links (its alpha
/// string held), and for L2 the intermediate string's links after K's, each
/// a+_p a_q |K> = s |J'>. One pointer for both is one vector's R and L2,
/// operation for operation. r is n^2 x width and l2 n^4 x width, row-major
/// (column K of row tu at tu width + K - begin), both overwritten; with
/// wedge, l2 is the pair wedge's rows (pq) >= (rs) alone, n^2 (n^2 + 1) / 2
/// x width, row (pq, rs) at o(rs) + pq - rs with o(rs) = rs n^2 -
/// rs (rs - 1) / 2, and a term of a pair below it is not taken. bra and
/// ket are n_alpha n_beta doubles each. Both are zeroed, then one launch
/// adds K's alpha links' terms and one its beta links', one thread a link of
/// K's and K, so each column's terms are summed in a fixed order, as one
/// thread a determinant summed them; a link outside its set or the orbitals
/// is skipped. With folded, over one set of n_alpha = n_beta strings for
/// both spins, K is the triangle element (a, b), a >= b, at
/// a (a + 1) / 2 + b, begin and width count triangle elements, and each
/// off-diagonal column is scaled by sqrt(2): for a bra and a ket of one
/// definite swap parity, a sum over the triangle of a product of two such
/// columns is the sum over every determinant. The vectors stay full-layout.
/// alpha_links holds n_alpha alpha_per words and beta_links n_beta beta_per;
/// every pointer is a device pointer, and r and l2 overlap none of the others
/// nor each other.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64, an n_alpha or n_beta below 1, folded over n_alpha other than
/// n_beta, a negative alpha_per, beta_per, begin or width, determinants or
/// triangle elements that end past the vectors', or a null pointer; nothing
/// for no width; otherwise the launch's status. Launch errors only: a fault
/// inside the kernel surfaces at the next synchronization.
fb_launch_status fb_ci_rdm3_gather(wwr_stream stream, bool folded, bool wedge, int32_t n,
                                   int32_t n_alpha, int32_t n_beta, const uint64_t *alpha_links,
                                   int32_t alpha_per, const uint64_t *beta_links, int32_t beta_per,
                                   int32_t begin, int32_t width, const double *bra,
                                   const double *ket, double *r, double *l2);

/// Phi of every determinant of the full-layout vector c, on stream, in
/// doubles: Phi[J, p n + q] = <c| E_pq |J> = sum s c_I over J's alpha links
/// (its beta string held) and then its beta links, each a+_p a_q |J> = s |I>,
/// row-major n_alpha n_beta x n^2, overwritten. With folded, over one set of
/// n_alpha = n_beta strings for both spins, the triangle's rows alone, J the
/// triangle element (a, b), a >= b, at a (a + 1) / 2 + b, unweighted,
/// n_alpha (n_alpha + 1) / 2 x n^2: for c of a definite swap parity sigma, a
/// mirror's row is its own times sigma. The one-hop gathers' rows
/// (fb_ci_rdm3_gather_b's W through Phi~ = Phi consume^T, and
/// fb_ci_rdm3_gather_l2's L2). One warp a determinant, each element's sum in
/// link order; a link outside its set or the orbitals is skipped. With a
/// space (sigma/sigma.h's fb_ci_space; NULL the plain layouts above), J runs
/// over its row space's rows, row_dimension x n^2, each placed by its block,
/// and c is over its read space, an I it does not hold read as zero.
/// alpha_links holds n_alpha alpha_per words and beta_links n_beta beta_per;
/// every pointer is a device pointer, and phi overlaps none of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 16, an n_alpha or n_beta below 1, folded over n_alpha other than
/// n_beta, or over a space, a space whose tables are absent or whose counts
/// are out of range, n_alpha n_beta past INT32_MAX, a negative alpha_per or
/// beta_per, or a null pointer; otherwise the launch's status. Launch errors
/// only: a fault inside the kernel surfaces at the next synchronization.
fb_launch_status fb_ci_rdm3_gather_phi(wwr_stream stream, bool folded, int32_t n, int32_t n_alpha,
                                       int32_t n_beta, const uint64_t *alpha_links,
                                       int32_t alpha_per, const uint64_t *beta_links,
                                       int32_t beta_per, const fb_ci_space *space, const double *c,
                                       double *phi);

/// One set's pair index, on stream: index[string n^2 + p n + q] = s (J + 1)
/// for the string's link a+_p a_q |string> = s |J>, and 0 where it has none,
/// count x n^2 doubles (each exact), overwritten. A string's links replace
/// distinct pairs, so there is at most one; a link outside the set or the
/// orbitals is none. links holds count per words; both pointers are device
/// pointers, apart. One thread an element.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 16, a count below 1, a negative per or a null pointer; otherwise
/// the launch's status. Launch errors only.
fb_launch_status fb_ci_rdm3_pair_index(wwr_stream stream, int32_t n, int32_t count,
                                       const uint64_t *links, int32_t per, double *index);

/// The one-hop B of columns begin to begin + width - 1, on stream, in
/// doubles, width rows row-major, overwritten: with with_w, a column's row is
/// R, W_ca and W_ac, 3 n^2 doubles, and without, R alone, n^2. For column K,
/// R[K, tu] = <K| E_tu |c>, W_ca[K, f, a] = sum_pqx consume[x, a, p, q]
/// <c| E_pq E_xf |K> and W_ac[K, a, f] = sum_pqx consume[x, a, p, q]
/// <c| E_pq E_fx |K> (fb_ci_rdm3_consume_eri's consume), each over K's own
/// links alone: a link a+_p a_q |K> = s |J> adds s c_J to R[K, qp],
/// s phi_tilde[J, p n + a] to W_ca[K, q, a] and s phi_tilde[J, q n + a] to
/// W_ac[K, a, p] for every a, where phi_tilde = Phi consume^T, n_alpha n_beta
/// x n^2 row-major (Phi fb_ci_rdm3_gather_phi's), unread without with_w. c is
/// the full-layout vector, n_alpha n_beta doubles. parity is 0 for the full
/// layout; 1 or -1, the vectors' swap parity sigma, folds: over one set of
/// n_alpha = n_beta strings for both spins, K is the triangle element
/// (a, b), a >= b, at a (a + 1) / 2 + b, begin and width count triangle
/// elements, each off-diagonal row is scaled by sqrt(2), as in
/// fb_ci_rdm3_gather, and phi_tilde holds the triangle's rows alone
/// (fb_ci_rdm3_gather_phi's folded Phi through the consume), a J below the
/// triangle read at its mirror's row times sigma. One warp a column, each
/// element's sum in link order;
/// a link outside its set or the orbitals is skipped. With a space, R alone
/// at parity 0: K runs over its row space's rows, each placed by its block,
/// and c is over its read space, a J it does not hold read as zero.
/// alpha_links holds n_alpha alpha_per words and beta_links n_beta
/// beta_per; every pointer is a device pointer, and b overlaps none of the
/// others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 16, an n_alpha or n_beta below 1, a parity other than -1, 0 or 1,
/// a fold over n_alpha other than n_beta, a space with with_w or a fold, or
/// whose tables are absent or whose counts are out of range, a negative
/// alpha_per, beta_per, begin or width, columns that end past the vector's
/// (the row space's), or a null pointer (phi_tilde's only with with_w);
/// nothing for no width; otherwise the launch's status. Launch errors only.
fb_launch_status fb_ci_rdm3_gather_b(wwr_stream stream, int32_t parity, bool with_w, int32_t n,
                                     int32_t n_alpha, int32_t n_beta, const uint64_t *alpha_links,
                                     int32_t alpha_per, const uint64_t *beta_links,
                                     int32_t beta_per, const fb_ci_space *space, int32_t begin,
                                     int32_t width, const double *c, const double *phi_tilde,
                                     double *b);

/// The one-hop L2 of columns begin to begin + width - 1, on stream, in
/// doubles: with wedge, over the pair wedge's rows alone,
/// L2[K, o(rs) + pq - rs] = <c| E_pq E_rs |K> for pq = p n + q >= rs =
/// r n + s, o(rs) = rs n^2 - rs (rs - 1) / 2 (rs-major), width x
/// n^2 (n^2 + 1) / 2 row-major; without, over every pair,
/// L2[K, pq n^2 + rs], width x n^4 row-major (pq-major); overwritten,
/// from K's alpha link and then its beta link of the
/// pair (r, s), each J reached with sign s adding s phi[J, pq] (phi
/// fb_ci_rdm3_gather_phi's of c, n_alpha n_beta x n^2). alpha_index and
/// beta_index are fb_ci_rdm3_pair_index's over the alpha and the beta set,
/// n_alpha x n^2 and n_beta x n^2; an entry naming no string of its set is
/// none. parity folds as fb_ci_rdm3_gather_b's, each off-diagonal row scaled
/// by sqrt(2), phi the folded Phi read as its phi_tilde is. One thread an
/// element, written once. With a space, at parity 0, K runs over its row
/// space's rows, each placed by its block, and phi is over its read space,
/// a J it does not hold read as zero. Every pointer is a device pointer, and
/// l2 overlaps none of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 16, an n_alpha or n_beta below 1, a parity other than -1, 0 or 1,
/// a fold over n_alpha other than n_beta, a space with a fold, or whose
/// tables are absent or whose counts are out of range, a negative begin or
/// width, columns that end past the vector's (the row space's), or a null
/// pointer; nothing for no width; otherwise the launch's status. Launch
/// errors only.
fb_launch_status fb_ci_rdm3_gather_l2(wwr_stream stream, int32_t parity, bool wedge, int32_t n,
                                      int32_t n_alpha, int32_t n_beta, const double *alpha_index,
                                      const double *beta_index, const fb_ci_space *space,
                                      int32_t begin, int32_t width, const double *phi, double *l2);

/// The n^6 tensor x, row-major and overwritten, of tensor `tensor` (0 to
/// tensors - 1) of the one-hop digest's Out, on stream, in doubles: out is
/// column-major tensors n^2 x n^2 (n^2 + 1) / 2 (Out += B L2^T), a column
/// each pair-wedge row (pq, rs), pq >= rs, at o(rs) + pq - rs with o(rs) =
/// rs n^2 - rs (rs - 1) / 2, rows tensor n^2 + tu. Element (ab, cd, tu) is
/// Out's for ab >= cd, and for ab < cd, by the commutator
/// [E_ab, E_cd] = delta_bc E_ad - delta_da E_cb, Out's (cd, ab, tu) minus
/// delta_da y[cb, tu] plus delta_bc y[ad, tu], y the n^4 tensor of one
/// excitation fewer: dm2 for dm3, an order's fdm2 for its f3. One thread an
/// element. Every pointer is a device pointer, and x overlaps neither of
/// the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 16, tensors other than 1 or 3, a tensor outside them, or a null
/// pointer; otherwise the launch's status. Launch errors only.
fb_launch_status fb_ci_rdm3_rebuild(wwr_stream stream, int32_t n, int32_t tensors, int32_t tensor,
                                    const double *out, const double *y, double *x);

/// dm2, n^4 row-major and overwritten, from the dm3 in tensor 0 of the
/// one-hop digest's Out (fb_ci_rdm3_rebuild's layout) and dm1, n^2, on
/// stream, in doubles, for a ket of electrons electrons: dm2[ab, cd] for
/// ab >= cd is sum_t dm3[ab, cd, tt] / electrons, the sum over t of E_tt
/// being the number operator on the ket, and for ab < cd the commutator's
/// with dm1 as fb_ci_rdm3_rebuild takes it; all zero for no electrons. One
/// thread an element. Every pointer is a device pointer, and dm2 overlaps
/// neither of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 16, negative electrons, tensors other than 1 or 3, or a null
/// pointer; otherwise the launch's status. Launch errors only.
fb_launch_status fb_ci_rdm3_traced_dm2(wwr_stream stream, int32_t n, int32_t electrons,
                                       int32_t tensors, const double *out, const double *dm1,
                                       double *dm2);

/// The consume's copy of (tu|vw), on stream, in doubles: consume[x, a, p, q]
/// = (ax|qp), n^4 row-major, from eri, n^4 row-major (t, u, v, w), chemists'
/// order. One thread an element. Both pointers are device pointers, and
/// consume overlaps eri in nothing.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64 or a null pointer; otherwise the launch's status. Launch
/// errors only.
fb_launch_status fb_ci_rdm3_consume_eri(wwr_stream stream, int32_t n, const double *eri,
                                        double *consume);

/// One order's fdm2, n^4 row-major (i, j, k, l), overwritten, on stream, in
/// doubles, from eri, n^4 row-major chemists' (tu|vw), and the summed dm3, n^6
/// row-major: with ac, fdm2[i, j, k, l] = sum_cef (kc|ef) dm3[i, j, c, l, e, f]
/// (PySCF's 'NEVPTkern_aedf_ecdf' correction); without it,
/// fdm2[i, j, k, l] = sum_abc (lc|ba) dm3[a, b, c, k, j, i]
/// ('NEVPTkern_cedf_aedf''s), which reads one vector's dm3 reversed, its own
/// transpose; with transition, a transition dm3 between two vectors, which is
/// not, as it stands, fdm2[i, j, k, l] = sum_abc (ba|lc) dm3[i, j, k, c, b, a]
/// (ac reads it so either way). One thread an element. Every pointer is a
/// device pointer, and fdm2 overlaps neither of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64 or a null pointer; otherwise the launch's status. Launch
/// errors only.
fb_launch_status fb_ci_rdm3_fdm2(wwr_stream stream, bool ac, bool transition, int32_t n,
                                 const double *eri, const double *dm3, double *fdm2);

/// PySCF's wedge reconstruction of one order's f3, n^6 row-major, in place,
/// on stream, in doubles: for every i > j, f3[j, b, i, c, d, e] =
/// f3[i, c, j, b, d, e], then f3[j, i, i, c, d, e] += fdm2[j, c, d, e] and
/// f3[j, b, i, j, d, e] -= fdm2[i, b, d, e]. One thread a pair (i, j), which
/// writes only the elements whose first index is j and third i, and reads no
/// element another thread writes. Both pointers are device pointers, apart.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64 or a null pointer; otherwise the launch's status. Launch
/// errors only. fb-ci's own build takes these rows through fb_ci_rdm3_rebuild;
/// the prototypes of experimental/rdm3_digests call this.
fb_launch_status fb_ci_rdm3_wedge(wwr_stream stream, int32_t n, const double *fdm2, double *f3);

/// The transpose of PySCF's wedge reconstruction for one order, on stream, in
/// doubles (the reconstruction sets f3[j, b, i, c, d, e] = f3[i, c, j, b, d, e]
/// for i > j, then adds fdm2[j, c, d, e] to f3[j, i, i, c, d, e] and takes
/// fdm2[i, b, d, e] from f3[j, b, i, j, d, e]): from f3_bar, the bar on f3
/// (n^6 row-major), raw_bar, the bar on f3 before the reconstruction (n^6), and fdm2_bar, the bar on that order's fdm2 (n^4), both
/// overwritten. raw_bar[i, c, j, b, d, e] is zero for i < j, f3_bar's element
/// for i = j, and f3_bar[i, c, j, b, d, e] + f3_bar[j, b, i, c, d, e] for
/// i > j; fdm2_bar[i, b, d, e] = sum_{j > i} f3_bar[i, j, j, b, d, e] -
/// sum_{j < i} f3_bar[j, b, i, j, d, e]. One thread an element of each. Every
/// pointer is a device pointer, and raw_bar and fdm2_bar overlap none of the
/// others nor each other.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64 or a null pointer; otherwise the first failing launch's status.
/// Launch errors only.
fb_launch_status fb_ci_rdm3_wedge_adjoint(wwr_stream stream, int32_t n, const double *f3_bar,
                                          double *raw_bar, double *fdm2_bar);

/// The two fdm2s' transpose onto dm3, on stream, in doubles: dm3_total_bar,
/// n^6 row-major and overwritten, is dm3_bar plus, for each order, what its
/// fdm2_bar (n^4) carries back through fb_ci_rdm3_fdm2's contraction of eri
/// (n^4 row-major chemists') with one vector's dm3. One thread an element.
/// Every pointer is a device pointer, and dm3_total_bar overlaps none of the
/// others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64 or a null pointer; otherwise the launch's status. Launch
/// errors only.
fb_launch_status fb_ci_rdm3_fdm2_adjoint(wwr_stream stream, int32_t n, const double *eri,
                                         const double *fdm2_ca_bar, const double *fdm2_ac_bar,
                                         const double *dm3_bar, double *dm3_total_bar);

/// The bar on (tu|vw), eri_bar, n^4 row-major chemists' and overwritten, on
/// stream, in doubles: consume_bar's element for consume[u, t, w, v] (the
/// bar on fb_ci_rdm3_consume_eri's copy, n^4) plus what each order's fdm2_bar
/// (n^4) carries back through fb_ci_rdm3_fdm2 with one vector's summed dm3
/// (n^6). One thread an element. Every pointer is a device pointer, and
/// eri_bar overlaps none of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64 or a null pointer; otherwise the launch's status. Launch
/// errors only.
fb_launch_status fb_ci_rdm3_eri_adjoint(wwr_stream stream, int32_t n, const double *dm3,
                                        const double *fdm2_ca_bar, const double *fdm2_ac_bar,
                                        const double *consume_bar, double *eri_bar);

/// fb_ci_rdm3_gather transposed, on stream, in doubles: from r_bar
/// (n^2 x width) and l2_bar (n^4 x width, or with wedge the pair wedge's
/// rows alone, fb_ci_rdm3_gather's layout), the bars on the R and L2 of
/// determinants begin to begin + width - 1 in the gather's layout, r_bar
/// added into r_y and l2_bar into l2_y, n_alpha n_beta doubles each: for
/// every determinant M, r_y(M) gains the sum over the tile's K of
/// r_bar[tu, K] <K| E_tu |M>, and l2_y(M) of l2_bar[pqrs, K]
/// <M| E_pq E_rs |K>. One vector's bar passes its vector as both targets;
/// between two vectors r_y is the ket's bar and l2_y the bra's. With folded,
/// as fb_ci_rdm3_gather's, the columns are triangle elements and every add of
/// an off-diagonal one is scaled by sqrt(2): the targets gain the gradient of
/// the triangle's sum, which fb_ci_rdm3_mirror turns into the full layout's.
/// One thread a link of a tile determinant K's own and, for L2, the
/// intermediate string's links after it, an alpha launch then a beta one,
/// every add an fp64 atomic, so the sum's order follows the schedule; a link
/// outside its set or the orbitals is skipped. alpha_links holds n_alpha
/// alpha_per words and beta_links n_beta beta_per; every pointer is a device
/// pointer, and r_y and l2_y, the same or apart, overlap none of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64, an n_alpha or n_beta below 1, folded over n_alpha other than
/// n_beta, a negative alpha_per, beta_per, begin or width, determinants or
/// triangle elements that end past the vectors', or a null pointer; nothing
/// for no width; otherwise the first failing launch's status. Launch errors
/// only: a fault inside the kernel surfaces at the next synchronization.
fb_launch_status fb_ci_rdm3_gather_adjoint(wwr_stream stream, bool folded, bool wedge, int32_t n,
                                           int32_t n_alpha, int32_t n_beta,
                                           const uint64_t *alpha_links, int32_t alpha_per,
                                           const uint64_t *beta_links, int32_t beta_per,
                                           int32_t begin, int32_t width, const double *r_bar,
                                           const double *l2_bar, double *r_y, double *l2_y);

/// The full-layout bar of a vector of swap parity sigma = parity over one set
/// of m strings for both spins, on stream, in doubles, from y, m x m
/// row-major, the gradient fb_ci_rdm3_gather_adjoint's folded adds leave, in
/// place: y[a, b] and y[b, a] for a >= b both become
/// (y[a, b] + sigma y[b, a]) / 2, times 1 and sigma, so the diagonal counts
/// once. One thread a triangle element. y is a device pointer.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a parity
/// other than -1 or 1, an m below 1 or a null y; otherwise the launch's
/// status. Launch errors only.
fb_launch_status fb_ci_rdm3_mirror(wwr_stream stream, int32_t parity, int32_t m, double *y);

/// fb_ci_rdm3_gather_phi transposed, on stream, in doubles: from phi_bar,
/// the bar on Phi in its layout (n_alpha n_beta x n^2 row-major, or with
/// folded the triangle's rows), added onto c_bar, n_alpha n_beta doubles in
/// the full layout: each link a+_p a_q |J> = s |I> of row J adds
/// s phi_bar[J, p n + q] onto I's element of c_bar. One thread a link of a row's own,
/// every add an fp64 atomic, so the sum's order follows the schedule; a link
/// outside its set or the orbitals is skipped. Every pointer is a device
/// pointer, and c_bar overlaps none of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for the shapes
/// fb_ci_rdm3_gather_phi refuses or a null pointer; otherwise the launch's
/// status. Launch errors only.
fb_launch_status fb_ci_rdm3_gather_phi_adjoint(wwr_stream stream, bool folded, int32_t n,
                                               int32_t n_alpha, int32_t n_beta,
                                               const uint64_t *alpha_links, int32_t alpha_per,
                                               const uint64_t *beta_links, int32_t beta_per,
                                               const double *phi_bar, double *c_bar);

/// fb_ci_rdm3_gather_b transposed over columns begin to begin + width - 1,
/// on stream, in doubles: from b_bar, the bar on B in its layout (width x
/// 3 n^2 with with_w, width x n^2 without), R's part added onto c_bar
/// (n_alpha n_beta, the full layout) and, with with_w, the W parts onto
/// phi_tilde_bar (Phi~'s layout and rows, a J below the triangle added at
/// its mirror's row times sigma when parity folds), each add times the
/// column's weight. One thread a link of a column's own, every add an fp64
/// atomic, so the sums' order follows the schedule. Nothing is zeroed.
/// Every pointer is a device pointer, and c_bar and phi_tilde_bar overlap
/// none of the others nor each other.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for the shapes
/// and parities fb_ci_rdm3_gather_b refuses or a null pointer
/// (phi_tilde_bar's only with with_w); nothing for no width; otherwise the
/// launch's status. Launch errors only.
fb_launch_status fb_ci_rdm3_gather_b_adjoint(wwr_stream stream, int32_t parity, bool with_w,
                                             int32_t n, int32_t n_alpha, int32_t n_beta,
                                             const uint64_t *alpha_links, int32_t alpha_per,
                                             const uint64_t *beta_links, int32_t beta_per,
                                             int32_t begin, int32_t width, const double *b_bar,
                                             double *c_bar, double *phi_tilde_bar);

/// fb_ci_rdm3_gather_l2 transposed over columns begin to begin + width - 1,
/// on stream, in doubles: from l2_bar, the bar on L2 in its layout (the
/// wedge's rows with wedge, every pair's without), added onto phi_bar
/// (Phi's layout and rows, read as fb_ci_rdm3_gather_l2 reads phi), each
/// add times the column's weight. One thread an element of l2_bar, every
/// add an fp64 atomic, so the sum's order follows the schedule. Nothing is
/// zeroed. Every pointer is a device pointer, and phi_bar overlaps none of
/// the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for the shapes
/// and parities fb_ci_rdm3_gather_l2 refuses or a null pointer; nothing for
/// no width; otherwise the launch's status. Launch errors only.
fb_launch_status fb_ci_rdm3_gather_l2_adjoint(wwr_stream stream, int32_t parity, bool wedge,
                                              int32_t n, int32_t n_alpha, int32_t n_beta,
                                              const double *alpha_index, const double *beta_index,
                                              int32_t begin, int32_t width, const double *l2_bar,
                                              double *phi_bar);

/// fb_ci_rdm3_rebuild transposed, on stream, in doubles: from x_bar, the
/// bar on the n^6 tensor (row-major), the bar on Out's tensor `tensor` (of
/// tensors) into out_bar in fb_ci_rdm3_rebuild's layout, that tensor's rows
/// overwritten and the others' untouched, and on y into y_bar, n^4,
/// overwritten: Out's (pq, rs, tu), pq >= rs, takes x_bar[pq, rs, tu] plus,
/// for pq > rs, x_bar[rs, pq, tu]; y_bar[ij, tu] is minus the sum over a of
/// x_bar[(a j), (i a), tu] where (a j) < (i a), plus the sum over c of
/// x_bar[(i c), (c j), tu] where (i c) < (c j). One thread an element of
/// each, Out's first. Every pointer is a device pointer, and out_bar and
/// y_bar overlap none of the others nor each other.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 16, tensors other than 1 or 3, a tensor outside them, or a null
/// pointer; otherwise the first failing launch's status. Launch errors only.
fb_launch_status fb_ci_rdm3_rebuild_adjoint(wwr_stream stream, int32_t n, int32_t tensors,
                                            int32_t tensor, const double *x_bar, double *out_bar,
                                            double *y_bar);

/// fb_ci_rdm3_traced_dm2 transposed, on stream, in doubles, for a ket of
/// electrons electrons: from dm2_bar, n^4, the trace's bar added onto
/// tensor 0 of out_bar (fb_ci_rdm3_rebuild's layout), Out's (pq, rs, tt)
/// gaining (dm2_bar[pq, rs], plus dm2_bar[rs, pq] for pq > rs) / electrons for
/// every t, and the commutator's onto dm1_bar, n^2, overwritten, as
/// fb_ci_rdm3_rebuild_adjoint's y_bar over one excitation fewer; for no
/// electrons, dm2 being zero, nothing added and dm1_bar zeroed. One thread
/// an element. Every pointer is a device pointer, and out_bar and dm1_bar
/// overlap none of the others nor each other.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 16, negative electrons, tensors other than 1 or 3, or a null
/// pointer; otherwise the first failing launch's status. Launch errors only.
fb_launch_status fb_ci_rdm3_traced_dm2_adjoint(wwr_stream stream, int32_t n, int32_t electrons,
                                               int32_t tensors, const double *dm2_bar,
                                               double *out_bar, double *dm1_bar);

/// The bar dm1_bar (n^2) of dm1[p, q] = <bra| E_pq |ket> carried onto a
/// vector, on stream, in doubles: y += sum_pq dm1_bar[p, q] E_pq v, or with
/// transpose dm1_bar[q, p], v and y full-layout n_alpha n_beta doubles, so v
/// the ket gives the bra's bar and, transposed, v the bra the ket's. One
/// thread a link of every determinant's own, its alpha links then its beta
/// links, each a+_p a_q |J> = s |I> adding s dm1_bar[p, q] v_J onto y_I by an
/// fp64 atomic; a link outside its set or the orbitals is skipped.
/// alpha_links holds n_alpha alpha_per words and beta_links n_beta beta_per;
/// every pointer is a device pointer, and y overlaps none of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64, an n_alpha or n_beta below 1, a negative alpha_per or
/// beta_per, or a null pointer; otherwise the launch's status. Launch errors
/// only: a fault inside the kernel surfaces at the next synchronization.
fb_launch_status fb_ci_rdm3_dm1_adjoint(wwr_stream stream, bool transpose, int32_t n,
                                        int32_t n_alpha, int32_t n_beta,
                                        const uint64_t *alpha_links, int32_t alpha_per,
                                        const uint64_t *beta_links, int32_t beta_per,
                                        const double *dm1_bar, const double *v, double *y);

#ifdef __cplusplus
}
#endif
