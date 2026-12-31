# libfb_ci_kernels.so: the determinant CI's launch wrappers, forked from
# cpp-final:src/ci (the sigma's gathers, the diagonal, the 1-RDM's unpacking
# and the symmetric layout's pack and unpack; the solver's S^2 and penalized
# diagonal; the 2-RDM's gather of D and assembly), and from
# cpp-final:src/nevpt2/rdm (the 3-RDM's gather of R and L2, the consume's
# (tu|vw), fdm2 and the wedge, in rdm/rdm.cu), with PC-NEVPT2's Srsi
# reverse walk's finish and terms (srsi/srsi.cu, from
# experimental/srsi_reverse), one shared object, each unit
# its own module, which fb-ci (../gpu) links (docs/gpu_layer.md, "Build").
# Built from these forked sources and device_headers alone: nothing of the C++
# tree is compiled or included. What every kernel library shares is
# ../../CMakeLists.txt's fb_add_kernel_library.
fb_add_kernel_library(ci rdm/rdm.cu sigma/sigma.cu
  singlets/singlets.cu solver/solver.cu srsi/srsi.cu)
