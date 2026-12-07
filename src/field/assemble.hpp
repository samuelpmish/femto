// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Deterministic assembly of element matrices into a CSR matrix, shared by the
// cpu (assemble.cpp) and gpu (assemble.cu) drivers.  The work is split by CSR
// row: one worker owns a row, and walks its test dof's (element, local node)
// list from Domain::get() in element order, adding row I of each element
// matrix into it.  No two workers write the same row, so there are no atomics,
// and every nonzero is summed in the same order on every run (and on both
// devices).

#include "femto/integrate.hpp"
#include "misc/macros.hpp"

namespace femto {

namespace impl {

// position of `col` in the sorted col_ind[begin, end), or -1
HOSTDEV inline int find_column(const int * col_ind, int begin, int end, int col) {
  int lo = begin;
  int hi = end;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (col_ind[mid] < col) { lo = mid + 1; } else { hi = mid; }
  }
  return (lo < end && col_ind[lo] == col) ? lo : -1;
}

// K(e, ci * NCu + cj, I * NNu + J), see ElementMatrices.  CSR row `row` is
// test node row / NCt, component row % NCt; `values` and `cols` point at its
// n entries (in place, or a staged copy).  The (J, cj) entries of an element
// row are split across `stride` workers starting at `first`; within one
// element they land in distinct columns, so only consecutive elements need
// ordering (the __syncwarp below, over the workers in `mask`)
template < memory::space mem >
HOSTDEV void assemble_row(uint32_t row, uint32_t first, uint32_t stride, uint32_t mask,
                          double * values,
                          const int * cols,
                          int n,
                          nd::view<const double, 3, mem> K,
                          nd::view<const uint32_t, 2, mem> trial_ids,
                          nd::view<const uint32_t, 1, mem> lut_offsets,
                          nd::view<const uint32_t, 1, mem> lut_ids,
                          uint32_t test_components,
                          uint32_t trial_components) {
  const uint32_t NNu = trial_ids.shape[1];
  const uint32_t NNt = K.shape[2] / NNu;
  const uint32_t NCu = trial_components;
  const uint32_t node = row / test_components;
  const uint32_t ci = row % test_components;

  for (uint32_t k = lut_offsets[node]; k < lut_offsets[node + 1]; k++) {
    uint32_t e = lut_ids[k] / NNt;
    uint32_t I = lut_ids[k] % NNt;
    for (uint32_t idx = first; idx < NNu * NCu; idx += stride) {
      uint32_t J = idx % NNu;
      uint32_t cj = idx / NNu;
      int pos = find_column(cols, 0, n, int(trial_ids(e, J) * NCu + cj));
      if (pos >= 0) { values[pos] += K(e, ci * NCu + cj, I * NNu + J); }
    }
#ifdef __CUDA_ARCH__
    __syncwarp(mask);
#endif
  }
}

// zeroes A (allocating its pattern if needed), then calls
// run(num_rows, K_geom, trial_ids_geom, lut) once per geometry, in the order
// element_matrices() concatenated them
template < memory::space mem, typename callable >
void assemble_by_geometry(sparse_matrix<mem> & A, const ElementMatrices<mem> & em, const Domain<mem> & domain, const callable & run) {

  if (A.nnz == 0) {
    A = blank_sparse_matrix(em.test_space, em.trial_space, domain);
  } else {
    zero(A.values);
  }

  uint32_t gdim = domain.geometry_dimension;
  uint32_t eoffset = 0;
  foreach_geometry([&](auto geom) {
    uint32_t ne = domain.active_elements[geom].size();
    if (gdim == dimension(geom) && ne > 0) {
      const typename Domain<mem>::AssemblyLUT & lut = domain.get(geom, em.test_space.family, em.test_space.degree);
      nd::view<const double, 3, mem> K_geom(&em.K(eoffset, 0, 0), {ne, em.K.shape[1], em.K.shape[2]});
      nd::view<const uint32_t, 2, mem> trial_ids_geom(&em.trial_ids(eoffset, 0), {ne, em.trial_ids.shape[1]});
      run(uint32_t(lut.offsets.size() - 1) * em.test_space.components, K_geom, trial_ids_geom, lut);
      eoffset += ne;
    }
  });

  FEMTO_ASSERT(eoffset == em.K.shape[0], "assemble: element matrices do not match the domain");
}

} // namespace impl

} // namespace femto
