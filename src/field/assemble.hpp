// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Deterministic assembly of element matrices into a CSR matrix (and of
// element residuals into a residual vector, at the end), shared by the cpu
// (assemble.cpp) and gpu (assemble.cu) drivers.  The work is split by CSR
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

// test nodes per element of element matrices K (see ElementMatrices)
template < typename view_t >
HOSTDEV uint32_t test_nodes(const view_t & K, uint32_t NNu, bool upper) { return upper ? NNu : K.shape[2] / NNu; }

// entry (I, ci; J, cj) of element e's matrix, stored whole or as its upper
// node blocks (see ElementMatrices)
template < memory::space mem >
HOSTDEV double element_entry(nd::view<const double, 3, mem> K, bool upper, uint32_t NNu, uint32_t NCu,
                             uint32_t e, uint32_t I, uint32_t ci, uint32_t J, uint32_t cj) {
  if (!upper) { return K(e, ci * NCu + cj, I * NNu + J); }
  return (I <= J) ? K(e, ci * NCu + cj, upper_index(I, J, NNu)) : K(e, cj * NCu + ci, upper_index(J, I, NNu));
}

// adds the element rows of CSR row `row` (test node row / NCt, component
// row % NCt) to `values` / `cols`, its n entries (in place, or a staged copy),
// skipping columns below `min_col` (row, for Storage::Upper).  The (J, cj)
// entries of an element row are split across `stride` workers starting at
// `first`; within one element they land in distinct columns, so only
// consecutive elements need ordering (the __syncwarp below, over the workers
// in `mask`)
template < memory::space mem >
HOSTDEV void assemble_row(uint32_t row, uint32_t first, uint32_t stride, uint32_t mask,
                          double * values,
                          const int * cols,
                          int n,
                          int min_col,
                          nd::view<const double, 3, mem> K,
                          bool upper,
                          nd::view<const uint32_t, 2, mem> trial_ids,
                          nd::view<const uint32_t, 1, mem> lut_offsets,
                          nd::view<const uint32_t, 1, mem> lut_ids,
                          uint32_t test_components,
                          uint32_t trial_components) {
  const uint32_t NNu = trial_ids.shape[1];
  const uint32_t NNt = test_nodes(K, NNu, upper);
  const uint32_t NCu = trial_components;
  const uint32_t node = row / test_components;
  const uint32_t ci = row % test_components;

  for (uint32_t k = lut_offsets[node]; k < lut_offsets[node + 1]; k++) {
    uint32_t e = lut_ids[k] / NNt;
    uint32_t I = lut_ids[k] % NNt;
    for (uint32_t idx = first; idx < NNu * NCu; idx += stride) {
      uint32_t J = idx % NNu;
      uint32_t cj = idx / NNu;
      int col = int(trial_ids(e, J) * NCu + cj);
      if (col < min_col) { continue; }
      int pos = find_column(cols, 0, n, col);
      if (pos >= 0) { values[pos] += element_entry<mem>(K, upper, NNu, NCu, e, I, ci, J, cj); }
    }
#ifdef __CUDA_ARCH__
    __syncwarp(mask);
#endif
  }
}

// gives A the pattern of em's spaces if it has none yet, then calls
// run(num_rows, K[geom], trial_ids[geom], lut) once per geometry (the drivers
// zero A first)
template < memory::space mem, typename callable >
void assemble_by_geometry(sparse_matrix<mem> & A, const ElementMatrices<mem> & em, const Domain<mem> & domain, const callable & run) {

  if (A.nnz == 0) {
    // only the pattern and values: what was declared about A stays (see integrate())
    sparse_matrix<mem> blank = blank_sparse_matrix(em.test_space, em.trial_space, domain, A.storage == Storage::Upper);
    static_cast<sparsity_pattern<mem> &>(A) = blank;
    A.values = blank.values;
  }

  uint32_t gdim = domain.geometry_dimension;
  foreach_geometry([&](auto geom) {
    uint32_t ne = domain.active_elements[geom].size();
    if (gdim == dimension(geom) && ne > 0) {
      FEMTO_ASSERT(em.K[geom].shape[0] == ne && em.trial_ids[geom].shape[0] == ne, "assemble: element matrices do not match the domain");
      const typename Domain<mem>::AssemblyLUT & lut = domain.get(geom, em.test_space.family, em.test_space.degree);
      run(uint32_t(lut.offsets.size() - 1) * em.test_space.components, nd::view<const double, 3, mem>(em.K[geom]), nd::view<const uint32_t, 2, mem>(em.trial_ids[geom]), lut);
    }
  });
}

// the element residuals of test dof `node`, component c, summed in the order
// Domain::get() lists its (element, local node) entries
template < memory::space mem >
HOSTDEV double gather_residual(uint32_t node, uint32_t c,
                               nd::view<const double, 3, mem> R,
                               nd::view<const uint32_t, 1, mem> lut_offsets,
                               nd::view<const uint32_t, 1, mem> lut_ids) {
  const uint32_t NN = R.shape[2];
  double sum = 0.0;
  for (uint32_t k = lut_offsets[node]; k < lut_offsets[node + 1]; k++) {
    sum += R(lut_ids[k] / NN, c, lut_ids[k] % NN);
  }
  return sum;
}

// calls run(R[geom], lut) once per geometry of the domain
template < memory::space mem, typename callable >
void assemble_residual_by_geometry(const ElementResiduals<mem> & er, const Domain<mem> & domain, const callable & run) {
  uint32_t gdim = domain.geometry_dimension;
  foreach_geometry([&](auto geom) {
    uint32_t ne = domain.active_elements[geom].size();
    if (gdim == dimension(geom) && ne > 0) {
      FEMTO_ASSERT(er.R[geom].shape[0] == ne, "assemble: element residuals do not match the domain");
      run(nd::view<const double, 3, mem>(er.R[geom]), domain.get(geom, er.space.family, er.space.degree));
    }
  });
}

} // namespace impl

} // namespace femto
