// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#include "assemble.hpp"

#include "femto/threadpool.hpp"

#include <algorithm>

namespace femto {

namespace impl {

// cpu: one worker per test dof ("node") rather than per row.  A node's NCt
// rows share their columns (every component of a trial node couples to every
// component of a test node), so one search for trial node J's first column in
// the node's first row locates all NCt x NCu of its entries: in row ci at the
// same offset, plus cj.  An upper triangle (Storage::Upper) drops the first
// ci columns of the node's own block from row ci, so the offset there is
// ci less.  Each derived position is checked against col_ind, with a search
// as the fallback, so other patterns stay correct.
static void assemble_node(uint32_t node, sparse_matrix<> & A,
                          nd::view<const double, 3> K,
                          bool upper_blocks,
                          nd::view<const uint32_t, 2> trial_ids,
                          const Domain<>::AssemblyLUT & lut,
                          uint32_t NCt, uint32_t NCu) {
  const uint32_t NNu = trial_ids.shape[1];
  const uint32_t NNt = test_nodes(K, NNu, upper_blocks);
  const bool upper_rows = (A.storage == Storage::Upper);
  const int * row_ptr = &A.row_ptr[0];
  const int * col_ind = &A.col_ind[0];
  double * values = &A.values[0];
  const int r0 = int(node * NCt);

  for (uint32_t k = lut.offsets[node]; k < lut.offsets[node + 1]; k++) {
    uint32_t e = lut.ids[k] / NNt;
    uint32_t I = lut.ids[k] % NNt;
    for (uint32_t J = 0; J < NNu; J++) {
      if (upper_rows && trial_ids(e, J) < node) { continue; }
      int col0 = int(trial_ids(e, J) * NCu);
      int offset = find_column(col_ind, row_ptr[r0], row_ptr[r0 + 1], col0) - row_ptr[r0];
      for (uint32_t ci = 0; ci < NCt; ci++) {
        int row = r0 + int(ci);
        for (uint32_t cj = 0; cj < NCu; cj++) {
          int col = col0 + int(cj);
          if (upper_rows && col < row) { continue; }
          int pos = row_ptr[row] + offset + int(cj) - (upper_rows ? int(ci) : 0);
          if (offset < 0 || pos >= row_ptr[row + 1] || col_ind[pos] != col) {
            pos = find_column(col_ind, row_ptr[row], row_ptr[row + 1], col);
            if (pos < 0) { continue; }
          }
          values[pos] += element_entry<memory::space::cpu>(K, upper_blocks, NNu, NCu, e, I, ci, J, cj);
        }
      }
    }
  }
}

} // namespace impl

template <>
void assemble(sparse_matrix<> & A, const ElementMatrices<memory::space::cpu> & em, const Domain<> & domain) {
  const uint32_t NCt = em.test_space.components;
  const uint32_t NCu = em.trial_space.components;
  // dofs are numbered vertices first, and vertices have the most incident
  // elements, so the nodes are split into many blocks to balance the threads
  constexpr uint32_t num_blocks = 1024;
  threadpool::block_parallel_for(A.nnz, [&](uint32_t begin, uint32_t end) {
    std::fill(&A.values[0] + begin, &A.values[0] + end, 0.0);
  });
  impl::assemble_by_geometry(A, em, domain, [&](uint32_t num_rows, auto K, auto trial_ids, const Domain<>::AssemblyLUT & lut) {
    threadpool::block_parallel_for(num_rows / NCt, [&](uint32_t begin, uint32_t end) {
      for (uint32_t node = begin; node < end; node++) {
        impl::assemble_node(node, A, K, em.upper, trial_ids, lut, NCt, NCu);
      }
    }, num_blocks);
  });
}

namespace impl {

void assemble_residual(nd::view<double, 2> r, const ElementResiduals<memory::space::cpu> & er, const Domain<> & domain) {
  assemble_residual_by_geometry(er, domain, [&](auto R, const Domain<>::AssemblyLUT & lut) {
    uint32_t components = r.shape[1];
    threadpool::block_parallel_for(r.shape[0], [&](uint32_t begin, uint32_t end) {
      for (uint32_t node = begin; node < end; node++) {
        for (uint32_t c = 0; c < components; c++) {
          r(node, c) += gather_residual<memory::space::cpu>(node, c, R, lut.offsets, lut.ids);
        }
      }
    }, 1024);
  });
}

} // namespace impl

} // namespace femto
