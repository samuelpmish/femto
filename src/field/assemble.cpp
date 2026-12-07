// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#include "assemble.hpp"

#include "femto/threadpool.hpp"

namespace femto {

template <>
void assemble(sparse_matrix<> & A, const ElementMatrices<memory::space::cpu> & em, const Domain<> & domain) {
  impl::assemble_by_geometry(A, em, domain, [&](uint32_t num_rows, auto K, auto trial_ids, const Domain<>::AssemblyLUT & lut) {
    threadpool::block_parallel_for(num_rows, [&](uint32_t begin, uint32_t end) {
      for (uint32_t row = begin; row < end; row++) {
        int base = A.row_ptr[row];
        impl::assemble_row<memory::space::cpu>(row, 0, 1, 0, &A.values[base], &A.col_ind[base], A.row_ptr[row + 1] - base,
                                               K, trial_ids, lut.offsets, lut.ids, em.test_space.components, em.trial_space.components);
      }
    });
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
    });
  });
}

} // namespace impl

} // namespace femto
