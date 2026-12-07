// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#include "assemble.hpp"

namespace femto {

namespace impl {

__global__ void max_row_length_kernel(nd::view<const int, 1, memory::space::gpu> row_ptr, uint32_t num_rows, uint32_t * out) {
  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < num_rows) { atomicMax(out, uint32_t(row_ptr[row + 1] - row_ptr[row])); }
}

// one group of g (a power of two <= 32) threads per CSR row.  When `staged`,
// each group accumulates its row in shared memory, searching a shared copy of
// the row's column indices, and adds it to A in one coalesced pass; otherwise
// it accumulates in global memory directly
__global__ void assemble_kernel(nd::view<double, 1, memory::space::gpu> values,
                                nd::view<const int, 1, memory::space::gpu> row_ptr,
                                nd::view<const int, 1, memory::space::gpu> col_ind,
                                bool upper_rows,
                                nd::view<const double, 3, memory::space::gpu> K,
                                bool upper_blocks,
                                nd::view<const uint32_t, 2, memory::space::gpu> trial_ids,
                                nd::view<const uint32_t, 1, memory::space::gpu> lut_offsets,
                                nd::view<const uint32_t, 1, memory::space::gpu> lut_ids,
                                uint32_t num_rows,
                                uint32_t test_components,
                                uint32_t trial_components,
                                uint32_t g,
                                uint32_t max_row_length,
                                bool staged) {
  extern __shared__ char shmem[];

  const uint32_t groups_per_block = blockDim.x / g;
  const uint32_t group = threadIdx.x / g;
  const uint32_t lane = threadIdx.x % g;
  const uint32_t row = blockIdx.x * groups_per_block + group;
  if (row >= num_rows) { return; }  // the whole group leaves together

  const uint32_t mask = ((g == 32) ? 0xFFFFFFFFu : ((1u << g) - 1)) << (threadIdx.x % 32 / g * g);
  const int begin = row_ptr[row];
  const int n = row_ptr[row + 1] - begin;

  double * acc = &values[begin];
  const int * cols = &col_ind[begin];
  if (staged) {
    double * shr_acc = (double *)shmem + group * max_row_length;
    int * shr_cols = (int *)((double *)shmem + groups_per_block * max_row_length) + group * max_row_length;
    for (int i = lane; i < n; i += g) {
      shr_acc[i] = 0.0;
      shr_cols[i] = col_ind[begin + i];
    }
    __syncwarp(mask);
    acc = shr_acc;
    cols = shr_cols;
  }

  assemble_row<memory::space::gpu>(row, lane, g, mask, acc, cols, n, upper_rows ? int(row) : 0, K, upper_blocks, trial_ids,
                                   lut_offsets, lut_ids, test_components, trial_components);

  if (staged) {
    for (int i = lane; i < n; i += g) { values[begin + i] += acc[i]; }
  }
}

// one thread per (test dof, component) of the residual
__global__ void assemble_residual_kernel(nd::view<double, 2, memory::space::gpu> r,
                                         nd::view<const double, 3, memory::space::gpu> R,
                                         nd::view<const uint32_t, 1, memory::space::gpu> lut_offsets,
                                         nd::view<const uint32_t, 1, memory::space::gpu> lut_ids) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t components = r.shape[1];
  if (i < r.shape[0] * components) {
    uint32_t node = i / components;
    uint32_t c = i % components;
    r(node, c) += gather_residual<memory::space::gpu>(node, c, R, lut_offsets, lut_ids);
  }
}

void assemble_residual(nd::view<double, 2, memory::space::gpu> r, const ElementResiduals<memory::space::gpu> & er, const Domain<memory::space::gpu> & domain) {
  assemble_residual_by_geometry(er, domain, [&](auto R, const Domain<memory::space::gpu>::AssemblyLUT & lut) {
    uint32_t n = r.shape[0] * r.shape[1];
    assemble_residual_kernel<<<(n + 255) / 256, 256>>>(r, R, lut.offsets, lut.ids);
    CUDA_CHECK(cudaGetLastError());
  });
  CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace impl

template <>
void assemble(sparse_matrix<memory::space::gpu> & A, const ElementMatrices<memory::space::gpu> & em, const Domain<memory::space::gpu> & domain) {
  if (A.nnz > 0) { zero(A.values); }
  impl::assemble_by_geometry(A, em, domain, [&](uint32_t num_rows, auto K, auto trial_ids, const Domain<memory::space::gpu>::AssemblyLUT & lut) {
    nd::array<uint32_t, 1, memory::space::gpu> max_row_length_d({1});
    zero(max_row_length_d);
    impl::max_row_length_kernel<<<(num_rows + 255) / 256, 256>>>(A.row_ptr, num_rows, max_row_length_d.data());
    CUDA_CHECK(cudaGetLastError());
    nd::array<uint32_t, 1, memory::space::cpu> max_row_length = max_row_length_d;

    // a group spans one element row's (J, cj) entries, up to a warp
    uint32_t element_row = trial_ids.shape[1] * em.trial_space.components;
    uint32_t g = 1;
    while (g < element_row && g < 32) { g *= 2; }

    // stage when at least one warp's worth of groups fits the default 48 KB
    constexpr uint32_t threads = 256;
    constexpr uint32_t shmem_budget = 48 * 1024;
    uint32_t bytes_per_group = max_row_length[0] * uint32_t(sizeof(double) + sizeof(int));
    uint32_t groups_per_block = std::min(threads / g, shmem_budget / std::max(bytes_per_group, 1u));
    bool staged = groups_per_block >= 32 / g;
    if (!staged) { groups_per_block = threads / g; }

    uint32_t grid_size = (num_rows + groups_per_block - 1) / groups_per_block;
    uint32_t shmem = staged ? groups_per_block * bytes_per_group : 0;
    impl::assemble_kernel<<<grid_size, groups_per_block * g, shmem>>>(A.values, A.row_ptr, A.col_ind, A.storage == Storage::Upper,
                                                                     K, em.upper, trial_ids, lut.offsets, lut.ids,
                                                                     num_rows, em.test_space.components, em.trial_space.components,
                                                                     g, max_row_length[0], staged);
    CUDA_CHECK(cudaGetLastError());
  });
  CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace femto
