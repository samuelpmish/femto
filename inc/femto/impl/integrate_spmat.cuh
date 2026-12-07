// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Element matrices on the gpu: K(e, ci*NCu+cj, I*NNu+J) = sum_q phi_I(q) . C_ij(q) . psi_J(q),
// written per element (no atomics) and assembled afterwards by assemble()
// (assemble.cu), deterministically.
//
// One kernel for every geometry and family.  A block takes a few elements and
// stages, per element:
//   - the dof ids and the reorientation codes of vector-valued bases
//     (each element's own indices() / reorient()),
//   - the tangent C(q), read from the stored array or rebuilt from a tangent
//     action applied to unit inputs (so it never exists in global memory),
//     pulled back to the parent element on spatial domains
//     (C -> testA . C . trialA^T, from the inverse jacobians stored on the
//     Domain) and multiplied by the quadrature weight,
//   - the reoriented test shape functions phi_I(q),
//   - DB_J(q) = C(q) . psi_J(q), so each (I, J) pair is a dot product per
//     quadrature point rather than a matrix sandwich.  DB is staged for a
//     tile of JT trial nodes at a time, as many as fit in shared memory.
// Then each thread accumulates RI test nodes against one trial node of the
// tile, for a BT x BU block of components, in registers, and stores them
// pair-minor, so consecutive threads store consecutive doubles.  See
// hidden/sparse_matrix_experiments.md (§17, §18) for the measurements behind
// this layout.

#include "femto/impl/common.hpp"
#include "femto/impl/tangent.hpp"
#include "femto/impl/test_shape_functions.hpp"

#include "femto/assert.hpp"
#include "femto/domain.hpp"

#include "misc/macros.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <vector>

#ifdef FEMTO_ENABLE_CUDA

namespace femto {

namespace impl {

namespace spmat_cuda {

// C -> testA . C . trialA^T, the pull-back of both basis operators to the
// parent element (the same transformations integrate_residual applies to the
// test and trial sides separately), expressed in terms of the precomputed
// inverse jacobian stored on the Domain
template < Family test_family, DerivedQuantity test_op, Family trial_family, DerivedQuantity trial_op, uint32_t tq, uint32_t uq, uint32_t dim >
__device__ __forceinline__ mat<tq, uq> pull_back(const mat<tq, uq> & C, const mat<dim, dim> & dxi_dX, double det_dX_dxi) {
  auto testA = piola_transformation_from_inverse<test_family, test_op>(dxi_dX, det_dX_dxi);
  auto trialA = weighted_piola_transformation_from_inverse<trial_family, trial_op>(dxi_dX, det_dX_dxi);
  mat<tq, uq> output{};
  for (uint32_t k = 0; k < tq; k++) {
    vec<tq> phi{};
    phi[k] = 1.0;
    if constexpr (std::is_arithmetic_v<decltype(testA)>) { phi = phi * testA; } else { phi = fm::dot(phi, testA); }
    vec<uq> hat_f = fm::dot(phi, C);
    if constexpr (std::is_arithmetic_v<decltype(trialA)>) { hat_f = hat_f * trialA; } else { hat_f = fm::dot(trialA, hat_f); }
    for (uint32_t m = 0; m < uq; m++) { output(k, m) = hat_f[m]; }
  }
  return output;
}

// test nodes per thread in the pair loop (see there)
__host__ __device__ constexpr uint32_t pair_rows(uint32_t BT, uint32_t BU) { return (BT * BU == 1) ? 2 : 1; }

// for a symmetric element matrix: the (I-block, J) pairs with I <= J, per
// tile of JT trial nodes, packed (I0 << 16 | J) and listed I-block-major so
// consecutive threads take consecutive J.  pairs[offsets[t], offsets[t+1])
// covers tile t.  The lists only depend on (NN, RI, JT), so they are built
// once and kept for the life of the process
struct UpperTrianglePairs {
  nd::array<uint32_t, 1, memory::space::gpu> pairs;
  nd::array<uint32_t, 1, memory::space::gpu> offsets;
};

inline const UpperTrianglePairs & upper_triangle_pairs(uint32_t NN, uint32_t RI, uint32_t JT) {
  static std::mutex mutex;
  static std::map< std::tuple<uint32_t, uint32_t, uint32_t>, UpperTrianglePairs > cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto key = std::make_tuple(NN, RI, JT);
  if (cache.count(key)) { return cache.at(key); }
  std::vector<uint32_t> list, starts{0};
  for (uint32_t j0 = 0; j0 < NN; j0 += JT) {
    for (uint32_t I0 = 0; I0 < NN; I0 += RI) {
      for (uint32_t J = std::max(j0, I0); J < std::min(j0 + JT, NN); J++) { list.push_back((I0 << 16) | J); }
    }
    starts.push_back(uint32_t(list.size()));
  }
  nd::array<uint32_t, 1, memory::space::cpu> p({uint32_t(list.size())}), o({uint32_t(starts.size())});
  std::copy(list.begin(), list.end(), &p[0]);
  std::copy(starts.begin(), starts.end(), &o[0]);
  UpperTrianglePairs & entry = cache[key];
  entry.pairs = p;
  entry.offsets = o;
  return entry;
}

// whether the pull-back reads the inverse jacobian, or only its determinant
// (scalar values, the one case supported on boundary facets)
template < Family test_family, DerivedQuantity test_op, Family trial_family, DerivedQuantity trial_op >
constexpr bool needs_inverse_jacobian() {
  return !(is_scalar_valued(test_family) && test_op == DerivedQuantity::VALUE &&
           is_scalar_valued(trial_family) && trial_op == DerivedQuantity::VALUE);
}

// dense {qpts, nodes, qshape} table of one basis operator, in parent coordinates
template < Geometry geom, Family family, DerivedQuantity op >
nd::array<double, 3, memory::space::cpu> tabulate_shape_functions(FiniteElement<geom, family> el, nd::view<const double, 2> xi) {
  constexpr uint32_t shape = qshape(family, op, dimension(geom));
  uint32_t qpts_per_element = qpe<geom>(xi.shape[0]);
  uint32_t nodes_per_element = el.num_nodes();
  nd::array<double, 3, memory::space::cpu> table({qpts_per_element, nodes_per_element, shape});
  for (uint32_t q = 0; q < qpts_per_element; q++) {
    auto xi_q = quadrature_point<geom>(q, xi);
    for (uint32_t i = 0; i < nodes_per_element; i++) {
      vec<shape> phi = as_qtype<shape>(shape_function<op>(el, xi_q, i, 0));
      for (uint32_t k = 0; k < shape; k++) { table(q, i, k) = phi[k]; }
    }
  }
  return table;
}

// a reoriented shape function is a fixed combination of one or two raw table
// entries: phi_i = w0 * table[i0] + w1 * table[i0 + 1]
__device__ __forceinline__ void reorientation(int8_t transformation, uint32_t i, uint32_t & i0, double & w0, double & w1) {
  i0 = i;
  w0 = 1.0;
  w1 = 0.0;
  if (transformation == -1) {
    w0 = -1.0;
  } else if (transformation != 0) {
    i0 = (i & 0xFFFFFFFEu);
    vec2 weights = face_transformation(transformation)[i % 2];
    w0 = weights[0];
    w1 = weights[1];
  }
}

template < uint32_t shape, typename view_t >
__device__ __forceinline__ vec<shape> load_shape(const view_t & table, uint32_t q, uint32_t i0, double w0, double w1) {
  vec<shape> phi;
  for (uint32_t k = 0; k < shape; k++) { phi[k] = table(q, i0, k) * w0; }
  if (w1 != 0.0) {
    for (uint32_t k = 0; k < shape; k++) { phi[k] += table(q, i0 + 1, k) * w1; }
  }
  return phi;
}

// staged reoriented shape function: vector-valued families read their
// reorientation code, scalar ones are the raw table entry
template < Family family, uint32_t shape, typename view_t >
__device__ __forceinline__ vec<shape> reoriented_shape(const view_t & table, uint32_t q, uint32_t i, int8_t transformation) {
  uint32_t i0 = i;
  double w0 = 1.0, w1 = 0.0;
  if constexpr (is_vector_valued(family)) { reorientation(transformation, i, i0, w0, w1); }
  return load_shape<shape>(table, q, i0, w0, w1);
}

template < Geometry geom,
           Family test_family,
           DerivedQuantity test_op,
           Family trial_family,
           DerivedQuantity trial_op,
           uint32_t NCt_c,
           uint32_t NCu_c,
           bool spatial,
           typename tangent_t >
__global__ void __launch_bounds__(512, 2) element_matrix_kernel(
  nd::view<double, 3, memory::space::gpu> K_e,
  nd::view<uint32_t, 2, memory::space::gpu> test_ids_out,
  nd::view<uint32_t, 2, memory::space::gpu> trial_ids_out,
  FiniteElement<geom, test_family> test_el,
  FiniteElement<geom, trial_family> trial_el,
  tangent_t tangent,
  uint32_t NCt_rt,
  uint32_t NCu_rt,
  uint32_t qoffset,
  GeometryInfo test_offsets,
  GeometryInfo trial_offsets,
  nd::view<const Connection, 2, memory::space::gpu> connectivity,
  nd::view<const int, 1, memory::space::gpu> elements,
  nd::view<const double, 3, memory::space::gpu> test_table,
  nd::view<const double, 3, memory::space::gpu> trial_table,
  nd::view<const double, 1, memory::space::gpu> weights,
  nd::view<const double, 3, memory::space::gpu> dxi_dX_q,
  nd::view<const double, 1, memory::space::gpu> det_dX_dxi_q,
  uint32_t qpts_per_element,
  uint32_t JT,
  bool stage_tables,
  bool upper,
  nd::view<const uint32_t, 1, memory::space::gpu> upper_pairs,
  nd::view<const uint32_t, 1, memory::space::gpu> tile_offsets) {

  constexpr uint32_t gdim = dimension(geom);
  constexpr uint32_t tq = qshape(test_family, test_op, gdim);
  constexpr uint32_t uq = qshape(trial_family, trial_op, gdim);
  constexpr bool dense = tangent_traits<tangent_t, tq, uq>::dense;

  // component counts: compile-time (and the register block) for the common
  // cases, runtime (with a 1 x 1 register block) when NC*_c is 0
  constexpr uint32_t BT = NCt_c ? NCt_c : 1;
  constexpr uint32_t BU = NCu_c ? NCu_c : 1;
  const uint32_t NCt = NCt_c ? NCt_c : NCt_rt;
  const uint32_t NCu = NCu_c ? NCu_c : NCu_rt;

  uint32_t shmem_offset = 0;
  extern __shared__ char shmem[];

  const uint32_t elem_per_block = blockDim.z;
  const uint32_t NNt = test_el.num_nodes();
  const uint32_t NNu = trial_el.num_nodes();
  const uint32_t le = threadIdx.z;
  const uint32_t elem_tid = threadIdx.x;
  const uint32_t elem_stride = blockDim.x;
  const uint32_t block_tid = threadIdx.x + blockDim.x * threadIdx.z;
  const uint32_t block_stride = blockDim.x * blockDim.z;

  nd::view<Connection, 2> shr_connectivity((Connection *)(shmem + shmem_offset), {elem_per_block, connectivity.shape[1]});
  shmem_offset += round_up_to_multiple_of_128(shr_connectivity.size() * sizeof(Connection));

  nd::view<int8_t, 2> shr_test_transform((int8_t *)(shmem + shmem_offset), {elem_per_block, NNt});
  shmem_offset += round_up_to_multiple_of_128(shr_test_transform.size() * sizeof(int8_t));

  nd::view<int8_t, 2> shr_trial_transform((int8_t *)(shmem + shmem_offset), {elem_per_block, NNu});
  shmem_offset += round_up_to_multiple_of_128(shr_trial_transform.size() * sizeof(int8_t));

  // the tangent, weighted and pulled back: {elem, qpt, (ci, k, cj, m)}
  nd::view<double, 3> shr_C((double *)(shmem + shmem_offset), {elem_per_block, qpts_per_element, NCt * NCu * tq * uq});
  shmem_offset += round_up_to_multiple_of_128(shr_C.size() * sizeof(double));

  // per-element reoriented test shapes {elem, qpt, I, k}, shared with the
  // trial side when the tables coincide.  When the launcher could not fit them
  // (stage_tables false, e.g. p3 Nedelec hexes: 144 nodes x 64 qpts), shapes
  // are read from the global tables and reoriented where they are used
  const bool same_tables = (test_table.values == trial_table.values);
  nd::view<double, 4> shr_test_phi;
  if (stage_tables) {
    shr_test_phi = nd::view<double, 4>((double *)(shmem + shmem_offset), {elem_per_block, qpts_per_element, NNt, tq});
    shmem_offset += round_up_to_multiple_of_128(shr_test_phi.size() * sizeof(double));
  }

  // DB_J(q) = C(q) . psi_J(q) for a tile of JT trial nodes:
  // {elem, qpt, J - j0, (cj * NCt + ci) * tq + k}
  nd::view<double, 4> shr_DB((double *)(shmem + shmem_offset), {elem_per_block, qpts_per_element, JT, NCt * NCu * tq});
  shmem_offset += round_up_to_multiple_of_128(shr_DB.size() * sizeof(double));

  const uint32_t num_elements = elements.shape[0];
  const uint32_t first_elem = blockIdx.x * elem_per_block;
  const uint32_t e = first_elem + le;
  const bool active = e < num_elements;

  if (active) {
    uint32_t elem_id = elements[e];
    for (uint32_t i = elem_tid; i < shr_connectivity.shape[1]; i += elem_stride) {
      shr_connectivity(le, i) = connectivity(elem_id, i);
    }
  }
  __syncthreads();

  if (active && elem_tid == 0) {
    test_el.indices(test_offsets, &shr_connectivity(le, 0), &test_ids_out(e, 0));
    trial_el.indices(trial_offsets, &shr_connectivity(le, 0), &trial_ids_out(e, 0));
    if constexpr (is_vector_valued(test_family)) {
      test_el.reorient(TransformationType::TransposePhysicalToParent, &shr_connectivity(le, 0), &shr_test_transform(le, 0));
    }
    if constexpr (is_vector_valued(trial_family)) {
      trial_el.reorient(TransformationType::TransposePhysicalToParent, &shr_connectivity(le, 0), &shr_trial_transform(le, 0));
    }
  }
  __syncthreads();

  auto test_shape = [&](uint32_t l, uint32_t q, uint32_t I) {
    vec<tq> phi;
    if (stage_tables) {
      for (uint32_t k = 0; k < tq; k++) { phi[k] = shr_test_phi(l, q, I, k); }
    } else {
      phi = reoriented_shape<test_family, tq>(test_table, q, I, shr_test_transform(l, I));
    }
    return phi;
  };

  auto trial_shape = [&](uint32_t l, uint32_t q, uint32_t J) {
    vec<uq> psi;
    if (stage_tables && same_tables) {
      for (uint32_t m = 0; m < uq; m++) { psi[m] = shr_test_phi(l, q, J, m); }
    } else {
      psi = reoriented_shape<trial_family, uq>(trial_table, q, J, shr_trial_transform(l, J));
    }
    return psi;
  };

  // the inverse jacobian at a quadrature point of this geometry, when the
  // pull-back needs more than its determinant
  auto inverse_jacobian = [&](uint32_t qid) {
    mat<gdim, gdim> dxi_dX{};
    if constexpr (needs_inverse_jacobian<test_family, test_op, trial_family, trial_op>()) {
      for (uint32_t i = 0; i < gdim; i++) {
        for (uint32_t j = 0; j < gdim; j++) { dxi_dX(i, j) = dxi_dX_q(qid, i, j); }
      }
    }
    return dxi_dX;
  };

  // stage the reoriented test shapes, then the weighted, pulled-back tangent
  for (uint32_t idx = block_tid; stage_tables && idx < elem_per_block * qpts_per_element * NNt; idx += block_stride) {
    uint32_t I = idx % NNt;
    uint32_t q = (idx / NNt) % qpts_per_element;
    uint32_t l = idx / (NNt * qpts_per_element);
    if (first_elem + l >= num_elements) { continue; }
    vec<tq> phi = reoriented_shape<test_family, tq>(test_table, q, I, shr_test_transform(l, I));
    for (uint32_t k = 0; k < tq; k++) { shr_test_phi(l, q, I, k) = phi[k]; }
  }

  // weight and pull back one (ci, cj) block of the tangent into shr_C
  auto stage_C = [&](uint32_t l, uint32_t q, uint32_t qid, uint32_t ci, uint32_t cj, mat<tq, uq> C) {
    if constexpr (spatial) {
      C = pull_back<test_family, test_op, trial_family, trial_op>(C, inverse_jacobian(qid), det_dX_dxi_q(qid));
    }
    double w = integration_weight<geom>(q, weights);
    double * dst = &shr_C(l, q, (ci * NCu + cj) * tq * uq);
    for (uint32_t k = 0; k < tq; k++) {
      for (uint32_t m = 0; m < uq; m++) { dst[k * uq + m] = C(k, m) * w; }
    }
  };

  if constexpr (dense) {
    // read each (ci, cj) block from the stored tangent
    for (uint32_t idx = block_tid; idx < elem_per_block * qpts_per_element * NCt * NCu; idx += block_stride) {
      uint32_t cj = idx % NCu;
      uint32_t ci = (idx / NCu) % NCt;
      uint32_t q = (idx / (NCt * NCu)) % qpts_per_element;
      uint32_t l = idx / (NCt * NCu * qpts_per_element);
      if (first_elem + l >= num_elements) { continue; }
      uint32_t qid = (first_elem + l) * qpts_per_element + q;
      mat<tq, uq> C;
      for (uint32_t k = 0; k < tq; k++) {
        for (uint32_t m = 0; m < uq; m++) { C(k, m) = tangent(qoffset + qid, ci, k, cj, m); }
      }
      stage_C(l, q, qid, ci, cj, C);
    }
  } else {
    // rebuild the tangent from its action on the NCu x uq unit inputs: per
    // quadrature point that is NCu * uq evaluations however many trial
    // functions the element has.  Each one writes a raw column of C, and a
    // second pass weights and pulls back each (ci, cj) block in place
    for (uint32_t idx = block_tid; idx < elem_per_block * qpts_per_element * NCu * uq; idx += block_stride) {
      uint32_t m = idx % uq;
      uint32_t cj = (idx / uq) % NCu;
      uint32_t q = (idx / (uq * NCu)) % qpts_per_element;
      uint32_t l = idx / (uq * NCu * qpts_per_element);
      if (first_elem + l >= num_elements) { continue; }
      uint32_t qid = (first_elem + l) * qpts_per_element + q;
      vec<uq> unit{};
      unit[m] = 1.0;
      vec<tq> column[NCt_c];
      apply_column<tq, uq>(tangent, qoffset + qid, cj, unit, column);
      for (uint32_t ci = 0; ci < NCt_c; ci++) {
        double * dst = &shr_C(l, q, (ci * NCu + cj) * tq * uq);
        for (uint32_t k = 0; k < tq; k++) { dst[k * uq + m] = column[ci][k]; }
      }
    }
    __syncthreads();

    for (uint32_t idx = block_tid; idx < elem_per_block * qpts_per_element * NCt * NCu; idx += block_stride) {
      uint32_t cj = idx % NCu;
      uint32_t ci = (idx / NCu) % NCt;
      uint32_t q = (idx / (NCt * NCu)) % qpts_per_element;
      uint32_t l = idx / (NCt * NCu * qpts_per_element);
      if (first_elem + l >= num_elements) { continue; }
      uint32_t qid = (first_elem + l) * qpts_per_element + q;
      const double * src = &shr_C(l, q, (ci * NCu + cj) * tq * uq);
      mat<tq, uq> C;
      for (uint32_t k = 0; k < tq; k++) {
        for (uint32_t m = 0; m < uq; m++) { C(k, m) = src[k * uq + m]; }
      }
      stage_C(l, q, qid, ci, cj, C);
    }
  }
  __syncthreads();

  const uint32_t blocks_u = NCu / BU;
  for (uint32_t j0 = 0; j0 < NNu; j0 += JT) {
    const uint32_t nj = min(JT, NNu - j0);

    // DB_J(q) = C(q) . psi_J(q), once per (J, q) instead of once per pair
    for (uint32_t idx = block_tid; idx < elem_per_block * qpts_per_element * nj; idx += block_stride) {
      uint32_t jj = idx % nj;
      uint32_t q = (idx / nj) % qpts_per_element;
      uint32_t l = idx / (nj * qpts_per_element);
      if (first_elem + l >= num_elements) { continue; }
      vec<uq> psi = trial_shape(l, q, j0 + jj);

      for (uint32_t ci = 0; ci < NCt; ci++) {
        for (uint32_t cj = 0; cj < NCu; cj++) {
          const double * Cq = &shr_C(l, q, (ci * NCu + cj) * tq * uq);
          double * db = &shr_DB(l, q, jj, (cj * NCt + ci) * tq);
          for (uint32_t k = 0; k < tq; k++) {
            double s = 0.0;
            for (uint32_t m = 0; m < uq; m++) { s += Cq[k * uq + m] * psi[m]; }
            db[k] = s;
          }
        }
      }
    }
    __syncthreads();

    // RI test nodes against one trial node (and BT x BU component block) per
    // thread, so each staged DB value is loaded once per quadrature point and
    // used RI times.  The pair loop is bound by shared memory bandwidth, so
    // scalar forms take RI = 2; vector H1 already reuses phi over its 3 x 3
    // block, and 2 x 9 accumulators cost more in registers than they save
    // A symmetric element matrix (upper_pairs not empty) takes only the pairs
    // with I <= J, from a compact list so no thread idles on a skipped pair
    constexpr uint32_t RI = pair_rows(BT, BU);
    const bool symmetric = upper_pairs.shape[0] > 0;
    const uint32_t tile = j0 / JT;
    const uint32_t row_blocks = (NNt + RI - 1) / RI;
    const uint32_t pairs = symmetric ? tile_offsets[tile + 1] - tile_offsets[tile] : row_blocks * nj;
    const uint32_t items_per_element = pairs * (NCt / BT) * blocks_u;
    for (uint32_t idx = block_tid; idx < elem_per_block * items_per_element; idx += block_stride) {
      uint32_t l = idx / items_per_element;
      uint32_t pair = idx % pairs;
      uint32_t cb = (idx % items_per_element) / pairs;
      uint32_t ci0 = (cb / blocks_u) * BT;
      uint32_t cj0 = (cb % blocks_u) * BU;
      uint32_t I0, jj;
      if (symmetric) {
        uint32_t packed = upper_pairs[tile_offsets[tile] + pair];
        I0 = packed >> 16;
        jj = (packed & 0xFFFFu) - j0;
      } else {
        I0 = (pair / nj) * RI;
        jj = pair % nj;
      }
      if (first_elem + l >= num_elements) { continue; }

      double A[RI][BT][BU];
      for (uint32_t r = 0; r < RI; r++) {
        for (uint32_t a = 0; a < BT; a++) {
          for (uint32_t b = 0; b < BU; b++) { A[r][a][b] = 0.0; }
        }
      }

      for (uint32_t q = 0; q < qpts_per_element; q++) {
        const double * db = &shr_DB(l, q, jj, 0);
        vec<tq> phi[RI];
        for (uint32_t r = 0; r < RI; r++) { phi[r] = test_shape(l, q, min(I0 + r, NNt - 1)); }
        for (uint32_t a = 0; a < BT; a++) {
          for (uint32_t b = 0; b < BU; b++) {
            const double * db_ij = &db[((cj0 + b) * NCt + ci0 + a) * tq];
            for (uint32_t k = 0; k < tq; k++) {
              double d = db_ij[k];
              for (uint32_t r = 0; r < RI; r++) { A[r][a][b] += phi[r][k] * d; }
            }
          }
        }
      }

      for (uint32_t r = 0; r < RI; r++) {
        const uint32_t I = I0 + r;
        const uint32_t J = j0 + jj;
        // the pairs I <= J of a symmetric matrix are either mirrored, so K_e
        // is complete, or (upper) all it keeps, see ElementMatrices
        if (I < NNt && (!(symmetric || upper) || I <= J)) {
          const uint32_t block = upper ? upper_index(I, J, NNu) : I * NNu + J;
          for (uint32_t a = 0; a < BT; a++) {
            for (uint32_t b = 0; b < BU; b++) {
              K_e(first_elem + l, (ci0 + a) * NCu + cj0 + b, block) = A[r][a][b];
              if (symmetric && !upper && I < J) { K_e(first_elem + l, (cj0 + b) * NCu + ci0 + a, J * NNu + I) = A[r][a][b]; }
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

template < Geometry geom, Family test_family, DerivedQuantity test_op, Family trial_family, DerivedQuantity trial_op, typename tangent_t >
void launch_element_matrix_kernel(nd::view<double, 3, memory::space::gpu> K_e,
                                  nd::view<uint32_t, 2, memory::space::gpu> test_ids_out,
                                  nd::view<uint32_t, 2, memory::space::gpu> trial_ids_out,
                                  const tangent_t & tangent,
                                  uint32_t qoffset,
                                  FunctionSpace test_space,
                                  FunctionSpace trial_space,
                                  GeometryInfo test_offsets,
                                  GeometryInfo trial_offsets,
                                  nd::view<const Connection, 2, memory::space::gpu> connectivity,
                                  nd::view<const int, 1, memory::space::gpu> elements,
                                  nd::view<const double, 2> xi,
                                  nd::view<const double, 1> weights,
                                  nd::view<const double, 3, memory::space::gpu> dxi_dX,
                                  nd::view<const double, 1, memory::space::gpu> det_dX_dxi,
                                  bool spatial,
                                  bool symmetric,
                                  bool upper) {
  constexpr uint32_t gdim = dimension(geom);
  constexpr uint32_t tq = qshape(test_family, test_op, gdim);
  constexpr uint32_t uq = qshape(trial_family, trial_op, gdim);
  using traits = tangent_traits<tangent_t, tq, uq>;

  uint32_t num_elements = elements.size();
  uint32_t NCt = test_space.components;
  uint32_t NCu = trial_space.components;

  FiniteElement<geom, test_family> test_el{test_space.degree};
  FiniteElement<geom, trial_family> trial_el{trial_space.degree};

  nd::array<double, 3, memory::space::gpu> test_table = tabulate_shape_functions<geom, test_family, test_op>(test_el, xi);
  nd::array<double, 3, memory::space::gpu> trial_table;
  const bool same_tables = (test_family == trial_family && test_op == trial_op && test_space.degree == trial_space.degree);
  if (!same_tables) {
    trial_table = tabulate_shape_functions<geom, trial_family, trial_op>(trial_el, xi);
  }
  nd::view<const double, 3, memory::space::gpu> trial_table_view = same_tables ? test_table : trial_table;

  nd::array<double, 1, memory::space::cpu> weights_host(weights.shape);
  for (uint32_t i = 0; i < weights.shape[0]; i++) { weights_host(i) = weights(i); }
  nd::array<double, 1, memory::space::gpu> weights_device = weights_host;

  uint32_t qpts_per_element = qpe<geom>(xi.shape[0]);
  uint32_t NNt = test_el.num_nodes();
  uint32_t NNu = trial_el.num_nodes();

  auto run = [&](auto NCt_c, auto NCu_c, auto spatial_c) {
    constexpr uint32_t BT = decltype(NCt_c)::value ? decltype(NCt_c)::value : 1;
    constexpr uint32_t BU = decltype(NCu_c)::value ? decltype(NCu_c)::value : 1;
    constexpr bool spatial_ = decltype(spatial_c)::value;

    auto kernel = element_matrix_kernel<geom, test_family, test_op, trial_family, trial_op, decltype(NCt_c)::value, decltype(NCu_c)::value, spatial_, tangent_t>;
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    int device, max_shmem_i;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_shmem_i, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    const uint32_t max_shmem = max_shmem_i;

    uint32_t JT = NNu;
    bool stage_tables = true;
    auto bx = [&]() { return std::max({std::min(NNt * JT * (NCt / BT) * (NCu / BU), 128u), qpts_per_element, NNt, NNu}); };
    uint32_t elem_per_block = std::clamp(512u / bx(), 1u, std::min(32u, num_elements));

    auto shmem_size = [&]() {
      uint32_t size = 0;
      size += round_up_to_multiple_of_128(elem_per_block * connectivity.shape[1] * sizeof(Connection));
      size += round_up_to_multiple_of_128(elem_per_block * NNt * sizeof(int8_t));
      size += round_up_to_multiple_of_128(elem_per_block * NNu * sizeof(int8_t));
      size += round_up_to_multiple_of_128(elem_per_block * qpts_per_element * NCt * NCu * tq * uq * sizeof(double));
      if (stage_tables) {
        size += round_up_to_multiple_of_128(elem_per_block * qpts_per_element * NNt * tq * sizeof(double));
      }
      size += round_up_to_multiple_of_128(elem_per_block * qpts_per_element * JT * NCt * NCu * tq * sizeof(double));
      return size;
    };

    // fewer elements per block until four blocks fit on an SM, then fewer
    // trial nodes per DB tile until two do, and as a last resort (huge
    // elements) read the shape functions from global memory
    elem_per_block = std::min(elem_per_block, std::max(1u, uint32_t(attr.maxThreadsPerBlock) / bx()));
    while (elem_per_block > 1 && shmem_size() * 4 > max_shmem) { elem_per_block--; }
    while (JT > 1 && shmem_size() * 2 > max_shmem) { JT = (JT + 1) / 2; }
    if (shmem_size() > max_shmem) { stage_tables = false; }
    while (JT > 1 && shmem_size() > max_shmem) { JT = (JT + 1) / 2; }
    FEMTO_ASSERT(shmem_size() <= max_shmem, "element matrix kernel exceeds available shared memory");
    elem_per_block = std::min(elem_per_block, std::max(1u, uint32_t(attr.maxThreadsPerBlock) / bx()));
    if (shmem_size() > 48 * 1024) {
      CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shmem_size())));
    }
    uint32_t grid_size = (num_elements + elem_per_block - 1) / elem_per_block;

    // half the pairs only pays for elements with enough of them: on p1 tets
    // (4 nodes) it measured 5% slower, from p2 tets (10 nodes) up 1.1-1.3x
    // faster.  Smaller elements are formed in full
    nd::view<const uint32_t, 1, memory::space::gpu> upper_pairs, tile_offsets;
    if (symmetric && NNt >= 10) {
      const UpperTrianglePairs & list = upper_triangle_pairs(NNt, pair_rows(BT, BU), JT);
      upper_pairs = list.pairs;
      tile_offsets = list.offsets;
    }

    kernel<<<grid_size, dim3{bx(), 1, elem_per_block}, shmem_size()>>>(
        K_e, test_ids_out, trial_ids_out, test_el, trial_el, tangent, NCt, NCu, qoffset, test_offsets, trial_offsets,
        connectivity, elements, test_table, trial_table_view, weights_device, dxi_dX, det_dX_dxi, qpts_per_element, JT, stage_tables,
        upper, upper_pairs, tile_offsets);
    CUDA_CHECK(cudaGetLastError());
  };

  // compile-time component counts (the register block is the whole NC x NC
  // block) for tangent actions, scalar forms and vector H1 (elasticity), and
  // runtime ones with one component pair per thread otherwise
  auto dispatch = [&](auto spatial_c) {
    using any = std::integral_constant<uint32_t, 0>;
    using one = std::integral_constant<uint32_t, 1>;
    using two = std::integral_constant<uint32_t, 2>;
    using three = std::integral_constant<uint32_t, 3>;
    if constexpr (!traits::dense) {
      run(std::integral_constant<uint32_t, traits::test_components>{}, std::integral_constant<uint32_t, traits::trial_components>{}, spatial_c);
    } else {
      if (NCt == 1 && NCu == 1) { return run(one{}, one{}, spatial_c); }
      if constexpr (test_family == Family::H1 && trial_family == Family::H1) {
        if (NCt == 2 && NCu == 2) { return run(two{}, two{}, spatial_c); }
        if (NCt == 3 && NCu == 3) { return run(three{}, three{}, spatial_c); }
      }
      run(any{}, any{}, spatial_c);
    }
  };
  if (spatial) { dispatch(std::true_type{}); } else { dispatch(std::false_type{}); }

  // the tables above are freed on return, so the kernel must be done with them
  CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace spmat_cuda

template < Family test_family, DerivedQuantity test_op, Family trial_family, DerivedQuantity trial_op, typename tangent_t >
void element_matrices_into(ElementMatrices<memory::space::gpu> & out,
                           FunctionSpace phi,
                           const tangent_t & tangent,
                           FunctionSpace psi,
                           const Domain<memory::space::gpu> & domain,
                           const DomainType type,
                           const bool symmetric,
                           const bool upper) {

  // dofs are numbered over the whole mesh, quadrature data over the domain
  uint32_t gdim = domain.mesh.geometry_dimension;
  uint32_t domain_gdim = domain.geometry_dimension;
  const bool spatial = (type == DomainType::SPATIAL);

  // on a boundary domain dxi_dX holds a (gdim x sdim) pseudo-inverse; only the
  // facet measure det_dX_dxi is usable there, which is all a scalar VALUE x
  // VALUE product needs
  constexpr bool needs_inverse = spmat_cuda::needs_inverse_jacobian<test_family, test_op, trial_family, trial_op>();
  FEMTO_ASSERT(domain_gdim == gdim || !needs_inverse,
               "spatial derivatives and vector-valued fields are not supported on facets embedded in a higher-dimensional space");

  GeometryInfo counts = domain.mesh.geometry_counts();
  GeometryInfo test_offsets = scan(interior_nodes_per_geom(phi, gdim) * counts);
  GeometryInfo trial_offsets = scan(interior_nodes_per_geom(psi, gdim) * counts);

  out.test_space = phi;
  out.upper = upper;
  out.trial_space = psi;

  uint32_t qoffset = 0;
  foreach_geometry([&](auto geom) {
    nd::view<const int, 1, memory::space::gpu> elements = domain.active_elements[geom];
    uint32_t ne = elements.size();
    if (domain_gdim == dimension(geom) && ne > 0) {
      constexpr uint32_t tq = qshape(test_family, test_op, dimension(geom));
      constexpr uint32_t uq = qshape(trial_family, trial_op, dimension(geom));
      using traits = tangent_traits<tangent_t, tq, uq>;
      uint32_t nq = domain.num_qpts[geom];
      if constexpr (traits::compatible) {
        FEMTO_ASSERT(traits::dense || (traits::test_components == phi.components && traits::trial_components == psi.components),
                     "tangent action's input / output types do not match the basis functions' components");

        FiniteElement<geom, test_family> test_el{phi.degree};
        FiniteElement<geom, trial_family> trial_el{psi.degree};
        uint32_t blocks = upper ? test_el.num_nodes() * (test_el.num_nodes() + 1) / 2 : test_el.num_nodes() * trial_el.num_nodes();
        out.K[geom].resize({ne, phi.components * psi.components, blocks});
        out.test_ids[geom].resize({ne, test_el.num_nodes()});
        out.trial_ids[geom].resize({ne, trial_el.num_nodes()});

        nd::view<const double, 3, memory::space::gpu> geom_dxi_dX;
        nd::view<const double, 1, memory::space::gpu> geom_det;
        if (spatial) {
          FEMTO_ASSERT(domain.dxi_dX.shape[0] >= qoffset + nq, "domain is missing its precomputed jacobian inverses");
          geom_dxi_dX = nd::view<const double, 3, memory::space::gpu>{&domain.dxi_dX(qoffset, 0, 0), {nq, domain.dxi_dX.shape[1], domain.dxi_dX.shape[2]}};
          geom_det = nd::view<const double, 1, memory::space::gpu>{&domain.det_dX_dxi(qoffset), {nq}};
        }

        spmat_cuda::launch_element_matrix_kernel<geom, test_family, test_op, trial_family, trial_op>(
          out.K[geom], out.test_ids[geom], out.trial_ids[geom], tangent, qoffset, phi, psi, test_offsets, trial_offsets,
          domain.mesh[geom], elements, domain.rule[geom].points, domain.rule[geom].weights, geom_dxi_dX, geom_det, spatial, symmetric, upper);
      } else {
        FEMTO_ERROR("tangent action's input / output types do not fit this element geometry");
      }

      qoffset += nq;
    }
  });
}

} // namespace impl

} // namespace femto

#endif
