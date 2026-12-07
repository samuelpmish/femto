// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

// element_integrate(...) + assemble(...) on both devices: the cpu and gpu
// element matrices agree, assembling them reproduces integrate(...), and
// repeating the gpu assembly reproduces it bit for bit
#include "common.hpp"

#include <gtest/gtest.h>

#include "femto/domain.hpp"
#include "femto/mesh.hpp"
#include "integrate_residual_cuda_common.cuh"

using namespace femto;
using namespace residual_cuda_tests;

template < DerivedQuantity dq, Family f >
BasisFunctionOp<dq, f> op(BasisFunction<f> phi) { return {phi}; }

template < Family tf, DerivedQuantity tdq, Family uf, DerivedQuantity udq >
void assemble_test(std::string filename, uint32_t p, uint32_t test_components, uint32_t trial_components, uint32_t q, DomainType type) {
  if (!cuda_device_available()) { GTEST_SKIP() << "No CUDA-capable device is available"; }

  SCOPED_TRACE(filename + ", p = " + std::to_string(p) + ", components = " + std::to_string(test_components) + "x" +
               std::to_string(trial_components) + ", q = " + std::to_string(q) + (type == DomainType::SPATIAL ? ", spatial" : ", isoparametric"));

  constexpr memory::space gpu = memory::space::gpu;
  auto mesh_cpu = Mesh<>::load(FEMTO_MESH_DIR + filename);
  Mesh<gpu> mesh_gpu = copy_to<gpu>(mesh_cpu);
  Domain<> domain_cpu(mesh_cpu, MeshQuadratureRule(q));
  Domain<gpu> domain_gpu(mesh_gpu, MeshQuadratureRule(q));

  uint32_t gdim = mesh_cpu.geometry_dimension;
  nd::array<double, 5, memory::space::cpu> C_cpu = femto::random<5>({total(domain_cpu.num_qpts), test_components, qshape(tf, tdq, gdim), trial_components, qshape(uf, udq, gdim)});
  nd::array<double, 5, gpu> C_gpu = nd::copy_to<gpu>(C_cpu);

  auto test = op<tdq>(BasisFunction<tf>(p, test_components));
  auto trial = op<udq>(BasisFunction<uf>(p, trial_components));

  ElementMatrices<memory::space::cpu> em_cpu = element_integrate(WeightedIntegrand<decltype(test), nd::array<double, 5, memory::space::cpu>, decltype(trial)>{test, C_cpu, trial}, DomainWithType<>(type, domain_cpu));
  ElementMatrices<gpu> em_gpu = element_integrate(WeightedIntegrand<decltype(test), nd::array<double, 5, gpu>, decltype(trial)>{test, C_gpu, trial}, DomainWithType<gpu>(type, domain_gpu));

  foreach_geometry([&](auto geom) {
    if (em_cpu.K[geom].size() > 0) {
      nd::array<double, 3, memory::space::cpu> K_gpu_h = em_gpu.K[geom];
      EXPECT_LT(relative_error(em_cpu.K[geom], K_gpu_h), 1.0e-13) << to_string(geom);
    }
  });

  sparse_matrix<> A_cpu;
  assemble(A_cpu, em_cpu, domain_cpu);
  sparse_matrix<gpu> A_gpu;
  assemble(A_gpu, em_gpu, domain_gpu);
  sparse_matrix<> A_gpu_h = A_gpu;
  EXPECT_LT(relative_error(A_cpu.values, A_gpu_h.values), 1.0e-13);

  // integrate() is element_integrate() + assemble()
  sparse_matrix<> K_cpu = integrate(WeightedIntegrand<decltype(test), nd::array<double, 5, memory::space::cpu>, decltype(trial)>{test, C_cpu, trial}, DomainWithType<>(type, domain_cpu));
  EXPECT_EQ(relative_error(K_cpu.values, A_cpu.values), 0.0);

  // refilling an existing matrix gives the same values, bit for bit
  assemble(A_gpu, em_gpu, domain_gpu);
  sparse_matrix<> A_gpu_h2 = A_gpu;
  uint32_t mismatches = 0;
  for (uint32_t i = 0; i < A_gpu_h.nnz; i++) { mismatches += (A_gpu_h2.values[i] != A_gpu_h.values[i]); }
  EXPECT_EQ(mismatches, 0u);
}

constexpr auto H1 = Family::H1;
constexpr auto Hcurl = Family::Hcurl;
constexpr auto DG = Family::DG;
constexpr auto VALUE = DerivedQuantity::VALUE;
constexpr auto GRAD = DerivedQuantity::GRAD;
constexpr auto CURL = DerivedQuantity::CURL;
constexpr auto ISO = DomainType::ISOPARAMETRIC;
constexpr auto SPATIAL = DomainType::SPATIAL;

TEST(AssembleTest, H1_2D) {
  for (auto mesh : {"patch_test_tris.json", "patch_test_quads.json", "patch_test_tris_and_quads.json"}) {
    for (uint32_t p = 1; p <= 3; p++) {
      assemble_test<H1, GRAD, H1, GRAD>(mesh, p, 1, 1, 3, SPATIAL);
      assemble_test<H1, GRAD, H1, GRAD>(mesh, p, 2, 2, 2, ISO);
      assemble_test<H1, VALUE, H1, GRAD>(mesh, p, 1, 2, 3, SPATIAL);
    }
  }
}

TEST(AssembleTest, H1_3D) {
  for (auto mesh : {"patch_test_tets.json", "patch_test_hexes.json", "patch_test_tets_and_hexes.json"}) {
    for (uint32_t p = 1; p <= 3; p++) {
      assemble_test<H1, GRAD, H1, GRAD>(mesh, p, 1, 1, 3, ISO);
      assemble_test<H1, GRAD, H1, GRAD>(mesh, p, 3, 3, 2, SPATIAL);
    }
  }
}

TEST(AssembleTest, Hcurl) {
  for (auto mesh : {"patch_test_tris.json", "patch_test_quads.json", "patch_test_tets.json", "patch_test_hexes.json"}) {
    for (uint32_t p = 1; p <= 2; p++) {
      assemble_test<Hcurl, CURL, Hcurl, CURL>(mesh, p, 1, 1, 3, SPATIAL);
      assemble_test<Hcurl, VALUE, Hcurl, VALUE>(mesh, p, 1, 1, 3, ISO);
      assemble_test<H1, GRAD, Hcurl, VALUE>(mesh, p, 1, 1, 3, SPATIAL);
    }
  }
}

TEST(AssembleTest, DG) {
  for (auto mesh : {"patch_test_tris.json", "patch_test_hexes.json"}) {
    for (uint32_t p = 1; p <= 2; p++) {
      assemble_test<DG, GRAD, DG, GRAD>(mesh, p, 1, 1, 3, SPATIAL);
      assemble_test<DG, VALUE, H1, VALUE>(mesh, p, 2, 1, 3, SPATIAL);
    }
  }
}

// element_integrate(dot(f, phi)) + assemble(r, ...) for residuals
template < Family f, DerivedQuantity dq >
void residual_test(std::string filename, uint32_t p, uint32_t components, DomainType type) {
  if (!cuda_device_available()) { GTEST_SKIP() << "No CUDA-capable device is available"; }
  SCOPED_TRACE(filename + ", p = " + std::to_string(p) + ", components = " + std::to_string(components));

  constexpr memory::space gpu = memory::space::gpu;
  auto mesh_cpu = Mesh<>::load(FEMTO_MESH_DIR + filename);
  Mesh<gpu> mesh_gpu = copy_to<gpu>(mesh_cpu);
  Domain<> domain_cpu(mesh_cpu, MeshQuadratureRule(p + 1));
  Domain<gpu> domain_gpu(mesh_gpu, MeshQuadratureRule(p + 1));

  uint32_t gdim = mesh_cpu.geometry_dimension;
  nd::array<double, 3, memory::space::cpu> f_cpu = femto::random<3>({total(domain_cpu.num_qpts), components, qshape(f, dq, gdim)});
  nd::array<double, 3, gpu> f_gpu = nd::copy_to<gpu>(f_cpu);
  auto phi = op<dq>(BasisFunction<f>(p, components));

  ElementResiduals<memory::space::cpu> er_cpu = element_integrate(f_cpu * phi, DomainWithType<>(type, domain_cpu));
  ElementResiduals<gpu> er_gpu = element_integrate(f_gpu * phi, DomainWithType<gpu>(type, domain_gpu));

  Residual<f> r_cpu, r_ref;
  assemble(r_cpu, er_cpu, domain_cpu);
  r_ref = integrate(f_cpu * phi, DomainWithType<>(type, domain_cpu));
  EXPECT_EQ(relative_error(r_ref.data, r_cpu.data), 0.0);

  Residual<f, gpu> r_gpu, r_gpu2;
  assemble(r_gpu, er_gpu, domain_gpu);
  assemble(r_gpu2, er_gpu, domain_gpu);
  Residual<f> r_gpu_h = r_gpu, r_gpu2_h = r_gpu2;
  EXPECT_LT(relative_error(r_cpu.data, r_gpu_h.data), 1.0e-13);
  uint32_t mismatches = 0;
  for (uint32_t i = 0; i < r_gpu_h.data.size(); i++) { mismatches += (r_gpu_h.data[i] != r_gpu2_h.data[i]); }
  EXPECT_EQ(mismatches, 0u);
}

TEST(AssembleTest, residuals) {
  for (auto mesh : {"patch_test_tris_and_quads.json", "patch_test_tets_and_hexes.json"}) {
    for (uint32_t p = 1; p <= 3; p++) {
      residual_test<H1, GRAD>(mesh, p, 1, SPATIAL);
      residual_test<H1, VALUE>(mesh, p, 2, ISO);
    }
  }
  for (auto mesh : {"patch_test_tets.json", "patch_test_hexes.json"}) {
    for (uint32_t p = 1; p <= 2; p++) {
      residual_test<Hcurl, CURL>(mesh, p, 1, SPATIAL);
      residual_test<Hcurl, VALUE>(mesh, p, 1, ISO);
    }
  }
}

// integrating dot(op(phi), C, op(phi)) with a symmetric C into a matrix
// declared symmetric (from half of each element matrix) gives the same values
// as into an unsymmetric one, and keeps the declaration
template < Family f, DerivedQuantity dq >
void symmetric_test(std::string filename, uint32_t p, uint32_t components, DomainType type) {
  if (!cuda_device_available()) { GTEST_SKIP() << "No CUDA-capable device is available"; }
  SCOPED_TRACE(filename + ", p = " + std::to_string(p) + ", components = " + std::to_string(components));

  constexpr memory::space gpu = memory::space::gpu;
  auto mesh_cpu = Mesh<>::load(FEMTO_MESH_DIR + filename);
  Mesh<gpu> mesh_gpu = copy_to<gpu>(mesh_cpu);
  Domain<> domain_cpu(mesh_cpu, MeshQuadratureRule(p + 1));
  Domain<gpu> domain_gpu(mesh_gpu, MeshQuadratureRule(p + 1));
  DomainWithType<> d_cpu(type, domain_cpu);
  DomainWithType<gpu> d_gpu(type, domain_gpu);

  uint32_t qs = qshape(f, dq, mesh_cpu.geometry_dimension);
  uint32_t nq = total(domain_cpu.num_qpts);
  nd::array<double, 5, memory::space::cpu> R = femto::random<5>({nq, components, qs, components, qs});
  nd::array<double, 5, memory::space::cpu> C({nq, components, qs, components, qs});
  for (uint32_t q = 0; q < nq; q++)
    for (uint32_t a = 0; a < components; a++) for (uint32_t b = 0; b < qs; b++)
      for (uint32_t c = 0; c < components; c++) for (uint32_t d = 0; d < qs; d++) {
        C(q, a, b, c, d) = 0.5 * (R(q, a, b, c, d) + R(q, c, d, a, b));
      }
  nd::array<double, 5, gpu> C_gpu = nd::copy_to<gpu>(C);
  auto phi = op<dq>(BasisFunction<f>(p, components));

  sparse_matrix<> K = integrate(dot(phi, C, phi), d_cpu);
  sparse_matrix<gpu> K_gpu = integrate(dot(phi, C_gpu, phi), d_gpu);
  sparse_matrix<> K_gpu_h = K_gpu;
  EXPECT_TRUE(K.symmetry == Symmetry::Unsymmetric && K.storage == Storage::Full);

  // declared symmetric with a full pattern already: half of each element
  // matrix, mirrored, and the same full matrix
  sparse_matrix<> S = K;
  sparse_matrix<gpu> S_gpu = K_gpu;
  S.symmetry = S_gpu.symmetry = Symmetry::Symmetric;
  S = integrate(dot(phi, C, phi), d_cpu);
  S_gpu = integrate(dot(phi, C_gpu, phi), d_gpu);
  sparse_matrix<> S_gpu_h = S_gpu;
  EXPECT_LT(relative_error(K.values, S.values), 1.0e-14);
  EXPECT_LT(relative_error(K_gpu_h.values, S_gpu_h.values), 1.0e-14);
  EXPECT_TRUE(S.storage == Storage::Full && S_gpu_h.storage == Storage::Full);

  // declared symmetric and empty: only the upper triangle, triu(K), which
  // expand() turns back into K, and which multiplies like K
  sparse_matrix<> U, triu_K = triu(K);
  sparse_matrix<gpu> U_gpu;
  U.symmetry = U_gpu.symmetry = Symmetry::Symmetric;
  U = integrate(dot(phi, C, phi), d_cpu);
  U_gpu = integrate(dot(phi, C_gpu, phi), d_gpu);
  sparse_matrix<> U_gpu_h = U_gpu;
  EXPECT_TRUE(U.storage == Storage::Upper && U_gpu_h.storage == Storage::Upper);
  ASSERT_EQ(U.nnz, triu_K.nnz);
  ASSERT_EQ(U_gpu_h.nnz, triu_K.nnz);
  for (uint32_t i = 0; i < triu_K.nnz; i++) { ASSERT_EQ(U.col_ind[i], triu_K.col_ind[i]); }
  EXPECT_LT(relative_error(triu_K.values, U.values), 1.0e-14);
  EXPECT_LT(relative_error(triu_K.values, U_gpu_h.values), 1.0e-14);

  sparse_matrix<> F = expand(U), F_gpu_h = expand(U_gpu);
  ASSERT_EQ(F.nnz, K.nnz);
  ASSERT_EQ(F_gpu_h.nnz, K.nnz);
  for (uint32_t i = 0; i < K.nnz; i++) { ASSERT_EQ(F.col_ind[i], K.col_ind[i]); }
  for (uint32_t i = 0; i <= K.nrows; i++) { ASSERT_EQ(F.row_ptr[i], K.row_ptr[i]); }
  EXPECT_LT(relative_error(K.values, F.values), 1.0e-14);
  EXPECT_LT(relative_error(K.values, F_gpu_h.values), 1.0e-14);
  EXPECT_TRUE(F.storage == Storage::Full && F.symmetry == Symmetry::Symmetric);

  vector x(uint32_t(K.ncols));
  for (uint32_t i = 0; i < x.size(); i++) { x[i] = std::sin(1.0 + i); }
  gpu_vector x_gpu = x;
  vector Kx = dot(K, x), Ux = dot(U, x), Ux_gpu = dot(U_gpu, x_gpu);
  nd::view<const double, 1> Kx_v{&Kx[0], {Kx.size()}}, Ux_v{&Ux[0], {Ux.size()}}, Ux_gpu_v{&Ux_gpu[0], {Ux_gpu.size()}};
  EXPECT_LT(relative_error(Kx_v, Ux_v), 1.0e-13);
  EXPECT_LT(relative_error(Kx_v, Ux_gpu_v), 1.0e-13);

  // element_integrate(..., symmetric) + assemble() gives the same matrix
  ElementMatrices<gpu> em = element_integrate(dot(phi, C_gpu, phi), d_gpu, true);
  sparse_matrix<gpu> A_gpu;
  assemble(A_gpu, em, domain_gpu);
  sparse_matrix<> A_gpu_h = A_gpu;
  EXPECT_LT(relative_error(K_gpu_h.values, A_gpu_h.values), 1.0e-14);
}

TEST(AssembleTest, symmetric) {
  for (auto mesh : {"patch_test_tris_and_quads.json", "patch_test_tets_and_hexes.json"}) {
    for (uint32_t p = 1; p <= 3; p++) {
      symmetric_test<H1, GRAD>(mesh, p, 1, SPATIAL);
      symmetric_test<H1, VALUE>(mesh, p, 1, ISO);
    }
  }
  for (auto mesh : {"patch_test_tets.json", "patch_test_hexes.json"}) {
    for (uint32_t p = 1; p <= 2; p++) {
      symmetric_test<H1, GRAD>(mesh, p, 3, SPATIAL);
      symmetric_test<Hcurl, CURL>(mesh, p, 1, SPATIAL);
      symmetric_test<Hcurl, VALUE>(mesh, p, 1, ISO);
      symmetric_test<DG, GRAD>(mesh, p, 1, SPATIAL);
    }
  }
}
