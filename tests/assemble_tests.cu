// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

// assemble(element_integrate(...)) against the CSR integrate(...) of the same
// integrand, on both devices; the two assemblies sum in the same order, so
// they must also agree bit for bit
#include "common.hpp"

#include <gtest/gtest.h>

#include "femto/domain.hpp"
#include "femto/mesh.hpp"
#include "integrate_residual_cuda_common.cuh"

using namespace femto;
using namespace residual_cuda_tests;

template < DerivedQuantity dq, Family f >
BasisFunctionOp<dq, f> op(BasisFunction<f> phi) { return {phi}; }

template < Family f, DerivedQuantity dq >
void assemble_test(std::string filename, uint32_t p, uint32_t components, uint32_t q) {
  if (!cuda_device_available()) { GTEST_SKIP() << "No CUDA-capable device is available"; }

  SCOPED_TRACE(filename + ", p = " + std::to_string(p) + ", components = " + std::to_string(components) + ", q = " + std::to_string(q));

  constexpr memory::space gpu = memory::space::gpu;
  auto mesh_cpu = Mesh<>::load(FEMTO_MESH_DIR + filename);
  Mesh<gpu> mesh_gpu = copy_to<gpu>(mesh_cpu);
  Domain<> domain_cpu(mesh_cpu, MeshQuadratureRule(q));
  Domain<gpu> domain_gpu(mesh_gpu, MeshQuadratureRule(q));

  uint32_t gdim = mesh_cpu.geometry_dimension;
  uint32_t qs = qshape(f, dq, gdim);
  nd::array<double, 5, memory::space::cpu> C_cpu = femto::random<5>({total(domain_cpu.num_qpts), components, qs, components, qs});
  nd::array<double, 5, gpu> C_gpu = nd::copy_to<gpu>(C_cpu);

  BasisFunction<f> phi(p, components);
  auto phi_op = op<dq>(phi);

  sparse_matrix<> K_cpu = integrate(dot(phi_op, C_cpu, phi_op), isoparametric(domain_cpu));
  sparse_matrix<gpu> K_gpu = integrate(dot(phi_op, C_gpu, phi_op), isoparametric(domain_gpu));

  ElementMatrices<gpu> em_gpu = element_integrate(dot(phi_op, C_gpu, phi_op), isoparametric(domain_gpu));
  ElementMatrices<memory::space::cpu> em_cpu{em_gpu.K, em_gpu.test_ids, em_gpu.trial_ids, em_gpu.test_space, em_gpu.trial_space};

  sparse_matrix<gpu> A_gpu;
  assemble(A_gpu, em_gpu, domain_gpu);
  sparse_matrix<> A_cpu;
  assemble(A_cpu, em_cpu, domain_cpu);

  sparse_matrix<> A_gpu_h = A_gpu;
  sparse_matrix<> K_gpu_h = K_gpu;

  EXPECT_LT(relative_error(K_cpu.values, A_cpu.values), 1.0e-13);
  EXPECT_LT(relative_error(K_gpu_h.values, A_gpu_h.values), 1.0e-13);

  ASSERT_EQ(A_cpu.nnz, A_gpu_h.nnz);
  uint32_t mismatches = 0;
  for (uint32_t i = 0; i < A_cpu.nnz; i++) { mismatches += (A_cpu.values[i] != A_gpu_h.values[i]); }
  EXPECT_EQ(mismatches, 0u);

  // refilling an existing matrix gives the same values again
  assemble(A_gpu, em_gpu, domain_gpu);
  sparse_matrix<> A_gpu_h2 = A_gpu;
  mismatches = 0;
  for (uint32_t i = 0; i < A_cpu.nnz; i++) { mismatches += (A_gpu_h2.values[i] != A_gpu_h.values[i]); }
  EXPECT_EQ(mismatches, 0u);
}

constexpr auto H1 = Family::H1;
constexpr auto Hcurl = Family::Hcurl;
constexpr auto VALUE = DerivedQuantity::VALUE;
constexpr auto GRAD = DerivedQuantity::GRAD;
constexpr auto CURL = DerivedQuantity::CURL;

TEST(AssembleTest, H1_tris) {
  for (uint32_t p = 1; p <= 3; p++) {
    assemble_test<H1, GRAD>("patch_test_tris.json", p, 1, 3);
    assemble_test<H1, VALUE>("patch_test_tris.json", p, 3, 3);
  }
}

TEST(AssembleTest, H1_quads) {
  for (uint32_t p = 1; p <= 3; p++) {
    assemble_test<H1, GRAD>("patch_test_quads.json", p, 1, 3);
    assemble_test<H1, GRAD>("patch_test_quads.json", p, 3, 2);
  }
}

TEST(AssembleTest, H1_tets) {
  for (uint32_t p = 1; p <= 3; p++) {
    assemble_test<H1, GRAD>("patch_test_tets.json", p, 1, 3);
    assemble_test<H1, GRAD>("patch_test_tets.json", p, 3, 2);
  }
}

TEST(AssembleTest, H1_hexes) {
  for (uint32_t p = 1; p <= 3; p++) {
    assemble_test<H1, GRAD>("patch_test_hexes.json", p, 1, 3);
    assemble_test<H1, GRAD>("patch_test_hexes.json", p, 3, 2);
  }
}

TEST(AssembleTest, Hcurl_tris) {
  for (uint32_t p = 1; p <= 3; p++) {
    assemble_test<Hcurl, CURL>("patch_test_tris.json", p, 1, 3);
    assemble_test<Hcurl, VALUE>("patch_test_tris.json", p, 1, 3);
  }
}

TEST(AssembleTest, Hcurl_tets) {
  for (uint32_t p = 1; p <= 3; p++) {
    assemble_test<Hcurl, CURL>("patch_test_tets.json", p, 1, 3);
    assemble_test<Hcurl, VALUE>("patch_test_tets.json", p, 1, 3);
  }
}

TEST(AssembleTest, Hcurl_hexes) {
  for (uint32_t p = 1; p <= 2; p++) {
    assemble_test<Hcurl, CURL>("patch_test_hexes.json", p, 1, 3);
    assemble_test<Hcurl, VALUE>("patch_test_hexes.json", p, 1, 3);
  }
}
