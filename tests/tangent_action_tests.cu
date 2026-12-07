// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

// integrate(dot(..., tangent_action(f), ...)) against integrate(dot(..., C, ...))
// for the dense tangent C of the same linearization, on both devices
#include "common.hpp"

#include <gtest/gtest.h>

#include "femto/domain.hpp"
#include "femto/mesh.hpp"
#include "femto/tangent_action.hpp"
#include "materials/neohookean.hpp"
#include "integrate_residual_cuda_common.cuh"

using namespace femto;
using namespace residual_cuda_tests;

constexpr memory::space cpu = memory::space::cpu;
constexpr memory::space gpu = memory::space::gpu;

// dP = model.action(lin[q], dF)
template < memory::space mem >
struct NeoHookeanTangent {
  NeoHookeanModel model;
  nd::view<const NeoHookeanModel::Linearization, 1, mem> lin;
  __host__ __device__ mat3 operator()(uint32_t q, mat3 dF) const { return model.action(lin[q], dF); }
};

// flux = A[q] . dU, for scalar fields (and Hcurl)
template < uint32_t dim, memory::space mem >
struct MatrixTangent {
  nd::view<const mat<dim, dim>, 1, mem> A;
  __host__ __device__ vec<dim> operator()(uint32_t q, vec<dim> dU) const { return dot(A[q], dU); }
};

template < typename T >
nd::array<T, 1, gpu> to_gpu(const nd::array<T, 1, cpu> & a) { return nd::copy_to<gpu>(a); }

template < typename T >
nd::view<const T, 1, gpu> view(const nd::array<T, 1, gpu> & a) { return a; }

void expect_close(const sparse_matrix<> & expected, const sparse_matrix<> & actual, double tolerance) {
  ASSERT_EQ(expected.nnz, actual.nnz);
  EXPECT_LT(relative_error(expected.values, actual.values), tolerance);
}

void elasticity_test(std::string filename, uint32_t p, DomainType type) {
  if (!cuda_device_available()) { GTEST_SKIP() << "No CUDA-capable device is available"; }
  SCOPED_TRACE(filename + ", p = " + std::to_string(p) + (type == DomainType::SPATIAL ? ", spatial" : ", isoparametric"));

  auto mesh_cpu = Mesh<>::load(FEMTO_MESH_DIR + filename);
  Mesh<gpu> mesh_gpu = copy_to<gpu>(mesh_cpu);
  uint32_t q = p + 1;
  Domain<> domain_cpu(mesh_cpu, MeshQuadratureRule(q));
  Domain<gpu> domain_gpu(mesh_gpu, MeshQuadratureRule(q));
  DomainWithType<> d_cpu(type, domain_cpu);
  DomainWithType<gpu> d_gpu(type, domain_gpu);

  Field<Family::H1> u = create_field<Family::H1>(mesh_cpu, p, 3);
  u.data = femto::random(u.data.shape);
  for (uint32_t i = 0; i < u.data.size(); i++) { u.data[i] *= 0.01; }  // small enough that det(F) > 0
  nd::array<double, 3, cpu> du_dX = evaluate(grad(u), d_cpu);

  NeoHookeanModel model{2.0, 1.5};
  uint32_t nq = du_dX.shape[0];
  nd::array<double, 5, cpu> C({nq, 3, 3, 3, 3});
  nd::array<NeoHookeanModel::Linearization, 1, cpu> lin({nq});
  for (uint32_t i = 0; i < nq; i++) {
    mat3 G;
    for (uint32_t r = 0; r < 3; r++) { for (uint32_t c = 0; c < 3; c++) { G(r, c) = du_dX(i, r, c); } }
    lin[i] = model.linearize(G);
    auto dP_dF = model.jac(G);
    for (uint32_t a = 0; a < 3; a++) for (uint32_t b = 0; b < 3; b++) for (uint32_t c = 0; c < 3; c++) for (uint32_t e = 0; e < 3; e++) {
      C(i, a, b, c, e) = dP_dF[a][b][c][e];
    }
  }
  nd::array<double, 5, gpu> C_gpu = nd::copy_to<gpu>(C);
  nd::array<NeoHookeanModel::Linearization, 1, gpu> lin_gpu = to_gpu(lin);

  BasisFunction<Family::H1> phi(p, 3);
  sparse_matrix<> K_dense = integrate(dot(grad(phi), C, grad(phi)), d_cpu);
  sparse_matrix<> K_action = integrate(dot(grad(phi), tangent_action(NeoHookeanTangent<cpu>{model, lin}), grad(phi)), d_cpu);
  sparse_matrix<gpu> K_dense_gpu = integrate(dot(grad(phi), C_gpu, grad(phi)), d_gpu);
  sparse_matrix<gpu> K_action_gpu = integrate(dot(grad(phi), tangent_action(NeoHookeanTangent<gpu>{model, view(lin_gpu)}), grad(phi)), d_gpu);

  expect_close(K_dense, K_action, 1.0e-13);
  expect_close(K_dense, sparse_matrix<>(K_dense_gpu), 1.0e-13);
  expect_close(K_dense, sparse_matrix<>(K_action_gpu), 1.0e-13);
}

template < Family family, DerivedQuantity op >
void matrix_tangent_test(std::string filename, uint32_t p, DomainType type) {
  if (!cuda_device_available()) { GTEST_SKIP() << "No CUDA-capable device is available"; }
  SCOPED_TRACE(filename + ", p = " + std::to_string(p) + (type == DomainType::SPATIAL ? ", spatial" : ", isoparametric"));

  auto mesh_cpu = Mesh<>::load(FEMTO_MESH_DIR + filename);
  Mesh<gpu> mesh_gpu = copy_to<gpu>(mesh_cpu);
  Domain<> domain_cpu(mesh_cpu, MeshQuadratureRule(p + 1));
  Domain<gpu> domain_gpu(mesh_gpu, MeshQuadratureRule(p + 1));
  DomainWithType<> d_cpu(type, domain_cpu);
  DomainWithType<gpu> d_gpu(type, domain_gpu);

  constexpr uint32_t dim = 3;
  uint32_t nq = total(domain_cpu.num_qpts);
  nd::array<double, 3, cpu> C = femto::random<3>({nq, dim, dim});
  nd::array<mat<dim, dim>, 1, cpu> A({nq});
  for (uint32_t i = 0; i < nq; i++) {
    for (uint32_t r = 0; r < dim; r++) { for (uint32_t c = 0; c < dim; c++) { A[i](r, c) = C(i, r, c); } }
  }
  nd::array<double, 3, gpu> C_gpu = nd::copy_to<gpu>(C);
  nd::array<mat<dim, dim>, 1, gpu> A_gpu = to_gpu(A);

  BasisFunctionOp<op, family> phi{BasisFunction<family>(p, 1)};
  sparse_matrix<> K_dense = integrate(dot(phi, C, phi), d_cpu);
  sparse_matrix<> K_action = integrate(dot(phi, tangent_action(MatrixTangent<dim, cpu>{A}), phi), d_cpu);
  sparse_matrix<gpu> K_dense_gpu = integrate(dot(phi, C_gpu, phi), d_gpu);
  sparse_matrix<gpu> K_action_gpu = integrate(dot(phi, tangent_action(MatrixTangent<dim, gpu>{view(A_gpu)}), phi), d_gpu);

  expect_close(K_dense, K_action, 1.0e-13);
  expect_close(K_dense, sparse_matrix<>(K_dense_gpu), 1.0e-13);
  expect_close(K_dense, sparse_matrix<>(K_action_gpu), 1.0e-13);
}

constexpr auto SPATIAL = DomainType::SPATIAL;
constexpr auto ISO = DomainType::ISOPARAMETRIC;

TEST(TangentActionTest, neohookean) {
  for (auto mesh : {"patch_test_tets.json", "patch_test_hexes.json", "patch_test_tets_and_hexes.json"}) {
    for (uint32_t p = 1; p <= 2; p++) {
      elasticity_test(mesh, p, SPATIAL);
      elasticity_test(mesh, p, ISO);
    }
  }
}

TEST(TangentActionTest, diffusion) {
  for (auto mesh : {"patch_test_tets.json", "patch_test_hexes.json"}) {
    for (uint32_t p = 1; p <= 3; p++) {
      matrix_tangent_test<Family::H1, DerivedQuantity::GRAD>(mesh, p, SPATIAL);
    }
  }
}

TEST(TangentActionTest, hcurl) {
  for (auto mesh : {"patch_test_tets.json", "patch_test_hexes.json"}) {
    for (uint32_t p = 1; p <= 2; p++) {
      matrix_tangent_test<Family::Hcurl, DerivedQuantity::CURL>(mesh, p, SPATIAL);
      matrix_tangent_test<Family::Hcurl, DerivedQuantity::VALUE>(mesh, p, ISO);
    }
  }
}
