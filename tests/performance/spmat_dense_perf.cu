// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

// the two passes of the library's sparse matrix integrate(): element_integrate()
// (integrate_spmat.cuh), which writes K(e, ci*NC+cj, I*NN+J), and assemble()
// (assemble.cu), timed separately and together (csr_ms = integrate()).  Same problems and meshes as ../fem_shootout's
// bench_femto:
//
//   ./tests/cuda_spmat_dense_perf <mesh.msh> <poisson|elasticity|magnetostatics> <order> [reps]
//
// Reports the times, checks assemble(element_integrate()) against integrate(),
// and prints the element-matrix array size.
#include "femto/mesh.hpp"
#include "femto/field.hpp"
#include "femto/domain.hpp"
#include "femto/piola_transformations.hpp"
#include "femto/tangent_action.hpp"
#include "materials/neohookean.hpp"
#include "linear_algebra/sparse_matrix.hpp"
#include "forall.hpp"
#include "fm/types/vec.hpp"
#include "fm/types/matrix.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace femto;
static constexpr uint32_t dim = 3;

struct PoissonJacV {
  __host__ __device__ void operator()(vec<dim>, mat<dim,dim> dX_dxi, mat<dim,dim> & out) const {
    mat<dim,dim> dxi_dX = inv(dX_dxi);
    out = dot(dxi_dX, transpose(dxi_dX)) * det(dX_dxi);
  }
};
struct ElasticityJacV {
  __host__ __device__ void operator()(mat<dim,dim>, mat<dim,dim> dX_dxi, mat<dim,dim,mat<dim,dim>> & out) const {
    const double lambda = 1.0, mu = 1.0;
    mat<dim,dim> dxi_dX = inv(dX_dxi);
    const double wt = det(dX_dxi);
    for (uint32_t i = 0; i < dim; i++)
      for (uint32_t j = 0; j < dim; j++)
        for (uint32_t k = 0; k < dim; k++)
          for (uint32_t l = 0; l < dim; l++) {
            double sum = 0.0;
            for (uint32_t m = 0; m < dim; m++)
              for (uint32_t n = 0; n < dim; n++) {
                double ds = lambda * (k == n) * (i == m) + mu * ((i == k) * (m == n) + (m == k) * (i == n));
                sum += ds * dxi_dX[j][m] * dxi_dX[l][n];
              }
            out[i][j][k][l] = sum * wt;
          }
  }
};
struct CurlCurlJacV {
  __host__ __device__ void operator()(vec<dim>, mat<dim,dim> dX_dxi, mat<dim,dim> & out) const {
    auto Q = covariant_piola(dX_dxi);
    out = dot(transpose(Q), Q) * det(dX_dxi);
  }
};
struct MassJacV {
  __host__ __device__ void operator()(vec<dim>, mat<dim,dim> dX_dxi, mat<dim,dim> & out) const {
    mat<dim,dim> dxi_dX = inv(dX_dxi);
    out = dot(dxi_dX, transpose(dxi_dX)) * det(dX_dxi);
  }
};

struct NeoHookeanJacV {
  NeoHookeanModel model;
  __host__ __device__ void operator()(mat<dim,dim> du_dX, mat<dim,dim,mat<dim,dim>> & out) const { out = model.jac(du_dX); }
};
struct NeoHookeanTangent {
  NeoHookeanModel model;
  nd::view<const NeoHookeanModel::Linearization, 1, memory::space::gpu> lin;
  __host__ __device__ mat3 operator()(uint32_t q, mat3 dF) const { return model.action(lin[q], dF); }
};
__global__ void linearize_kernel(NeoHookeanModel model, nd::view<const double, 3, memory::space::gpu> g,
                                 nd::view<NeoHookeanModel::Linearization, 1, memory::space::gpu> lin) {
  uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q < lin.shape[0]) {
    mat3 G;
    for (uint32_t i = 0; i < 3; i++) for (uint32_t j = 0; j < 3; j++) G(i, j) = g(q, i, j);
    lin[q] = model.linearize(G);
  }
}

template < typename callable >
static double bench(callable && f, int reps) {
  cudaEvent_t start, stop;
  cudaEventCreate(&start); cudaEventCreate(&stop);
  // warm up for ~1 s first: these kernels are fast enough that the GPU clock
  // ramp otherwise dominates (the same launch measured 11.8 ms cold, 6.8 warm)
  auto t0 = std::chrono::steady_clock::now();
  do { f(); cudaDeviceSynchronize(); } while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1));
  double best = 1e30;
  for (int i = 0; i < reps; i++) {
    cudaEventRecord(start); f(); cudaEventRecord(stop); cudaEventSynchronize(stop);
    float ms; cudaEventElapsedTime(&ms, start, stop); best = std::min(best, double(ms));
  }
  return best;
}

// run one weighted integrand both ways
template < Family family, uint32_t n, DerivedQuantity test_dq, DerivedQuantity trial_dq >
static void run_pair(const char * label, const WeightedIntegrand<BasisFunctionOp<test_dq, family>, nd::array<double, n, memory::space::gpu>, BasisFunctionOp<trial_dq, family>> & integrand,
                     const DomainWithType<memory::space::gpu> & dwt, uint32_t nelem, uint32_t nodes, uint32_t comps, int reps) {
  // CSR (library)
  sparse_matrix<memory::space::gpu> K;
  K = integrate(integrand, dwt);
  double t_csr = bench([&]() { K = integrate(integrand, dwt); }, reps);

  // dense element matrices
  uint32_t gdim = dwt.domain.mesh.geometry_dimension;
  auto phi = integrand.test.function.space;
  auto psi = integrand.trial.function.space;
  stack::array<uint32_t, 5> shape5D = {integrand.qdata.shape[0], phi.components, qshape(family, test_dq, gdim),
                                       psi.components, qshape(family, trial_dq, gdim)};
  nd::view<const double, 5, memory::space::gpu> q5D{integrand.qdata.data(), shape5D};
  ElementMatrices<memory::space::gpu> em = element_integrate(integrand, dwt);
  auto dense = [&]() {
    femto::impl::element_matrices_into<family, test_dq, family, trial_dq>(em, phi, q5D, psi, dwt.domain, dwt.type, false, false);
  };
  double t_dense = bench(dense, reps);

  // deterministic assembly of K_e into K's pattern (femto::assemble), verified against the CSR kernel
  sparse_matrix<memory::space::gpu> A = K;
  dwt.domain.get(Geometry::Tetrahedron, family, phi.degree);  // build the gather tables outside the timing
  dwt.domain.get(Geometry::Hexahedron, family, phi.degree);
  double t_assemble = bench([&]() { assemble(A, em, dwt.domain); }, reps);
  sparse_matrix<> Kh = K;
  sparse_matrix<> Ah = A;
  double num = 0.0, den = 0.0;
  for (size_t k = 0; k < Kh.nnz; k++) { double d = Ah.values[k] - Kh.values[k]; num += d * d; den += Kh.values[k] * Kh.values[k]; }
  // the same form declared self-adjoint (every problem here has a symmetric
  // tangent), into K's full pattern (half of each element matrix, mirrored)
  // and into an empty matrix (upper triangles)
  if constexpr (test_dq == trial_dq) {
    auto element_ms = [&](bool symmetric, bool upper) {
      return bench([&]() { femto::impl::element_matrices_into<family, test_dq, family, trial_dq>(em, phi, q5D, psi, dwt.domain, dwt.type, symmetric, upper); }, reps);
    };
    A = sparse_matrix<memory::space::gpu>{};
    sparse_matrix<memory::space::gpu> S = K;
    S.symmetry = Symmetry::Symmetric;
    double t_sym = bench([&]() { S = integrate(integrand, dwt); }, reps);
    double t_sym_element = element_ms(true, false);
    double t_sym_assemble = bench([&]() { assemble(S, em, dwt.domain); }, reps);
    sparse_matrix<> Sh = S;
    S = sparse_matrix<memory::space::gpu>{};
    sparse_matrix<memory::space::gpu> U;
    U.symmetry = Symmetry::Symmetric;
    U = integrate(integrand, dwt);
    double t_upper = bench([&]() { U = integrate(integrand, dwt); }, reps);
    double t_upper_element = element_ms(true, true);
    double t_upper_assemble = bench([&]() { assemble(U, em, dwt.domain); }, reps);
    sparse_matrix<> Uh = U, triu_K = triu(Kh);
    double sn = 0.0, sd = 0.0, un = 0.0, ud = 0.0;
    for (size_t k = 0; k < Kh.nnz; k++) { double d = Sh.values[k] - Kh.values[k]; sn += d * d; sd += Kh.values[k] * Kh.values[k]; }
    for (size_t k = 0; k < triu_K.nnz; k++) { double d = Uh.values[k] - triu_K.values[k]; un += d * d; ud += triu_K.values[k] * triu_K.values[k]; }
    printf("SYMMETRIC,%s,integrate_ms,%.3f,%.3f,%.3f,element_ms,%.3f,%.3f,%.3f,assemble_ms,%.3f,%.3f,%.3f,nnz,%zu,%zu,rel_err,%.2e,%.2e\n",
           label, t_csr, t_sym, t_upper, t_dense, t_sym_element, t_upper_element, t_assemble, t_sym_assemble, t_upper_assemble,
           Kh.nnz, Uh.nnz, std::sqrt(sn / sd), std::sqrt(un / ud));
    element_ms(false, false);  // em as the traffic estimate below expects
  }
  const Geometry geom = (dwt.domain.mesh[Geometry::Tetrahedron].shape[0] > 0) ? Geometry::Tetrahedron : Geometry::Hexahedron;
  // compulsory traffic: K_e + id stores, qdata + connectivity reads
  double write_bytes = double(em.K[geom].size()) * 8.0 + 2.0 * double(nelem) * nodes * 4.0;
  const bool tets = dwt.domain.mesh[Geometry::Tetrahedron].shape[0] > 0;
  uint32_t conn_row = tets ? dwt.domain.mesh[Geometry::Tetrahedron].shape[1]
                           : dwt.domain.mesh[Geometry::Hexahedron].shape[1];
  double read_bytes = double(integrand.qdata.size()) * 8.0
                    + double(nelem) * conn_row * sizeof(Connection);
  double total_bytes = write_bytes + read_bytes;
  printf("RESULT,%s,csr_ms,%.4f,dense_ms,%.4f,assemble_ms,%.4f,two_pass_vs_csr,%.3f,K_e_GB,%.3f,write_GBps,%.1f,total_GBps,%.1f,rel_err,%.2e,nnz,%zu\n",
         label, t_csr, t_dense, t_assemble, t_csr / (t_dense + t_assemble), double(em.K[geom].size()) * 8.0e-9,
         write_bytes / (t_dense * 1e-3) * 1e-9, total_bytes / (t_dense * 1e-3) * 1e-9,
         std::sqrt(num / den), size_t(Kh.nnz));
}

int main(int argc, char * argv[]) {
  if (argc < 4) { printf("usage: %s mesh problem order [reps]\n", argv[0]); return 1; }
  std::string mesh_file = argv[1], prob = argv[2];
  int order = std::atoi(argv[3]);
  int reps = (argc > 4) ? std::atoi(argv[4]) : 5;
  constexpr memory::space gpu = memory::space::gpu;

  Mesh<> mesh_cpu = Mesh<>::load(mesh_file);
  auto mesh = copy_to<gpu>(mesh_cpu);
  const bool simplex = (mesh_cpu[Geometry::Tetrahedron].shape[0] > 0);
  const uint32_t nelem = simplex ? mesh_cpu[Geometry::Tetrahedron].shape[0] : mesh_cpu[Geometry::Hexahedron].shape[0];
  const Family family = (prob == "magnetostatics") ? Family::Hcurl : Family::H1;
  const uint32_t ncomp = (prob == "elasticity") ? dim : 1;
  const uint32_t q = simplex ? uint32_t(2 * order) : uint32_t(order + 1);

  Domain<gpu> domain(mesh, MeshQuadratureRule(q));
  auto dwt = isoparametric(domain);
  uint32_t nodes = simplex ? (family == Family::H1 ? FiniteElement<Geometry::Tetrahedron, Family::H1>{uint32_t(order)}.num_nodes()
                                                   : FiniteElement<Geometry::Tetrahedron, Family::Hcurl>{uint32_t(order)}.num_nodes())
                           : (family == Family::H1 ? FiniteElement<Geometry::Hexahedron, Family::H1>{uint32_t(order)}.num_nodes()
                                                   : FiniteElement<Geometry::Hexahedron, Family::Hcurl>{uint32_t(order)}.num_nodes());

  nd::array<double, 3, gpu> dX_dxi_q = evaluate(grad(mesh.X), dwt);
  std::string label = prob + "_p" + std::to_string(order) + "_" + (simplex ? "tet" : "hex");

  if (prob == "poisson") {
    Field u = create_field<Family::H1>(mesh, uint32_t(order), ncomp);
    BasisFunction psi(u), phi(u);
    nd::array<double, 3, gpu> g = evaluate(grad(u), dwt);
    nd::array<double, 3, gpu> C; forall(PoissonJacV{}, g, dX_dxi_q, C);
    run_pair<Family::H1>(label.c_str(), dot(grad(psi), C, grad(phi)), dwt, nelem, nodes, 1, reps);
    Residual<Family::H1, gpu> r;
    printf("RESIDUAL,%s,ms,%.4f\n", label.c_str(), bench([&]() { r = integrate(dot(g, grad(phi)), dwt); }, reps));
  } else if (prob == "elasticity") {
    Field u = create_field<Family::H1>(mesh, uint32_t(order), ncomp);
    BasisFunction psi(u), phi(u);
    nd::array<double, 3, gpu> g = evaluate(grad(u), dwt);
    nd::array<double, 5, gpu> C; forall(ElasticityJacV{}, g, dX_dxi_q, C);
    run_pair<Family::H1>(label.c_str(), dot(grad(psi), C, grad(phi)), dwt, nelem, nodes, 3, reps);
    Residual<Family::H1, gpu> r;
    printf("RESIDUAL,%s,ms,%.4f\n", label.c_str(), bench([&]() { r = integrate(dot(g, grad(phi)), dwt); }, reps));
  } else if (prob == "neohookean") {
    // the stiffness from the stored dP/dF (81 values per point) against the
    // tangent action (10), on a spatial domain
    Field u = create_field<Family::H1>(mesh, uint32_t(order), dim);
    BasisFunction phi(u);
    DomainWithType<gpu> spatial(domain);
    nd::array<double, 3, gpu> g = evaluate(grad(u), spatial);
    NeoHookeanModel model{1.0, 1.0};
    nd::array<double, 5, gpu> C; forall(NeoHookeanJacV{model}, g, C);
    nd::array<NeoHookeanModel::Linearization, 1, gpu> lin({g.shape[0]});
    linearize_kernel<<<(g.shape[0] + 255) / 256, 256>>>(model, g, lin);
    NeoHookeanTangent tangent{model, lin};

    sparse_matrix<gpu> K_dense = integrate(dot(grad(phi), C, grad(phi)), spatial);
    sparse_matrix<gpu> K_action = integrate(dot(grad(phi), tangent_action(tangent), grad(phi)), spatial);
    double t_dense = bench([&]() { K_dense = integrate(dot(grad(phi), C, grad(phi)), spatial); }, reps);
    double t_action = bench([&]() { K_action = integrate(dot(grad(phi), tangent_action(tangent), grad(phi)), spatial); }, reps);
    ElementMatrices<gpu> em;
    nd::view<const double, 5, gpu> C5{C.data(), C.shape};
    double e_dense = bench([&]() { femto::impl::element_matrices_into<Family::H1, DerivedQuantity::GRAD, Family::H1, DerivedQuantity::GRAD>(em, phi.space, C5, phi.space, domain, DomainType::SPATIAL, false, false); }, reps);
    auto ta = tangent_action(tangent);
    double e_action = bench([&]() { femto::impl::element_matrices_into<Family::H1, DerivedQuantity::GRAD, Family::H1, DerivedQuantity::GRAD>(em, phi.space, ta, phi.space, domain, DomainType::SPATIAL, false, false); }, reps);
    sparse_matrix<> Kd = K_dense, Ka = K_action;
    printf("RESULT,%s,dense_ms,%.4f,action_ms,%.4f,dense_element_ms,%.4f,action_element_ms,%.4f,dense_qdata_GB,%.3f,action_qdata_GB,%.3f,rel_err,%.2e\n",
           label.c_str(), t_dense, t_action, e_dense, e_action, double(C.size()) * 8e-9, double(lin.size()) * sizeof(NeoHookeanModel::Linearization) * 1e-9,
           relative_error(Kd.values, Ka.values));
  } else {
    Field u = create_field<Family::Hcurl>(mesh, uint32_t(order), ncomp);
    BasisFunction psi(u), phi(u);
    nd::array<double, 3, gpu> B = evaluate(curl(u), dwt);
    nd::array<double, 3, gpu> E = evaluate(u, dwt);
    nd::array<double, 3, gpu> Cc; forall(CurlCurlJacV{}, B, dX_dxi_q, Cc);
    nd::array<double, 3, gpu> Cm; forall(MassJacV{}, E, dX_dxi_q, Cm);
    run_pair<Family::Hcurl>((label + "_curlcurl").c_str(), dot(curl(psi), Cc, curl(phi)), dwt, nelem, nodes, 1, reps);
    run_pair<Family::Hcurl>((label + "_mass").c_str(), dot(psi, Cm, phi), dwt, nelem, nodes, 1, reps);
    Residual<Family::Hcurl, gpu> r;
    printf("RESIDUAL,%s,ms,%.4f\n", (label + "_curl").c_str(), bench([&]() { r = integrate(dot(B, curl(phi)), dwt); }, reps));
  }
  return 0;
}
