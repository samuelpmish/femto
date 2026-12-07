// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

// the cpu library path's two passes: element_integrate() and assemble(), timed
// separately and as integrate(), plus the residual of the same field, for
// scalar (poisson) or vector (elasticity) H1 with a stored tangent:
//
//   ./tests/spmat_library_cpu_perf <mesh.msh> <poisson|elasticity> <order> [reps]

#include "femto/mesh.hpp"
#include "femto/field.hpp"
#include "femto/domain.hpp"
#include "femto/integrate.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

using namespace femto;

template < typename callable >
static double best_ms(callable && f, int reps) {
  f();
  double best = 1e30;
  for (int i = 0; i < reps; i++) {
    auto t0 = std::chrono::steady_clock::now();
    f();
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  return best;
}

int main(int argc, char * argv[]) {
  if (argc < 4) { printf("usage: %s mesh poisson|elasticity order [reps]\n", argv[0]); return 1; }
  std::string prob = argv[2];
  uint32_t p = std::atoi(argv[3]);
  int reps = (argc > 4) ? std::atoi(argv[4]) : 3;
  uint32_t nc = (prob == "elasticity") ? 3 : 1;

  Mesh<> mesh = Mesh<>::load(argv[1]);
  bool tets = mesh[Geometry::Tetrahedron].shape[0] > 0;
  Domain<> domain(mesh, MeshQuadratureRule(tets ? 2 * p : p + 1));
  DomainWithType<> iso = isoparametric(domain);

  BasisFunction<Family::H1> phi(p, nc);
  uint32_t nq = total(domain.num_qpts);
  nd::array<double, 5, memory::space::cpu> C({nq, nc, 3, nc, 3});
  nd::array<double, 3, memory::space::cpu> f({nq, nc, 3});
  // a symmetric tangent, C(q, a, b, c, d) == C(q, c, d, a, b)
  for (uint32_t q = 0; q < nq; q++)
    for (uint32_t a = 0; a < nc; a++) for (uint32_t b = 0; b < 3; b++)
      for (uint32_t c = 0; c < nc; c++) for (uint32_t d = 0; d < 3; d++) {
        C(q, a, b, c, d) = 1.0 + 0.001 * double((q % 97 + (a * 3 + b) * (c * 3 + d)) % 89);
      }
  for (uint32_t i = 0; i < f.size(); i++) { f[i] = 1.0 + 0.001 * (i % 89); }

  auto integrand = dot(grad(phi), C, grad(phi));
  ElementMatrices<memory::space::cpu> em = element_integrate(integrand, iso);
  sparse_matrix<> K = integrate(integrand, iso);
  Residual<Family::H1> r;

  nd::view<const double, 5> C5{C.data(), C.shape};
  double t_element = best_ms([&]() {
    femto::impl::element_matrices_into<Family::H1, DerivedQuantity::GRAD, Family::H1, DerivedQuantity::GRAD>(em, phi.space, C5, phi.space, domain, DomainType::ISOPARAMETRIC, false, false);
  }, reps);
  double t_assemble = best_ms([&]() { assemble(K, em, domain); }, reps);
  double t_integrate = best_ms([&]() { K = integrate(integrand, iso); }, reps);
  double t_residual = best_ms([&]() { r = integrate(dot(f, grad(phi)), iso); }, reps);

  // the same form declared self-adjoint, into K's full pattern (half of each
  // element matrix, mirrored) and into an empty matrix (upper triangles)
  auto element_ms = [&](bool symmetric, bool upper) {
    return best_ms([&]() {
      femto::impl::element_matrices_into<Family::H1, DerivedQuantity::GRAD, Family::H1, DerivedQuantity::GRAD>(em, phi.space, C5, phi.space, domain, DomainType::ISOPARAMETRIC, symmetric, upper);
    }, reps);
  };
  sparse_matrix<> S = K;
  S.symmetry = Symmetry::Symmetric;
  double t_sym = best_ms([&]() { S = integrate(integrand, iso); }, reps);
  double t_sym_element = element_ms(true, false);
  double t_sym_assemble = best_ms([&]() { assemble(S, em, domain); }, reps);
  sparse_matrix<> U;
  U.symmetry = Symmetry::Symmetric;
  U = integrate(integrand, iso);
  double t_upper = best_ms([&]() { U = integrate(integrand, iso); }, reps);
  double t_upper_element = element_ms(true, true);
  double t_upper_assemble = best_ms([&]() { assemble(U, em, domain); }, reps);
  K = integrate(integrand, iso);
  sparse_matrix<> triu_K = triu(K);
  double sn = 0.0, sd = 0.0, un = 0.0, ud = 0.0;
  for (uint32_t i = 0; i < K.nnz; i++) { double d = S.values[i] - K.values[i]; sn += d * d; sd += K.values[i] * K.values[i]; }
  for (uint32_t i = 0; i < triu_K.nnz; i++) { double d = U.values[i] - triu_K.values[i]; un += d * d; ud += triu_K.values[i] * triu_K.values[i]; }
  printf("SYMMETRIC,%s_p%u_%s,integrate_ms,%.1f,%.1f,%.1f,element_ms,%.1f,%.1f,%.1f,assemble_ms,%.1f,%.1f,%.1f,nnz,%zu,%zu,rel_err,%.2e,%.2e\n",
         prob.c_str(), p, tets ? "tet" : "hex", t_integrate, t_sym, t_upper, t_element, t_sym_element, t_upper_element,
         t_assemble, t_sym_assemble, t_upper_assemble, K.nnz, U.nnz, std::sqrt(sn / sd), std::sqrt(un / ud));

  double norm = 0.0;
  for (uint32_t i = 0; i < K.nnz; i++) { norm += K.values[i] * K.values[i]; }
  printf("RESULT,%s_p%u_%s,element_ms,%.1f,assemble_ms,%.1f,integrate_ms,%.1f,residual_ms,%.2f,K_norm,%.15e\n",
         prob.c_str(), p, tets ? "tet" : "hex", t_element, t_assemble, t_integrate, t_residual, std::sqrt(norm));
}
