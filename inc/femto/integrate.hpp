// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>

#include "femto/domain.hpp"
#include "femto/type_traits.hpp"

#include "misc/for_constexpr.hpp"

namespace femto {

namespace impl {

template < typename return_type, typename T >
uint32_t dimension_of_first_argument(return_type (*f)(T)) {
  return dimension(T{});
}

template < typename return_type, typename T >
uint32_t dimension_of_first_argument(std::function< return_type(T) > integrand) {
  return dimension(T{});
}

////////////////////////////////////////////////////////////////////////////////

template < typename T, memory::space mem_space >
T integrate_ndarray(const nd::array< T, 1, mem_space > & integrand, const Domain<>& domain, const DomainType & type);

////////////////////////////////////////////////////////////////////////////////

template < typename return_type >
return_type integrate_function_pointer(return_type (*f)(vec2), const Domain<>& domain, const DomainType & type);

template < typename return_type >
return_type integrate_function_pointer(return_type (*f)(vec3), const Domain<>& domain, const DomainType & type);

////////////////////////////////////////////////////////////////////////////////

template < typename return_type >
return_type integrate_stdfunction(std::function< return_type(vec2) > integrand, const Domain<>& domain, const DomainType & type);

template < typename return_type >
return_type integrate_stdfunction(std::function< return_type(vec3) > integrand, const Domain<>& domain, const DomainType & type);

////////////////////////////////////////////////////////////////////////////////

template < Family family, DerivedQuantity op, memory::space mem_space >
void integrate_residual(Residual<family, mem_space> & r, FunctionSpace space, const nd::view<const double, 3> f, const Domain<> & domain, const DomainType type);

#ifdef NDARRAY_ENABLE_CUDA
template < Family family, DerivedQuantity op >
void integrate_residual(
  Residual<family, memory::space::gpu> & r,
  FunctionSpace space,
  const nd::view<const double, 3, memory::space::gpu> f,
  const Domain<memory::space::gpu> & domain,
  const DomainType type);
#endif

// like the sparse matrix overload below, this returns a writer instead of a
// Residual, so `r = integrate(...)` refills r rather than allocating a new dof
// vector per call.  integrand is a two-word handle ({BasisFunctionOp, const
// array &}) and is captured by value; domain is captured by reference, so the
// writer must be run in the full-expression that created it.
template < uint32_t n, memory::space mem_space, memory::space domain_space, DerivedQuantity dq, Family f >
typename Residual<f, mem_space>::writer integrate_weighted_integrand(
  const WeightedIntegrand< BasisFunctionOp<dq, f>, nd::array<double, n, mem_space>, void > & integrand,
  const Domain<domain_space> & domain,
  const DomainType type) {

  static_assert(
    (domain_space == memory::space::cpu && mem_space != memory::space::gpu) ||
    (domain_space == memory::space::gpu && mem_space == memory::space::gpu),
    "integrand data and domain memory spaces are incompatible"
  );

  return typename Residual<f, mem_space>::writer([integrand, &domain, type](Residual<f, mem_space> & r) {

    FunctionSpace space = integrand.test.function.space;
    r.reset(space, domain.mesh);

    uint32_t gdim = domain.geometry_dimension;
    const nd::array<double, n, mem_space> & qdata = integrand.qdata;

    stack::array<uint32_t, 3> shape3D{
      qdata.shape[0],
      space.components,
      qshape(f, dq, gdim)
    };

    FEMTO_ASSERT(compatible_shapes(qdata.shape, shape3D), "incompatible array shapes");

    constexpr memory::space view_space = domain_space == memory::space::gpu ? memory::space::gpu : memory::space::cpu;
    nd::view<const double, 3, view_space> q3D{qdata.data(), shape3D};
    integrate_residual<f, dq>(r, space, q3D, domain, type);

  });
}

////////////////////////////////////////////////////////////////////////////////

} // namespace impl

// element matrices, the product of element_integrate() below, one array per
// geometry of the domain: K[g](e, ci * NCu + cj, I * NNu + J) holds the
// (ci, cj) component block of test node I against trial node J on element e
// (component-major, pair-minor, so consecutive threads store consecutive
// values), in the physical (reoriented) basis, and test_ids[g](e, I) /
// trial_ids[g](e, J) record each element's dof node ids
template < memory::space mem_space >
struct ElementMatrices {
  GeometryData< nd::array<double, 3, mem_space> > K;
  GeometryData< nd::array<uint32_t, 2, mem_space> > test_ids;
  GeometryData< nd::array<uint32_t, 2, mem_space> > trial_ids;
  FunctionSpace test_space;
  FunctionSpace trial_space;
};

// adds the element matrices into A without atomics, in a fixed order (by
// geometry, then by element), so the result is bitwise reproducible.  Each
// test dof's rows are gathered from Domain::get()'s dof -> element table, so A
// must have the pattern of blank_sparse_matrix(em.test_space, em.trial_space,
// domain); it is given that pattern if it has none yet
template < memory::space mem_space >
void assemble(sparse_matrix<mem_space> & A, const ElementMatrices<mem_space> & em, const Domain<mem_space> & domain);

namespace impl {

// fills `out` with the element matrices of a tangent: the 5D quadrature data
// qdata(q, ci, k, cj, m) as an nd::view<const double, 5, mem_space>, or a
// TangentAction.  Storage is reused when the sizes match.  Defined in
// femto/impl/integrate_spmat.hpp (cpu) and .cuh (gpu); the library
// instantiates the dense forms, femto/tangent_action.hpp makes the definitions
// visible for tangent actions
template < Family test_family, DerivedQuantity test_op, Family trial_family, DerivedQuantity trial_op, typename tangent_t >
void element_matrices_into(ElementMatrices<memory::space::cpu> & out,
                           FunctionSpace phi,
                           const tangent_t & tangent,
                           FunctionSpace psi,
                           const Domain<> & domain,
                           const DomainType type);

#ifdef NDARRAY_ENABLE_CUDA
template < Family test_family, DerivedQuantity test_op, Family trial_family, DerivedQuantity trial_op, typename tangent_t >
void element_matrices_into(ElementMatrices<memory::space::gpu> & out,
                           FunctionSpace phi,
                           const tangent_t & tangent,
                           FunctionSpace psi,
                           const Domain<memory::space::gpu> & domain,
                           const DomainType type);
#endif

// sparse matrices are element matrices, assembled
template < Family test_family, DerivedQuantity test_op, Family trial_family, DerivedQuantity trial_op, memory::space mem_space, typename tangent_t >
std::function< void(femto::sparse_matrix<mem_space>&) > integrate_sparse_matrix(
  FunctionSpace phi,
  const tangent_t & qdata,
  FunctionSpace psi,
  const Domain<mem_space> & domain,
  const DomainType type) {
  return [&domain, phi, qdata, psi, type](femto::sparse_matrix<mem_space> & A) {
    // ponytail: one scratch per thread and memory space, reused by every
    // integrate() so a refill does not allocate (and zero) the element
    // matrices again; it stays allocated at the size of the largest matrix
    // integrated.  If that footprint matters, integrate the elements in
    // chunks and assemble each chunk before the next
    static thread_local ElementMatrices<mem_space> em;
    element_matrices_into<test_family, test_op, trial_family, trial_op>(em, phi, qdata, psi, domain, type);
    assemble(A, em, domain);
  };
}

template < uint32_t n, memory::space mem_space, DerivedQuantity test_dq, Family test_f, DerivedQuantity trial_dq, Family trial_f >
std::function< void(femto::sparse_matrix<mem_space>&) > integrate_weighted_integrand(
  const WeightedIntegrand< BasisFunctionOp<test_dq, test_f>, nd::array<double, n, mem_space>, BasisFunctionOp<trial_dq, trial_f> > & integrand,
  const Domain<> & domain,
  const DomainType type) {

  FunctionSpace test_space = integrand.test.function.space;
  FunctionSpace trial_space = integrand.trial.function.space;
  const nd::array<double, n, mem_space> & qdata = integrand.qdata;
  uint32_t gdim = domain.geometry_dimension;

  stack::array<uint32_t, 5> shape5D = {
    qdata.shape[0],
    test_space.components, qshape(test_f, test_dq, gdim),
    trial_space.components, qshape(trial_f, trial_dq, gdim)
  };

  FEMTO_ASSERT(compatible_shapes(qdata.shape, shape5D), "incompatible array shapes");

  nd::view<const double, 5> q5D{qdata.data(), shape5D};
  return integrate_sparse_matrix< test_f, test_dq, trial_f, trial_dq, memory::space::cpu >(test_space, q5D, trial_space, domain, type);

}

// sparse matrices from a tangent action, on either device
template < memory::space mem_space, DerivedQuantity test_dq, Family test_f, typename F, DerivedQuantity trial_dq, Family trial_f >
std::function< void(femto::sparse_matrix<mem_space>&) > integrate_weighted_integrand(
  const WeightedIntegrand< BasisFunctionOp<test_dq, test_f>, TangentAction<F>, BasisFunctionOp<trial_dq, trial_f> > & integrand,
  const Domain<mem_space> & domain,
  const DomainType type) {
  return integrate_sparse_matrix< test_f, test_dq, trial_f, trial_dq, mem_space >(
    integrand.test.function.space, integrand.qdata, integrand.trial.function.space, domain, type);
}

#ifdef NDARRAY_ENABLE_CUDA
template < uint32_t n, DerivedQuantity test_dq, Family test_f, DerivedQuantity trial_dq, Family trial_f >
std::function< void(femto::sparse_matrix<memory::space::gpu>&) > integrate_weighted_integrand(
  const WeightedIntegrand< BasisFunctionOp<test_dq, test_f>, nd::array<double, n, memory::space::gpu>, BasisFunctionOp<trial_dq, trial_f> > & integrand,
  const Domain<memory::space::gpu> & domain,
  const DomainType type) {

  FunctionSpace test_space = integrand.test.function.space;
  FunctionSpace trial_space = integrand.trial.function.space;
  const nd::array<double, n, memory::space::gpu> & qdata = integrand.qdata;
  uint32_t gdim = domain.geometry_dimension;

  stack::array<uint32_t, 5> shape5D = {
    qdata.shape[0],
    test_space.components, qshape(test_f, test_dq, gdim),
    trial_space.components, qshape(trial_f, trial_dq, gdim)
  };

  FEMTO_ASSERT(compatible_shapes(qdata.shape, shape5D), "incompatible array shapes");

  nd::view<const double, 5, memory::space::gpu> q5D{qdata.data(), shape5D};
  return integrate_sparse_matrix< test_f, test_dq, trial_f, trial_dq, memory::space::gpu >(test_space, q5D, trial_space, domain, type);

}
#endif

////////////////////////////////////////////////////////////////////////////////

template < Family family, DerivedQuantity test_op, DerivedQuantity trial_op, memory::space mem_space >
void integrate_sparse_matrix_diagonal(Residual<family, mem_space> & r, FunctionSpace phi, const nd::view<const double, 5> f, FunctionSpace psi, const Domain<> &domain, const DomainType type);

template < uint32_t n, memory::space mem_space, DerivedQuantity test_dq, Family f, DerivedQuantity trial_dq >
nd::array<double,2,mem_space> integrate_weighted_integrand(
  const DiagonalOnly < WeightedIntegrand< BasisFunctionOp<test_dq, f>, nd::array<double, n, mem_space>, BasisFunctionOp<trial_dq, f> > > & integrand,
  const Domain<> & domain,
  const DomainType type) {

  FunctionSpace test_space = integrand.test.function.space;
  FunctionSpace trial_space = integrand.trial.function.space;
  const nd::array<double, n, mem_space> & qdata = integrand.qdata;

  FEMTO_ASSERT(test_space == trial_space, "must have matching test and trial spaces for diag(...)");

  uint32_t gdim = domain.geometry_dimension;

  stack::array<uint32_t, 5> shape5D = {
    qdata.shape[0],
    test_space.components, qshape(f, test_dq, gdim),
    trial_space.components, qshape(f, trial_dq, gdim)
  };

  FEMTO_ASSERT(compatible_shapes(qdata.shape, shape5D), "incompatible array shapes");

  Residual<f, mem_space> output(test_space, domain.mesh);

  nd::view<const double,5> q5D{qdata.data(), shape5D};
  integrate_sparse_matrix_diagonal< f, test_dq, trial_dq, mem_space >(output, test_space, q5D, trial_space, domain, type);

  return output.data;

}

} // namespace impl

////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////

template < typename integrand_t >
auto integrate(const integrand_t & integrand, const DomainWithType<> & d) {

  if constexpr (is_a_1D_ndarray<integrand_t>::value) {
    return impl::integrate_ndarray(integrand, d.domain, d.type);
  } 

  if constexpr (is_a_function_pointer<integrand_t>::value) {
    uint32_t sdim = impl::dimension_of_first_argument(integrand);
    FEMTO_ASSERT(d.domain.mesh.X.data.shape[1] == sdim, "integration function has wrong signature");
    return impl::integrate_function_pointer(integrand, d.domain, d.type);
  } 

  if constexpr (is_a_stdfunction<integrand_t>::value) {
    uint32_t sdim = impl::dimension_of_first_argument(integrand);
    FEMTO_ASSERT(d.domain.mesh.X.data.shape[1] == sdim, "integration function has wrong signature");
    return impl::integrate_stdfunction(integrand, d.domain, d.type);
  } 

  if constexpr (is_a_weighted_integrand<integrand_t>::value) {
    return impl::integrate_weighted_integrand(integrand, d.domain, d.type);
  }

  static_assert(always_true<integrand_t>::value, "error: unsupported integrand type");

}

#ifdef NDARRAY_ENABLE_CUDA
template < typename integrand_t >
auto integrate(const integrand_t & integrand, const DomainWithType<memory::space::gpu> & d) {

  if constexpr (is_a_weighted_integrand<integrand_t>::value) {
    return impl::integrate_weighted_integrand(integrand, d.domain, d.type);
  }

  static_assert(always_true<integrand_t>::value, "error: unsupported integrand type for GPU domain");

}

#endif

// like the sparse matrix form of integrate(), but returns the element
// matrices instead of assembling them: see ElementMatrices for the layout,
// and assemble() for turning them into a sparse matrix
template < uint32_t n, memory::space mem_space, DerivedQuantity test_dq, Family test_f, DerivedQuantity trial_dq, Family trial_f >
ElementMatrices<mem_space> element_integrate(
  const WeightedIntegrand< BasisFunctionOp<test_dq, test_f>, nd::array<double, n, mem_space>, BasisFunctionOp<trial_dq, trial_f> > & integrand,
  const DomainWithType<mem_space> & d) {

  FunctionSpace test_space = integrand.test.function.space;
  FunctionSpace trial_space = integrand.trial.function.space;
  const nd::array<double, n, mem_space> & qdata = integrand.qdata;
  uint32_t gdim = d.domain.geometry_dimension;

  stack::array<uint32_t, 5> shape5D = {
    qdata.shape[0],
    test_space.components, qshape(test_f, test_dq, gdim),
    trial_space.components, qshape(trial_f, trial_dq, gdim)
  };

  FEMTO_ASSERT(compatible_shapes(qdata.shape, shape5D), "incompatible array shapes");

  ElementMatrices<mem_space> em;
  nd::view<const double, 5, mem_space> q5D{qdata.data(), shape5D};
  impl::element_matrices_into< test_f, test_dq, trial_f, trial_dq >(em, test_space, q5D, trial_space, d.domain, d.type);
  return em;

}

template < memory::space mem_space, DerivedQuantity test_dq, Family test_f, typename F, DerivedQuantity trial_dq, Family trial_f >
ElementMatrices<mem_space> element_integrate(
  const WeightedIntegrand< BasisFunctionOp<test_dq, test_f>, TangentAction<F>, BasisFunctionOp<trial_dq, trial_f> > & integrand,
  const DomainWithType<mem_space> & d) {
  ElementMatrices<mem_space> em;
  impl::element_matrices_into< test_f, test_dq, trial_f, trial_dq >(em, integrand.test.function.space, integrand.qdata, integrand.trial.function.space, d.domain, d.type);
  return em;
}



}
