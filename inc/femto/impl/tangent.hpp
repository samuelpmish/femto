// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// What the element-matrix kernels need from a tangent, in either form: the
// stored 5D array C(q, ci, k, cj, m), or a TangentAction (femto/field.hpp)
// whose functor maps the derivative of a trial function to the flux it
// produces.  Both reduce to one operation, a column of the tangent applied to
// one trial function psi in component cj:
//
//   out(ci, k) = sum_m C(q, ci, k, cj, m) psi(m)

#include <type_traits>

#include "fm/types/vec.hpp"
#include "fm/types/matrix.hpp"

#include "femto/field.hpp"

namespace femto {

namespace impl {

// the type a q-function sees for `components` components of a quantity of
// `shape` entries, with the unit dimensions squeezed out like evaluate()'s
// output: double, vec<shape>, vec<components>, or mat<components, shape>
template < uint32_t components, uint32_t shape >
using tangent_arg_t = std::conditional_t<components == 1 && shape == 1, double,
                      std::conditional_t<components == 1, vec<shape>,
                      std::conditional_t<shape == 1, vec<components>, mat<components, shape>>>>;

// the (c, k) entry of a tangent_arg_t (one of c, k is 0 for the vec forms)
__host__ __device__ inline double & entry(double & x, uint32_t, uint32_t) { return x; }
template < uint32_t n >
__host__ __device__ double & entry(vec<n> & x, uint32_t c, uint32_t k) { return x[c + k]; }
template < uint32_t m, uint32_t n >
__host__ __device__ double & entry(mat<m, n> & x, uint32_t c, uint32_t k) { return x(c, k); }

// the component count of T when it holds quantities of `shape` entries, or 0
// if T is no tangent_arg_t of that shape
template < typename T, uint32_t shape >
struct components_of { static constexpr uint32_t value = 0; };
template < uint32_t shape >
struct components_of< double, shape > { static constexpr uint32_t value = (shape == 1) ? 1 : 0; };
template < uint32_t n, uint32_t shape >
struct components_of< vec<n>, shape > { static constexpr uint32_t value = (shape == 1) ? n : ((n == shape) ? 1 : 0); };
template < uint32_t m, uint32_t n, uint32_t shape >
struct components_of< mat<m, n>, shape > { static constexpr uint32_t value = (n == shape && m > 1 && shape > 1) ? m : 0; };

// the input / output types of a TangentAction's `out_t operator()(uint32_t q, in_t dU) const`
template < typename T >
struct action_signature;
template < typename C, typename R, typename A >
struct action_signature< R (C::*)(uint32_t, A) const > {
  using input = std::decay_t<A>;
  using output = std::decay_t<R>;
};

template < typename F >
using action_input_t = typename action_signature<decltype(&F::operator())>::input;
template < typename F >
using action_output_t = typename action_signature<decltype(&F::operator())>::output;

// for a tangent form and a pair of basis operators on a geometry of dimension
// gdim: the component counts it fixes at compile time (0: runtime, for the
// dense array), and whether it can be used there at all
template < typename tangent_t, uint32_t tq, uint32_t uq >
struct tangent_traits {
  static constexpr bool dense = true;
  static constexpr bool compatible = true;
  static constexpr uint32_t test_components = 0;
  static constexpr uint32_t trial_components = 0;
};

template < typename F, uint32_t tq, uint32_t uq >
struct tangent_traits< TangentAction<F>, tq, uq > {
  static constexpr bool dense = false;
  static constexpr uint32_t test_components = components_of<action_output_t<F>, tq>::value;
  static constexpr uint32_t trial_components = components_of<action_input_t<F>, uq>::value;
  static constexpr bool compatible = (test_components > 0) && (trial_components > 0);
};

// out[ci] = column cj of the tangent at quadrature point q (numbered over the
// whole domain), applied to psi
template < uint32_t tq, uint32_t uq, typename F >
__host__ __device__ void apply_column(const TangentAction<F> & tangent, uint32_t q, uint32_t cj, const vec<uq> & psi, vec<tq> * out) {
  using traits = tangent_traits< TangentAction<F>, tq, uq >;
  action_input_t<F> dU{};
  for (uint32_t m = 0; m < uq; m++) { entry(dU, cj, m) = psi[m]; }
  action_output_t<F> f = tangent.action(q, dU);
  for (uint32_t ci = 0; ci < traits::test_components; ci++) {
    vec<tq> v;
    for (uint32_t k = 0; k < tq; k++) { v[k] = entry(f, ci, k); }
    out[ci] = v;
  }
}

template < uint32_t tq, uint32_t uq, typename view_t >
__host__ __device__ void apply_column(const view_t & C, uint32_t q, uint32_t cj, const vec<uq> & psi, vec<tq> * out) {
  // each out[ci] is built in registers and stored whole: storing its entries
  // one at a time and reading them back as a vector stalls store forwarding
  for (uint32_t ci = 0; ci < C.shape[1]; ci++) {
    vec<tq> v;
    for (uint32_t k = 0; k < tq; k++) {
      double s = 0.0;
      for (uint32_t m = 0; m < uq; m++) { s += C(q, ci, k, cj, m) * psi[m]; }
      v[k] = s;
    }
    out[ci] = v;
  }
}

// A . v and v . A for the piola transformations, which are scalars or matrices
template < typename A_t, uint32_t n >
__host__ __device__ vec<n> left_multiply(const A_t & A, const vec<n> & v) {
  if constexpr (std::is_arithmetic_v<A_t>) { return A * v; } else { return fm::dot(A, v); }
}

template < typename A_t, uint32_t n >
__host__ __device__ vec<n> right_multiply(const vec<n> & v, const A_t & A) {
  if constexpr (std::is_arithmetic_v<A_t>) { return v * A; } else { return fm::dot(v, A); }
}

} // namespace impl

} // namespace femto
