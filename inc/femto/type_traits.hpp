// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>

namespace femto {

template < typename T >
struct always_true {
  static constexpr bool value = true;
};

////////////////////////////////////////////////////////////////////////////////

template < typename T >
struct is_a_1D_ndarray {
  static constexpr bool value = false;
};

template < typename T, memory::space mem_space >
struct is_a_1D_ndarray < nd::array< T, 1, mem_space > >{
  static constexpr bool value = true;
};

template < typename T >
struct is_a_1D_ndview {
  static constexpr bool value = false;
};

template < typename T, memory::space mem_space >
struct is_a_1D_ndview < nd::view< T, 1, mem_space > >{
  static constexpr bool value = true;
};

template < typename T >
struct is_ndarray {
  static constexpr bool value = false;
};

template < typename T, uint32_t n, memory::space mem_space >
struct is_ndarray< nd::array<T, n, mem_space> > {
  static constexpr bool value = true;
};

////////////////////////////////////////////////////////////////////////////////

template < typename T >
struct is_a_function_pointer {
  static constexpr bool value = false;
};

template < typename return_type, typename ... argument_types >
struct is_a_function_pointer < return_type (*)(argument_types ...) >{
  static constexpr bool value = true;
};

template < typename T >
struct is_a_stdfunction {
  static constexpr bool value = false;
};

template < typename return_type, typename ... argument_types >
struct is_a_stdfunction < std::function< return_type(argument_types ...) > >{
  static constexpr bool value = true;
};

////////////////////////////////////////////////////////////////////////////////

template < typename T >
struct is_a_weighted_integrand {
  static constexpr bool value = false;
};

template < typename T1, typename T2, typename T3 >
struct is_a_weighted_integrand < WeightedIntegrand< T1, T2, T3 > >{
  static constexpr bool value = true;
};

template < typename T1, typename T2, typename T3 >
struct is_a_weighted_integrand < DiagonalOnly< WeightedIntegrand< T1, T2, T3 > > >{
  static constexpr bool value = true;
};

template < typename T1, typename T2, typename T3 >
struct is_a_weighted_integrand < SymmetricOnly< WeightedIntegrand< T1, T2, T3 > > >{
  static constexpr bool value = true;
};

}
