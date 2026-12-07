// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#include "femto/impl/integrate_spmat.cuh"

namespace femto {

namespace impl {

#define INSTANTIATE(TF, TOP, UF, UOP) \
  template void element_matrices_into<Family::TF, DerivedQuantity::TOP, Family::UF, DerivedQuantity::UOP, nd::view<const double, 5, memory::space::gpu>>( \
    ElementMatrices<memory::space::gpu> &, FunctionSpace, const nd::view<const double, 5, memory::space::gpu> &, FunctionSpace, const Domain<memory::space::gpu> &, const DomainType, const bool, const bool);

INSTANTIATE(H1, VALUE, H1, VALUE)
INSTANTIATE(H1, VALUE, H1, GRAD)
INSTANTIATE(H1, VALUE, Hcurl, VALUE)
INSTANTIATE(H1, VALUE, Hcurl, CURL)
INSTANTIATE(H1, VALUE, DG, VALUE)
INSTANTIATE(H1, VALUE, DG, GRAD)
INSTANTIATE(H1, GRAD, H1, VALUE)
INSTANTIATE(H1, GRAD, H1, GRAD)
INSTANTIATE(H1, GRAD, Hcurl, VALUE)
INSTANTIATE(H1, GRAD, Hcurl, CURL)
INSTANTIATE(H1, GRAD, DG, VALUE)
INSTANTIATE(H1, GRAD, DG, GRAD)

#undef INSTANTIATE

} // namespace impl

} // namespace femto
