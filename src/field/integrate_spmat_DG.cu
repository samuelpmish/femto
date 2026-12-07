// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#include "femto/impl/integrate_spmat.cuh"

namespace femto {

namespace impl {

#define INSTANTIATE(TF, TOP, UF, UOP) \
  template void element_matrices_into<Family::TF, DerivedQuantity::TOP, Family::UF, DerivedQuantity::UOP, nd::view<const double, 5, memory::space::gpu>>( \
    ElementMatrices<memory::space::gpu> &, FunctionSpace, const nd::view<const double, 5, memory::space::gpu> &, FunctionSpace, const Domain<memory::space::gpu> &, const DomainType, const bool, const bool);

INSTANTIATE(DG, VALUE, H1, VALUE)
INSTANTIATE(DG, VALUE, H1, GRAD)
INSTANTIATE(DG, VALUE, Hcurl, VALUE)
INSTANTIATE(DG, VALUE, Hcurl, CURL)
INSTANTIATE(DG, VALUE, DG, VALUE)
INSTANTIATE(DG, VALUE, DG, GRAD)
INSTANTIATE(DG, GRAD, H1, VALUE)
INSTANTIATE(DG, GRAD, H1, GRAD)
INSTANTIATE(DG, GRAD, Hcurl, VALUE)
INSTANTIATE(DG, GRAD, Hcurl, CURL)
INSTANTIATE(DG, GRAD, DG, VALUE)
INSTANTIATE(DG, GRAD, DG, GRAD)

#undef INSTANTIATE

} // namespace impl

} // namespace femto
