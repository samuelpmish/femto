// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#include "femto/impl/integrate_spmat.cuh"

namespace femto {

namespace impl {

#define INSTANTIATE(TF, TOP, UF, UOP) \
  template void element_matrices_into<Family::TF, DerivedQuantity::TOP, Family::UF, DerivedQuantity::UOP, nd::view<const double, 5, memory::space::gpu>>( \
    ElementMatrices<memory::space::gpu> &, FunctionSpace, const nd::view<const double, 5, memory::space::gpu> &, FunctionSpace, const Domain<memory::space::gpu> &, const DomainType, const bool, const bool);

INSTANTIATE(Hcurl, VALUE, H1, VALUE)
INSTANTIATE(Hcurl, VALUE, H1, GRAD)
INSTANTIATE(Hcurl, VALUE, Hcurl, VALUE)
INSTANTIATE(Hcurl, VALUE, Hcurl, CURL)
INSTANTIATE(Hcurl, VALUE, DG, VALUE)
INSTANTIATE(Hcurl, VALUE, DG, GRAD)
INSTANTIATE(Hcurl, CURL, H1, VALUE)
INSTANTIATE(Hcurl, CURL, H1, GRAD)
INSTANTIATE(Hcurl, CURL, Hcurl, VALUE)
INSTANTIATE(Hcurl, CURL, Hcurl, CURL)
INSTANTIATE(Hcurl, CURL, DG, VALUE)
INSTANTIATE(Hcurl, CURL, DG, GRAD)

#undef INSTANTIATE

} // namespace impl

} // namespace femto
