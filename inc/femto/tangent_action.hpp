// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Include this to integrate sparse matrices from a tangent_action(f) (see
// femto/field.hpp): the element-matrix kernels are templates over f's type,
// so they are compiled where f is defined.  The gpu kernels need a CUDA
// translation unit (.cu); a C++ one gets the cpu kernels only.

#include "femto/integrate.hpp"
#include "femto/impl/integrate_spmat.hpp"

#ifdef __CUDACC__
#include "femto/impl/integrate_spmat.cuh"
#endif
