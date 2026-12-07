// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "fm/types/matrix.hpp"

namespace femto {

struct NeoHookeanModel {

  static constexpr auto dim = 3;

  // returns P (PK1 stress)
  __host__ __device__ auto operator()(mat3 du_dX) const {
    mat3 F = Identity<dim>() + du_dX;
    double J = det(F);
    mat3 invFT = transpose(inv(F));
    return (lambda * log(J) - mu) * invFT + mu * F;
  }

  // returns dP
  __host__ __device__ auto jvp(mat3 du_dX, mat3 ddu_dX) const {
    mat3 F = Identity<dim>() + du_dX;
    double J = det(F);
    mat3 invFT = transpose(inv(F));
    return lambda * ddot(invFT, ddu_dX) * invFT + (mu - lambda * log(J)) * dot(invFT, dot(transpose(ddu_dX), invFT)) + mu * ddu_dX;
  }

  // what jvp() needs at a point, without F: 10 values where jac() stores 81,
  // for integrating the stiffness from tangent_action(...) (femto/field.hpp)
  struct Linearization {
    mat3 invFT;
    double logJ;
  };

  __host__ __device__ Linearization linearize(mat3 du_dX) const {
    mat3 F = Identity<dim>() + du_dX;
    return {transpose(inv(F)), log(det(F))};
  }

  // returns dP, the same as jvp(du_dX, ddu_dX) for lin = linearize(du_dX)
  __host__ __device__ mat3 action(const Linearization & lin, mat3 ddu_dX) const {
    const mat3 & invFT = lin.invFT;
    return lambda * ddot(invFT, ddu_dX) * invFT + (mu - lambda * lin.logJ) * dot(invFT, dot(transpose(ddu_dX), invFT)) + mu * ddu_dX;
  }

  // returns dO/dF
  __host__ __device__ auto vjp(mat3 du_dX, mat3 dO_dP) const {
    mat3 F = Identity<dim>() + du_dX;
    double J = det(F);
    mat3 invFT = transpose(inv(F));
    return lambda * ddot(invFT, dO_dP) * invFT + (mu - lambda * log(J)) * dot(invFT, dot(transpose(dO_dP), invFT)) + mu * dO_dP;
  }

  // returns dP/dF
  __host__ __device__ auto jac(mat3 du_dX) const {
    mat3 F = Identity<dim>() + du_dX;
    double logJ = log(det(F));
    mat3 invFT = transpose(inv(F));

    mat< 3,3, mat<3,3> > dP_dF;
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++) {
          for (int l = 0; l < 3; l++) {
            dP_dF[i][j][k][l] = lambda * invFT[i][j] * invFT[k][l] + (mu - lambda * logJ) * invFT[k][j] * invFT[i][l] + mu * (i == k) * (j == l);
          }
        }
      }
    }
    return dP_dF;
  }

  double lambda, mu;

};

} // namespace femto