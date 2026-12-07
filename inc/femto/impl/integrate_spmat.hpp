// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Element matrices on the cpu, by columns: column (J, cj) of an element matrix
// is the residual of the flux that trial function J (in component cj)
// produces, so for each one the tangent is applied to psi_J at every
// quadrature point (apply_column, femto/impl/tangent.hpp) and the resulting
// fluxes are integrated against the test basis with the element's own
// integrate_flux / integrate_source, sum-factorized on tensor-product
// elements.  Working by columns rather than rows is what lets the tangent be
// given as an action (it maps trial derivatives to fluxes) as well as a stored
// array.

#include "femto/impl/common.hpp"
#include "femto/impl/tangent.hpp"
#include "femto/impl/test_shape_functions.hpp"

#include "femto/domain.hpp"
#include "femto/assert.hpp"
#include "femto/threadpool.hpp"

namespace femto {

namespace impl {

template < Geometry geom,
           Family test_family,
           DerivedQuantity test_op,
           Family trial_family,
           DerivedQuantity trial_op,
           typename tangent_t >
void batched_element_matrices(nd::view<double, 3> K_e,
                              nd::view<uint32_t, 2> test_ids_out,
                              nd::view<uint32_t, 2> trial_ids_out,
                              const tangent_t & tangent,
                              uint32_t qoffset,
                              FunctionSpace test_space,
                              FunctionSpace trial_space,
                              GeometryInfo test_offsets,
                              GeometryInfo trial_offsets,
                              const Field<Family::H1> & X,
                              const DomainType type,
                              nd::view<const Connection, 2> connectivity,
                              const nd::view<const int> elements,
                              const nd::view<const double, 2> xi,
                              const nd::view<const double, 1> weights) {

  constexpr uint32_t gdim = dimension(geom);
  constexpr uint32_t tq = qshape(test_family, test_op, gdim);
  constexpr uint32_t uq = qshape(trial_family, trial_op, gdim);

  // dU = psi . trialA is the trial derivative in physical coordinates, and
  // testA . flux pulls the physical flux back to the parent element, weighted
  using trial_Atype = decltype(piola_transformation<trial_family, trial_op>(mat<gdim, gdim>{}));
  using test_Atype = decltype(weighted_piola_transformation<test_family, test_op>(mat<gdim, gdim>{}));

  FiniteElement< geom, Family::H1 > X_el{X.degree};
  FiniteElement< geom, test_family > test_el{test_space.degree};
  FiniteElement< geom, trial_family > trial_el{trial_space.degree};

  uint32_t num_elements = elements.size();
  uint32_t NCt = test_space.components;
  uint32_t NCu = trial_space.components;
  uint32_t NNt = test_el.num_nodes();
  uint32_t NNu = trial_el.num_nodes();
  uint32_t qpts_per_element = impl::qpe<geom>(xi.shape[0]);

  // test functions, weighted, in the layout integrate_flux / integrate_source expect
  auto phi_wt = [&]() {
    if constexpr (test_op == DerivedQuantity::VALUE) {
      return test_el.evaluate_weighted_shape_functions(xi, weights);
    }

    if constexpr (test_op == DerivedQuantity::CURL && test_family == Family::Hcurl) {
      return test_el.evaluate_weighted_shape_function_curls(xi, weights);
    }

    if constexpr (test_op == DerivedQuantity::GRAD && is_scalar_valued(test_family)) {
      return test_el.evaluate_weighted_shape_function_gradients(xi, weights);
    }
  }();

  // trial functions: for tensor-product elements this tabulates only the 1D
  // factors, and each shape function is reconstructed on demand
  auto trial_shape_fns = evaluate_test_shape_functions<geom, trial_family, trial_op>(trial_el, xi);
  constexpr uint32_t trial_shape_rank = array_rank<decltype(trial_shape_fns)>::value;
  nd::view<double, trial_shape_rank> psi_table(trial_shape_fns.data(), trial_shape_fns.shape);

  // number of quadrature points per direction, for the tensor-product tables
  uint32_t q1D = 1;
  if constexpr (geom == Geometry::Quadrilateral) {
    while (q1D * q1D < qpts_per_element) { q1D++; }
  } else if constexpr (geom == Geometry::Hexahedron) {
    while (q1D * q1D * q1D < qpts_per_element) { q1D++; }
  }

  uint32_t X_components = X.data.shape[1];
  uint32_t X_nodes_per_element = X_el.num_nodes();
  auto X_shape_fn_grads = X_el.evaluate_shape_function_gradients(xi);

  // isoparametric tangents are already in parent coordinates, so dX/dxi is
  // only needed on spatial domains
  const bool spatial = (type == DomainType::SPATIAL);

  threadpool::block_parallel_for(num_elements, [&](uint32_t e_start, uint32_t e_end) {

    nd::array<trial_Atype, 1, memory::space::cpu> trialA_q;
    nd::array<test_Atype, 1, memory::space::cpu> testA_q;
    nd::array<vec<gdim>, 2, memory::space::cpu> dX_dxi_q;
    nd::array<uint32_t, 1, memory::space::cpu> X_ids;
    nd::array<double, 1, memory::space::cpu> X_e;
    nd::array<double, 1, memory::space::cpu> X_scratch;

    nd::array<double, 1, memory::space::cpu> test_scratch({test_el.batch_interpolation_scratch_space(xi)});
    nd::array<vec<tq>, 2, memory::space::cpu> flux({NCt, qpts_per_element});
    nd::array<vec<tq>, 1, memory::space::cpu> column({NCt});
    nd::array<int8_t, 1, memory::space::cpu> transformation({NNu});
    nd::array<double, 1, memory::space::cpu> r_e({NNt});

    if (spatial) {
      trialA_q.resize({qpts_per_element});
      testA_q.resize({qpts_per_element});
      dX_dxi_q.resize({X_components, qpts_per_element});
      X_ids.resize(X_nodes_per_element);
      X_e.resize(X_nodes_per_element);
      X_scratch.resize({X_el.batch_interpolation_scratch_space(xi)});
    }

    for (uint32_t e = e_start; e < e_end; e++) {
      const Connection * conn = connectivity(elements(e)).data();

      if (spatial) {
        X_el.indices(X.offsets, conn, X_ids.data());
        for (uint32_t c = 0; c < X_components; c++) {
          for (uint32_t j = 0; j < X_nodes_per_element; j++) { X_e(j) = X.data(X_ids(j), c); }
          X_el.gradient(dX_dxi_q(c), X_e, X_shape_fn_grads, X_scratch.data());
        }
        for (uint32_t q = 0; q < qpts_per_element; q++) {
          trialA_q[q] = piola_transformation<trial_family, trial_op>(dX_dxi_q, q);
          testA_q[q] = weighted_piola_transformation<test_family, test_op>(dX_dxi_q, q);
        }
      }

      test_el.indices(test_offsets, conn, &test_ids_out(e, 0));
      trial_el.indices(trial_offsets, conn, &trial_ids_out(e, 0));

      if constexpr (is_vector_valued(trial_family)) {
        trial_el.reorient(TransformationType::TransposePhysicalToParent, conn, transformation.data());
      }

      for (uint32_t J = 0; J < NNu; J++) {
        for (uint32_t cj = 0; cj < NCu; cj++) {

          for (uint32_t q = 0; q < qpts_per_element; q++) {
            vec<uq> psi = load_reoriented_test_shape<geom, trial_family, trial_op, uq>(
              psi_table, trial_space.degree, q1D, q, J, transformation[J]);
            if (spatial) { psi = right_multiply(psi, trialA_q[q]); }

            apply_column<tq, uq>(tangent, qoffset + e * qpts_per_element + q, cj, psi, column.data());

            for (uint32_t ci = 0; ci < NCt; ci++) {
              flux(ci, q) = spatial ? left_multiply(testA_q[q], column[ci]) : column[ci];
            }
          }

          for (uint32_t ci = 0; ci < NCt; ci++) {
            if constexpr (test_op == DerivedQuantity::VALUE) {
              test_el.integrate_source(r_e, flux(ci), phi_wt, test_scratch.data());
            } else {
              test_el.integrate_flux(r_e, flux(ci), phi_wt, test_scratch.data());
            }

            if constexpr (is_vector_valued(test_family)) {
              test_el.reorient(TransformationType::TransposePhysicalToParent, conn, r_e.data());
            }

            for (uint32_t I = 0; I < NNt; I++) {
              K_e(e, ci * NCu + cj, I * NNu + J) = r_e(I);
            }
          }
        }
      }
    }

  });

}

template < Family test_family, DerivedQuantity test_op, Family trial_family, DerivedQuantity trial_op, typename tangent_t >
void element_matrices_into(ElementMatrices<memory::space::cpu> & out,
                           FunctionSpace phi,
                           const tangent_t & tangent,
                           FunctionSpace psi,
                           const Domain<> & domain,
                           const DomainType type) {

  // dofs are numbered over the whole mesh, quadrature data over the domain
  uint32_t gdim = domain.mesh.geometry_dimension;
  uint32_t domain_gdim = domain.geometry_dimension;

  GeometryInfo counts = domain.mesh.geometry_counts();
  GeometryInfo test_offsets = scan(interior_nodes_per_geom(phi, gdim) * counts);
  GeometryInfo trial_offsets = scan(interior_nodes_per_geom(psi, gdim) * counts);

  out.test_space = phi;
  out.trial_space = psi;

  uint32_t qoffset = 0;
  foreach_geometry([&](auto geom) {
    nd::view<const int> elements = domain.active_elements[geom];
    uint32_t ne = elements.size();
    if (domain_gdim == dimension(geom) && ne > 0) {
      constexpr uint32_t tq = qshape(test_family, test_op, dimension(geom));
      constexpr uint32_t uq = qshape(trial_family, trial_op, dimension(geom));
      using traits = tangent_traits<tangent_t, tq, uq>;
      if constexpr (traits::compatible) {
        FEMTO_ASSERT(traits::dense || (traits::test_components == phi.components && traits::trial_components == psi.components),
                     "tangent action's input / output types do not match the basis functions' components");

        FiniteElement<geom, test_family> test_el{phi.degree};
        FiniteElement<geom, trial_family> trial_el{psi.degree};
        out.K[geom].resize({ne, phi.components * psi.components, test_el.num_nodes() * trial_el.num_nodes()});
        out.test_ids[geom].resize({ne, test_el.num_nodes()});
        out.trial_ids[geom].resize({ne, trial_el.num_nodes()});

        batched_element_matrices<geom, test_family, test_op, trial_family, trial_op>(
          out.K[geom], out.test_ids[geom], out.trial_ids[geom],
          tangent, qoffset, phi, psi,
          test_offsets, trial_offsets, domain.mesh.X, type,
          domain.mesh[geom], elements,
          domain.rule[geom].points, domain.rule[geom].weights
        );
      } else {
        FEMTO_ERROR("tangent action's input / output types do not fit this element geometry");
      }

      qoffset += domain.num_qpts[geom];
    }
  });
}

} // namespace impl

} // namespace femto
