// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#include "femto/impl/common.hpp"

#include "femto/domain.hpp"
#include "femto/assert.hpp"
#include "femto/threadpool.hpp"

#include "fm/types/matrix.hpp"
#include "fm/types/vec.hpp"

#include "femto/impl/common.hpp"

#include "misc/for_constexpr.hpp"
#include "misc/timer.hpp"

namespace femto {

namespace impl {

template < Geometry geom, Family family, DerivedQuantity op >
void batched_element_residuals(nd::view<double, 3> R,
                               FunctionSpace space,
                               const Field<Family::H1> & X,
                               const DomainType type,
                               nd::view<const double, 3> f_q,
                               nd::view<const Connection, 2> connectivity,
                               const nd::view<const int> elements,
                               const nd::view<const double, 2> xi,
                               const nd::view<const double, 1> weights) {

  uint32_t num_elements = elements.size();
  if (num_elements == 0) return;

  FiniteElement< geom, family > r_el{space.degree};

  using input_t = std::conditional< 
    op == DerivedQuantity::VALUE, 
    typename FiniteElement< geom, family >::source_type,
    typename FiniteElement< geom, family >::flux_type
  >::type;

  nd::view<input_t, 2> input_q((input_t*)&f_q[0], {f_q.shape[0], f_q.shape[1]});

  constexpr uint32_t gdim = dimension(geom);
  uint32_t qpts_per_element = impl::qpe<geom>(xi.shape[0]);

  using A_type = decltype(weighted_piola_transformation<family, op>(mat<gdim,gdim>{}));

  uint32_t r_components = space.components;
  uint32_t r_nodes_per_element = r_el.num_nodes();
  auto r_shape_fns = [&](){
    if constexpr(op == DerivedQuantity::VALUE) {
      return r_el.evaluate_weighted_shape_functions(xi, weights);
    }  

    if constexpr(op == DerivedQuantity::CURL && family == Family::Hcurl) {
      return r_el.evaluate_weighted_shape_function_curls(xi, weights);
    }  

    if constexpr(op == DerivedQuantity::GRAD && is_scalar_valued(family)) {
      return r_el.evaluate_weighted_shape_function_gradients(xi, weights);
    }  
  }();

  FiniteElement< geom, Family::H1 > X_el{X.degree};
  uint32_t X_components = X.data.shape[1];
  uint32_t X_nodes_per_element = X_el.num_nodes();

  auto X_shape_fn_grads = X_el.evaluate_shape_function_gradients(xi);

  //       When do we need to calculate dX/dxi?
  // 
  //     ❌ : don't need to          ✅ : need to 
  // +---------------------+------+-------+------+----+
  // |                     |  H1  | Hcurl | Hdiv | DG |
  // +---------------------+------+-------+------+----+
  // | isoparametric value |  ❌  |  ❌   |  ❌  | ❌ |
  // +---------------------+------+-------+------+----+
  // | isoparametric deriv |  ❌  |  ❌   |  ❌  | ❌ |
  // +---------------------+------+-------+------+----+
  // |       spatial value |  ✅  |  ✅   |  ✅  | ✅ |
  // +---------------------+------+-------+------+----+
  // |       spatial deriv |  ✅  |  ✅   |  ✅  | ✅ |
  // +---------------------+------+-------+------+----+
  const bool need_to_compute_dX_dxi = (type == DomainType::SPATIAL);

  {

    // for each element with this geometry
    threadpool::block_parallel_for(num_elements, [&](uint32_t istart, uint32_t iend) {

      nd::array< A_type, 1, memory::space::cpu > A_q;
      nd::array< vec<gdim>, 2, memory::space::cpu > dX_dxi_q;
      nd::array<uint32_t, 1, memory::space::cpu> X_ids;
      nd::array<double, 1, memory::space::cpu> X_e;
      nd::array< double, 1, memory::space::cpu > X_scratch;

      if (need_to_compute_dX_dxi) {
        X_ids.resize(X_nodes_per_element);
        X_e.resize(X_nodes_per_element);
        X_scratch.resize({X_el.batch_interpolation_scratch_space(xi)});
        A_q.resize({qpts_per_element});
        dX_dxi_q.resize({X_components, qpts_per_element});
      }

      nd::array<uint32_t, 1, memory::space::cpu> r_ids({r_nodes_per_element});
      nd::array<double, 1, memory::space::cpu> r_e({r_nodes_per_element});
      nd::array< double, 1, memory::space::cpu > r_scratch({r_el.batch_interpolation_scratch_space(xi)});
      nd::array<input_t, 1, memory::space::cpu> input_xi_q({qpts_per_element});

      for (uint32_t i = istart; i < iend; i++) {

        if (need_to_compute_dX_dxi) {

          // figure out which nodal values belong to this element 
          X_el.indices(X.offsets, connectivity(elements(i)).data(), X_ids.data());

          for (int c = 0; c < X_components; c++) {
            for (int j = 0; j < X_nodes_per_element; j++) {
              X_e(j) = X.data(X_ids(j), c);
            }
            X_el.gradient(dX_dxi_q(c), X_e, X_shape_fn_grads, X_scratch.data());
          }

          for (int q = 0; q < qpts_per_element; q++) {
            A_q[q] = weighted_piola_transformation<family, op>(dX_dxi_q, q);
          }

        }

        for (int c = 0; c < r_components; c++) {
          if (need_to_compute_dX_dxi) {
            for (int q = 0; q < qpts_per_element; q++) {
              input_xi_q(q) = fm::dot(A_q[q], input_q(i*qpts_per_element+q, c));
            }
          } else {
            for (int q = 0; q < qpts_per_element; q++) {
              input_xi_q(q) = input_q(i*qpts_per_element+q, c);
            }
          }

          //std::cout << "input_q" << std::endl;
          //print(input_xi_q);

          if constexpr (op == DerivedQuantity::VALUE) {
            r_el.integrate_source(r_e, input_xi_q, r_shape_fns, r_scratch.data());
          } 

          if constexpr (op == DerivedQuantity::GRAD ||
                        op == DerivedQuantity::CURL) {
            r_el.integrate_flux(r_e, input_xi_q, r_shape_fns, r_scratch.data());
          }

          if constexpr (is_vector_valued(family)) {
            r_el.reorient(TransformationType::TransposePhysicalToParent, &connectivity(elements(i), 0), r_e.data()); 
          }

          //std::cout << "r_e" << std::endl;
          //print(r_e);

          for (int j = 0; j < r_nodes_per_element; j++) {
            R(i, c, j) = r_e(j);
          }

        }

      }

    });
  }

}

template < Family family, DerivedQuantity op >
void element_residuals_into(ElementResiduals<memory::space::cpu> & out, FunctionSpace space, const nd::view<const double, 3> f_q, const Domain<> & domain, const DomainType type) {

  uint32_t gdim = domain.geometry_dimension;
  out.space = space;

  uint32_t qoffset = 0;
  foreach_geometry([&](auto geom){
    nd::view<const int> elements = domain.active_elements[geom];
    uint32_t ne = elements.shape[0];
    if (gdim == dimension(geom) && ne > 0) {
      out.R[geom].resize({ne, space.components, FiniteElement<geom, family>{space.degree}.num_nodes()});
      nd::view<const double, 3> integrand_geom = {&f_q(qoffset, 0, 0), {domain.num_qpts[geom], f_q.shape[1], f_q.shape[2]}};
      batched_element_residuals<geom, family, op>(
        out.R[geom], space,
        domain.mesh.X,
        type,
        integrand_geom,
        domain.mesh[geom], elements,
        domain.rule[geom].points, domain.rule[geom].weights
      );
    }
    qoffset += domain.num_qpts[geom];
  });

}

#define INSTANTIATE(family, op) \
template void element_residuals_into< family, op >(ElementResiduals<memory::space::cpu> &, FunctionSpace, const nd::view<const double, 3>, const Domain<> &, const DomainType);

INSTANTIATE(Family::H1, DerivedQuantity::VALUE)
INSTANTIATE(Family::H1, DerivedQuantity::GRAD)
INSTANTIATE(Family::Hcurl, DerivedQuantity::VALUE)
INSTANTIATE(Family::Hcurl, DerivedQuantity::CURL)
INSTANTIATE(Family::DG, DerivedQuantity::VALUE)
INSTANTIATE(Family::DG, DerivedQuantity::GRAD)

#undef INSTANTIATE

} // namespace impl

} // namespace femto
