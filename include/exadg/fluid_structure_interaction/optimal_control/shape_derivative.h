/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program. If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_OPTIMAL_CONTROL_SHAPE_DERIVATIVE_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_OPTIMAL_CONTROL_SHAPE_DERIVATIVE_H_

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/numerics/vector_tools_interpolate.h>

// ExaDG
#include <exadg/fluid_structure_interaction/single_field_solvers/fluid.h>
#include <exadg/grid/calculate_characteristic_element_length.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_coupled.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/continuity_penalty_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/divergence_penalty_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/viscous_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/weak_boundary_conditions.h>
#include <exadg/incompressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/operators/interior_penalty_parameter.h>

#include <array>
#include <functional>
#include <iomanip>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ExaDG
{
namespace FSI
{
namespace OptimalControl
{
/*
 * Shape derivatives of the discrete fluid step with respect to the grid (implicit geometry).
 *
 * The grid at t_{n+1} is x = X + d with the displacement d of the grid-deformation (ALE) problem.
 * A perturbation dx of the grid moves the basis functions with the grid (material derivative):
 * the dof values of all fields are kept, and every form a(u, v; x) changes only through the
 * geometry, d(dx) = div(dx) dx, d(grad phi) = -grad(phi) grad(dx), and on faces
 * d(ds) = div_Gamma(dx) ds and d(n) = -grad(dx)^T n + (n . grad(dx)^T n) n.
 *
 * The analytic derivatives of the forms are implemented term by term. Each one is verified
 * against the central difference of the corresponding operator of ExaDG on the grid moved by
 * +- eps dx (no solve involved: the difference quotient is deterministic), see verify().
 *
 * The perturbation dx is a field of the displacement space of the grid-deformation problem; in
 * the fluid operators it is represented in the (continuous-in-value) DG velocity space by the
 * difference of the grid coordinates, which is exact as long as the degree of the grid mapping
 * does not exceed the velocity degree.
 */
template<int dim, typename Number>
class FluidShapeDerivative
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;
  typedef dealii::FEEvaluation<dim, -1, 0, dim, Number>      CellIntegrator;
  typedef dealii::FEEvaluation<dim, -1, 0, 1, Number>        CellIntegratorP;
  typedef dealii::FEFaceEvaluation<dim, -1, 0, dim, Number>  FaceIntegratorU;
  typedef dealii::FEFaceEvaluation<dim, -1, 0, 1, Number>    FaceIntegratorP;
  typedef dealii::VectorizedArray<Number>                    scalar;
  typedef dealii::Tensor<1, dim, scalar>                     vector;
  typedef dealii::Tensor<2, dim, scalar>                     tensor;
  typedef dealii::MatrixFree<dim, Number>                    MatrixFree;
  typedef std::pair<unsigned int, unsigned int>              Range;
  typedef std::function<void(MatrixFree const &, VectorType &, VectorType const &, Range const &)>
    LoopFunction;

  FluidShapeDerivative(std::shared_ptr<SolverFluid<dim, Number>>             fluid_in,
                       std::shared_ptr<IncNS::BoundaryDescriptor<dim> const> bc_in,
                       MPI_Comm const &                                      comm)
    : fluid(fluid_in),
      bc(bc_in),
      mpi_comm(comm),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0)
  {
  }

  /*
   * Grid motion: the current grid (displacement d0 of the grid-deformation problem) is the
   * reference point; move(dx, eps) sets d0 + eps dx, restore() returns to d0. All operators that
   * depend on the grid are updated (MatrixFree mapping data, SIPG penalty parameter, inverse mass,
   * grid velocity). The divergence and continuity penalty parameters are kept (they are updated
   * by the time integrator only).
   */
  void
  move(VectorType const & dx, double const eps) const
  {
    VectorType d(fluid->ale_mapping->get_displacement());
    d.add(eps, dx);
    set_grid(d);
  }

  void
  restore() const
  {
    set_grid(fluid->ale_mapping->get_displacement());
  }

  /*
   * Perturbation dx of the grid represented in the fluid velocity space (grid coordinates, affine
   * in the displacement: exact). The grid is moved by s dx with a small s (no inverted cells).
   */
  void
  grid_perturbation_velocity_space(VectorType & dX, VectorType const & dx) const
  {
    auto const & dof_handler_u = fluid->pde_operator->get_dof_handler_u();
    VectorType   x0, x1;
    fluid->pde_operator->initialize_vector_velocity(x0);
    fluid->pde_operator->initialize_vector_velocity(x1);
    double const s = small_step(dx);
    fluid->ale_mapping->fill_grid_coordinates_vector(x0, dof_handler_u);
    move(dx, s);
    fluid->ale_mapping->fill_grid_coordinates_vector(x1, dof_handler_u);
    restore();
    dX = x1;
    dX.add(-1.0, x0);
    dX *= 1.0 / s;
  }

  /*
   * Smooth test perturbation of the grid: interpolation of an analytic field into the
   * displacement space. It vanishes on the bounding box of the domain (as the grid motion of the
   * ALE problem on the outer boundaries) and moves all interior boundaries, the interface included.
   */
  void
  smooth_test_perturbation(VectorType & dx, double const amplitude) const
  {
    auto const &       dof_handler = fluid->ale_mapping->get_displacement_dof_handler();
    dealii::Point<dim> lo, hi;
    for(unsigned int d = 0; d < dim; ++d)
      lo[d] = std::numeric_limits<double>::max(), hi[d] = -lo[d];
    for(auto const & cell : dof_handler.get_triangulation().active_cell_iterators())
      if(cell->is_locally_owned())
        for(auto const v : cell->vertex_indices())
          for(unsigned int d = 0; d < dim; ++d)
          {
            lo[d] = std::min(lo[d], cell->vertex(v)[d]);
            hi[d] = std::max(hi[d], cell->vertex(v)[d]);
          }
    for(unsigned int d = 0; d < dim; ++d)
    {
      lo[d] = dealii::Utilities::MPI::min(lo[d], mpi_comm);
      hi[d] = dealii::Utilities::MPI::max(hi[d], mpi_comm);
    }

    dx.reinit(fluid->ale_mapping->get_displacement());
    dealii::FunctionFromFunctionObjects<dim, Number>               function(dim);
    std::vector<std::function<Number(dealii::Point<dim> const &)>> parts(dim);
    for(unsigned int d = 0; d < dim; ++d)
      parts[d] = [d, amplitude, lo, hi](dealii::Point<dim> const & x) {
        double value = 1.0;
        for(unsigned int e = 0; e < dim; ++e)
          value *= std::sin(3.0 + 7.0 * (d + 1) * x[e] + 2.0 * e) * 4.0 * (x[e] - lo[e]) *
                   (hi[e] - x[e]) / ((hi[e] - lo[e]) * (hi[e] - lo[e]));
        return Number(amplitude * value);
      };
    function.set_function_values(parts);
    dealii::VectorTools::interpolate(dof_handler, function, dx);
  }

  /*
   * Central difference of a grid-dependent operator, (A(x + eps dx) - A(x - eps dx)) / (2 eps),
   * the operator given as a function that fills dst on the current grid.
   */
  void
  central_difference(VectorType &                              dst,
                     std::function<void(VectorType &)> const & op,
                     VectorType const &                        dx,
                     double const                              eps) const
  {
    VectorType plus, minus;
    move(dx, eps);
    op(plus);
    move(dx, -eps);
    op(minus);
    restore();
    dst = plus;
    dst.add(-1.0, minus);
    dst *= 0.5 / eps;
  }

  /*
   * Mass term: d/dx (M(x) u)_i [dX] = int u . phi_i div(dX) dx.
   */
  void
  mass_derivative(VectorType & dst, VectorType const & u, VectorType const & dX) const
  {
    auto const &       matrix_free = fluid->pde_operator->get_matrix_free();
    unsigned int const dof_index   = fluid->pde_operator->get_dof_index_velocity();
    unsigned int const quad_index  = fluid->pde_operator->get_quad_index_velocity_standard();

    fluid->pde_operator->initialize_vector_velocity(dst);
    CellIntegrator phi(matrix_free, dof_index, quad_index);
    CellIntegrator phi_x(matrix_free, dof_index, quad_index);
    for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
    {
      phi.reinit(cell);
      phi_x.reinit(cell);
      phi.gather_evaluate(u, dealii::EvaluationFlags::values);
      phi_x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
      for(unsigned int q = 0; q < phi.n_q_points; ++q)
        phi.submit_value(phi.get_value(q) * trace(phi_x.get_gradient(q)), q);
      phi.integrate_scatter(dealii::EvaluationFlags::values, dst);
    }
    dst.compress(dealii::VectorOperation::add);
  }

  /*
   * Derivative of the area-weighted normal (Nanson): d(n ds) = (div(dx) I - grad(dx)^T) n ds. It
   * contains only tangential derivatives of dx, hence it is single-valued on interior faces.
   */
  static vector
  nanson(tensor const & G, vector const & n)
  {
    vector N = trace(G) * n;
    N -= transpose(G) * n;
    return N;
  }

  /*
   * Pressure gradient term (weak form, central flux), rows: velocity test functions,
   *   G(p)_v = -int p div(v) dx + sum_F int {p} [v . n] ds (+ boundary terms with the BC of ExaDG).
   * Cell: d(-p div(v) dx) = -p (div(dx) I - grad(dx)^T) : grad(v) dx. Faces: n ds -> d(n ds).
   */
  void
  gradient_derivative(VectorType &       dst,
                      VectorType const & p,
                      VectorType const & dX,
                      double const       time) const
  {
    auto const &       param = fluid->pde_operator->get_parameters();
    unsigned int const du    = dof_u();
    unsigned int const dp    = dof_p();
    unsigned int const qi    = quad();
    AssertThrow(param.gradp_integrated_by_parts and
                  param.gradp_formulation == IncNS::FormulationPressureGradientTerm::Weak,
                dealii::ExcMessage("Shape derivative: weak pressure gradient term only."));
    bool const use_bc = param.gradp_use_boundary_data;

    LoopFunction cell =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        CellIntegrator  v(mf, du, qi), x(mf, du, qi);
        CellIntegratorP pr(mf, dp, qi);
        for(unsigned int c = range.first; c < range.second; ++c)
        {
          v.reinit(c), x.reinit(c), pr.reinit(c);
          pr.gather_evaluate(src, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          for(unsigned int q = 0; q < v.n_q_points; ++q)
            v.submit_gradient(-pr.get_value(q) * cofactor_derivative(x.get_gradient(q)), q);
          v.integrate_scatter(dealii::EvaluationFlags::gradients, dst);
        }
      };
    LoopFunction face =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        FaceIntegratorU v_m(mf, true, du, qi), v_p(mf, false, du, qi), x(mf, true, du, qi);
        FaceIntegratorP p_m(mf, true, dp, qi), p_p(mf, false, dp, qi);
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          v_m.reinit(f), v_p.reinit(f), x.reinit(f), p_m.reinit(f), p_p.reinit(f);
          p_m.gather_evaluate(src, dealii::EvaluationFlags::values);
          p_p.gather_evaluate(src, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          for(unsigned int q = 0; q < x.n_q_points; ++q)
          {
            vector const flux = 0.5 * (p_m.get_value(q) + p_p.get_value(q)) *
                                nanson(x.get_gradient(q), x.normal_vector(q));
            v_m.submit_value(flux, q);
            v_p.submit_value(-flux, q);
          }
          v_m.integrate_scatter(dealii::EvaluationFlags::values, dst);
          v_p.integrate_scatter(dealii::EvaluationFlags::values, dst);
        }
      };
    LoopFunction boundary = [&](MatrixFree const & mf,
                                VectorType &       dst,
                                VectorType const & src,
                                Range const &      range) {
      FaceIntegratorU v(mf, true, du, qi), x(mf, true, du, qi);
      FaceIntegratorP pr(mf, true, dp, qi);
      for(unsigned int f = range.first; f < range.second; ++f)
      {
        v.reinit(f), x.reinit(f), pr.reinit(f);
        pr.gather_evaluate(src, dealii::EvaluationFlags::values);
        x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
        auto const id   = mf.get_boundary_id(f);
        auto const type = bc->pressure->get_boundary_type(id);
        for(unsigned int q = 0; q < x.n_q_points; ++q)
        {
          scalar const value_m = IncNS::calculate_interior_value(q, pr, OperatorType::full);
          scalar const value_p =
            use_bc ? IncNS::calculate_exterior_value<dim, Number>(
                       value_m, q, pr, OperatorType::full, type, id, bc->pressure, time, 1.0) :
                     value_m;
          v.submit_value(0.5 * (value_m + value_p) * nanson(x.get_gradient(q), x.normal_vector(q)),
                         q);
        }
        v.integrate_scatter(dealii::EvaluationFlags::values, dst);
      }
    };

    fluid->pde_operator->initialize_vector_velocity(dst);
    run_loop(cell, face, boundary, dst, p, dX);
  }

  /*
   * Velocity divergence term (weak form, central flux), rows: pressure test functions,
   *   D(u)_q = -int u . grad(q) dx + sum_F int {u} . n [q] ds (+ boundary terms).
   * Cell: d(-u . grad(q) dx) = -grad(q) . (div(dx) u - grad(dx) u) dx. Faces: n ds -> d(n ds).
   */
  void
  divergence_derivative(VectorType &       dst,
                        VectorType const & u,
                        VectorType const & dX,
                        double const       time) const
  {
    auto const &       param = fluid->pde_operator->get_parameters();
    unsigned int const du    = dof_u();
    unsigned int const dp    = dof_p();
    unsigned int const qi    = quad();
    AssertThrow(param.divu_integrated_by_parts and
                  param.divu_formulation == IncNS::FormulationVelocityDivergenceTerm::Weak,
                dealii::ExcMessage("Shape derivative: weak velocity divergence term only."));
    bool const use_bc = param.divu_use_boundary_data;

    LoopFunction cell =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        CellIntegrator  vel(mf, du, qi), x(mf, du, qi);
        CellIntegratorP pr(mf, dp, qi);
        for(unsigned int c = range.first; c < range.second; ++c)
        {
          vel.reinit(c), x.reinit(c), pr.reinit(c);
          vel.gather_evaluate(src, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          for(unsigned int q = 0; q < pr.n_q_points; ++q)
          {
            tensor const G = x.get_gradient(q);
            vector const w = vel.get_value(q);
            pr.submit_gradient(-(trace(G) * w - G * w), q);
          }
          pr.integrate_scatter(dealii::EvaluationFlags::gradients, dst);
        }
      };
    LoopFunction face =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        FaceIntegratorU u_m(mf, true, du, qi), u_p(mf, false, du, qi), x(mf, true, du, qi);
        FaceIntegratorP p_m(mf, true, dp, qi), p_p(mf, false, dp, qi);
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          u_m.reinit(f), u_p.reinit(f), x.reinit(f), p_m.reinit(f), p_p.reinit(f);
          u_m.gather_evaluate(src, dealii::EvaluationFlags::values);
          u_p.gather_evaluate(src, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          for(unsigned int q = 0; q < x.n_q_points; ++q)
          {
            scalar const flux = (0.5 * (u_m.get_value(q) + u_p.get_value(q))) *
                                nanson(x.get_gradient(q), x.normal_vector(q));
            p_m.submit_value(flux, q);
            p_p.submit_value(-flux, q);
          }
          p_m.integrate_scatter(dealii::EvaluationFlags::values, dst);
          p_p.integrate_scatter(dealii::EvaluationFlags::values, dst);
        }
      };
    LoopFunction boundary =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        FaceIntegratorU vel(mf, true, du, qi), x(mf, true, du, qi);
        FaceIntegratorP pr(mf, true, dp, qi);
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          vel.reinit(f), x.reinit(f), pr.reinit(f);
          vel.gather_evaluate(src, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          auto const id   = mf.get_boundary_id(f);
          auto const type = bc->velocity->get_boundary_type(id);
          for(unsigned int q = 0; q < x.n_q_points; ++q)
          {
            vector const value_m = IncNS::calculate_interior_value(q, vel, OperatorType::full);
            vector const value_p =
              use_bc ? IncNS::calculate_exterior_value<dim, Number>(
                         value_m, q, vel, OperatorType::full, type, id, bc->velocity, time) :
                       value_m;
            pr.submit_value((0.5 * (value_m + value_p)) *
                              nanson(x.get_gradient(q), x.normal_vector(q)),
                            q);
          }
          pr.integrate_scatter(dealii::EvaluationFlags::values, dst);
        }
      };

    fluid->pde_operator->initialize_vector_pressure(dst);
    run_loop(cell, face, boundary, dst, u, dX);
  }

  /*
   * Derivative of the cell-wise SIPG penalty parameter surface/volume of ExaDG
   * (IP::calculate_penalty_parameter): d(volume) = int div(dx) dx, d(surface) = int div_Gamma(dx)
   * ds (boundary faces weighted 1, interior faces 1/2). Same quadrature and mapping as ExaDG;
   * filled for the locally owned and ghost cell batches as the penalty parameter itself.
   */
  void
  penalty_parameter_derivative(dealii::AlignedVector<scalar> & tau,
                               dealii::AlignedVector<scalar> & dtau,
                               VectorType const &              dX) const
  {
    PenaltyGeometry const & pg = penalty_geometry();
    unsigned int const      n  = pg.n_batches;
    tau.resize(n);
    dtau.resize(n);
    dX.update_ghost_values();
    for(unsigned int e = 0; e < pg.batch.size(); ++e)
    {
      double                                  d     = 0.0;
      double const *                          c     = &pg.coefficients[e * pg.n_dofs];
      dealii::types::global_dof_index const * index = &pg.dof_indices[e * pg.n_dofs];
      for(unsigned int j = 0; j < pg.n_dofs; ++j)
        d += c[j] * dX(index[j]);
      tau[pg.batch[e]][pg.lane[e]]  = pg.tau[e];
      dtau[pg.batch[e]][pg.lane[e]] = d;
    }
    dX.zero_out_ghost_values();
  }

  /*
   * Viscous term (SIPG, divergence or Laplace formulation, constant viscosity), rows: velocity test
   * functions. With F(A) = A + A^T (divergence) or A (Laplace) and the ExaDG fluxes
   *   cell:  int nu F(grad u) : grad v dx,
   *   faces: int T_g(J, n) : grad v^- ds + int T_g(J, n) : grad v^+ ds - int f . [v] ds,
   *          f = nu {F(grad u) n} - nu tau P(J, n),  J = u^- - u^+,
   * the material derivative replaces grad(w) -> -grad(w) grad(dx) for w = u, v (each side with the
   * gradient of dx of its own cell), dx -> div(dx) dx, ds -> div_Gamma(dx) ds,
   * n -> dn = -grad(dx)^T n + (n . grad(dx) n) n, and tau -> dtau. The penalty parameter
   * tau = max(tau^-, tau^+) factor is not differentiable where tau^- = tau^+: there the mean of the
   * one-sided derivatives is taken (the limit of the central difference), or with one_sided the
   * directional derivative in direction +dx, max(dtau^-, dtau^+).
   */
  void
  viscous_derivative(VectorType &       dst,
                     VectorType const & u,
                     VectorType const & dX,
                     double const       time,
                     VectorType *       tie_mask  = nullptr,
                     bool const         one_sided = false) const
  {
    auto const         kernel = fluid->pde_operator->get_viscous_kernel();
    auto const &       kdata  = kernel->get_data();
    unsigned int const du     = dof_u();
    unsigned int const qi     = quad();
    AssertThrow(not kdata.viscosity_is_variable,
                dealii::ExcMessage("Shape derivative: constant viscosity only."));
    bool const divergence_form =
      kdata.formulation_viscous_term == IncNS::FormulationViscousTerm::DivergenceFormulation;
    bool const symmetrized_penalty =
      divergence_form and
      kdata.penalty_term_div_formulation == IncNS::PenaltyTermDivergenceFormulation::Symmetrized;
    scalar const nu = dealii::make_vectorized_array<Number>(kdata.viscosity);

    auto const & mf = fluid->pde_operator->get_matrix_free();
    Number const factor =
      IP::get_penalty_factor<dim, Number>(mf.get_dof_handler(du).get_fe().degree,
                                          get_element_type(
                                            mf.get_dof_handler(du).get_triangulation()),
                                          kdata.IP_factor);
    dealii::AlignedVector<scalar> tau_cell, dtau_cell;
    penalty_parameter_derivative(tau_cell, dtau_cell, dX);

    auto const F = [divergence_form](tensor const & A) {
      return divergence_form ? tensor(A + transpose(A)) : A;
    };
    auto const P = [symmetrized_penalty](vector const & J, vector const & n) {
      return symmetrized_penalty ? vector(J + (J * n) * n) : J;
    };
    auto const dP = [symmetrized_penalty](vector const & J, vector const & n, vector const & dn) {
      return symmetrized_penalty ? vector((J * dn) * n + (J * n) * dn) : vector();
    };
    auto const normal_derivative = [](tensor const & G, vector const & n) {
      return vector(-(transpose(G) * n) + (n * (G * n)) * n);
    };
    auto const div_gamma = [](tensor const & G, vector const & n) {
      return trace(G) - n * (G * n);
    };

    LoopFunction cell =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        CellIntegrator vel(mf, du, qi), x(mf, du, qi);
        for(unsigned int c = range.first; c < range.second; ++c)
        {
          vel.reinit(c), x.reinit(c);
          vel.gather_evaluate(src, dealii::EvaluationFlags::gradients);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          for(unsigned int q = 0; q < vel.n_q_points; ++q)
          {
            tensor const G  = x.get_gradient(q);
            tensor const gu = vel.get_gradient(q);
            tensor const Fu = nu * F(gu);
            vel.submit_gradient(-nu * F(gu * G) - Fu * transpose(G) + trace(G) * Fu, q);
          }
          vel.integrate_scatter(dealii::EvaluationFlags::gradients, dst);
        }
      };
    LoopFunction face =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        FaceIntegratorU u_m(mf, true, du, qi), u_p(mf, false, du, qi);
        FaceIntegratorU x_m(mf, true, du, qi), x_p(mf, false, du, qi);
        auto const flags = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          u_m.reinit(f), u_p.reinit(f), x_m.reinit(f), x_p.reinit(f);
          u_m.gather_evaluate(src, flags);
          u_p.gather_evaluate(src, flags);
          x_m.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          x_p.gather_evaluate(dX, dealii::EvaluationFlags::gradients);

          scalar const t_m = u_m.read_cell_data(tau_cell), t_p = u_p.read_cell_data(tau_cell);
          scalar const dt_m = u_m.read_cell_data(dtau_cell), dt_p = u_p.read_cell_data(dtau_cell);
          scalar       tau      = std::max(t_m, t_p) * factor, dtau;
          bool         tie      = false;
          scalar       tie_lane = scalar(0.);
          for(unsigned int l = 0; l < scalar::size(); ++l)
          {
            double const tol = 1.e-10 * std::max(std::abs(t_m[l]), std::abs(t_p[l]));
            dtau[l]          = factor * (t_m[l] > t_p[l] + tol ? dt_m[l] :
                                         t_p[l] > t_m[l] + tol ? dt_p[l] :
                                         one_sided             ? std::max(dt_m[l], dt_p[l]) :
                                                                 0.5 * (dt_m[l] + dt_p[l]));
            if(l < mf.n_active_entries_per_face_batch(f) and std::abs(t_m[l] - t_p[l]) <= tol)
              tie = true, tie_lane[l] = 1.;
          }
          if(tie_mask != nullptr and tie)
            for(auto * phi : {&x_m, &x_p})
            {
              for(unsigned int i = 0; i < phi->dofs_per_cell; ++i)
                phi->begin_dof_values()[i] = tie_lane;
              phi->distribute_local_to_global(*tie_mask);
            }

          for(unsigned int q = 0; q < u_m.n_q_points; ++q)
          {
            vector const n    = u_m.normal_vector(q);
            tensor const G_m  = x_m.get_gradient(q);
            tensor const G_p  = x_p.get_gradient(q);
            vector const dn   = normal_derivative(G_m, n);
            scalar const dsds = div_gamma(G_m, n);
            vector const v_m = u_m.get_value(q), v_p = u_p.get_value(q);
            tensor const g_m = u_m.get_gradient(q), g_p = u_p.get_gradient(q);
            vector const J = v_m - v_p;

            tensor const T    = kernel->calculate_gradient_flux(v_m, v_p, n, nu);
            tensor const dT   = kernel->calculate_gradient_flux(v_m, v_p, dn, nu);
            vector const flux = nu * 0.5 * (F(g_m) * n + F(g_p) * n) - nu * tau * P(J, n);
            vector const dflux =
              nu * 0.5 * (-F(g_m * G_m) * n + F(g_m) * dn - F(g_p * G_p) * n + F(g_p) * dn) -
              nu * dtau * P(J, n) - nu * tau * dP(J, n, dn);

            u_m.submit_gradient(dT - T * transpose(G_m) + dsds * T, q);
            u_p.submit_gradient(dT - T * transpose(G_p) + dsds * T, q);
            u_m.submit_value(-(dflux + dsds * flux), q);
            u_p.submit_value(dflux + dsds * flux, q);
          }
          u_m.integrate_scatter(flags, dst);
          u_p.integrate_scatter(flags, dst);
        }
      };
    LoopFunction boundary =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        FaceIntegratorU vel(mf, true, du, qi), x(mf, true, du, qi);
        auto const flags = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          vel.reinit(f), x.reinit(f);
          vel.gather_evaluate(src, flags);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          scalar const tau  = vel.read_cell_data(tau_cell) * factor;
          scalar const dtau = vel.read_cell_data(dtau_cell) * factor;
          auto const   id   = mf.get_boundary_id(f);
          auto const   type = bc->velocity->get_boundary_type(id);
          for(unsigned int q = 0; q < vel.n_q_points; ++q)
          {
            vector const n    = vel.normal_vector(q);
            tensor const G    = x.get_gradient(q);
            vector const dn   = normal_derivative(G, n);
            scalar const dsds = div_gamma(G, n);
            vector const v_m  = IncNS::calculate_interior_value(q, vel, OperatorType::full);
            vector const v_p  = IncNS::calculate_exterior_value<dim, Number>(
              v_m, q, vel, OperatorType::full, type, id, bc->velocity, time);
            vector const J   = v_m - v_p;
            tensor const g_m = vel.get_gradient(q);

            vector const ng_m  = F(g_m) * n;
            vector const dng_m = -F(g_m * G) * n + F(g_m) * dn;
            vector const ng_p =
              IncNS::calculate_exterior_normal_gradient<dim, Number>(ng_m,
                                                                     q,
                                                                     vel,
                                                                     OperatorType::full,
                                                                     type,
                                                                     id,
                                                                     bc->velocity,
                                                                     time,
                                                                     kdata.variable_normal_vector);
            vector const dng_p =
              IncNS::calculate_exterior_normal_gradient<dim, Number>(dng_m,
                                                                     q,
                                                                     vel,
                                                                     OperatorType::homogeneous,
                                                                     type,
                                                                     id,
                                                                     bc->velocity,
                                                                     time,
                                                                     kdata.variable_normal_vector);

            tensor const T    = kernel->calculate_gradient_flux(v_m, v_p, n, nu);
            tensor const dT   = kernel->calculate_gradient_flux(v_m, v_p, dn, nu);
            vector const flux = nu * 0.5 * (ng_m + ng_p) - nu * tau * P(J, n);
            vector const dflux =
              nu * 0.5 * (dng_m + dng_p) - nu * dtau * P(J, n) - nu * tau * dP(J, n, dn);

            vel.submit_gradient(dT - T * transpose(G) + dsds * T, q);
            vel.submit_value(-(dflux + dsds * flux), q);
          }
          vel.integrate_scatter(flags, dst);
        }
      };

    fluid->pde_operator->initialize_vector_velocity(dst);
    if(tie_mask != nullptr)
      fluid->pde_operator->initialize_vector_velocity(*tie_mask);
    run_loop(cell, face, boundary, dst, u, dX);
    if(tie_mask != nullptr)
      tie_mask->compress(dealii::VectorOperation::add);
  }

  /*
   * Grid velocity: w = (gamma_0 x_{n+1} - sum_i alpha_i x_{n+1-i}) / dt is affine in the grid
   * coordinates x_{n+1}, its derivative dW = w(x + dX) - w(x) is exact.
   */
  void
  grid_velocity_perturbation(VectorType & dW, VectorType const & dx) const
  {
    auto const   kernel = fluid->pde_operator->get_convective_kernel();
    VectorType   w0(kernel->get_grid_velocity());
    double const s = small_step(dx);
    move(dx, s);
    dW = kernel->get_grid_velocity();
    restore();
    dW.add(-1.0, w0);
    dW *= 1.0 / s;
  }

  /*
   * Grid perturbation dx (displacement space of the ALE problem) represented in the fluid velocity
   * space without moving the grid: dX = x(dx) - x(0), i.e. at the Gauss-Lobatto nodes xi_i of the
   * velocity space the mapping polynomial of the displacement, sum_j dx_j N_j(xi_i), N_j the shape
   * functions of the displacement space (its degree is the degree of the mapping); and the grid
   * velocity dW = gamma_0/dt dX.
   */
  void
  grid_perturbation_from_displacement(VectorType & dX, VectorType & dW, VectorType const & dx) const
  {
    GridInterpolation const & gi = grid_interpolation();
    VectorType                x(gi.partitioner_x);
    x.copy_locally_owned_data_from(dx);
    x.update_ghost_values();
    fluid->pde_operator->initialize_vector_velocity(dX);
    AssertThrow(dX.locally_owned_size() == gi.n_owned_u,
                dealii::ExcMessage("Grid perturbation: unexpected velocity vector."));
    for(unsigned int c = 0; c < gi.n_cells; ++c)
    {
      unsigned int const * dof_x = &gi.dofs_x[c * gi.n_x];
      unsigned int const * dof_u = &gi.dofs_u[c * gi.n_nodes * dim];
      for(unsigned int i = 0; i < gi.n_nodes; ++i)
      {
        std::array<double, dim> v{};
        for(unsigned int j = 0; j < gi.n_x; ++j)
          v[gi.component_x[j]] += gi.shape[j * gi.n_nodes + i] * x.local_element(dof_x[j]);
        for(unsigned int d = 0; d < dim; ++d)
          dX.local_element(dof_u[i * dim + d]) = v[d];
      }
    }
    dW = dX;
    dW *= fluid->time_integrator->get_scaling_factor_time_derivative_term();
  }

  /*
   * Transpose of dx -> dX of grid_perturbation_from_displacement (the part dW = gamma_0/dt dX is
   * added to X_bar by the caller). dx_bar: owned and relevant dofs of the displacement dof handler.
   */
  void
  grid_perturbation_from_displacement_transpose(VectorType & dx_bar, VectorType const & X_bar) const
  {
    GridInterpolation const & gi = grid_interpolation();
    AssertThrow(X_bar.locally_owned_size() == gi.n_owned_u,
                dealii::ExcMessage("Grid perturbation transpose: unexpected velocity vector."));
    dx_bar.reinit(gi.partitioner_x);
    for(unsigned int c = 0; c < gi.n_cells; ++c)
    {
      unsigned int const * dof_x = &gi.dofs_x[c * gi.n_x];
      unsigned int const * dof_u = &gi.dofs_u[c * gi.n_nodes * dim];
      for(unsigned int j = 0; j < gi.n_x; ++j)
      {
        unsigned int const d = gi.component_x[j];
        double             s = 0.0;
        for(unsigned int i = 0; i < gi.n_nodes; ++i)
          s += gi.shape[j * gi.n_nodes + i] * X_bar.local_element(dof_u[i * dim + d]);
        dx_bar.local_element(dof_x[j]) += s;
      }
    }
    dx_bar.compress(dealii::VectorOperation::add);
  }

  /*
   * State of the coupled fluid step (BDFCoupledSolution, explicit convective term) at which the
   * residual is differentiated:
   *   R_u = gamma_0/dt M u + V(u) + D_pen(u) + C_pen(u) + G(p) - M sum_i alpha_i/dt u_i
   *         + sum_i beta_i C(u_i; x, w),
   *   R_p = -Div(u),
   * the penalty parameters from u_pen, all on the grid x of t_{n+1}.
   */
  struct StepState
  {
    VectorType const *              velocity         = nullptr;
    VectorType const *              pressure         = nullptr;
    VectorType const *              velocity_penalty = nullptr;
    std::vector<VectorType const *> history; // u_{n-i}
  };

  StepState
  current_step_state(VectorType const & velocity,
                     VectorType const & pressure,
                     VectorType const & velocity_penalty) const
  {
    StepState           state;
    std::vector<double> times;
    state.velocity         = &velocity;
    state.pressure         = &pressure;
    state.velocity_penalty = &velocity_penalty;
    fluid->time_integrator->get_velocities_and_times(state.history, times);
    return state;
  }

  // dst = dR/dx [dx] of the coupled step (block 0 velocity, block 1 pressure)
  void
  residual_derivative(VectorType &       dst_u,
                      VectorType &       dst_p,
                      StepState const &  state,
                      VectorType const & dX,
                      VectorType const & dW) const
  {
    auto const & param = fluid->pde_operator->get_parameters();
    auto const & ti    = *fluid->time_integrator;
    AssertThrow(param.temporal_discretization ==
                    IncNS::TemporalDiscretization::BDFCoupledSolution and
                  not param.use_scaling_continuity and not param.right_hand_side and
                  not param.apply_penalty_terms_in_postprocessing_step,
                dealii::ExcMessage(
                  "Shape derivative of the step: coupled solver, no scaling of the "
                  "continuity equation, no body force, penalty terms in the "
                  "monolithic system."));
    AssertThrow(not param.convective_problem() or
                  param.treatment_of_convective_term == IncNS::TreatmentOfConvectiveTerm::Explicit,
                dealii::ExcMessage("Shape derivative of the step: explicit convective term only."));
    double const time = ti.get_next_time();
    double const dt   = ti.get_time_step_size();

    // mass: M'(gamma_0/dt u - sum_i alpha_i/dt u_i)
    VectorType c(*state.velocity);
    c *= ti.get_scaling_factor_time_derivative_term();
    for(unsigned int i = 0; i < state.history.size(); ++i)
      c.add(-ti.get_bdf_coefficient(i) / dt, *state.history[i]);
    mass_derivative(dst_u, c, dX);

    VectorType tmp;
    if(param.convective_problem())
      for(unsigned int i = 0; i < state.history.size(); ++i)
      {
        convective_derivative(tmp, *state.history[i], dX, dW, time);
        dst_u.add(ti.get_extrapolation_coefficient(i), tmp);
      }
    if(param.viscous_problem())
    {
      viscous_derivative(tmp, *state.velocity, dX, time);
      dst_u += tmp;
    }
    if(param.use_divergence_penalty)
    {
      divergence_penalty_derivative(tmp, *state.velocity, *state.velocity_penalty, dX);
      dst_u += tmp;
    }
    if(param.use_continuity_penalty)
    {
      continuity_penalty_derivative(tmp, *state.velocity, *state.velocity_penalty, dX, time);
      dst_u += tmp;
    }
    gradient_derivative(tmp, *state.pressure, dX, time);
    dst_u += tmp;

    divergence_derivative(dst_p, *state.velocity, dX, time);
    dst_p *= -1.0;
  }

  /*
   * Explicit convective term, convective formulation with ALE (as evaluated on the grid of t_{n+1}
   * for the history velocities by the coupled solver), rows: velocity test functions,
   *   cell:  int (grad(u) (u - w)) . v dx,
   *   faces: upwind flux with a = {u} . n - w . n,  f = a {u} + 1/2 upwind_factor |a| [u],
   *          f^- = f - a u^-, f^+ = -f + a u^+ (strong form), outflow BC on Neumann boundaries.
   * Material derivative: grad(u) -> -grad(u) grad(dx), w -> dW (grid velocity), dx -> div(dx) dx,
   * n -> dn, ds -> div_Gamma(dx) ds. |a| and the outflow indicator have kinks at a = 0: there the
   * mean of the one-sided derivatives (zero) is used; mask marks the dofs next to such faces.
   */
  void
  convective_derivative(VectorType &       dst,
                        VectorType const & u,
                        VectorType const & dX,
                        VectorType const & dW,
                        double const       time,
                        VectorType *       kink_mask = nullptr) const
  {
    auto const         kernel = fluid->pde_operator->get_convective_kernel();
    auto const &       kdata  = kernel->get_data();
    auto const &       param  = fluid->pde_operator->get_parameters();
    unsigned int const du     = dof_u();
    unsigned int const qi     = fluid->pde_operator->get_quad_index_velocity_overintegration();
    AssertThrow(kdata.formulation == IncNS::FormulationConvectiveTerm::ConvectiveFormulation and
                  kdata.ale,
                dealii::ExcMessage("Shape derivative: convective formulation with ALE only."));
    Number const       upwind = kdata.upwind_factor;
    VectorType const & w_vec  = kernel->get_grid_velocity();

    auto const normal_derivative = [](tensor const & G, vector const & n) {
      return vector(-(transpose(G) * n) + (n * (G * n)) * n);
    };
    auto const div_gamma = [](tensor const & G, vector const & n) {
      return trace(G) - n * (G * n);
    };
    double const tol  = kink_tolerance;
    auto const   sign = [tol](scalar const & a, scalar const & scale, scalar & kink) {
      scalar sgn;
      for(unsigned int l = 0; l < scalar::size(); ++l)
      {
        bool const zero = std::abs(a[l]) <= tol * std::max<Number>(1., scale[l]);
        sgn[l]          = zero ? 0. : (a[l] > 0 ? 1. : -1.);
        if(zero)
          kink[l] = 1.;
      }
      return sgn;
    };
    auto const mark = [&](scalar const & kink, std::initializer_list<FaceIntegratorU *> phis) {
      if(kink_mask == nullptr)
        return;
      bool any = false;
      for(unsigned int l = 0; l < scalar::size(); ++l)
        any = any or kink[l] != 0;
      if(any)
        for(auto * phi : phis)
        {
          for(unsigned int i = 0; i < phi->dofs_per_cell; ++i)
            phi->begin_dof_values()[i] = kink;
          phi->distribute_local_to_global(*kink_mask);
        }
    };

    LoopFunction cell =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        CellIntegrator vel(mf, du, qi), x(mf, du, qi), w(mf, du, qi), dw(mf, du, qi);
        for(unsigned int c = range.first; c < range.second; ++c)
        {
          vel.reinit(c), x.reinit(c), w.reinit(c), dw.reinit(c);
          vel.gather_evaluate(src,
                              dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          w.gather_evaluate(w_vec, dealii::EvaluationFlags::values);
          dw.gather_evaluate(dW, dealii::EvaluationFlags::values);
          for(unsigned int q = 0; q < vel.n_q_points; ++q)
          {
            tensor const G  = x.get_gradient(q);
            tensor const gu = vel.get_gradient(q);
            vector const r  = vel.get_value(q) - w.get_value(q);
            vel.submit_value(-(gu * G) * r - gu * dw.get_value(q) + trace(G) * (gu * r), q);
          }
          vel.integrate_scatter(dealii::EvaluationFlags::values, dst);
        }
      };
    LoopFunction face =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        FaceIntegratorU u_m(mf, true, du, qi), u_p(mf, false, du, qi), x(mf, true, du, qi),
          w(mf, true, du, qi), dw(mf, true, du, qi);
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          u_m.reinit(f), u_p.reinit(f), x.reinit(f), w.reinit(f), dw.reinit(f);
          u_m.gather_evaluate(src, dealii::EvaluationFlags::values);
          u_p.gather_evaluate(src, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          w.gather_evaluate(w_vec, dealii::EvaluationFlags::values);
          dw.gather_evaluate(dW, dealii::EvaluationFlags::values);
          scalar kink = scalar(0.);
          for(unsigned int q = 0; q < u_m.n_q_points; ++q)
          {
            vector const n    = u_m.normal_vector(q);
            tensor const G    = x.get_gradient(q);
            vector const dn   = normal_derivative(G, n);
            scalar const dsds = div_gamma(G, n);
            vector const v_m = u_m.get_value(q), v_p = u_p.get_value(q), wq = w.get_value(q);
            vector const avg = 0.5 * (v_m + v_p);
            vector const J   = v_m - v_p;
            scalar const a   = avg * n - wq * n;
            scalar const da  = avg * dn - dw.get_value(q) * n - wq * dn;
            scalar const sgn = sign(a, avg.norm() + wq.norm(), kink);

            vector const flux  = a * avg + 0.5 * upwind * std::abs(a) * J;
            vector const dflux = da * avg + 0.5 * upwind * sgn * da * J;
            u_m.submit_value(dflux - da * v_m + dsds * (flux - a * v_m), q);
            u_p.submit_value(-dflux + da * v_p + dsds * (-flux + a * v_p), q);
          }
          u_m.integrate_scatter(dealii::EvaluationFlags::values, dst);
          u_p.integrate_scatter(dealii::EvaluationFlags::values, dst);
          mark(kink, {&x, &w});
        }
      };
    LoopFunction boundary =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        FaceIntegratorU vel(mf, true, du, qi), x(mf, true, du, qi), w(mf, true, du, qi),
          dw(mf, true, du, qi);
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          vel.reinit(f), x.reinit(f), w.reinit(f), dw.reinit(f);
          vel.gather_evaluate(src, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          w.gather_evaluate(w_vec, dealii::EvaluationFlags::values);
          dw.gather_evaluate(dW, dealii::EvaluationFlags::values);
          auto const id      = mf.get_boundary_id(f);
          auto const type    = bc->velocity->get_boundary_type(id);
          bool const outflow = type == IncNS::BoundaryTypeU::Neumann and kdata.use_outflow_bc;
          scalar     kink    = scalar(0.);
          for(unsigned int q = 0; q < vel.n_q_points; ++q)
          {
            vector const n    = vel.normal_vector(q);
            tensor const G    = x.get_gradient(q);
            vector const dn   = normal_derivative(G, n);
            scalar const dsds = div_gamma(G, n);
            vector const v_m = vel.get_value(q), wq = w.get_value(q);
            vector const v_p = IncNS::calculate_exterior_value_convective<dim, Number>(
              v_m,
              q,
              vel,
              OperatorType::full,
              type,
              param.type_dirichlet_bc_convective,
              id,
              bc->velocity,
              time);
            vector dv_p; // the exterior value depends on the geometry for symmetry boundaries only
            if(type == IncNS::BoundaryTypeU::Symmetry)
              dv_p = -2. * ((v_m * dn) * n + (v_m * n) * dn);

            vector const avg  = 0.5 * (v_m + v_p);
            vector const davg = 0.5 * dv_p;
            vector const J    = v_m - v_p;
            scalar const a    = avg * n - wq * n;
            scalar const da   = davg * n + avg * dn - dw.get_value(q) * n - wq * dn;
            scalar       sgn  = sign(a, avg.norm() + wq.norm(), kink);
            // FSI interface: a = (g - w) . n vanishes up to the time discretization error (wall
            // velocity = grid velocity); option (diagnostics): mean derivative there
            if(interface_upwind_mean and type == IncNS::BoundaryTypeU::DirichletCached)
              sgn = scalar(0.), kink = scalar(1.);

            vector flux  = a * avg + 0.5 * upwind * std::abs(a) * J;
            vector dflux = da * avg + a * davg + 0.5 * upwind * (sgn * da * J - std::abs(a) * dv_p);
            if(outflow)
            {
              scalar indicator;
              for(unsigned int l = 0; l < scalar::size(); ++l)
                indicator[l] = a[l] < 0. ? 0. : 1.;
              flux *= indicator;
              dflux *= indicator;
            }
            vel.submit_value(dflux - da * v_m + dsds * (flux - a * v_m), q);
          }
          vel.integrate_scatter(dealii::EvaluationFlags::values, dst);
          mark(kink, {&x});
        }
      };

    fluid->pde_operator->initialize_vector_velocity(dst);
    if(kink_mask != nullptr)
      fluid->pde_operator->initialize_vector_velocity(*kink_mask);
    w_vec.update_ghost_values();
    dW.update_ghost_values();
    run_loop(cell, face, boundary, dst, u, dX);
    dW.zero_out_ghost_values();
    if(kink_mask != nullptr)
      kink_mask->compress(dealii::VectorOperation::add);
  }

  /*
   * Penalty parameters of the divergence and continuity penalty terms, recomputed by the coupled
   * solver on the grid of t_{n+1} from a velocity u_pen (extrapolation, fixed under grid motion):
   *   divergence: tau = f (U h_eff + nu),  continuity: tau = f (U + nu / h_eff),
   *   U = int |u_pen| dx / V,  h_eff = V^{1/dim} c / (k + 1)
   * (convective and viscous parts as selected by TypePenaltyParameter). Derivatives:
   *   dV = int div(dx) dx,  dU = (int |u_pen| div(dx) dx - U dV) / V,  dh_eff = h_eff dV / (dim V).
   */
  void
  penalty_terms_parameter_derivative(dealii::AlignedVector<scalar> & tau,
                                     dealii::AlignedVector<scalar> & dtau,
                                     VectorType const &              u_pen,
                                     VectorType const &              dX,
                                     bool const                      continuity) const
  {
    auto const &       param        = fluid->pde_operator->get_parameters();
    auto const &       mf           = fluid->pde_operator->get_matrix_free();
    unsigned int const du           = dof_u();
    unsigned int const n            = mf.n_cell_batches() + mf.n_ghost_cell_batches();
    auto const         element_type = get_element_type(mf.get_dof_handler(du).get_triangulation());
    bool const         convective =
      param.type_penalty_parameter == IncNS::TypePenaltyParameter::ConvectiveTerm or
      param.type_penalty_parameter == IncNS::TypePenaltyParameter::ViscousAndConvectiveTerms;
    bool const viscous =
      param.type_penalty_parameter == IncNS::TypePenaltyParameter::ViscousTerm or
      param.type_penalty_parameter == IncNS::TypePenaltyParameter::ViscousAndConvectiveTerms;
    double const factor =
      continuity ? param.continuity_penalty_factor : param.divergence_penalty_factor;
    scalar const nu = dealii::make_vectorized_array<Number>(param.viscosity);

    tau.resize(n);
    dtau.resize(n);
    u_pen.update_ghost_values();
    dX.update_ghost_values();
    CellIntegrator vel(mf, du, quad()), x(mf, du, quad());
    for(unsigned int c = 0; c < n; ++c)
    {
      vel.reinit(c), x.reinit(c);
      vel.read_dof_values(u_pen);
      vel.evaluate(dealii::EvaluationFlags::values);
      x.read_dof_values(dX);
      x.evaluate(dealii::EvaluationFlags::gradients);
      scalar V = scalar(0.), dV = scalar(0.), I = scalar(0.), dI = scalar(0.);
      for(unsigned int q = 0; q < vel.n_q_points; ++q)
      {
        scalar const D   = trace(x.get_gradient(q));
        scalar const abs = vel.get_value(q).norm();
        V += vel.JxW(q);
        dV += vel.JxW(q) * D;
        I += vel.JxW(q) * abs;
        dI += vel.JxW(q) * abs * D;
      }
      scalar const U     = I / V;
      scalar const dU    = (dI - U * dV) / V;
      scalar       h_eff = calculate_high_order_element_length(
        calculate_characteristic_element_length(V, dim, element_type), param.degree_u, true);
      scalar const dh_eff = h_eff * dV / (double(dim) * V);

      scalar t = scalar(0.), dt = scalar(0.);
      if(continuity)
      {
        if(convective)
          t += U, dt += dU;
        if(viscous)
          t += nu / h_eff, dt -= nu * dh_eff / (h_eff * h_eff);
      }
      else
      {
        if(convective)
          t += U * h_eff, dt += dU * h_eff + U * dh_eff;
        if(viscous)
          t += nu;
      }
      tau[c]  = factor * t;
      dtau[c] = factor * dt;
    }
    u_pen.zero_out_ghost_values();
    dX.zero_out_ghost_values();
  }

  /*
   * Divergence penalty term int tau div(u) div(v) dx: d = int [dtau div(u) - tau tr(grad(u)
   * grad(dx))
   * + tau div(u) div(dx)] div(v) dx - int tau div(u) grad(dx)^T : grad(v) dx.
   */
  void
  divergence_penalty_derivative(VectorType &       dst,
                                VectorType const & u,
                                VectorType const & u_pen,
                                VectorType const & dX) const
  {
    dealii::AlignedVector<scalar> tau, dtau;
    penalty_terms_parameter_derivative(tau, dtau, u_pen, dX, false);
    unsigned int const du = dof_u(), qi = quad();

    LoopFunction cell =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        CellIntegrator vel(mf, du, qi), x(mf, du, qi);
        for(unsigned int c = range.first; c < range.second; ++c)
        {
          vel.reinit(c), x.reinit(c);
          vel.gather_evaluate(src, dealii::EvaluationFlags::gradients);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          scalar const t = tau[c], dt = dtau[c];
          for(unsigned int q = 0; q < vel.n_q_points; ++q)
          {
            tensor const G    = x.get_gradient(q);
            tensor const gu   = vel.get_gradient(q);
            scalar const divu = trace(gu);
            tensor       T    = -t * divu * transpose(G);
            scalar const s    = dt * divu - t * trace(gu * G) + t * divu * trace(G);
            for(unsigned int d = 0; d < dim; ++d)
              T[d][d] += s;
            vel.submit_gradient(T, q);
          }
          vel.integrate_scatter(dealii::EvaluationFlags::gradients, dst);
        }
      };
    LoopFunction none = [](MatrixFree const &, VectorType &, VectorType const &, Range const &) {};

    fluid->pde_operator->initialize_vector_velocity(dst);
    run_loop(cell, none, none, dst, u, dX);
  }

  /*
   * Continuity penalty term sum_F int tau_F P[u] . [v] ds with P = n n^T (normal components) or I,
   * tau_F = (tau^- + tau^+)/2 on interior faces, boundary faces with the exterior value of ExaDG
   * (if use_boundary_data): d(P J) = (J . dn) n + (J . n) dn, ds -> div_Gamma(dx) ds, tau -> dtau.
   */
  void
  continuity_penalty_derivative(VectorType &       dst,
                                VectorType const & u,
                                VectorType const & u_pen,
                                VectorType const & dX,
                                double const       time) const
  {
    auto const &                  param = fluid->pde_operator->get_parameters();
    dealii::AlignedVector<scalar> tau, dtau;
    penalty_terms_parameter_derivative(tau, dtau, u_pen, dX, true);
    unsigned int const du = dof_u(), qi = quad();
    bool const         normal =
      param.continuity_penalty_components == IncNS::ContinuityPenaltyComponents::Normal;
    bool const use_bc = param.continuity_penalty_use_boundary_data;

    auto const normal_derivative = [](tensor const & G, vector const & n) {
      return vector(-(transpose(G) * n) + (n * (G * n)) * n);
    };
    auto const div_gamma = [](tensor const & G, vector const & n) {
      return trace(G) - n * (G * n);
    };
    // flux and its derivative at one quadrature point
    auto const fluxes = [&](vector const &          J,
                            FaceIntegratorU const & x,
                            unsigned int const      q,
                            scalar const &          t,
                            scalar const &          dt) {
      vector const n    = x.normal_vector(q);
      tensor const G    = x.get_gradient(q);
      vector const dn   = normal_derivative(G, n);
      vector const flux = normal ? vector(t * (J * n) * n) : vector(t * J);
      vector const dflux =
        normal ? vector(dt * (J * n) * n + t * ((J * dn) * n + (J * n) * dn)) : vector(dt * J);
      return vector(dflux + div_gamma(G, n) * flux);
    };

    LoopFunction none = [](MatrixFree const &, VectorType &, VectorType const &, Range const &) {};
    LoopFunction face =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        FaceIntegratorU u_m(mf, true, du, qi), u_p(mf, false, du, qi), x(mf, true, du, qi);
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          u_m.reinit(f), u_p.reinit(f), x.reinit(f);
          u_m.gather_evaluate(src, dealii::EvaluationFlags::values);
          u_p.gather_evaluate(src, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          scalar const t  = 0.5 * (u_m.read_cell_data(tau) + u_p.read_cell_data(tau));
          scalar const dt = 0.5 * (u_m.read_cell_data(dtau) + u_p.read_cell_data(dtau));
          for(unsigned int q = 0; q < x.n_q_points; ++q)
          {
            vector const d = fluxes(u_m.get_value(q) - u_p.get_value(q), x, q, t, dt);
            u_m.submit_value(d, q);
            u_p.submit_value(-d, q);
          }
          u_m.integrate_scatter(dealii::EvaluationFlags::values, dst);
          u_p.integrate_scatter(dealii::EvaluationFlags::values, dst);
        }
      };
    LoopFunction boundary =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const & src, Range const & range) {
        if(not use_bc)
          return;
        FaceIntegratorU vel(mf, true, du, qi), x(mf, true, du, qi);
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          vel.reinit(f), x.reinit(f);
          vel.gather_evaluate(src, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          auto const   id   = mf.get_boundary_id(f);
          auto const   type = bc->velocity->get_boundary_type(id);
          scalar const t    = vel.read_cell_data(tau);
          scalar const dt   = vel.read_cell_data(dtau);
          for(unsigned int q = 0; q < x.n_q_points; ++q)
          {
            vector const v_m = IncNS::calculate_interior_value(q, vel, OperatorType::full);
            vector const v_p = IncNS::calculate_exterior_value<dim, Number>(
              v_m, q, vel, OperatorType::full, type, id, bc->velocity, time);
            vel.submit_value(fluxes(v_m - v_p, x, q, t, dt), q);
          }
          vel.integrate_scatter(dealii::EvaluationFlags::values, dst);
        }
      };

    fluid->pde_operator->initialize_vector_velocity(dst);
    run_loop(none, face, boundary, dst, u, dX);
  }

  /*
   * Nodal interface traction of ExaDG (interpolate_stress_bc) on DirichletCached / NeumannCached
   * faces, at the face nodes:
   *   T = rho (nu (grad u + grad u^T) n - p n) + rho f_pen(u, g, n)  (flux traction),
   *   f_pen = -nu tau_v P_v(J, n) - tau_c (J . n) n,  J = u - u_p = 2 (u - g),
   * with the viscous and continuity penalty parameters tau_v, tau_c of the current grid. Derivative
   * for fixed (u, p, g): grad u -> -grad u grad(dx), n -> dn, tau -> dtau (no measure: nodal
   * values). The face nodes are written in the order of ExaDG (shared nodes: last face wins).
   */
  void
  traction_derivative(VectorType &       dst,
                      VectorType const & u,
                      VectorType const & p,
                      VectorType const & u_pen,
                      VectorType const & dX) const
  {
    auto const &       op     = *fluid->pde_operator;
    auto const &       param  = op.get_parameters();
    auto const         kernel = op.get_viscous_kernel();
    auto const &       kdata  = kernel->get_data();
    unsigned int const du     = dof_u();
    unsigned int const dp     = dof_p();
    unsigned int const qn     = op.get_quad_index_velocity_nodal_points();
    bool const         flux   = op.get_interface_traction_flux();
    bool const         conti  = flux and op.use_continuity_penalty_in_traction();
    bool const         symmetrized =
      kdata.formulation_viscous_term == IncNS::FormulationViscousTerm::DivergenceFormulation and
      kdata.penalty_term_div_formulation == IncNS::PenaltyTermDivergenceFormulation::Symmetrized;
    AssertThrow(not kdata.viscosity_is_variable,
                dealii::ExcMessage("Shape derivative: constant viscosity only."));
    scalar const nu  = dealii::make_vectorized_array<Number>(kdata.viscosity);
    Number const rho = param.density;

    auto const & mf = op.get_matrix_free();
    Number const factor =
      IP::get_penalty_factor<dim, Number>(mf.get_dof_handler(du).get_fe().degree,
                                          get_element_type(
                                            mf.get_dof_handler(du).get_triangulation()),
                                          kdata.IP_factor);
    dealii::AlignedVector<scalar> tau_v, dtau_v, tau_c, dtau_c;
    if(flux)
      penalty_parameter_derivative(tau_v, dtau_v, dX);
    if(conti)
      penalty_terms_parameter_derivative(tau_c, dtau_c, u_pen, dX, true);
    auto const g_data = bc->velocity->get_dirichlet_cached_data();

    LoopFunction none = [](MatrixFree const &, VectorType &, VectorType const &, Range const &) {};
    LoopFunction boundary =
      [&](MatrixFree const & mf, VectorType & dst, VectorType const &, Range const & range) {
        FaceIntegratorU vel(mf, true, du, qn), x(mf, true, du, qn);
        FaceIntegratorP pr(mf, true, dp, qn);
        for(unsigned int f = range.first; f < range.second; ++f)
        {
          auto const id   = mf.get_boundary_id(f);
          auto const type = bc->velocity->get_boundary_type(id);
          if(type != IncNS::BoundaryTypeU::DirichletCached and
             not bc->velocity->is_neumann_cached(id))
            continue;
          bool const face_flux = flux and type == IncNS::BoundaryTypeU::DirichletCached;

          vel.reinit(f), x.reinit(f), pr.reinit(f);
          vel.gather_evaluate(u,
                              dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);
          pr.gather_evaluate(p, dealii::EvaluationFlags::values);
          x.gather_evaluate(dX, dealii::EvaluationFlags::gradients);
          scalar tv, dtv, tc, dtc;
          if(face_flux)
            tv = factor * vel.read_cell_data(tau_v), dtv = factor * vel.read_cell_data(dtau_v);
          if(face_flux and conti)
            tc = vel.read_cell_data(tau_c), dtc = vel.read_cell_data(dtau_c);

          unsigned int const local_face = mf.get_face_info(f).interior_face_no;
          auto const &       nodal = mf.get_shape_info(du, qn).face_to_cell_index_nodal[local_face];
          std::vector<vector> values(vel.n_q_points);
          for(unsigned int q = 0; q < vel.n_q_points; ++q)
          {
            vector const n  = vel.normal_vector(q);
            tensor const G  = x.get_gradient(q);
            vector const dn = -(transpose(G) * n) + (n * (G * n)) * n;
            tensor const gu = vel.get_gradient(q);
            tensor const dg = -(gu * G);
            vector       dT =
              nu * (dg + transpose(dg)) * n + nu * (gu + transpose(gu)) * dn - pr.get_value(q) * dn;
            if(face_flux)
            {
              vector const g  = FunctionEvaluator<1, dim, Number>::value(*g_data, f, q, qn);
              vector const J  = 2.0 * (vel.get_value(q) - g);
              vector const P  = symmetrized ? vector(J + (J * n) * n) : J;
              vector const dP = symmetrized ? vector((J * dn) * n + (J * n) * dn) : vector();
              dT -= nu * (dtv * P + tv * dP);
              if(conti)
                dT -= dtc * (J * n) * n + tc * ((J * dn) * n + (J * n) * dn);
            }
            values[q] = rho * dT;
          }
          for(unsigned int i = 0; i < vel.dofs_per_cell; ++i)
            vel.begin_dof_values()[i] = scalar(0.);
          for(unsigned int q = 0; q < vel.n_q_points; ++q)
            vel.submit_dof_value(values[q], nodal[q]);
          vel.set_dof_values(dst);
        }
      };

    fluid->pde_operator->initialize_vector_velocity(dst);
    u.update_ghost_values();
    p.update_ghost_values();
    run_loop(none, none, boundary, dst, u, dX);
    u.zero_out_ghost_values();
    p.zero_out_ghost_values();
  }

  /*
   * Check of the step derivative at the actual state and grid direction dx: dR/dx [dx] against
   * the central difference of the complete residual of ExaDG's coupled operator
   * (evaluate_nonlinear_residual with M sum alpha_i/dt u_i - sum beta_i C(u_i) and the penalty
   * parameters recomputed from u_pen on the moved grid), and the traction derivative against
   * interpolate_stress_bc. The penalty parameters of the solver are restored at the end.
   */
  void
  check_step_derivative(IncNS::OperatorCoupled<dim, Number> const & op_coupled,
                        StepState const &                           state,
                        VectorType const &                          dx) const
  {
    auto &       op    = const_cast<IncNS::OperatorCoupled<dim, Number> &>(op_coupled);
    auto const & param = fluid->pde_operator->get_parameters();
    auto const & ti    = *fluid->time_integrator;
    double const time  = ti.get_next_time();
    double const dt    = ti.get_time_step_size();

    auto const update_penalty = [&]() {
      if(param.use_divergence_penalty)
        op.update_divergence_penalty_operator(*state.velocity_penalty);
      if(param.use_continuity_penalty)
        op.update_continuity_penalty_operator(*state.velocity_penalty);
    };

    typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
    BlockVectorType                                                 src;
    op.initialize_block_vector_velocity_pressure(src);
    src.block(0) = *state.velocity;
    src.block(1) = *state.pressure;

    auto const residual = [&](BlockVectorType & dst) {
      update_penalty();
      VectorType sum, rhs, conv;
      fluid->pde_operator->initialize_vector_velocity(sum);
      fluid->pde_operator->initialize_vector_velocity(rhs);
      fluid->pde_operator->initialize_vector_velocity(conv);
      for(unsigned int i = 0; i < state.history.size(); ++i)
        sum.add(ti.get_bdf_coefficient(i) / dt, *state.history[i]);
      fluid->pde_operator->apply_mass_operator(rhs, sum);
      if(param.convective_problem())
        for(unsigned int i = 0; i < state.history.size(); ++i)
        {
          fluid->pde_operator->evaluate_convective_term(conv, *state.history[i], time);
          rhs.add(-ti.get_extrapolation_coefficient(i), conv);
        }
      op.initialize_block_vector_velocity_pressure(dst);
      op.evaluate_nonlinear_residual(
        dst, src, &rhs, time, ti.get_scaling_factor_time_derivative_term());
    };
    auto const traction = [&](VectorType & dst) {
      update_penalty();
      fluid->pde_operator->initialize_vector_velocity(dst);
      fluid->pde_operator->interpolate_stress_bc(dst, *state.velocity, *state.pressure);
    };

    VectorType dX, dW;
    grid_perturbation_velocity_space(dX, dx);
    grid_velocity_perturbation(dW, dx);
    BlockVectorType analytic;
    op.initialize_block_vector_velocity_pressure(analytic);
    residual_derivative(analytic.block(0), analytic.block(1), state, dX, dW);
    VectorType analytic_traction;
    traction_derivative(
      analytic_traction, *state.velocity, *state.pressure, *state.velocity_penalty, dX);

    pcout << "  shape derivative of the step at the state (|dx|_inf = " << dx.linfty_norm()
          << ", |dR/dx dx| = " << analytic.l2_norm()
          << ", |dT/dx dx| = " << analytic_traction.l2_norm() << "):" << std::endl;
    for(double const max_move : {1.e-3, 1.e-4, 1.e-5, 1.e-6})
    {
      double const    eps = max_move / dx.linfty_norm();
      BlockVectorType r_plus, r_minus;
      VectorType      t_plus, t_minus;
      move(dx, eps);
      residual(r_plus);
      traction(t_plus);
      move(dx, -eps);
      residual(r_minus);
      traction(t_minus);
      restore();
      r_plus.add(-1.0, r_minus);
      r_plus *= 0.5 / eps;
      double const ru = r_plus.block(0).l2_norm(), rp = r_plus.block(1).l2_norm();
      r_plus.add(-1.0, analytic);
      t_plus.add(-1.0, t_minus);
      t_plus *= 0.5 / eps;
      double const tn = t_plus.l2_norm();
      t_plus.add(-1.0, analytic_traction);
      pcout << "    max move " << max_move << ": residual u rel. diff "
            << r_plus.block(0).l2_norm() / ru << ", p " << r_plus.block(1).l2_norm() / rp
            << ", traction " << t_plus.l2_norm() / tn << std::endl;
    }

    // term by term (velocity block)
    {
      VectorType c(*state.velocity);
      c *= ti.get_scaling_factor_time_derivative_term();
      for(unsigned int i = 0; i < state.history.size(); ++i)
        c.add(-ti.get_bdf_coefficient(i) / dt, *state.history[i]);
      std::vector<std::pair<std::string, std::function<void(VectorType &)>>> terms;
      std::vector<VectorType>                                                analytic_terms(5);
      mass_derivative(analytic_terms[0], c, dX);
      terms.emplace_back("mass", [&](VectorType & dst) {
        fluid->pde_operator->initialize_vector_velocity(dst);
        fluid->pde_operator->apply_mass_operator(dst, c);
      });
      fluid->pde_operator->initialize_vector_velocity(analytic_terms[1]);
      for(unsigned int i = 0; i < state.history.size(); ++i)
      {
        VectorType tmp;
        convective_derivative(tmp, *state.history[i], dX, dW, time);
        analytic_terms[1].add(ti.get_extrapolation_coefficient(i), tmp);
      }
      terms.emplace_back("convective", [&](VectorType & dst) {
        VectorType conv;
        fluid->pde_operator->initialize_vector_velocity(dst);
        fluid->pde_operator->initialize_vector_velocity(conv);
        for(unsigned int i = 0; i < state.history.size(); ++i)
        {
          fluid->pde_operator->evaluate_convective_term(conv, *state.history[i], time);
          dst.add(ti.get_extrapolation_coefficient(i), conv);
        }
      });
      gradient_derivative(analytic_terms[2], *state.pressure, dX, time);
      terms.emplace_back("pressure gradient", [&](VectorType & dst) {
        fluid->pde_operator->initialize_vector_velocity(dst);
        fluid->pde_operator->evaluate_pressure_gradient_term(dst, *state.pressure, time);
      });
      viscous_derivative(analytic_terms[3], *state.velocity, dX, time);
      {
        VectorType tmp;
        divergence_penalty_derivative(tmp, *state.velocity, *state.velocity_penalty, dX);
        analytic_terms[3] += tmp;
        continuity_penalty_derivative(tmp, *state.velocity, *state.velocity_penalty, dX, time);
        analytic_terms[3] += tmp;
      }
      // viscous + penalties = R_u - mass - gradient + convective (rhs)
      terms.emplace_back("viscous + penalties", [&](VectorType & dst) {
        BlockVectorType r;
        residual(r);
        dst = r.block(0);
        VectorType tmp;
        terms[0].second(tmp);
        dst.add(-1.0, tmp);
        terms[2].second(tmp);
        dst.add(-1.0, tmp);
        terms[1].second(tmp);
        dst.add(-1.0, tmp);
      });
      // convective term with the mean upwind derivative on the interface (sign of a = 0)
      {
        interface_upwind_mean = true;
        VectorType kink_mask, tmp;
        fluid->pde_operator->initialize_vector_velocity(analytic_terms[4]);
        for(unsigned int i = 0; i < state.history.size(); ++i)
        {
          convective_derivative(
            tmp, *state.history[i], dX, dW, time, i == 0 ? &kink_mask : nullptr);
          analytic_terms[4].add(ti.get_extrapolation_coefficient(i), tmp);
        }
        interface_upwind_mean = false;
        unsigned int n_kink   = 0;
        for(unsigned int i = 0; i < kink_mask.locally_owned_size(); ++i)
          n_kink += kink_mask.local_element(i) != 0;
        pcout << "    convective, mean on the interface: dofs next to kinks "
              << dealii::Utilities::MPI::sum(n_kink, mpi_comm) << std::endl;
        terms.emplace_back("convective (iface mean)", terms[1].second);
      }
      for(unsigned int k = 0; k < terms.size(); ++k)
      {
        pcout << "    " << std::setw(22) << terms[k].first << " |analytic| "
              << analytic_terms[k].l2_norm();
        for(double const max_move : {1.e-4, 1.e-5, 1.e-6})
        {
          double const eps = max_move / dx.linfty_norm();
          VectorType   fd;
          central_difference(fd, terms[k].second, dx, eps);
          double const n = fd.l2_norm();
          fd.add(-1.0, analytic_terms[k]);
          pcout << ", " << max_move << ": " << fd.l2_norm() / n;
        }
        pcout << std::endl;
      }
    }
    update_penalty();
  }

  /*
   * ---------------------------------------------------------------------------------------------
   * Transposes (adjoint of the shape derivative). Every derivative above is linear in the grid
   * perturbation through G = grad(dX) at the quadrature points, the grid velocity dW and the
   * derivatives dtau of the cell-wise penalty parameters. With the dual vector z in the place of
   * the test functions, the integrand E(G, dW, dtau; z) is a linear form whose coefficients H =
   * dE/dG (tensor), h = dE/dW (vector), c = dE/dtau are extracted by evaluating the forward
   * integrand on the unit tensors / vectors. Then X_bar += int H : grad(phi),  W_bar += int h .
   * phi,  tau_bar += int c, and tau_bar is mapped to X_bar by the transposes of the penalty
   * parameter derivatives. All functions add to X_bar / W_bar (velocity space, not ghosted on entry
   * and exit).
   * ---------------------------------------------------------------------------------------------
   */
  template<typename F>
  static tensor
  coefficient_tensor(F const & f)
  {
    tensor H;
    for(unsigned int a = 0; a < dim; ++a)
      for(unsigned int b = 0; b < dim; ++b)
      {
        tensor E;
        E[a][b] = scalar(1.);
        H[a][b] = f(E);
      }
    return H;
  }

  template<typename F>
  static vector
  coefficient_vector(F const & f)
  {
    vector h;
    for(unsigned int a = 0; a < dim; ++a)
    {
      vector e;
      e[a] = scalar(1.);
      h[a] = f(e);
    }
    return h;
  }

  // ghost values of an input vector for the duration of a transpose
  struct GhostGuard
  {
    GhostGuard(VectorType const & v) : vec(v), had(v.has_ghost_elements())
    {
      if(not had)
        vec.update_ghost_values();
    }
    ~GhostGuard()
    {
      if(not had)
        vec.zero_out_ghost_values();
    }
    VectorType const & vec;
    bool               had;
  };

  // accumulate per-lane values into the cell data array (cells of the given integrator)
  template<typename Integrator>
  static void
  add_cell_data(dealii::AlignedVector<scalar> & array, Integrator const & phi, scalar const & value)
  {
    auto const & ids = phi.get_cell_ids();
    for(unsigned int l = 0; l < scalar::size(); ++l)
      if(ids[l] != dealii::numbers::invalid_unsigned_int)
        array[ids[l] / scalar::size()][ids[l] % scalar::size()] += value[l];
  }

  typedef std::function<void(unsigned int)> Kernel;

  void
  for_all_batches(Kernel const & cell, Kernel const & face, Kernel const & boundary) const
  {
    auto const &       mf      = fluid->pde_operator->get_matrix_free();
    unsigned int const n_inner = mf.n_inner_face_batches();
    if(cell)
      for(unsigned int c = 0; c < mf.n_cell_batches(); ++c)
        cell(c);
    if(face)
      for(unsigned int f = 0; f < n_inner; ++f)
        face(f);
    if(boundary)
      for(unsigned int f = n_inner; f < n_inner + mf.n_boundary_face_batches(); ++f)
        boundary(f);
  }

  dealii::AlignedVector<scalar>
  zero_cell_data() const
  {
    auto const & mf = fluid->pde_operator->get_matrix_free();
    return dealii::AlignedVector<scalar>(mf.n_cell_batches() + mf.n_ghost_cell_batches(),
                                         scalar(0.));
  }

  // mass: X_bar += int (c . z) div(phi)
  void
  mass_derivative_transpose(VectorType & X_bar, VectorType const & c, VectorType const & z) const
  {
    auto const &       mf = fluid->pde_operator->get_matrix_free();
    unsigned int const du = dof_u(), qi = quad();
    CellIntegrator     phi(mf, du, qi), zz(mf, du, qi), x(mf, du, qi);
    GhostGuard const   g1(c), g2(z);
    for_all_batches(
      [&](unsigned int const cell) {
        phi.reinit(cell), zz.reinit(cell), x.reinit(cell);
        phi.gather_evaluate(c, dealii::EvaluationFlags::values);
        zz.gather_evaluate(z, dealii::EvaluationFlags::values);
        for(unsigned int q = 0; q < phi.n_q_points; ++q)
        {
          tensor       H;
          scalar const s = phi.get_value(q) * zz.get_value(q);
          for(unsigned int d = 0; d < dim; ++d)
            H[d][d] = s;
          x.submit_gradient(H, q);
        }
        x.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
      },
      {},
      {});
    X_bar.compress(dealii::VectorOperation::add);
  }

  // pressure gradient term, z in the velocity space
  void
  gradient_derivative_transpose(VectorType &       X_bar,
                                VectorType const & p,
                                VectorType const & z,
                                double const       time) const
  {
    auto const &       mf     = fluid->pde_operator->get_matrix_free();
    bool const         use_bc = fluid->pde_operator->get_parameters().gradp_use_boundary_data;
    unsigned int const du = dof_u(), dp = dof_p(), qi = quad();
    GhostGuard const   g1(p), g2(z);
    CellIntegrator     zc(mf, du, qi), xc(mf, du, qi);
    CellIntegratorP    pc(mf, dp, qi);
    FaceIntegratorU    z_m(mf, true, du, qi), z_p(mf, false, du, qi), x(mf, true, du, qi);
    FaceIntegratorP    p_m(mf, true, dp, qi), p_p(mf, false, dp, qi);

    for_all_batches(
      [&](unsigned int const c) {
        zc.reinit(c), xc.reinit(c), pc.reinit(c);
        pc.gather_evaluate(p, dealii::EvaluationFlags::values);
        zc.gather_evaluate(z, dealii::EvaluationFlags::gradients);
        for(unsigned int q = 0; q < xc.n_q_points; ++q)
        {
          tensor const gz = zc.get_gradient(q);
          scalar const pq = pc.get_value(q);
          xc.submit_gradient(coefficient_tensor([&](tensor const & G) {
                               return scalar_product(-pq * cofactor_derivative(G), gz);
                             }),
                             q);
        }
        xc.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
      },
      [&](unsigned int const f) {
        z_m.reinit(f), z_p.reinit(f), x.reinit(f), p_m.reinit(f), p_p.reinit(f);
        p_m.gather_evaluate(p, dealii::EvaluationFlags::values);
        p_p.gather_evaluate(p, dealii::EvaluationFlags::values);
        z_m.gather_evaluate(z, dealii::EvaluationFlags::values);
        z_p.gather_evaluate(z, dealii::EvaluationFlags::values);
        for(unsigned int q = 0; q < x.n_q_points; ++q)
        {
          vector const n    = x.normal_vector(q);
          scalar const flux = 0.5 * (p_m.get_value(q) + p_p.get_value(q));
          vector const jz   = z_m.get_value(q) - z_p.get_value(q);
          x.submit_gradient(
            coefficient_tensor([&](tensor const & G) { return flux * (nanson(G, n) * jz); }), q);
        }
        x.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
      },
      [&](unsigned int const f) {
        z_m.reinit(f), x.reinit(f), p_m.reinit(f);
        p_m.gather_evaluate(p, dealii::EvaluationFlags::values);
        z_m.gather_evaluate(z, dealii::EvaluationFlags::values);
        auto const id   = mf.get_boundary_id(f);
        auto const type = bc->pressure->get_boundary_type(id);
        for(unsigned int q = 0; q < x.n_q_points; ++q)
        {
          scalar const value_m = IncNS::calculate_interior_value(q, p_m, OperatorType::full);
          scalar const value_p =
            use_bc ? IncNS::calculate_exterior_value<dim, Number>(
                       value_m, q, p_m, OperatorType::full, type, id, bc->pressure, time, 1.0) :
                     value_m;
          scalar const flux = 0.5 * (value_m + value_p);
          vector const n    = x.normal_vector(q);
          vector const zq   = z_m.get_value(q);
          x.submit_gradient(
            coefficient_tensor([&](tensor const & G) { return flux * (nanson(G, n) * zq); }), q);
        }
        x.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
      });
    X_bar.compress(dealii::VectorOperation::add);
  }

  // velocity divergence term, z in the pressure space
  void
  divergence_derivative_transpose(VectorType &       X_bar,
                                  VectorType const & u,
                                  VectorType const & z,
                                  double const       time) const
  {
    auto const &       mf     = fluid->pde_operator->get_matrix_free();
    bool const         use_bc = fluid->pde_operator->get_parameters().divu_use_boundary_data;
    unsigned int const du = dof_u(), dp = dof_p(), qi = quad();
    GhostGuard const   g1(u), g2(z);
    CellIntegrator     vc(mf, du, qi), xc(mf, du, qi);
    CellIntegratorP    zc(mf, dp, qi);
    FaceIntegratorU    u_m(mf, true, du, qi), u_p(mf, false, du, qi), x(mf, true, du, qi);
    FaceIntegratorP    z_m(mf, true, dp, qi), z_p(mf, false, dp, qi);

    for_all_batches(
      [&](unsigned int const c) {
        vc.reinit(c), xc.reinit(c), zc.reinit(c);
        vc.gather_evaluate(u, dealii::EvaluationFlags::values);
        zc.gather_evaluate(z, dealii::EvaluationFlags::gradients);
        for(unsigned int q = 0; q < xc.n_q_points; ++q)
        {
          vector const w  = vc.get_value(q);
          vector const gz = zc.get_gradient(q);
          xc.submit_gradient(coefficient_tensor(
                               [&](tensor const & G) { return -((trace(G) * w - G * w) * gz); }),
                             q);
        }
        xc.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
      },
      [&](unsigned int const f) {
        u_m.reinit(f), u_p.reinit(f), x.reinit(f), z_m.reinit(f), z_p.reinit(f);
        u_m.gather_evaluate(u, dealii::EvaluationFlags::values);
        u_p.gather_evaluate(u, dealii::EvaluationFlags::values);
        z_m.gather_evaluate(z, dealii::EvaluationFlags::values);
        z_p.gather_evaluate(z, dealii::EvaluationFlags::values);
        for(unsigned int q = 0; q < x.n_q_points; ++q)
        {
          vector const n   = x.normal_vector(q);
          vector const avg = 0.5 * (u_m.get_value(q) + u_p.get_value(q));
          scalar const jz  = z_m.get_value(q) - z_p.get_value(q);
          x.submit_gradient(
            coefficient_tensor([&](tensor const & G) { return (avg * nanson(G, n)) * jz; }), q);
        }
        x.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
      },
      [&](unsigned int const f) {
        u_m.reinit(f), x.reinit(f), z_m.reinit(f);
        u_m.gather_evaluate(u, dealii::EvaluationFlags::values);
        z_m.gather_evaluate(z, dealii::EvaluationFlags::values);
        auto const id   = mf.get_boundary_id(f);
        auto const type = bc->velocity->get_boundary_type(id);
        for(unsigned int q = 0; q < x.n_q_points; ++q)
        {
          vector const value_m = IncNS::calculate_interior_value(q, u_m, OperatorType::full);
          vector const value_p =
            use_bc ? IncNS::calculate_exterior_value<dim, Number>(
                       value_m, q, u_m, OperatorType::full, type, id, bc->velocity, time) :
                     value_m;
          vector const avg = 0.5 * (value_m + value_p);
          vector const n   = x.normal_vector(q);
          scalar const zq  = z_m.get_value(q);
          x.submit_gradient(
            coefficient_tensor([&](tensor const & G) { return (avg * nanson(G, n)) * zq; }), q);
        }
        x.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
      });
    X_bar.compress(dealii::VectorOperation::add);
  }

  /*
   * Transpose of the derivative of the viscous penalty parameter tau = S / V (per cell, owned and
   * ghost cells): X_bar += tau_bar [ (1/V) sum_F w_F int div_Gamma(phi) ds - S/V^2 int div(phi) ].
   */
  void
  penalty_parameter_derivative_transpose(VectorType &                          X_bar,
                                         dealii::AlignedVector<scalar> const & tau_bar) const
  {
    PenaltyGeometry const & pg = penalty_geometry();
    for(unsigned int e = 0; e < pg.batch.size(); ++e)
    {
      double const tb = tau_bar[pg.batch[e]][pg.lane[e]];
      if(tb == 0.0)
        continue;
      double const *                          c     = &pg.coefficients[e * pg.n_dofs];
      dealii::types::global_dof_index const * index = &pg.dof_indices[e * pg.n_dofs];
      for(unsigned int j = 0; j < pg.n_dofs; ++j)
        X_bar(index[j]) += tb * c[j];
    }
    X_bar.compress(dealii::VectorOperation::add);
  }

  /*
   * Transpose of the derivatives of the divergence / continuity penalty parameters (owned and ghost
   * cells): dtau = f (a dV + b dI), dV = int div(dx) dx, dI = int |u_pen| div(dx) dx.
   */
  void
  penalty_terms_parameter_derivative_transpose(VectorType &                          X_bar,
                                               dealii::AlignedVector<scalar> const & tau_bar,
                                               VectorType const &                    u_pen,
                                               bool const continuity) const
  {
    auto const &       param        = fluid->pde_operator->get_parameters();
    auto const &       mf           = fluid->pde_operator->get_matrix_free();
    unsigned int const du           = dof_u();
    unsigned int const n            = mf.n_cell_batches() + mf.n_ghost_cell_batches();
    auto const         element_type = get_element_type(mf.get_dof_handler(du).get_triangulation());
    bool const         convective =
      param.type_penalty_parameter == IncNS::TypePenaltyParameter::ConvectiveTerm or
      param.type_penalty_parameter == IncNS::TypePenaltyParameter::ViscousAndConvectiveTerms;
    bool const viscous =
      param.type_penalty_parameter == IncNS::TypePenaltyParameter::ViscousTerm or
      param.type_penalty_parameter == IncNS::TypePenaltyParameter::ViscousAndConvectiveTerms;
    double const factor =
      continuity ? param.continuity_penalty_factor : param.divergence_penalty_factor;
    scalar const     nu = dealii::make_vectorized_array<Number>(param.viscosity);
    GhostGuard const g1(u_pen);

    CellIntegrator vel(mf, du, quad()), x(mf, du, quad());
    for(unsigned int c = 0; c < n; ++c)
    {
      vel.reinit(c), x.reinit(c);
      vel.read_dof_values(u_pen);
      vel.evaluate(dealii::EvaluationFlags::values);
      scalar V = scalar(0.), I = scalar(0.);
      for(unsigned int q = 0; q < vel.n_q_points; ++q)
      {
        V += vel.JxW(q);
        I += vel.JxW(q) * vel.get_value(q).norm();
      }
      scalar const U     = I / V;
      scalar const h_eff = calculate_high_order_element_length(
        calculate_characteristic_element_length(V, dim, element_type), param.degree_u, true);
      // dU = (dI - U dV) / V, dh_eff = h_eff dV / (dim V)
      scalar a = scalar(0.), b = scalar(0.);
      if(continuity)
      {
        if(convective)
          a += -U / V, b += 1. / V;
        if(viscous)
          a += -nu / (h_eff * double(dim) * V);
      }
      else if(convective)
      {
        a += -U * h_eff / V + U * h_eff / (double(dim) * V);
        b += h_eff / V;
      }
      scalar const tb = factor * tau_bar[c];
      for(unsigned int q = 0; q < vel.n_q_points; ++q)
      {
        tensor       H;
        scalar const s = tb * (a + b * vel.get_value(q).norm());
        for(unsigned int d = 0; d < dim; ++d)
          H[d][d] = s;
        x.submit_gradient(H, q);
      }
      x.integrate(dealii::EvaluationFlags::gradients);
      x.distribute_local_to_global(X_bar);
    }
    X_bar.compress(dealii::VectorOperation::add);
  }

  // viscous term (see viscous_derivative), penalty parameter chain included
  void
  viscous_derivative_transpose(VectorType &       X_bar,
                               VectorType const & u,
                               VectorType const & z,
                               double const       time) const
  {
    auto const         kernel = fluid->pde_operator->get_viscous_kernel();
    auto const &       kdata  = kernel->get_data();
    auto const &       mf     = fluid->pde_operator->get_matrix_free();
    unsigned int const du = dof_u(), qi = quad();
    bool const         divergence_form =
      kdata.formulation_viscous_term == IncNS::FormulationViscousTerm::DivergenceFormulation;
    bool const symmetrized_penalty =
      divergence_form and
      kdata.penalty_term_div_formulation == IncNS::PenaltyTermDivergenceFormulation::Symmetrized;
    scalar const nu = dealii::make_vectorized_array<Number>(kdata.viscosity);
    Number const factor =
      IP::get_penalty_factor<dim, Number>(mf.get_dof_handler(du).get_fe().degree,
                                          get_element_type(
                                            mf.get_dof_handler(du).get_triangulation()),
                                          kdata.IP_factor);
    dealii::AlignedVector<scalar> tau_cell, dtau_cell, tau_bar = zero_cell_data();
    {
      VectorType zero;
      fluid->pde_operator->initialize_vector_velocity(zero);
      penalty_parameter_derivative(tau_cell, dtau_cell, zero);
    }

    auto const F = [divergence_form](tensor const & A) {
      return divergence_form ? tensor(A + transpose(A)) : A;
    };
    auto const P = [symmetrized_penalty](vector const & J, vector const & n) {
      return symmetrized_penalty ? vector(J + (J * n) * n) : J;
    };
    auto const dP = [symmetrized_penalty](vector const & J, vector const & n, vector const & dn) {
      return symmetrized_penalty ? vector((J * dn) * n + (J * n) * dn) : vector();
    };
    auto const normal_derivative = [](tensor const & G, vector const & n) {
      return vector(-(transpose(G) * n) + (n * (G * n)) * n);
    };
    auto const div_gamma = [](tensor const & G, vector const & n) {
      return trace(G) - n * (G * n);
    };
    tensor const O;
    auto const   flags = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;

    GhostGuard const g1(u), g2(z);
    CellIntegrator   vc(mf, du, qi), zc(mf, du, qi), xc(mf, du, qi);
    FaceIntegratorU  u_m(mf, true, du, qi), u_p(mf, false, du, qi);
    FaceIntegratorU  z_m(mf, true, du, qi), z_p(mf, false, du, qi);
    FaceIntegratorU  x_m(mf, true, du, qi), x_p(mf, false, du, qi);

    for_all_batches(
      [&](unsigned int const c) {
        vc.reinit(c), zc.reinit(c), xc.reinit(c);
        vc.gather_evaluate(u, dealii::EvaluationFlags::gradients);
        zc.gather_evaluate(z, dealii::EvaluationFlags::gradients);
        for(unsigned int q = 0; q < vc.n_q_points; ++q)
        {
          tensor const gu = vc.get_gradient(q);
          tensor const gz = zc.get_gradient(q);
          tensor const Fu = nu * F(gu);
          xc.submit_gradient(coefficient_tensor([&](tensor const & G) {
                               return scalar_product(-nu * F(gu * G) - Fu * transpose(G) +
                                                       trace(G) * Fu,
                                                     gz);
                             }),
                             q);
        }
        xc.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
      },
      [&](unsigned int const f) {
        u_m.reinit(f), u_p.reinit(f), z_m.reinit(f), z_p.reinit(f), x_m.reinit(f), x_p.reinit(f);
        u_m.gather_evaluate(u, flags);
        u_p.gather_evaluate(u, flags);
        z_m.gather_evaluate(z, flags);
        z_p.gather_evaluate(z, flags);

        scalar const t_m = u_m.read_cell_data(tau_cell), t_p = u_p.read_cell_data(tau_cell);
        scalar const tau = std::max(t_m, t_p) * factor;
        scalar       w_m, w_p;
        for(unsigned int l = 0; l < scalar::size(); ++l)
        {
          double const tol = 1.e-10 * std::max(std::abs(t_m[l]), std::abs(t_p[l]));
          w_m[l]           = t_m[l] > t_p[l] + tol ? 1. : t_p[l] > t_m[l] + tol ? 0. : 0.5;
          w_p[l]           = 1. - w_m[l];
        }
        scalar c = scalar(0.);
        for(unsigned int q = 0; q < u_m.n_q_points; ++q)
        {
          vector const n   = u_m.normal_vector(q);
          vector const v_m = u_m.get_value(q), v_p = u_p.get_value(q);
          tensor const g_m = u_m.get_gradient(q), g_p = u_p.get_gradient(q);
          vector const J   = v_m - v_p;
          vector const zj  = z_m.get_value(q) - z_p.get_value(q);
          tensor const gzm = z_m.get_gradient(q), gzp = z_p.get_gradient(q);
          tensor const T    = kernel->calculate_gradient_flux(v_m, v_p, n, nu);
          vector const flux = nu * 0.5 * (F(g_m) * n + F(g_p) * n) - nu * tau * P(J, n);

          auto const E = [&](tensor const & G_m, tensor const & G_p, scalar const & dtau) {
            vector const dn   = normal_derivative(G_m, n);
            scalar const dsds = div_gamma(G_m, n);
            tensor const dT   = kernel->calculate_gradient_flux(v_m, v_p, dn, nu);
            vector const dflux =
              nu * 0.5 * (-F(g_m * G_m) * n + F(g_m) * dn - F(g_p * G_p) * n + F(g_p) * dn) -
              nu * dtau * P(J, n) - nu * tau * dP(J, n, dn);
            return scalar_product(dT - T * transpose(G_m) + dsds * T, gzm) +
                   scalar_product(dT - T * transpose(G_p) + dsds * T, gzp) -
                   (dflux + dsds * flux) * zj;
          };
          x_m.submit_gradient(
            coefficient_tensor([&](tensor const & G) { return E(G, O, scalar(0.)); }), q);
          x_p.submit_gradient(
            coefficient_tensor([&](tensor const & G) { return E(O, G, scalar(0.)); }), q);
          c += u_m.JxW(q) * E(O, O, scalar(1.));
        }
        x_m.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
        x_p.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
        add_cell_data(tau_bar, u_m, factor * w_m * c);
        add_cell_data(tau_bar, u_p, factor * w_p * c);
      },
      [&](unsigned int const f) {
        u_m.reinit(f), z_m.reinit(f), x_m.reinit(f);
        u_m.gather_evaluate(u, flags);
        z_m.gather_evaluate(z, flags);
        scalar const tau  = u_m.read_cell_data(tau_cell) * factor;
        auto const   id   = mf.get_boundary_id(f);
        auto const   type = bc->velocity->get_boundary_type(id);
        scalar       c    = scalar(0.);
        for(unsigned int q = 0; q < u_m.n_q_points; ++q)
        {
          vector const n   = u_m.normal_vector(q);
          vector const v_m = IncNS::calculate_interior_value(q, u_m, OperatorType::full);
          vector const v_p = IncNS::calculate_exterior_value<dim, Number>(
            v_m, q, u_m, OperatorType::full, type, id, bc->velocity, time);
          vector const J    = v_m - v_p;
          tensor const g_m  = u_m.get_gradient(q);
          vector const ng_m = F(g_m) * n;
          vector const ng_p =
            IncNS::calculate_exterior_normal_gradient<dim, Number>(ng_m,
                                                                   q,
                                                                   u_m,
                                                                   OperatorType::full,
                                                                   type,
                                                                   id,
                                                                   bc->velocity,
                                                                   time,
                                                                   kdata.variable_normal_vector);
          tensor const T    = kernel->calculate_gradient_flux(v_m, v_p, n, nu);
          vector const flux = nu * 0.5 * (ng_m + ng_p) - nu * tau * P(J, n);
          vector const zq   = z_m.get_value(q);
          tensor const gz   = z_m.get_gradient(q);

          auto const E = [&](tensor const & G, scalar const & dtau) {
            vector const dn    = normal_derivative(G, n);
            scalar const dsds  = div_gamma(G, n);
            vector const dng_m = -F(g_m * G) * n + F(g_m) * dn;
            vector const dng_p =
              IncNS::calculate_exterior_normal_gradient<dim, Number>(dng_m,
                                                                     q,
                                                                     u_m,
                                                                     OperatorType::homogeneous,
                                                                     type,
                                                                     id,
                                                                     bc->velocity,
                                                                     time,
                                                                     kdata.variable_normal_vector);
            tensor const dT = kernel->calculate_gradient_flux(v_m, v_p, dn, nu);
            vector const dflux =
              nu * 0.5 * (dng_m + dng_p) - nu * dtau * P(J, n) - nu * tau * dP(J, n, dn);
            return scalar_product(dT - T * transpose(G) + dsds * T, gz) -
                   (dflux + dsds * flux) * zq;
          };
          x_m.submit_gradient(
            coefficient_tensor([&](tensor const & G) { return E(G, scalar(0.)); }), q);
          c += u_m.JxW(q) * E(O, scalar(1.));
        }
        x_m.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
        add_cell_data(tau_bar, u_m, factor * c);
      });
    X_bar.compress(dealii::VectorOperation::add);
    penalty_parameter_derivative_transpose(X_bar, tau_bar);
  }

  // convective term of one history velocity u (see convective_derivative), z scaled by the caller
  void
  convective_derivative_transpose(VectorType &       X_bar,
                                  VectorType &       W_bar,
                                  VectorType const & u,
                                  VectorType const & z,
                                  double const       time) const
  {
    auto const         kernel = fluid->pde_operator->get_convective_kernel();
    auto const &       kdata  = kernel->get_data();
    auto const &       param  = fluid->pde_operator->get_parameters();
    auto const &       mf     = fluid->pde_operator->get_matrix_free();
    unsigned int const du     = dof_u();
    unsigned int const qi     = fluid->pde_operator->get_quad_index_velocity_overintegration();
    Number const       upwind = kdata.upwind_factor;
    VectorType const & w_vec  = kernel->get_grid_velocity();

    auto const normal_derivative = [](tensor const & G, vector const & n) {
      return vector(-(transpose(G) * n) + (n * (G * n)) * n);
    };
    auto const div_gamma = [](tensor const & G, vector const & n) {
      return trace(G) - n * (G * n);
    };
    double const tol  = kink_tolerance;
    auto const   sign = [tol](scalar const & a, scalar const & scale) {
      scalar sgn;
      for(unsigned int l = 0; l < scalar::size(); ++l)
        sgn[l] =
          std::abs(a[l]) <= tol * std::max<Number>(1., scale[l]) ? 0. : (a[l] > 0 ? 1. : -1.);
      return sgn;
    };
    tensor const O;
    vector const o;

    GhostGuard const g1(u), g2(z), g3(w_vec);
    CellIntegrator   vc(mf, du, qi), zc(mf, du, qi), wc(mf, du, qi), xc(mf, du, qi);
    FaceIntegratorU  u_m(mf, true, du, qi), u_p(mf, false, du, qi), z_m(mf, true, du, qi),
      z_p(mf, false, du, qi), w(mf, true, du, qi), x(mf, true, du, qi), dw(mf, true, du, qi);

    for_all_batches(
      [&](unsigned int const c) {
        vc.reinit(c), zc.reinit(c), wc.reinit(c), xc.reinit(c);
        vc.gather_evaluate(u, dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);
        zc.gather_evaluate(z, dealii::EvaluationFlags::values);
        wc.gather_evaluate(w_vec, dealii::EvaluationFlags::values);
        for(unsigned int q = 0; q < vc.n_q_points; ++q)
        {
          tensor const gu = vc.get_gradient(q);
          vector const r  = vc.get_value(q) - wc.get_value(q);
          vector const zq = zc.get_value(q);
          xc.submit_gradient(coefficient_tensor([&](tensor const & G) {
                               return (-(gu * G) * r + trace(G) * (gu * r)) * zq;
                             }),
                             q);
          wc.submit_value(-(transpose(gu) * zq), q);
        }
        xc.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
        wc.integrate_scatter(dealii::EvaluationFlags::values, W_bar);
      },
      [&](unsigned int const f) {
        u_m.reinit(f), u_p.reinit(f), z_m.reinit(f), z_p.reinit(f), w.reinit(f), x.reinit(f),
          dw.reinit(f);
        u_m.gather_evaluate(u, dealii::EvaluationFlags::values);
        u_p.gather_evaluate(u, dealii::EvaluationFlags::values);
        z_m.gather_evaluate(z, dealii::EvaluationFlags::values);
        z_p.gather_evaluate(z, dealii::EvaluationFlags::values);
        w.gather_evaluate(w_vec, dealii::EvaluationFlags::values);
        for(unsigned int q = 0; q < u_m.n_q_points; ++q)
        {
          vector const n   = u_m.normal_vector(q);
          vector const v_m = u_m.get_value(q), v_p = u_p.get_value(q), wq = w.get_value(q);
          vector const zm = z_m.get_value(q), zp = z_p.get_value(q);
          vector const avg  = 0.5 * (v_m + v_p);
          vector const J    = v_m - v_p;
          scalar const a    = avg * n - wq * n;
          scalar const sgn  = sign(a, avg.norm() + wq.norm());
          vector const flux = a * avg + 0.5 * upwind * std::abs(a) * J;

          auto const E = [&](tensor const & G, vector const & dwq) {
            vector const dn    = normal_derivative(G, n);
            scalar const dsds  = div_gamma(G, n);
            scalar const da    = avg * dn - dwq * n - wq * dn;
            vector const dflux = da * avg + 0.5 * upwind * sgn * da * J;
            return (dflux - da * v_m + dsds * (flux - a * v_m)) * zm +
                   (-dflux + da * v_p + dsds * (-flux + a * v_p)) * zp;
          };
          x.submit_gradient(coefficient_tensor([&](tensor const & G) { return E(G, o); }), q);
          dw.submit_value(coefficient_vector([&](vector const & e) { return E(O, e); }), q);
        }
        x.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
        dw.integrate_scatter(dealii::EvaluationFlags::values, W_bar);
      },
      [&](unsigned int const f) {
        u_m.reinit(f), z_m.reinit(f), w.reinit(f), x.reinit(f), dw.reinit(f);
        u_m.gather_evaluate(u, dealii::EvaluationFlags::values);
        z_m.gather_evaluate(z, dealii::EvaluationFlags::values);
        w.gather_evaluate(w_vec, dealii::EvaluationFlags::values);
        auto const id      = mf.get_boundary_id(f);
        auto const type    = bc->velocity->get_boundary_type(id);
        bool const outflow = type == IncNS::BoundaryTypeU::Neumann and kdata.use_outflow_bc;
        for(unsigned int q = 0; q < u_m.n_q_points; ++q)
        {
          vector const n   = u_m.normal_vector(q);
          vector const v_m = u_m.get_value(q), wq = w.get_value(q), zq = z_m.get_value(q);
          vector const v_p = IncNS::calculate_exterior_value_convective<dim, Number>(
            v_m,
            q,
            u_m,
            OperatorType::full,
            type,
            param.type_dirichlet_bc_convective,
            id,
            bc->velocity,
            time);
          vector const avg = 0.5 * (v_m + v_p);
          vector const J   = v_m - v_p;
          scalar const a   = avg * n - wq * n;
          scalar       sgn = sign(a, avg.norm() + wq.norm());
          if(interface_upwind_mean and type == IncNS::BoundaryTypeU::DirichletCached)
            sgn = scalar(0.);
          scalar indicator = scalar(1.);
          if(outflow)
            for(unsigned int l = 0; l < scalar::size(); ++l)
              indicator[l] = a[l] < 0. ? 0. : 1.;
          vector const flux = indicator * (a * avg + 0.5 * upwind * std::abs(a) * J);

          auto const E = [&](tensor const & G, vector const & dwq) {
            vector const dn   = normal_derivative(G, n);
            scalar const dsds = div_gamma(G, n);
            vector       dv_p;
            if(type == IncNS::BoundaryTypeU::Symmetry)
              dv_p = -2. * ((v_m * dn) * n + (v_m * n) * dn);
            vector const davg  = 0.5 * dv_p;
            scalar const da    = davg * n + avg * dn - dwq * n - wq * dn;
            vector const dflux = indicator * (da * avg + a * davg +
                                              0.5 * upwind * (sgn * da * J - std::abs(a) * dv_p));
            return (dflux - da * v_m + dsds * (flux - a * v_m)) * zq;
          };
          x.submit_gradient(coefficient_tensor([&](tensor const & G) { return E(G, o); }), q);
          dw.submit_value(coefficient_vector([&](vector const & e) { return E(O, e); }), q);
        }
        x.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
        dw.integrate_scatter(dealii::EvaluationFlags::values, W_bar);
      });
    X_bar.compress(dealii::VectorOperation::add);
    W_bar.compress(dealii::VectorOperation::add);
  }

  // divergence penalty term (see divergence_penalty_derivative)
  void
  divergence_penalty_derivative_transpose(VectorType &       X_bar,
                                          VectorType const & u,
                                          VectorType const & u_pen,
                                          VectorType const & z) const
  {
    auto const &                  mf = fluid->pde_operator->get_matrix_free();
    unsigned int const            du = dof_u(), qi = quad();
    dealii::AlignedVector<scalar> tau, dtau, tau_bar = zero_cell_data();
    {
      VectorType zero;
      fluid->pde_operator->initialize_vector_velocity(zero);
      penalty_terms_parameter_derivative(tau, dtau, u_pen, zero, false);
    }
    tensor const     O;
    GhostGuard const g1(u), g2(z);
    CellIntegrator   vc(mf, du, qi), zc(mf, du, qi), xc(mf, du, qi);
    for_all_batches(
      [&](unsigned int const c) {
        vc.reinit(c), zc.reinit(c), xc.reinit(c);
        vc.gather_evaluate(u, dealii::EvaluationFlags::gradients);
        zc.gather_evaluate(z, dealii::EvaluationFlags::gradients);
        scalar const t  = tau[c];
        scalar       cb = scalar(0.);
        for(unsigned int q = 0; q < vc.n_q_points; ++q)
        {
          tensor const gu   = vc.get_gradient(q);
          tensor const gz   = zc.get_gradient(q);
          scalar const divu = trace(gu);
          auto const   E    = [&](tensor const & G, scalar const & dt) {
            tensor       T = -t * divu * transpose(G);
            scalar const s = dt * divu - t * trace(gu * G) + t * divu * trace(G);
            for(unsigned int d = 0; d < dim; ++d)
              T[d][d] += s;
            return scalar_product(T, gz);
          };
          xc.submit_gradient(coefficient_tensor([&](tensor const & G) { return E(G, scalar(0.)); }),
                             q);
          cb += vc.JxW(q) * E(O, scalar(1.));
        }
        tau_bar[c] += cb;
        xc.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
      },
      {},
      {});
    X_bar.compress(dealii::VectorOperation::add);
    penalty_terms_parameter_derivative_transpose(X_bar, tau_bar, u_pen, false);
  }

  // continuity penalty term (see continuity_penalty_derivative)
  void
  continuity_penalty_derivative_transpose(VectorType &       X_bar,
                                          VectorType const & u,
                                          VectorType const & u_pen,
                                          VectorType const & z,
                                          double const       time) const
  {
    auto const &       param = fluid->pde_operator->get_parameters();
    auto const &       mf    = fluid->pde_operator->get_matrix_free();
    unsigned int const du = dof_u(), qi = quad();
    bool const         normal =
      param.continuity_penalty_components == IncNS::ContinuityPenaltyComponents::Normal;
    bool const                    use_bc = param.continuity_penalty_use_boundary_data;
    dealii::AlignedVector<scalar> tau, dtau, tau_bar = zero_cell_data();
    {
      VectorType zero;
      fluid->pde_operator->initialize_vector_velocity(zero);
      penalty_terms_parameter_derivative(tau, dtau, u_pen, zero, true);
    }
    auto const normal_derivative = [](tensor const & G, vector const & n) {
      return vector(-(transpose(G) * n) + (n * (G * n)) * n);
    };
    auto const div_gamma = [](tensor const & G, vector const & n) {
      return trace(G) - n * (G * n);
    };
    auto const fluxes = [&](vector const & J,
                            vector const & n,
                            tensor const & G,
                            scalar const & t,
                            scalar const & dt) {
      vector const dn   = normal_derivative(G, n);
      vector const flux = normal ? vector(t * (J * n) * n) : vector(t * J);
      vector const dflux =
        normal ? vector(dt * (J * n) * n + t * ((J * dn) * n + (J * n) * dn)) : vector(dt * J);
      return vector(dflux + div_gamma(G, n) * flux);
    };
    tensor const     O;
    GhostGuard const g1(u), g2(z);
    FaceIntegratorU  u_m(mf, true, du, qi), u_p(mf, false, du, qi), z_m(mf, true, du, qi),
      z_p(mf, false, du, qi), x(mf, true, du, qi);

    for_all_batches(
      {},
      [&](unsigned int const f) {
        u_m.reinit(f), u_p.reinit(f), z_m.reinit(f), z_p.reinit(f), x.reinit(f);
        u_m.gather_evaluate(u, dealii::EvaluationFlags::values);
        u_p.gather_evaluate(u, dealii::EvaluationFlags::values);
        z_m.gather_evaluate(z, dealii::EvaluationFlags::values);
        z_p.gather_evaluate(z, dealii::EvaluationFlags::values);
        scalar const t = 0.5 * (u_m.read_cell_data(tau) + u_p.read_cell_data(tau));
        scalar       c = scalar(0.);
        for(unsigned int q = 0; q < x.n_q_points; ++q)
        {
          vector const n  = x.normal_vector(q);
          vector const J  = u_m.get_value(q) - u_p.get_value(q);
          vector const zj = z_m.get_value(q) - z_p.get_value(q);
          x.submit_gradient(coefficient_tensor([&](tensor const & G) {
                              return fluxes(J, n, G, t, scalar(0.)) * zj;
                            }),
                            q);
          c += x.JxW(q) * (fluxes(J, n, O, t, scalar(1.)) * zj);
        }
        x.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
        add_cell_data(tau_bar, u_m, 0.5 * c);
        add_cell_data(tau_bar, u_p, 0.5 * c);
      },
      [&](unsigned int const f) {
        if(not use_bc)
          return;
        u_m.reinit(f), z_m.reinit(f), x.reinit(f);
        u_m.gather_evaluate(u, dealii::EvaluationFlags::values);
        z_m.gather_evaluate(z, dealii::EvaluationFlags::values);
        auto const   id   = mf.get_boundary_id(f);
        auto const   type = bc->velocity->get_boundary_type(id);
        scalar const t    = u_m.read_cell_data(tau);
        scalar       c    = scalar(0.);
        for(unsigned int q = 0; q < x.n_q_points; ++q)
        {
          vector const n   = x.normal_vector(q);
          vector const v_m = IncNS::calculate_interior_value(q, u_m, OperatorType::full);
          vector const v_p = IncNS::calculate_exterior_value<dim, Number>(
            v_m, q, u_m, OperatorType::full, type, id, bc->velocity, time);
          vector const J  = v_m - v_p;
          vector const zq = z_m.get_value(q);
          x.submit_gradient(coefficient_tensor([&](tensor const & G) {
                              return fluxes(J, n, G, t, scalar(0.)) * zq;
                            }),
                            q);
          c += x.JxW(q) * (fluxes(J, n, O, t, scalar(1.)) * zq);
        }
        x.integrate_scatter(dealii::EvaluationFlags::gradients, X_bar);
        add_cell_data(tau_bar, u_m, c);
      });
    X_bar.compress(dealii::VectorOperation::add);
    penalty_terms_parameter_derivative_transpose(X_bar, tau_bar, u_pen, true);
  }

  /*
   * Transpose of dR/dx of the coupled step: X_bar, W_bar (velocity space) such that
   * <z_u, dR_u> + <z_p, dR_p> = <X_bar, dX> + <W_bar, dW>.
   */
  void
  residual_derivative_transpose(VectorType &       X_bar,
                                VectorType &       W_bar,
                                StepState const &  state,
                                VectorType const & z_u,
                                VectorType const & z_p) const
  {
    auto const & param = fluid->pde_operator->get_parameters();
    auto const & ti    = *fluid->time_integrator;
    double const time  = ti.get_next_time();
    double const dt    = ti.get_time_step_size();
    fluid->pde_operator->initialize_vector_velocity(X_bar);
    fluid->pde_operator->initialize_vector_velocity(W_bar);

    VectorType c(*state.velocity);
    c *= ti.get_scaling_factor_time_derivative_term();
    for(unsigned int i = 0; i < state.history.size(); ++i)
      c.add(-ti.get_bdf_coefficient(i) / dt, *state.history[i]);
    mass_derivative_transpose(X_bar, c, z_u);

    if(param.convective_problem())
      for(unsigned int i = 0; i < state.history.size(); ++i)
      {
        VectorType zi(z_u);
        zi *= ti.get_extrapolation_coefficient(i);
        convective_derivative_transpose(X_bar, W_bar, *state.history[i], zi, time);
      }
    if(param.viscous_problem())
      viscous_derivative_transpose(X_bar, *state.velocity, z_u, time);
    if(param.use_divergence_penalty)
      divergence_penalty_derivative_transpose(X_bar, *state.velocity, *state.velocity_penalty, z_u);
    if(param.use_continuity_penalty)
      continuity_penalty_derivative_transpose(
        X_bar, *state.velocity, *state.velocity_penalty, z_u, time);
    gradient_derivative_transpose(X_bar, *state.pressure, z_u, time);

    VectorType zp(z_p);
    zp *= -1.0;
    divergence_derivative_transpose(X_bar, *state.velocity, zp, time);
  }

  /*
   * Transpose of traction_derivative: X_bar += (dT/dx)^T s. The forward writes the nodal values
   * face by face with set_dof_values (all dofs of the cell, last face wins); the transpose runs
   * over the faces in reverse order and consumes the dual values it has used. Point values: the
   * coefficients are divided by JxW before submit_gradient.
   */
  void
  traction_derivative_transpose(VectorType &       X_bar,
                                VectorType const & s_in,
                                VectorType const & u,
                                VectorType const & p,
                                VectorType const & u_pen) const
  {
    auto const &       op     = *fluid->pde_operator;
    auto const &       param  = op.get_parameters();
    auto const         kernel = op.get_viscous_kernel();
    auto const &       kdata  = kernel->get_data();
    auto const &       mf     = op.get_matrix_free();
    unsigned int const du     = dof_u();
    unsigned int const dp     = dof_p();
    unsigned int const qn     = op.get_quad_index_velocity_nodal_points();
    bool const         flux   = op.get_interface_traction_flux();
    bool const         conti  = flux and op.use_continuity_penalty_in_traction();
    bool const         symmetrized =
      kdata.formulation_viscous_term == IncNS::FormulationViscousTerm::DivergenceFormulation and
      kdata.penalty_term_div_formulation == IncNS::PenaltyTermDivergenceFormulation::Symmetrized;
    scalar const nu  = dealii::make_vectorized_array<Number>(kdata.viscosity);
    Number const rho = param.density;
    Number const factor =
      IP::get_penalty_factor<dim, Number>(mf.get_dof_handler(du).get_fe().degree,
                                          get_element_type(
                                            mf.get_dof_handler(du).get_triangulation()),
                                          kdata.IP_factor);
    dealii::AlignedVector<scalar> tau_v, dtau_v, tau_c, dtau_c;
    dealii::AlignedVector<scalar> bar_v = zero_cell_data(), bar_c = zero_cell_data();
    {
      VectorType zero;
      op.initialize_vector_velocity(zero);
      if(flux)
        penalty_parameter_derivative(tau_v, dtau_v, zero);
      if(conti)
        penalty_terms_parameter_derivative(tau_c, dtau_c, u_pen, zero, true);
    }
    auto const       g_data = bc->velocity->get_dirichlet_cached_data();
    VectorType       s(s_in);
    tensor const     O;
    GhostGuard const g1(u), g2(p);
    FaceIntegratorU  vel(mf, true, du, qn), x(mf, true, du, qn), sv(mf, true, du, qn);
    FaceIntegratorP  pr(mf, true, dp, qn);

    unsigned int const n_inner = mf.n_inner_face_batches();
    for(unsigned int f = n_inner + mf.n_boundary_face_batches(); f-- > n_inner;)
    {
      auto const id   = mf.get_boundary_id(f);
      auto const type = bc->velocity->get_boundary_type(id);
      if(type != IncNS::BoundaryTypeU::DirichletCached and not bc->velocity->is_neumann_cached(id))
        continue;
      bool const face_flux = flux and type == IncNS::BoundaryTypeU::DirichletCached;

      vel.reinit(f), x.reinit(f), pr.reinit(f), sv.reinit(f);
      vel.gather_evaluate(u, dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);
      pr.gather_evaluate(p, dealii::EvaluationFlags::values);
      sv.read_dof_values(s);
      scalar tv = scalar(0.), tc = scalar(0.), cv = scalar(0.), cc = scalar(0.);
      if(face_flux)
        tv = factor * vel.read_cell_data(tau_v);
      if(face_flux and conti)
        tc = vel.read_cell_data(tau_c);

      unsigned int const local_face = mf.get_face_info(f).interior_face_no;
      auto const &       nodal = mf.get_shape_info(du, qn).face_to_cell_index_nodal[local_face];
      for(unsigned int q = 0; q < vel.n_q_points; ++q)
      {
        vector const n    = vel.normal_vector(q);
        tensor const gu   = vel.get_gradient(q);
        scalar const pq   = pr.get_value(q);
        vector const sbar = sv.get_dof_value(nodal[q]);
        vector       J;
        if(face_flux)
          J =
            2.0 * (vel.get_value(q) - FunctionEvaluator<1, dim, Number>::value(*g_data, f, q, qn));

        auto const E = [&](tensor const & G, scalar const & dtv, scalar const & dtc) {
          vector const dn = -(transpose(G) * n) + (n * (G * n)) * n;
          tensor const dg = -(gu * G);
          vector dT = nu * (dg + transpose(dg)) * n + nu * (gu + transpose(gu)) * dn - pq * dn;
          if(face_flux)
          {
            vector const P  = symmetrized ? vector(J + (J * n) * n) : J;
            vector const dP = symmetrized ? vector((J * dn) * n + (J * n) * dn) : vector();
            dT -= nu * (dtv * P + tv * dP);
            if(conti)
              dT -= dtc * (J * n) * n + tc * ((J * dn) * n + (J * n) * dn);
          }
          return rho * (dT * sbar);
        };
        x.submit_gradient(coefficient_tensor(
                            [&](tensor const & G) { return E(G, scalar(0.), scalar(0.)); }) /
                            x.JxW(q),
                          q);
        cv += E(O, scalar(1.), scalar(0.));
        cc += E(O, scalar(0.), scalar(1.));
      }
      x.integrate(dealii::EvaluationFlags::gradients);
      x.distribute_local_to_global(X_bar);
      if(face_flux)
        add_cell_data(bar_v, vel, factor * cv);
      if(face_flux and conti)
        add_cell_data(bar_c, vel, cc);
      // the forward overwrites all dofs of the cell: these duals are consumed
      for(unsigned int i = 0; i < sv.dofs_per_cell; ++i)
        sv.begin_dof_values()[i] = scalar(0.);
      sv.set_dof_values(s);
    }
    X_bar.compress(dealii::VectorOperation::add);
    if(flux)
      penalty_parameter_derivative_transpose(X_bar, bar_v);
    if(conti)
      penalty_terms_parameter_derivative_transpose(X_bar, bar_c, u_pen, true);
  }

  /*
   * Dot-product tests of the transposes at the actual state with random dX, dW, z, s:
   *   <z, dR[dX, dW]> = <X_bar, dX> + <W_bar, dW>  and  <s, dT[dX]> = <X_bar_T, dX>,
   * term by term and for the complete step.
   */
  void
  check_transpose(StepState const & state) const
  {
    auto const & param = fluid->pde_operator->get_parameters();
    auto const & ti    = *fluid->time_integrator;
    double const time  = ti.get_next_time();
    auto const   rnd   = [&](VectorType & v, bool pressure, unsigned int seed) {
      if(pressure)
        fluid->pde_operator->initialize_vector_pressure(v);
      else
        fluid->pde_operator->initialize_vector_velocity(v);
      std::mt19937 gen(seed + 17 * dealii::Utilities::MPI::this_mpi_process(mpi_comm));
      std::uniform_real_distribution<double> dist(-1., 1.);
      for(unsigned int i = 0; i < v.locally_owned_size(); ++i)
        v.local_element(i) = dist(gen);
    };
    VectorType dX, dW, z_u, z_p, s;
    rnd(dX, false, 1), rnd(dW, false, 2), rnd(z_u, false, 3), rnd(z_p, true, 4), rnd(s, false, 5);
    VectorType const & u  = *state.velocity;
    VectorType const & p  = *state.pressure;
    VectorType const & up = *state.velocity_penalty;

    auto const test = [&](std::string const &                                     name,
                          std::function<void(VectorType &)> const &               forward,
                          VectorType const &                                      dual,
                          std::function<void(VectorType &, VectorType &)> const & transpose) {
      VectorType r, X_bar, W_bar;
      forward(r);
      double const lhs = dual * r;
      fluid->pde_operator->initialize_vector_velocity(X_bar);
      fluid->pde_operator->initialize_vector_velocity(W_bar);
      transpose(X_bar, W_bar);
      double const rhs = X_bar * dX + W_bar * dW;
      pcout << "  transpose " << std::setw(14) << std::left << name << std::right
            << " <z,dR> = " << std::scientific << std::setprecision(10) << std::setw(18) << lhs
            << "  <dR^T z,dX> = " << std::setw(18) << rhs << "  rel " << std::setprecision(2)
            << std::abs(lhs - rhs) / std::max(1e-300, std::abs(lhs)) << std::endl;
    };

    pcout << std::endl << "Dot-product tests of the shape derivative transposes:" << std::endl;
    test(
      "mass",
      [&](VectorType & r) { mass_derivative(r, u, dX); },
      z_u,
      [&](VectorType & X, VectorType &) { mass_derivative_transpose(X, u, z_u); });
    test(
      "gradient",
      [&](VectorType & r) { gradient_derivative(r, p, dX, time); },
      z_u,
      [&](VectorType & X, VectorType &) { gradient_derivative_transpose(X, p, z_u, time); });
    test(
      "divergence",
      [&](VectorType & r) { divergence_derivative(r, u, dX, time); },
      z_p,
      [&](VectorType & X, VectorType &) { divergence_derivative_transpose(X, u, z_p, time); });
    if(param.viscous_problem())
      test(
        "viscous",
        [&](VectorType & r) { viscous_derivative(r, u, dX, time); },
        z_u,
        [&](VectorType & X, VectorType &) { viscous_derivative_transpose(X, u, z_u, time); });
    if(param.convective_problem())
      test(
        "convective",
        [&](VectorType & r) { convective_derivative(r, *state.history[0], dX, dW, time); },
        z_u,
        [&](VectorType & X, VectorType & W) {
          convective_derivative_transpose(X, W, *state.history[0], z_u, time);
        });
    if(param.use_divergence_penalty)
      test(
        "div. penalty",
        [&](VectorType & r) { divergence_penalty_derivative(r, u, up, dX); },
        z_u,
        [&](VectorType & X, VectorType &) {
          divergence_penalty_derivative_transpose(X, u, up, z_u);
        });
    if(param.use_continuity_penalty)
      test(
        "conti penalty",
        [&](VectorType & r) { continuity_penalty_derivative(r, u, up, dX, time); },
        z_u,
        [&](VectorType & X, VectorType &) {
          continuity_penalty_derivative_transpose(X, u, up, z_u, time);
        });
    test(
      "traction",
      [&](VectorType & r) { traction_derivative(r, u, p, up, dX); },
      s,
      [&](VectorType & X, VectorType &) { traction_derivative_transpose(X, s, u, p, up); });

    // complete step residual
    {
      VectorType r_u, r_p, X_bar, W_bar;
      residual_derivative(r_u, r_p, state, dX, dW);
      double const lhs = z_u * r_u + z_p * r_p;
      residual_derivative_transpose(X_bar, W_bar, state, z_u, z_p);
      double const rhs = X_bar * dX + W_bar * dW;
      pcout << "  transpose step           <z,dR> = " << std::scientific << std::setprecision(10)
            << std::setw(18) << lhs << "  <dR^T z,dX> = " << std::setw(18) << rhs << "  rel "
            << std::setprecision(2) << std::abs(lhs - rhs) / std::max(1e-300, std::abs(lhs))
            << std::endl;
    }
  }

  /*
   * Verification of the analytic derivatives against central differences of the operators of
   * ExaDG (diagnostics in the first time step). Prints the relative difference for several eps:
   * it decreases like eps^2 down to round-off.
   */
  void
  verify() const
  {
    VectorType dx, dX;
    smooth_test_perturbation(dx, 1.e-2);
    grid_perturbation_velocity_space(dX, dx);

    VectorType u;
    fluid->pde_operator->initialize_vector_velocity(u);
    for(unsigned int i = 0; i < u.locally_owned_size(); ++i)
      u.local_element(i) = std::sin(1.0 + 0.37 * i);

    pcout << std::endl
          << "Shape derivative verification (central differences of the ExaDG operators on the "
          << "moved grid, |dX| = " << dX.l2_norm() << "):" << std::endl;

    // mass term
    {
      VectorType analytic;
      mass_derivative(analytic, u, dX);
      auto const op = [&](VectorType & dst) {
        fluid->pde_operator->initialize_vector_velocity(dst);
        fluid->pde_operator->apply_mass_operator(dst, u);
      };
      report("mass", analytic, op, dx);
    }

    double const time = fluid->time_integrator->get_next_time();

    // pressure gradient term
    {
      VectorType p;
      fluid->pde_operator->initialize_vector_pressure(p);
      for(unsigned int i = 0; i < p.locally_owned_size(); ++i)
        p.local_element(i) = std::cos(0.3 + 0.53 * i);
      VectorType analytic;
      gradient_derivative(analytic, p, dX, time);
      auto const op = [&](VectorType & dst) {
        fluid->pde_operator->initialize_vector_velocity(dst);
        fluid->pde_operator->evaluate_pressure_gradient_term(dst, p, time);
      };
      report("pressure gradient", analytic, op, dx);
    }

    // velocity divergence term
    {
      VectorType analytic;
      divergence_derivative(analytic, u, dX, time);
      auto const op = [&](VectorType & dst) {
        fluid->pde_operator->initialize_vector_pressure(dst);
        fluid->pde_operator->evaluate_velocity_divergence_term(dst, u, time);
      };
      report("velocity divergence", analytic, op, dx);
    }

    // viscous term: an operator of ExaDG sharing the viscous kernel (penalty parameter) of the
    // fluid solver
    {
      auto const &                    param = fluid->pde_operator->get_parameters();
      IncNS::ViscousOperatorData<dim> data;
      data.kernel_data          = fluid->pde_operator->get_viscous_kernel()->get_data();
      data.bc                   = bc->velocity;
      data.dof_index            = dof_u();
      data.quad_index           = quad();
      data.use_cell_based_loops = param.use_cell_based_face_loops;
      dealii::AffineConstraints<Number> constraints;
      constraints.close();
      IncNS::ViscousOperator<dim, Number> viscous;
      viscous.initialize(fluid->pde_operator->get_matrix_free(),
                         constraints,
                         data,
                         fluid->pde_operator->get_viscous_kernel());
      viscous.set_time(time);

      VectorType analytic, tie_mask;
      viscous_derivative(analytic, u, dX, time, &tie_mask);
      auto const op = [&](VectorType & dst) {
        fluid->pde_operator->initialize_vector_velocity(dst);
        viscous.evaluate(dst, u);
      };
      report("viscous (SIPG)", analytic, op, dx);

      // faces with tau^- = tau^+ (kink of the max): the central difference has an O(eps) error
      // on the adjacent cells, elsewhere O(eps^2); restriction of the check to both sets
      report_split("viscous", analytic, tie_mask, op, dx);

      // directional derivative in direction +dx against the one-sided second-order difference
      // (-3 A(x) + 4 A(x + eps dx) - A(x + 2 eps dx)) / (2 eps)
      VectorType directional;
      viscous_derivative(directional, u, dX, time, nullptr, true);
      pcout << "  " << std::left << std::setw(28) << "viscous, one-sided" << std::right
            << " |analytic| = " << std::scientific << std::setprecision(3) << directional.l2_norm();
      for(double const eps : {1.e-2, 1.e-3, 1.e-4})
      {
        VectorType f0, f1, f2;
        op(f0);
        move(dx, eps);
        op(f1);
        move(dx, 2. * eps);
        op(f2);
        restore();
        f0 *= -3.;
        f0.add(4., f1, -1., f2);
        f0 *= 0.5 / eps;
        f0.add(-1., directional);
        pcout << ", eps " << eps << ": " << f0.l2_norm() / directional.l2_norm();
      }
      pcout << std::defaultfloat << std::endl;
    }

    // explicit convective term with grid velocity
    {
      VectorType dW;
      grid_velocity_perturbation(dW, dx);
      VectorType analytic, kink_mask;
      convective_derivative(analytic, u, dX, dW, time, &kink_mask);
      auto const op = [&](VectorType & dst) {
        fluid->pde_operator->initialize_vector_velocity(dst);
        fluid->pde_operator->evaluate_convective_term(dst, u, time);
      };
      pcout << "  (|dW| = " << dW.l2_norm() << ")" << std::endl;
      report("convective (ALE)", analytic, op, dx);
      report_split("convective", analytic, kink_mask, op, dx);
    }

    // divergence and continuity penalty terms, penalty parameters recomputed on the moved grid
    // from a fixed velocity u_pen (own kernels and operators of ExaDG, the solver is not touched)
    {
      auto const & param = fluid->pde_operator->get_parameters();
      VectorType   u_pen;
      fluid->pde_operator->initialize_vector_velocity(u_pen);
      for(unsigned int i = 0; i < u_pen.locally_owned_size(); ++i)
        u_pen.local_element(i) = 0.5 + std::cos(2.0 + 0.71 * i);
      auto const & mf = fluid->pde_operator->get_matrix_free();

      IncNS::Operators::DivergencePenaltyKernelData div_data;
      div_data.type_penalty_parameter = param.type_penalty_parameter;
      div_data.viscosity              = param.viscosity;
      div_data.degree                 = param.degree_u;
      div_data.penalty_factor         = param.divergence_penalty_factor;
      auto div_kernel = std::make_shared<IncNS::Operators::DivergencePenaltyKernel<dim, Number>>();
      div_kernel->reinit(mf, dof_u(), quad(), div_data);
      IncNS::DivergencePenaltyData div_op_data;
      div_op_data.dof_index  = dof_u();
      div_op_data.quad_index = quad();
      IncNS::DivergencePenaltyOperator<dim, Number> div_penalty;
      div_penalty.initialize(mf, div_op_data, div_kernel);

      VectorType analytic;
      divergence_penalty_derivative(analytic, u, u_pen, dX);
      report(
        "divergence penalty",
        analytic,
        [&](VectorType & dst) {
          fluid->pde_operator->initialize_vector_velocity(dst);
          div_penalty.update(u_pen);
          div_penalty.apply(dst, u);
        },
        dx);

      IncNS::Operators::ContinuityPenaltyKernelData conti_data;
      conti_data.type_penalty_parameter = param.type_penalty_parameter;
      conti_data.which_components       = param.continuity_penalty_components;
      conti_data.viscosity              = param.viscosity;
      conti_data.degree                 = param.degree_u;
      conti_data.penalty_factor         = param.continuity_penalty_factor;
      auto conti_kernel =
        std::make_shared<IncNS::Operators::ContinuityPenaltyKernel<dim, Number>>();
      conti_kernel->reinit(mf, dof_u(), quad(), conti_data);
      IncNS::ContinuityPenaltyData<dim> conti_op_data;
      conti_op_data.dof_index         = dof_u();
      conti_op_data.quad_index        = quad();
      conti_op_data.use_boundary_data = param.continuity_penalty_use_boundary_data;
      conti_op_data.bc                = bc->velocity;
      IncNS::ContinuityPenaltyOperator<dim, Number> conti_penalty;
      conti_penalty.initialize(mf, conti_op_data, conti_kernel);

      continuity_penalty_derivative(analytic, u, u_pen, dX, time);
      report(
        "continuity penalty",
        analytic,
        [&](VectorType & dst) {
          fluid->pde_operator->initialize_vector_velocity(dst);
          conti_penalty.update(u_pen);
          conti_penalty.evaluate(dst, u, time);
        },
        dx);

      // interface traction (ExaDG's interpolate_stress_bc; the continuity penalty parameter of the
      // solver is recomputed from u_pen on the moved grid as in the coupled step)
      VectorType p;
      fluid->pde_operator->initialize_vector_pressure(p);
      for(unsigned int i = 0; i < p.locally_owned_size(); ++i)
        p.local_element(i) = std::cos(0.3 + 0.53 * i);
      traction_derivative(analytic, u, p, u_pen, dX);
      auto const solver_conti_kernel = fluid->pde_operator->get_continuity_penalty_kernel();
      report(
        "interface traction",
        analytic,
        [&](VectorType & dst) {
          fluid->pde_operator->initialize_vector_velocity(dst);
          if(solver_conti_kernel)
            solver_conti_kernel->calculate_penalty_parameter(u_pen);
          fluid->pde_operator->interpolate_stress_bc(dst, u, p);
        },
        dx);
    }
  }

private:
  // step s with max |s dx| = 1e-6 (grid displacement)
  static double
  small_step(VectorType const & dx)
  {
    double const m = dx.linfty_norm();
    return m > 0.0 ? 1.e-6 / m : 1.0;
  }

  // the check of report() restricted to the dofs with mask = 0 and to those with mask != 0
  void
  report_split(std::string const &                       name,
               VectorType const &                        analytic,
               VectorType const &                        mask,
               std::function<void(VectorType &)> const & op,
               VectorType const &                        dx) const
  {
    unsigned int n_mask = 0;
    for(unsigned int i = 0; i < mask.locally_owned_size(); ++i)
      n_mask += mask.local_element(i) != 0;
    n_mask = dealii::Utilities::MPI::sum(n_mask, mpi_comm);
    pcout << "    dofs next to kinks: " << n_mask << " of " << mask.size() << std::endl;
    for(bool const at_kink : {false, true})
    {
      VectorType restricted(analytic);
      auto const restrict = [&](VectorType & v) {
        for(unsigned int i = 0; i < v.locally_owned_size(); ++i)
          if((mask.local_element(i) != 0) != at_kink)
            v.local_element(i) = 0;
      };
      restrict(restricted);
      if(at_kink and n_mask == 0)
        continue;
      report(
        "  " + name + (at_kink ? ", next to kinks" : ", away from kinks"),
        restricted,
        [&](VectorType & dst) {
          op(dst);
          restrict(dst);
        },
        dx);
    }
  }

  // d/dx (det(F) F^{-T}) for F = I: div(dx) I - grad(dx)^T
  static tensor
  cofactor_derivative(tensor const & G)
  {
    tensor T = -transpose(G);
    for(unsigned int d = 0; d < dim; ++d)
      T[d][d] += trace(G);
    return T;
  }

  unsigned int
  dof_u() const
  {
    return fluid->pde_operator->get_dof_index_velocity();
  }

  unsigned int
  dof_p() const
  {
    return fluid->pde_operator->get_dof_index_pressure();
  }

  unsigned int
  quad() const
  {
    return fluid->pde_operator->get_quad_index_velocity_standard();
  }

  // MatrixFree loop over cells, interior and boundary faces with the grid perturbation dX read on
  // ghosted faces
  void
  run_loop(LoopFunction const & cell,
           LoopFunction const & face,
           LoopFunction const & boundary,
           VectorType &         dst,
           VectorType const &   src,
           VectorType const &   dX) const
  {
    dX.update_ghost_values();
    fluid->pde_operator->get_matrix_free().loop(cell, face, boundary, dst, src, true);
    dX.zero_out_ghost_values();
  }

  void
  report(std::string const &                       name,
         VectorType const &                        analytic,
         std::function<void(VectorType &)> const & op,
         VectorType const &                        dx) const
  {
    pcout << "  " << std::left << std::setw(28) << name << std::right
          << " |analytic| = " << std::scientific << std::setprecision(3) << analytic.l2_norm();
    for(double const eps : {1.e-2, 1.e-3, 1.e-4})
    {
      VectorType fd;
      central_difference(fd, op, dx, eps);
      fd.add(-1.0, analytic);
      pcout << ", eps " << eps << ": "
            << fd.l2_norm() / std::max<double>(analytic.l2_norm(), 1e-300);
    }
    pcout << std::defaultfloat << std::endl;
  }

  void
  set_grid(VectorType const & d) const
  {
    fluid->ale_mapping->set_grid_displacement(d);
    fluid->pde_operator->update_after_grid_motion(true);
    fluid->time_integrator->ale_update();
  }

  std::shared_ptr<SolverFluid<dim, Number>>             fluid;
  std::shared_ptr<IncNS::BoundaryDescriptor<dim> const> bc;
  mutable double                                        kink_tolerance = 1.e-12;
  /*
   * Data of the cell-wise interpolation of grid_perturbation_from_displacement (set up once, the
   * grid topology does not change): per locally owned cell the local indices of the velocity dofs
   * (node i, component d at i * dim + d) and of the displacement dofs, the component of each
   * displacement shape function, and the shape values N_j(xi_i), the same on every cell.
   */
  struct GridInterpolation
  {
    std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner_x;
    std::vector<unsigned int>                                   dofs_u, dofs_x, component_x;
    std::vector<double>                                         shape;
    unsigned int n_cells = 0, n_nodes = 0, n_x = 0, n_owned_u = 0;
  };
  mutable std::unique_ptr<GridInterpolation> grid_interpolation_data;

  /*
   * Viscous penalty parameter tau = S / V of ExaDG (IP::calculate_penalty_parameter, owned and
   * ghost cells) and its derivative, which is linear in the cell values of the grid perturbation:
   *   dtau = c . dX_cell,  c_j = (1/V) sum_F w_F int div_Gamma(phi_j) ds - S/V^2 int div(phi_j) dx,
   * (boundary faces weighted 1, interior faces 1/2). The coefficients depend only on the grid and
   * are computed once per grid, recognised by a fingerprint of the ALE displacement.
   */
  struct PenaltyGeometry
  {
    std::array<double, 3>                        key{};
    unsigned int                                 n_batches = 0, n_dofs = 0;
    std::vector<unsigned int>                    batch, lane;
    std::vector<double>                          tau, coefficients;
    std::vector<dealii::types::global_dof_index> dof_indices;
  };
  mutable std::unique_ptr<PenaltyGeometry> penalty_geometry_data;

  std::array<double, 3>
  grid_fingerprint() const
  {
    VectorType const & d        = fluid->ale_mapping->get_displacement();
    double             weighted = 0.0;
    for(unsigned int i = 0; i < d.locally_owned_size(); ++i)
      weighted += (1.0 + 1.e-3 * i) * d.local_element(i);
    return {{d.l2_norm(),
             d.linfty_norm(),
             dealii::Utilities::MPI::sum(weighted, d.get_mpi_communicator())}};
  }

  PenaltyGeometry const &
  penalty_geometry() const
  {
    std::array<double, 3> const key = grid_fingerprint();
    if(penalty_geometry_data and penalty_geometry_data->key == key)
      return *penalty_geometry_data;

    auto const &       mf     = fluid->pde_operator->get_matrix_free();
    unsigned int const du     = dof_u();
    auto const &       fe     = mf.get_dof_handler(du).get_fe();
    unsigned int const degree = fe.degree;
    auto const &       mapping = *mf.get_mapping_info().mapping;
    auto const         ref = mf.get_dof_handler(du).get_triangulation().get_reference_cells()[0];
    auto const         quadrature = ref.get_gauss_type_quadrature(degree + 1);
    auto const face_quadrature = ref.face_reference_cell(0).get_gauss_type_quadrature(degree + 1);
    dealii::FEValues<dim>                        fe_values(mapping,
                                    fe,
                                    quadrature,
                                    dealii::update_JxW_values | dealii::update_gradients);
    dealii::FEFaceValues<dim>                    fe_face_values(mapping,
                                             fe,
                                             face_quadrature,
                                             dealii::update_JxW_values | dealii::update_gradients |
                                               dealii::update_normal_vectors);
    dealii::FEValuesExtractors::Vector const     ext(0);
    std::vector<dealii::types::global_dof_index> dof_indices(fe.dofs_per_cell);
    std::vector<double>                          face_part(fe.dofs_per_cell), cell_part(fe.dofs_per_cell);

    auto pg       = std::make_unique<PenaltyGeometry>();
    pg->key       = key;
    pg->n_batches = mf.n_cell_batches() + mf.n_ghost_cell_batches();
    pg->n_dofs    = fe.dofs_per_cell;
    for(unsigned int i = 0; i < pg->n_batches; ++i)
      for(unsigned int v = 0; v < mf.n_active_entries_per_cell_batch(i); ++v)
      {
        auto const cell = mf.get_cell_iterator(i, v, du);
        fe_values.reinit(cell);
        double volume = 0, surface = 0;
        std::fill(face_part.begin(), face_part.end(), 0.0);
        std::fill(cell_part.begin(), cell_part.end(), 0.0);
        for(unsigned int q = 0; q < quadrature.size(); ++q)
        {
          volume += fe_values.JxW(q);
          for(unsigned int j = 0; j < fe.dofs_per_cell; ++j)
            cell_part[j] += fe_values.JxW(q) * fe_values[ext].divergence(j, q);
        }
        for(unsigned int const f : cell->face_indices())
        {
          fe_face_values.reinit(cell, f);
          double const factor =
            (cell->at_boundary(f) and not(cell->has_periodic_neighbor(f))) ? 1. : 0.5;
          for(unsigned int q = 0; q < face_quadrature.size(); ++q)
          {
            surface += factor * fe_face_values.JxW(q);
            auto const & nq = fe_face_values.normal_vector(q);
            for(unsigned int j = 0; j < fe.dofs_per_cell; ++j)
            {
              auto const gj = fe_face_values[ext].gradient(j, q);
              face_part[j] += factor * fe_face_values.JxW(q) * (trace(gj) - nq * (gj * nq));
            }
          }
        }
        cell->get_dof_indices(dof_indices);
        pg->batch.push_back(i);
        pg->lane.push_back(v);
        pg->tau.push_back(surface / volume);
        for(unsigned int j = 0; j < fe.dofs_per_cell; ++j)
        {
          pg->coefficients.push_back(face_part[j] / volume -
                                     surface / (volume * volume) * cell_part[j]);
          pg->dof_indices.push_back(dof_indices[j]);
        }
      }
    penalty_geometry_data = std::move(pg);
    return *penalty_geometry_data;
  }

  GridInterpolation const &
  grid_interpolation() const
  {
    if(grid_interpolation_data)
      return *grid_interpolation_data;
    auto const & dh_u = fluid->pde_operator->get_dof_handler_u();
    auto const & dh_x = fluid->ale_mapping->get_displacement_dof_handler();
    auto const & fe_u = dh_u.get_fe();
    auto const & fe_x = dh_x.get_fe();
    AssertThrow(fe_x.degree == fluid->ale_mapping->get_mapping_q_cache()->get_degree() and
                  fe_x.dofs_per_vertex > 0 and fe_u.dofs_per_vertex == 0 and
                  fe_x.is_primitive() and fe_u.is_primitive(),
                dealii::ExcMessage("Grid perturbation: continuous displacement space of the "
                                   "mapping degree, discontinuous velocity space."));
    auto gi           = std::make_unique<GridInterpolation>();
    gi->partitioner_x = std::make_shared<dealii::Utilities::MPI::Partitioner>(
      dh_x.locally_owned_dofs(),
      dealii::DoFTools::extract_locally_relevant_dofs(dh_x),
      dh_x.get_mpi_communicator());
    VectorType u;
    fluid->pde_operator->initialize_vector_velocity(u);
    auto const & partitioner_u = *u.get_partitioner();
    gi->n_owned_u              = u.locally_owned_size();

    // velocity dof of the Gauss-Lobatto node i (lexicographic) and component d
    std::vector<std::array<unsigned int, dim>> index(fe_u.base_element(0).dofs_per_cell);
    for(unsigned int i = 0; i < fe_u.dofs_per_cell; ++i)
      index[fe_u.system_to_component_index(i).second][fe_u.system_to_component_index(i).first] = i;
    dealii::QGaussLobatto<dim> const quadrature(fe_u.degree + 1);
    gi->n_nodes = quadrature.size();
    gi->n_x     = fe_x.dofs_per_cell;
    AssertThrow(index.size() == gi->n_nodes, dealii::ExcInternalError());
    gi->shape.resize(gi->n_x * gi->n_nodes);
    gi->component_x.resize(gi->n_x);
    for(unsigned int j = 0; j < gi->n_x; ++j)
    {
      gi->component_x[j] = fe_x.system_to_component_index(j).first;
      for(unsigned int i = 0; i < gi->n_nodes; ++i)
        gi->shape[j * gi->n_nodes + i] = fe_x.shape_value(j, quadrature.point(i));
    }

    std::vector<dealii::types::global_dof_index> dof_u(fe_u.dofs_per_cell),
      dof_x(fe_x.dofs_per_cell);
    for(auto const & cell : dh_u.active_cell_iterators())
      if(cell->is_locally_owned())
      {
        typename dealii::DoFHandler<dim>::active_cell_iterator cell_x(&dh_x.get_triangulation(),
                                                                      cell->level(),
                                                                      cell->index(),
                                                                      &dh_x);
        cell->get_dof_indices(dof_u);
        cell_x->get_dof_indices(dof_x);
        for(unsigned int i = 0; i < gi->n_nodes; ++i)
          for(unsigned int d = 0; d < dim; ++d)
            gi->dofs_u.push_back(partitioner_u.global_to_local(dof_u[index[i][d]]));
        for(unsigned int j = 0; j < gi->n_x; ++j)
          gi->dofs_x.push_back(gi->partitioner_x->global_to_local(dof_x[j]));
        ++gi->n_cells;
      }
    grid_interpolation_data = std::move(gi);
    return *grid_interpolation_data;
  }
  mutable bool                                          interface_upwind_mean = false;
  MPI_Comm                                              mpi_comm;
  dealii::ConditionalOStream                            pcout;
};

} // namespace OptimalControl
} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_OPTIMAL_CONTROL_SHAPE_DERIVATIVE_H_ */
