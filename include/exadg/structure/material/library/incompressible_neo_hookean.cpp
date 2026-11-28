/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2023 by the ExaDG authors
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

#include <exadg/functions_and_boundary_conditions/evaluate_functions.h>
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
IncompressibleNeoHookean<dim, Number>::IncompressibleNeoHookean(
  dealii::MatrixFree<dim, Number> const &   matrix_free,
  unsigned int const                        dof_index,
  unsigned int const                        quad_index,
  IncompressibleNeoHookeanData<dim> const & data)
  : dof_index(dof_index),
    quad_index(quad_index),
    data(data),
    shear_modulus_is_variable(data.shear_modulus_function != nullptr),
    viscous(data.viscous_fraction > 0.0),
    n_q_points(matrix_free.get_n_q_points(quad_index))
{
  if(viscous)
  {
    AssertThrow(data.viscous_fraction < 1.0 and data.relaxation_time > 0.0,
                dealii::ExcMessage("Viscoelastic neo-Hookean: viscous fraction in (0, 1) and "
                                   "positive relaxation time required."));
    // reference configuration: Q = 0, S_iso = 0
    Q_history.assign(matrix_free.n_cell_batches() * n_q_points, symmetric_tensor());
    S_iso_history.assign(matrix_free.n_cell_batches() * n_q_points, symmetric_tensor());
  }

  // initialize (potentially variable) shear modulus
  Number const shear_modulus = data.shear_modulus;
  shear_modulus_stored       = dealii::make_vectorized_array<Number>(shear_modulus);

  if(shear_modulus_is_variable)
  {
    // allocate vectors for variable coefficients and initialize with constant values
    shear_modulus_coefficients.initialize(matrix_free, quad_index, false, false);
    shear_modulus_coefficients.set_coefficients(shear_modulus);

    VectorType dummy;
    matrix_free.cell_loop(&IncompressibleNeoHookean<dim, Number>::cell_loop_set_coefficients,
                          this,
                          dummy,
                          dummy);
  }
}

template<int dim, typename Number>
void
IncompressibleNeoHookean<dim, Number>::cell_loop_set_coefficients(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &,
  VectorType const &,
  Range const & cell_range) const
{
  IntegratorCell integrator(matrix_free, dof_index, quad_index);

  // loop over all cells
  for(unsigned int cell = cell_range.first; cell < cell_range.second; ++cell)
  {
    integrator.reinit(cell);

    // loop over all quadrature points
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      dealii::VectorizedArray<Number> shear_modulus_vec =
        FunctionEvaluator<0, dim, Number>::value(*(data.shear_modulus_function),
                                                 integrator.quadrature_point(q),
                                                 0.0 /*time*/);

      // set the coefficients
      shear_modulus_coefficients.set_coefficient_cell(cell, q, shear_modulus_vec);
    }
  }
}

template<int dim, typename Number>
void
IncompressibleNeoHookean<dim, Number>::stress_parts(tensor const &     gradient_displacement,
                                                    unsigned int const cell,
                                                    unsigned int const q,
                                                    symmetric_tensor & S_vol,
                                                    symmetric_tensor & S_iso) const
{
  if(shear_modulus_is_variable)
  {
    shear_modulus_stored = shear_modulus_coefficients.get_coefficient_cell(cell, q);
  }

  tensor const F       = get_F<dim, Number>(gradient_displacement);
  scalar const J       = determinant(F);
  scalar       trace_C = trace(compute_HT_times_H(F));
  // plane strain: I_1 of the three-dimensional C with C_33 = 1 (otherwise, the isochoric stress
  // does not vanish in the reference configuration)
  if(dim == 2 and data.type_two_dim == Type2D::PlaneStrain)
    trace_C += 1.0;

  tensor const           F_inv = invert(F);
  symmetric_tensor const C_inv = compute_H_times_HT(F_inv);

  // S_vol, i.e., penalty term enforcing J = 1.
  S_vol = (data.bulk_modulus * 0.5 * (J * J - 1.0)) * C_inv;

  // S_iso, isochoric term.
  S_iso = (shear_modulus_stored * pow(J, static_cast<Number>(-2.0 * one_third))) *
          add_identity<dim, Number>((-one_third * trace_C) * C_inv);
}

template<int dim, typename Number>
typename IncompressibleNeoHookean<dim, Number>::symmetric_tensor
IncompressibleNeoHookean<dim, Number>::second_piola_kirchhoff_stress(
  tensor const &     gradient_displacement,
  unsigned int const cell,
  unsigned int const q) const
{
  symmetric_tensor S_vol, S_iso;
  stress_parts(gradient_displacement, cell, q, S_vol, S_iso);

  if(not viscous)
    return S_vol + S_iso;

  // Q_{n+1} = H_n + gamma xi S_iso,{n+1}, H_n = xi (xi Q_n - gamma S_iso,n), xi = exp(-dt/(2 tau))
  // (operators of the multigrid levels: no history, H_n = 0)
  Number const     gamma = data.viscous_fraction;
  symmetric_tensor S     = S_vol + ((1.0 - gamma) + gamma * xi) * S_iso;
  if(not Q_history.empty())
  {
    unsigned int const index = cell * n_q_points + q;
    S += xi * (xi * Q_history[index] - gamma * S_iso_history[index]);
  }
  return S;
}

template<int dim, typename Number>
bool
IncompressibleNeoHookean<dim, Number>::has_history() const
{
  return viscous;
}

template<int dim, typename Number>
void
IncompressibleNeoHookean<dim, Number>::set_time_increment(double const time_increment) const
{
  if(viscous)
    xi = std::exp(-0.5 * std::max(time_increment, 0.0) / data.relaxation_time);
}

template<int dim, typename Number>
void
IncompressibleNeoHookean<dim, Number>::update_history(tensor const &     gradient_displacement,
                                                      unsigned int const cell,
                                                      unsigned int const q) const
{
  if(not viscous or Q_history.empty())
    return;

  symmetric_tensor S_vol, S_iso;
  stress_parts(gradient_displacement, cell, q, S_vol, S_iso);

  Number const       gamma = data.viscous_fraction;
  unsigned int const index = cell * n_q_points + q;
  Q_history[index] =
    xi * (xi * Q_history[index] - gamma * S_iso_history[index]) + (gamma * xi) * S_iso;
  S_iso_history[index] = S_iso;
}

template<int dim, typename Number>
typename IncompressibleNeoHookean<dim, Number>::symmetric_tensor
IncompressibleNeoHookean<dim, Number>::second_piola_kirchhoff_stress_displacement_derivative(
  tensor const &     gradient_increment,
  tensor const &     deformation_gradient,
  unsigned int const cell,
  unsigned int const q) const
{
  if(shear_modulus_is_variable)
  {
    shear_modulus_stored = shear_modulus_coefficients.get_coefficient_cell(cell, q);
  }

  scalar const           J   = determinant(deformation_gradient);
  symmetric_tensor const C   = compute_HT_times_H(deformation_gradient);
  scalar                 I_1 = trace(C);
  // plane strain: C_33 = 1, see second_piola_kirchhoff_stress()
  if(dim == 2 and data.type_two_dim == Type2D::PlaneStrain)
    I_1 += 1.0;

  tensor const           F_inv                 = invert(deformation_gradient);
  symmetric_tensor const C_inv                 = compute_H_times_HT(F_inv);
  scalar const           one_over_J_times_Dd_J = trace(F_inv * gradient_increment);
  scalar const           Dd_I_1 = 2.0 * trace(transpose(gradient_increment) * deformation_gradient);
  tensor const           Dd_F_inv_times_transpose_F_inv =
    -F_inv * (gradient_increment * F_inv) * transpose(F_inv);
  symmetric_tensor const Dd_C_inv = compute_H_plus_HT(Dd_F_inv_times_transpose_F_inv);

  // S_vol, i.e., penalty term enforcing J = 1.
  symmetric_tensor Dd_S = data.bulk_modulus * ((J * J * one_over_J_times_Dd_J) * C_inv +
                                               (0.5 * (J * J - 1.0)) * Dd_C_inv);

  // S_iso, isochoric term (viscoelasticity: factor 1 - gamma + gamma xi of the algorithmic
  // tangent)
  Number const iso_factor =
    viscous ? (1.0 - data.viscous_fraction) + data.viscous_fraction * xi : 1.0;
  Dd_S +=
    (iso_factor * shear_modulus_stored) * one_third *
    pow(J, static_cast<Number>(-2.0 * one_third)) *
    ((2.0 * one_over_J_times_Dd_J) * subtract_identity<dim, Number>((one_third * I_1) * C_inv) -
     Dd_I_1 * C_inv - I_1 * Dd_C_inv);

  return Dd_S;
}

template class IncompressibleNeoHookean<2, float>;
template class IncompressibleNeoHookean<2, double>;

template class IncompressibleNeoHookean<3, float>;
template class IncompressibleNeoHookean<3, double>;

} // namespace Structure
} // namespace ExaDG
