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

#ifndef EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_NEO_HOOKEAN_H_
#define EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_NEO_HOOKEAN_H_

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/point.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/operators/variable_coefficients.h>
#include <exadg/structure/material/material.h>

namespace ExaDG
{
namespace Structure
{
template<int dim>
struct IncompressibleNeoHookeanData : public MaterialData
{
  IncompressibleNeoHookeanData(
    MaterialType const &                         type,
    double const &                               shear_modulus,
    double const &                               bulk_modulus,
    Type2D const &                               type_two_dim,
    std::shared_ptr<dealii::Function<dim>> const shear_modulus_function = nullptr)
    : MaterialData(type),
      shear_modulus(shear_modulus),
      shear_modulus_function(shear_modulus_function),
      bulk_modulus(bulk_modulus),
      type_two_dim(type_two_dim)
  {
  }

  double                                 shear_modulus;
  std::shared_ptr<dealii::Function<dim>> shear_modulus_function;

  double bulk_modulus;
  Type2D type_two_dim;

  // finite-strain viscoelasticity (Simo 1987, Holzapfel 2000, Sec. 6.10): one Maxwell element on the
  // isochoric part, S = S_vol + (1 - viscous_fraction) S_iso + Q with
  // dQ/dt + Q / relaxation_time = viscous_fraction dS_iso/dt, i.e. the instantaneous shear modulus
  // is shear_modulus, the long-term one (1 - viscous_fraction) shear_modulus. The relaxation time
  // is given in units of the time of the operator (the load factor for quasi-static problems).
  double viscous_fraction = 0.0;
  double relaxation_time  = 0.0;

  // Ogden isochoric part instead of the neo-Hookean one (2d plane strain only):
  // Psi_iso = sum_p 2 mu_p / alpha_p^2 (lambda_bar_1^alpha_p + lambda_bar_2^alpha_p +
  // lambda_bar_3^alpha_p - 3), lambda_bar_i = J^(-1/3) lambda_i, lambda_3 = 1; the initial shear
  // modulus is sum_p mu_p (one term with alpha = 2: neo-Hookean with mu = mu_1). The tangent of the
  // isochoric part is computed by central finite differences of the stress.
  std::vector<double> ogden_mu, ogden_alpha;
};

template<int dim, typename Number>
class IncompressibleNeoHookean : public Material<dim, Number>
{
public:
  typedef typename Material<dim, Number>::VectorType     VectorType;
  typedef typename Material<dim, Number>::Range          Range;
  typedef typename Material<dim, Number>::IntegratorCell IntegratorCell;

  typedef typename Material<dim, Number>::scalar           scalar;
  typedef typename Material<dim, Number>::tensor           tensor;
  typedef typename Material<dim, Number>::symmetric_tensor symmetric_tensor;

  IncompressibleNeoHookean(dealii::MatrixFree<dim, Number> const &   matrix_free,
                           unsigned int const                        dof_index,
                           unsigned int const                        quad_index,
                           IncompressibleNeoHookeanData<dim> const & data);

  /*
   * The second Piola-Kirchhoff stress is defined as S = S_vol + S_iso (Flory split),
   * where we have strain energy density functions Psi_vol and Psi_iso defined as
   *
   * Psi_vol = bulk_modulus / 4 * ( J^2 - 1 - ln(J) )
   *
   * and
   *
   * Psi_iso = shear_modulus / 2 * ( I_1_bar - trace(I) )
   *
   * with the classic relations
   *
   * F = I + Grad(displacement) ,
   *
   * J = det(F) ,
   *
   * C = F^T * F ,
   *
   * I_1 = tr(C) ,
   *
   * I_1_bar = J^(-2/3) * I_1
   *
   * such that we end up with
   *
   * S_vol = bulk_modulus / 2 * (J^2 - 1) C^(-1)
   *
   * S_iso = J^(-2/3) * ( I - 1/3 * I_1 * C^(-1) )
   *
   */
  symmetric_tensor
  second_piola_kirchhoff_stress(tensor const &     gradient_displacement,
                                unsigned int const cell,
                                unsigned int const q) const final;

  symmetric_tensor
  second_piola_kirchhoff_stress_displacement_derivative(tensor const &     gradient_increment,
                                                        tensor const &     deformation_gradient,
                                                        unsigned int const cell,
                                                        unsigned int const q) const final;

  bool
  has_history() const final;

  void
  set_time_increment(double const time_increment) const final;

  void
  update_history(tensor const &     gradient_displacement,
                 unsigned int const cell,
                 unsigned int const q) const final;

private:
  // isochoric stress of the full shear modulus and volumetric stress
  void
  stress_parts(tensor const &     gradient_displacement,
               unsigned int const cell,
               unsigned int const q,
               symmetric_tensor & S_vol,
               symmetric_tensor & S_iso) const;

  // viscoelasticity: xi = exp(-dt / (2 tau)) of the current step, internal variables Q_n and the
  // isochoric stress S_iso,n of the last converged state per quadrature point (empty for the
  // operators of the multigrid levels: there, the history term is neglected)
  bool                                  viscous;
  unsigned int                          n_q_points;
  mutable double                        xi = 1.0;
  mutable std::vector<symmetric_tensor> Q_history, S_iso_history;

  /*
   * Store factors involving (potentially variable) shear modulus.
   */
  void
  cell_loop_set_coefficients(dealii::MatrixFree<dim, Number> const & matrix_free,
                             VectorType &,
                             VectorType const & src,
                             Range const &      cell_range) const;

  unsigned int dof_index;
  unsigned int quad_index;

  IncompressibleNeoHookeanData<dim> const & data;

  mutable scalar shear_modulus_stored;

  // cache coefficients for spatially varying material parameters
  bool                                 shear_modulus_is_variable;
  mutable VariableCoefficients<scalar> shear_modulus_coefficients;

  Number static constexpr one_third = 1.0 / 3.0;
};
} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_NEO_HOOKEAN_H_ */
