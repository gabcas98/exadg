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
namespace
{
/*
 * Isochoric second Piola-Kirchhoff stress of the Ogden model in plane strain (lambda_3 = 1) for the
 * displacement gradient H (2 x 2): S = sum_i tau_i / lambda_i^2 N_i (x) N_i with the principal
 * Kirchhoff stresses tau_i = sum_p mu_p 2 / alpha_p (lambda_bar_i^alpha_p - 1/3 sum_k
 * lambda_bar_k^alpha_p).
 */
dealii::Tensor<2, 2>
ogden_stress_plane_strain(dealii::Tensor<2, 2> const & H,
                          std::vector<double> const &  mu,
                          std::vector<double> const &  alpha)
{
  dealii::Tensor<2, 2> F = H;
  F[0][0] += 1.0;
  F[1][1] += 1.0;
  dealii::Tensor<2, 2> const C = transpose(F) * F;
  double const               J = determinant(F);
  double const               m = 0.5 * (C[0][0] + C[1][1]);
  double const               r = std::sqrt(0.25 * (C[0][0] - C[1][1]) * (C[0][0] - C[1][1]) +
                             C[0][1] * C[0][1]);
  double const               e1 = m + r, e2 = m - r; // squared principal stretches
  double const               Jm = std::pow(J, -1.0 / 3.0);
  std::array<double, 3> const lb = {{Jm * std::sqrt(e1), Jm * std::sqrt(e2), Jm}};
  std::array<double, 2>       tau = {{0.0, 0.0}};
  for(unsigned int p = 0; p < mu.size(); ++p)
  {
    std::array<double, 3> a;
    for(unsigned int i = 0; i < 3; ++i)
      a[i] = std::pow(lb[i], alpha[p]);
    double const mean = (a[0] + a[1] + a[2]) / 3.0;
    for(unsigned int i = 0; i < 2; ++i)
      tau[i] += 2.0 * mu[p] / alpha[p] * (a[i] - mean);
  }
  double const         s1 = tau[0] / e1, s2 = tau[1] / e2;
  dealii::Tensor<2, 2> S;
  S[0][0] = S[1][1] = s2;
  // S = s2 I + (s1 - s2) / (e1 - e2) (C - e2 I) (equal eigenvalues: s1 = s2, isotropic)
  if(e1 - e2 > 1e-12 * (e1 + e2))
  {
    double const ratio = (s1 - s2) / (e1 - e2);
    for(unsigned int i = 0; i < 2; ++i)
      for(unsigned int j = 0; j < 2; ++j)
        S[i][j] += ratio * (C[i][j] - (i == j ? e2 : 0.0));
  }
  return S;
}
} // namespace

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
    active(data.active_strain != nullptr),
    n_q_points(matrix_free.get_n_q_points(quad_index))
{
  AssertThrow(data.ogden_mu.empty() or
                (dim == 2 and data.type_two_dim == Type2D::PlaneStrain and
                 data.ogden_mu.size() == data.ogden_alpha.size()),
              dealii::ExcMessage("Ogden model: 2d plane strain, as many mu_p as alpha_p."));

  if(active)
  {
    // gamma_1(X) and f (x) f at all quadrature points
    IntegratorCell integrator(matrix_free, dof_index, quad_index);
    active_profile.resize(matrix_free.n_cell_batches() * n_q_points);
    active_ff.resize(matrix_free.n_cell_batches() * n_q_points);
    for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
    {
      integrator.reinit(cell);
      for(unsigned int q = 0; q < n_q_points; ++q)
      {
        auto const   X     = integrator.quadrature_point(q);
        unsigned int index = cell * n_q_points + q;
        for(unsigned int v = 0; v < dealii::VectorizedArray<Number>::size(); ++v)
        {
          dealii::Point<dim> p;
          for(unsigned int d = 0; d < dim; ++d)
            p[d] = X[d][v];
          active_profile[index][v] = data.active_strain->value(p);
          double const r           = std::hypot(p[0], p[1]);
          dealii::Tensor<1, dim> f;
          if(r > 0.0)
          {
            f[0] = -p[1] / r;
            f[1] = p[0] / r;
          }
          for(unsigned int i = 0; i < dim; ++i)
            for(unsigned int j = 0; j < dim; ++j)
              active_ff[index][i][j][v] = f[i] * f[j];
        }
      }
    }
  }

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
  if(not data.ogden_mu.empty())
  {
    if constexpr(dim == 2)
      for(unsigned int v = 0; v < dealii::VectorizedArray<Number>::size(); ++v)
      {
        dealii::Tensor<2, 2> H;
        for(unsigned int i = 0; i < 2; ++i)
          for(unsigned int j = 0; j < 2; ++j)
            H[i][j] = gradient_displacement[i][j][v];
        dealii::Tensor<2, 2> const S =
          ogden_stress_plane_strain(H, data.ogden_mu, data.ogden_alpha);
        for(unsigned int i = 0; i < 2; ++i)
          for(unsigned int j = i; j < 2; ++j)
            S_iso[i][j][v] = S[i][j];
      }
    return;
  }
  S_iso = (shear_modulus_stored * pow(J, static_cast<Number>(-2.0 * one_third))) *
          add_identity<dim, Number>((-one_third * trace_C) * C_inv);
}

template<int dim, typename Number>
void
IncompressibleNeoHookean<dim, Number>::set_time(double const time) const
{
  active_time = time;
}

template<int dim, typename Number>
void
IncompressibleNeoHookean<dim, Number>::active_part(unsigned int const cell,
                                                   unsigned int const q,
                                                   scalar &           gamma,
                                                   tensor &           F_a_inv) const
{
  unsigned int const index = cell * n_q_points + q;
  gamma                    = active_time * active_profile[index];
  F_a_inv                  = (gamma / (1.0 - gamma)) * active_ff[index];
  for(unsigned int d = 0; d < dim; ++d)
    F_a_inv[d][d] += 1.0;
}

template<int dim, typename Number>
typename IncompressibleNeoHookean<dim, Number>::symmetric_tensor
IncompressibleNeoHookean<dim, Number>::second_piola_kirchhoff_stress(
  tensor const &     gradient_displacement,
  unsigned int const cell,
  unsigned int const q) const
{
  if(not active)
    return elastic_stress(gradient_displacement, cell, q);

  // S = J_a F_a^-1 S_e(F F_a^-1) F_a^-T
  scalar gamma;
  tensor A;
  active_part(cell, q, gamma, A);
  tensor F = gradient_displacement;
  for(unsigned int d = 0; d < dim; ++d)
    F[d][d] += 1.0;
  tensor H_e = F * A;
  for(unsigned int d = 0; d < dim; ++d)
    H_e[d][d] -= 1.0;
  tensor const S = (1.0 - gamma) * (A * tensor(elastic_stress(H_e, cell, q)) * A);
  return symmetrize(S);
}

template<int dim, typename Number>
typename IncompressibleNeoHookean<dim, Number>::symmetric_tensor
IncompressibleNeoHookean<dim, Number>::elastic_stress(tensor const &     gradient_displacement,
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

  tensor H_e = gradient_displacement;
  if(active)
  {
    scalar gamma_a;
    tensor A;
    active_part(cell, q, gamma_a, A);
    for(unsigned int d = 0; d < dim; ++d)
      H_e[d][d] += 1.0;
    H_e = H_e * A;
    for(unsigned int d = 0; d < dim; ++d)
      H_e[d][d] -= 1.0;
  }
  symmetric_tensor S_vol, S_iso;
  stress_parts(H_e, cell, q, S_vol, S_iso);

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
  if(not active)
    return elastic_stress_derivative(gradient_increment, deformation_gradient, cell, q);

  // dS = J_a F_a^-1 dS_e(dF F_a^-1; F F_a^-1) F_a^-T
  scalar gamma;
  tensor A;
  active_part(cell, q, gamma, A);
  tensor const dS =
    (1.0 - gamma) *
    (A * tensor(elastic_stress_derivative(gradient_increment * A, deformation_gradient * A, cell, q)) *
     A);
  return symmetrize(dS);
}

template<int dim, typename Number>
typename IncompressibleNeoHookean<dim, Number>::symmetric_tensor
IncompressibleNeoHookean<dim, Number>::elastic_stress_derivative(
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
  if(not data.ogden_mu.empty())
  {
    if constexpr(dim == 2)
      for(unsigned int v = 0; v < dealii::VectorizedArray<Number>::size(); ++v)
      {
        dealii::Tensor<2, 2> H, dH;
        for(unsigned int i = 0; i < 2; ++i)
          for(unsigned int j = 0; j < 2; ++j)
          {
            H[i][j]  = deformation_gradient[i][j][v] - (i == j ? 1.0 : 0.0);
            dH[i][j] = gradient_increment[i][j][v];
          }
        double const norm = dH.norm();
        if(norm == 0.0)
          continue;
        double const               h  = 1e-6 / norm;
        dealii::Tensor<2, 2> const Sp = ogden_stress_plane_strain(H + h * dH, data.ogden_mu, data.ogden_alpha);
        dealii::Tensor<2, 2> const Sm = ogden_stress_plane_strain(H - h * dH, data.ogden_mu, data.ogden_alpha);
        for(unsigned int i = 0; i < 2; ++i)
          for(unsigned int j = i; j < 2; ++j)
            Dd_S[i][j][v] += iso_factor * (Sp[i][j] - Sm[i][j]) / (2.0 * h);
      }
    return Dd_S;
  }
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
