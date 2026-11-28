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

#ifndef EXADG_STRUCTURE_USER_INTERFACE_PARAMETERS_H_
#define EXADG_STRUCTURE_USER_INTERFACE_PARAMETERS_H_

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/operators/enum_types.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/newton/newton_solver_data.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>
#include <exadg/structure/user_interface/enum_types.h>
#include <exadg/time_integration/enum_types.h>
#include <exadg/time_integration/restart_data.h>
#include <exadg/time_integration/solver_info_data.h>

namespace ExaDG
{
namespace Structure
{
class Parameters
{
public:
  // standard constructor that initializes parameters with default values
  Parameters();

  void
  check() const;

  bool
  involves_h_multigrid() const;

  void
  print(dealii::ConditionalOStream const & pcout, std::string const & name) const;

private:
  void
  print_parameters_mathematical_model(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_physical_quantities(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_temporal_discretization(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_spatial_discretization(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_solver(dealii::ConditionalOStream const & pcout) const;

public:
  /**************************************************************************************/
  /*                                                                                    */
  /*                                 MATHEMATICAL MODEL                                 */
  /*                                                                                    */
  /**************************************************************************************/

  // description: see enum declaration
  ProblemType problem_type;

  // set true in order to consider body forces
  bool body_force;

  // are large deformations to be expected, than compute with non linear method
  bool large_deformation;

  // For nonlinear problems with large deformations, it is important to specify whether
  // the body forces are formulated with respect to the current deformed configuration
  // or the reference configuration.
  //
  // Option 1: pull_back_body_force = false
  // In this case, the body force is specified as force per undeformed volume. A typical
  // use case are density-proportional forces such as the gravitational force. The body
  // is then directly described in reference space, b_0 = rho_0 * g, and the pull-back to
  // the reference configuration is deactivated.
  //
  // Option 2: pull_back_body_force = true
  // The body force is specified as force per deformed volume, and the body force needs
  // to be pulled-back according to b_0 = dv/dV * b, where the volume ratio dv/dV depends
  // on the current state of deformation.
  bool pull_back_body_force;

  // For nonlinear problems with large deformations, it is important to specify whether
  // the traction Neumann boundary condition is formulated with respect to the current
  // deformed configuration or the reference configuration. Both cases appear in practice,
  // so it needs to be specified by the user which formulation is to be used.
  //
  // Option 1: pull_back_traction = false
  // In this case, the traction is specified as a force per undeformed area, e.g., a
  // force of fixed amount distributed uniformly over a surface of the body. The force per
  // deformed area is an unknown. Hence, it is more natural to specify the traction in the
  // reference configuration and deactivate the pull-back from the current to the reference
  // configuration.
  //
  // Option 2: pull_back_traction = true
  // The traction is known as a force per area of the deformed body. In this case, the
  // traction needs to be pulled-back to the reference configuration, i.e., t_0 = da/dA * t,
  // where the surface area ratio da/dA depends on the current state of deformation.
  // A typical use case would be fluid-structure-interaction problems where the fluid
  // stresses are applied as traction boundary conditions for the structure. Note that
  // the direction of the traction vector does not change by this pull-back operation.
  bool pull_back_traction;

  // Material model considered
  MaterialType material_type;

  /**************************************************************************************/
  /*                                                                                    */
  /*                                 PHYSICAL QUANTITIES                                */
  /*                                                                                    */
  /**************************************************************************************/

  // density rho_0 in initial configuration (only relevant for unsteady problems)
  double density;

  // linear weak damping coefficient (mass proportional) for unsteady problems
  bool   weak_damping_active;
  double weak_damping_coefficient;

  // Frictionless contact with rigid obstacles prescribed via BoundaryDescriptor::contact_bc
  // (only relevant if contact boundaries are present), see ContactMethod.
  ContactMethod contact_method;

  // ContactMethod::Penalty: penalty parameter epsilon (unit: force / area / length). The contact
  // pressure is lambda = epsilon * <-g>_+ with the gap g, i.e. the penetration is of order
  // lambda / epsilon. A typical choice is epsilon = c * E / h with Young's modulus E, element size
  // h and c >> 1.
  //
  // ContactMethod::Nitsche: stiffness scale gamma_0 * E (unit: force / area) of the Nitsche
  // parameter gamma = gamma_0 * E * (k + 1)^2 * |dK| / |K| with the polynomial degree k and the
  // surface-to-volume ratio |dK| / |K| ~ 1/h of the cell K adjacent to the contact face. The
  // solution does not depend on gamma up to discretization errors, gamma_0 = O(1) - O(10) is
  // typically sufficient.
  double contact_penalty_parameter;

  // ContactMethod::Nitsche: parameter theta of the Nitsche variant (Chouly and Hild, 2013):
  // theta = 1: symmetric (the tangent is symmetric), theta = 0: incomplete, theta = -1:
  // skew-symmetric (stable for any gamma > 0). Only relevant for ContactMethod::Nitsche.
  double contact_nitsche_theta;

  // Coulomb friction coefficient mu of the contact with rigid obstacles (0: frictionless), for
  // quasi-static or steady problems. A position- and time-dependent coefficient can be given per
  // boundary in BoundaryDescriptor::contact_friction_coefficient. The tangential traction is t_T =
  // Proj_{|t| <= mu lambda}( (I - n (x) n) w) with the relative slip Delta g with respect to the
  // previous load step and
  //  ContactMethod::Nitsche (theta = 0): w = P N - gamma Delta g (P N: traction of the body),
  //  ContactMethod::Penalty:              w = t_T^old - epsilon Delta g (t_T^old: tangential
  //                                       traction of the previous load step, stored at the
  //                                       quadrature points; return mapping).
  double contact_friction_coefficient;

  // Frictionless contact between deformable surfaces (BoundaryDescriptor::deformable_contact_pairs,
  // penalty method, Gauss-point-to-segment, 2d, linear elements, serial), see DeformableContact:
  // penalty parameter epsilon, detection radius r_c (maximum detectable penetration, smaller than
  // the thickness of the bodies), skin delta of the Verlet list, projection tolerance tau (a
  // projection xi in [-tau, 1 + tau] onto a master segment is admissible) and search strategy. With
  // deformable_contact_verify_search, every Verlet query is repeated with the exhaustive search
  // and differences are counted (diagnostic).
  double                deformable_contact_penalty_parameter;
  double                deformable_contact_radius;
  double                deformable_contact_skin;
  double                deformable_contact_projection_tolerance;
  ContactSearchStrategy deformable_contact_search;
  bool                  deformable_contact_verify_search;

  // add the stiffness of the deformable contact (slave-slave and master-master blocks) to the
  // matrix of the AMG preconditioner, see DeformableContact::add_to_matrix()
  bool deformable_contact_in_preconditioner;

  // include the slave-master coupling in the preconditioner matrix (extended sparsity pattern)
  bool deformable_contact_preconditioner_coupling;

  // diagnostics: changes of the contact state per linearization and Newton residuals
  bool deformable_contact_log;

  // method of the deformable contact: Penalty (deformable_contact_penalty_parameter = epsilon) or
  // Nitsche (theta = 0, deformable_contact_penalty_parameter = gamma_0 E, St. Venant-Kirchhoff)
  ContactMethod deformable_contact_method;

  // augmented Lagrangian method (penalty method only): Uzawa iteration until the maximum
  // penetration is below the gap tolerance, see DeformableContactData::augmented_lagrangian
  bool   deformable_contact_augmented_lagrangian;
  double deformable_contact_uzawa_gap_tolerance;

  // continuous master normal (averaged nodal normals), see DeformableContactData::smooth_normals
  bool deformable_contact_smooth_normals;

  // facet formulation (DeformableContactFacets) also in 2d; always used in 3d
  bool deformable_contact_facets;

  // multigrid preconditioner: re-discretize the deformable contact on all multigrid levels
  // (h-multigrid with coarse triangulations); otherwise the levels contain the elasticity only
  bool deformable_contact_on_multigrid_levels;

  /**************************************************************************************/
  /*                                                                                    */
  /*                             TEMPORAL DISCRETIZATION                                */
  /*                                                                                    */
  /**************************************************************************************/

  double       start_time;
  double       end_time;
  double       time_step_size;
  unsigned int max_number_of_time_steps;

  // number of refinements for temporal discretization
  unsigned int n_refine_time;

  GenAlphaType gen_alpha_type;

  // spectral radius rho_infty for generalized alpha time integration scheme
  double spectral_radius;

  // configure printing of solver performance (wall time, number of iterations)
  SolverInfoData solver_info_data;

  // set this variable to true to start the simulation from restart files
  bool restarted_simulation;

  // restart
  RestartData restart_data;

  // quasi-static solver

  // choose a value in [0,1] where 1 = maximum load (Neumann or Dirichlet)
  double load_increment;

  // quasi-static problems: postprocessing after every converged load step (default: at the
  // beginning and at the end only)
  bool postprocess_every_load_step;

  // quasi-static problems: adaptive load increment. After a failed load step (halved increment),
  // the reduced increment is kept and increased again by a factor of 2 (up to load_increment)
  // after load steps that converged in at most adaptive_load_increment_newton_target Newton
  // iterations (default: the next step starts again with load_increment)
  bool         adaptive_load_increment;
  unsigned int adaptive_load_increment_newton_target;


  /**************************************************************************************/
  /*                                                                                    */
  /*                              SPATIAL DISCRETIZATION                                */
  /*                                                                                    */
  /**************************************************************************************/

  // Grid data
  GridData grid;

  // Mapping
  unsigned int mapping_degree;

  // mapping degree for coarser grids in h-multigrid
  unsigned int mapping_degree_coarse_grids;

  // polynomial degree of shape functions
  unsigned int degree;

  // use a matrix-based implementation of linear(ized) operators
  // Note that this parameter only decides about the implementation of the operator in the Krylov
  // solver. The decision whether a matrix-based or a matrix-free implementation within multigrid is
  // considered is separate.
  bool use_matrix_based_operator;

  // this parameter is only relevant if use_matrix_based_operator == true
  SparseMatrixType sparse_matrix_type;

  /**************************************************************************************/
  /*                                                                                    */
  /*                                       SOLVER                                       */
  /*                                                                                    */
  /**************************************************************************************/

  // Newton solver data (only relevant for nonlinear problems)
  Newton::SolverData newton_solver_data;

  // solver data
  SolverData solver_data;

  // description: see enum declaration
  Preconditioner preconditioner;

  // Applies to time-dependent OR nonlinear problems: update of preconditioner

  // Should the preconditioner be updated at all (set to false to never update the
  // preconditioner)?
  bool update_preconditioner;
  // If the above option is set to true, one can specify in more detail when to update
  // the preconditioner exactly:
  // - every ... time steps (or load steps for QuasiStatic problems)
  unsigned int update_preconditioner_every_time_steps;
  // and within a time step or load step:
  // - every ... Newton iterations (first update is invoked in the first Newton iteration)
  unsigned int update_preconditioner_every_newton_iterations;
  // - or once the Newton solver converged successfully (this option is currently used
  // in order to avoid invalid deformation states in non-converged Newton iterations)
  bool update_preconditioner_once_newton_converged;

  // description: see declaration of MultigridData
  MultigridData multigrid_data;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_USER_INTERFACE_PARAMETERS_H_ */
