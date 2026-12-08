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

#ifndef APPLICATIONS_FSI_PRESSURE_WAVE_H_
#define APPLICATIONS_FSI_PRESSURE_WAVE_H_

#include <exadg/grid/one_sided_cylindrical_manifold.h>

namespace ExaDG
{
// set problem specific parameters like physical dimensions, etc.
double const FLUID_VISCOSITY = 3.0e-6;
double const FLUID_DENSITY   = 1.0e3;

double const DENSITY_STRUCTURE = 1.2e3;
// Application/StructureDensity (> 0 overrides DENSITY_STRUCTURE, density ratio studies)
inline double DENSITY_STRUCTURE_OVERRIDE = 0.0;
double const  POISSONS_RATIO_STRUCTURE   = 0.3;
double const  YOUNGS_MODULUS_STRUCTURE   = 3.0e5;

double const R_INNER = 0.5e-2;
double const R_OUTER = 0.6e-2;
double const L       = 5.0e-2;

double const GEOMETRY_TOL = 1.e-10;

unsigned int const N_CELLS_AXIAL = 16;

// boundary conditions
dealii::types::boundary_id const BOUNDARY_ID_FSI     = 0;
dealii::types::boundary_id const BOUNDARY_ID_INFLOW  = 1;
dealii::types::boundary_id const BOUNDARY_ID_OUTFLOW = 2;
dealii::types::boundary_id const BOUNDARY_ID_WALLS   = 3;

unsigned int MANIFOLD_ID_CYLINDER = 1;

unsigned int const MAPPING_DEGREE = 1; // 2;

double const TIME_PRESSURE  = 3.0e-3;
double const TIME_STEP_SIZE = 0.0001;
double const END_TIME       = 0.02;

double const       OUTPUT_INTERVAL_TIME                = END_TIME / 20;
unsigned int const OUTPUT_SOLVER_INFO_EVERY_TIME_STEPS = 1e0;

double const REL_TOL = 1.e-3;
double const ABS_TOL = 1.e-12;

double const REL_TOL_LINEARIZED = 1.e-3;
double const ABS_TOL_LINEARIZED = 1.e-12;

template<int dim>
class PressureInflowBC : public dealii::Function<dim>
{
public:
  PressureInflowBC() : dealii::Function<dim>(1, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    (void)p;
    (void)component;

    double kinematic_pressure = 0.0;

    if(this->get_time() <= TIME_PRESSURE)
      kinematic_pressure = 1.3332e3 / FLUID_DENSITY;

    return kinematic_pressure;
  }
};

namespace FluidFSI
{
template<int dim, typename Number>
class Application : public FluidFSI::ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : FluidFSI::ApplicationBase<dim, Number>(input_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    // clang format off
    prm.enter_subsection("Fluid");
    prm.add_parameter("TemporalDiscretization",
                      temporal_discretization,
                      "Temporal discretization of Navier-Stokes equations.",
                      Patterns::Enum<IncNS::TemporalDiscretization>(),
                      false);
    prm.leave_subsection();

    prm.enter_subsection("Application");
    {
      prm.add_parameter("EndTime",
                        end_time,
                        "End time of the simulation.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("TimeStepSize",
                        time_step_size,
                        "Constant time step size.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("OutputInterval",
                        output_interval,
                        "Time interval of the vtu output (0: END_TIME / 20).",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("CoupledFluidSolver",
                        coupled_fluid_solver,
                        "Coupled fluid solver with explicit convection and the divergence "
                        "formulation of the viscous term (required by FSI/AccelerationMethod = "
                        "OptimalControl, optional for Dirichlet-Neumann schemes).",
                        dealii::Patterns::Bool());
      prm.add_parameter("CoupledSolverAbsTol",
                        coupled_abs_tol,
                        "Absolute tolerance of the linear solver of the coupled fluid solver.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("CoupledSolverRelTol",
                        coupled_rel_tol,
                        "Relative tolerance of the linear solver of the coupled fluid solver.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("CoupledVelocityPreconditioner",
                        coupled_velocity_preconditioner,
                        "Preconditioner of the velocity block of the coupled fluid solver.",
                        Patterns::Enum<IncNS::MomentumPreconditioner>());
      prm.add_parameter("CoupledSchurPreconditioner",
                        coupled_schur_preconditioner,
                        "Preconditioner of the Schur complement of the coupled fluid solver.",
                        Patterns::Enum<IncNS::SchurComplementPreconditioner>());
      prm.add_parameter("CoupledSchurDirect",
                        coupled_schur_direct,
                        "Coupled fluid solver: Laplace operator of the Schur-complement "
                        "preconditioner inverted by a sparse direct solver instead of multigrid.",
                        dealii::Patterns::Bool());
      prm.add_parameter("FluidSolverRelTol",
                        fluid_rel_tol,
                        "Relative tolerance of the linear solvers of the projection-type fluid "
                        "schemes.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("ALESolverRelTol",
                        ale_rel_tol,
                        "Relative tolerance of the linear solver of the ALE mesh motion.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("UpwindFactor",
                        upwind_factor,
                        "Upwind factor of the convective flux (0: central flux).",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("StructureDensity",
                        DENSITY_STRUCTURE_OVERRIDE,
                        "Density of the structure; 0: default value.",
                        dealii::Patterns::Double(0.0));
    }
    prm.leave_subsection();
    // clang format on
  }

private:
  double                        end_time             = END_TIME;
  double                        time_step_size       = TIME_STEP_SIZE;
  double                        output_interval      = 0.0;
  bool                          coupled_fluid_solver = false;
  double                        coupled_abs_tol      = 1.e-14;
  double                        coupled_rel_tol      = 1.e-8;
  bool                          coupled_schur_direct = false;
  double                        fluid_rel_tol        = REL_TOL;
  double                        ale_rel_tol          = REL_TOL;
  double                        upwind_factor        = 1.0;
  IncNS::MomentumPreconditioner coupled_velocity_preconditioner =
    IncNS::MomentumPreconditioner::InverseMassMatrix;
  IncNS::SchurComplementPreconditioner coupled_schur_preconditioner =
    IncNS::SchurComplementPreconditioner::PressureConvectionDiffusion;

  void
  set_parameters() final
  {
    using namespace IncNS;

    Parameters & param = this->param;

    // MATHEMATICAL MODEL
    param.problem_type                   = ProblemType::Unsteady;
    param.equation_type                  = EquationType::NavierStokes;
    param.formulation_viscous_term       = FormulationViscousTerm::LaplaceFormulation;
    param.formulation_convective_term    = FormulationConvectiveTerm::ConvectiveFormulation;
    param.use_outflow_bc_convective_term = true;
    param.right_hand_side                = false;

    // ALE
    param.ale_formulation                     = true;
    param.mesh_movement_type                  = MeshMovementType::Poisson;
    param.neumann_with_variable_normal_vector = false;

    // PHYSICAL QUANTITIES
    param.start_time = 0.0;
    param.end_time   = end_time;
    param.viscosity  = FLUID_VISCOSITY;
    param.density    = FLUID_DENSITY;

    // TEMPORAL DISCRETIZATION
    param.solver_type                     = SolverType::Unsteady;
    param.temporal_discretization         = temporal_discretization;
    param.treatment_of_convective_term    = TreatmentOfConvectiveTerm::Explicit;
    param.order_time_integrator           = 2;
    param.start_with_low_order            = true;
    param.adaptive_time_stepping          = false;
    param.calculation_of_time_step_size   = TimeStepCalculation::UserSpecified;
    param.time_step_size                  = time_step_size;
    param.max_velocity                    = 1.0;
    param.cfl                             = 0.4;
    param.cfl_exponent_fe_degree_velocity = 1.5;

    // output of solver information
    param.solver_info_data.interval_time_steps = OUTPUT_SOLVER_INFO_EVERY_TIME_STEPS;

    // restart
    param.restarted_simulation             = false;
    param.restart_data.write_restart       = false;
    param.restart_data.interval_time       = 0.25;
    param.restart_data.interval_wall_time  = 1.e6;
    param.restart_data.interval_time_steps = 1e8;
    param.restart_data.filename            = "output/vortex/vortex";


    // SPATIAL DISCRETIZATION
    param.grid.triangulation_type = TriangulationType::Distributed;
    // increase refinement level compared to the value set in the input file
    param.grid.n_refine_global        = param.grid.n_refine_global + 2;
    param.mapping_degree              = MAPPING_DEGREE;
    param.mapping_degree_coarse_grids = param.mapping_degree;
    param.degree_p                    = DegreePressure::MixedOrder;

    // convective term
    param.upwind_factor = upwind_factor;

    // viscous term
    param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    // velocity pressure coupling terms
    param.gradp_formulation = FormulationPressureGradientTerm::Weak;
    param.divu_formulation  = FormulationVelocityDivergenceTerm::Weak;

    // div-div and continuity penalty
    param.use_divergence_penalty                     = true;
    param.divergence_penalty_factor                  = 1.0e0;
    param.use_continuity_penalty                     = true;
    param.continuity_penalty_factor                  = param.divergence_penalty_factor;
    param.continuity_penalty_components              = ContinuityPenaltyComponents::Normal;
    param.continuity_penalty_use_boundary_data       = true;
    param.apply_penalty_terms_in_postprocessing_step = true;

    // NUMERICAL PARAMETERS
    param.implement_block_diagonal_preconditioner_matrix_free = false;
    param.use_cell_based_face_loops                           = false;
    param.quad_rule_linearization = QuadratureRuleLinearization::Overintegration32k;

    // PROJECTION METHODS

    // pressure Poisson equation
    param.solver_data_pressure_poisson =
      SolverData(1000, ABS_TOL, fluid_rel_tol, LinearSolver::CG, 100);
    param.preconditioner_pressure_poisson      = PreconditionerPressurePoisson::Multigrid;
    param.multigrid_data_pressure_poisson.type = MultigridType::cphMG;
    param.multigrid_data_pressure_poisson.smoother_data.smoother = MultigridSmoother::Chebyshev;
    param.multigrid_data_pressure_poisson.smoother_data.preconditioner =
      PreconditionerSmoother::PointJacobi;
    param.multigrid_data_pressure_poisson.coarse_problem.solver = MultigridCoarseGridSolver::CG;
    param.multigrid_data_pressure_poisson.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;
    param.multigrid_data_pressure_poisson.coarse_problem.solver_data.rel_tol = 1.e-3;

    // projection step
    param.solver_data_projection    = SolverData(1000, ABS_TOL, fluid_rel_tol, LinearSolver::CG);
    param.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;

    // HIGH-ORDER DUAL SPLITTING SCHEME

    // formulations
    param.order_extrapolation_pressure_nbc =
      param.order_time_integrator <= 2 ? param.order_time_integrator : 2;
    param.formulation_convective_term_bc = FormulationConvectiveTerm::ConvectiveFormulation;

    if(this->param.temporal_discretization == TemporalDiscretization::BDFDualSplitting)
    {
      this->param.solver_data_momentum = SolverData(1000, ABS_TOL, fluid_rel_tol, LinearSolver::CG);
      this->param.preconditioner_momentum = MomentumPreconditioner::InverseMassMatrix;
    }


    // PRESSURE-CORRECTION SCHEME

    // formulation
    param.order_pressure_extrapolation =
      std::min(2, (int)param.order_time_integrator) - 1; // J_p = J-1, but not larger than 1
    param.rotational_formulation = true;

    // momentum step
    if(this->param.temporal_discretization == TemporalDiscretization::BDFPressureCorrection)
    {
      // Newton solver
      param.newton_solver_data_momentum = Newton::SolverData(100, ABS_TOL, REL_TOL);

      // linear solver
      if(param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Implicit)
        param.solver_data_momentum =
          SolverData(1e4, ABS_TOL_LINEARIZED, REL_TOL_LINEARIZED, LinearSolver::FGMRES, 100);
      else
        param.solver_data_momentum = SolverData(1e4, ABS_TOL, REL_TOL, LinearSolver::FGMRES, 100);
      param.update_preconditioner_momentum = false;
      param.preconditioner_momentum = MomentumPreconditioner::InverseMassMatrix; // Multigrid;
      param.multigrid_operator_type_momentum = MultigridOperatorType::ReactionDiffusion;

      // Chebyshev smoother data
      param.multigrid_data_momentum.smoother_data.smoother = MultigridSmoother::Chebyshev;
      param.multigrid_data_momentum.coarse_problem.solver  = MultigridCoarseGridSolver::Chebyshev;
    }


    // COUPLED NAVIER-STOKES SOLVER
    param.use_scaling_continuity = false;

    // nonlinear solver (Newton solver)
    param.newton_solver_data_coupled = Newton::SolverData(100, ABS_TOL, REL_TOL);

    // linear solver
    if(param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Implicit)
      param.solver_data_coupled =
        SolverData(1e4, ABS_TOL_LINEARIZED, REL_TOL_LINEARIZED, LinearSolver::FGMRES, 100);
    else
      param.solver_data_coupled = SolverData(1e4, ABS_TOL, REL_TOL, LinearSolver::FGMRES, 100);

    // preconditioner linear solver
    param.preconditioner_coupled        = PreconditionerCoupled::BlockTriangular;
    param.update_preconditioner_coupled = false;

    // preconditioner momentum block
    param.preconditioner_velocity_block = MomentumPreconditioner::InverseMassMatrix;

    // preconditioner Schur-complement block
    param.preconditioner_pressure_block =
      SchurComplementPreconditioner::PressureConvectionDiffusion;

    // Traction-controlled coupling (optimal control): the fluid step has to be affine in the
    // interface data with a symmetric saddle point matrix, and the natural boundary condition
    // has to be the Cauchy traction.
    if(coupled_fluid_solver)
    {
      param.temporal_discretization      = TemporalDiscretization::BDFCoupledSolution;
      param.formulation_viscous_term     = FormulationViscousTerm::DivergenceFormulation;
      param.treatment_of_convective_term = TreatmentOfConvectiveTerm::Explicit;
      param.apply_penalty_terms_in_postprocessing_step = false;
      param.solver_data_coupled =
        SolverData(1e4, coupled_abs_tol, coupled_rel_tol, LinearSolver::FGMRES, 100);
      param.preconditioner_velocity_block          = coupled_velocity_preconditioner;
      param.multigrid_operator_type_velocity_block = MultigridOperatorType::ReactionDiffusion;
      param.multigrid_data_velocity_block.smoother_data.smoother = MultigridSmoother::Chebyshev;
      param.multigrid_data_velocity_block.coarse_problem.solver  = MultigridCoarseGridSolver::CG;
      param.multigrid_data_velocity_block.coarse_problem.preconditioner =
        MultigridCoarseGridPreconditioner::AMG;
      param.preconditioner_pressure_block                       = coupled_schur_preconditioner;
      param.direct_solve_of_pressure_block                      = coupled_schur_direct;
      param.multigrid_data_pressure_block.type                  = MultigridType::cphMG;
      param.multigrid_data_pressure_block.coarse_problem.solver = MultigridCoarseGridSolver::CG;
      param.multigrid_data_pressure_block.coarse_problem.preconditioner =
        MultigridCoarseGridPreconditioner::AMG;
    }
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    auto const lambda_create_triangulation = [&](dealii::Triangulation<dim, dim> & tria,
                                                 std::vector<dealii::GridTools::PeriodicFacePair<
                                                   typename dealii::Triangulation<
                                                     dim>::cell_iterator>> & periodic_face_pairs,
                                                 unsigned int const          global_refinements,
                                                 std::vector<unsigned int> const &
                                                   vector_local_refinements) {
      (void)periodic_face_pairs;
      (void)vector_local_refinements;

      AssertThrow(
        this->param.grid.triangulation_type != TriangulationType::FullyDistributed,
        dealii::ExcMessage(
          "Manifolds might not be applied correctly for TriangulationType::FullyDistributed. "
          "Try to use another triangulation type, or try to fix these limitations in ExaDG or deal.II."));

      dealii::Triangulation<2> tria_2d;
      dealii::GridGenerator::hyper_ball(tria_2d, dealii::Point<2>(), R_INNER);
      dealii::GridGenerator::extrude_triangulation(tria_2d, N_CELLS_AXIAL / 4 + 1, L, tria);

      for(auto cell : tria.cell_iterators())
      {
        for(auto const & f : cell->face_indices())
        {
          double const z = cell->face(f)->center()(dim - 1);

          // inflow
          if(std::fabs(z - 0.0) < GEOMETRY_TOL)
          {
            cell->face(f)->set_boundary_id(BOUNDARY_ID_INFLOW);
          }

          // outflow
          if(std::fabs(z - L) < GEOMETRY_TOL)
          {
            cell->face(f)->set_boundary_id(BOUNDARY_ID_OUTFLOW);
          }

          AssertThrow(BOUNDARY_ID_FSI == 0,
                      dealii::ExcMessage("Boundary ID of fluid-structure interface is invalid."));
        }
      }

      /*
       *  MANIFOLDS
       */
      // first fill vectors of manifold_ids and face_ids
      std::vector<unsigned int> manifold_ids;
      std::vector<unsigned int> face_ids;

      for(auto cell : tria.cell_iterators())
      {
        for(auto const & f : cell->face_indices())
        {
          if(cell->face(f)->at_boundary())
          {
            bool face_at_cylindrical_boundary = true;
            for(auto const & v : cell->face(f)->vertex_indices())
            {
              dealii::Point<dim> point =
                dealii::Point<dim>(cell->face(f)->vertex(v)[0], cell->face(f)->vertex(v)[1], 0);

              if(std::abs(point.norm() - R_INNER) > GEOMETRY_TOL)
              {
                face_at_cylindrical_boundary = false;
                break;
              }
            }

            if(face_at_cylindrical_boundary)
            {
              face_ids.push_back(f);
              unsigned int manifold_id = manifold_ids.size() + 1;
              cell->set_all_manifold_ids(manifold_id);
              manifold_ids.push_back(manifold_id);
              break;
            }
          }
        }
      }

      // generate vector of manifolds and apply manifold to all cells that have been marked
      static std::vector<std::shared_ptr<dealii::Manifold<dim>>> manifold_vec;
      manifold_vec.resize(manifold_ids.size());

      for(unsigned int i = 0; i < manifold_ids.size(); ++i)
      {
        for(auto cell : tria.cell_iterators())
        {
          if(cell->manifold_id() == manifold_ids[i])
          {
            manifold_vec[i] = std::shared_ptr<dealii::Manifold<dim>>(
              static_cast<dealii::Manifold<dim> *>(new OneSidedCylindricalManifold<dim>(
                tria, cell, face_ids[i], dealii::Point<dim>())));
            tria.set_manifold(manifold_ids[i], *(manifold_vec[i]));
          }
        }
      }

      tria.refine_global(global_refinements);
    };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

    // mappings
    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 this->param.involves_h_multigrid());
  }

  void
  set_boundary_descriptor() final
  {
    std::shared_ptr<IncNS::BoundaryDescriptor<dim>> boundary_descriptor = this->boundary_descriptor;

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      pair;

    // fill boundary descriptor velocity

    // inflow
    boundary_descriptor->velocity->neumann_bc.insert(
      pair(BOUNDARY_ID_INFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));

    // outflow
    boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(BOUNDARY_ID_OUTFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));

    // fluid-structure interface
    boundary_descriptor->velocity->dirichlet_cached_bc.insert(BOUNDARY_ID_FSI);

    // fill boundary descriptor pressure

    // inflow
    boundary_descriptor->pressure->dirichlet_bc.insert(
      pair(BOUNDARY_ID_INFLOW, new PressureInflowBC<dim>()));

    // outflow
    boundary_descriptor->pressure->neumann_bc.insert(BOUNDARY_ID_OUTFLOW);

    // fluid-structure interface
    boundary_descriptor->pressure->neumann_bc.insert(BOUNDARY_ID_FSI);
  }

  void
  set_field_functions() final
  {
    std::shared_ptr<IncNS::FieldFunctions<dim>> field_functions = this->field_functions;

    field_functions->initial_solution_velocity.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_solution_pressure.reset(new dealii::Functions::ZeroFunction<dim>(1));
    field_functions->analytical_solution_pressure.reset(
      new dealii::Functions::ZeroFunction<dim>(1));
    field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<IncNS::PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    IncNS::PostProcessorData<dim> pp_data;

    // write output for visualization of results
    pp_data.output_data.time_control_data.is_active  = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time = 0.0;
    pp_data.output_data.time_control_data.trigger_interval =
      output_interval > 0.0 ? output_interval : OUTPUT_INTERVAL_TIME;
    pp_data.output_data.directory                 = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename                  = this->output_parameters.filename + "_fluid";
    pp_data.output_data.write_boundary_IDs        = true;
    pp_data.output_data.write_surface_mesh        = true;
    pp_data.output_data.write_vorticity           = true;
    pp_data.output_data.write_divergence          = true;
    pp_data.output_data.write_velocity_magnitude  = true;
    pp_data.output_data.write_vorticity_magnitude = true;
    pp_data.output_data.write_processor_id        = true;
    pp_data.output_data.write_higher_order        = true;
    pp_data.output_data.degree                    = std::max(2, (int)this->param.degree_u);

    std::shared_ptr<IncNS::PostProcessorBase<dim, Number>> pp;
    pp.reset(new IncNS::PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return pp;
  }


  void
  set_parameters_ale_poisson() final
  {
    using namespace Poisson;

    Parameters & param = this->ale_poisson_param;

    // MATHEMATICAL MODEL
    param.right_hand_side = false;

    // SPATIAL DISCRETIZATION
    param.spatial_discretization = SpatialDiscretization::CG;
    param.degree                 = this->param.mapping_degree;

    // SOLVER
    param.solver_data    = SolverData(1e4, ABS_TOL, ale_rel_tol, LinearSolver::FGMRES, 100);
    param.preconditioner = Preconditioner::Multigrid;

    param.multigrid_data.type                          = MultigridType::phMG;
    param.multigrid_data.p_sequence                    = PSequenceType::Bisect;
    param.multigrid_data.smoother_data.smoother        = MultigridSmoother::Chebyshev;
    param.multigrid_data.coarse_problem.solver         = MultigridCoarseGridSolver::CG;
    param.multigrid_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::AMG;
  }

  void
  set_boundary_descriptor_ale_poisson() final
  {
    std::shared_ptr<Poisson::BoundaryDescriptor<1, dim>> boundary_descriptor =
      this->ale_poisson_boundary_descriptor;

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
                                                                                  pair;
    typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

    std::vector<bool> mask = {true, true, true};

    // inflow
    boundary_descriptor->dirichlet_bc.insert(
      pair(BOUNDARY_ID_INFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(BOUNDARY_ID_INFLOW, mask));

    // outflow
    boundary_descriptor->dirichlet_bc.insert(
      pair(BOUNDARY_ID_OUTFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(BOUNDARY_ID_OUTFLOW, mask));

    // fluid-structure interface
    boundary_descriptor->dirichlet_cached_bc.insert(BOUNDARY_ID_FSI);
  }


  void
  set_field_functions_ale_poisson() final
  {
    std::shared_ptr<Poisson::FieldFunctions<dim>> field_functions =
      this->ale_poisson_field_functions;

    field_functions->initial_solution.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  void
  set_parameters_ale_elasticity() final
  {
    using namespace Structure;

    Parameters & param = this->ale_elasticity_param;

    param.problem_type         = ProblemType::Steady;
    param.body_force           = false;
    param.pull_back_body_force = false;
    param.large_deformation    = false;
    param.pull_back_traction   = false;
    param.material_type        = MaterialType::StVenantKirchhoff;

    param.degree = this->param.mapping_degree;

    param.newton_solver_data = Newton::SolverData(1e4, ABS_TOL, REL_TOL);
    if(param.large_deformation)
      param.solver_data =
        SolverData(1e4, ABS_TOL_LINEARIZED, REL_TOL_LINEARIZED, LinearSolver::FGMRES, 100);
    else
      param.solver_data = SolverData(1e4, ABS_TOL, REL_TOL, LinearSolver::FGMRES, 100);
    param.preconditioner                               = Preconditioner::Multigrid;
    param.multigrid_data.type                          = MultigridType::phMG;
    param.multigrid_data.coarse_problem.solver         = MultigridCoarseGridSolver::CG;
    param.multigrid_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::AMG;

    param.update_preconditioner                         = param.large_deformation;
    param.update_preconditioner_every_newton_iterations = 10;
  }

  void
  set_boundary_descriptor_ale_elasticity() final
  {
    std::shared_ptr<Structure::BoundaryDescriptor<dim>> boundary_descriptor =
      this->ale_elasticity_boundary_descriptor;

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
                                                                                  pair;
    typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

    std::vector<bool> mask = {false, false, true};

    // inflow
    boundary_descriptor->dirichlet_bc.insert(
      pair(BOUNDARY_ID_INFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
      pair(BOUNDARY_ID_INFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(BOUNDARY_ID_INFLOW, mask));

    // outflow
    boundary_descriptor->dirichlet_bc.insert(
      pair(BOUNDARY_ID_OUTFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
      pair(BOUNDARY_ID_OUTFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(BOUNDARY_ID_OUTFLOW, mask));

    // fluid-structure interface
    boundary_descriptor->dirichlet_cached_bc.insert(BOUNDARY_ID_FSI);
  }

  void
  set_material_descriptor_ale_elasticity() final
  {
    std::shared_ptr<Structure::MaterialDescriptor> material_descriptor =
      this->ale_elasticity_material_descriptor;

    using namespace Structure;

    typedef std::pair<dealii::types::material_id, std::shared_ptr<MaterialData>> Pair;

    AssertThrow(this->ale_elasticity_param.material_type == MaterialType::StVenantKirchhoff,
                dealii::ExcMessage("Material parameters for ALE elasticity problem not defined."));

    MaterialType const type         = MaterialType::StVenantKirchhoff;
    Type2D const       two_dim_type = Type2D::PlaneStress;

    double const youngs_modulus = 1.0;
    double const poissons_ratio = 0.3;
    material_descriptor->insert(
      Pair(0, new StVenantKirchhoffData<dim>(type, youngs_modulus, poissons_ratio, two_dim_type)));
  }

  void
  set_field_functions_ale_elasticity() final
  {
    std::shared_ptr<Structure::FieldFunctions<dim>> field_functions =
      this->ale_elasticity_field_functions;

    field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_displacement.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_velocity.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  IncNS::TemporalDiscretization temporal_discretization =
    IncNS::TemporalDiscretization::BDFDualSplitting;
};
} // namespace FluidFSI

namespace StructureFSI
{
template<int dim, typename Number>
class Application : public StructureFSI::ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : StructureFSI::ApplicationBase<dim, Number>(input_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    StructureFSI::ApplicationBase<dim, Number>::add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("EndTime",
                        end_time,
                        "End time of the simulation.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("TimeStepSize",
                        time_step_size,
                        "Constant time step size.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("OutputInterval",
                        output_interval,
                        "Time interval of the vtu output (0: END_TIME / 20).",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("StructureDensity",
                        DENSITY_STRUCTURE_OVERRIDE,
                        "Density of the structure; 0: default value.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter(
        "PullBackTraction",
        pull_back_traction,
        "Structure: pull back the (spatial) interface traction with the current "
        "deformation. false is required by FSI/AccelerationMethod = OptimalControl.",
        dealii::Patterns::Bool());
      prm.add_parameter("SpectralRadius",
                        spectral_radius,
                        "Spectral radius of the generalized-alpha (Bossak) structure integrator.",
                        dealii::Patterns::Double(0.0, 1.0));
      prm.add_parameter("StructurePreconditioner",
                        structure_preconditioner,
                        "Preconditioner of the linear solver of the structure (Direct: sparse "
                        "direct solver of the assembled matrix).",
                        Patterns::Enum<Structure::Preconditioner>());
      prm.add_parameter("StructurePreconditionerUpdate",
                        structure_preconditioner_update,
                        "Update of the structure preconditioner every ... time steps and Newton "
                        "iterations (0: never, the preconditioner of the first solve is kept).",
                        dealii::Patterns::Integer(0));
      prm.add_parameter("StructureNewtonRelTol",
                        structure_newton_rel_tol,
                        "Relative tolerance of the Newton solver of the structure.",
                        dealii::Patterns::Double(0.0));
      prm.add_parameter("StructureLinearRelTol",
                        structure_linear_rel_tol,
                        "Relative tolerance of the linear solver of the structure.",
                        dealii::Patterns::Double(0.0));
    }
    prm.leave_subsection();
  }

private:
  double                    end_time                        = END_TIME;
  double                    time_step_size                  = TIME_STEP_SIZE;
  double                    output_interval                 = 0.0;
  bool                      pull_back_traction              = true;
  double                    spectral_radius                 = 0.8;
  Structure::Preconditioner structure_preconditioner        = Structure::Preconditioner::AMG;
  unsigned int              structure_preconditioner_update = 10;
  double                    structure_newton_rel_tol        = REL_TOL;
  double                    structure_linear_rel_tol        = REL_TOL_LINEARIZED;

  void
  set_parameters() final
  {
    using namespace Structure;

    Parameters & param = this->param;

    param.problem_type         = ProblemType::Unsteady;
    param.body_force           = false;
    param.pull_back_body_force = false;
    param.large_deformation    = true;
    param.pull_back_traction   = pull_back_traction;
    param.material_type        = MaterialType::StVenantKirchhoff;

    param.density =
      DENSITY_STRUCTURE_OVERRIDE > 0.0 ? DENSITY_STRUCTURE_OVERRIDE : DENSITY_STRUCTURE;

    param.start_time                           = 0.0;
    param.end_time                             = end_time;
    param.time_step_size                       = time_step_size;
    param.gen_alpha_type                       = GenAlphaType::BossakAlpha;
    param.spectral_radius                      = spectral_radius;
    param.solver_info_data.interval_time_steps = OUTPUT_SOLVER_INFO_EVERY_TIME_STEPS;

    param.grid.triangulation_type     = TriangulationType::Distributed;
    param.mapping_degree              = MAPPING_DEGREE;
    param.mapping_degree_coarse_grids = param.mapping_degree;

    param.newton_solver_data = Newton::SolverData(1e4, ABS_TOL, structure_newton_rel_tol);
    if(param.large_deformation)
      param.solver_data =
        SolverData(1e4, ABS_TOL_LINEARIZED, structure_linear_rel_tol, LinearSolver::FGMRES, 100);
    else
      param.solver_data = SolverData(1e4, ABS_TOL, REL_TOL, LinearSolver::FGMRES, 100);
    param.preconditioner                               = structure_preconditioner;
    param.multigrid_data.type                          = MultigridType::phMG;
    param.multigrid_data.coarse_problem.solver         = MultigridCoarseGridSolver::CG;
    param.multigrid_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::AMG;

    unsigned int const update_interval           = std::max(1u, structure_preconditioner_update);
    param.update_preconditioner                  = structure_preconditioner_update > 0;
    param.update_preconditioner_every_time_steps = update_interval;
    param.update_preconditioner_every_newton_iterations = update_interval;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    auto const lambda_create_triangulation = [&](dealii::Triangulation<dim, dim> & tria,
                                                 std::vector<dealii::GridTools::PeriodicFacePair<
                                                   typename dealii::Triangulation<
                                                     dim>::cell_iterator>> & periodic_face_pairs,
                                                 unsigned int const          global_refinements,
                                                 std::vector<unsigned int> const &
                                                   vector_local_refinements) {
      (void)periodic_face_pairs;
      (void)vector_local_refinements;

      AssertThrow(
        this->param.grid.triangulation_type != TriangulationType::FullyDistributed,
        dealii::ExcMessage(
          "Manifolds might not be applied correctly for TriangulationType::FullyDistributed. "
          "Try to use another triangulation type, or try to fix these limitations in ExaDG or deal.II."));

      dealii::Triangulation<2> tria_2d;
      dealii::GridGenerator::hyper_shell(
        tria_2d, dealii::Point<2>(), R_INNER, R_OUTER, N_CELLS_AXIAL, true);
      dealii::GridTools::rotate(dealii::numbers::PI / 4, tria_2d);

      // extrude in z-direction
      dealii::GridGenerator::extrude_triangulation(tria_2d, N_CELLS_AXIAL + 1, L, tria);

      for(auto cell : tria.cell_iterators())
      {
        for(auto const & f : cell->face_indices())
        {
          if(cell->face(f)->at_boundary())
          {
            double const z   = cell->face(f)->center()(dim - 1);
            double const TOL = 1.e-10;

            // left boundary
            if(std::fabs(z - 0.0) < TOL)
            {
              cell->face(f)->set_boundary_id(BOUNDARY_ID_INFLOW);
            }
            else if(std::fabs(z - L) < TOL)
            {
              cell->face(f)->set_boundary_id(BOUNDARY_ID_OUTFLOW);
            }

            // outer boundary
            bool face_at_outer_boundary = true;
            for(auto const & v : cell->face(f)->vertex_indices())
            {
              dealii::Point<dim> point =
                dealii::Point<dim>(cell->face(f)->vertex(v)[0], cell->face(f)->vertex(v)[1], 0);

              if(std::abs(point.norm() - R_OUTER) > TOL)
              {
                face_at_outer_boundary = false;
                break;
              }
            }

            if(face_at_outer_boundary)
            {
              cell->face(f)->set_boundary_id(BOUNDARY_ID_WALLS);
            }
          }
        }

        cell->set_all_manifold_ids(MANIFOLD_ID_CYLINDER);
      }

      // set cylindrical manifold
      std::shared_ptr<dealii::Manifold<dim>> cylinder_manifold;
      cylinder_manifold = std::shared_ptr<dealii::Manifold<dim>>(
        static_cast<dealii::Manifold<dim> *>(new MyCylindricalManifold<dim>(dealii::Point<dim>())));
      tria.set_manifold(MANIFOLD_ID_CYLINDER, *cylinder_manifold);

      tria.refine_global(global_refinements);
    };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

    // mappings
    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 this->param.involves_h_multigrid());
  }

  void
  set_boundary_descriptor() final
  {
    std::shared_ptr<Structure::BoundaryDescriptor<dim>> boundary_descriptor =
      this->boundary_descriptor;

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
                                                                                  pair;
    typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

    // left and right boundaries are clamped
    boundary_descriptor->dirichlet_bc.insert(
      pair(BOUNDARY_ID_INFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
      pair(BOUNDARY_ID_INFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_component_mask.insert(
      pair_mask(BOUNDARY_ID_INFLOW, dealii::ComponentMask()));

    boundary_descriptor->dirichlet_bc.insert(
      pair(BOUNDARY_ID_OUTFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
      pair(BOUNDARY_ID_OUTFLOW, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_component_mask.insert(
      pair_mask(BOUNDARY_ID_OUTFLOW, dealii::ComponentMask()));

    // zero traction at wall boundaries
    boundary_descriptor->neumann_bc.insert(
      pair(BOUNDARY_ID_WALLS, new dealii::Functions::ZeroFunction<dim>(dim)));

    // fluid-structure interface
    boundary_descriptor->neumann_cached_bc.insert(BOUNDARY_ID_FSI);
  }

  void
  set_material_descriptor() final
  {
    std::shared_ptr<Structure::MaterialDescriptor> material_descriptor = this->material_descriptor;

    using namespace Structure;

    typedef std::pair<dealii::types::material_id, std::shared_ptr<MaterialData>> Pair;

    AssertThrow(this->param.material_type == MaterialType::StVenantKirchhoff,
                dealii::ExcMessage("Material parameters for elasticity problem not defined."));

    MaterialType const type         = MaterialType::StVenantKirchhoff;
    Type2D const       two_dim_type = Type2D::PlaneStress;

    material_descriptor->insert(Pair(0,
                                     new StVenantKirchhoffData<dim>(type,
                                                                    YOUNGS_MODULUS_STRUCTURE,
                                                                    POISSONS_RATIO_STRUCTURE,
                                                                    two_dim_type)));
  }

  void
  set_field_functions() final
  {
    std::shared_ptr<Structure::FieldFunctions<dim>> field_functions = this->field_functions;

    field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_displacement.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_velocity.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<Structure::PostProcessor<dim, Number>>
  create_postprocessor() final
  {
    using namespace Structure;

    PostProcessorData<dim> pp_data;

    pp_data.output_data.time_control_data.is_active  = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time = 0.0;
    pp_data.output_data.time_control_data.trigger_interval =
      output_interval > 0.0 ? output_interval : OUTPUT_INTERVAL_TIME;
    pp_data.output_data.directory          = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename           = this->output_parameters.filename + "_structure";
    pp_data.output_data.write_higher_order = true;
    pp_data.output_data.degree             = std::max(2, (int)this->param.degree);

    std::shared_ptr<PostProcessor<dim, Number>> post(
      new PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return post;
  }
};

} // namespace StructureFSI

namespace FSI
{
template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
  {
    this->structure = std::make_shared<StructureFSI::Application<dim, Number>>(input_file, comm);
    this->fluid     = std::make_shared<FluidFSI::Application<dim, Number>>(input_file, comm);
  }
};
} // namespace FSI

} // namespace ExaDG

#include <exadg/fluid_structure_interaction/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_FSI_PRESSURE_WAVE_H_ */
