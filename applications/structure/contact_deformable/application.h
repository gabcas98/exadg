/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by the ExaDG authors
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

#ifndef STRUCTURE_CONTACT_DEFORMABLE
#define STRUCTURE_CONTACT_DEFORMABLE

#include <deal.II/grid/manifold_lib.h>

/*
 * Frictionless contact between two deformable bodies (penalty method, Gauss-point-to-segment,
 * see DeformableContact), 2d, plane strain, linear elements.
 *
 * Setup "TwoBlocks": the lower block [0, 2] x [-0.5, 0] is clamped at y = -0.5. The upper block
 * [0.5, 1.5] x [g_0, g_0 + 0.5] (non-matching mesh) is moved by a prescribed displacement of its
 * top face: first downwards by g_0 + c (t <= 1/2: approach, contact and compression c), then
 * tangentially by s (t > 1/2: frictionless sliding over the lower block).
 *
 * ContactSurfaces = Faces: slave = bottom face of the upper block, master = top face of the lower
 * block (one pass). ContactSurfaces = Boundary: the whole boundary of each block except the
 * Dirichlet faces is a contact surface, two passes (both blocks are slave and master), which
 * increases the number of surface primitives searched.
 *
 * Setup "SlottedBlock" (self-contact): the block [0, 1] x [0, 1] with a slot [0, 0.6] x
 * [0.5 - w/2, 0.5 + w/2] (w = SlotWidth) that opens to the left; the two halves are connected by
 * the bridge x > 0.6. The bottom is clamped, the top face is moved down by Push * t * (1 - x), so
 * that the upper arm rotates and the slot closes from its mouth. SlotSurfaces = SelfContact: both
 * faces of the slot form one contact surface in self-contact (pair (20, 20), the search has to
 * exclude the faces of the same side); TwoPass: the faces are two surfaces 21, 22 with the pairs
 * (21, 22) and (22, 21). Both describe the same problem and give the same solution.
 *
 * Setup "CrushedRing" (self-contact, validation): the ring R_i <= |x| <= 1 (R_i = RingInnerRadius)
 * is crushed between two rigid frictionless plates y = +-(1 - d t / 2) (d = Crush, the total
 * approach of the plates), existing rigid obstacle contact (AnalyticContactMethod) on the outer
 * surface. RingModel = Half: the half ring x >= 0 (symmetry u_x = 0 at x = 0), the inner surface is
 * one self-contact surface (pair (20, 20), DeformableContactMethod). RingModel = Quarter: the
 * quarter ring x, y >= 0 with the additional symmetry u_y = 0 at y = 0, the inner surface is in
 * contact with the rigid plane y = 0 (existing rigid obstacle contact). Both models describe the
 * same problem (by symmetry) with independent contact implementations; with consistent methods
 * (Nitsche, augmented Lagrangian) they converge to the same solution. The force of the upper plate
 * is written to <output>_contact_boundaries.txt (boundary id 5).
 *
 * Setup "PressurizedRing" (self-contact, validation): the same ring (RingModel = Half or Quarter)
 * under a uniform external follower pressure p = Pressure * t on the outer surface (no plates).
 * The ring buckles into the two-lobe mode and the opposite sides of the inner surface come into
 * contact (thin rings: Flaherty, Keller, Rubinow 1972, buckling at p R_o R^2 / D = 3, first
 * contact at 5.247, D = E t^3 / (12 (1 - nu^2)), R mean radius, R_o = 1 outer radius). The initial
 * shape is the ellipse x (1 + RingImperfection), y (1 - RingImperfection) (lobes in y direction).
 * Half: the rigid translation in y is suppressed by u_y = 0 at the inner side point (R_i, 0)
 * (zero by symmetry; constraint of a single vertex, a constraint of faces would excite the soft
 * two-lobe mode of a thin ring). The
 * displacements of the crown and side points are written to <output>_ring.txt.
 *
 * LowerBlock = Deformable: as described above. LowerBlock = Clamped: the top face of the lower
 * block is clamped as well, i.e. the master surface is the rigid plane y = 0, represented by mesh
 * faces and found by the search. LowerBlock = AnalyticPlane: same mesh and clamping, but the
 * contact is the existing penalty contact with the analytic rigid plane phi(x) = y on the bottom
 * face of the upper block (BoundaryDescriptor::contact_bc, no search). Clamped and AnalyticPlane
 * are the same problem and have to give the same solution (ContactSurfaces = Faces).
 */

namespace ExaDG
{
namespace Structure
{
/*
 * Displacement of the top face of the upper block.
 */
template<int dim>
class TopDisplacement : public dealii::Function<dim>
{
public:
  TopDisplacement(double const approach, double const slide, double const t_press)
    : dealii::Function<dim>(dim), approach(approach), slide(slide), t_press(t_press)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    (void)p;
    double const t = this->get_time();
    if(c == 0)
      return slide * std::max(t - t_press, 0.0) / (1.0 - t_press);
    else if(c == 1)
      return -approach * std::min(t / t_press, 1.0);
    return 0.0;
  }

private:
  double const approach, slide, t_press;
};

/*
 * Vertical displacement - push * t * (1 - x) of the top face (SlottedBlock): maximum above the
 * mouth of the slot, zero above the end of the bridge (smooth, no singular corner).
 */
template<int dim>
class PushDisplacement : public dealii::Function<dim>
{
public:
  PushDisplacement(double const push) : dealii::Function<dim>(dim), push(push)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    return (c == 1) ? -push * this->get_time() * (1.0 - p[0]) : 0.0;
  }

private:
  double const push;
};

enum class Setup
{
  TwoBlocks,
  SlottedBlock,
  CrushedRing,
  PressurizedRing
};

/*
 * Follower pressure p = p_max t (load factor t).
 */
template<int dim>
class RampedPressure : public dealii::Function<dim>
{
public:
  RampedPressure(double const p_max) : dealii::Function<dim>(1), p_max(p_max)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    (void)p;
    (void)component;
    return p_max * this->get_time();
  }

private:
  double const p_max;
};

// CrushedRing: half ring with self-contact or quarter ring with contact on the symmetry plane
// 3d tube: end z = TubeLength clamped (u = 0) or sliding (u_z = 0, plane strain with the
// mid-plane symmetry)
enum class TubeEnd
{
  Clamped,
  Sliding
};

enum class RingModel
{
  Half,
  Quarter
};

/*
 * Rigid plate of the CrushedRing setup, y = side (1 - crush t / 2) (side = +1: upper plate, the
 * body is below, side = -1: lower plate), phi(x) = 1 - crush t / 2 - side x_1.
 */
template<int dim>
class Plate : public dealii::Function<dim>
{
public:
  Plate(double const side, double const crush)
    : dealii::Function<dim>(1), side(side), crush(crush)
  {
  }

  double
  value(dealii::Point<dim> const & x, unsigned int const component = 0) const final
  {
    (void)component;
    return 1.0 - 0.5 * crush * this->get_time() - side * x[1];
  }

  dealii::Tensor<1, dim>
  gradient(dealii::Point<dim> const & x, unsigned int const component = 0) const final
  {
    (void)x;
    (void)component;
    dealii::Tensor<1, dim> n;
    n[1] = -side;
    return n;
  }

  dealii::SymmetricTensor<2, dim>
  hessian(dealii::Point<dim> const & x, unsigned int const component = 0) const final
  {
    (void)x;
    (void)component;
    return dealii::SymmetricTensor<2, dim>();
  }

private:
  double const side, crush;
};

// SlottedBlock: the two faces of the slot as one self-contact surface or as two surfaces in
// contact with each other in both directions (two passes)
enum class SlotSurfaces
{
  SelfContact,
  TwoPass
};

enum class ContactSurfaces
{
  Faces,
  Boundary
};

enum class LowerBlock
{
  Deformable,
  Clamped,
  AnalyticPlane
};

/*
 * Rigid plane y = 0 with normal (0, 1), phi(x) = x_1.
 */
template<int dim>
class HorizontalPlane : public dealii::Function<dim>
{
public:
  HorizontalPlane() : dealii::Function<dim>(1)
  {
  }

  double
  value(dealii::Point<dim> const & x, unsigned int const component = 0) const final
  {
    (void)component;
    return x[1];
  }

  dealii::Tensor<1, dim>
  gradient(dealii::Point<dim> const & x, unsigned int const component = 0) const final
  {
    (void)x;
    (void)component;
    dealii::Tensor<1, dim> n;
    n[1] = 1.0;
    return n;
  }

  dealii::SymmetricTensor<2, dim>
  hessian(dealii::Point<dim> const & x, unsigned int const component = 0) const final
  {
    (void)x;
    (void)component;
    return dealii::SymmetricTensor<2, dim>();
  }
};

/*
 * Active strain gamma_1(X) = gamma_max exp(-z^2 / (2 sigma^2)) (3d, contraction band centered at
 * the mid-plane z = 0), gamma_max (2d).
 */
template<int dim>
class GaussianActivation : public dealii::Function<dim>
{
public:
  GaussianActivation(double const gamma_max,
                     double const sigma,
                     double const layer_radius,
                     double const layer_width)
    : dealii::Function<dim>(1),
      gamma_max(gamma_max),
      sigma(sigma),
      layer_radius(layer_radius),
      layer_width(layer_width)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    (void)component;
    // active (muscle) layer r > layer_radius: smoothed Heaviside of width layer_width
    double layer = 1.0;
    if(layer_radius > 0.0)
      layer = 0.5 * (1.0 + std::tanh((std::hypot(p[0], p[1]) - layer_radius) / layer_width));
    if(dim == 3)
      return layer * gamma_max * std::exp(-p[dim - 1] * p[dim - 1] / (2.0 * sigma * sigma));
    return layer * gamma_max;
  }

private:
  double const gamma_max, sigma, layer_radius, layer_width;
};

// point (x, y) in 2d, (x, y, 0) in 3d
template<int dim>
dealii::Point<dim>
point_xy(double const x, double const y)
{
  dealii::Point<dim> p;
  p[0] = x;
  p[1] = y;
  return p;
}

/*
 * PressurizedRing: in addition, the load factor, the pressure and the displacements of given
 * vertices of the reference configuration after every postprocessing (serial).
 */
template<int dim, typename Number>
class RingPostProcessor : public PostProcessor<dim, Number>
{
public:
  typedef typename PostProcessor<dim, Number>::VectorType VectorType;

  RingPostProcessor(PostProcessorData<dim> const &   pp_data,
                    MPI_Comm const &                 mpi_comm,
                    std::vector<dealii::Point<dim>>  points,
                    std::string const &              filename,
                    double const                     p_max,
                    dealii::types::boundary_id const inner_id,
                    unsigned int const               symmetry_factor)
    : PostProcessor<dim, Number>(pp_data, mpi_comm),
      mpi_comm(mpi_comm),
      points(points),
      filename(filename),
      p_max(p_max),
      inner_id(inner_id),
      symmetry_factor(symmetry_factor)
  {
  }

  void
  setup(Operator<dim, Number> const & pde_operator_in) final
  {
    PostProcessor<dim, Number>::setup(pde_operator_in);
    pde_operator = &pde_operator_in;

    // DoF indices of the vertices (locally owned cells, combined over the processes: index + 1,
    // 0 if not found)
    dealii::DoFHandler<dim> const & dof_handler = pde_operator->get_dof_handler();
    std::vector<dealii::types::global_dof_index> dofs(points.size() * dim, 0);
    for(auto const & cell : dof_handler.active_cell_iterators())
      if(cell->is_locally_owned())
        for(unsigned int const v : cell->vertex_indices())
          for(unsigned int i = 0; i < points.size(); ++i)
            if(cell->vertex(v).distance(points[i]) < 1e-10)
              for(unsigned int d = 0; d < dim; ++d)
                dofs[i * dim + d] = cell->vertex_dof_index(v, d) + 1;
    {
      int const ierr = MPI_Allreduce(MPI_IN_PLACE,
                                     dofs.data(),
                                     dofs.size(),
                                     dealii::Utilities::MPI::mpi_type_id_for_type<
                                       dealii::types::global_dof_index>,
                                     MPI_MAX,
                                     mpi_comm);
      AssertThrowMPI(ierr);
    }
    vertex_dofs.assign(points.size(), std::vector<dealii::types::global_dof_index>(dim, 0));
    for(unsigned int i = 0; i < points.size(); ++i)
      for(unsigned int d = 0; d < dim; ++d)
      {
        AssertThrow(dofs[i * dim + d] > 0,
                    dealii::ExcMessage("Ring point is not a vertex of the mesh."));
        vertex_dofs[i][d] = dofs[i * dim + d] - 1;
      }

    // vertices of the inner surface (boundary id inner_id) ordered by the angle: reference
    // position and DoFs, gathered from all processes
    std::vector<double> local;
    for(auto const & cell : dof_handler.active_cell_iterators())
      if(cell->is_locally_owned())
        for(unsigned int const f : cell->face_indices())
          if(cell->at_boundary(f) and cell->face(f)->boundary_id() == inner_id)
            for(unsigned int const v : cell->face(f)->vertex_indices())
            {
              dealii::Point<dim> const X = cell->face(f)->vertex(v);
              // 3d: cross-section z = 0 (mid-plane of the tube)
              if(dim == 3 and std::abs(X[dim - 1]) > 1e-10)
                continue;
              local.insert(local.end(),
                           {std::atan2(X[1], X[0]),
                            X[0],
                            X[1],
                            double(cell->face(f)->vertex_dof_index(v, 0)),
                            double(cell->face(f)->vertex_dof_index(v, 1))});
            }
    std::map<dealii::types::global_dof_index, std::array<double, 5>> inner;
    for(std::vector<double> const & other : dealii::Utilities::MPI::all_gather(mpi_comm, local))
      for(unsigned int k = 0; k + 4 < other.size(); k += 5)
        inner[dealii::types::global_dof_index(other[k + 3])] = {
          {other[k], other[k + 1], other[k + 2], other[k + 3], other[k + 4]}};
    std::vector<std::array<double, 5>> sorted;
    for(auto const & entry : inner)
      sorted.push_back(entry.second);
    std::sort(sorted.begin(), sorted.end());
    inner_X.clear();
    inner_dofs.clear();
    for(auto const & entry : sorted)
    {
      inner_X.push_back(point_xy<dim>(entry[1], entry[2]));
      inner_dofs.push_back({{dealii::types::global_dof_index(entry[3]),
                             dealii::types::global_dof_index(entry[4])}});
    }

    if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    {
      std::ofstream f(filename);
      f << "# load factor, pressure, displacements of the points";
      for(auto const & point : points)
        f << " (" << point << ")";
      f << ", area enclosed by the inner surface (full ring)" << std::endl;
    }
  }

  void
  do_postprocessing(VectorType const &     solution,
                    double const           time,
                    types::time_step const time_step_number) final
  {
    PostProcessor<dim, Number>::do_postprocessing(solution, time, time_step_number);

    // load factor of the operator (the quasi-static driver does not pass the time)
    double const        t = pde_operator->compute_contact_quantities(solution, false).time;
    std::vector<double> values;
    for(auto const & dofs : vertex_dofs)
      for(unsigned int d = 0; d < dim; ++d)
        values.push_back(solution.in_local_range(dofs[d]) ? double(solution(dofs[d])) : 0.0);
    for(auto const & dofs : inner_dofs)
      for(unsigned int d = 0; d < 2; ++d)
        values.push_back(solution.in_local_range(dofs[d]) ? double(solution(dofs[d])) : 0.0);
    {
      int const ierr =
        MPI_Allreduce(MPI_IN_PLACE, values.data(), values.size(), MPI_DOUBLE, MPI_SUM, mpi_comm);
      AssertThrowMPI(ierr);
    }

    // area enclosed by the inner surface: polygon of the deformed vertices (ordered by the
    // reference angle) closed through the origin (quarter ring: the end points lie on the symmetry
    // lines, half ring: on x = 0), times the number of symmetric parts
    unsigned int const offset = vertex_dofs.size() * dim;
    double             area   = 0.0;
    dealii::Point<dim> previous;
    for(unsigned int i = 0; i <= inner_X.size(); ++i)
    {
      dealii::Point<dim> x;
      if(i < inner_X.size())
        for(unsigned int d = 0; d < 2; ++d)
          x[d] = inner_X[i][d] + values[offset + i * 2 + d];
      area += 0.5 * (previous[0] * x[1] - x[0] * previous[1]);
      previous = x;
    }
    area *= symmetry_factor;

    if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    {
      std::ofstream f(filename, std::ios::app);
      f << std::scientific << std::setprecision(12) << t << " " << p_max * t;
      for(unsigned int i = 0; i < offset; ++i)
        f << " " << values[i];
      f << " " << area << std::endl;
    }
  }

private:
  MPI_Comm const                                            mpi_comm;
  std::vector<dealii::Point<dim>>                           points;
  std::string const                                         filename;
  double const                                              p_max;
  Operator<dim, Number> const *                             pde_operator = nullptr;
  std::vector<std::vector<dealii::types::global_dof_index>> vertex_dofs;
  dealii::types::boundary_id const                          inner_id;
  unsigned int const                                        symmetry_factor;
  std::vector<dealii::Point<dim>>                           inner_X;
  std::vector<std::array<dealii::types::global_dof_index, 2>> inner_dofs;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("Setup",
                        setup,
                        "TwoBlocks, SlottedBlock, CrushedRing or PressurizedRing (self-contact).");
      prm.add_parameter("RingModel", ring_model, "CrushedRing: Half or Quarter.");
      prm.add_parameter("RingInnerRadius", ring_inner_radius, "CrushedRing: inner radius.");
      prm.add_parameter("RingCells", ring_cells, "CrushedRing: coarse cells per quarter.");
      prm.add_parameter("Crush", crush, "CrushedRing: total approach of the plates.");
      prm.add_parameter("Pressure", pressure, "PressurizedRing: final external pressure.");
      prm.add_parameter("FoldNumber", fold_number, "Folded lumen: number of folds n (even).");
      prm.add_parameter("FoldAmplitude", fold_amplitude, "Folded lumen: relative amplitude a.");
      prm.add_parameter("TubeLength", tube_length, "3d tube: half length (z in [0, TubeLength]).");
      prm.add_parameter("AxialCells", axial_cells, "3d tube: coarse cells along z.");
      prm.add_parameter("TubeEnd", tube_end, "3d tube: Clamped or Sliding (u_z = 0) end.");
      prm.add_parameter("RingImperfection",
                        ring_imperfection,
                        "PressurizedRing: ellipticity of the initial shape.");
      prm.add_parameter("SlotSurfaces", slot_surfaces, "SlottedBlock: SelfContact or TwoPass.");
      prm.add_parameter("SlotWidth", slot_width, "SlottedBlock: width of the slot.");
      prm.add_parameter("Push", push, "SlottedBlock: displacement of the loaded part of the top.");
      prm.add_parameter("ContactSurfaces", contact_surfaces, "Faces or Boundary.");
      prm.add_parameter("LowerBlock",
                        lower_block,
                        "Deformable, Clamped (rigid master faces) or AnalyticPlane (existing "
                        "penalty contact with the plane y = 0).");
      prm.add_parameter("InitialGap", initial_gap, "Initial gap g_0 between the blocks.");
      prm.add_parameter("Compression", compression, "Compression c after contact.");
      prm.add_parameter("Slide", slide, "Tangential displacement s of the upper block.");
      prm.add_parameter("Material",
                        material,
                        "StVenantKirchhoff or IncompressibleNeoHookean (compressible neo-Hookean, "
                        "shear and bulk modulus from E and nu).");
      prm.add_parameter("YoungsModulus", youngs_modulus, "Young's modulus.");
      prm.add_parameter("ViscousFraction",
                        viscous_fraction,
                        "Neo-Hookean: relaxing fraction gamma of the shear modulus (Maxwell element, "
                        "long-term shear modulus (1 - gamma) mu).");
      prm.add_parameter("RelaxationTime", relaxation_time, "Neo-Hookean: relaxation time tau.");
      prm.add_parameter("ActiveStrain",
                        active_strain_max,
                        "Neo-Hookean: maximum circumferential active strain gamma at load factor 1.");
      prm.add_parameter("ActiveWidth", active_width, "3d: width sigma of the Gaussian band.");
      prm.add_parameter("ActiveLayerRadius",
                        active_layer_radius,
                        "Active strain only for r > this radius (outer muscle layer; 0: all).");
      prm.add_parameter("OgdenAlpha",
                        ogden_alpha,
                        "Neo-Hookean material: one-term Ogden isochoric part with this exponent "
                        "and the same initial shear modulus (0: neo-Hookean; 2d plane strain).");
      prm.add_parameter("LoadDuration",
                        load_duration,
                        "Physical duration of the quasi-static load path (load factor 0 -> 1).");
      prm.add_parameter("PoissonsRatio", poissons_ratio, "Poisson's ratio.");
      prm.add_parameter("PenaltyParameter", penalty_parameter, "Penalty parameter epsilon.");
      prm.add_parameter("ContactRadius", contact_radius, "Detection radius r_c.");
      prm.add_parameter("Skin", skin, "Skin delta of the Verlet list.");
      prm.add_parameter("ProjectionTolerance",
                        projection_tolerance,
                        "Admissible projections xi in [-tau, 1 + tau].");
      prm.add_parameter("Search", search, "Exhaustive or Verlet.");
      prm.add_parameter("ContactInPreconditioner",
                        contact_in_preconditioner,
                        "Add the contact stiffness to the AMG matrix.");
      prm.add_parameter("PreconditionerCoupling",
                        preconditioner_coupling,
                        "Slave-master coupling in the AMG matrix (extended sparsity pattern).");
      prm.add_parameter("AugmentedLagrangian",
                        augmented_lagrangian,
                        "Penalty method with augmented Lagrangian (Uzawa) multipliers.");
      prm.add_parameter("UzawaGapTolerance",
                        uzawa_gap_tolerance,
                        "Maximum penetration at which the Uzawa iteration stops.");
      prm.add_parameter("DeformableContactMethod",
                        deformable_contact_method,
                        "Deformable contact: Penalty (PenaltyParameter = epsilon) or Nitsche "
                        "(theta = 0, PenaltyParameter = gamma_0 E).");
      prm.add_parameter("AnalyticContactMethod",
                        analytic_contact_method,
                        "LowerBlock = AnalyticPlane: Penalty or Nitsche (theta = 0).");
      prm.add_parameter("NitscheParameter",
                        nitsche_parameter,
                        "Nitsche: gamma_0 E (gamma = gamma_0 E (k+1)^2 |dK| / |K|).");
      prm.add_parameter("NonmonotoneFactor",
                        nonmonotone_factor,
                        "Newton: maximum growth of the residual for a non-monotone full step.");
      prm.add_parameter("NonmonotoneSteps",
                        nonmonotone_steps,
                        "Newton: number of non-monotone full steps per solve.");
      prm.add_parameter("SmootherIterations",
                        smoother_iterations,
                        "Multigrid: Chebyshev degree of the point Jacobi smoother.");
      prm.add_parameter("CoarseRelativeTolerance",
                        coarse_relative_tolerance,
                        "Multigrid: relative tolerance of the coarse-grid solver (CG + AMG).");
      prm.add_parameter("ContactOnMultigridLevels",
                        contact_on_multigrid_levels,
                        "Multigrid: re-discretize the deformable contact on all levels.");
      prm.add_parameter("ContactFacets",
                        contact_facets,
                        "Facet formulation of the deformable contact (always in 3d).");
      prm.add_parameter("SmoothNormals",
                        smooth_normals,
                        "Continuous master normal (averaged nodal normals).");
      prm.add_parameter("LogContactState",
                        log_contact_state,
                        "Print the contact state changes and the Newton residuals.");
      prm.add_parameter("VerifySearch",
                        verify_search,
                        "Repeat every Verlet query with the exhaustive search.");
      prm.add_parameter("LoadIncrement", load_increment, "Load increment (quasi-static).");
      prm.add_parameter("PostprocessEveryLoadStep",
                        postprocess_every_load_step,
                        "Postprocessing (output, contact quantities) after every load step.");
      prm.add_parameter("Preconditioner", preconditioner, "Preconditioner (None, AMG, ...).");
      prm.add_parameter("AMGSmoother",
                        amg_smoother,
                        "AMG (ML) smoother: ILU (block ILU in parallel) or Chebyshev.");
      prm.add_parameter("AMGSmootherSweeps", amg_smoother_sweeps, "AMG (ML) smoother sweeps.");
      prm.add_parameter("NewtonAbsTol", newton_abs_tol, "Absolute tolerance of Newton's method.");
      prm.add_parameter("NewtonMaxIterations",
                        newton_max_iterations,
                        "Maximum number of Newton iterations per load step.");
      prm.add_parameter("AdaptiveLoadIncrement",
                        adaptive_load_increment,
                        "Keep a reduced load increment after a failed step, double it after "
                        "steps with at most 6 Newton iterations.");
      prm.add_parameter("LinearRelTol",
                        linear_rel_tol,
                        "Relative tolerance of the linear solver in Newton's method.");
      prm.add_parameter("LinearMaxIterations",
                        linear_max_iterations,
                        "Maximum number of linear iterations (a failed linear solve reduces the "
                        "load increment).");
      prm.add_parameter("PreconditionerUpdateNewtonIterations",
                        preconditioner_update_newton_iterations,
                        "Update the preconditioner every n Newton iterations (and after every "
                        "converged load step).");
    }
    prm.leave_subsection();
  }

private:
  void
  set_parameters() final
  {
    this->param.problem_type         = ProblemType::QuasiStatic;
    this->param.body_force           = false;
    this->param.large_deformation    = true;
    this->param.pull_back_body_force = false;
    this->param.pull_back_traction   = false;
    this->param.material_type        = material;

    // AnalyticPlane, CrushedRing: existing penalty contact with a rigid obstacle, same penalty
    // parameter
    if(analytic_contact_used())
    {
      this->param.contact_method = analytic_contact_method;
      this->param.contact_penalty_parameter =
        (analytic_contact_method == ContactMethod::Nitsche) ? nitsche_parameter : penalty_parameter;
    }

    this->param.deformable_contact_penalty_parameter       = penalty_parameter;
    this->param.deformable_contact_radius                  = contact_radius;
    this->param.deformable_contact_skin                    = skin;
    this->param.deformable_contact_projection_tolerance    = projection_tolerance;
    this->param.deformable_contact_search                  = search;
    this->param.deformable_contact_verify_search           = verify_search;
    this->param.deformable_contact_in_preconditioner       = contact_in_preconditioner;
    this->param.deformable_contact_preconditioner_coupling = preconditioner_coupling;
    this->param.deformable_contact_log                     = log_contact_state;
    this->param.deformable_contact_smooth_normals          = smooth_normals;
    this->param.deformable_contact_facets                  = contact_facets;
    this->param.deformable_contact_method                  = deformable_contact_method;
    this->param.deformable_contact_augmented_lagrangian    = augmented_lagrangian;
    this->param.deformable_contact_uzawa_gap_tolerance     = uzawa_gap_tolerance;

    this->param.load_increment              = load_increment;
    this->param.postprocess_every_load_step = postprocess_every_load_step;

    this->param.mapping_degree              = 1;
    this->param.mapping_degree_coarse_grids = 1;

    this->param.grid.element_type       = ElementType::Hypercube;
    // parallel runs: distributed triangulation (serial runs keep the serial triangulation and
    // therefore the cell order of the reference results)
    this->param.grid.triangulation_type =
      (dealii::Utilities::MPI::n_mpi_processes(this->mpi_comm) > 1) ? TriangulationType::Distributed :
                                                                       TriangulationType::Serial;
    // h-multigrid with separate coarse triangulations (required by the deformable contact on the
    // multigrid levels)
    this->param.grid.create_coarse_triangulations = (preconditioner == Preconditioner::Multigrid);

    this->param.use_matrix_based_operator = false;
    this->param.sparse_matrix_type        = SparseMatrixType::Trilinos;

    // Newton's method with the line search settings of the rigid obstacle application
    this->param.newton_solver_data =
      Newton::SolverData(newton_max_iterations, newton_abs_tol, 1.e-9, 6);
    this->param.adaptive_load_increment = adaptive_load_increment;
    this->param.newton_solver_data.n_nonmonotone_steps = nonmonotone_steps;
    this->param.newton_solver_data.nonmonotone_factor  = nonmonotone_factor;
    this->param.newton_solver_data.max_iter_damping    = 20;
    this->param.newton_solver_data.print_residuals     = log_contact_state;

    // the frictionless penalty contact has a symmetric tangent
    // (Nitsche's method with theta = 0 has a non-symmetric tangent)
    // (the follower pressure has a non-symmetric tangent as well)
    bool const symmetric =
      not(analytic_contact_used() and analytic_contact_method == ContactMethod::Nitsche) and
      not(deformable_contact_used() and deformable_contact_method == ContactMethod::Nitsche) and
      setup != Setup::PressurizedRing;
    this->param.solver_data =
      SolverData(linear_max_iterations, 1.e-14, linear_rel_tol, symmetric ? LinearSolver::CG : LinearSolver::GMRES, 100);
    this->param.preconditioner = preconditioner;
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.smoother_type   = amg_smoother.c_str();
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.smoother_sweeps = amg_smoother_sweeps;

    this->param.multigrid_data.type                          = MultigridType::hMG;
    this->param.multigrid_data.smoother_data.smoother        = MultigridSmoother::Chebyshev;
    this->param.multigrid_data.smoother_data.preconditioner  = PreconditionerSmoother::PointJacobi;
    this->param.multigrid_data.smoother_data.iterations      = smoother_iterations;
    this->param.multigrid_data.smoother_data.smoothing_range = 20;
    this->param.multigrid_data.coarse_problem.solver         = MultigridCoarseGridSolver::AMG;
    this->param.multigrid_data.coarse_problem.solver_data =
      SolverData(1e3, 1.e-14, coarse_relative_tolerance, LinearSolver::Undefined, 100);
    this->param.deformable_contact_on_multigrid_levels = contact_on_multigrid_levels;

    this->param.update_preconditioner                         = true;
    this->param.update_preconditioner_every_time_steps        = 1;
    this->param.update_preconditioner_every_newton_iterations =
      preconditioner_update_newton_iterations;
    this->param.update_preconditioner_once_newton_converged   = true;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    AssertThrow(dim == 2 or setup == Setup::PressurizedRing,
                dealii::ExcMessage("3d: only the setup PressurizedRing (tube)."));

    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim, dim> &                        tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> & periodic_face_pairs,
          unsigned int const                                       global_refinements,
          std::vector<unsigned int> const &                        vector_local_refinements) {
        (void)periodic_face_pairs;
        (void)vector_local_refinements;

        if constexpr(dim == 3)
        {
          // tube: half (or quarter) cross-section extruded along z in [0, TubeLength]
          dealii::Triangulation<2> section;
          if(ring_model == RingModel::Half)
            dealii::GridGenerator::half_hyper_shell(
              section, dealii::Point<2>(), ring_inner_radius, 1.0, 2 * ring_cells);
          else
            dealii::GridGenerator::quarter_hyper_shell(
              section, dealii::Point<2>(), ring_inner_radius, 1.0, ring_cells);
          dealii::GridGenerator::extrude_triangulation(section, axial_cells + 1, tube_length, tria);
          tria.set_all_manifold_ids(0);
          tria.set_manifold(0, dealii::CylindricalManifold<3>(2));

          /*
           * boundary ids: 4 x = 0, 7 y = 0 (Quarter), 9 z = 0 (mid-plane), 10 z = TubeLength
           * (end), 5 / 6 outer surface y > 0 / y < 0, 20 / 21 inner surface (Half / Quarter)
           */
          for(auto cell : tria.cell_iterators())
            for(auto const & f : cell->face_indices())
            {
              if(not cell->at_boundary(f))
                continue;
              dealii::Point<dim> const   c  = cell->face(f)->center();
              dealii::types::boundary_id id = 0;
              if(std::abs(c[2]) < 1e-10)
                id = 9;
              else if(std::abs(c[2] - tube_length) < 1e-10)
                id = 10;
              else if(std::abs(c[0]) < 1e-10)
                id = 4;
              else if(ring_model == RingModel::Quarter and std::abs(c[1]) < 1e-10)
                id = 7;
              else if(std::hypot(c[0], c[1]) > 0.5 * (ring_inner_radius + 1.0))
                id = (c[1] > 0.0) ? 5 : 6;
              else
                id = (ring_model == RingModel::Half) ? 20 : 21;
              cell->face(f)->set_boundary_id(id);
            }
          if(global_refinements > 0)
            tria.refine_global(global_refinements);
          double const delta = ring_imperfection;
          auto const   folds = [this](dealii::Point<dim> const & x) { return fold_map(x); };
          dealii::GridTools::transform(folds, tria);
          dealii::GridTools::transform(
            [delta](dealii::Point<dim> const & x) {
              dealii::Point<dim> y = x;
              y[0] *= (1.0 + delta);
              y[1] *= (1.0 - delta);
              return y;
            },
            tria);
          return;
        }
        else if(setup == Setup::CrushedRing or setup == Setup::PressurizedRing)
        {
          dealii::Point<dim> const center;
          if(ring_model == RingModel::Half)
            dealii::GridGenerator::half_hyper_shell(
              tria, center, ring_inner_radius, 1.0, 2 * ring_cells);
          else
            dealii::GridGenerator::quarter_hyper_shell(
              tria, center, ring_inner_radius, 1.0, ring_cells);
          tria.set_all_manifold_ids(0);
          tria.set_manifold(0, dealii::SphericalManifold<dim>(center));

          /*
           * boundary ids: 4 x = 0 (symmetry u_x = 0), 7 y = 0 (Quarter, symmetry u_y = 0), 5 / 6
           * outer surface y > 0 / y < 0 (upper / lower plate), 20 inner surface (Half,
           * self-contact), 21 inner surface (Quarter, rigid plane y = 0)
           */
          for(auto cell : tria.cell_iterators())
            for(auto const & f : cell->face_indices())
            {
              if(not cell->at_boundary(f))
                continue;
              dealii::Point<dim> const   c  = cell->face(f)->center();
              dealii::types::boundary_id id = 0;
              if(std::abs(c[0]) < 1e-10)
                id = 4;
              else if(ring_model == RingModel::Quarter and std::abs(c[1]) < 1e-10)
                id = 7;
              else if(c.norm() > 0.5 * (ring_inner_radius + 1.0))
                id = (c[1] > 0.0) ? 5 : 6;
              else
                id = (ring_model == RingModel::Half) ? 20 : 21;
              cell->face(f)->set_boundary_id(id);
            }

          if(global_refinements > 0)
            tria.refine_global(global_refinements);

          if(setup == Setup::PressurizedRing)
          {
            // elliptic imperfection (after the refinement, the manifold is not used afterwards
            // since the mapping is linear)
            double const delta = ring_imperfection;
            dealii::GridTools::transform([this](dealii::Point<dim> const & x) { return fold_map(x); },
                                         tria);
            dealii::GridTools::transform(
              [delta](dealii::Point<dim> const & x) {
                return point_xy<dim>(x[0] * (1.0 + delta), x[1] * (1.0 - delta));
              },
              tria);
          }
          return;
        }

        if(setup == Setup::SlottedBlock)
        {
          // lower arm, bridge and upper arm with matching vertices (one body)
          double const               y_0 = 0.5 - 0.5 * slot_width, y_1 = 0.5 + 0.5 * slot_width;
          dealii::Triangulation<dim> lower, bridge, upper;
          dealii::GridGenerator::subdivided_hyper_rectangle(lower,
                                                            {10, 5},
                                                            dealii::Point<dim>(0.0, 0.0),
                                                            dealii::Point<dim>(1.0, y_0));
          dealii::GridGenerator::subdivided_hyper_rectangle(bridge,
                                                            {4, 1},
                                                            dealii::Point<dim>(0.6, y_0),
                                                            dealii::Point<dim>(1.0, y_1));
          dealii::GridGenerator::subdivided_hyper_rectangle(upper,
                                                            {10, 5},
                                                            dealii::Point<dim>(0.0, y_1),
                                                            dealii::Point<dim>(1.0, 1.0));
          dealii::GridGenerator::merge_triangulations({&lower, &bridge, &upper}, tria, 1e-10);

          /*
           * boundary ids: 0 traction free, 1 bottom (clamped), 3 top face (pushed),
           * 20 slot faces (self-contact) or 21 lower / 22 upper slot face (two passes)
           */
          for(auto cell : tria.cell_iterators())
            for(auto const & f : cell->face_indices())
            {
              if(not cell->at_boundary(f))
                continue;
              dealii::Point<dim> const   c  = cell->face(f)->center();
              dealii::types::boundary_id id = 0;
              if(std::abs(c[1]) < 1e-12)
                id = 1;
              else if(std::abs(c[1] - 1.0) < 1e-12)
                id = 3;
              else if(std::abs(c[1] - y_0) < 1e-12 and c[0] < 0.6)
                id = (slot_surfaces == SlotSurfaces::SelfContact) ? 20 : 21;
              else if(std::abs(c[1] - y_1) < 1e-12 and c[0] < 0.6)
                id = (slot_surfaces == SlotSurfaces::SelfContact) ? 20 : 22;
              cell->face(f)->set_boundary_id(id);
            }

          if(global_refinements > 0)
            tria.refine_global(global_refinements);
          return;
        }

        // lower block (8 x 2 cells) and upper block (5 x 2 cells): non-matching meshes
        dealii::Triangulation<dim> lower, upper;
        dealii::GridGenerator::subdivided_hyper_rectangle(lower,
                                                          {8, 2},
                                                          dealii::Point<dim>(0.0, -0.5),
                                                          dealii::Point<dim>(2.0, 0.0));
        dealii::GridGenerator::subdivided_hyper_rectangle(upper,
                                                          {5, 2},
                                                          dealii::Point<dim>(0.5, initial_gap),
                                                          dealii::Point<dim>(1.5,
                                                                             initial_gap + 0.5));
        dealii::GridGenerator::merge_triangulations(lower, upper, tria);

        /*
         * boundary ids:
         *  0: traction free
         *  1: y = -0.5, clamped
         *  2: top face of the upper block, prescribed displacement
         * 10: lower block contact surface (master)
         * 11: upper block contact surface (slave)
         */
        for(auto cell : tria.cell_iterators())
        {
          bool const upper_block = cell->center()[1] > 0.0;
          for(auto const & f : cell->face_indices())
          {
            if(not cell->at_boundary(f))
              continue;
            dealii::Point<dim> const c = cell->face(f)->center();
            if(std::abs(c[1] + 0.5) < 1e-12)
              cell->face(f)->set_boundary_id(1);
            else if(std::abs(c[1] - (initial_gap + 0.5)) < 1e-12)
              cell->face(f)->set_boundary_id(2);
            else if(contact_surfaces == ContactSurfaces::Boundary)
              cell->face(f)->set_boundary_id(upper_block ? 11 : 10);
            else if(not upper_block and std::abs(c[1]) < 1e-12)
              cell->face(f)->set_boundary_id(10);
            else if(upper_block and std::abs(c[1] - initial_gap) < 1e-12)
              cell->face(f)->set_boundary_id(11);
            else
              cell->face(f)->set_boundary_id(0);
          }
        }

        if(global_refinements > 0)
          tria.refine_global(global_refinements);
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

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
    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
                                                                                  pair;
    typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

    auto & bc = *this->boundary_descriptor;

    if(setup == Setup::PressurizedRing)
    {
      dealii::ComponentMask mask_x(dim, false), mask_y(dim, false);
      mask_x.set(0, true);
      mask_y.set(1, true);
      bc.dirichlet_bc.insert(pair(4, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc_initial_acceleration.insert(
        pair(4, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc_component_mask.insert(pair_mask(4, mask_x));

      // 3d tube: mid-plane z = 0 (symmetry u_z = 0), end z = TubeLength (clamped or u_z = 0)
      if(dim == 3)
      {
        dealii::ComponentMask mask_z(dim, false);
        mask_z.set(dim - 1, true);
        bc.dirichlet_bc.insert(pair(9, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.dirichlet_bc_initial_acceleration.insert(
          pair(9, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.dirichlet_bc_component_mask.insert(pair_mask(9, mask_z));
        bc.dirichlet_bc.insert(pair(10, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.dirichlet_bc_initial_acceleration.insert(
          pair(10, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.dirichlet_bc_component_mask.insert(
          pair_mask(10, tube_end == TubeEnd::Clamped ? dealii::ComponentMask(dim, true) : mask_z));
      }

      // outer surface: follower pressure
      for(dealii::types::boundary_id const id : {5, 6})
      {
        if(ring_model == RingModel::Quarter and id == 6)
          continue;
        bc.neumann_bc.insert(pair(id, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.pressure_bc.insert(pair(id, new RampedPressure<dim>(pressure)));
      }

      if(ring_model == RingModel::Half)
      {
        // u_y = 0 at the inner side point (zero by symmetry): suppresses the rigid translation
        if(dim == 2 or tube_end != TubeEnd::Clamped)
          bc.point_constraints.push_back(
            {point_xy<dim>(fold_map(point_xy<dim>(ring_inner_radius, 0.0))[0] * (1.0 + ring_imperfection),
                           0.0),
             mask_y});
        bc.neumann_bc.insert(pair(20, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.deformable_contact_pairs.push_back({20, 20});
      }
      else
      {
        bc.dirichlet_bc.insert(pair(7, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.dirichlet_bc_initial_acceleration.insert(
          pair(7, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.dirichlet_bc_component_mask.insert(pair_mask(7, mask_y));
        bc.contact_bc.insert(pair(21, new HorizontalPlane<dim>()));
      }
      return;
    }

    if(setup == Setup::CrushedRing)
    {
      dealii::ComponentMask mask_x(dim, false), mask_y(dim, false);
      mask_x.set(0, true);
      mask_y.set(1, true);
      bc.dirichlet_bc.insert(pair(4, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc_initial_acceleration.insert(
        pair(4, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc_component_mask.insert(pair_mask(4, mask_x));
      bc.contact_bc.insert(pair(5, new Plate<dim>(1.0, crush)));
      if(ring_model == RingModel::Half)
      {
        bc.contact_bc.insert(pair(6, new Plate<dim>(-1.0, crush)));
        bc.neumann_bc.insert(pair(20, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.deformable_contact_pairs.push_back({20, 20});
      }
      else
      {
        bc.dirichlet_bc.insert(pair(7, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.dirichlet_bc_initial_acceleration.insert(
          pair(7, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.dirichlet_bc_component_mask.insert(pair_mask(7, mask_y));
        bc.contact_bc.insert(pair(21, new HorizontalPlane<dim>()));
      }
      return;
    }

    if(setup == Setup::SlottedBlock)
    {
      bc.neumann_bc.insert(pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc.insert(pair(1, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc_initial_acceleration.insert(
        pair(1, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc_component_mask.insert(pair_mask(1, dealii::ComponentMask(dim, true)));
      bc.dirichlet_bc.insert(pair(3, new PushDisplacement<dim>(push)));
      bc.dirichlet_bc_initial_acceleration.insert(
        pair(3, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc_component_mask.insert(pair_mask(3, dealii::ComponentMask(dim, true)));
      if(slot_surfaces == SlotSurfaces::SelfContact)
      {
        bc.neumann_bc.insert(pair(20, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.deformable_contact_pairs.push_back({20, 20});
      }
      else
      {
        bc.neumann_bc.insert(pair(21, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.neumann_bc.insert(pair(22, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.deformable_contact_pairs.push_back({21, 22});
        bc.deformable_contact_pairs.push_back({22, 21});
      }
      return;
    }

    bc.neumann_bc.insert(pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));

    bc.dirichlet_bc.insert(pair(1, new dealii::Functions::ZeroFunction<dim>(dim)));
    bc.dirichlet_bc_initial_acceleration.insert(
      pair(1, new dealii::Functions::ZeroFunction<dim>(dim)));
    bc.dirichlet_bc_component_mask.insert(pair_mask(1, dealii::ComponentMask(dim, true)));

    bc.dirichlet_bc.insert(
      pair(2, new TopDisplacement<dim>(initial_gap + compression, slide, t_press)));
    bc.dirichlet_bc_initial_acceleration.insert(
      pair(2, new dealii::Functions::ZeroFunction<dim>(dim)));
    bc.dirichlet_bc_component_mask.insert(pair_mask(2, dealii::ComponentMask(dim, true)));

    if(lower_block != LowerBlock::Deformable)
    {
      AssertThrow(contact_surfaces == ContactSurfaces::Faces,
                  dealii::ExcMessage("LowerBlock = Clamped/AnalyticPlane requires "
                                     "ContactSurfaces = Faces."));

      // the top face of the lower block is the rigid plane y = 0
      bc.dirichlet_bc.insert(pair(10, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc_initial_acceleration.insert(
        pair(10, new dealii::Functions::ZeroFunction<dim>(dim)));
      bc.dirichlet_bc_component_mask.insert(pair_mask(10, dealii::ComponentMask(dim, true)));

      if(lower_block == LowerBlock::AnalyticPlane)
      {
        bc.contact_bc.insert(pair(11, new HorizontalPlane<dim>()));
      }
      else
      {
        bc.neumann_bc.insert(pair(11, new dealii::Functions::ZeroFunction<dim>(dim)));
        bc.deformable_contact_pairs.push_back({11, 10});
      }
      return;
    }

    // contact surfaces: traction free plus the contact term
    bc.neumann_bc.insert(pair(10, new dealii::Functions::ZeroFunction<dim>(dim)));
    bc.neumann_bc.insert(pair(11, new dealii::Functions::ZeroFunction<dim>(dim)));
    bc.deformable_contact_pairs.push_back({11, 10});
    if(contact_surfaces == ContactSurfaces::Boundary)
      bc.deformable_contact_pairs.push_back({10, 11});
  }

  void
  set_material_descriptor() final
  {
    typedef std::pair<dealii::types::material_id, std::shared_ptr<MaterialData>> Pair;

    if(material == MaterialType::IncompressibleNeoHookean)
    {
      // neo-Hookean with the same small-strain moduli: mu = E / (2 (1 + nu)),
      // kappa = E / (3 (1 - 2 nu)) (penalty on J = 1 with finite bulk modulus, compressible)
      double const shear_modulus = youngs_modulus / (2.0 * (1.0 + poissons_ratio));
      double const bulk_modulus  = youngs_modulus / (3.0 * (1.0 - 2.0 * poissons_ratio));
      auto data = new IncompressibleNeoHookeanData<dim>(MaterialType::IncompressibleNeoHookean,
                                                        shear_modulus,
                                                        bulk_modulus,
                                                        Type2D::PlaneStrain);
      data->viscous_fraction = viscous_fraction;
      if(active_strain_max > 0.0)
        data->active_strain =
          std::make_shared<GaussianActivation<dim>>(active_strain_max,
                                                    active_width,
                                                    active_layer_radius,
                                                    0.02 * (1.0 - ring_inner_radius));
      if(ogden_alpha != 0.0)
      {
        data->ogden_mu    = {shear_modulus};
        data->ogden_alpha = {ogden_alpha};
      }
      // relaxation time in units of the load factor
      data->relaxation_time = relaxation_time / load_duration;
      this->material_descriptor->insert(Pair(0, data));
      return;
    }

    this->material_descriptor->insert(
      Pair(0,
           new StVenantKirchhoffData<dim>(MaterialType::StVenantKirchhoff,
                                          youngs_modulus,
                                          poissons_ratio,
                                          Type2D::PlaneStrain)));
  }

  void
  set_field_functions() final
  {
    this->field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    this->field_functions->initial_displacement.reset(
      new dealii::Functions::ZeroFunction<dim>(dim));
    this->field_functions->initial_velocity.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<PostProcessor<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;
    pp_data.output_data.time_control_data.is_active  = this->output_parameters.write;
    pp_data.output_data.directory                    = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename                     = this->output_parameters.filename;
    pp_data.output_data.write_displacement_magnitude = true;
    pp_data.output_data.degree                       = this->param.degree;

    pp_data.contact_data.time_control_data.is_active = true;
    pp_data.contact_data.directory                   = this->output_parameters.directory;
    pp_data.contact_data.filename = this->output_parameters.filename + "_contact";

    if(setup == Setup::PressurizedRing)
    {
      // vertices of the reference configuration (with imperfection): inner and outer crown,
      // outer side point
      double const                    delta = ring_imperfection;
      std::vector<dealii::Point<dim>> points = {
        point_xy<dim>(0.0, fold_map(point_xy<dim>(0.0, ring_inner_radius))[1] * (1.0 - delta)),
        point_xy<dim>(0.0, 1.0 - delta),
        point_xy<dim>(1.0 + delta, 0.0)};
      return std::make_shared<RingPostProcessor<dim, Number>>(
        pp_data,
        this->mpi_comm,
        points,
        this->output_parameters.directory + this->output_parameters.filename + "_ring.txt",
        pressure,
        (ring_model == RingModel::Half) ? 20 : 21,
        (ring_model == RingModel::Half) ? 2 : 4);
    }

    std::shared_ptr<PostProcessor<dim, Number>> post(
      new PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return post;
  }

  /*
   * Folded lumen (PressurizedRing): radius r -> r + a R_i cos(n theta) (1 - (r - R_i) / (1 - R_i))
   * (n folds of the inner surface with amplitude a, vanishing at the outer surface r = 1; theta
   * measured from the x-axis, n even for the symmetry of the half ring).
   */
  dealii::Point<dim>
  fold_map(dealii::Point<dim> const & x) const
  {
    if(fold_amplitude == 0.0)
      return x;
    double const r = std::hypot(x[0], x[1]);
    if(r == 0.0)
      return x;
    double const theta = std::atan2(x[1], x[0]);
    double const w     = std::max(0.0, 1.0 - (r - ring_inner_radius) / (1.0 - ring_inner_radius));
    double const r_new = r + fold_amplitude * ring_inner_radius * std::cos(fold_number * theta) * w;
    dealii::Point<dim> y = x;
    y[0]                 = x[0] * r_new / r;
    y[1]                 = x[1] * r_new / r;
    return y;
  }

  // contact with analytic rigid obstacles / between deformable surfaces
  bool
  analytic_contact_used() const
  {
    return setup == Setup::CrushedRing or
           (setup == Setup::PressurizedRing and ring_model == RingModel::Quarter) or
           (setup == Setup::TwoBlocks and lower_block == LowerBlock::AnalyticPlane);
  }

  bool
  deformable_contact_used() const
  {
    if(setup == Setup::CrushedRing or setup == Setup::PressurizedRing)
      return ring_model == RingModel::Half;
    return not(setup == Setup::TwoBlocks and lower_block == LowerBlock::AnalyticPlane);
  }

  Setup        setup             = Setup::TwoBlocks;
  RingModel    ring_model        = RingModel::Half;
  double       ring_inner_radius = 0.8;
  unsigned int ring_cells        = 8;
  double       crush             = 1.0;
  double       pressure          = 0.0;
  double       ring_imperfection = 0.0;
  double       tube_length       = 1.0;
  unsigned int fold_number       = 8;
  double       fold_amplitude    = 0.0;
  unsigned int axial_cells       = 4;
  TubeEnd      tube_end          = TubeEnd::Clamped;
  SlotSurfaces slot_surfaces     = SlotSurfaces::SelfContact;
  double       slot_width        = 0.02;
  double       push              = 0.045;

  ContactSurfaces contact_surfaces = ContactSurfaces::Faces;
  LowerBlock      lower_block      = LowerBlock::Deformable;

  double       initial_gap = 0.05;
  double       compression = 0.02;
  double       slide       = 0.3;
  double const t_press     = 0.5;

  MaterialType material       = MaterialType::StVenantKirchhoff;
  double       youngs_modulus = 1.0;
  double       poissons_ratio = 0.3;
  double       viscous_fraction = 0.0;
  double       ogden_alpha      = 0.0;
  double       active_strain_max = 0.0;
  double       active_width      = 1.0;
  double       active_layer_radius = 0.0;
  double       relaxation_time  = 1.0;
  double       load_duration    = 1.0;

  double                penalty_parameter           = 1000.0;
  double                contact_radius              = 0.05;
  double                skin                        = 0.05;
  double                projection_tolerance        = 0.01;
  ContactSearchStrategy search                      = ContactSearchStrategy::Verlet;
  bool                  verify_search               = false;
  bool                  contact_in_preconditioner   = false;
  bool                  preconditioner_coupling     = true;
  bool                  log_contact_state           = false;
  bool                  smooth_normals              = false;
  bool                  augmented_lagrangian        = false;
  double                uzawa_gap_tolerance         = 1.e-6;
  ContactMethod         deformable_contact_method   = ContactMethod::Penalty;
  unsigned int          smoother_iterations         = 5;
  bool                  contact_on_multigrid_levels = true;
  double                coarse_relative_tolerance   = 1.e-3;
  ContactMethod         analytic_contact_method     = ContactMethod::Penalty;
  double                nitsche_parameter           = 10.0;
  double                nonmonotone_factor          = 2.0;
  unsigned int          nonmonotone_steps           = 3;

  double load_increment              = 0.05;
  bool   postprocess_every_load_step = false;
  bool   contact_facets              = false;
  bool   adaptive_load_increment     = false;
  unsigned int newton_max_iterations = 50;
  double newton_abs_tol              = 1.e-8;
  double linear_rel_tol              = 1.e-6;
  unsigned int linear_max_iterations = 10000;
  unsigned int preconditioner_update_newton_iterations = 1;

  Preconditioner preconditioner       = Preconditioner::AMG;
  std::string    amg_smoother         = "ILU";
  unsigned int   amg_smoother_sweeps  = 1;
};

} // namespace Structure

} // namespace ExaDG

#include <exadg/structure/user_interface/implement_get_application.h>

#endif
