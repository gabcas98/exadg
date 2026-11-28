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

#ifndef EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_DEFORMABLE_CONTACT_FACETS_H_
#define EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_DEFORMABLE_CONTACT_FACETS_H_

#include <exadg/structure/spatial_discretization/operators/deformable_contact.h>

namespace ExaDG
{
namespace Structure
{
/*
 * Frictionless contact between deformable surfaces (two bodies or self-contact) in 2d and 3d,
 * facet formulation: the master surface consists of the faces of the FE_Q(1) mesh in the
 * deformed configuration (straight segments in 2d, bilinear quadrilaterals in 3d), the slave
 * entities are the Gauss points of the slave faces (Gauss-point-to-surface, one pass).
 *
 * For a slave point x_s with the outward normal n_s of its face, a master face F_m is admissible
 * if (i) it is not the face of x_s, (ii) the closest point x_m = x(xi) of the (extended) face
 * parametrization has local coordinates in [-tau, 1 + tau]^(dim-1), (iii) n_s . n_m < 0 with the
 * outward normal n_m of F_m at xi, (iv) |g| <= r_c with g = n_m . (x_s - x_m). The admissible face
 * with the smallest |g| is selected (ties: smallest face index), the point is active if the
 * pressure argument A = lambda_bar + epsilon (shift - g) is positive (penalty: lambda_bar = 0;
 * augmented Lagrangian: multiplier estimate per point) and lambda = [A]_+.
 *
 * Residual R = - w lambda dg/du, tangent J = w epsilon (dg/du) (x) (dg/du) - w lambda d^2g/du^2
 * (the second term is omitted with penalty_part_only). The gap is evaluated by closest-point
 * Newton iterations in double precision, followed by two Newton steps in forward second-order
 * automatic differentiation (Taylor2) with respect to the slave point and the master vertices,
 * which gives the exact gradient and Hessian of g; the derivatives with respect to the slave face
 * vertices follow from x_s = sum_b M_b(eta_s) y_b.
 *
 * Search: exhaustive or a Verlet list (candidate master faces per slave face within
 * R_m = r_c + delta + tau (d_m + delta), d_m the diameter of the master face, built with a uniform
 * bin grid and valid as long as 2 D_max <= delta, see DeformableContact), optionally verified by
 * the exhaustive search. Parallel runs as in DeformableContact (replicated contact surface,
 * ghosted vectors for the contact DoFs, matrix entries of remote rows sent to the owners).
 *
 * Not available: Nitsche's method, smoothed normals.
 */
template<int dim, typename Number>
class DeformableContactFacets : public DeformableContactBase<dim, Number>
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  static constexpr unsigned int n_face_vertices = dealii::GeometryInfo<dim>::vertices_per_face;
  // variables of the gap: slave point and the vertices of the master face
  static constexpr unsigned int n_gap_variables = dim + n_face_vertices * dim;
  // local vertices of a contact point: vertices of the slave face and of the master face
  static constexpr unsigned int n_local_max = 2 * n_face_vertices;

  void
  setup(dealii::DoFHandler<dim> const &                      dof_handler,
        std::vector<dealii::types::global_dof_index> const & constrained_dofs,
        DeformableContactData const &                        data) final;

  void
  evaluate_residual_add(VectorType & dst, VectorType const & u) const final;

  void
  set_linearization(VectorType const & u) const final;

  void
  apply_jacobian_add(VectorType & dst, VectorType const & v) const final;

  void
  add_diagonal(VectorType & diagonal) const final;

  bool
  pattern_contains_couplings() const final;

  void
  add_couplings_to_pattern(dealii::DynamicSparsityPattern & dsp) const final;

#ifdef DEAL_II_WITH_TRILINOS
  void
  add_to_matrix(dealii::TrilinosWrappers::SparseMatrix & matrix) const final;
#endif

  DeformableContactQuantities<dim>
  compute_quantities(VectorType const & u) const final;

  bool
  update_multipliers(VectorType const & u, double & max_penetration) const final;

  std::vector<double> const &
  get_multipliers() const final;

  void
  set_multipliers(std::vector<double> const & values) const final;

  void
  set_activation_shift(double const shift) const final;

  DeformableContactData const &
  get_data() const final;

  void
  print_statistics(dealii::ConditionalOStream const & pcout) const final;

  // number of local slave points (tests)
  unsigned int
  n_slave_points() const;

private:
  struct Vertex
  {
    dealii::Point<dim>                               X;
    std::array<dealii::types::global_dof_index, dim> dof;
    std::array<bool, dim>                            constrained;
  };

  // face with the vertices in the order of deal.II (lexicographic); outward normal
  // n = orientation * normalized(x_xi) rotated (2d) or orientation * normalized(x_xi x x_eta) (3d)
  struct Face
  {
    dealii::types::boundary_id                  boundary_id;
    std::array<unsigned int, n_face_vertices>   vertex;
    double                                      orientation;
  };

  struct SlavePoint
  {
    unsigned int                  face;
    unsigned int                  pair;
    std::array<double, dim - 1>   eta;
    double                        weight;
  };

  struct Projection
  {
    unsigned int                master = dealii::numbers::invalid_unsigned_int;
    std::array<double, dim - 1> xi{};
    double                      gap = std::numeric_limits<double>::max();
    dealii::Tensor<1, dim>      normal;

    bool
    found() const
    {
      return master != dealii::numbers::invalid_unsigned_int;
    }
  };

  // linearization of an active point: local vertices, gradient and Hessian of the gap with
  // respect to their coordinates, and whether a local vertex belongs to the slave and/or master
  // face (preconditioner without coupling)
  struct PointLinearization
  {
    unsigned int                                         n = 0;
    std::array<unsigned int, n_local_max>                vertex;
    std::array<bool, n_local_max>                        slave_role, master_role;
    std::array<double, n_local_max * dim>                gradient;
    std::array<double, n_local_max * dim * n_local_max * dim> hessian;
    double                                               lambda = 0.0;
  };

  typedef std::vector<dealii::Point<dim>> Positions;

  VectorType const &
  import(VectorType const & u, VectorType & buffer) const;

  VectorType &
  begin_write(VectorType & dst) const;

  void
  end_write(VectorType & dst) const;

  void
  compute_positions(VectorType const & u, Positions & x) const;

  // position, tangent vectors and normal of a face at the local coordinates xi
  void
  face_geometry(Positions const &                   x,
                unsigned int const                  face,
                std::array<double, dim - 1> const & xi,
                dealii::Point<dim> &                position,
                dealii::Tensor<1, dim> &            normal) const;

  dealii::Point<dim>
  slave_position(Positions const & x, unsigned int const point) const;

  // closest point projection of x_s onto the master face and admissibility test (ii) - (iv)
  bool
  project(dealii::Point<dim> const &     x_s,
          dealii::Tensor<1, dim> const & n_s,
          Positions const &              x,
          unsigned int const             master,
          Projection &                   result) const;

  Projection
  query(Positions const & x, unsigned int const point, bool const exhaustive) const;

  void
  search_all(Positions const & x, std::vector<Projection> & result) const;

  double
  max_displacement_since_build(Positions const & x) const;

  void
  build_list(Positions const & x) const;

  double
  pressure_argument(unsigned int const point, double const gap) const;

  // gap and its gradient (and Hessian) with respect to the local vertices of the point
  void
  linearize_point(Positions const &    x,
                  unsigned int const   point,
                  Projection const &   projection,
                  bool const           hessian,
                  PointLinearization & lin) const;

  // writes value[0 .. dim) into the unconstrained components of a vertex
  void
  add(VectorType & dst, unsigned int const vertex, double const * value) const;

  bool
  fully_constrained(unsigned int const vertex) const;

  DeformableContactData data;

  MPI_Comm                                                   mpi_comm = MPI_COMM_SELF;
  unsigned int                                               n_ranks  = 1;
  unsigned int                                               rank     = 0;
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;
  std::vector<dealii::types::global_dof_index>               owned_contact_dofs;
  std::map<dealii::types::global_dof_index, unsigned int>    dof_owner;
  mutable VectorType                                         u_ghosted, v_ghosted, dst_ghosted;

  std::vector<Vertex>                     vertices;
  std::vector<Face>                       faces;
  std::vector<SlavePoint>                 slave_points;
  // local slave faces and their first slave point
  std::vector<unsigned int>               slave_faces, slave_face_first_point;
  // master faces of each pair
  std::vector<std::vector<unsigned int>>  pair_master_faces;

  // Verlet list (CSR per local slave face)
  mutable std::vector<unsigned int> candidate_offsets, candidates;
  mutable Positions                 build_positions;
  mutable bool                      list_built = false;

  // linearization state
  mutable bool                            linearized = false;
  mutable bool                            any_active = false;
  mutable std::vector<PointLinearization> lin_points;
  mutable std::vector<unsigned int>       lin_active_points;

  mutable std::vector<double> multipliers;
  mutable double              activation_shift = 0.0;

  mutable std::set<std::pair<unsigned int, unsigned int>> pattern_couplings;

  mutable DeformableContactStatistics stats;
};

/*
 * DeformableContactFacets in 3d or if data.facets, DeformableContact otherwise.
 */
template<int dim, typename Number>
std::shared_ptr<DeformableContactBase<dim, Number>>
create_deformable_contact(DeformableContactData const & data);

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_DEFORMABLE_CONTACT_FACETS_H_ */
