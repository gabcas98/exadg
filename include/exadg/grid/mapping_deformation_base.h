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

#ifndef EXADG_GRID_MAPPING_DEFORMATION_BASE_H_
#define EXADG_GRID_MAPPING_DEFORMATION_BASE_H_

// deal.II
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/time_integration/binary_checkpoint.h>
#include <exadg/utilities/numbers.h>

namespace ExaDG
{
/**
 * Base class to describe grid deformations, where the grid coordinates described by a reference
 * mapping are superimposed by a displacement DoF vector.
 *
 * A typical use case of this class are Arbitrary Lagrangian-Eulerian type problems with moving
 * domains / grids, where the displacement vector describes the time-dependent deformation of the
 * grid. However, this class may also be used for stationary problems, e.g. to apply high-order
 * curved boundaries on top of low-order approximation of a certain geometry.
 *
 * TODO: extend this class to simplicial elements.
 */
template<int dim, typename Number>
class DeformedMappingBase : public MappingDoFVector<dim, Number>
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  /**
   * Constructor.
   *
   * The constructor assumes a vanishing displacement field, i.e. after construction
   * the reference configuration described by @p mapping_undeformed describes the
   * absolute coordinates of the grid.
   */
  DeformedMappingBase(std::shared_ptr<dealii::Mapping<dim> const> mapping_undeformed,
                      unsigned int const                          mapping_degree_deformed,
                      dealii::Triangulation<dim> const &          triangulation)
    : MappingDoFVector<dim, Number>(mapping_degree_deformed), mapping_undeformed(mapping_undeformed)
  {
    // Make sure that dealii::MappingQCache is initialized correctly. We use an empty
    // dof-vector so that no displacements are added to the reference configuration
    // described by mapping_undeformed.
    dealii::DoFHandler<dim> dof_handler(triangulation);
    VectorType              displacement_vector;
    this->initialize_mapping_from_dof_vector(mapping_undeformed, displacement_vector, dof_handler);
  }

  /**
   * Desctructor.
   */
  virtual ~DeformedMappingBase()
  {
  }

  /**
   * Updates the mapping, i.e., moves the grid.
   *
   * TODO: The parameters print_solver_info and time_step_number are only relevant for PDE-type grid
   * deformation problems. Hence this function with these particular arguments should not appear in
   * this base class.
   */
  virtual void
  update(double const time, bool const print_solver_info, types::time_step time_step_number) = 0;

  /**
   * Print the number of iterations for PDE-type grid deformation problems.
   *
   * TODO: this function is only relevant for PDE-type grid deformation problems, and should
   * therefore not appear in this base class.
   */
  virtual void
  print_iterations() const
  {
    AssertThrow(false, dealii::ExcMessage("Has to be overwritten by derived classes."));
  }

  /**
   * Displacement dof vector of the grid deformation and the dealii::DoFHandler it belongs to
   * (shape derivatives: the grid is moved by a given displacement without solving the
   * grid-deformation problem).
   */
  virtual VectorType const &
  get_displacement() const
  {
    AssertThrow(false, dealii::ExcMessage("Has to be overwritten by derived classes."));
    return dummy;
  }

  virtual dealii::DoFHandler<dim> const &
  get_displacement_dof_handler() const
  {
    AssertThrow(false, dealii::ExcMessage("Has to be overwritten by derived classes."));
    return *static_cast<dealii::DoFHandler<dim> const *>(nullptr);
  }

  /**
   * Checkpoint of the grid deformation (see BinaryCheckpoint): the displacement of the
   * grid-deformation problem is written, or read and the grid is moved to it.
   */
  void
  checkpoint(BinaryCheckpoint & archive)
  {
    // get_displacement() returns the (non-const) member of the derived class that update()
    // continues from
    VectorType & displacement = const_cast<VectorType &>(get_displacement());
    archive.vector(displacement, "grid displacement");
    if(archive.is_reading())
      this->initialize_mapping_from_dof_vector(mapping_undeformed,
                                               displacement,
                                               get_displacement_dof_handler());
  }

  /**
   * Moves the grid by the given displacement (no solve). The displacement of the
   * grid-deformation problem itself is not changed, so that update() continues from it.
   */
  void
  set_grid_displacement(VectorType const & displacement)
  {
    this->initialize_mapping_from_dof_vector(mapping_undeformed,
                                             displacement,
                                             get_displacement_dof_handler());
  }

  /**
   * Grid coordinates (in the space of dof_handler, see fill_grid_coordinates_vector()) of the grid
   * with the given displacement, without changing this mapping. Affine in the displacement.
   */
  void
  fill_grid_coordinates_of_displacement(VectorType &                    grid_coordinates,
                                        VectorType const &              displacement,
                                        dealii::DoFHandler<dim> const & dof_handler) const
  {
    MappingDoFVector<dim, Number> mapping(this->get_mapping_q_cache()->get_degree());
    mapping.initialize_mapping_from_dof_vector(mapping_undeformed,
                                               displacement,
                                               get_displacement_dof_handler());
    mapping.fill_grid_coordinates_vector(grid_coordinates, dof_handler);
  }

  /**
   * Linear grid-deformation problems (shape derivatives): right-hand side with the current
   * boundary data, and the solution of the linear system for a given right-hand side. The grid is
   * not changed.
   */
  virtual void
  compute_linear_rhs(VectorType & rhs, double const time) const
  {
    (void)rhs;
    (void)time;
    AssertThrow(false, dealii::ExcMessage("Has to be overwritten by derived classes."));
  }

  virtual void
  solve_linear_system(VectorType & solution, VectorType const & rhs, double const time) const
  {
    (void)solution;
    (void)rhs;
    (void)time;
    AssertThrow(false, dealii::ExcMessage("Has to be overwritten by derived classes."));
  }

  /**
   * Transpose of the linear map from the DirichletCached boundary data to the solution of the
   * linear grid-deformation problem: the container of the boundary data is overwritten by the dual
   * of the data for the dual solution x_bar.
   */
  virtual void
  solve_linear_system_transpose(VectorType const & x_bar, double const time) const
  {
    (void)x_bar;
    (void)time;
    AssertThrow(false, dealii::ExcMessage("Has to be overwritten by derived classes."));
  }

protected:
  /**
   * mapping describing undeformed reference state
   */
  std::shared_ptr<dealii::Mapping<dim> const> mapping_undeformed;

private:
  VectorType dummy;
};

} // namespace ExaDG

#endif /* EXADG_GRID_MAPPING_DEFORMATION_BASE_H_ */
