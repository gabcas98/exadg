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

// ExaDG
#include <exadg/fluid_structure_interaction/driver.h>
#include <exadg/fluid_structure_interaction/user_interface/declare_get_application.h>
#include <exadg/utilities/general_parameters.h>

/*
 * Restart of the optimal-control FSI coupling: a reference run writes a checkpoint of the complete
 * state (fluid, structure, ALE, coupling) in the middle of the time interval and continues to the
 * end time; a second run reads the checkpoint and computes the remaining time steps. The time
 * steps after the checkpoint coincide in both runs.
 */

namespace ExaDG
{
template<int dim, typename Number>
void
run(std::string const & input_file, MPI_Comm const & mpi_comm, bool const is_test)
{
  std::shared_ptr<FSI::ApplicationBase<dim, Number>> application =
    FSI::get_application<dim, Number>(input_file, mpi_comm);

  std::shared_ptr<FSI::Driver<dim, Number>> driver =
    std::make_shared<FSI::Driver<dim, Number>>(input_file, mpi_comm, application, is_test);

  driver->setup();

  driver->solve();
}
} // namespace ExaDG

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    MPI_Comm mpi_comm(MPI_COMM_WORLD);

    std::string const json_folder =
      "../../../../../tests/restart/json_files_fluid_structure_interaction/";

    // the checkpoint requires the same number of MPI processes in both runs
    for(std::string const file : {"input_reference.json", "input_restart.json"})
    {
      std::string const input_file = json_folder + file;

      ExaDG::GeneralParameters general(input_file);
      AssertThrow(general.is_test and general.dim == 2 and general.precision == "double",
                  dealii::ExcMessage("Invalid parameter combination for this test."));

      if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
        std::cout << "\n\n\n--> input file : " << file << "\n";

      ExaDG::run<2, double>(input_file, mpi_comm, general.is_test);

      MPI_Barrier(mpi_comm);
    }
  }
  catch(std::exception & exc)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }
  catch(...)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }

  return 0;
}

// application
#include "../applications/fluid_structure_interaction/cylinder_with_flag/application.h"
