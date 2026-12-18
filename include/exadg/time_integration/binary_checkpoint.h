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
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef EXADG_TIME_INTEGRATION_BINARY_CHECKPOINT_H_
#define EXADG_TIME_INTEGRATION_BINARY_CHECKPOINT_H_

// C/C++
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>

namespace ExaDG
{
/**
 * Checkpoint of the complete state of a simulation in raw binary form, one file per MPI process.
 *
 * In contrast to the restart functionality of the time integrators (which serializes the
 * triangulation and allows changes of the discretization and of the number of processes), a
 * checkpoint stores the locally owned entries of the vectors as they are. It is therefore only
 * valid for the same discretization, the same parameters of the spatial discretization and the
 * same number of MPI processes, but it stores any state (e.g. the deformed grid of an ALE
 * formulation or the history of an iterative coupling scheme) and the continuation is identical
 * to the uninterrupted simulation up to the tolerances of the solvers.
 *
 * The same function is used for writing and reading (process(), vector(), ...), so that the
 * sequence of the data is identical by construction. Every item is stored with its size, which is
 * checked when reading.
 */
class BinaryCheckpoint
{
public:
  BinaryCheckpoint(std::string const & filename, MPI_Comm const & comm, bool const write)
    : writing(write)
  {
    unsigned int const rank = dealii::Utilities::MPI::this_mpi_process(comm);
    file_name               = filename + "." + std::to_string(rank);
    if(writing)
      stream.open(file_name, std::ios::binary | std::ios::out | std::ios::trunc);
    else
      stream.open(file_name, std::ios::binary | std::ios::in);
    AssertThrow(stream.good(),
                dealii::ExcMessage("Checkpoint: cannot open the file " + file_name + "."));

    std::uint64_t magic     = 0x45786144474350ull; // "ExaDGCP"
    std::uint64_t n_ranks   = dealii::Utilities::MPI::n_mpi_processes(comm);
    std::uint64_t magic_ref = magic, n_ranks_ref = n_ranks;
    raw(&magic, sizeof(magic));
    raw(&n_ranks, sizeof(n_ranks));
    AssertThrow(magic == magic_ref,
                dealii::ExcMessage("Checkpoint: " + file_name + " is not a checkpoint file."));
    AssertThrow(n_ranks == n_ranks_ref,
                dealii::ExcMessage("Checkpoint: written with " + std::to_string(n_ranks) +
                                   " MPI processes, a checkpoint requires the same number."));
  }

  bool
  is_writing() const
  {
    return writing;
  }

  bool
  is_reading() const
  {
    return not writing;
  }

  /**
   * Scalars and other trivially copyable data (identical on all processes or process-local).
   */
  template<typename T>
  void
  scalar(T & value, std::string const & name)
  {
    static_assert(std::is_trivially_copyable<T>::value, "Only trivially copyable data.");
    item(&value, sizeof(T), name);
  }

  template<typename T>
  void
  scalars(std::vector<T> & values, std::string const & name)
  {
    static_assert(std::is_trivially_copyable<T>::value, "Only trivially copyable data.");
    std::uint64_t n = values.size();
    item(&n, sizeof(n), name + " (size)");
    if(is_reading())
      values.resize(n);
    item(values.data(), n * sizeof(T), name);
  }

  /**
   * Locally owned entries of a distributed vector. The vector has to be initialized with the
   * partitioning of the simulation that wrote the checkpoint. The ghost values are updated if the
   * vector had ghost values when it was written.
   */
  template<typename Number>
  void
  vector(dealii::LinearAlgebra::distributed::Vector<Number> & v, std::string const & name)
  {
    std::uint8_t ghosted = v.has_ghost_elements() ? 1 : 0;
    item(&ghosted, sizeof(ghosted), name + " (ghost state)");
    if(is_reading())
      v.zero_out_ghost_values();
    item(v.begin(), v.locally_owned_size() * sizeof(Number), name);
    if(is_reading() and ghosted)
      v.update_ghost_values();
  }

  /**
   * A vector that is allocated on first use only (e.g. the last iterate of a solver used as
   * initial guess): if it was allocated when writing, it is allocated like the template vector
   * when reading, if necessary.
   */
  template<typename VectorType>
  void
  vector(VectorType & v, std::string const & name, VectorType const & like)
  {
    std::uint8_t allocated = v.size() > 0 ? 1 : 0;
    raw(&allocated, sizeof(allocated));
    if(not allocated)
      return;
    if(is_reading() and v.size() == 0)
      v.reinit(like);
    vector(v, name);
  }

  template<typename Number>
  void
  vector(dealii::LinearAlgebra::distributed::BlockVector<Number> & v, std::string const & name)
  {
    std::uint64_t n_blocks = v.n_blocks();
    item(&n_blocks, sizeof(n_blocks), name + " (blocks)");
    for(unsigned int b = 0; b < v.n_blocks(); ++b)
      vector(v.block(b), name + " (block " + std::to_string(b) + ")");
  }

  /**
   * A list of vectors. When reading a list of a different length, the list is resized and the
   * entries are initialized like the template vector.
   */
  template<typename VectorType, typename Container>
  void
  vectors(Container & list, VectorType const & like, std::string const & name)
  {
    std::uint64_t n = list.size();
    item(&n, sizeof(n), name + " (size)");
    // existing entries keep their initialization, new ones are initialized like the template
    if(is_reading() and list.size() != n)
    {
      list.clear();
      list.resize(n, like);
    }
    unsigned int i = 0;
    for(auto & v : list)
      vector(v, name + " [" + std::to_string(i++) + "]");
  }

private:
  void
  raw(void * data, std::size_t const size)
  {
    if(size == 0)
      return;
    if(writing)
      stream.write(reinterpret_cast<char const *>(data), size);
    else
      stream.read(reinterpret_cast<char *>(data), size);
    AssertThrow(stream.good(), dealii::ExcMessage("Checkpoint: I/O error in " + file_name + "."));
  }

  // every item is preceded by its size in bytes, which has to match when reading
  void
  item(void * data, std::size_t const size, std::string const & name)
  {
    std::uint64_t stored = size;
    raw(&stored, sizeof(stored));
    AssertThrow(stored == size,
                dealii::ExcMessage("Checkpoint: size of '" + name + "' in " + file_name + " is " +
                                   std::to_string(stored) + " bytes, expected " +
                                   std::to_string(size) +
                                   " (same discretization, parameters and number of MPI processes "
                                   "required)."));
    raw(data, size);
  }

  bool const   writing;
  std::string  file_name;
  std::fstream stream;
};

} // namespace ExaDG

#endif /* EXADG_TIME_INTEGRATION_BINARY_CHECKPOINT_H_ */
