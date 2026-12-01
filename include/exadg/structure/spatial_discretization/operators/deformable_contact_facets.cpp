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

// C/C++
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <type_traits>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

// ExaDG
#include <exadg/structure/spatial_discretization/operators/deformable_contact_facets.h>

namespace ExaDG
{
namespace Structure
{
namespace
{
class ScopedTime
{
public:
  ScopedTime(double & accumulator)
    : accumulator(accumulator), start(std::chrono::steady_clock::now())
  {
  }

  ~ScopedTime()
  {
    accumulator += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

private:
  double &                                           accumulator;
  std::chrono::time_point<std::chrono::steady_clock> start;
};

/*
 * Forward automatic differentiation of second order in all N directions in one pass: value,
 * gradient and the upper triangle of the Hessian (packed row by row, h[k] for i <= j).
 */
template<int N>
struct Taylor2
{
  static constexpr int  M = N * (N + 1) / 2;
  double                v = 0.0;
  std::array<double, N> g{};
  std::array<double, M> h{};

  Taylor2() = default;
  Taylor2(double const value) : v(value)
  {
  }
};

template<int N>
inline Taylor2<N>
operator+(Taylor2<N> const & a, Taylor2<N> const & b)
{
  Taylor2<N> r(a.v + b.v);
  for(int i = 0; i < N; ++i)
    r.g[i] = a.g[i] + b.g[i];
  for(int k = 0; k < Taylor2<N>::M; ++k)
    r.h[k] = a.h[k] + b.h[k];
  return r;
}

template<int N>
inline Taylor2<N>
operator-(Taylor2<N> const & a, Taylor2<N> const & b)
{
  Taylor2<N> r(a.v - b.v);
  for(int i = 0; i < N; ++i)
    r.g[i] = a.g[i] - b.g[i];
  for(int k = 0; k < Taylor2<N>::M; ++k)
    r.h[k] = a.h[k] - b.h[k];
  return r;
}

template<int N>
inline Taylor2<N>
operator-(Taylor2<N> const & a)
{
  Taylor2<N> r(-a.v);
  for(int i = 0; i < N; ++i)
    r.g[i] = -a.g[i];
  for(int k = 0; k < Taylor2<N>::M; ++k)
    r.h[k] = -a.h[k];
  return r;
}

template<int N>
inline Taylor2<N>
operator*(Taylor2<N> const & a, Taylor2<N> const & b)
{
  Taylor2<N> r(a.v * b.v);
  for(int i = 0; i < N; ++i)
    r.g[i] = a.g[i] * b.v + a.v * b.g[i];
  int k = 0;
  for(int i = 0; i < N; ++i)
    for(int j = i; j < N; ++j, ++k)
      r.h[k] = a.h[k] * b.v + a.v * b.h[k] + a.g[i] * b.g[j] + a.g[j] * b.g[i];
  return r;
}

// f(a) with f'(a.v) = d1, f''(a.v) = d2
template<int N>
inline Taylor2<N>
chain(Taylor2<N> const & a, double const f, double const d1, double const d2)
{
  Taylor2<N> r(f);
  for(int i = 0; i < N; ++i)
    r.g[i] = d1 * a.g[i];
  int k = 0;
  for(int i = 0; i < N; ++i)
    for(int j = i; j < N; ++j, ++k)
      r.h[k] = d1 * a.h[k] + d2 * a.g[i] * a.g[j];
  return r;
}

template<int N>
inline Taylor2<N>
operator/(Taylor2<N> const & a, Taylor2<N> const & b)
{
  double const inv = 1.0 / b.v;
  return a * chain(b, inv, -inv * inv, 2.0 * inv * inv * inv);
}

template<int N>
inline Taylor2<N>
sqrt(Taylor2<N> const & a)
{
  double const r = std::sqrt(a.v);
  return chain(a, r, 0.5 / r, -0.25 / (r * a.v));
}

template<int N>
inline double
value(Taylor2<N> const & a)
{
  return a.v;
}

inline double
value(double const a)
{
  return a;
}

// mixed operations with double
template<int N>
inline Taylor2<N>
operator*(double const a, Taylor2<N> const & b)
{
  Taylor2<N> r(a * b.v);
  for(int i = 0; i < N; ++i)
    r.g[i] = a * b.g[i];
  for(int k = 0; k < Taylor2<N>::M; ++k)
    r.h[k] = a * b.h[k];
  return r;
}

template<int N>
inline Taylor2<N>
operator*(Taylor2<N> const & a, double const b)
{
  return b * a;
}

template<int N>
inline Taylor2<N>
operator+(Taylor2<N> const & a, double const b)
{
  Taylor2<N> r = a;
  r.v += b;
  return r;
}

template<int N>
inline Taylor2<N>
operator+(double const a, Taylor2<N> const & b)
{
  return b + a;
}

template<int N>
inline Taylor2<N>
operator-(Taylor2<N> const & a, double const b)
{
  return a + (-b);
}

template<int N>
inline Taylor2<N>
operator-(double const a, Taylor2<N> const & b)
{
  return (-b) + a;
}

template<int N>
inline Taylor2<N>
operator/(Taylor2<N> const & a, double const b)
{
  return (1.0 / b) * a;
}

template<int N>
inline Taylor2<N>
operator/(double const a, Taylor2<N> const & b)
{
  return Taylor2<N>(a) / b;
}

// ---------------------------------------------------------------------------------------------
// face geometry (straight segment in 2d, bilinear quadrilateral in 3d) for a number type T
// ---------------------------------------------------------------------------------------------
template<int dim, typename T>
using Vec = std::array<T, dim>;

template<int dim, typename T>
inline T
dot(Vec<dim, T> const & a, Vec<dim, T> const & b)
{
  T r = a[0] * b[0];
  for(int d = 1; d < dim; ++d)
    r = r + a[d] * b[d];
  return r;
}

// position x(xi), derivatives x_i = dx/dxi_i and the mixed derivative x_01 (3d)
template<int dim, typename T, typename S>
inline void
face_map(std::array<Vec<dim, T>, dealii::GeometryInfo<dim>::vertices_per_face> const & y,
         std::array<S, dim - 1> const &                                                xi,
         Vec<dim, T> &                                                                 x,
         std::array<Vec<dim, T>, dim - 1> &                                            dx,
         Vec<dim, T> &                                                                 dxx)
{
  if constexpr(dim == 2)
  {
    for(int d = 0; d < dim; ++d)
    {
      dx[0][d] = y[1][d] - y[0][d];
      x[d]     = y[0][d] + xi[0] * dx[0][d];
      dxx[d]   = T(0.0);
    }
  }
  else
  {
    S const a = xi[0], b = xi[1];
    for(int d = 0; d < dim; ++d)
    {
      x[d] = (1.0 - a) * (1.0 - b) * y[0][d] + a * (1.0 - b) * y[1][d] + (1.0 - a) * b * y[2][d] +
             a * b * y[3][d];
      dx[0][d] = (1.0 - b) * (y[1][d] - y[0][d]) + b * (y[3][d] - y[2][d]);
      dx[1][d] = (1.0 - a) * (y[2][d] - y[0][d]) + a * (y[3][d] - y[1][d]);
      dxx[d]   = y[0][d] - y[1][d] - y[2][d] + y[3][d];
    }
  }
}

// unnormalized normal (x_xi rotated in 2d, x_xi x x_eta in 3d)
template<int dim, typename T>
inline Vec<dim, T>
face_normal_vector(std::array<Vec<dim, T>, dim - 1> const & dx)
{
  Vec<dim, T> n;
  if constexpr(dim == 2)
  {
    n[0] = dx[0][1];
    n[1] = -dx[0][0];
  }
  else
  {
    n[0] = dx[0][1] * dx[1][2] - dx[0][2] * dx[1][1];
    n[1] = dx[0][2] * dx[1][0] - dx[0][0] * dx[1][2];
    n[2] = dx[0][0] * dx[1][1] - dx[0][1] * dx[1][0];
  }
  return n;
}

// one Newton step of the closest point projection of x_s onto the face (minimum of
// |x(xi) - x_s|^2 / 2); returns false if the Hessian is singular
template<int dim, typename T>
inline bool
newton_step(std::array<Vec<dim, T>, dealii::GeometryInfo<dim>::vertices_per_face> const & y,
            Vec<dim, T> const &                                                           x_s,
            std::array<T, dim - 1> &                                                      xi)
{
  Vec<dim, T>                      x, dxx;
  std::array<Vec<dim, T>, dim - 1> dx;
  face_map<dim, T, T>(y, xi, x, dx, dxx);
  Vec<dim, T> r;
  for(int d = 0; d < dim; ++d)
    r[d] = x[d] - x_s[d];
  if constexpr(dim == 2)
  {
    T const H = dot<dim, T>(dx[0], dx[0]);
    if(value(H) <= 0.0)
      return false;
    xi[0] = xi[0] - dot<dim, T>(r, dx[0]) / H;
  }
  else
  {
    T const g0 = dot<dim, T>(r, dx[0]), g1 = dot<dim, T>(r, dx[1]);
    T const H00 = dot<dim, T>(dx[0], dx[0]), H11 = dot<dim, T>(dx[1], dx[1]);
    T const H01 = dot<dim, T>(dx[0], dx[1]) + dot<dim, T>(r, dxx);
    T const det = H00 * H11 - H01 * H01;
    if(value(det) <= 1e-300 * (1.0 + value(H00) * value(H11)))
      return false;
    T const d0 = (H11 * g0 - H01 * g1) / det;
    T const d1 = (H00 * g1 - H01 * g0) / det;
    xi[0]      = xi[0] - d0;
    xi[1]      = xi[1] - d1;
  }
  return true;
}

} // namespace

// ---------------------------------------------------------------------------------------------

template<int dim, typename Number>
std::shared_ptr<DeformableContactBase<dim, Number>>
create_deformable_contact(DeformableContactData const & data)
{
  if(dim == 3 or data.facets)
    return std::make_shared<DeformableContactFacets<dim, Number>>();
  return std::make_shared<DeformableContact<dim, Number>>();
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::setup(
  dealii::DoFHandler<dim> const &                      dof_handler,
  std::vector<dealii::types::global_dof_index> const & constrained_dofs,
  DeformableContactData const &                        data_in)
{
  data = data_in;

  AssertThrow(not data.nitsche and not data.smooth_normals,
              dealii::ExcMessage("Deformable contact (facets): Nitsche's method and smoothed "
                                 "normals are not available."));
  AssertThrow(not dof_handler.get_triangulation().has_hanging_nodes(),
              dealii::ExcMessage("Hanging nodes are not supported by the deformable contact."));
  dealii::FiniteElement<dim> const & fe = dof_handler.get_fe();
  AssertThrow(fe.degree == 1 and fe.n_components() == dim and fe.n_dofs_per_vertex() == dim,
              dealii::ExcMessage("The deformable contact requires FE_Q(1)^dim."));
  AssertThrow(data.penalty > 0.0 and data.radius > 0.0, dealii::ExcMessage("Deformable contact."));
  AssertThrow(data.search == ContactSearchStrategy::Exhaustive or data.skin > 0.0,
              dealii::ExcMessage("Deformable contact: Verlet search requires a skin > 0."));
  AssertThrow(not data.pairs.empty(), dealii::ExcMessage("Deformable contact: no pairs."));

  mpi_comm = dof_handler.get_mpi_communicator();
  n_ranks  = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
  rank     = dealii::Utilities::MPI::this_mpi_process(mpi_comm);

  std::set<dealii::types::boundary_id> ids;
  for(auto const & pair : data.pairs)
  {
    ids.insert(pair.first);
    ids.insert(pair.second);
  }

  // contact faces of the locally owned cells (boundary id, orientation, vertex positions and
  // DoFs), replicated on all processes in the order of the processes
  unsigned int const  n_reals = 2 + n_face_vertices * dim, n_dofs = n_face_vertices * dim;
  std::vector<double> local_reals;
  std::vector<dealii::types::global_dof_index> local_dofs;
  for(auto const & cell : dof_handler.active_cell_iterators())
  {
    if(not cell->is_locally_owned())
      continue;
    for(unsigned int const f : cell->face_indices())
    {
      if(not cell->at_boundary(f) or ids.find(cell->face(f)->boundary_id()) == ids.end())
        continue;
      auto const face = cell->face(f);
      // orientation: parametrization normal at the center against the outward direction
      std::array<Vec<dim, double>, n_face_vertices> y;
      for(unsigned int v = 0; v < n_face_vertices; ++v)
        for(int d = 0; d < dim; ++d)
          y[v][d] = face->vertex(v)[d];
      Vec<dim, double>                      xc, dxx;
      std::array<Vec<dim, double>, dim - 1> dx;
      std::array<double, dim - 1>           center;
      center.fill(0.5);
      face_map<dim, double, double>(y, center, xc, dx, dxx);
      Vec<dim, double> const       nv      = face_normal_vector<dim, double>(dx);
      dealii::Tensor<1, dim> const outward = face->center() - cell->center();
      double                       s       = 0.0;
      for(int d = 0; d < dim; ++d)
        s += nv[d] * outward[d];
      local_reals.push_back(face->boundary_id());
      local_reals.push_back(s > 0.0 ? 1.0 : -1.0);
      for(unsigned int v = 0; v < n_face_vertices; ++v)
        for(int d = 0; d < dim; ++d)
        {
          local_reals.push_back(face->vertex(v)[d]);
          local_dofs.push_back(face->vertex_dof_index(v, d));
        }
    }
  }
  std::vector<std::vector<double>> const all_reals =
    (n_ranks == 1) ? std::vector<std::vector<double>>{local_reals} :
                     dealii::Utilities::MPI::all_gather(mpi_comm, local_reals);
  std::vector<std::vector<dealii::types::global_dof_index>> const all_dofs =
    (n_ranks == 1) ? std::vector<std::vector<dealii::types::global_dof_index>>{local_dofs} :
                     dealii::Utilities::MPI::all_gather(mpi_comm, local_dofs);

  vertices.clear();
  faces.clear();
  std::vector<unsigned int>                                       face_rank;
  std::map<dealii::types::global_dof_index, unsigned int>         vertex_index;
  std::map<dealii::types::boundary_id, std::vector<unsigned int>> faces_by_id;
  for(unsigned int r = 0; r < all_reals.size(); ++r)
    for(unsigned int i = 0; i < all_reals[r].size() / n_reals; ++i)
    {
      double const *                          reals = all_reals[r].data() + i * n_reals;
      dealii::types::global_dof_index const * dofs  = all_dofs[r].data() + i * n_dofs;
      Face                                    face;
      face.boundary_id = static_cast<dealii::types::boundary_id>(reals[0]);
      face.orientation = reals[1];
      for(unsigned int v = 0; v < n_face_vertices; ++v)
      {
        auto const it = vertex_index.find(dofs[v * dim]);
        if(it != vertex_index.end())
          face.vertex[v] = it->second;
        else
        {
          Vertex vertex;
          for(int d = 0; d < dim; ++d)
          {
            vertex.X[d]           = reals[2 + v * dim + d];
            vertex.dof[d]         = dofs[v * dim + d];
            vertex.constrained[d] = false;
          }
          face.vertex[v]              = vertices.size();
          vertex_index[dofs[v * dim]] = vertices.size();
          vertices.push_back(vertex);
        }
      }
      faces_by_id[face.boundary_id].push_back(faces.size());
      faces.push_back(face);
      face_rank.push_back(r);
    }

  // constrained DoFs (known by the owner)
  {
    std::set<dealii::types::global_dof_index> const constrained(constrained_dofs.begin(),
                                                                constrained_dofs.end());
    std::vector<unsigned int>                       flags(vertices.size() * dim, 0);
    for(unsigned int a = 0; a < vertices.size(); ++a)
      for(int d = 0; d < dim; ++d)
        flags[a * dim + d] = constrained.count(vertices[a].dof[d]) ? 1 : 0;
    if(n_ranks > 1)
    {
      int const ierr =
        MPI_Allreduce(MPI_IN_PLACE, flags.data(), flags.size(), MPI_UNSIGNED, MPI_MAX, mpi_comm);
      AssertThrowMPI(ierr);
    }
    for(unsigned int a = 0; a < vertices.size(); ++a)
      for(int d = 0; d < dim; ++d)
        vertices[a].constrained[d] = (flags[a * dim + d] == 1);
  }

  // slave points: Gauss points of the local slave faces
  unsigned int const            n_q = (data.n_q_points > 0) ? data.n_q_points : fe.degree + 1;
  dealii::QGauss<dim - 1> const quadrature(n_q);
  slave_points.clear();
  slave_faces.clear();
  slave_face_first_point.clear();
  pair_master_faces.clear();
  for(unsigned int p = 0; p < data.pairs.size(); ++p)
  {
    pair_master_faces.push_back(faces_by_id[data.pairs[p].second]);
    AssertThrow(not pair_master_faces.back().empty() and
                  not faces_by_id[data.pairs[p].first].empty(),
                dealii::ExcMessage("Deformable contact: no faces with the boundary id of a pair."));
    for(unsigned int const face : faces_by_id[data.pairs[p].first])
    {
      if(face_rank[face] != rank)
        continue;
      slave_faces.push_back(face);
      slave_face_first_point.push_back(slave_points.size());
      std::array<Vec<dim, double>, n_face_vertices> y;
      for(unsigned int v = 0; v < n_face_vertices; ++v)
        for(int d = 0; d < dim; ++d)
          y[v][d] = vertices[faces[face].vertex[v]].X[d];
      for(unsigned int q = 0; q < quadrature.size(); ++q)
      {
        SlavePoint point;
        point.face = face;
        point.pair = p;
        for(int k = 0; k < dim - 1; ++k)
          point.eta[k] = quadrature.point(q)[k];
        Vec<dim, double>                      x, dxx;
        std::array<Vec<dim, double>, dim - 1> dx;
        face_map<dim, double, double>(y, point.eta, x, dx, dxx);
        Vec<dim, double> const n    = face_normal_vector<dim, double>(dx);
        double                 area = 0.0;
        for(int d = 0; d < dim; ++d)
          area += n[d] * n[d];
        point.weight = quadrature.weight(q) * std::sqrt(area);
        slave_points.push_back(point);
      }
    }
  }
  slave_face_first_point.push_back(slave_points.size());

  // vectors with the contact DoFs as ghosts
  {
    std::vector<dealii::types::global_dof_index> contact;
    for(Vertex const & vertex : vertices)
      for(int d = 0; d < dim; ++d)
        contact.push_back(vertex.dof[d]);
    std::sort(contact.begin(), contact.end());
    contact.erase(std::unique(contact.begin(), contact.end()), contact.end());
    dealii::IndexSet const & owned = dof_handler.locally_owned_dofs();
    dealii::IndexSet         ghosts(dof_handler.n_dofs());
    owned_contact_dofs.clear();
    for(auto const dof : contact)
      if(owned.is_element(dof))
        owned_contact_dofs.push_back(dof);
      else
        ghosts.add_index(dof);
    ghosts.compress();
    partitioner = std::make_shared<dealii::Utilities::MPI::Partitioner>(owned, ghosts, mpi_comm);
    u_ghosted.reinit(partitioner);
    v_ghosted.reinit(partitioner);
    dst_ghosted.reinit(partitioner);
    dof_owner.clear();
    if(n_ranks > 1)
    {
      std::vector<unsigned int> const owners =
        dealii::Utilities::MPI::compute_index_owner(owned, ghosts, mpi_comm);
      unsigned int k = 0;
      for(auto const dof : ghosts)
        dof_owner[dof] = owners[k++];
    }
  }

  multipliers.assign(slave_points.size(), 0.0);
  list_built = false;
  linearized = false;
  any_active = false;
  lin_points.clear();
  lin_active_points.clear();
  pattern_couplings.clear();
  stats = DeformableContactStatistics();
}

template<int dim, typename Number>
typename DeformableContactFacets<dim, Number>::VectorType const &
DeformableContactFacets<dim, Number>::import(VectorType const & u, VectorType & buffer) const
{
  if(n_ranks == 1)
    return u;
  buffer.copy_locally_owned_data_from(u);
  buffer.update_ghost_values();
  return buffer;
}

template<int dim, typename Number>
typename DeformableContactFacets<dim, Number>::VectorType &
DeformableContactFacets<dim, Number>::begin_write(VectorType & dst) const
{
  if(n_ranks == 1)
    return dst;
  dst_ghosted = 0.0;
  return dst_ghosted;
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::end_write(VectorType & dst) const
{
  if(n_ranks == 1)
    return;
  dst_ghosted.compress(dealii::VectorOperation::add);
  for(auto const dof : owned_contact_dofs)
    dst(dof) += dst_ghosted(dof);
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::compute_positions(VectorType const & u, Positions & x) const
{
  x.resize(vertices.size());
  for(unsigned int a = 0; a < vertices.size(); ++a)
    for(int d = 0; d < dim; ++d)
      x[a][d] = vertices[a].X[d] + double(u(vertices[a].dof[d]));
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::face_geometry(Positions const &                   x,
                                                    unsigned int const                  face,
                                                    std::array<double, dim - 1> const & xi,
                                                    dealii::Point<dim> &                position,
                                                    dealii::Tensor<1, dim> & normal) const
{
  std::array<Vec<dim, double>, n_face_vertices> y;
  for(unsigned int v = 0; v < n_face_vertices; ++v)
    for(int d = 0; d < dim; ++d)
      y[v][d] = x[faces[face].vertex[v]][d];
  Vec<dim, double>                      p, dxx;
  std::array<Vec<dim, double>, dim - 1> dx;
  face_map<dim, double, double>(y, xi, p, dx, dxx);
  Vec<dim, double> const n    = face_normal_vector<dim, double>(dx);
  double                 norm = 0.0;
  for(int d = 0; d < dim; ++d)
    norm += n[d] * n[d];
  norm = std::sqrt(norm);
  for(int d = 0; d < dim; ++d)
  {
    position[d] = p[d];
    normal[d]   = faces[face].orientation * n[d] / norm;
  }
}

template<int dim, typename Number>
dealii::Point<dim>
DeformableContactFacets<dim, Number>::slave_position(Positions const &  x,
                                                     unsigned int const point) const
{
  dealii::Point<dim>     p;
  dealii::Tensor<1, dim> n;
  face_geometry(x, slave_points[point].face, slave_points[point].eta, p, n);
  return p;
}

template<int dim, typename Number>
bool
DeformableContactFacets<dim, Number>::project(dealii::Point<dim> const &     x_s,
                                              dealii::Tensor<1, dim> const & n_s,
                                              Positions const &              x,
                                              unsigned int const             master,
                                              Projection &                   result) const
{
  ++stats.n_projections;
  std::array<Vec<dim, double>, n_face_vertices> y;
  // pre-filter: distance of x_s to the bounding box of the face
  dealii::Point<dim> lo = x[faces[master].vertex[0]], hi = lo;
  for(unsigned int v = 0; v < n_face_vertices; ++v)
    for(int d = 0; d < dim; ++d)
    {
      y[v][d] = x[faces[master].vertex[v]][d];
      lo[d]   = std::min(lo[d], y[v][d]);
      hi[d]   = std::max(hi[d], y[v][d]);
    }
  double dist2 = 0.0, diam2 = 0.0;
  for(int d = 0; d < dim; ++d)
  {
    double const e = std::max({lo[d] - x_s[d], 0.0, x_s[d] - hi[d]});
    dist2 += e * e;
    diam2 += (hi[d] - lo[d]) * (hi[d] - lo[d]);
  }
  double const reach = data.radius + data.projection_tolerance * std::sqrt(diam2);
  if(dist2 > reach * reach)
  {
    ++stats.n_prefiltered;
    return false;
  }

  Vec<dim, double> xs;
  for(int d = 0; d < dim; ++d)
    xs[d] = x_s[d];
  std::array<double, dim - 1> xi;
  xi.fill(0.5);
  bool converged = false;
  for(unsigned int it = 0; it < 30; ++it)
  {
    std::array<double, dim - 1> const old = xi;
    if(not newton_step<dim, double>(y, xs, xi))
      return false;
    double change = 0.0;
    for(int k = 0; k < dim - 1; ++k)
    {
      // keep the iteration in a neighbourhood of the face
      xi[k]  = std::min(2.0, std::max(-1.0, xi[k]));
      change = std::max(change, std::abs(xi[k] - old[k]));
    }
    if(change < 1e-13)
    {
      converged = true;
      break;
    }
  }
  if(not converged)
    return false;
  double const tau = data.projection_tolerance;
  for(int k = 0; k < dim - 1; ++k)
    if(xi[k] < -tau or xi[k] > 1.0 + tau)
      return false;

  dealii::Point<dim>     x_m;
  dealii::Tensor<1, dim> n_m;
  face_geometry(x, master, xi, x_m, n_m);
  if(n_s * n_m >= 0.0)
    return false;
  double const gap = n_m * (x_s - x_m);
  if(std::abs(gap) > data.radius)
    return false;

  result.master = master;
  result.xi     = xi;
  result.gap    = gap;
  result.normal = n_m;
  return true;
}

template<int dim, typename Number>
typename DeformableContactFacets<dim, Number>::Projection
DeformableContactFacets<dim, Number>::query(Positions const &  x,
                                            unsigned int const point,
                                            bool const         exhaustive) const
{
  ++stats.n_queries;
  SlavePoint const &     sp = slave_points[point];
  dealii::Point<dim>     x_s;
  dealii::Tensor<1, dim> n_s;
  face_geometry(x, sp.face, sp.eta, x_s, n_s);

  Projection best, candidate;
  auto const consider = [&](unsigned int const master) {
    if(master == sp.face)
      return;
    if(project(x_s, n_s, x, master, candidate))
    {
      if(not best.found() or std::abs(candidate.gap) < std::abs(best.gap) or
         (std::abs(candidate.gap) == std::abs(best.gap) and candidate.master < best.master))
        best = candidate;
    }
  };
  if(exhaustive)
    for(unsigned int const master : pair_master_faces[sp.pair])
      consider(master);
  else
  {
    // local slave face index of the point
    unsigned int const f =
      std::upper_bound(slave_face_first_point.begin(), slave_face_first_point.end(), point) -
      slave_face_first_point.begin() - 1;
    for(unsigned int k = candidate_offsets[f]; k < candidate_offsets[f + 1]; ++k)
      consider(candidates[k]);
    stats.n_candidates += candidate_offsets[f + 1] - candidate_offsets[f];
  }
  if(best.found() and best.gap <= 0.0)
    ++stats.n_active;
  return best;
}

template<int dim, typename Number>
double
DeformableContactFacets<dim, Number>::max_displacement_since_build(Positions const & x) const
{
  double d_max = 0.0;
  for(unsigned int a = 0; a < x.size(); ++a)
    d_max = std::max(d_max, x[a].distance(build_positions[a]));
  return d_max;
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::build_list(Positions const & x) const
{
  ++stats.n_builds;
  ScopedTime   timer(stats.t_build);
  double const delta = data.skin, tau = data.projection_tolerance;

  // bounding boxes of all faces
  std::vector<dealii::Point<dim>> lo(faces.size()), hi(faces.size());
  double                          h_max = 0.0;
  for(unsigned int f = 0; f < faces.size(); ++f)
  {
    lo[f] = hi[f] = x[faces[f].vertex[0]];
    for(unsigned int v = 1; v < n_face_vertices; ++v)
      for(int d = 0; d < dim; ++d)
      {
        lo[f][d] = std::min(lo[f][d], x[faces[f].vertex[v]][d]);
        hi[f][d] = std::max(hi[f][d], x[faces[f].vertex[v]][d]);
      }
    h_max = std::max(h_max, hi[f].distance(lo[f]));
  }
  // master faces in a uniform grid of bins (size: maximum reach)
  double const       bin    = data.radius + delta + tau * (h_max + delta) + h_max;
  dealii::Point<dim> origin = lo.empty() ? dealii::Point<dim>() : lo[0];
  for(unsigned int f = 0; f < faces.size(); ++f)
    for(int d = 0; d < dim; ++d)
      origin[d] = std::min(origin[d], lo[f][d]);
  auto const key = [&](dealii::Point<dim> const & p) {
    std::array<long, dim> k;
    for(int d = 0; d < dim; ++d)
      k[d] = static_cast<long>(std::floor((p[d] - origin[d]) / bin));
    return k;
  };
  std::vector<std::map<std::array<long, dim>, std::vector<unsigned int>>> grids(
    pair_master_faces.size());
  for(unsigned int p = 0; p < pair_master_faces.size(); ++p)
    for(unsigned int const m : pair_master_faces[p])
    {
      auto const            a = key(lo[m]), b = key(hi[m]);
      std::array<long, dim> k;
      for(k[0] = a[0]; k[0] <= b[0]; ++k[0])
        for(k[1] = a[1]; k[1] <= b[1]; ++k[1])
        {
          if constexpr(dim == 3)
          {
            for(k[2] = a[2]; k[2] <= b[2]; ++k[2])
              grids[p][k].push_back(m);
          }
          else
            grids[p][k].push_back(m);
        }
    }

  candidate_offsets.assign(1, 0);
  candidates.clear();
  for(unsigned int i = 0; i < slave_faces.size(); ++i)
  {
    unsigned int const s = slave_faces[i];
    unsigned int const p = slave_points[slave_face_first_point[i]].pair;
    // all bins within the reach around the slave face
    dealii::Point<dim> qlo = lo[s], qhi = hi[s];
    double const       reach = data.radius + delta + tau * (h_max + delta);
    for(int d = 0; d < dim; ++d)
    {
      qlo[d] -= reach;
      qhi[d] += reach;
    }
    auto const             a = key(qlo), b = key(qhi);
    std::set<unsigned int> found;
    std::array<long, dim>  k;
    auto const             visit = [&](std::array<long, dim> const & kk) {
      auto const it = grids[p].find(kk);
      if(it == grids[p].end())
        return;
      for(unsigned int const m : it->second)
      {
        if(m == s or found.count(m))
          continue;
        // box distance against the reach of the master face
        double dist2 = 0.0, diam = hi[m].distance(lo[m]);
        for(int d = 0; d < dim; ++d)
        {
          double const e = std::max({lo[m][d] - hi[s][d], 0.0, lo[s][d] - hi[m][d]});
          dist2 += e * e;
        }
        double const R_m = data.radius + delta + tau * (diam + delta);
        if(dist2 <= R_m * R_m)
          found.insert(m);
      }
    };
    for(k[0] = a[0]; k[0] <= b[0]; ++k[0])
      for(k[1] = a[1]; k[1] <= b[1]; ++k[1])
      {
        if constexpr(dim == 3)
        {
          for(k[2] = a[2]; k[2] <= b[2]; ++k[2])
            visit(k);
        }
        else
          visit(k);
      }
    candidates.insert(candidates.end(), found.begin(), found.end());
    candidate_offsets.push_back(candidates.size());
  }
  stats.n_list_pairs += candidates.size();
  build_positions = x;
  list_built      = true;
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::search_all(Positions const &         x,
                                                 std::vector<Projection> & result) const
{
  bool const verlet = (data.search == ContactSearchStrategy::Verlet);
  if(verlet)
  {
    ++stats.n_validity_checks;
    // certificate 2 D_max <= delta (replicated positions: the same decision on all processes)
    double const ratio = list_built ? 2.0 * max_displacement_since_build(x) / data.skin :
                                      std::numeric_limits<double>::infinity();
    if(ratio > 1.0)
      build_list(x);
    else
      stats.max_ratio_D_to_skin = std::max(stats.max_ratio_D_to_skin, ratio);
  }
  ScopedTime timer(stats.t_search);
  result.resize(slave_points.size());
  for(unsigned int p = 0; p < slave_points.size(); ++p)
  {
    result[p] = query(x, p, not verlet);
    if(verlet and data.verify)
    {
      ++stats.n_verified;
      Projection const check = query(x, p, true);
      if(check.master != result[p].master or check.gap != result[p].gap)
        ++stats.n_verify_mismatches;
    }
  }
}

template<int dim, typename Number>
double
DeformableContactFacets<dim, Number>::pressure_argument(unsigned int const point,
                                                        double const       gap) const
{
  return (data.augmented_lagrangian ? multipliers[point] : 0.0) +
         data.penalty * (activation_shift - gap);
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::linearize_point(Positions const &    x,
                                                      unsigned int const   point,
                                                      Projection const &   projection,
                                                      bool const           hessian,
                                                      PointLinearization & lin) const
{
  constexpr int      N  = n_gap_variables;
  SlavePoint const & sp = slave_points[point];
  Face const &       sf = faces[sp.face];
  Face const &       mf = faces[projection.master];

  // local vertices: slave face, then master face (each vertex once)
  lin.n                  = 0;
  auto const local_index = [&](unsigned int const vertex) {
    for(unsigned int k = 0; k < lin.n; ++k)
      if(lin.vertex[k] == vertex)
        return k;
    lin.vertex[lin.n]      = vertex;
    lin.slave_role[lin.n]  = false;
    lin.master_role[lin.n] = false;
    return lin.n++;
  };
  std::array<unsigned int, n_face_vertices> slave_local, master_local;
  for(unsigned int v = 0; v < n_face_vertices; ++v)
  {
    slave_local[v]                 = local_index(sf.vertex[v]);
    lin.slave_role[slave_local[v]] = true;
  }
  for(unsigned int v = 0; v < n_face_vertices; ++v)
  {
    master_local[v]                  = local_index(mf.vertex[v]);
    lin.master_role[master_local[v]] = true;
  }

  // slave shape functions at eta: x_s = sum_b M_b y_b
  std::array<double, n_face_vertices> M;
  if constexpr(dim == 2)
  {
    M[0] = 1.0 - sp.eta[0];
    M[1] = sp.eta[0];
  }
  else
  {
    double const a = sp.eta[0], b = sp.eta[1];
    M = {{(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b}};
  }

  // gap as a function of the slave point and the master vertices (Taylor2)
  typedef Taylor2<N>                       T;
  Vec<dim, T>                              xs;
  std::array<Vec<dim, T>, n_face_vertices> y;
  dealii::Point<dim> const                 x_s = slave_position(x, point);
  for(int d = 0; d < dim; ++d)
  {
    xs[d]      = T(x_s[d]);
    xs[d].g[d] = 1.0;
  }
  for(unsigned int v = 0; v < n_face_vertices; ++v)
    for(int d = 0; d < dim; ++d)
    {
      y[v][d]                      = T(x[mf.vertex[v]][d]);
      y[v][d].g[dim + v * dim + d] = 1.0;
    }
  std::array<T, dim - 1> xi;
  for(int k = 0; k < dim - 1; ++k)
    xi[k] = T(projection.xi[k]);
  // two Newton steps from the converged projection: exact first and second derivatives
  for(unsigned int it = 0; it < (hessian ? 2u : 1u); ++it)
    newton_step<dim, T>(y, xs, xi);
  Vec<dim, T>                      xm, dxx;
  std::array<Vec<dim, T>, dim - 1> dx;
  face_map<dim, T, T>(y, xi, xm, dx, dxx);
  Vec<dim, T> const n    = face_normal_vector<dim, T>(dx);
  T const           norm = sqrt(dot<dim, T>(n, n));
  T                 g    = n[0] * (xs[0] - xm[0]);
  for(int d = 1; d < dim; ++d)
    g = g + n[d] * (xs[d] - xm[d]);
  g = (mf.orientation / norm) * g;

  // variable k -> local DoFs (index local vertex * dim + component) with weights
  auto const targets = [&](int const k, auto const & f) {
    if(k < dim)
    {
      for(unsigned int b = 0; b < n_face_vertices; ++b)
        f(slave_local[b] * dim + k, M[b]);
    }
    else
    {
      int const v = (k - dim) / dim, d = (k - dim) % dim;
      f(master_local[v] * dim + d, 1.0);
    }
  };
  unsigned int const n_local = lin.n * dim;
  std::fill(lin.gradient.begin(), lin.gradient.begin() + n_local, 0.0);
  for(int k = 0; k < N; ++k)
    targets(k, [&](unsigned int const i, double const w) { lin.gradient[i] += w * g.g[k]; });
  if(hessian)
  {
    std::fill(lin.hessian.begin(), lin.hessian.begin() + n_local * n_local, 0.0);
    int idx = 0;
    for(int k = 0; k < N; ++k)
      for(int l = k; l < N; ++l, ++idx)
      {
        double const h = g.h[idx];
        if(h == 0.0)
          continue;
        targets(k, [&](unsigned int const i, double const wi) {
          targets(l, [&](unsigned int const j, double const wj) {
            lin.hessian[i * n_local + j] += wi * wj * h;
            if(k != l)
              lin.hessian[j * n_local + i] += wi * wj * h;
          });
        });
      }
  }
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::add(VectorType &       dst,
                                          unsigned int const vertex,
                                          double const *     value) const
{
  for(int d = 0; d < dim; ++d)
    if(not vertices[vertex].constrained[d])
      dst(vertices[vertex].dof[d]) += value[d];
}

template<int dim, typename Number>
bool
DeformableContactFacets<dim, Number>::fully_constrained(unsigned int const vertex) const
{
  for(int d = 0; d < dim; ++d)
    if(not vertices[vertex].constrained[d])
      return false;
  return true;
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::evaluate_residual_add(VectorType &       dst_in,
                                                            VectorType const & u_in) const
{
  ++stats.n_residuals;
  VectorType const & u = import(u_in, u_ghosted);
  Positions          x;
  compute_positions(u, x);
  std::vector<Projection> state;
  search_all(x, state);

  VectorType & dst = begin_write(dst_in);
  {
    ScopedTime timer(stats.t_residual);
    for(unsigned int p = 0; p < slave_points.size(); ++p)
    {
      if(not state[p].found())
        continue;
      double const lambda = std::max(pressure_argument(p, state[p].gap), 0.0);
      if(lambda == 0.0)
        continue;
      // R = - w lambda dg/du with dg = n . (dx_s - dx_m) at the closest point
      SlavePoint const &                  sp = slave_points[p];
      Face const &                        sf = faces[sp.face];
      Face const &                        mf = faces[state[p].master];
      std::array<double, n_face_vertices> Ms, Mm;
      auto const                          shape = [](std::array<double, dim - 1> const & e) {
        std::array<double, n_face_vertices> N;
        if constexpr(dim == 2)
          N = {{1.0 - e[0], e[0]}};
        else
          N = {{(1 - e[0]) * (1 - e[1]), e[0] * (1 - e[1]), (1 - e[0]) * e[1], e[0] * e[1]}};
        return N;
      };
      Ms                  = shape(sp.eta);
      Mm                  = shape(state[p].xi);
      double const factor = -sp.weight * lambda;
      for(unsigned int v = 0; v < n_face_vertices; ++v)
      {
        std::array<double, dim> fs, fm;
        for(int d = 0; d < dim; ++d)
        {
          fs[d] = factor * Ms[v] * state[p].normal[d];
          fm[d] = -factor * Mm[v] * state[p].normal[d];
        }
        add(dst, sf.vertex[v], fs.data());
        add(dst, mf.vertex[v], fm.data());
      }
    }
  }
  end_write(dst_in);
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::set_linearization(VectorType const & u_in) const
{
  ++stats.n_linearizations;
  VectorType const & u = import(u_in, u_ghosted);
  Positions          x;
  compute_positions(u, x);
  std::vector<Projection> state;
  search_all(x, state);

  ScopedTime timer(stats.t_lin);
  lin_points.clear();
  lin_active_points.clear();
  for(unsigned int p = 0; p < slave_points.size(); ++p)
  {
    if(not state[p].found())
      continue;
    double const A = pressure_argument(p, state[p].gap);
    if(A < 0.0)
      continue;
    PointLinearization lin;
    linearize_point(x, p, state[p], not data.penalty_part_only, lin);
    lin.lambda = A;
    lin_points.push_back(lin);
    lin_active_points.push_back(p);
  }
  unsigned int active = lin_points.empty() ? 0 : 1;
  if(n_ranks > 1)
    active = dealii::Utilities::MPI::max(active, mpi_comm);
  any_active = (active > 0);
  linearized = true;
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::apply_jacobian_add(VectorType &       dst_in,
                                                         VectorType const & v_in) const
{
  ++stats.n_vmults;
  AssertThrow(linearized, dealii::ExcMessage("Deformable contact: linearization state not set."));
  if(not any_active)
    return;
  ScopedTime         timer(stats.t_vmult);
  VectorType const & v   = import(v_in, v_ghosted);
  VectorType &       dst = begin_write(dst_in);
  for(unsigned int i = 0; i < lin_points.size(); ++i)
  {
    PointLinearization const &            lin = lin_points[i];
    double const                          w   = slave_points[lin_active_points[i]].weight;
    unsigned int const                    n   = lin.n * dim;
    std::array<double, n_local_max * dim> vl{}, out{};
    for(unsigned int k = 0; k < lin.n; ++k)
      for(int d = 0; d < dim; ++d)
        if(not vertices[lin.vertex[k]].constrained[d])
          vl[k * dim + d] = v(vertices[lin.vertex[k]].dof[d]);
    // J v = w epsilon (dg . v) dg - w lambda H v
    double dg_v = 0.0;
    for(unsigned int i2 = 0; i2 < n; ++i2)
      dg_v += lin.gradient[i2] * vl[i2];
    for(unsigned int i2 = 0; i2 < n; ++i2)
      out[i2] = w * data.penalty * dg_v * lin.gradient[i2];
    if(not data.penalty_part_only)
      for(unsigned int i2 = 0; i2 < n; ++i2)
      {
        double hv = 0.0;
        for(unsigned int j = 0; j < n; ++j)
          hv += lin.hessian[i2 * n + j] * vl[j];
        out[i2] -= w * lin.lambda * hv;
      }
    for(unsigned int k = 0; k < lin.n; ++k)
      add(dst, lin.vertex[k], out.data() + k * dim);
  }
  end_write(dst_in);
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::add_diagonal(VectorType & diagonal_in) const
{
  if(not linearized or not any_active)
    return;
  VectorType & diagonal = begin_write(diagonal_in);
  for(unsigned int i = 0; i < lin_points.size(); ++i)
  {
    PointLinearization const &            lin = lin_points[i];
    double const                          w   = slave_points[lin_active_points[i]].weight;
    unsigned int const                    n   = lin.n * dim;
    std::array<double, n_local_max * dim> entry{};
    for(unsigned int i2 = 0; i2 < n; ++i2)
    {
      entry[i2] = w * data.penalty * lin.gradient[i2] * lin.gradient[i2];
      if(not data.penalty_part_only)
        entry[i2] -= w * lin.lambda * lin.hessian[i2 * n + i2];
    }
    for(unsigned int k = 0; k < lin.n; ++k)
      add(diagonal, lin.vertex[k], entry.data() + k * dim);
  }
  end_write(diagonal_in);
}

template<int dim, typename Number>
bool
DeformableContactFacets<dim, Number>::pattern_contains_couplings() const
{
  unsigned int contained = 1;
  for(unsigned int i = 0; i < lin_points.size() and contained == 1; ++i)
  {
    PointLinearization const & lin = lin_points[i];
    for(unsigned int k = 0; k < lin.n; ++k)
      for(unsigned int l = 0; l < lin.n; ++l)
      {
        unsigned int const a = lin.vertex[k], b = lin.vertex[l];
        if(a < b and not fully_constrained(a) and not fully_constrained(b) and
           pattern_couplings.find({a, b}) == pattern_couplings.end())
          contained = 0;
      }
  }
  if(n_ranks > 1)
    contained = dealii::Utilities::MPI::min(contained, mpi_comm);
  return contained == 1;
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::add_couplings_to_pattern(
  dealii::DynamicSparsityPattern & dsp) const
{
  for(PointLinearization const & lin : lin_points)
    for(unsigned int k = 0; k < lin.n; ++k)
      for(unsigned int l = 0; l < lin.n; ++l)
      {
        unsigned int const a = lin.vertex[k], b = lin.vertex[l];
        if(a < b and not fully_constrained(a) and not fully_constrained(b))
          pattern_couplings.insert({a, b});
      }
  if(n_ranks > 1)
  {
    std::vector<unsigned int> local;
    for(auto const & pair : pattern_couplings)
    {
      local.push_back(pair.first);
      local.push_back(pair.second);
    }
    for(std::vector<unsigned int> const & other :
        dealii::Utilities::MPI::all_gather(mpi_comm, local))
      for(unsigned int k = 0; k + 1 < other.size(); k += 2)
        pattern_couplings.insert({other[k], other[k + 1]});
  }
  for(auto const & pair : pattern_couplings)
    for(int c = 0; c < dim; ++c)
      for(int d = 0; d < dim; ++d)
      {
        dsp.add(vertices[pair.first].dof[c], vertices[pair.second].dof[d]);
        dsp.add(vertices[pair.second].dof[d], vertices[pair.first].dof[c]);
      }
  ++stats.n_pattern_updates;
  stats.n_pattern_couplings = pattern_couplings.size();
}

#ifdef DEAL_II_WITH_TRILINOS
template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::add_to_matrix(
  dealii::TrilinosWrappers::SparseMatrix & matrix) const
{
  if(not linearized or not any_active)
    return;
  ScopedTime timer(stats.t_matrix);
  ++stats.n_matrix_updates;
  std::map<unsigned int, std::vector<double>> remote;
  auto const matrix_add = [&](dealii::types::global_dof_index const row,
                              dealii::types::global_dof_index const col,
                              double const                          value) {
    if(n_ranks == 1 or partitioner->in_local_range(row))
      matrix.add(row, col, value);
    else
    {
      std::vector<double> & buffer = remote[dof_owner.at(row)];
      buffer.push_back(row);
      buffer.push_back(col);
      buffer.push_back(value);
    }
  };
  // positive semi-definite part w epsilon (dg/du) (x) (dg/du)
  for(unsigned int i = 0; i < lin_points.size(); ++i)
  {
    PointLinearization const & lin    = lin_points[i];
    double const               factor = slave_points[lin_active_points[i]].weight * data.penalty;
    for(unsigned int k = 0; k < lin.n; ++k)
      for(int c = 0; c < dim; ++c)
      {
        if(vertices[lin.vertex[k]].constrained[c])
          continue;
        for(unsigned int l = 0; l < lin.n; ++l)
        {
          if(not data.preconditioner_coupling and not((lin.slave_role[k] and lin.slave_role[l]) or
                                                      (lin.master_role[k] and lin.master_role[l])))
            continue;
          for(int d = 0; d < dim; ++d)
          {
            if(vertices[lin.vertex[l]].constrained[d])
              continue;
            matrix_add(vertices[lin.vertex[k]].dof[c],
                       vertices[lin.vertex[l]].dof[d],
                       factor * lin.gradient[k * dim + c] * lin.gradient[l * dim + d]);
          }
        }
      }
  }
  if(n_ranks > 1)
    for(auto const & [source, buffer] : dealii::Utilities::MPI::some_to_some(mpi_comm, remote))
    {
      (void)source;
      for(unsigned int k = 0; k + 2 < buffer.size(); k += 3)
        matrix.add(static_cast<dealii::types::global_dof_index>(buffer[k]),
                   static_cast<dealii::types::global_dof_index>(buffer[k + 1]),
                   buffer[k + 2]);
    }
  matrix.compress(dealii::VectorOperation::add);
}
#endif

template<int dim, typename Number>
DeformableContactQuantities<dim>
DeformableContactFacets<dim, Number>::compute_quantities(VectorType const & u_in) const
{
  DeformableContactStatistics const stats_before = stats;
  VectorType const &                u            = import(u_in, u_ghosted);
  Positions                         x;
  compute_positions(u, x);
  std::vector<Projection> state(slave_points.size());
  for(unsigned int p = 0; p < slave_points.size(); ++p)
    state[p] = query(x, p, true);
  stats = stats_before;

  DeformableContactQuantities<dim> result;
  for(unsigned int p = 0; p < slave_points.size(); ++p)
  {
    if(not state[p].found())
      continue;
    result.min_gap      = std::min(result.min_gap, state[p].gap);
    double const lambda = pressure_argument(p, state[p].gap);
    if(lambda < 0.0)
      continue;
    result.force += (slave_points[p].weight * lambda) * state[p].normal;
    result.n_active += 1;
    result.active_area += slave_points[p].weight;
    result.max_pressure = std::max(result.max_pressure, lambda);
  }
  if(n_ranks > 1)
  {
    for(int d = 0; d < dim; ++d)
      result.force[d] = dealii::Utilities::MPI::sum(result.force[d], mpi_comm);
    result.n_active     = dealii::Utilities::MPI::sum(result.n_active, mpi_comm);
    result.active_area  = dealii::Utilities::MPI::sum(result.active_area, mpi_comm);
    result.min_gap      = dealii::Utilities::MPI::min(result.min_gap, mpi_comm);
    result.max_pressure = dealii::Utilities::MPI::max(result.max_pressure, mpi_comm);
  }
  return result;
}

template<int dim, typename Number>
bool
DeformableContactFacets<dim, Number>::update_multipliers(VectorType const & u_in,
                                                         double &           max_penetration) const
{
  AssertThrow(data.augmented_lagrangian, dealii::ExcInternalError());
  VectorType const & u = import(u_in, u_ghosted);
  Positions          x;
  compute_positions(u, x);
  std::vector<Projection> state;
  search_all(x, state);

  std::vector<double> updated(slave_points.size(), 0.0);
  max_penetration = 0.0;
  for(unsigned int p = 0; p < slave_points.size(); ++p)
    if(state[p].found())
    {
      updated[p] = std::max(pressure_argument(p, state[p].gap), 0.0);
      if(updated[p] > 0.0)
        max_penetration = std::max(max_penetration, -state[p].gap);
    }
  if(n_ranks > 1)
    max_penetration = dealii::Utilities::MPI::max(max_penetration, mpi_comm);
  if(max_penetration <= data.uzawa_gap_tolerance)
    return true;
  multipliers = updated;
  ++stats.n_uzawa;
  return false;
}

template<int dim, typename Number>
std::vector<double> const &
DeformableContactFacets<dim, Number>::get_multipliers() const
{
  return multipliers;
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::set_multipliers(std::vector<double> const & values) const
{
  AssertThrow(values.size() == multipliers.size(), dealii::ExcInternalError());
  multipliers = values;
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::set_activation_shift(double const shift) const
{
  activation_shift = shift;
}

template<int dim, typename Number>
DeformableContactData const &
DeformableContactFacets<dim, Number>::get_data() const
{
  return data;
}

template<int dim, typename Number>
unsigned int
DeformableContactFacets<dim, Number>::n_slave_points() const
{
  return slave_points.size();
}

template<int dim, typename Number>
void
DeformableContactFacets<dim, Number>::print_statistics(
  dealii::ConditionalOStream const & pcout) const
{
  DeformableContactStatistics s                  = stats;
  unsigned long               n_all_slave_points = slave_points.size();
  if(n_ranks > 1)
  {
    for(unsigned long * value : {&s.n_queries,
                                 &s.n_projections,
                                 &s.n_prefiltered,
                                 &s.n_candidates,
                                 &s.n_list_pairs,
                                 &s.n_active,
                                 &s.n_verified,
                                 &s.n_verify_mismatches,
                                 &n_all_slave_points})
      *value = dealii::Utilities::MPI::sum(*value, mpi_comm);
    for(double * value :
        {&s.t_build, &s.t_search, &s.t_residual, &s.t_lin, &s.t_vmult, &s.t_matrix})
      *value = dealii::Utilities::MPI::max(*value, mpi_comm);
  }
  pcout << std::endl
        << "Deformable contact, facets (" << dim << "d, "
        << (data.search == ContactSearchStrategy::Verlet ? "Verlet" : "Exhaustive")
        << (data.verify ? ", verified" : "") << "):" << std::endl
        << "  slave points / faces / vertices = " << n_all_slave_points << " / " << faces.size()
        << " / " << vertices.size() << std::endl
        << std::scientific << std::setprecision(4) << "  list builds " << s.n_builds << " ("
        << s.t_build << " s), queries " << s.n_queries << " (" << s.t_search << " s), projections "
        << s.n_projections << " (pre-filtered " << s.n_prefiltered << ")" << std::endl
        << "  residuals " << s.n_residuals << " (" << s.t_residual << " s), linearizations "
        << s.n_linearizations << " (" << s.t_lin << " s), Jacobian-vector products " << s.n_vmults
        << " (" << s.t_vmult << " s)" << std::endl
        << "  mean candidates per Verlet query = "
        << (s.n_queries > 0 ? double(s.n_candidates) / s.n_queries : 0.0)
        << ", Uzawa updates = " << s.n_uzawa << std::defaultfloat << std::endl;
  if(data.verify)
    pcout << "  verification mismatches = " << s.n_verify_mismatches << " of " << s.n_verified
          << std::endl;
}

template class DeformableContactFacets<2, float>;
template class DeformableContactFacets<2, double>;
template class DeformableContactFacets<3, float>;
template class DeformableContactFacets<3, double>;

template std::shared_ptr<DeformableContactBase<2, float>>
create_deformable_contact<2, float>(DeformableContactData const &);
template std::shared_ptr<DeformableContactBase<2, double>>
create_deformable_contact<2, double>(DeformableContactData const &);
template std::shared_ptr<DeformableContactBase<3, float>>
create_deformable_contact<3, float>(DeformableContactData const &);
template std::shared_ptr<DeformableContactBase<3, double>>
create_deformable_contact<3, double>(DeformableContactData const &);

} // namespace Structure
} // namespace ExaDG
