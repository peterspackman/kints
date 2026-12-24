#pragma once
// Molecular integration grids. Points are grouped into spatially compact
// batches (at most batch_size points, all from one atom), the unit that
// screening and kernels work on.
#include <array>
#include <kint/core/config.h>
#include <vector>

namespace kint {

struct Atom {
  int Z;
  std::array<double, 3> r; // bohr
};

struct GridOptions {
  int batch_size{128};
  // Points whose Becke partition fraction is below this are dropped.
  double partition_cutoff{1e-14};
};

class MolecularGrid {
public:
  MolecularGrid() = default;
  // Seminumerical exchange grids at level 1, 2 or 3 (src/grid/cosx_tables.cpp),
  // Becke partitioning with the Treutler-Ahlrichs size adjustment over rounded
  // Bragg radii: occ's seminumerical exchange grids, point for point.
  static MolecularGrid cosx(const std::vector<Atom> &atoms, int level, GridOptions opts = {});
  // A grid made elsewhere (e.g. a DFT grid): points x, y, z, weight (bohr)
  // with the atom each belongs to, batched per atom by recursive coordinate
  // bisection. Partition cutoffs are not applied. partition_size: per atom,
  // the size whose ratios give Becke's size adjustment, as the partition
  // that made the weights has it (only the weights' nuclear derivatives use
  // it); empty: the square roots of the rounded Bragg radii (Treutler-
  // Ahlrichs), as cosx() has.
  static MolecularGrid from_points(const std::vector<Atom> &atoms,
                                   const std::vector<std::array<double, 4>> &points,
                                   const std::vector<int> &point_atom, GridOptions opts = {},
                                   const std::vector<double> &partition_size = {});

  int npoints() const { return m_npoints; }
  // For a grid from from_points: the caller's index of each point, in the
  // grid's order (empty for the built-in grids).
  const std::vector<int> &source_index() const { return m_source; }
  int nbatches() const { return m_nbatches; }
  int max_batch_size() const { return m_max_batch; }

  // Nuclear gradient of the Becke partition weights,
  //   G(A, d) = sum_g e_g dw_g / dR_{A, d}   (natom x 3, points moving with
  //   their parent atoms, e_g unweighted energy density at each point).
  // e: npoints values on MemSpace in grid order, or in the caller's
  // from_points order when source_order is true.
  Matrix becke_weight_gradient(const Kokkos::View<const double *, MemSpace> &e,
                               bool source_order = false) const;

  struct Device {
    Kokkos::View<double *[4], Kokkos::LayoutRight, MemSpace> points;       // x, y, z, weight
    Kokkos::View<int *, MemSpace> batch_offset;                            // nbatches + 1
    Kokkos::View<double *[5], Kokkos::LayoutRight, MemSpace> batch_sphere; // centre, radius, max w
    Kokkos::View<int *, MemSpace> batch_atom; // the atom every point of the batch belongs to
    // Partition atoms: x, y, z, sqrt(Bragg radius), the radius entering the
    // Treutler-Ahlrichs size adjustment.
    Kokkos::View<double *[4], MemSpace> atoms;
  };
  const Device &device() const { return m_dev; }

private:
  int m_npoints{0}, m_nbatches{0}, m_max_batch{0};
  Device m_dev;
  std::vector<int> m_source;
};

namespace grid {
// COSX atomic grid: number of radial shells, M3 scale xi, and the
// Lebedev order per run of radial shells (innermost first).
struct CosxAtomSpec {
  int num_radial{0};
  double xi{0};
  std::vector<std::pair<int, int>> angular_runs;
};
CosxAtomSpec cosx_atom_spec(int Z, int level);
// Atom-centred grid: x, y, z, w per point, relative to the nucleus.
std::vector<double> cosx_atom_grid(int Z, int level);
} // namespace grid

} // namespace kint
