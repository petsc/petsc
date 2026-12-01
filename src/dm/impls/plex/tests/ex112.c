static char help[] = "Create a polygonal grid (of a soccer ball) in parallel\n";

#include "soccer_ball_mesh.h"
#include <petscdmplex.h>
#include <petscsection.h>

int main(int argc, char **argv)
{
  DM           dm, dm_interp;
  PetscLayout  vertex_map, cell_map;
  PetscSection my_cellSection;
  PetscInt     my_numvertex, my_numcell;
  PetscInt     my_cellStart, my_cellEnd, my_vertexStart;
  PetscInt     my_connectivity_offset;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));

  PetscCall(PetscLayoutCreateFromSizes(PETSC_COMM_WORLD, PETSC_DECIDE, num_cells, 1, &cell_map));
  PetscCall(PetscLayoutCreateFromSizes(PETSC_COMM_WORLD, PETSC_DECIDE, num_vertices, 1, &vertex_map));
  PetscCall(PetscLayoutGetLocalSize(cell_map, &my_numcell));
  PetscCall(PetscLayoutGetLocalSize(vertex_map, &my_numvertex));
  PetscCall(PetscLayoutGetRange(cell_map, &my_cellStart, &my_cellEnd));
  PetscCall(PetscLayoutGetRange(vertex_map, &my_vertexStart, NULL));
  PetscCall(PetscLayoutDestroy(&cell_map));
  PetscCall(PetscLayoutDestroy(&vertex_map));

  { // Generate section for the entire mesh so we can get the offset into the connectivity array for the local part
    PetscSection cellSectionTotal;

    PetscCall(PetscSectionCreate(PETSC_COMM_WORLD, &cellSectionTotal));
    PetscCall(PetscSectionSetChart(cellSectionTotal, 0, num_cells));
    for (PetscInt p = 0; p < num_cells; p++) {
      PetscCall(PetscSectionSetDof(cellSectionTotal, p, vertices_per_cell[p]));
    }
    PetscCall(PetscSectionSetUp(cellSectionTotal));
    PetscCall(PetscSectionGetOffset(cellSectionTotal, my_cellStart, &my_connectivity_offset));
    PetscCall(PetscSectionDestroy(&cellSectionTotal));
  }

  // Make section for just the local connectivity
  PetscCall(PetscSectionCreate(PETSC_COMM_SELF, &my_cellSection));
  PetscCall(PetscSectionSetChart(my_cellSection, 0, my_numcell));
  for (PetscInt pTotal = my_cellStart, my_p = 0; pTotal < my_cellEnd; pTotal++, my_p++) {
    PetscCall(PetscSectionSetDof(my_cellSection, my_p, vertices_per_cell[pTotal]));
  }
  PetscCall(PetscSectionSetUp(my_cellSection));

  PetscCall(DMPlexCreateFromCellSectionParallel(PETSC_COMM_WORLD, 2, my_numcell, my_numvertex, PETSC_DECIDE, my_cellSection, PETSC_FALSE, &connectivity[my_connectivity_offset], 3, &coords[my_vertexStart * 3], NULL, NULL, &dm));

  { // We must manually set cell type to be NGON
    PetscInt cStart, cEnd;

    PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
    for (PetscInt c = cStart; c < cEnd; c++) {
      PetscCall(DMPlexSetCellType(dm, c, DM_POLYTOPE_NGON));
    }
  }

  PetscCall(DMPlexInterpolate(dm, &dm_interp));
  PetscCall(PetscObjectSetName((PetscObject)dm_interp, "dm_interp"));
  PetscCall(DMViewFromOptions(dm_interp, NULL, "-dm_view_interp"));
  PetscCall(DMSetFromOptions(dm_interp));

  {
    PetscInt        num_params;
    const PetscInt *params;

    PetscCall(DMPlexGetPolytopeParameterizations(dm_interp, DM_POLYTOPE_NGON, &num_params, &params));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Ngon Parameterizations:\n"));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "[rank] index: param count\n"));
    PetscCall(PetscIntViewNumColumns(2 * num_params, 2, params, PETSC_VIEWER_STDOUT_WORLD));
    PetscCall(DMPlexRestorePolytopeParameterizations(dm_interp, DM_POLYTOPE_NGON, &num_params, &params));
  }

  PetscCall(PetscSectionDestroy(&my_cellSection));
  PetscCall(DMDestroy(&dm));
  PetscCall(DMDestroy(&dm_interp));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    suffix: 0
    nsize: 3
    args: -dm_view_interp -dm_plex_check_interface_cones -petscpartitioner_type simple

  test:
    suffix: vtu
    nsize: 3
    args: -dm_view_interp vtk:ex112.vtu -petscpartitioner_type simple

TEST*/
