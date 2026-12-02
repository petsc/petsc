#include <petsc/private/dmpleximpl.h> /*I   "petscdmplex.h"   I*/
#include <../src/sys/classes/viewer/impls/vtk/vtkvimpl.h>

// Copied from `Common/DataModel/vtkCellType.h` in the VTK library, changed from enum to #define
// Linear cells
#define VTK_EMPTY_CELL       0
#define VTK_VERTEX           1
#define VTK_POLY_VERTEX      2
#define VTK_LINE             3
#define VTK_POLY_LINE        4
#define VTK_TRIANGLE         5
#define VTK_TRIANGLE_STRIP   6
#define VTK_POLYGON          7
#define VTK_PIXEL            8
#define VTK_QUAD             9
#define VTK_TETRA            10
#define VTK_VOXEL            11
#define VTK_HEXAHEDRON       12
#define VTK_WEDGE            13
#define VTK_PYRAMID          14
#define VTK_PENTAGONAL_PRISM 15
#define VTK_HEXAGONAL_PRISM  16

// Quadratic, isoparametric cells
#define VTK_QUADRATIC_EDGE                   21
#define VTK_QUADRATIC_TRIANGLE               22
#define VTK_QUADRATIC_QUAD                   23
#define VTK_QUADRATIC_POLYGON                36
#define VTK_QUADRATIC_TETRA                  24
#define VTK_QUADRATIC_HEXAHEDRON             25
#define VTK_QUADRATIC_WEDGE                  26
#define VTK_QUADRATIC_PYRAMID                27
#define VTK_BIQUADRATIC_QUAD                 28
#define VTK_TRIQUADRATIC_HEXAHEDRON          29
#define VTK_TRIQUADRATIC_PYRAMID             37
#define VTK_QUADRATIC_LINEAR_QUAD            30
#define VTK_QUADRATIC_LINEAR_WEDGE           31
#define VTK_BIQUADRATIC_QUADRATIC_WEDGE      32
#define VTK_BIQUADRATIC_QUADRATIC_HEXAHEDRON 33
#define VTK_BIQUADRATIC_TRIANGLE             34

// Polyhedron cell (consisting of polygonal faces)
#define VTK_POLYHEDRON 42

PetscErrorCode DMPlexVTKGetCellType_Internal(DMPolytopeType dm_polytope, PetscInt closure_size, PetscInt *cellType)
{
  PetscFunctionBegin;
  switch (dm_polytope) {
  case DM_POLYTOPE_POINT:
    *cellType = VTK_VERTEX;
    break;
  case DM_POLYTOPE_POINT_PRISM_TENSOR:
  case DM_POLYTOPE_SEGMENT:
    switch (closure_size) {
    case 2:
      *cellType = VTK_LINE;
      break;
    case 3:
      *cellType = VTK_QUADRATIC_EDGE;
      break;
    default:
      goto unsupported_combo;
    }
    break;
  case DM_POLYTOPE_TRIANGLE:
    switch (closure_size) {
    case 3:
      *cellType = VTK_TRIANGLE;
      break;
    case 6:
      *cellType = VTK_QUADRATIC_TRIANGLE;
      break;
    default:
      goto unsupported_combo;
    }
    break;
  case DM_POLYTOPE_QUADRILATERAL:
  case DM_POLYTOPE_SEG_PRISM_TENSOR:
    switch (closure_size) {
    case 4:
      *cellType = VTK_QUAD;
      break;
    case 8:
      *cellType = VTK_QUADRATIC_QUAD;
      break;
    case 9:
      *cellType = VTK_BIQUADRATIC_QUAD;
      break;
    default:
      goto unsupported_combo;
    }
    break;
  case DM_POLYTOPE_NGON:
    *cellType = VTK_POLYGON;
    break;
  case DM_POLYTOPE_TETRAHEDRON:
    switch (closure_size) {
    case 4:
      *cellType = VTK_TETRA;
      break;
    case 10:
      *cellType = VTK_QUADRATIC_TETRA;
      break;
    default:
      goto unsupported_combo;
    }
    break;
  case DM_POLYTOPE_QUAD_PRISM_TENSOR:
  case DM_POLYTOPE_HEXAHEDRON:
    switch (closure_size) {
    case 8:
      *cellType = VTK_HEXAHEDRON;
      break;
    case 20:
      *cellType = VTK_QUADRATIC_HEXAHEDRON;
      break;
    case 27:
      *cellType = VTK_TRIQUADRATIC_HEXAHEDRON;
      break;
    default:
      goto unsupported_combo;
    }
    break;
  case DM_POLYTOPE_TRI_PRISM_TENSOR:
  case DM_POLYTOPE_TRI_PRISM:
    switch (closure_size) {
    case 6:
      *cellType = VTK_WEDGE;
      break;
    default:
      goto unsupported_combo;
    }
    break;
  case DM_POLYTOPE_PYRAMID:
    switch (closure_size) {
    case 5:
      *cellType = VTK_PYRAMID;
      break;
    case 13:
      *cellType = VTK_QUADRATIC_PYRAMID;
      break;
    case 19:
      *cellType = VTK_TRIQUADRATIC_PYRAMID;
      break;
    default:
      goto unsupported_combo;
    }
    break;
  default:
    goto unsupported_combo;
  }
  PetscFunctionReturn(PETSC_SUCCESS);

unsupported_combo:
  SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "No VTK cell type for %s with %" PetscInt_FMT " nodes", DMPolytopeTypes[dm_polytope], closure_size);
}

/*@
  DMPlexVTKWriteAll - Write a file containing all the fields that have been provided to the viewer

  Collective

  Input Parameters:
+ odm    - The `DMPLEX` specifying the mesh, passed as a `PetscObject`
- viewer - viewer of type `PETSCVIEWERVTK`

  Level: developer

  Note:
  This function is a callback used by the VTK viewer to actually write the file.
  The reason for this odd model is that the VTK file format does not provide any way to write one field at a time.
  Instead, metadata for the entire file needs to be available up-front before you can start writing the file.

.seealso: [](ch_unstructured), `DM`, `PETSCVIEWEREXODUSII`, `DMPLEX`, `PETSCVIEWERVTK`
@*/
PetscErrorCode DMPlexVTKWriteAll(PetscObject odm, PetscViewer viewer)
{
  DM dm = (DM)odm;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  PetscValidHeaderSpecificType(viewer, PETSC_VIEWER_CLASSID, 2, PETSCVIEWERVTK);
  switch (viewer->format) {
  case PETSC_VIEWER_DEFAULT:
  case PETSC_VIEWER_VTK_VTU:
    PetscCall(DMPlexVTKWriteAll_VTU(dm, viewer));
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)dm), PETSC_ERR_SUP, "No support for format '%s'", PetscViewerFormats[viewer->format]);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
