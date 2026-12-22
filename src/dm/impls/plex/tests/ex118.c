static char help[] = "Tests replacing and copying the PetscDS of a discretized mesh, and boundary integrals\n\n";

/*
  -test_region_ds  the PetscDS of a mesh can be replaced with DMSetRegionDS() and the caller's reference destroyed
  -test_natural_bc register the boundary term f0 = -n on the mesh, copy the PetscDS to the refined mesh with
                   PetscDSCopy(), and check that the residual with f1 = I vanishes at every node
  -test_bd_aux     int_Gamma a n_0 dS = int_Omega da/dx_0 dV for an auxiliary field a = 1 + x_0 + x_1
  -test_bd_curved  int_Gamma x_0 n_0 dS = |Omega|
  -test_bd_orient  int_Gamma a x_0 n_0 dS = int_Omega (a + x_0 da/dx_0) dV for the auxiliary field a = 1 + x_0 + x_1
  -test_bd_cell_geometry int_Gamma grad(a) . n dS = 0 for the auxiliary field a = 1 + x_0 + x_1
  -face_orientation o    reorient every boundary face by o before running the tests
*/

#include <petscdmplex.h>
#include <petscds.h>

typedef struct {
  PetscBool regionDS, naturalBC, bdAux, bdCurved, bdOrient, bdCellGeometry;
  PetscInt  faceOrientation;
} AppCtx;

static PetscErrorCode ProcessOptions(MPI_Comm comm, AppCtx *options)
{
  PetscFunctionBeginUser;
  options->regionDS        = PETSC_FALSE;
  options->naturalBC       = PETSC_FALSE;
  options->bdAux           = PETSC_FALSE;
  options->bdCurved        = PETSC_FALSE;
  options->bdOrient        = PETSC_FALSE;
  options->bdCellGeometry  = PETSC_FALSE;
  options->faceOrientation = 0;
  PetscOptionsBegin(comm, "", "PetscDS and boundary integration options", "DMPLEX");
  PetscCall(PetscOptionsBool("-test_region_ds", "Test replacing the PetscDS of a mesh", "ex118.c", options->regionDS, &options->regionDS, NULL));
  PetscCall(PetscOptionsBool("-test_natural_bc", "Test a natural boundary condition with a copied PetscDS", "ex118.c", options->naturalBC, &options->naturalBC, NULL));
  PetscCall(PetscOptionsBool("-test_bd_aux", "Test a boundary integral of an auxiliary field", "ex118.c", options->bdAux, &options->bdAux, NULL));
  PetscCall(PetscOptionsBool("-test_bd_curved", "Test a boundary integral over curved faces", "ex118.c", options->bdCurved, &options->bdCurved, NULL));
  PetscCall(PetscOptionsBool("-test_bd_orient", "Test a boundary integral on reoriented faces", "ex118.c", options->bdOrient, &options->bdOrient, NULL));
  PetscCall(PetscOptionsInt("-face_orientation", "Orientation applied to every boundary face", "ex118.c", options->faceOrientation, &options->faceOrientation, NULL));
  PetscCall(PetscOptionsBool("-test_bd_cell_geometry", "Test a boundary integral of a gradient", "ex118.c", options->bdCellGeometry, &options->bdCellGeometry, NULL));
  PetscOptionsEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateMesh(MPI_Comm comm, AppCtx *user, DM *dm)
{
  PetscFunctionBeginUser;
  PetscCall(DMCreate(comm, dm));
  PetscCall(DMSetType(*dm, DMPLEX));
  PetscCall(DMSetFromOptions(*dm));
  if (user->faceOrientation != 0) {
    DMLabel         label;
    IS              faceIS;
    const PetscInt *faces;
    PetscInt        dim, Nface;

    PetscCall(DMGetDimension(*dm, &dim));
    PetscCall(DMGetLabel(*dm, "Face Sets", &label));
    PetscCall(DMGetStratumIS(*dm, "depth", dim - 1, &faceIS));
    PetscCall(ISGetLocalSize(faceIS, &Nface));
    PetscCall(ISGetIndices(faceIS, &faces));
    for (PetscInt f = 0; f < Nface; ++f) {
      PetscInt val;

      PetscCall(DMLabelGetValue(label, faces[f], &val));
      if (val >= 0) PetscCall(DMPlexOrientPoint(*dm, faces[f], user->faceOrientation));
    }
    PetscCall(ISRestoreIndices(faceIS, &faces));
    PetscCall(ISDestroy(&faceIS));
  }
  PetscCall(DMViewFromOptions(*dm, NULL, "-dm_view"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Replace the PetscDS of a discretized mesh by a copy and destroy the caller's reference. The mesh keeps its own.
static PetscErrorCode TestRegionDS(DM dm)
{
  DM       dmF;
  PetscFE  fe;
  PetscDS  ds, dsNew;
  Vec      u;
  PetscInt dim, Nf, n;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMClone(dm, &dmF));
  PetscCall(PetscFECreateLagrange(PETSC_COMM_SELF, dim, dim, PETSC_FALSE, 1, 4, &fe));
  PetscCall(DMSetField(dmF, 0, NULL, (PetscObject)fe));
  PetscCall(DMCreateDS(dmF));
  PetscCall(DMGetDS(dmF, &ds));
  PetscCall(PetscDSCreate(PetscObjectComm((PetscObject)dm), &dsNew));
  PetscCall(PetscDSCopy(ds, PETSC_DETERMINE, PETSC_DETERMINE, dmF, dsNew));
  PetscCall(DMSetRegionDS(dmF, NULL, NULL, dsNew, NULL));
  PetscCall(PetscDSDestroy(&dsNew));
  PetscCall(DMGetDS(dmF, &ds));
  PetscCall(PetscDSGetNumFields(ds, &Nf));
  PetscCheck(Nf == 1, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The replaced PetscDS has %" PetscInt_FMT " fields, not 1", Nf);
  PetscCall(DMCreateGlobalVector(dmF, &u));
  PetscCall(VecGetSize(u, &n));
  PetscCheck(n > 0, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The global vector is empty");
  PetscCall(VecDestroy(&u));
  PetscCall(PetscFEDestroy(&fe));
  PetscCall(DMDestroy(&dmF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static void f1_identity(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f1[])
{
  for (PetscInt i = 0; i < dim; ++i)
    for (PetscInt j = 0; j < dim; ++j) f1[i * dim + j] = i == j ? 1.0 : 0.0;
}

static void f0_bd_minus_n(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], const PetscReal n[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f0[])
{
  for (PetscInt i = 0; i < dim; ++i) f0[i] = -n[i];
}

// The residual of f1 = I with boundary term -n vanishes when PetscDSCopy() moves the term to the label of the refined mesh
static PetscErrorCode TestNaturalBoundaryCopy(DM dm)
{
  DM            dmF, dmR;
  PetscFE       fe;
  PetscDS       ds, dsR;
  PetscWeakForm wf;
  PetscFormKey  key = {NULL, 0, 0, 0};
  DMLabel       label;
  IS            cellIS;
  Vec           locX, locF, F;
  PetscInt      dim, ids[6] = {1, 2, 3, 4, 5, 6}, bd;
  PetscReal     fmax;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMClone(dm, &dmF));
  PetscCall(PetscFECreateLagrange(PETSC_COMM_SELF, dim, dim, PETSC_FALSE, 1, 4, &fe));
  PetscCall(DMSetField(dmF, 0, NULL, (PetscObject)fe));
  PetscCall(DMCreateDS(dmF));
  PetscCall(DMGetDS(dmF, &ds));
  PetscCall(PetscDSSetResidual(ds, 0, NULL, f1_identity));
  PetscCall(DMGetLabel(dmF, "Face Sets", &label));
  PetscCall(DMAddBoundary(dmF, DM_BC_NATURAL, "boundary", label, 2 * dim, ids, 0, 0, NULL, NULL, NULL, NULL, &bd));
  PetscCall(PetscDSGetBoundary(ds, bd, &wf, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL));
  for (PetscInt i = 0; i < 2 * dim; ++i) PetscCall(PetscWeakFormSetIndexBdResidual(wf, label, ids[i], 0, 0, 0, f0_bd_minus_n, 0, NULL));
  PetscCall(DMRefine(dmF, PetscObjectComm((PetscObject)dm), &dmR));
  PetscCall(PetscDSCreate(PetscObjectComm((PetscObject)dm), &dsR));
  PetscCall(PetscDSCopy(ds, PETSC_DETERMINE, PETSC_DETERMINE, dmR, dsR));
  PetscCall(DMSetRegionDS(dmR, NULL, NULL, dsR, NULL));
  PetscCall(PetscDSDestroy(&dsR));
  PetscCall(DMGetLocalVector(dmR, &locX));
  PetscCall(DMGetLocalVector(dmR, &locF));
  PetscCall(VecSet(locX, 0.0));
  PetscCall(VecSet(locF, 0.0));
  PetscCall(DMPlexInsertBoundaryValues(dmR, PETSC_TRUE, locX, 0.0, NULL, NULL, NULL));
  PetscCall(DMGetStratumIS(dmR, "depth", dim, &cellIS));
  PetscCall(DMPlexComputeResidualByKey(dmR, key, cellIS, PETSC_MIN_REAL, locX, NULL, 0.0, locF, NULL));
  PetscCall(ISDestroy(&cellIS));
  PetscCall(DMGetGlobalVector(dmR, &F));
  PetscCall(VecSet(F, 0.0));
  PetscCall(DMLocalToGlobal(dmR, locF, ADD_VALUES, F));
  PetscCall(VecNorm(F, NORM_INFINITY, &fmax));
  PetscCall(DMRestoreGlobalVector(dmR, &F));
  PetscCheck(fmax < PETSC_SMALL, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Residual of the divergence identity is %g but should vanish", (double)fmax);
  PetscCall(DMRestoreLocalVector(dmR, &locX));
  PetscCall(DMRestoreLocalVector(dmR, &locF));
  PetscCall(PetscFEDestroy(&fe));
  PetscCall(DMDestroy(&dmR));
  PetscCall(DMDestroy(&dmF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode aux_func(PetscInt dim, PetscReal time, const PetscReal x[], PetscInt Nc, PetscScalar *u, PetscCtx ctx)
{
  PetscFunctionBeginUser;
  u[0] = 1.0 + x[0] + x[1];
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Scalar Q1 field dmF and auxiliary field a = 1 + x_0 + x_1 on clones of dm
static PetscErrorCode CreateFieldWithAux(DM dm, DM *dmF)
{
  PetscSimplePointFn *afuncs[1] = {aux_func};
  DM                  dmA;
  PetscFE             fe, feA;
  Vec                 locA;
  PetscInt            dim;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMClone(dm, dmF));
  PetscCall(PetscFECreateLagrange(PETSC_COMM_SELF, dim, 1, PETSC_FALSE, 1, 4, &fe));
  PetscCall(DMSetField(*dmF, 0, NULL, (PetscObject)fe));
  PetscCall(DMCreateDS(*dmF));
  PetscCall(DMClone(dm, &dmA));
  PetscCall(PetscFECreateLagrange(PETSC_COMM_SELF, dim, 1, PETSC_FALSE, 1, 4, &feA));
  PetscCall(DMSetField(dmA, 0, NULL, (PetscObject)feA));
  PetscCall(DMCreateDS(dmA));
  PetscCall(DMCreateLocalVector(dmA, &locA));
  PetscCall(DMProjectFunctionLocal(dmA, 0.0, afuncs, NULL, INSERT_ALL_VALUES, locA));
  PetscCall(DMSetAuxiliaryVec(*dmF, NULL, 0, 0, locA));
  PetscCall(VecDestroy(&locA));
  PetscCall(PetscFEDestroy(&fe));
  PetscCall(PetscFEDestroy(&feA));
  PetscCall(DMDestroy(&dmA));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Integral over all boundary faces of the box (Face Sets 1 to 2 dim), summed over processes
static PetscErrorCode BoundaryIntegral(DM dmF, PetscBdPointFn *func, PetscScalar *bd)
{
  PetscBdPointFn *funcs[1] = {func};
  DMLabel         label;
  Vec             u;
  PetscInt        dim, ids[6] = {1, 2, 3, 4, 5, 6};

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dmF, &dim));
  PetscCall(DMGetLabel(dmF, "Face Sets", &label));
  PetscCall(DMGetGlobalVector(dmF, &u));
  PetscCall(VecSet(u, 0.0));
  PetscCall(DMPlexComputeBdIntegral(dmF, u, label, 2 * dim, ids, funcs, bd, NULL));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, bd, 1, MPIU_SCALAR, MPIU_SUM, PetscObjectComm((PetscObject)dmF))); // bd is the local part
  PetscCall(DMRestoreGlobalVector(dmF, &u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VolumeIntegral(DM dmF, PetscPointFn *func, PetscScalar *vol)
{
  PetscDS ds;
  Vec     u;

  PetscFunctionBeginUser;
  PetscCall(DMGetDS(dmF, &ds));
  PetscCall(PetscDSSetObjective(ds, 0, func));
  PetscCall(DMGetGlobalVector(dmF, &u));
  PetscCall(VecSet(u, 0.0));
  PetscCall(DMPlexComputeIntegralFEM(dmF, u, vol, NULL));
  PetscCall(DMRestoreGlobalVector(dmF, &u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static void bd_a_n0(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], const PetscReal n[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f[])
{
  f[0] = a[aOff[0]] * n[0];
}

static void vol_da_dx0(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f[])
{
  f[0] = a_x[aOff_x[0] + 0];
}

// int_Gamma a n_0 dS = int_Omega da/dx_0 dV, which uses the values of the auxiliary field on every boundary face
static PetscErrorCode TestBdIntegralAux(DM dm)
{
  DM          dmF;
  PetscScalar bd, vol;

  PetscFunctionBeginUser;
  PetscCall(CreateFieldWithAux(dm, &dmF));
  PetscCall(VolumeIntegral(dmF, vol_da_dx0, &vol));
  PetscCall(BoundaryIntegral(dmF, bd_a_n0, &bd));
  PetscCheck(PetscAbsScalar(bd - vol) < PETSC_SMALL * PetscAbsScalar(vol), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Boundary integral %g differs from volume integral %g", (double)PetscRealPart(bd), (double)PetscRealPart(vol));
  PetscCall(DMDestroy(&dmF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static void bd_x0_n0(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], const PetscReal n[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f[])
{
  f[0] = x[0] * n[0];
}

static void vol_one(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f[])
{
  f[0] = 1.0;
}

// int_Gamma x_0 n_0 dS = |Omega|, which depends only on the geometry of the boundary faces
static PetscErrorCode TestBdIntegralCurved(DM dm)
{
  DM          dmF;
  PetscScalar bd, vol;

  PetscFunctionBeginUser;
  PetscCall(CreateFieldWithAux(dm, &dmF));
  PetscCall(VolumeIntegral(dmF, vol_one, &vol));
  PetscCall(BoundaryIntegral(dmF, bd_x0_n0, &bd));
  PetscCheck(PetscAbsScalar(bd - vol) < PETSC_SMALL * PetscAbsScalar(vol), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Boundary integral %g differs from the volume %g", (double)PetscRealPart(bd), (double)PetscRealPart(vol));
  PetscCall(DMDestroy(&dmF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static void bd_a_x0_n0(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], const PetscReal n[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f[])
{
  f[0] = a[aOff[0]] * x[0] * n[0];
}

static void vol_d_a_x0_dx0(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f[])
{
  f[0] = a[aOff[0]] + x[0] * a_x[aOff_x[0] + 0];
}

/* int_Gamma a x_0 n_0 dS = int_Omega (a + x_0 da/dx_0) dV. The integrand multiplies the auxiliary field, evaluated at the
   face tabulation points of the cell, by the coordinates of the face quadrature points, so the two sets of points must be
   matched for every orientation of the face in its cell */
static PetscErrorCode TestBdIntegralOrientation(DM dm)
{
  DM          dmF;
  PetscScalar bd, vol;

  PetscFunctionBeginUser;
  PetscCall(CreateFieldWithAux(dm, &dmF));
  PetscCall(VolumeIntegral(dmF, vol_d_a_x0_dx0, &vol));
  PetscCall(BoundaryIntegral(dmF, bd_a_x0_n0, &bd));
  PetscCheck(PetscAbsScalar(bd - vol) < PETSC_SMALL * PetscAbsScalar(vol), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Boundary integral %g differs from volume integral %g", (double)PetscRealPart(bd), (double)PetscRealPart(vol));
  PetscCall(DMDestroy(&dmF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static void bd_grad_a_n(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], const PetscReal n[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f[])
{
  f[0] = 0.0;
  for (PetscInt d = 0; d < dim; ++d) f[0] += a_x[aOff_x[0] + d] * n[d];
}

/* int_Gamma grad(a) . n dS = 0 for a linear a (constant gradient, closed surface). The gradient on a face is pushed
   forward with the Jacobian of the supporting cell, and evaluated at the face quadrature points. This Jacobian varies
   over the face for a non-affine cell even when the face itself is affine */
static PetscErrorCode TestBdIntegralCellGeometry(DM dm)
{
  DM          dmF;
  PetscScalar bd;

  PetscFunctionBeginUser;
  PetscCall(CreateFieldWithAux(dm, &dmF));
  PetscCall(BoundaryIntegral(dmF, bd_grad_a_n, &bd));
  PetscCheck(PetscAbsScalar(bd) < PETSC_SMALL, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Flux of a constant gradient through the closed boundary is %g. It should vanish.", (double)PetscRealPart(bd));
  PetscCall(DMDestroy(&dmF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM     dm;
  AppCtx user;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(ProcessOptions(PETSC_COMM_WORLD, &user));
  PetscCall(CreateMesh(PETSC_COMM_WORLD, &user, &dm));
  if (user.regionDS == PETSC_TRUE) PetscCall(TestRegionDS(dm));
  if (user.naturalBC == PETSC_TRUE) PetscCall(TestNaturalBoundaryCopy(dm));
  if (user.bdAux == PETSC_TRUE) PetscCall(TestBdIntegralAux(dm));
  if (user.bdCurved == PETSC_TRUE) PetscCall(TestBdIntegralCurved(dm));
  if (user.bdOrient == PETSC_TRUE) PetscCall(TestBdIntegralOrientation(dm));
  if (user.bdCellGeometry == PETSC_TRUE) PetscCall(TestBdIntegralCellGeometry(dm));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  testset:
    args: -dm_plex_simplex 0
    output_file: output/empty.out

    test:
      suffix: region_ds_quad
      args: -test_region_ds -dm_plex_dim 2 -dm_plex_box_faces 3,2

    test:
      suffix: natural_bc_hex
      args: -test_natural_bc -dm_plex_dim 3 -dm_plex_box_faces 3,2,2

    test:
      suffix: natural_bc_quad
      args: -test_natural_bc -dm_plex_dim 2 -dm_plex_box_faces 3,2

    test:
      suffix: bd_aux_hex
      args: -test_bd_aux -dm_plex_dim 3 -dm_plex_box_faces 3,2,2

    test:
      suffix: bd_aux_quad
      args: -test_bd_aux -dm_plex_dim 2 -dm_plex_box_faces 4,3

  testset:
    args: -dm_plex_simplex 0 -dm_coord_remap -dm_coord_map flare
    output_file: output/empty.out

    test:
      suffix: natural_bc_flare_hex
      args: -test_natural_bc -dm_plex_dim 3 -dm_plex_box_faces 3,2,2 -dm_plex_box_lower 1,0,0 -dm_plex_box_upper 2,1,1

    test:
      suffix: natural_bc_flare_hex_par
      nsize: 2
      args: -test_natural_bc -dm_plex_dim 3 -dm_plex_box_faces 4,2,2 -dm_plex_box_lower 1,0,0 -dm_plex_box_upper 2,1,1 -petscpartitioner_type simple

    test:
      suffix: bd_curved_hex
      args: -test_bd_curved -dm_plex_dim 3 -dm_plex_box_faces 3,2,2 -dm_plex_box_lower 1,0,0 -dm_plex_box_upper 2,1,1

    test:
      suffix: bd_orient_hex
      args: -test_bd_orient -dm_plex_dim 3 -dm_plex_box_faces 3,2,2 -dm_plex_box_lower 1,0,0 -dm_plex_box_upper 2,1,1 -face_orientation {{0 -1 1 3}separate output}

    test:
      suffix: bd_orient_quad
      args: -test_bd_orient -dm_plex_dim 2 -dm_plex_box_faces 3,2 -dm_plex_box_lower 1,0 -dm_plex_box_upper 2,1 -face_orientation {{0 -1}separate output}

    test:
      suffix: bd_cell_geometry_quad
      args: -test_bd_cell_geometry -dm_plex_dim 2 -dm_plex_box_faces 3,2 -dm_plex_box_lower 1,0 -dm_plex_box_upper 2,1

    test:
      suffix: bd_cell_geometry_hex
      args: -test_bd_cell_geometry -dm_plex_dim 3 -dm_plex_box_faces 3,2,2 -dm_plex_box_lower 1,0,0 -dm_plex_box_upper 2,1,1 -face_orientation {{0 1 -2}separate output}

TEST*/
