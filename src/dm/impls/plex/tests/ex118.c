static char help[] = "Tests replacing and copying the PetscDS of a discretized mesh\n\n";

/*
  -test_region_ds  the PetscDS of a mesh can be replaced with DMSetRegionDS() and the caller's reference destroyed
  -test_natural_bc register the boundary term f0 = -n on the mesh, copy the PetscDS to the refined mesh with
                   PetscDSCopy(), and check that the residual with f1 = I vanishes at every node
*/

#include <petscdmplex.h>
#include <petscds.h>

typedef struct {
  PetscBool regionDS, naturalBC;
} AppCtx;

static PetscErrorCode ProcessOptions(MPI_Comm comm, AppCtx *options)
{
  PetscFunctionBeginUser;
  options->regionDS  = PETSC_FALSE;
  options->naturalBC = PETSC_FALSE;
  PetscOptionsBegin(comm, "", "PetscDS and boundary integration options", "DMPLEX");
  PetscCall(PetscOptionsBool("-test_region_ds", "Test replacing the PetscDS of a mesh", "ex118.c", options->regionDS, &options->regionDS, NULL));
  PetscCall(PetscOptionsBool("-test_natural_bc", "Test a natural boundary condition with a copied PetscDS", "ex118.c", options->naturalBC, &options->naturalBC, NULL));
  PetscOptionsEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateMesh(MPI_Comm comm, DM *dm)
{
  PetscFunctionBeginUser;
  PetscCall(DMCreate(comm, dm));
  PetscCall(DMSetType(*dm, DMPLEX));
  PetscCall(DMSetFromOptions(*dm));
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

int main(int argc, char **argv)
{
  DM     dm;
  AppCtx user;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(ProcessOptions(PETSC_COMM_WORLD, &user));
  PetscCall(CreateMesh(PETSC_COMM_WORLD, &dm));
  if (user.regionDS == PETSC_TRUE) PetscCall(TestRegionDS(dm));
  if (user.naturalBC == PETSC_TRUE) PetscCall(TestNaturalBoundaryCopy(dm));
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

TEST*/
