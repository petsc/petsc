#include <petsc/private/pcbddcimpl.h> /*I "petscpc.h" I*/ /* header file for Fortran wrappers */
#include <petsc/private/pcbddcprivateimpl.h>
#include <petscblaslapack.h>

static PetscBool PCBDDCPackageInitialized = PETSC_FALSE;

static PetscBool  cited      = PETSC_FALSE;
static const char citation[] = "@article{ZampiniPCBDDC,\n"
                               "author = {Stefano Zampini},\n"
                               "title = {{PCBDDC}: A Class of Robust Dual-Primal Methods in {PETS}c},\n"
                               "journal = {SIAM Journal on Scientific Computing},\n"
                               "volume = {38},\n"
                               "number = {5},\n"
                               "pages = {S282-S306},\n"
                               "year = {2016},\n"
                               "doi = {10.1137/15M1025785},\n"
                               "URL = {http://dx.doi.org/10.1137/15M1025785},\n"
                               "eprint = {http://dx.doi.org/10.1137/15M1025785}\n"
                               "}\n";

PetscLogEvent PC_BDDC_Topology[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_LocalSolvers[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_LocalWork[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_CorrectionSetUp[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_ApproxSetUp[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_ApproxApply[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_CoarseSetUp[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_CoarseSolver[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_AdaptiveSetUp[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_Scaling[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_Schurs[PETSC_PCBDDC_MAXLEVELS];
PetscLogEvent PC_BDDC_Solves[PETSC_PCBDDC_MAXLEVELS][3];

const char *const PCBDDCInterfaceExtTypes[] = {"DIRICHLET", "LUMP", "PCBDDCInterfaceExtType", "PC_BDDC_INTERFACE_EXT_", NULL};

static PetscErrorCode PCApply_BDDC(PC, Vec, Vec);

static PetscErrorCode PCSetFromOptions_BDDC(PC pc, PetscOptionItems PetscOptionsObject)
{
  PC_BDDC  *pcbddc = (PC_BDDC *)pc->data;
  PetscInt  nt, i, load_version = PETSC_DECIDE;
  char      load[PETSC_MAX_PATH_LEN] = {'\0'};
  PetscBool flg;

  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "BDDC options");
  /* Load customization from binary file (debugging) */
  PetscCall(PetscOptionsString("-pc_bddc_load", "Load customization from file (intended for debug)", "none", load, load, sizeof(load), &flg));
  PetscCall(PetscOptionsInt("-pc_bddc_load_version", "Version of the customization file to load", "none", load_version, &load_version, NULL));
  if (flg == PETSC_TRUE) {
    size_t len;

    PetscCall(PetscStrlen(load, &len));
    PetscCall(PCBDDCLoadCustomization(pc, len ? load : NULL, load_version));
  }
  /* Verbose debugging */
  PetscCall(PetscOptionsInt("-pc_bddc_check_level", "Verbose output for PCBDDC (intended for debug)", "none", pcbddc->dbg_flag, &pcbddc->dbg_flag, NULL));
  /* Approximate solvers */
  PetscCall(PetscOptionsEnum("-pc_bddc_interface_ext_type", "Use DIRICHLET or LUMP to extend interface corrections to interior", "PCBDDCInterfaceExtType", PCBDDCInterfaceExtTypes, (PetscEnum)pcbddc->interface_extension, (PetscEnum *)&pcbddc->interface_extension, NULL));
  if (pcbddc->interface_extension == PC_BDDC_INTERFACE_EXT_DIRICHLET) {
    PetscCall(PetscOptionsBool("-pc_bddc_dirichlet_approximate", "Inform PCBDDC that we are using approximate Dirichlet solvers", "none", pcbddc->NullSpace_corr[0], &pcbddc->NullSpace_corr[0], NULL));
    PetscCall(PetscOptionsBool("-pc_bddc_dirichlet_approximate_scale", "Inform PCBDDC that we need to scale the Dirichlet solve", "none", pcbddc->NullSpace_corr[1], &pcbddc->NullSpace_corr[1], NULL));
  } else {
    /* This flag is needed/implied by lumping */
    pcbddc->switch_static = PETSC_TRUE;
  }
  PetscCall(PetscOptionsBool("-pc_bddc_neumann_approximate", "Inform PCBDDC that we are using approximate Neumann solvers", "none", pcbddc->NullSpace_corr[2], &pcbddc->NullSpace_corr[2], NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_neumann_approximate_scale", "Inform PCBDDC that we need to scale the Neumann solve", "none", pcbddc->NullSpace_corr[3], &pcbddc->NullSpace_corr[3], NULL));
  /* Primal space customization */
  PetscCall(PetscOptionsBool("-pc_bddc_use_local_mat_graph", "Use or not adjacency graph of local mat for interface analysis", "none", pcbddc->use_local_adj, &pcbddc->use_local_adj, NULL));
  PetscCall(PetscOptionsInt("-pc_bddc_local_mat_graph_square", "Square adjacency graph of local mat for interface analysis", "none", pcbddc->local_adj_square, &pcbddc->local_adj_square, NULL));
  PetscCall(PetscOptionsInt("-pc_bddc_graph_maxcount", "Maximum number of shared subdomains for a connected component", "none", pcbddc->graphmaxcount, &pcbddc->graphmaxcount, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_corner_selection", "Activates face-based corner selection", "none", pcbddc->corner_selection, &pcbddc->corner_selection, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_use_vertices", "Use or not corner dofs in coarse space", "none", pcbddc->use_vertices, &pcbddc->use_vertices, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_use_edges", "Use or not edge constraints in coarse space", "none", pcbddc->use_edges, &pcbddc->use_edges, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_use_faces", "Use or not face constraints in coarse space", "none", pcbddc->use_faces, &pcbddc->use_faces, NULL));
  PetscCall(PetscOptionsInt("-pc_bddc_vertex_size", "Connected components smaller or equal to vertex size will be considered as primal vertices", "none", pcbddc->vertex_size, &pcbddc->vertex_size, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_use_nnsp", "Use near null space attached to the matrix to compute constraints", "none", pcbddc->use_nnsp, &pcbddc->use_nnsp, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_use_nnsp_true", "Use near null space attached to the matrix to compute constraints as is", "none", pcbddc->use_nnsp_true, &pcbddc->use_nnsp_true, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_use_qr_single", "Use QR factorization for single constraints on cc (QR is always used when multiple constraints are present)", "none", pcbddc->use_qr_single, &pcbddc->use_qr_single, NULL));
  /* Change of basis */
  PetscCall(PetscOptionsBool("-pc_bddc_use_change_of_basis", "Use or not internal change of basis on local edge nodes", "none", pcbddc->use_change_of_basis, &pcbddc->use_change_of_basis, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_use_change_on_faces", "Use or not internal change of basis on local face nodes", "none", pcbddc->use_change_on_faces, &pcbddc->use_change_on_faces, NULL));
  if (pcbddc->use_change_of_basis == PETSC_FALSE) pcbddc->use_change_on_faces = PETSC_FALSE;
  /* Switch between M_2 (default) and M_3 preconditioners (as defined by C. Dohrmann in the ref. article) */
  PetscCall(PetscOptionsBool("-pc_bddc_switch_static", "Switch on static condensation ops around the interface preconditioner", "none", pcbddc->switch_static, &pcbddc->switch_static, NULL));
  PetscCall(PetscOptionsInt("-pc_bddc_coarse_eqs_per_proc", "Target number of equations per process for coarse problem redistribution (significant only at the coarsest level)", "none", pcbddc->coarse_eqs_per_proc, &pcbddc->coarse_eqs_per_proc, NULL));
  i = pcbddc->coarsening_ratio;
  PetscCall(PetscOptionsInt("-pc_bddc_coarsening_ratio", "Set coarsening ratio used in multilevel coarsening", "PCBDDCSetCoarseningRatio", i, &i, NULL));
  PetscCall(PCBDDCSetCoarseningRatio(pc, i));
  i = pcbddc->max_levels;
  PetscCall(PetscOptionsInt("-pc_bddc_levels", "Set maximum number of levels for multilevel", "PCBDDCSetLevels", i, &i, NULL));
  PetscCall(PCBDDCSetLevels(pc, i));
  PetscCall(PetscOptionsInt("-pc_bddc_coarse_eqs_limit", "Set maximum number of equations on coarsest grid to aim for", "none", pcbddc->coarse_eqs_limit, &pcbddc->coarse_eqs_limit, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_use_coarse_estimates", "Use estimated eigenvalues for coarse problem", "none", pcbddc->use_coarse_estimates, &pcbddc->use_coarse_estimates, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_use_deluxe_scaling", "Use deluxe scaling for BDDC", "none", pcbddc->use_deluxe_scaling, &pcbddc->use_deluxe_scaling, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_schur_rebuild", "Whether or not the interface graph for Schur principal minors has to be rebuilt (i.e. define the interface without any adjacency)", "none", pcbddc->sub_schurs_rebuild, &pcbddc->sub_schurs_rebuild, NULL));
  PetscCall(PetscOptionsInt("-pc_bddc_schur_layers", "Number of dofs' layers for the computation of principal minors (i.e. -1 uses all dofs)", "none", pcbddc->sub_schurs_layers, &pcbddc->sub_schurs_layers, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_schur_use_useradj", "Whether or not the CSR graph specified by the user should be used for computing successive layers (default is to use adj of local mat)", "none", pcbddc->sub_schurs_use_useradj, &pcbddc->sub_schurs_use_useradj, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_schur_exact", "Whether or not to use the exact Schur complement instead of the reduced one (which excludes size 1 cc)", "none", pcbddc->sub_schurs_exact_schur, &pcbddc->sub_schurs_exact_schur, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_deluxe_zerorows", "Zero rows and columns of deluxe operators associated with primal dofs", "none", pcbddc->deluxe_zerorows, &pcbddc->deluxe_zerorows, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_deluxe_singlemat", "Collapse deluxe operators", "none", pcbddc->deluxe_singlemat, &pcbddc->deluxe_singlemat, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_adaptive_userdefined", "Use user-defined constraints (should be attached via MatSetNearNullSpace to pmat) in addition to those adaptively generated", "none", pcbddc->adaptive_userdefined, &pcbddc->adaptive_userdefined, NULL));
  nt = 2;
  PetscCall(PetscOptionsRealArray("-pc_bddc_adaptive_threshold", "Thresholds to be used for adaptive selection of constraints", "none", pcbddc->adaptive_threshold, &nt, NULL));
  if (nt == 1) pcbddc->adaptive_threshold[1] = pcbddc->adaptive_threshold[0];
  PetscCall(PetscOptionsInt("-pc_bddc_adaptive_nmin", "Minimum number of constraints per connected components", "none", pcbddc->adaptive_nmin, &pcbddc->adaptive_nmin, NULL));
  PetscCall(PetscOptionsInt("-pc_bddc_adaptive_nmax", "Maximum number of constraints per connected components", "none", pcbddc->adaptive_nmax, &pcbddc->adaptive_nmax, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_symmetric", "Symmetric computation of primal basis functions", "none", pcbddc->symmetric_primal, &pcbddc->symmetric_primal, NULL));
  PetscCall(PetscOptionsInt("-pc_bddc_coarse_adj", "Number of processors where to map the coarse adjacency list", "none", pcbddc->coarse_adj_red, &pcbddc->coarse_adj_red, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_benign_trick", "Apply the benign subspace trick to saddle point problems with discontinuous pressures", "none", pcbddc->benign_saddle_point, &pcbddc->benign_saddle_point, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_benign_change", "Compute the pressure change of basis explicitly", "none", pcbddc->benign_change_explicit, &pcbddc->benign_change_explicit, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_benign_compute_correction", "Compute the benign correction during PreSolve", "none", pcbddc->benign_compute_correction, &pcbddc->benign_compute_correction, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_nonetflux", "Automatic computation of no-net-flux quadrature weights", "none", pcbddc->compute_nonetflux, &pcbddc->compute_nonetflux, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_detect_disconnected", "Detects disconnected subdomains", "none", pcbddc->detect_disconnected, &pcbddc->detect_disconnected, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_detect_disconnected_filter", "Filters out small entries in the local matrix when detecting disconnected subdomains", "none", pcbddc->detect_disconnected_filter, &pcbddc->detect_disconnected_filter, NULL));
  PetscCall(PetscOptionsBool("-pc_bddc_eliminate_dirichlet", "Whether or not we want to eliminate dirichlet dofs during presolve", "none", pcbddc->eliminate_dirdofs, &pcbddc->eliminate_dirdofs, NULL));
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCView_BDDC(PC pc, PetscViewer viewer)
{
  PC_BDDC     *pcbddc = (PC_BDDC *)pc->data;
  PC_IS       *pcis   = (PC_IS *)pc->data;
  PetscBool    isascii;
  PetscSubcomm subcomm;
  PetscViewer  subviewer;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  /* ASCII viewer */
  if (isascii == PETSC_TRUE) {
    PetscMPIInt color, rank, size;
    PetscInt64  loc[7], gsum[6], gmax[6], gmin[6], totbenign;
    PetscScalar interface_size;
    PetscReal   ratio1 = 0., ratio2 = 0.;
    Vec         counter;

    if (pc->setupcalled == PETSC_FALSE) PetscCall(PetscViewerASCIIPrintf(viewer, "  Partial information available: preconditioner has not been setup yet\n"));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use verbose output: %" PetscInt_FMT "\n", pcbddc->dbg_flag));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use user-defined CSR: %d\n", !!pcbddc->mat_graph->nvtxs_csr));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use local mat graph: %d\n", pcbddc->use_local_adj == PETSC_TRUE && !pcbddc->mat_graph->nvtxs_csr));
    if (pcbddc->mat_graph->twodim == PETSC_TRUE) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "  Connectivity graph topological dimension: 2\n"));
    } else {
      PetscCall(PetscViewerASCIIPrintf(viewer, "  Connectivity graph topological dimension: 3\n"));
    }
    if (pcbddc->graphmaxcount != PETSC_INT_MAX) PetscCall(PetscViewerASCIIPrintf(viewer, "  Graph max count: %" PetscInt_FMT "\n", pcbddc->graphmaxcount));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Corner selection: %d (selected %d)\n", pcbddc->corner_selection, pcbddc->corner_selected));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use vertices: %d (vertex size %" PetscInt_FMT ")\n", pcbddc->use_vertices, pcbddc->vertex_size));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use edges: %d\n", pcbddc->use_edges));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use faces: %d\n", pcbddc->use_faces));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use true near null space: %d\n", pcbddc->use_nnsp_true));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use QR for single constraints on cc: %d\n", pcbddc->use_qr_single));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use change of basis on local edge nodes: %d\n", pcbddc->use_change_of_basis));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use change of basis on local face nodes: %d\n", pcbddc->use_change_on_faces));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  User defined change of basis matrix: %d\n", pcbddc->user_ChangeOfBasisMatrix != NULL));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Has change of basis matrix: %d\n", pcbddc->ChangeOfBasisMatrix != NULL));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Eliminate dirichlet boundary dofs: %d\n", pcbddc->eliminate_dirdofs));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Switch on static condensation ops around the interface preconditioner: %d\n", pcbddc->switch_static));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use exact dirichlet trick: %d\n", pcbddc->use_exact_dirichlet_trick));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Interface extension: %s\n", PCBDDCInterfaceExtTypes[pcbddc->interface_extension]));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Multilevel max levels: %" PetscInt_FMT "\n", pcbddc->max_levels));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Multilevel coarsening ratio: %" PetscInt_FMT "\n", pcbddc->coarsening_ratio));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use estimated eigs for coarse problem: %d\n", pcbddc->use_coarse_estimates));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use deluxe scaling: %d\n", pcbddc->use_deluxe_scaling));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use deluxe zerorows: %d\n", pcbddc->deluxe_zerorows));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use deluxe singlemat: %d\n", pcbddc->deluxe_singlemat));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Rebuild interface graph for Schur principal minors: %d\n", pcbddc->sub_schurs_rebuild));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Number of dofs' layers for the computation of principal minors: %" PetscInt_FMT "\n", pcbddc->sub_schurs_layers));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Use user CSR graph to compute successive layers: %d\n", pcbddc->sub_schurs_use_useradj));
    if (pcbddc->adaptive_threshold[1] != pcbddc->adaptive_threshold[0]) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "  Adaptive constraint selection thresholds (active %d, userdefined %d): %g,%g\n", pcbddc->adaptive_selection, pcbddc->adaptive_userdefined, (double)pcbddc->adaptive_threshold[0], (double)pcbddc->adaptive_threshold[1]));
    } else {
      PetscCall(PetscViewerASCIIPrintf(viewer, "  Adaptive constraint selection threshold (active %d, userdefined %d): %g\n", pcbddc->adaptive_selection, pcbddc->adaptive_userdefined, (double)pcbddc->adaptive_threshold[0]));
    }
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Min constraints / connected component: %" PetscInt_FMT "\n", pcbddc->adaptive_nmin));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Max constraints / connected component: %" PetscInt_FMT "\n", pcbddc->adaptive_nmax));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Invert exact Schur complement for adaptive selection: %d\n", pcbddc->sub_schurs_exact_schur));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Symmetric computation of primal basis functions: %d\n", pcbddc->symmetric_primal));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Num. Procs. to map coarse adjacency list: %" PetscInt_FMT "\n", pcbddc->coarse_adj_red));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Coarse eqs per proc (significant at the coarsest level): %" PetscInt_FMT "\n", pcbddc->coarse_eqs_per_proc));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Detect disconnected: %d (filter %d)\n", pcbddc->detect_disconnected, pcbddc->detect_disconnected_filter));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Benign subspace trick: %d (change explicit %d)\n", pcbddc->benign_saddle_point, pcbddc->benign_change_explicit));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Benign subspace trick is active: %d\n", pcbddc->benign_have_null));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Algebraic computation of no-net-flux: %d\n", pcbddc->compute_nonetflux));
    if (pc->setupcalled == PETSC_FALSE) PetscFunctionReturn(PETSC_SUCCESS);

    /* compute interface size */
    PetscCall(VecSet(pcis->vec1_B, 1.0));
    PetscCall(MatCreateVecs(pc->pmat, &counter, NULL));
    PetscCall(VecScatterBegin(pcis->global_to_B, pcis->vec1_B, counter, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(pcis->global_to_B, pcis->vec1_B, counter, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecSum(counter, &interface_size));
    PetscCall(VecDestroy(&counter));

    /* compute some statistics on the domain decomposition */
    gsum[0] = 1;
    gsum[1] = gsum[2] = gsum[3] = gsum[4] = gsum[5] = 0;
    loc[0]                                          = !!pcis->n;
    loc[1]                                          = pcis->n - pcis->n_B;
    loc[2]                                          = pcis->n_B;
    loc[3]                                          = pcbddc->local_primal_size;
    loc[4]                                          = pcis->n;
    loc[5]                                          = pcbddc->n_local_subs > 0 ? pcbddc->n_local_subs : (pcis->n ? 1 : 0);
    loc[6]                                          = pcbddc->benign_n;
    PetscCallMPI(MPI_Reduce(loc, gsum, 6, MPIU_INT64, MPI_SUM, 0, PetscObjectComm((PetscObject)pc)));
    if (!loc[0]) loc[1] = loc[2] = loc[3] = loc[4] = loc[5] = -1;
    PetscCallMPI(MPI_Reduce(loc, gmax, 6, MPIU_INT64, MPI_MAX, 0, PetscObjectComm((PetscObject)pc)));
    if (!loc[0]) loc[1] = loc[2] = loc[3] = loc[4] = loc[5] = PETSC_INT_MAX;
    PetscCallMPI(MPI_Reduce(loc, gmin, 6, MPIU_INT64, MPI_MIN, 0, PetscObjectComm((PetscObject)pc)));
    PetscCallMPI(MPI_Reduce(&loc[6], &totbenign, 1, MPIU_INT64, MPI_SUM, 0, PetscObjectComm((PetscObject)pc)));
    if (pcbddc->coarse_size) {
      ratio1 = pc->pmat->rmap->N / (1. * pcbddc->coarse_size);
      ratio2 = PetscRealPart(interface_size) / pcbddc->coarse_size;
    }
    PetscCall(PetscViewerASCIIPrintf(viewer, "********************************** STATISTICS AT LEVEL %" PetscInt_FMT " **********************************\n", pcbddc->current_level));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Global dofs sizes: all %" PetscInt_FMT " interface %" PetscInt_FMT " coarse %" PetscInt_FMT "\n", pc->pmat->rmap->N, (PetscInt)PetscRealPart(interface_size), pcbddc->coarse_size));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Coarsening ratios: all/coarse %" PetscInt_FMT " interface/coarse %" PetscInt_FMT "\n", (PetscInt)ratio1, (PetscInt)ratio2));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Active processes : %" PetscInt64_FMT "\n", gsum[0]));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Total subdomains : %" PetscInt64_FMT "\n", gsum[5]));
    if (pcbddc->benign_have_null == PETSC_TRUE) PetscCall(PetscViewerASCIIPrintf(viewer, "  Benign subs      : %" PetscInt64_FMT "\n", totbenign));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Dofs type        :\tMIN\tMAX\tMEAN\n"));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Interior  dofs   :\t%" PetscInt64_FMT "\t%" PetscInt64_FMT "\t%" PetscInt64_FMT "\n", gmin[1], gmax[1], gsum[1] / gsum[0]));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Interface dofs   :\t%" PetscInt64_FMT "\t%" PetscInt64_FMT "\t%" PetscInt64_FMT "\n", gmin[2], gmax[2], gsum[2] / gsum[0]));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Primal    dofs   :\t%" PetscInt64_FMT "\t%" PetscInt64_FMT "\t%" PetscInt64_FMT "\n", gmin[3], gmax[3], gsum[3] / gsum[0]));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Local     dofs   :\t%" PetscInt64_FMT "\t%" PetscInt64_FMT "\t%" PetscInt64_FMT "\n", gmin[4], gmax[4], gsum[4] / gsum[0]));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Local     subs   :\t%" PetscInt64_FMT "\t%" PetscInt64_FMT "\n", gmin[5], gmax[5]));
    PetscCall(PetscViewerFlush(viewer));

    PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)pc), &rank));

    /* local solvers */
    PetscCall(PetscViewerGetSubViewer(viewer, PetscObjectComm((PetscObject)pcbddc->ksp_D), &subviewer));
    if (rank == 0) {
      PetscCall(PetscViewerASCIIPrintf(subviewer, "--- Interior solver (rank 0)\n"));
      PetscCall(PetscViewerASCIIPushTab(subviewer));
      PetscCall(KSPView(pcbddc->ksp_D, subviewer));
      PetscCall(PetscViewerASCIIPopTab(subviewer));
      PetscCall(PetscViewerASCIIPrintf(subviewer, "--- Correction solver (rank 0)\n"));
      PetscCall(PetscViewerASCIIPushTab(subviewer));
      PetscCall(KSPView(pcbddc->ksp_R, subviewer));
      PetscCall(PetscViewerASCIIPopTab(subviewer));
      PetscCall(PetscViewerFlush(subviewer));
    }
    PetscCall(PetscViewerRestoreSubViewer(viewer, PetscObjectComm((PetscObject)pcbddc->ksp_D), &subviewer));
    /* the coarse problem can be handled by a different communicator */
    if (pcbddc->coarse_ksp != NULL) color = 1;
    else color = 0;
    PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)pc), &size));
    PetscCall(PetscSubcommCreate(PetscObjectComm((PetscObject)pc), &subcomm));
    PetscCall(PetscSubcommSetNumber(subcomm, PetscMin(size, 2)));
    PetscCall(PetscSubcommSetTypeGeneral(subcomm, color, rank));
    PetscCall(PetscViewerGetSubViewer(viewer, PetscSubcommChild(subcomm), &subviewer));
    if (color == 1) {
      PetscCall(PetscViewerASCIIPrintf(subviewer, "--- Coarse solver\n"));
      PetscCall(PetscViewerASCIIPushTab(subviewer));
      PetscCall(KSPView(pcbddc->coarse_ksp, subviewer));
      PetscCall(PetscViewerASCIIPopTab(subviewer));
      PetscCall(PetscViewerFlush(subviewer));
    }
    PetscCall(PetscViewerRestoreSubViewer(viewer, PetscSubcommChild(subcomm), &subviewer));
    PetscCall(PetscSubcommDestroy(&subcomm));
    PetscCall(PetscViewerFlush(viewer));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetDiscreteGradient_BDDC(PC pc, Mat G, PetscInt order, PetscInt field, PetscBool global, PetscBool conforming)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)G));
  PetscCall(MatDestroy(&pcbddc->discretegradient));
  pcbddc->discretegradient = G;
  pcbddc->nedorder         = order > 0 ? order : -order;
  pcbddc->nedfield         = field;
  pcbddc->nedglobal        = global;
  pcbddc->conforming       = conforming;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetDiscreteGradient - Sets the discrete gradient to be used by the `PCBDDC` preconditioner

  Collective

  Input Parameters:
+ pc         - the preconditioning context
. G          - the discrete gradient matrix (in `MATAIJ` format)
. order      - the order of the Nedelec space (1 for the lowest order, 0 for variable order)
. field      - the field index of the Nedelec degrees of freedom, or `PETSC_DECIDE` to infer the field
. global     - `PETSC_TRUE` if the rows of `G` use the global numbering of all degrees of freedom, `PETSC_FALSE` for the Nedelec field only
- conforming - `PETSC_TRUE` if the mesh is conforming

  Level: advanced

  Notes:
  The discrete gradient matrix `G` is used to analyze the subdomain edges and should not contain explicitly stored zero entries.

  If `PCBDDCSetPrimalVerticesIS()` or `PCBDDCSetPrimalVerticesLocalIS()` specifies a Nedelec degree of freedom as primal,
  all degrees of freedom on the same mesh edge are made primal before the analysis. These degrees of freedom retain
  their original coordinates in the generated change of basis.

  If `global` is `PETSC_FALSE`, the numbering of the Nedelec field must preserve the relative order of its degrees of freedom
  in the global numbering of all fields. That is, `gid[i] < gid[j]` if and only if `geid[i] < geid[j]`, where `gid` is the global
  numbering of all degrees of freedom and `geid` is the global numbering of the Nedelec field.

  The `field` index is not used if no field splitting has been specified.
  If `field` is `PETSC_DECIDE`, `global` must be `PETSC_TRUE`; the Nedelec field is inferred from the rows of `G` with more than one nonzero.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetDofsSplitting()`, `PCBDDCSetDofsSplittingLocal()`, `MATAIJ`, `PCBDDCSetDivergenceMat()`, `PCBDDCSetPrimalVerticesIS()`, `PCBDDCSetPrimalVerticesLocalIS()`
@*/
PetscErrorCode PCBDDCSetDiscreteGradient(PC pc, Mat G, PetscInt order, PetscInt field, PetscBool global, PetscBool conforming)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(G, MAT_CLASSID, 2);
  PetscValidLogicalCollectiveInt(pc, order, 3);
  PetscValidLogicalCollectiveInt(pc, field, 4);
  PetscValidLogicalCollectiveBool(pc, global, 5);
  PetscValidLogicalCollectiveBool(pc, conforming, 6);
  PetscCheckSameComm(pc, 1, G, 2);
  PetscTryMethod(pc, "PCBDDCSetDiscreteGradient_C", (PC, Mat, PetscInt, PetscInt, PetscBool, PetscBool), (pc, G, order, field, global, conforming));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetDivergenceMat_BDDC(PC pc, Mat divudotp, PetscBool trans, IS vl2l)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)divudotp));
  PetscCall(MatDestroy(&pcbddc->divudotp));
  pcbddc->divudotp          = divudotp;
  pcbddc->divudotp_trans    = trans;
  pcbddc->compute_nonetflux = (PetscBool)(divudotp != NULL);
  PetscCall(PetscObjectReference((PetscObject)vl2l));
  PetscCall(ISDestroy(&pcbddc->divudotp_vl2l));
  pcbddc->divudotp_vl2l = vl2l;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetDivergenceMat - Sets the discrete divergence operator used by `PCBDDC` to compute net-flux constraints

  Collective

  Input Parameters:
+ pc       - the preconditioning context
. divudotp - the matrix (must be of type `MATIS`)
. trans    - `PETSC_FALSE` if pressures are in the test space and velocities are in the trial space, `PETSC_TRUE` for the transpose
- vl2l     - optional index set mapping local velocity indices in `divudotp` to local indices in the preconditioning matrix, or `NULL`

  Level: advanced

  Notes:
  The operator represents $\int_\Omega (\nabla \cdot \mathbf{u}) p\,dx$ and is used to compute quadrature weights
  representing the net flux across subdomain boundaries. See {cite}`zampinitu2017` for their use in mixed formulations of Darcy flow.

  Local indices refer to the local matrices inside the `MATIS` objects. If `vl2l` is `NULL`, the local velocity numbering in
  `divudotp` must match that of the preconditioning matrix.

  The computed flux constraints supplement the near-nullspace supplied with `MatSetNearNullSpace()`.
  The near-nullspace attached to the preconditioning matrix is preserved.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetDiscreteGradient()`, `MatSetNearNullSpace()`
@*/
PetscErrorCode PCBDDCSetDivergenceMat(PC pc, Mat divudotp, PetscBool trans, IS vl2l)
{
  PetscBool ismatis;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(divudotp, MAT_CLASSID, 2);
  PetscCheckSameComm(pc, 1, divudotp, 2);
  PetscValidLogicalCollectiveBool(pc, trans, 3);
  if (vl2l != NULL) PetscValidHeaderSpecific(vl2l, IS_CLASSID, 4);
  PetscCall(PetscObjectTypeCompare((PetscObject)divudotp, MATIS, &ismatis));
  PetscCheck(ismatis == PETSC_TRUE, PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_WRONG, "Divergence matrix needs to be of type MATIS");
  PetscTryMethod(pc, "PCBDDCSetDivergenceMat_C", (PC, Mat, PetscBool, IS), (pc, divudotp, trans, vl2l));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetChangeOfBasisMat_BDDC(PC pc, Mat change, PetscBool interior)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)change));
  PetscCall(MatDestroy(&pcbddc->user_ChangeOfBasisMatrix));
  pcbddc->user_ChangeOfBasisMatrix = change;
  pcbddc->change_interior          = interior;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetChangeOfBasisMat - Sets a user-defined change of basis for `PCBDDC`

  Collective

  Input Parameters:
+ pc       - the preconditioning context
. change   - the change-of-basis matrix, with the same global and local sizes as the operator
- interior - `PETSC_TRUE` if the change of basis modifies interior degrees of freedom

  Level: intermediate

.seealso: [](ch_ksp), `PCBDDC`
@*/
PetscErrorCode PCBDDCSetChangeOfBasisMat(PC pc, Mat change, PetscBool interior)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(change, MAT_CLASSID, 2);
  PetscCheckSameComm(pc, 1, change, 2);
  if (pc->mat != NULL) {
    PetscInt rows_c, cols_c, rows, cols;
    PetscCall(MatGetSize(pc->mat, &rows, &cols));
    PetscCall(MatGetSize(change, &rows_c, &cols_c));
    PetscCheck(rows_c == rows, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Invalid number of rows for change of basis matrix! %" PetscInt_FMT " != %" PetscInt_FMT, rows_c, rows);
    PetscCheck(cols_c == cols, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Invalid number of columns for change of basis matrix! %" PetscInt_FMT " != %" PetscInt_FMT, cols_c, cols);
    PetscCall(MatGetLocalSize(pc->mat, &rows, &cols));
    PetscCall(MatGetLocalSize(change, &rows_c, &cols_c));
    PetscCheck(rows_c == rows, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Invalid number of local rows for change of basis matrix! %" PetscInt_FMT " != %" PetscInt_FMT, rows_c, rows);
    PetscCheck(cols_c == cols, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Invalid number of local columns for change of basis matrix! %" PetscInt_FMT " != %" PetscInt_FMT, cols_c, cols);
  }
  PetscTryMethod(pc, "PCBDDCSetChangeOfBasisMat_C", (PC, Mat, PetscBool), (pc, change, interior));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetPrimalVerticesIS_BDDC(PC pc, IS PrimalVertices)
{
  PC_BDDC  *pcbddc  = (PC_BDDC *)pc->data;
  PetscBool isequal = PETSC_FALSE;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)PrimalVertices));
  if (pcbddc->user_primal_vertices != NULL) PetscCall(ISEqual(PrimalVertices, pcbddc->user_primal_vertices, &isequal));
  PetscCall(ISDestroy(&pcbddc->user_primal_vertices));
  PetscCall(ISDestroy(&pcbddc->user_primal_vertices_local));
  pcbddc->user_primal_vertices = PrimalVertices;
  if (isequal == PETSC_FALSE) pcbddc->recompute_topography = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetPrimalVerticesIS - Sets additional user-defined primal vertices in global numbering for `PCBDDC`

  Collective

  Input Parameters:
+ pc             - the preconditioning context
- PrimalVertices - index set of primal vertices in global numbering (can be empty)

  Level: intermediate

  Note:
  Any process can list any global degree of freedom.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCGetPrimalVerticesIS()`, `PCBDDCSetPrimalVerticesLocalIS()`, `PCBDDCGetPrimalVerticesLocalIS()`
@*/
PetscErrorCode PCBDDCSetPrimalVerticesIS(PC pc, IS PrimalVertices)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(PrimalVertices, IS_CLASSID, 2);
  PetscCheckSameComm(pc, 1, PrimalVertices, 2);
  PetscTryMethod(pc, "PCBDDCSetPrimalVerticesIS_C", (PC, IS), (pc, PrimalVertices));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCGetPrimalVerticesIS_BDDC(PC pc, IS *is)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  *is = pcbddc->user_primal_vertices;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCGetPrimalVerticesIS - Gets the user-defined primal vertices in global numbering

  Not Collective

  Input Parameter:
. pc - the preconditioning context

  Output Parameter:
. is - index set of primal vertices in global numbering (`NULL` if not set)

  Level: intermediate

  Note:
  The returned `IS` is owned by `pc`; the caller must not destroy it.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetPrimalVerticesIS()`, `PCBDDCSetPrimalVerticesLocalIS()`, `PCBDDCGetPrimalVerticesLocalIS()`
@*/
PetscErrorCode PCBDDCGetPrimalVerticesIS(PC pc, IS *is)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscAssertPointer(is, 2);
  PetscUseMethod(pc, "PCBDDCGetPrimalVerticesIS_C", (PC, IS *), (pc, is));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetPrimalVerticesLocalIS_BDDC(PC pc, IS PrimalVertices)
{
  PC_BDDC  *pcbddc  = (PC_BDDC *)pc->data;
  PetscBool isequal = PETSC_FALSE;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)PrimalVertices));
  if (pcbddc->user_primal_vertices_local != NULL) PetscCall(ISEqual(PrimalVertices, pcbddc->user_primal_vertices_local, &isequal));
  PetscCall(ISDestroy(&pcbddc->user_primal_vertices));
  PetscCall(ISDestroy(&pcbddc->user_primal_vertices_local));
  pcbddc->user_primal_vertices_local = PrimalVertices;
  if (isequal == PETSC_FALSE) pcbddc->recompute_topography = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetPrimalVerticesLocalIS - Sets additional user-defined primal vertices in local numbering for `PCBDDC`

  Collective

  Input Parameters:
+ pc             - the preconditioning context
- PrimalVertices - index set of primal vertices in the numbering of the local `MATIS` matrix (can be empty)

  Level: intermediate

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetPrimalVerticesIS()`, `PCBDDCGetPrimalVerticesIS()`, `PCBDDCGetPrimalVerticesLocalIS()`
@*/
PetscErrorCode PCBDDCSetPrimalVerticesLocalIS(PC pc, IS PrimalVertices)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(PrimalVertices, IS_CLASSID, 2);
  PetscCheckSameComm(pc, 1, PrimalVertices, 2);
  PetscTryMethod(pc, "PCBDDCSetPrimalVerticesLocalIS_C", (PC, IS), (pc, PrimalVertices));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCGetPrimalVerticesLocalIS_BDDC(PC pc, IS *is)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  *is = pcbddc->user_primal_vertices_local;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCGetPrimalVerticesLocalIS - Gets the user-defined primal vertices in local numbering

  Not Collective

  Input Parameter:
. pc - the preconditioning context

  Output Parameter:
. is - index set of primal vertices in the numbering of the local `MATIS` matrix, or `NULL` if unavailable

  Level: intermediate

  Notes:
  The index set is supplied by `PCBDDCSetPrimalVerticesLocalIS()` or obtained from `PCBDDCSetPrimalVerticesIS()` during `PCSetUp()`.

  The returned `IS` is owned by `pc`; the caller must not destroy it.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetPrimalVerticesIS()`, `PCBDDCGetPrimalVerticesIS()`, `PCBDDCSetPrimalVerticesLocalIS()`
@*/
PetscErrorCode PCBDDCGetPrimalVerticesLocalIS(PC pc, IS *is)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscAssertPointer(is, 2);
  PetscUseMethod(pc, "PCBDDCGetPrimalVerticesLocalIS_C", (PC, IS *), (pc, is));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetCoarseningRatio_BDDC(PC pc, PetscInt k)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  pcbddc->coarsening_ratio = k;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetCoarseningRatio - Sets the coarsening ratio used by multilevel `PCBDDC`

  Logically Collective

  Input Parameters:
+ pc - the preconditioning context
- k  - target number of process subdomains or local elements per aggregate

  Options Database Key:
. -pc_bddc_coarsening_ratio k - set the coarsening ratio used in multilevel coarsening

  Level: intermediate

  Note:
  Approximately `k` subdomains at the finer level are aggregated into a single subdomain at the coarser level.
  When a local `MATIS` matrix stores multiple elements, `k` is the target number of local elements per aggregate.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetLevels()`
@*/
PetscErrorCode PCBDDCSetCoarseningRatio(PC pc, PetscInt k)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidLogicalCollectiveInt(pc, k, 2);
  PetscTryMethod(pc, "PCBDDCSetCoarseningRatio_C", (PC, PetscInt), (pc, k));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The following functions (PCBDDCSetUseExactDirichlet PCBDDCSetLevel) are not public */
static PetscErrorCode PCBDDCSetUseExactDirichlet_BDDC(PC pc, PetscBool flg)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  pcbddc->use_exact_dirichlet_trick = flg;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PCBDDCSetUseExactDirichlet(PC pc, PetscBool flg)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidLogicalCollectiveBool(pc, flg, 2);
  PetscTryMethod(pc, "PCBDDCSetUseExactDirichlet_C", (PC, PetscBool), (pc, flg));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetLevel_BDDC(PC pc, PetscInt level)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  pcbddc->current_level = level;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PCBDDCSetLevel(PC pc, PetscInt level)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidLogicalCollectiveInt(pc, level, 2);
  PetscTryMethod(pc, "PCBDDCSetLevel_C", (PC, PetscInt), (pc, level));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetLevels_BDDC(PC pc, PetscInt levels)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  PetscCheck(levels < PETSC_PCBDDC_MAXLEVELS, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Maximum number of additional levels for BDDC is %d", PETSC_PCBDDC_MAXLEVELS - 1);
  pcbddc->max_levels = levels;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetLevels - Sets the maximum number of additional levels allowed for multilevel `PCBDDC`

  Logically Collective

  Input Parameters:
+ pc     - the preconditioning context
- levels - the maximum number of additional levels

  Options Database Key:
. -pc_bddc_levels levels - set the maximum number of additional levels for multilevel BDDC

  Level: intermediate

  Note:
  The default value is 0, which gives the classical two-level BDDC algorithm.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetCoarseningRatio()`
@*/
PetscErrorCode PCBDDCSetLevels(PC pc, PetscInt levels)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidLogicalCollectiveInt(pc, levels, 2);
  PetscTryMethod(pc, "PCBDDCSetLevels_C", (PC, PetscInt), (pc, levels));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#define PCBDDC_CUSTOMIZATION_VERSION_LEGACY     0
#define PCBDDC_CUSTOMIZATION_VERSION_LATEST     1
#define PCBDDC_CUSTOMIZATION_HEADER_SIZE_LEGACY 11
#define PCBDDC_CUSTOMIZATION_HEADER_SIZE        32

static PetscErrorCode PCBDDCLoadOrSaveCustomization_Private(PC pc, PetscBool load, const char *outfile, PetscInt version)
{
  PetscInt    header_storage[PCBDDC_CUSTOMIZATION_HEADER_SIZE] = {0};
  PetscInt   *header;
  PetscInt    nheader;
  PC_BDDC    *pcbddc = (PC_BDDC *)pc->data;
  PetscViewer viewer;
  MPI_Comm    comm = PetscObjectComm((PetscObject)pc);

  PetscFunctionBegin;
  if (load == PETSC_FALSE && version == PETSC_DECIDE) version = PCBDDC_CUSTOMIZATION_VERSION_LATEST;
  if (version == PCBDDC_CUSTOMIZATION_VERSION_LEGACY) {
    header  = header_storage;
    nheader = PCBDDC_CUSTOMIZATION_HEADER_SIZE_LEGACY;
  } else {
    header  = header_storage + 1;
    nheader = PCBDDC_CUSTOMIZATION_HEADER_SIZE;
  }
  PetscCall(PetscViewerBinaryOpen(comm, outfile != NULL ? outfile : "bddc_dump.dat", load == PETSC_TRUE ? FILE_MODE_READ : FILE_MODE_WRITE, &viewer));
  if (load == PETSC_TRUE) {
    IS  is;
    Mat A;

    PetscCall(PetscViewerBinaryRead(viewer, header_storage, nheader, NULL, PETSC_INT));
    if (version == PETSC_DECIDE) version = header_storage[0];
    PetscCheck(header[0] == 0 || header[0] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    PetscCheck(header[1] == 0 || header[1] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    PetscCheck(header[2] >= 0, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    PetscCheck(header[3] == 0 || header[3] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    PetscCheck(header[4] == 0 || header[4] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    PetscCheck(header[5] >= 0, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    PetscCheck(header[7] == 0 || header[7] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    PetscCheck(header[8] == 0 || header[8] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    PetscCheck(header[9] == 0 || header[9] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    PetscCheck(header[10] == 0 || header[10] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    if (version >= 1) {
      PetscCheck(header[11] == 0 || header[11] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
      PetscCheck(header[12] == 0 || header[12] == 1, comm, PETSC_ERR_FILE_UNEXPECTED, "Not a BDDC dump next in file");
    }
    if (header[0]) {
      PetscCall(ISCreate(comm, &is));
      PetscCall(ISLoad(is, viewer));
      PetscCall(PCBDDCSetDirichletBoundaries(pc, is));
      PetscCall(ISDestroy(&is));
    }
    if (header[1]) {
      PetscCall(ISCreate(comm, &is));
      PetscCall(ISLoad(is, viewer));
      PetscCall(PCBDDCSetNeumannBoundaries(pc, is));
      PetscCall(ISDestroy(&is));
    }
    if (header[2]) {
      IS *isarray;

      PetscCall(PetscMalloc1(header[2], &isarray));
      for (PetscInt i = 0; i < header[2]; i++) {
        PetscCall(ISCreate(comm, &isarray[i]));
        PetscCall(ISLoad(isarray[i], viewer));
      }
      PetscCall(PCBDDCSetDofsSplitting(pc, header[2], isarray));
      for (PetscInt i = 0; i < header[2]; i++) PetscCall(ISDestroy(&isarray[i]));
      PetscCall(PetscFree(isarray));
    }
    if (header[3]) {
      PetscCall(ISCreate(comm, &is));
      PetscCall(ISLoad(is, viewer));
      PetscCall(PCBDDCSetPrimalVerticesIS(pc, is));
      PetscCall(ISDestroy(&is));
    }
    if (header[4]) {
      PetscCall(MatCreate(comm, &A));
      PetscCall(MatSetType(A, MATAIJ));
      PetscCall(MatLoad(A, viewer));
      PetscCall(PCBDDCSetDiscreteGradient(pc, A, header[5], header[6], (PetscBool)header[7], (PetscBool)header[8]));
      PetscCall(MatDestroy(&A));
    }
    if (header[9]) {
      PetscCall(MatCreate(comm, &A));
      PetscCall(MatSetType(A, MATIS));
      PetscCall(MatLoad(A, viewer));
      PetscCall(PCBDDCSetDivergenceMat(pc, A, (PetscBool)header[10], NULL));
      PetscCall(MatDestroy(&A));
    }
    if (header[11]) {
      PetscCheck(pcbddc->discretegradient != NULL, comm, PETSC_ERR_ARG_CORRUPT, "Missing discrete gradient");
      PetscCall(ISCreate(comm, &is));
      PetscCall(ISLoad(is, viewer));
      PetscCall(PetscObjectCompose((PetscObject)pcbddc->discretegradient, "_elements_corners", (PetscObject)is));
      PetscCall(ISDestroy(&is));
    }
    if (header[12]) {
      MatNullSpace nsp;

      PetscCheck(pcbddc->discretegradient != NULL, comm, PETSC_ERR_ARG_CORRUPT, "Missing discrete gradient");
      PetscCall(MatNullSpaceLoad(viewer, &nsp));
      PetscCall(MatSetNullSpace(pcbddc->discretegradient, nsp));
      PetscCall(MatNullSpaceDestroy(&nsp));
    }
    if (header[13]) {
      PetscReal *coords;
      PetscInt   cdim, nl;
      PetscCount nc;

      PetscCheck(pc->pmat != NULL, comm, PETSC_ERR_ORDER, "Need to set the matrix first with PCSetOperators()");
      PetscCall(PetscLayoutGetLocalSize(pc->pmat->rmap, &nl));
      cdim = header[13];
      nc   = (PetscCount)cdim * nl;

      PetscCall(PetscMalloc1(nc, &coords));
      PetscCall(PetscViewerBinaryReadAll(viewer, coords, nc, PETSC_DECIDE, PETSC_DECIDE, PETSC_REAL));
      PetscCall(PCSetCoordinates(pc, cdim, nl, coords));
      PetscCall(PetscFree(coords));
    }
  } else {
    if (version != PCBDDC_CUSTOMIZATION_VERSION_LEGACY) header_storage[0] = version;
    header[0]  = (PetscInt)(pcbddc->DirichletBoundariesLocal != NULL);
    header[1]  = (PetscInt)(pcbddc->NeumannBoundariesLocal != NULL);
    header[2]  = pcbddc->n_ISForDofsLocal;
    header[3]  = (PetscInt)(pcbddc->user_primal_vertices_local != NULL);
    header[4]  = (PetscInt)(pcbddc->discretegradient != NULL);
    header[5]  = pcbddc->nedorder;
    header[6]  = pcbddc->nedfield;
    header[7]  = (PetscInt)pcbddc->nedglobal;
    header[8]  = (PetscInt)pcbddc->conforming;
    header[9]  = (PetscInt)(pcbddc->divudotp != NULL);
    header[10] = (PetscInt)pcbddc->divudotp_trans;
    if (header[4]) header[3] = 0;

    if (version >= 1) {
      if (pcbddc->discretegradient != NULL) {
        IS           is;
        MatNullSpace nsp;

        PetscCall(PetscObjectQuery((PetscObject)pcbddc->discretegradient, "_elements_corners", (PetscObject *)&is));
        header[11] = (PetscBool)(is != NULL);
        PetscCall(MatGetNullSpace(pcbddc->discretegradient, &nsp));
        header[12] = (PetscBool)(nsp != NULL);
      }
      header[13] = pcbddc->mat_graph->cdim;
    }

    PetscCall(PetscViewerBinaryWrite(viewer, header_storage, nheader, PETSC_INT));
    if (header[0]) PetscCall(PCBDDCViewGlobalIS(pc, pcbddc->DirichletBoundariesLocal, viewer));
    if (header[1]) PetscCall(PCBDDCViewGlobalIS(pc, pcbddc->NeumannBoundariesLocal, viewer));
    for (PetscInt i = 0; i < header[2]; i++) PetscCall(PCBDDCViewGlobalIS(pc, pcbddc->ISForDofsLocal[i], viewer));
    if (header[3]) PetscCall(PCBDDCViewGlobalIS(pc, pcbddc->user_primal_vertices_local, viewer));
    if (header[4]) PetscCall(MatView(pcbddc->discretegradient, viewer));
    if (header[9]) PetscCall(MatView(pcbddc->divudotp, viewer));
    if (header[11]) {
      IS is;

      PetscCall(PetscObjectQuery((PetscObject)pcbddc->discretegradient, "_elements_corners", (PetscObject *)&is));
      PetscCall(ISView(is, viewer));
    }
    if (header[12]) {
      MatNullSpace nsp;

      PetscCall(MatGetNullSpace(pcbddc->discretegradient, &nsp));
      PetscCall(MatNullSpaceView(nsp, viewer));
    }
    if (header[13]) {
      PetscReal *coords = pcbddc->mat_graph->coords;
      PetscCount nc     = (PetscCount)pcbddc->mat_graph->cdim * pc->pmat->rmap->n;

      if (pcbddc->mat_graph->cloc == PETSC_TRUE) {
        Mat_IS      *matis = (Mat_IS *)pc->pmat->data;
        PetscMPIInt  cdimi;
        MPI_Datatype dimrealtype;

        PetscCall(PetscMalloc1(nc, &coords));
        PetscCall(PetscMPIIntCast(pcbddc->mat_graph->cdim, &cdimi));
        PetscCallMPI(MPI_Type_contiguous(cdimi, MPIU_REAL, &dimrealtype));
        PetscCallMPI(MPI_Type_commit(&dimrealtype));
        PetscCall(PetscSFReduceBegin(matis->sf, dimrealtype, pcbddc->mat_graph->coords, coords, MPI_REPLACE));
        PetscCall(PetscSFReduceEnd(matis->sf, dimrealtype, pcbddc->mat_graph->coords, coords, MPI_REPLACE));
        PetscCallMPI(MPI_Type_free(&dimrealtype));
      }
      PetscCall(PetscViewerBinaryWriteAll(viewer, coords, nc, PETSC_DECIDE, PETSC_DECIDE, PETSC_REAL));
      if (pcbddc->mat_graph->cloc == PETSC_TRUE) PetscCall(PetscFree(coords));
    }
  }
  PetscCall(PetscViewerDestroy(&viewer));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCLoadCustomization_BDDC(PC pc, const char filename[], PetscInt version)
{
  PetscFunctionBegin;
  PetscCall(PCBDDCLoadOrSaveCustomization_Private(pc, PETSC_TRUE, filename, version));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCLoadCustomization - Loads user-defined customization data for `PCBDDC` from a binary file

  Collective

  Input Parameters:
+ pc       - the preconditioning context
. filename - path to the binary file, or `NULL` for `bddc_dump.dat`
- version  - file format version, or `PETSC_DECIDE` to detect the version from the file

  Level: advanced

  Note:
  This routine is normally called before `PCSetUp()`.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSaveCustomization()`, `PCSetUp()`
@*/
PetscErrorCode PCBDDCLoadCustomization(PC pc, const char filename[], PetscInt version)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  if (filename != NULL) PetscAssertPointer(filename, 2);
  PetscValidLogicalCollectiveInt(pc, version, 3);
  PetscTryMethod(pc, "PCBDDCLoadCustomization_C", (PC, const char[], PetscInt), (pc, filename, version));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSaveCustomization_BDDC(PC pc, const char filename[], PetscInt version)
{
  PetscFunctionBegin;
  PetscCall(PCBDDCLoadOrSaveCustomization_Private(pc, PETSC_FALSE, filename, version));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSaveCustomization - Saves user-defined customization data for `PCBDDC` to a binary file

  Collective

  Input Parameters:
+ pc       - the preconditioning context
. filename - path to the binary file, or `NULL` for `bddc_dump.dat`
- version  - file format version, or `PETSC_DECIDE` to use the latest version

  Level: advanced

  Note:
  Call `PCSetUp()` before this routine so that global customization data has been converted to the local representation stored in the file.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCLoadCustomization()`, `PCSetUp()`
@*/
PetscErrorCode PCBDDCSaveCustomization(PC pc, const char filename[], PetscInt version)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  if (filename != NULL) PetscAssertPointer(filename, 2);
  PetscValidLogicalCollectiveInt(pc, version, 3);
  PetscTryMethod(pc, "PCBDDCSaveCustomization_C", (PC, const char[], PetscInt), (pc, filename, version));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetDirichletBoundaries_BDDC(PC pc, IS DirichletBoundaries)
{
  PC_BDDC  *pcbddc  = (PC_BDDC *)pc->data;
  PetscBool isequal = PETSC_FALSE;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)DirichletBoundaries));
  if (pcbddc->DirichletBoundaries != NULL) PetscCall(ISEqual(DirichletBoundaries, pcbddc->DirichletBoundaries, &isequal));
  /* last user setting takes precedence -> destroy any other customization */
  PetscCall(ISDestroy(&pcbddc->DirichletBoundariesLocal));
  PetscCall(ISDestroy(&pcbddc->DirichletBoundaries));
  pcbddc->DirichletBoundaries = DirichletBoundaries;
  if (isequal == PETSC_FALSE) pcbddc->recompute_topography = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetDirichletBoundaries - Sets the Dirichlet boundary degrees of freedom in global numbering

  Collective

  Input Parameters:
+ pc                  - the preconditioning context
- DirichletBoundaries - index set of Dirichlet boundary degrees of freedom in global numbering

  Level: intermediate

  Note:
  Provide this information when Dirichlet conditions have been imposed with `MatZeroRows()` or `MatZeroRowsColumns()`.
  Any process can list any global degree of freedom.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCGetDirichletBoundaries()`, `PCBDDCSetDirichletBoundariesLocal()`, `MatZeroRows()`, `MatZeroRowsColumns()`
@*/
PetscErrorCode PCBDDCSetDirichletBoundaries(PC pc, IS DirichletBoundaries)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(DirichletBoundaries, IS_CLASSID, 2);
  PetscCheckSameComm(pc, 1, DirichletBoundaries, 2);
  PetscTryMethod(pc, "PCBDDCSetDirichletBoundaries_C", (PC, IS), (pc, DirichletBoundaries));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetDirichletBoundariesLocal_BDDC(PC pc, IS DirichletBoundaries)
{
  PC_BDDC  *pcbddc  = (PC_BDDC *)pc->data;
  PetscBool isequal = PETSC_FALSE;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)DirichletBoundaries));
  if (pcbddc->DirichletBoundariesLocal != NULL) PetscCall(ISEqual(DirichletBoundaries, pcbddc->DirichletBoundariesLocal, &isequal));
  /* last user setting takes precedence -> destroy any other customization */
  PetscCall(ISDestroy(&pcbddc->DirichletBoundariesLocal));
  PetscCall(ISDestroy(&pcbddc->DirichletBoundaries));
  pcbddc->DirichletBoundariesLocal = DirichletBoundaries;
  if (isequal == PETSC_FALSE) pcbddc->recompute_topography = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetDirichletBoundariesLocal - Sets the Dirichlet boundary degrees of freedom in local numbering

  Collective

  Input Parameters:
+ pc                  - the preconditioning context
- DirichletBoundaries - index set of Dirichlet boundary degrees of freedom in the numbering of the local `MATIS` matrix

  Level: intermediate

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCGetDirichletBoundariesLocal()`, `PCBDDCSetDirichletBoundaries()`, `MatZeroRows()`, `MatZeroRowsColumns()`
@*/
PetscErrorCode PCBDDCSetDirichletBoundariesLocal(PC pc, IS DirichletBoundaries)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(DirichletBoundaries, IS_CLASSID, 2);
  PetscCheckSameComm(pc, 1, DirichletBoundaries, 2);
  PetscTryMethod(pc, "PCBDDCSetDirichletBoundariesLocal_C", (PC, IS), (pc, DirichletBoundaries));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetNeumannBoundaries_BDDC(PC pc, IS NeumannBoundaries)
{
  PC_BDDC  *pcbddc  = (PC_BDDC *)pc->data;
  PetscBool isequal = PETSC_FALSE;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)NeumannBoundaries));
  if (pcbddc->NeumannBoundaries != NULL) PetscCall(ISEqual(NeumannBoundaries, pcbddc->NeumannBoundaries, &isequal));
  /* last user setting takes precedence -> destroy any other customization */
  PetscCall(ISDestroy(&pcbddc->NeumannBoundariesLocal));
  PetscCall(ISDestroy(&pcbddc->NeumannBoundaries));
  pcbddc->NeumannBoundaries = NeumannBoundaries;
  if (isequal == PETSC_FALSE) pcbddc->recompute_topography = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetNeumannBoundaries - Sets the Neumann boundary degrees of freedom in global numbering

  Collective

  Input Parameters:
+ pc                - the preconditioning context
- NeumannBoundaries - index set of Neumann boundary degrees of freedom in global numbering

  Level: intermediate

  Note:
  Any process can list any global degree of freedom.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCGetNeumannBoundaries()`, `PCBDDCSetNeumannBoundariesLocal()`
@*/
PetscErrorCode PCBDDCSetNeumannBoundaries(PC pc, IS NeumannBoundaries)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(NeumannBoundaries, IS_CLASSID, 2);
  PetscCheckSameComm(pc, 1, NeumannBoundaries, 2);
  PetscTryMethod(pc, "PCBDDCSetNeumannBoundaries_C", (PC, IS), (pc, NeumannBoundaries));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetNeumannBoundariesLocal_BDDC(PC pc, IS NeumannBoundaries)
{
  PC_BDDC  *pcbddc  = (PC_BDDC *)pc->data;
  PetscBool isequal = PETSC_FALSE;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)NeumannBoundaries));
  if (pcbddc->NeumannBoundariesLocal != NULL) PetscCall(ISEqual(NeumannBoundaries, pcbddc->NeumannBoundariesLocal, &isequal));
  /* last user setting takes precedence -> destroy any other customization */
  PetscCall(ISDestroy(&pcbddc->NeumannBoundariesLocal));
  PetscCall(ISDestroy(&pcbddc->NeumannBoundaries));
  pcbddc->NeumannBoundariesLocal = NeumannBoundaries;
  if (isequal == PETSC_FALSE) pcbddc->recompute_topography = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetNeumannBoundariesLocal - Sets the Neumann boundary degrees of freedom in local numbering

  Collective

  Input Parameters:
+ pc                - the preconditioning context
- NeumannBoundaries - index set of Neumann boundary degrees of freedom in the numbering of the local `MATIS` matrix

  Level: intermediate

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCGetNeumannBoundariesLocal()`, `PCBDDCSetNeumannBoundaries()`
@*/
PetscErrorCode PCBDDCSetNeumannBoundariesLocal(PC pc, IS NeumannBoundaries)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(NeumannBoundaries, IS_CLASSID, 2);
  PetscCheckSameComm(pc, 1, NeumannBoundaries, 2);
  PetscTryMethod(pc, "PCBDDCSetNeumannBoundariesLocal_C", (PC, IS), (pc, NeumannBoundaries));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCGetDirichletBoundaries_BDDC(PC pc, IS *DirichletBoundaries)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  *DirichletBoundaries = pcbddc->DirichletBoundaries;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCGetDirichletBoundaries - Gets the Dirichlet boundary degrees of freedom in global numbering

  Not Collective

  Input Parameter:
. pc - the preconditioning context

  Output Parameter:
. DirichletBoundaries - index set of Dirichlet boundary degrees of freedom in global numbering, or `NULL` if not set

  Level: intermediate

  Notes:
  The returned `IS`, if any, is the one supplied to `PCBDDCSetDirichletBoundaries()`.

  The returned `IS` is owned by `pc`; the caller must not destroy it.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetDirichletBoundaries()`, `PCBDDCGetDirichletBoundariesLocal()`
@*/
PetscErrorCode PCBDDCGetDirichletBoundaries(PC pc, IS *DirichletBoundaries)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscUseMethod(pc, "PCBDDCGetDirichletBoundaries_C", (PC, IS *), (pc, DirichletBoundaries));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCGetDirichletBoundariesLocal_BDDC(PC pc, IS *DirichletBoundaries)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  *DirichletBoundaries = pcbddc->DirichletBoundariesLocal;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCGetDirichletBoundariesLocal - Gets the Dirichlet boundary degrees of freedom in local numbering

  Not Collective

  Input Parameter:
. pc - the preconditioning context

  Output Parameter:
. DirichletBoundaries - index set of Dirichlet boundary degrees of freedom in the numbering of the local `MATIS` matrix, or `NULL` if unavailable

  Level: intermediate

  Notes:
  The index set is supplied by `PCBDDCSetDirichletBoundariesLocal()` or obtained from `PCBDDCSetDirichletBoundaries()` during `PCSetUp()`.
  Setup may update the local index set to make the boundary information consistent across shared degrees of freedom.

  The returned `IS` is owned by `pc`; the caller must not destroy it.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetDirichletBoundariesLocal()`, `PCBDDCGetDirichletBoundaries()`, `PCBDDCSetDirichletBoundaries()`
@*/
PetscErrorCode PCBDDCGetDirichletBoundariesLocal(PC pc, IS *DirichletBoundaries)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscUseMethod(pc, "PCBDDCGetDirichletBoundariesLocal_C", (PC, IS *), (pc, DirichletBoundaries));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCGetNeumannBoundaries_BDDC(PC pc, IS *NeumannBoundaries)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  *NeumannBoundaries = pcbddc->NeumannBoundaries;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCGetNeumannBoundaries - Gets the Neumann boundary degrees of freedom in global numbering

  Not Collective

  Input Parameter:
. pc - the preconditioning context

  Output Parameter:
. NeumannBoundaries - index set of Neumann boundary degrees of freedom in global numbering, or `NULL` if not set

  Level: intermediate

  Notes:
  The returned `IS`, if any, is the one supplied to `PCBDDCSetNeumannBoundaries()`.

  The returned `IS` is owned by `pc`; the caller must not destroy it.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetNeumannBoundaries()`, `PCBDDCGetNeumannBoundariesLocal()`
@*/
PetscErrorCode PCBDDCGetNeumannBoundaries(PC pc, IS *NeumannBoundaries)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscUseMethod(pc, "PCBDDCGetNeumannBoundaries_C", (PC, IS *), (pc, NeumannBoundaries));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCGetNeumannBoundariesLocal_BDDC(PC pc, IS *NeumannBoundaries)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  *NeumannBoundaries = pcbddc->NeumannBoundariesLocal;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCGetNeumannBoundariesLocal - Gets the Neumann boundary degrees of freedom in local numbering

  Not Collective

  Input Parameter:
. pc - the preconditioning context

  Output Parameter:
. NeumannBoundaries - index set of Neumann boundary degrees of freedom in the numbering of the local `MATIS` matrix, or `NULL` if unavailable

  Level: intermediate

  Notes:
  The index set is supplied by `PCBDDCSetNeumannBoundariesLocal()` or obtained from `PCBDDCSetNeumannBoundaries()` during `PCSetUp()`.
  Setup may update the local index set to make the boundary information consistent across shared degrees of freedom.

  The returned `IS` is owned by `pc`; the caller must not destroy it.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetNeumannBoundaries()`, `PCBDDCSetNeumannBoundariesLocal()`, `PCBDDCGetNeumannBoundaries()`
@*/
PetscErrorCode PCBDDCGetNeumannBoundariesLocal(PC pc, IS *NeumannBoundaries)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscUseMethod(pc, "PCBDDCGetNeumannBoundariesLocal_C", (PC, IS *), (pc, NeumannBoundaries));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetLocalAdjacencyGraph_BDDC(PC pc, PetscInt nvtxs, const PetscInt xadj[], const PetscInt adjncy[], PetscCopyMode copymode)
{
  PC_BDDC    *pcbddc    = (PC_BDDC *)pc->data;
  PCBDDCGraph mat_graph = pcbddc->mat_graph;
  PetscBool   same_data = PETSC_FALSE;

  PetscFunctionBegin;
  if (!nvtxs) {
    if (copymode == PETSC_OWN_POINTER) {
      PetscCall(PetscFree(xadj));
      PetscCall(PetscFree(adjncy));
    }
    PetscCall(PCBDDCGraphResetCSR(mat_graph));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  if (mat_graph->nvtxs == nvtxs && mat_graph->freecsr == PETSC_TRUE) { /* we own the data */
    if (mat_graph->xadj == xadj && mat_graph->adjncy == adjncy) same_data = PETSC_TRUE;
    if (same_data == PETSC_FALSE && mat_graph->xadj[nvtxs] == xadj[nvtxs]) {
      PetscCall(PetscArraycmp(xadj, mat_graph->xadj, nvtxs + 1, &same_data));
      if (same_data == PETSC_TRUE) PetscCall(PetscArraycmp(adjncy, mat_graph->adjncy, xadj[nvtxs], &same_data));
    }
  }
  if (same_data == PETSC_FALSE) {
    /* free old CSR */
    PetscCall(PCBDDCGraphResetCSR(mat_graph));
    /* get CSR into graph structure */
    if (copymode == PETSC_COPY_VALUES) {
      PetscCall(PetscMalloc1(nvtxs + 1, &mat_graph->xadj));
      PetscCall(PetscMalloc1(xadj[nvtxs], &mat_graph->adjncy));
      PetscCall(PetscArraycpy(mat_graph->xadj, xadj, nvtxs + 1));
      PetscCall(PetscArraycpy(mat_graph->adjncy, adjncy, xadj[nvtxs]));
      mat_graph->freecsr = PETSC_TRUE;
    } else if (copymode == PETSC_OWN_POINTER) {
      mat_graph->xadj    = (PetscInt *)xadj;
      mat_graph->adjncy  = (PetscInt *)adjncy;
      mat_graph->freecsr = PETSC_TRUE;
    } else if (copymode == PETSC_USE_POINTER) {
      mat_graph->xadj    = (PetscInt *)xadj;
      mat_graph->adjncy  = (PetscInt *)adjncy;
      mat_graph->freecsr = PETSC_FALSE;
    } else SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unsupported copy mode %d", copymode);
    mat_graph->nvtxs_csr         = nvtxs;
    pcbddc->recompute_topography = PETSC_TRUE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetLocalAdjacencyGraph - Sets the adjacency graph of the local degrees of freedom in CSR format

  Not Collective

  Input Parameters:
+ pc       - the preconditioning context
. nvtxs    - number of local graph vertices, equal to the number of local degrees of freedom
. xadj     - CSR row offsets, of length `nvtxs` + 1
. adjncy   - CSR column indices, of length `xadj[nvtxs]`
- copymode - `PETSC_COPY_VALUES`, `PETSC_USE_POINTER`, or `PETSC_OWN_POINTER`

  Level: intermediate

  Notes:
  Graph vertices use the numbering of the local `MATIS` matrix. The CSR arrays use zero-based indexing.
  A degree of freedom `i` is considered connected to all local degrees of freedom if `xadj[i+1] - xadj[i] == 1`
  and `adjncy[xadj[i]]` is negative.

  With `PETSC_COPY_VALUES`, the arrays are copied. With `PETSC_OWN_POINTER`, ownership of the arrays is transferred to `pc`;
  the arrays must have been allocated with `PetscMalloc()`. With `PETSC_USE_POINTER`, the caller must keep the arrays valid
  and unchanged until the graph is replaced or the preconditioner is reset or destroyed.

  Passing `nvtxs` equal to 0 clears the user-defined graph.

.seealso: [](ch_ksp), `PCBDDC`, `PetscCopyMode`
@*/
PetscErrorCode PCBDDCSetLocalAdjacencyGraph(PC pc, PetscInt nvtxs, const PetscInt xadj[], const PetscInt adjncy[], PetscCopyMode copymode)
{
  PetscBool f = PETSC_FALSE;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  if (nvtxs) {
    PetscAssertPointer(xadj, 3);
    if (xadj[nvtxs]) PetscAssertPointer(adjncy, 4);
  }
  PetscTryMethod(pc, "PCBDDCSetLocalAdjacencyGraph_C", (PC, PetscInt, const PetscInt[], const PetscInt[], PetscCopyMode), (pc, nvtxs, xadj, adjncy, copymode));
  /* free arrays if PCBDDC is not the PC type */
  PetscCall(PetscObjectHasFunction((PetscObject)pc, "PCBDDCSetLocalAdjacencyGraph_C", &f));
  if (f == PETSC_FALSE && copymode == PETSC_OWN_POINTER) {
    PetscCall(PetscFree(xadj));
    PetscCall(PetscFree(adjncy));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetDofsSplittingLocal_BDDC(PC pc, PetscInt n_is, IS ISForDofs[])
{
  PC_BDDC  *pcbddc = (PC_BDDC *)pc->data;
  PetscInt  i;
  PetscBool isequal = PETSC_FALSE;

  PetscFunctionBegin;
  if (pcbddc->n_ISForDofsLocal == n_is) {
    for (i = 0; i < n_is; i++) {
      PetscBool isequalt;
      PetscCall(ISEqual(ISForDofs[i], pcbddc->ISForDofsLocal[i], &isequalt));
      if (isequalt == PETSC_FALSE) break;
    }
    if (i == n_is) isequal = PETSC_TRUE;
  }
  for (i = 0; i < n_is; i++) PetscCall(PetscObjectReference((PetscObject)ISForDofs[i]));
  /* Destroy ISes if they were already set */
  for (i = 0; i < pcbddc->n_ISForDofsLocal; i++) PetscCall(ISDestroy(&pcbddc->ISForDofsLocal[i]));
  PetscCall(PetscFree(pcbddc->ISForDofsLocal));
  /* last user setting takes precedence -> destroy any other customization */
  for (i = 0; i < pcbddc->n_ISForDofs; i++) PetscCall(ISDestroy(&pcbddc->ISForDofs[i]));
  PetscCall(PetscFree(pcbddc->ISForDofs));
  pcbddc->n_ISForDofs = 0;
  /* allocate space then set */
  if (n_is) PetscCall(PetscMalloc1(n_is, &pcbddc->ISForDofsLocal));
  for (i = 0; i < n_is; i++) pcbddc->ISForDofsLocal[i] = ISForDofs[i];
  pcbddc->n_ISForDofsLocal = n_is;
  if (n_is) pcbddc->user_provided_isfordofs = PETSC_TRUE;
  if (isequal == PETSC_FALSE) pcbddc->recompute_topography = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetDofsSplittingLocal - Sets the fields of the local subdomain matrix

  Collective

  Input Parameters:
+ pc        - the preconditioning context
. n_is      - number of index sets defining the fields, must be the same on all MPI processes
- ISForDofs - array of `n_is` index sets describing the fields in the numbering of the local `MATIS` matrix

  Level: intermediate

  Note:
  Degrees of freedom not listed in any index set belong to the complement field.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetDofsSplitting()`
@*/
PetscErrorCode PCBDDCSetDofsSplittingLocal(PC pc, PetscInt n_is, IS ISForDofs[])
{
  PetscInt i;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidLogicalCollectiveInt(pc, n_is, 2);
  for (i = 0; i < n_is; i++) {
    PetscCheckSameComm(pc, 1, ISForDofs[i], 3);
    PetscValidHeaderSpecific(ISForDofs[i], IS_CLASSID, 3);
  }
  PetscTryMethod(pc, "PCBDDCSetDofsSplittingLocal_C", (PC, PetscInt, IS[]), (pc, n_is, ISForDofs));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCSetDofsSplitting_BDDC(PC pc, PetscInt n_is, IS ISForDofs[])
{
  PC_BDDC  *pcbddc = (PC_BDDC *)pc->data;
  PetscInt  i;
  PetscBool isequal = PETSC_FALSE;

  PetscFunctionBegin;
  if (pcbddc->n_ISForDofs == n_is) {
    for (i = 0; i < n_is; i++) {
      PetscBool isequalt;
      PetscCall(ISEqual(ISForDofs[i], pcbddc->ISForDofs[i], &isequalt));
      if (isequalt == PETSC_FALSE) break;
    }
    if (i == n_is) isequal = PETSC_TRUE;
  }
  for (i = 0; i < n_is; i++) PetscCall(PetscObjectReference((PetscObject)ISForDofs[i]));
  /* Destroy ISes if they were already set */
  for (i = 0; i < pcbddc->n_ISForDofs; i++) PetscCall(ISDestroy(&pcbddc->ISForDofs[i]));
  PetscCall(PetscFree(pcbddc->ISForDofs));
  /* last user setting takes precedence -> destroy any other customization */
  for (i = 0; i < pcbddc->n_ISForDofsLocal; i++) PetscCall(ISDestroy(&pcbddc->ISForDofsLocal[i]));
  PetscCall(PetscFree(pcbddc->ISForDofsLocal));
  pcbddc->n_ISForDofsLocal = 0;
  /* allocate space then set */
  if (n_is) PetscCall(PetscMalloc1(n_is, &pcbddc->ISForDofs));
  for (i = 0; i < n_is; i++) pcbddc->ISForDofs[i] = ISForDofs[i];
  pcbddc->n_ISForDofs = n_is;
  if (n_is) pcbddc->user_provided_isfordofs = PETSC_TRUE;
  if (isequal == PETSC_FALSE) pcbddc->recompute_topography = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCSetDofsSplitting - Sets the fields of the global matrix

  Collective

  Input Parameters:
+ pc        - the preconditioning context
. n_is      - number of index sets defining the fields, must be the same on all MPI processes
- ISForDofs - array of `n_is` index sets describing the fields in global numbering

  Level: intermediate

  Note:
  Any process can list any global degree of freedom. Degrees of freedom not listed in any index set belong to the complement field.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCSetDofsSplittingLocal()`
@*/
PetscErrorCode PCBDDCSetDofsSplitting(PC pc, PetscInt n_is, IS ISForDofs[])
{
  PetscInt i;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidLogicalCollectiveInt(pc, n_is, 2);
  for (i = 0; i < n_is; i++) {
    PetscValidHeaderSpecific(ISForDofs[i], IS_CLASSID, 3);
    PetscCheckSameComm(pc, 1, ISForDofs[i], 3);
  }
  PetscTryMethod(pc, "PCBDDCSetDofsSplitting_C", (PC, PetscInt, IS[]), (pc, n_is, ISForDofs));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPreSolve_BDDC(PC pc, KSP ksp, Vec rhs, Vec x)
{
  PC_BDDC  *pcbddc = (PC_BDDC *)pc->data;
  PC_IS    *pcis   = (PC_IS *)pc->data;
  Vec       used_vec;
  PetscBool iscg, save_rhs = PETSC_TRUE, benign_correction_computed;

  PetscFunctionBegin;
  /* if we are working with CG, one dirichlet solve can be avoided during Krylov iterations */
  if (ksp != NULL) {
    PetscCall(PetscObjectTypeCompareAny((PetscObject)ksp, &iscg, KSPCG, KSPGROPPCG, KSPPIPECG, KSPPIPELCG, KSPPIPECGRR, ""));
    if (pcbddc->benign_apply_coarse_only == PETSC_TRUE || pcbddc->switch_static == PETSC_TRUE || iscg == PETSC_FALSE || pc->mat != pc->pmat) PetscCall(PCBDDCSetUseExactDirichlet(pc, PETSC_FALSE));
  }
  if (pcbddc->benign_apply_coarse_only == PETSC_TRUE || pcbddc->switch_static == PETSC_TRUE || pc->mat != pc->pmat) PetscCall(PCBDDCSetUseExactDirichlet(pc, PETSC_FALSE));

  /* Creates parallel work vectors used in presolve */
  if (pcbddc->original_rhs == NULL) PetscCall(VecDuplicate(pcis->vec1_global, &pcbddc->original_rhs));
  if (pcbddc->temp_solution == NULL) PetscCall(VecDuplicate(pcis->vec1_global, &pcbddc->temp_solution));

  pcbddc->temp_solution_used = PETSC_FALSE;
  if (x != NULL) {
    PetscCall(PetscObjectReference((PetscObject)x));
    used_vec = x;
  } else { /* it can only happen when calling PCBDDCMatFETIDPGetRHS */
    PetscCall(PetscObjectReference((PetscObject)pcbddc->temp_solution));
    used_vec = pcbddc->temp_solution;
    PetscCall(VecSet(used_vec, 0.0));
    pcbddc->temp_solution_used = PETSC_TRUE;
    PetscCall(VecCopy(rhs, pcbddc->original_rhs));
    save_rhs                  = PETSC_FALSE;
    pcbddc->eliminate_dirdofs = PETSC_TRUE;
  }

  /* hack into ksp data structure since PCPreSolve comes earlier than setting to zero the guess in src/ksp/ksp/interface/itfunc.c */
  if (ksp != NULL) {
    /* store the flag for the initial guess since it will be restored back during PCPostSolve_BDDC */
    PetscCall(KSPGetInitialGuessNonzero(ksp, &pcbddc->ksp_guess_nonzero));
    if (pcbddc->ksp_guess_nonzero == PETSC_FALSE) PetscCall(VecSet(used_vec, 0.0));
  }

  pcbddc->rhs_change = PETSC_FALSE;
  /* Take into account zeroed rows -> change rhs and store solution removed */
  if (rhs != NULL && pcbddc->eliminate_dirdofs == PETSC_TRUE) {
    IS dirIS = NULL;

    /* DirichletBoundariesLocal may not be consistent among neighbours; gets a dirichlet dofs IS from graph (may be cached) */
    PetscCall(PCBDDCGraphGetDirichletDofs(pcbddc->mat_graph, &dirIS));
    if (dirIS != NULL) {
      Mat_IS            *matis = (Mat_IS *)pc->pmat->data;
      PetscInt           dirsize, i, *is_indices;
      PetscScalar       *array_x;
      const PetscScalar *array_diagonal;

      PetscCall(MatGetDiagonal(pc->pmat, pcis->vec1_global));
      PetscCall(VecPointwiseDivide(pcis->vec1_global, rhs, pcis->vec1_global));
      PetscCall(VecScatterBegin(matis->rctx, pcis->vec1_global, pcis->vec2_N, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterEnd(matis->rctx, pcis->vec1_global, pcis->vec2_N, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterBegin(matis->rctx, used_vec, pcis->vec1_N, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterEnd(matis->rctx, used_vec, pcis->vec1_N, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(ISGetLocalSize(dirIS, &dirsize));
      PetscCall(VecGetArray(pcis->vec1_N, &array_x));
      PetscCall(VecGetArrayRead(pcis->vec2_N, &array_diagonal));
      PetscCall(ISGetIndices(dirIS, (const PetscInt **)&is_indices));
      for (i = 0; i < dirsize; i++) array_x[is_indices[i]] = array_diagonal[is_indices[i]];
      PetscCall(ISRestoreIndices(dirIS, (const PetscInt **)&is_indices));
      PetscCall(VecRestoreArrayRead(pcis->vec2_N, &array_diagonal));
      PetscCall(VecRestoreArray(pcis->vec1_N, &array_x));
      PetscCall(VecScatterBegin(matis->rctx, pcis->vec1_N, used_vec, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterEnd(matis->rctx, pcis->vec1_N, used_vec, INSERT_VALUES, SCATTER_REVERSE));
      pcbddc->rhs_change = PETSC_TRUE;
      PetscCall(ISDestroy(&dirIS));
    }
  }

  /* remove the computed solution or the initial guess from the rhs */
  if (pcbddc->rhs_change == PETSC_TRUE || (ksp != NULL && pcbddc->ksp_guess_nonzero == PETSC_TRUE)) {
    /* save the original rhs */
    if (save_rhs == PETSC_TRUE) {
      PetscCall(VecSwap(rhs, pcbddc->original_rhs));
      save_rhs = PETSC_FALSE;
    }
    pcbddc->rhs_change = PETSC_TRUE;
    PetscCall(VecScale(used_vec, -1.0));
    PetscCall(MatMultAdd(pc->mat, used_vec, pcbddc->original_rhs, rhs));
    PetscCall(VecScale(used_vec, -1.0));
    PetscCall(VecCopy(used_vec, pcbddc->temp_solution));
    pcbddc->temp_solution_used = PETSC_TRUE;
    if (ksp != NULL) PetscCall(KSPSetInitialGuessNonzero(ksp, PETSC_FALSE));
  }
  PetscCall(VecDestroy(&used_vec));

  /* compute initial vector in benign space if needed
     and remove non-benign solution from the rhs */
  benign_correction_computed = PETSC_FALSE;
  if (rhs != NULL && pcbddc->benign_compute_correction == PETSC_TRUE && (pcbddc->benign_have_null == PETSC_TRUE || pcbddc->benign_apply_coarse_only == PETSC_TRUE)) {
    /* compute u^*_h using ideas similar to those in Xuemin Tu's PhD thesis (see Section 4.8.1)
       Recursively apply BDDC in the multilevel case */
    if (pcbddc->benign_vec == NULL) PetscCall(VecDuplicate(rhs, &pcbddc->benign_vec));
    /* keep applying coarse solver unless we no longer have benign subdomains */
    pcbddc->benign_apply_coarse_only = pcbddc->benign_have_null == PETSC_TRUE ? PETSC_TRUE : PETSC_FALSE;
    if (pcbddc->benign_skip_correction == PETSC_FALSE) {
      PetscCall(PCApply_BDDC(pc, rhs, pcbddc->benign_vec));
      benign_correction_computed = PETSC_TRUE;
      if (pcbddc->temp_solution_used == PETSC_TRUE) PetscCall(VecAXPY(pcbddc->temp_solution, 1.0, pcbddc->benign_vec));
      PetscCall(VecScale(pcbddc->benign_vec, -1.0));
      /* store the original rhs if not done earlier */
      if (save_rhs == PETSC_TRUE) PetscCall(VecSwap(rhs, pcbddc->original_rhs));
      if (pcbddc->rhs_change == PETSC_TRUE) {
        PetscCall(MatMultAdd(pc->mat, pcbddc->benign_vec, rhs, rhs));
      } else {
        PetscCall(MatMultAdd(pc->mat, pcbddc->benign_vec, pcbddc->original_rhs, rhs));
      }
      pcbddc->rhs_change = PETSC_TRUE;
    }
    pcbddc->benign_apply_coarse_only = PETSC_FALSE;
  } else {
    PetscCall(VecDestroy(&pcbddc->benign_vec));
  }

  /* dbg output */
  if (pcbddc->dbg_flag && benign_correction_computed == PETSC_TRUE) {
    Vec v;

    PetscCall(VecDuplicate(pcis->vec1_global, &v));
    if (pcbddc->ChangeOfBasisMatrix != NULL) {
      PetscCall(MatMultTranspose(pcbddc->ChangeOfBasisMatrix, rhs, v));
    } else {
      PetscCall(VecCopy(rhs, v));
    }
    PetscCall(PCBDDCBenignGetOrSetP0(pc, v, PETSC_TRUE));
    PetscCall(PetscViewerASCIIPrintf(pcbddc->dbg_viewer, "LEVEL %" PetscInt_FMT ": is the correction benign?\n", pcbddc->current_level));
    PetscCall(PetscScalarView(pcbddc->benign_n, pcbddc->benign_p0, pcbddc->dbg_viewer));
    PetscCall(PetscViewerFlush(pcbddc->dbg_viewer));
    PetscCall(VecDestroy(&v));
  }

  /* set initial guess if using PCG */
  pcbddc->exact_dirichlet_trick_app = PETSC_FALSE;
  if (x != NULL && pcbddc->use_exact_dirichlet_trick == PETSC_TRUE) {
    PetscCall(VecSet(x, 0.0));
    if (pcbddc->ChangeOfBasisMatrix != NULL && pcbddc->change_interior == PETSC_TRUE) {
      if (benign_correction_computed == PETSC_TRUE) { /* we have already saved the changed rhs */
        PetscCall(VecLockReadPop(pcis->vec1_global));
      } else {
        PetscCall(MatMultTranspose(pcbddc->ChangeOfBasisMatrix, rhs, pcis->vec1_global));
      }
      PetscCall(VecScatterBegin(pcis->global_to_D, pcis->vec1_global, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterEnd(pcis->global_to_D, pcis->vec1_global, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
    } else {
      PetscCall(VecScatterBegin(pcis->global_to_D, rhs, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterEnd(pcis->global_to_D, rhs, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
    }
    PetscCall(PetscLogEventBegin(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
    PetscCall(KSPSolve(pcbddc->ksp_D, pcis->vec1_D, pcis->vec2_D));
    PetscCall(PetscLogEventEnd(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
    PetscCall(KSPCheckSolve(pcbddc->ksp_D, pc, pcis->vec2_D));
    if (pcbddc->ChangeOfBasisMatrix != NULL && pcbddc->change_interior == PETSC_TRUE) {
      PetscCall(VecSet(pcis->vec1_global, 0.));
      PetscCall(VecScatterBegin(pcis->global_to_D, pcis->vec2_D, pcis->vec1_global, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterEnd(pcis->global_to_D, pcis->vec2_D, pcis->vec1_global, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(MatMult(pcbddc->ChangeOfBasisMatrix, pcis->vec1_global, x));
    } else {
      PetscCall(VecScatterBegin(pcis->global_to_D, pcis->vec2_D, x, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterEnd(pcis->global_to_D, pcis->vec2_D, x, INSERT_VALUES, SCATTER_REVERSE));
    }
    if (ksp != NULL) PetscCall(KSPSetInitialGuessNonzero(ksp, PETSC_TRUE));
    pcbddc->exact_dirichlet_trick_app = PETSC_TRUE;
  } else if (pcbddc->ChangeOfBasisMatrix != NULL && pcbddc->change_interior == PETSC_TRUE && benign_correction_computed == PETSC_TRUE && pcbddc->use_exact_dirichlet_trick == PETSC_TRUE) {
    PetscCall(VecLockReadPop(pcis->vec1_global));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPostSolve_BDDC(PC pc, KSP ksp, Vec rhs, Vec x)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  /* add solution removed in presolve */
  if (x != NULL && pcbddc->rhs_change == PETSC_TRUE) {
    if (pcbddc->temp_solution_used == PETSC_TRUE) PetscCall(VecAXPY(x, 1.0, pcbddc->temp_solution));
    else if (pcbddc->benign_compute_correction == PETSC_TRUE && pcbddc->benign_vec != NULL) PetscCall(VecAXPY(x, -1.0, pcbddc->benign_vec));
    /* restore to original state (not for FETI-DP) */
    if (ksp != NULL) pcbddc->temp_solution_used = PETSC_FALSE;
  }

  /* restore rhs to its original state (not needed for FETI-DP) */
  if (rhs != NULL && pcbddc->rhs_change == PETSC_TRUE) {
    PetscCall(VecSwap(rhs, pcbddc->original_rhs));
    pcbddc->rhs_change = PETSC_FALSE;
  }
  /* restore ksp guess state */
  if (ksp != NULL) {
    PetscCall(KSPSetInitialGuessNonzero(ksp, pcbddc->ksp_guess_nonzero));
    /* reset flag for exact dirichlet trick */
    pcbddc->exact_dirichlet_trick_app = PETSC_FALSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCSetUp_BDDC(PC pc)
{
  PC_BDDC        *pcbddc = (PC_BDDC *)pc->data;
  PCBDDCSubSchurs sub_schurs;
  Mat_IS         *matis;
  MatNullSpace    nearnullspace;
  Mat             lA;
  IS              lP, zerodiag = NULL;
  PetscInt        nrows, ncols;
  PetscMPIInt     size;
  PetscBool       computesubschurs;
  PetscBool       computeconstraintsmatrix;
  PetscBool       new_nearnullspace_provided, ismatis;
  PetscBool       isset, issym, isspd;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)pc->pmat, MATIS, &ismatis));
  PetscCheck(ismatis == PETSC_TRUE, PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_WRONG, "PCBDDC preconditioner requires matrix of type MATIS");
  PetscCall(MatGetSize(pc->pmat, &nrows, &ncols));
  PetscCheck(nrows == ncols, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "PCBDDC preconditioner requires a square matrix for constructing the preconditioner");
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)pc), &size));

  matis = (Mat_IS *)pc->pmat->data;
  /* the following lines of code should be replaced by a better logic between PCIS, PCNN, PCBDDC and other future nonoverlapping preconditioners */
  /* For BDDC we need to define a local "Neumann" problem different to that defined in PCISSetUp
     Also, BDDC builds its own KSP for the Dirichlet problem */
  if (pc->setupcalled == PETSC_FALSE || pc->flag == DIFFERENT_NONZERO_PATTERN) pcbddc->recompute_topography = PETSC_TRUE;
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &pcbddc->recompute_topography, 1, MPI_C_BOOL, MPI_LOR, PetscObjectComm((PetscObject)pc)));
  if (pcbddc->recompute_topography == PETSC_TRUE) {
    pcbddc->graphanalyzed    = PETSC_FALSE;
    computeconstraintsmatrix = PETSC_TRUE;
  } else {
    computeconstraintsmatrix = PETSC_FALSE;
  }

  /* check parameters' compatibility */
  if (pcbddc->use_deluxe_scaling == PETSC_FALSE) pcbddc->deluxe_zerorows = PETSC_FALSE;
  pcbddc->adaptive_selection   = (PetscBool)(pcbddc->adaptive_threshold[0] != 0.0 || pcbddc->adaptive_threshold[1] != 0.0);
  pcbddc->use_deluxe_scaling   = (PetscBool)(pcbddc->use_deluxe_scaling == PETSC_TRUE && (size > 1 || matis->allow_repeated == PETSC_TRUE));
  pcbddc->adaptive_selection   = (PetscBool)(pcbddc->adaptive_selection == PETSC_TRUE && (size > 1 || matis->allow_repeated == PETSC_TRUE));
  pcbddc->adaptive_userdefined = (PetscBool)(pcbddc->adaptive_selection == PETSC_TRUE && pcbddc->adaptive_userdefined == PETSC_TRUE);
  if (pcbddc->adaptive_selection == PETSC_TRUE) pcbddc->use_faces = PETSC_TRUE;

  computesubschurs = (PetscBool)(pcbddc->adaptive_selection == PETSC_TRUE || pcbddc->use_deluxe_scaling == PETSC_TRUE);

  /* activate all connected components if the netflux has been requested */
  if (pcbddc->compute_nonetflux == PETSC_TRUE) {
    pcbddc->use_vertices = PETSC_TRUE;
    pcbddc->use_edges    = PETSC_TRUE;
    pcbddc->use_faces    = PETSC_TRUE;
  }

  /* Get stdout for dbg */
  if (pcbddc->dbg_flag) {
    if (pcbddc->dbg_viewer == NULL) pcbddc->dbg_viewer = PETSC_VIEWER_STDOUT_(PetscObjectComm((PetscObject)pc));
    PetscCall(PetscViewerASCIIPushSynchronized(pcbddc->dbg_viewer));
    PetscCall(PetscViewerASCIIAddTab(pcbddc->dbg_viewer, 2 * pcbddc->current_level));
  }

  /* process topology information */
  PetscCall(PetscLogEventBegin(PC_BDDC_Topology[pcbddc->current_level], pc, 0, 0, 0));
  if (pcbddc->recompute_topography == PETSC_TRUE) {
    PetscCall(PCBDDCComputeLocalTopologyInfo(pc));
    if (pcbddc->discretegradient != NULL) PetscCall(PCBDDCNedelecSupport(pc));
  }
  if (pcbddc->corner_selected == PETSC_TRUE) pcbddc->use_vertices = PETSC_TRUE;

  /* change basis if requested by the user */
  if (pcbddc->user_ChangeOfBasisMatrix != NULL) {
    /* use_change_of_basis flag is used to automatically compute a change of basis from constraints */
    pcbddc->use_change_of_basis = PETSC_FALSE;
    PetscCall(PCBDDCComputeLocalMatrix(pc, pcbddc->user_ChangeOfBasisMatrix));
  } else {
    PetscCall(MatDestroy(&pcbddc->local_mat));
    PetscCall(PetscObjectReference((PetscObject)matis->A));
    pcbddc->local_mat = matis->A;
  }

  /*
     Compute change of basis on local pressures (aka zerodiag dofs) with the benign trick
     This should come earlier than PCISSetUp for extracting the correct subdomain matrices
  */
  PetscCall(PCBDDCBenignShellMat(pc, PETSC_TRUE));
  if (pcbddc->benign_saddle_point == PETSC_TRUE) {
    PC_IS *pcis = (PC_IS *)pc->data;

    if (pcbddc->user_ChangeOfBasisMatrix != NULL || pcbddc->use_change_of_basis == PETSC_TRUE || computesubschurs == PETSC_FALSE) pcbddc->benign_change_explicit = PETSC_TRUE;
    /* detect local saddle point and change the basis in pcbddc->local_mat */
    PetscCall(PCBDDCBenignDetectSaddlePoint(pc, (PetscBool)(pcbddc->recompute_topography == PETSC_FALSE), &zerodiag));
    /* pop B0 mat from local mat */
    PetscCall(PCBDDCBenignPopOrPushB0(pc, PETSC_TRUE));
    /* give pcis a hint to not reuse submatrices during PCISCreate */
    if (pc->flag == SAME_NONZERO_PATTERN && pcis->reusesubmatrices == PETSC_TRUE) {
      if (pcbddc->benign_n && (pcbddc->benign_change_explicit == PETSC_TRUE || pcbddc->dbg_flag)) {
        pcis->reusesubmatrices = PETSC_FALSE;
      } else {
        pcis->reusesubmatrices = PETSC_TRUE;
      }
    } else {
      pcis->reusesubmatrices = PETSC_FALSE;
    }
  }

  /* propagate relevant information */
  PetscCall(MatIsSymmetricKnown(matis->A, &isset, &issym));
  if (isset == PETSC_TRUE) PetscCall(MatSetOption(pcbddc->local_mat, MAT_SYMMETRIC, issym));
  PetscCall(MatIsSPDKnown(matis->A, &isset, &isspd));
  if (isset == PETSC_TRUE) PetscCall(MatSetOption(pcbddc->local_mat, MAT_SPD, isspd));

  /* Set up all the "iterative substructuring" common block without computing solvers */
  {
    Mat temp_mat;

    temp_mat = matis->A;
    matis->A = pcbddc->local_mat;
    PetscCall(PCISSetUp(pc, PETSC_TRUE, PETSC_FALSE));
    pcbddc->local_mat = matis->A;
    matis->A          = temp_mat;
  }

  /* Analyze interface */
  if (pcbddc->graphanalyzed == PETSC_FALSE) {
    PetscCall(PCBDDCAnalyzeInterface(pc));
    computeconstraintsmatrix = PETSC_TRUE;
    PetscCheck(!(pcbddc->adaptive_selection == PETSC_TRUE && pcbddc->use_deluxe_scaling == PETSC_FALSE && pcbddc->mat_graph->twodim == PETSC_FALSE), PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Cannot compute the adaptive primal space for a problem with 3D edges without deluxe scaling");
    PetscCall(MatNullSpaceDestroy(&pcbddc->nonetflux));
    if (pcbddc->compute_nonetflux == PETSC_TRUE) {
      PetscCheck(pcbddc->divudotp != NULL, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Missing divudotp operator");
      PetscCall(PCBDDCComputeNoNetFlux(pc->pmat, pcbddc->divudotp, pcbddc->divudotp_trans, pcbddc->divudotp_vl2l, pcbddc->mat_graph, &pcbddc->nonetflux));
    }
  }
  PetscCall(PetscLogEventEnd(PC_BDDC_Topology[pcbddc->current_level], pc, 0, 0, 0));

  /* check existence of a divergence free extension, i.e.
     b(v_I,p_0) = 0 for all v_I (raise error if not).
     Also, check that PCBDDCBenignGetOrSetP0 works */
  if (pcbddc->benign_saddle_point == PETSC_TRUE && pcbddc->dbg_flag > 1) PetscCall(PCBDDCBenignCheck(pc, zerodiag));
  PetscCall(ISDestroy(&zerodiag));

  /* Setup local dirichlet solver ksp_D and sub_schurs solvers */
  if (computesubschurs == PETSC_TRUE && pcbddc->recompute_topography == PETSC_TRUE) PetscCall(PCBDDCInitSubSchurs(pc));
  /* SetUp Scaling operator (scaling matrices could be needed in SubSchursSetUp)*/
  if (pcbddc->use_deluxe_scaling == PETSC_FALSE) PetscCall(PCBDDCScalingSetUp(pc));

  /* finish setup solvers and do adaptive selection of constraints */
  sub_schurs = pcbddc->sub_schurs;
  if (sub_schurs != NULL && sub_schurs->schur_explicit == PETSC_TRUE) {
    if (computesubschurs == PETSC_TRUE) PetscCall(PCBDDCSetUpSubSchurs(pc));
    PetscCall(PCBDDCSetUpLocalSolvers(pc, PETSC_TRUE, PETSC_FALSE));
  } else {
    PetscCall(PCBDDCSetUpLocalSolvers(pc, PETSC_TRUE, PETSC_FALSE));
    if (computesubschurs == PETSC_TRUE) PetscCall(PCBDDCSetUpSubSchurs(pc));
  }
  if (pcbddc->adaptive_selection == PETSC_TRUE) {
    PetscCall(PCBDDCAdaptiveSelection(pc));
    computeconstraintsmatrix = PETSC_TRUE;
  }

  /* infer if NullSpace object attached to Mat via MatSetNearNullSpace has changed */
  new_nearnullspace_provided = PETSC_FALSE;
  PetscCall(MatGetNearNullSpace(pc->pmat, &nearnullspace));
  if (pcbddc->onearnullspace != NULL) { /* already used nearnullspace */
    if (nearnullspace == NULL) {        /* near null space attached to mat has been destroyed */
      new_nearnullspace_provided = PETSC_TRUE;
    } else {
      /* determine if the two nullspaces are different (should be lightweight) */
      if (nearnullspace != pcbddc->onearnullspace) {
        new_nearnullspace_provided = PETSC_TRUE;
      } else { /* maybe the user has changed the content of the nearnullspace so check vectors ObjectStateId */
        const Vec       *nearnullvecs;
        PetscObjectState state;
        PetscInt         nnsp_size;
        PetscCall(MatNullSpaceGetVecs(nearnullspace, NULL, &nnsp_size, &nearnullvecs));
        for (PetscInt i = 0; i < nnsp_size; i++) {
          PetscCall(PetscObjectStateGet((PetscObject)nearnullvecs[i], &state));
          if (pcbddc->onearnullvecs_state[i] != state) {
            new_nearnullspace_provided = PETSC_TRUE;
            break;
          }
        }
      }
    }
  } else {
    if (nearnullspace == NULL) { /* both nearnullspaces are null */
      new_nearnullspace_provided = PETSC_FALSE;
    } else { /* nearnullspace attached later */
      new_nearnullspace_provided = PETSC_TRUE;
    }
  }

  /* Setup constraints and related work vectors */
  /* reset primal space flags */
  PetscCall(PetscLogEventBegin(PC_BDDC_LocalWork[pcbddc->current_level], pc, 0, 0, 0));
  pcbddc->new_primal_space       = PETSC_FALSE;
  pcbddc->new_primal_space_local = PETSC_FALSE;
  if (computeconstraintsmatrix == PETSC_TRUE || new_nearnullspace_provided == PETSC_TRUE) {
    /* It also sets the primal space flags */
    PetscCall(PCBDDCConstraintsSetUp(pc));
  }
  /* Allocate needed local vectors (which depends on quantities defined during ConstraintsSetUp) */
  PetscCall(PCBDDCSetUpLocalWorkVectors(pc));

  if (pcbddc->use_change_of_basis == PETSC_TRUE) {
    PC_IS *pcis = (PC_IS *)pc->data;

    PetscCall(PCBDDCComputeLocalMatrix(pc, pcbddc->ChangeOfBasisMatrix));
    if (pcbddc->benign_change != NULL) {
      PetscCall(MatDestroy(&pcbddc->benign_B0));
      /* pop B0 from pcbddc->local_mat */
      PetscCall(PCBDDCBenignPopOrPushB0(pc, PETSC_TRUE));
    }
    /* get submatrices */
    PetscCall(MatDestroy(&pcis->A_IB));
    PetscCall(MatDestroy(&pcis->A_BI));
    PetscCall(MatDestroy(&pcis->A_BB));
    PetscCall(MatCreateSubMatrix(pcbddc->local_mat, pcis->is_B_local, pcis->is_B_local, MAT_INITIAL_MATRIX, &pcis->A_BB));
    PetscCall(MatCreateSubMatrix(pcbddc->local_mat, pcis->is_I_local, pcis->is_B_local, MAT_INITIAL_MATRIX, &pcis->A_IB));
    PetscCall(MatCreateSubMatrix(pcbddc->local_mat, pcis->is_B_local, pcis->is_I_local, MAT_INITIAL_MATRIX, &pcis->A_BI));
    /* set flag in pcis to not reuse submatrices during PCISCreate */
    pcis->reusesubmatrices = PETSC_FALSE;
  } else if (pcbddc->user_ChangeOfBasisMatrix == NULL && pcbddc->benign_change == NULL) {
    PetscCall(MatDestroy(&pcbddc->local_mat));
    PetscCall(PetscObjectReference((PetscObject)matis->A));
    pcbddc->local_mat = matis->A;
  }

  /* interface pressure block row for B_C */
  PetscCall(PetscObjectQuery((PetscObject)pc, "__KSPFETIDP_lP", (PetscObject *)&lP));
  PetscCall(PetscObjectQuery((PetscObject)pc, "__KSPFETIDP_lA", (PetscObject *)&lA));
  if (lA != NULL && lP != NULL) {
    PC_IS    *pcis = (PC_IS *)pc->data;
    Mat       B_BI, B_BB, Bt_BI, Bt_BB;
    PetscBool issym;

    PetscCall(MatIsSymmetric(lA, PETSC_SMALL, &issym));
    if (issym == PETSC_TRUE) {
      PetscCall(MatCreateSubMatrix(lA, lP, pcis->is_I_local, MAT_INITIAL_MATRIX, &B_BI));
      PetscCall(MatCreateSubMatrix(lA, lP, pcis->is_B_local, MAT_INITIAL_MATRIX, &B_BB));
      PetscCall(MatCreateTranspose(B_BI, &Bt_BI));
      PetscCall(MatCreateTranspose(B_BB, &Bt_BB));
    } else {
      PetscCall(MatCreateSubMatrix(lA, lP, pcis->is_I_local, MAT_INITIAL_MATRIX, &B_BI));
      PetscCall(MatCreateSubMatrix(lA, lP, pcis->is_B_local, MAT_INITIAL_MATRIX, &B_BB));
      PetscCall(MatCreateSubMatrix(lA, pcis->is_I_local, lP, MAT_INITIAL_MATRIX, &Bt_BI));
      PetscCall(MatCreateSubMatrix(lA, pcis->is_B_local, lP, MAT_INITIAL_MATRIX, &Bt_BB));
    }
    PetscCall(PetscObjectCompose((PetscObject)pc, "__KSPFETIDP_B_BI", (PetscObject)B_BI));
    PetscCall(PetscObjectCompose((PetscObject)pc, "__KSPFETIDP_B_BB", (PetscObject)B_BB));
    PetscCall(PetscObjectCompose((PetscObject)pc, "__KSPFETIDP_Bt_BI", (PetscObject)Bt_BI));
    PetscCall(PetscObjectCompose((PetscObject)pc, "__KSPFETIDP_Bt_BB", (PetscObject)Bt_BB));
    PetscCall(MatDestroy(&B_BI));
    PetscCall(MatDestroy(&B_BB));
    PetscCall(MatDestroy(&Bt_BI));
    PetscCall(MatDestroy(&Bt_BB));
  }
  PetscCall(PetscLogEventEnd(PC_BDDC_LocalWork[pcbddc->current_level], pc, 0, 0, 0));

  /* SetUp coarse and local Neumann solvers */
  PetscCall(PCBDDCSetUpSolvers(pc));
  /* SetUp Scaling operator */
  if (pcbddc->use_deluxe_scaling == PETSC_TRUE) PetscCall(PCBDDCScalingSetUp(pc));

  /* mark topography as done */
  pcbddc->recompute_topography = PETSC_FALSE;

  /* wrap pcis->A_IB and pcis->A_BI if we did not change explicitly the variables on the pressures */
  PetscCall(PCBDDCBenignShellMat(pc, PETSC_FALSE));

  if (pcbddc->dbg_flag) {
    PetscCall(PetscViewerASCIISubtractTab(pcbddc->dbg_viewer, 2 * pcbddc->current_level));
    PetscCall(PetscViewerASCIIPopSynchronized(pcbddc->dbg_viewer));
  }

  { /* Dump customization */
    PetscInt  save_version = PETSC_DECIDE;
    PetscBool flg;
    char      save[PETSC_MAX_PATH_LEN] = {'\0'};

    PetscCall(PetscOptionsGetString(NULL, ((PetscObject)pc)->prefix, "-pc_bddc_save", save, sizeof(save), &flg));
    PetscCall(PetscOptionsGetInt(NULL, ((PetscObject)pc)->prefix, "-pc_bddc_save_version", &save_version, NULL));
    if (flg == PETSC_TRUE) {
      size_t len;

      PetscCall(PetscStrlen(save, &len));
      PetscCall(PCBDDCSaveCustomization(pc, len ? save : NULL, save_version));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCApply_BDDC(PC pc, Vec r, Vec z)
{
  PC_IS            *pcis   = (PC_IS *)pc->data;
  PC_BDDC          *pcbddc = (PC_BDDC *)pc->data;
  Mat               lA     = NULL;
  PetscInt          n_B = pcis->n_B, n_D = pcis->n - n_B;
  const PetscScalar one   = 1.0;
  const PetscScalar m_one = -1.0;
  const PetscScalar zero  = 0.0;
  /* This code is similar to that provided in nn.c for PCNN
   NN interface preconditioner changed to BDDC
   Added support for M_3 preconditioner in the reference article (code is active if pcbddc->switch_static == PETSC_TRUE) */

  PetscFunctionBegin;
  PetscCall(PetscCitationsRegister(citation, &cited));
  if (pcbddc->switch_static == PETSC_TRUE) PetscCall(MatISGetLocalMat(pc->useAmat == PETSC_TRUE ? pc->mat : pc->pmat, &lA));

  if (pcbddc->ChangeOfBasisMatrix != NULL) {
    Vec swap;

    PetscCall(MatMultTranspose(pcbddc->ChangeOfBasisMatrix, r, pcbddc->work_change));
    swap                = pcbddc->work_change;
    pcbddc->work_change = r;
    r                   = swap;
    /* save rhs so that we don't need to apply the change of basis for the exact dirichlet trick in PreSolve */
    if (pcbddc->benign_apply_coarse_only == PETSC_TRUE && pcbddc->use_exact_dirichlet_trick == PETSC_TRUE && pcbddc->change_interior == PETSC_TRUE) {
      PetscCall(VecCopy(r, pcis->vec1_global));
      PetscCall(VecLockReadPush(pcis->vec1_global));
    }
  }
  if (pcbddc->benign_have_null == PETSC_TRUE) { /* get p0 from r */
    PetscCall(PCBDDCBenignGetOrSetP0(pc, r, PETSC_TRUE));
  }
  if (pcbddc->interface_extension == PC_BDDC_INTERFACE_EXT_DIRICHLET && pcbddc->exact_dirichlet_trick_app == PETSC_FALSE && pcbddc->benign_apply_coarse_only == PETSC_FALSE) {
    PetscCall(VecCopy(r, z));
    /* First Dirichlet solve */
    PetscCall(VecScatterBegin(pcis->global_to_D, r, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(pcis->global_to_D, r, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
    /*
      Assembling right-hand side for BDDC operator
      - pcis->vec1_D for the Dirichlet part (if needed, i.e. pcbddc->switch_static == PETSC_TRUE)
      - pcis->vec1_B the interface part of the global vector z
    */
    PetscCall(PetscLogEventBegin(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
    if (n_D) {
      PetscCall(KSPSolve(pcbddc->ksp_D, pcis->vec1_D, pcis->vec2_D));
      PetscCall(PetscLogEventEnd(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
      PetscCall(KSPCheckSolve(pcbddc->ksp_D, pc, pcis->vec2_D));
      PetscCall(VecScale(pcis->vec2_D, m_one));
      if (pcbddc->switch_static == PETSC_TRUE) {
        PetscCall(VecSet(pcis->vec1_N, 0.));
        PetscCall(VecScatterBegin(pcis->N_to_D, pcis->vec2_D, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
        PetscCall(VecScatterEnd(pcis->N_to_D, pcis->vec2_D, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
        if (pcbddc->switch_static_change == NULL) PetscCall(MatMult(lA, pcis->vec1_N, pcis->vec2_N));
        else {
          PetscCall(MatMult(pcbddc->switch_static_change, pcis->vec1_N, pcis->vec2_N));
          PetscCall(MatMult(lA, pcis->vec2_N, pcis->vec1_N));
          PetscCall(MatMultTranspose(pcbddc->switch_static_change, pcis->vec1_N, pcis->vec2_N));
        }
        PetscCall(VecScatterBegin(pcis->N_to_D, pcis->vec2_N, pcis->vec1_D, ADD_VALUES, SCATTER_FORWARD));
        PetscCall(VecScatterEnd(pcis->N_to_D, pcis->vec2_N, pcis->vec1_D, ADD_VALUES, SCATTER_FORWARD));
        PetscCall(VecScatterBegin(pcis->N_to_B, pcis->vec2_N, pcis->vec1_B, INSERT_VALUES, SCATTER_FORWARD));
        PetscCall(VecScatterEnd(pcis->N_to_B, pcis->vec2_N, pcis->vec1_B, INSERT_VALUES, SCATTER_FORWARD));
      } else {
        PetscCall(MatMult(pcis->A_BI, pcis->vec2_D, pcis->vec1_B));
      }
    } else {
      PetscCall(PetscLogEventEnd(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
      PetscCall(VecSet(pcis->vec1_B, zero));
    }
    PetscCall(VecScatterBegin(pcis->global_to_B, pcis->vec1_B, z, ADD_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(pcis->global_to_B, pcis->vec1_B, z, ADD_VALUES, SCATTER_REVERSE));
    PetscCall(PCBDDCScalingRestriction(pc, z, pcis->vec1_B));
  } else {
    if (pcbddc->benign_apply_coarse_only == PETSC_FALSE) PetscCall(PCBDDCScalingRestriction(pc, r, pcis->vec1_B));
  }
  if (pcbddc->interface_extension == PC_BDDC_INTERFACE_EXT_LUMP) {
    PetscCheck(pcbddc->switch_static == PETSC_TRUE, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "You forgot to pass -pc_bddc_switch_static");
    PetscCall(VecScatterBegin(pcis->global_to_D, r, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(pcis->global_to_D, r, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
  }

  /* Apply interface preconditioner
     input/output vecs: pcis->vec1_B and pcis->vec1_D */
  PetscCall(PCBDDCApplyInterfacePreconditioner(pc, PETSC_FALSE));

  /* Apply transpose of partition of unity operator */
  PetscCall(PCBDDCScalingExtension(pc, pcis->vec1_B, z));
  if (pcbddc->interface_extension == PC_BDDC_INTERFACE_EXT_LUMP) {
    PetscCall(VecScatterBegin(pcis->global_to_D, pcis->vec1_D, z, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(pcis->global_to_D, pcis->vec1_D, z, INSERT_VALUES, SCATTER_REVERSE));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  /* Second Dirichlet solve and assembling of output */
  PetscCall(VecScatterBegin(pcis->global_to_B, z, pcis->vec1_B, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(pcis->global_to_B, z, pcis->vec1_B, INSERT_VALUES, SCATTER_FORWARD));
  if (n_B) {
    if (pcbddc->switch_static == PETSC_TRUE) {
      PetscCall(VecScatterBegin(pcis->N_to_D, pcis->vec1_D, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterEnd(pcis->N_to_D, pcis->vec1_D, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterBegin(pcis->N_to_B, pcis->vec1_B, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterEnd(pcis->N_to_B, pcis->vec1_B, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
      if (pcbddc->switch_static_change == NULL) PetscCall(MatMult(lA, pcis->vec1_N, pcis->vec2_N));
      else {
        PetscCall(MatMult(pcbddc->switch_static_change, pcis->vec1_N, pcis->vec2_N));
        PetscCall(MatMult(lA, pcis->vec2_N, pcis->vec1_N));
        PetscCall(MatMultTranspose(pcbddc->switch_static_change, pcis->vec1_N, pcis->vec2_N));
      }
      PetscCall(VecScatterBegin(pcis->N_to_D, pcis->vec2_N, pcis->vec3_D, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterEnd(pcis->N_to_D, pcis->vec2_N, pcis->vec3_D, INSERT_VALUES, SCATTER_FORWARD));
    } else {
      PetscCall(MatMult(pcis->A_IB, pcis->vec1_B, pcis->vec3_D));
    }
  } else if (pcbddc->switch_static == PETSC_TRUE) { /* n_B is zero */
    if (pcbddc->switch_static_change == NULL) PetscCall(MatMult(lA, pcis->vec1_D, pcis->vec3_D));
    else {
      PetscCall(MatMult(pcbddc->switch_static_change, pcis->vec1_D, pcis->vec1_N));
      PetscCall(MatMult(lA, pcis->vec1_N, pcis->vec2_N));
      PetscCall(MatMultTranspose(pcbddc->switch_static_change, pcis->vec2_N, pcis->vec3_D));
    }
  }
  PetscCall(PetscLogEventBegin(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
  PetscCall(KSPSolve(pcbddc->ksp_D, pcis->vec3_D, pcis->vec4_D));
  PetscCall(PetscLogEventEnd(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
  PetscCall(KSPCheckSolve(pcbddc->ksp_D, pc, pcis->vec4_D));

  if (pcbddc->exact_dirichlet_trick_app == PETSC_FALSE && pcbddc->benign_apply_coarse_only == PETSC_FALSE) {
    if (pcbddc->switch_static == PETSC_TRUE) PetscCall(VecAXPBYPCZ(pcis->vec2_D, m_one, one, m_one, pcis->vec4_D, pcis->vec1_D));
    else PetscCall(VecAXPBY(pcis->vec2_D, m_one, m_one, pcis->vec4_D));
    PetscCall(VecScatterBegin(pcis->global_to_D, pcis->vec2_D, z, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(pcis->global_to_D, pcis->vec2_D, z, INSERT_VALUES, SCATTER_REVERSE));
  } else {
    if (pcbddc->switch_static == PETSC_TRUE) PetscCall(VecAXPBY(pcis->vec4_D, one, m_one, pcis->vec1_D));
    else PetscCall(VecScale(pcis->vec4_D, m_one));
    PetscCall(VecScatterBegin(pcis->global_to_D, pcis->vec4_D, z, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(pcis->global_to_D, pcis->vec4_D, z, INSERT_VALUES, SCATTER_REVERSE));
  }
  if (pcbddc->benign_have_null == PETSC_TRUE) { /* set p0 (computed in PCBDDCApplyInterface) */
    if (pcbddc->benign_apply_coarse_only == PETSC_TRUE) PetscCall(PetscArrayzero(pcbddc->benign_p0, pcbddc->benign_n));
    PetscCall(PCBDDCBenignGetOrSetP0(pc, z, PETSC_FALSE));
  }

  if (pcbddc->ChangeOfBasisMatrix != NULL) {
    pcbddc->work_change = r;
    PetscCall(VecCopy(z, pcbddc->work_change));
    PetscCall(MatMult(pcbddc->ChangeOfBasisMatrix, pcbddc->work_change, z));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCApplyTranspose_BDDC(PC pc, Vec r, Vec z)
{
  PC_IS            *pcis   = (PC_IS *)pc->data;
  PC_BDDC          *pcbddc = (PC_BDDC *)pc->data;
  Mat               lA     = NULL;
  PetscInt          n_B = pcis->n_B, n_D = pcis->n - n_B;
  const PetscScalar one   = 1.0;
  const PetscScalar m_one = -1.0;
  const PetscScalar zero  = 0.0;

  PetscFunctionBegin;
  PetscCall(PetscCitationsRegister(citation, &cited));
  if (pcbddc->switch_static == PETSC_TRUE) PetscCall(MatISGetLocalMat(pc->useAmat == PETSC_TRUE ? pc->mat : pc->pmat, &lA));
  if (pcbddc->ChangeOfBasisMatrix != NULL) {
    Vec swap;

    PetscCall(MatMultTranspose(pcbddc->ChangeOfBasisMatrix, r, pcbddc->work_change));
    swap                = pcbddc->work_change;
    pcbddc->work_change = r;
    r                   = swap;
    /* save rhs so that we don't need to apply the change of basis for the exact dirichlet trick in PreSolve */
    if (pcbddc->benign_apply_coarse_only == PETSC_TRUE && pcbddc->exact_dirichlet_trick_app == PETSC_TRUE && pcbddc->change_interior == PETSC_TRUE) {
      PetscCall(VecCopy(r, pcis->vec1_global));
      PetscCall(VecLockReadPush(pcis->vec1_global));
    }
  }
  if (pcbddc->benign_have_null == PETSC_TRUE) { /* get p0 from r */
    PetscCall(PCBDDCBenignGetOrSetP0(pc, r, PETSC_TRUE));
  }
  if (pcbddc->exact_dirichlet_trick_app == PETSC_FALSE && pcbddc->benign_apply_coarse_only == PETSC_FALSE) {
    PetscCall(VecCopy(r, z));
    /* First Dirichlet solve */
    PetscCall(VecScatterBegin(pcis->global_to_D, r, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(pcis->global_to_D, r, pcis->vec1_D, INSERT_VALUES, SCATTER_FORWARD));
    /*
      Assembling right-hand side for BDDC operator
      - pcis->vec1_D for the Dirichlet part (if needed, i.e. pcbddc->switch_static == PETSC_TRUE)
      - pcis->vec1_B the interface part of the global vector z
    */
    PetscCall(PetscLogEventBegin(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
    if (n_D) {
      PetscCall(KSPSolveTranspose(pcbddc->ksp_D, pcis->vec1_D, pcis->vec2_D));
      PetscCall(PetscLogEventEnd(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
      PetscCall(KSPCheckSolve(pcbddc->ksp_D, pc, pcis->vec2_D));
      PetscCall(VecScale(pcis->vec2_D, m_one));
      if (pcbddc->switch_static == PETSC_TRUE) {
        PetscCall(VecSet(pcis->vec1_N, 0.));
        PetscCall(VecScatterBegin(pcis->N_to_D, pcis->vec2_D, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
        PetscCall(VecScatterEnd(pcis->N_to_D, pcis->vec2_D, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
        if (pcbddc->switch_static_change == NULL) {
          PetscCall(MatMultTranspose(lA, pcis->vec1_N, pcis->vec2_N));
        } else {
          PetscCall(MatMult(pcbddc->switch_static_change, pcis->vec1_N, pcis->vec2_N));
          PetscCall(MatMultTranspose(lA, pcis->vec2_N, pcis->vec1_N));
          PetscCall(MatMultTranspose(pcbddc->switch_static_change, pcis->vec1_N, pcis->vec2_N));
        }
        PetscCall(VecScatterBegin(pcis->N_to_D, pcis->vec2_N, pcis->vec1_D, ADD_VALUES, SCATTER_FORWARD));
        PetscCall(VecScatterEnd(pcis->N_to_D, pcis->vec2_N, pcis->vec1_D, ADD_VALUES, SCATTER_FORWARD));
        PetscCall(VecScatterBegin(pcis->N_to_B, pcis->vec2_N, pcis->vec1_B, INSERT_VALUES, SCATTER_FORWARD));
        PetscCall(VecScatterEnd(pcis->N_to_B, pcis->vec2_N, pcis->vec1_B, INSERT_VALUES, SCATTER_FORWARD));
      } else {
        PetscCall(MatMultTranspose(pcis->A_IB, pcis->vec2_D, pcis->vec1_B));
      }
    } else {
      PetscCall(PetscLogEventEnd(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
      PetscCall(VecSet(pcis->vec1_B, zero));
    }
    PetscCall(VecScatterBegin(pcis->global_to_B, pcis->vec1_B, z, ADD_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(pcis->global_to_B, pcis->vec1_B, z, ADD_VALUES, SCATTER_REVERSE));
    PetscCall(PCBDDCScalingRestriction(pc, z, pcis->vec1_B));
  } else {
    PetscCall(PCBDDCScalingRestriction(pc, r, pcis->vec1_B));
  }

  /* Apply interface preconditioner
     input/output vecs: pcis->vec1_B and pcis->vec1_D */
  PetscCall(PCBDDCApplyInterfacePreconditioner(pc, PETSC_TRUE));

  /* Apply transpose of partition of unity operator */
  PetscCall(PCBDDCScalingExtension(pc, pcis->vec1_B, z));

  /* Second Dirichlet solve and assembling of output */
  PetscCall(VecScatterBegin(pcis->global_to_B, z, pcis->vec1_B, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(pcis->global_to_B, z, pcis->vec1_B, INSERT_VALUES, SCATTER_FORWARD));
  if (n_B) {
    if (pcbddc->switch_static == PETSC_TRUE) {
      PetscCall(VecScatterBegin(pcis->N_to_D, pcis->vec1_D, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterEnd(pcis->N_to_D, pcis->vec1_D, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterBegin(pcis->N_to_B, pcis->vec1_B, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterEnd(pcis->N_to_B, pcis->vec1_B, pcis->vec1_N, INSERT_VALUES, SCATTER_REVERSE));
      if (pcbddc->switch_static_change == NULL) {
        PetscCall(MatMultTranspose(lA, pcis->vec1_N, pcis->vec2_N));
      } else {
        PetscCall(MatMult(pcbddc->switch_static_change, pcis->vec1_N, pcis->vec2_N));
        PetscCall(MatMultTranspose(lA, pcis->vec2_N, pcis->vec1_N));
        PetscCall(MatMultTranspose(pcbddc->switch_static_change, pcis->vec1_N, pcis->vec2_N));
      }
      PetscCall(VecScatterBegin(pcis->N_to_D, pcis->vec2_N, pcis->vec3_D, INSERT_VALUES, SCATTER_FORWARD));
      PetscCall(VecScatterEnd(pcis->N_to_D, pcis->vec2_N, pcis->vec3_D, INSERT_VALUES, SCATTER_FORWARD));
    } else {
      PetscCall(MatMultTranspose(pcis->A_BI, pcis->vec1_B, pcis->vec3_D));
    }
  } else if (pcbddc->switch_static == PETSC_TRUE) { /* n_B is zero */
    if (pcbddc->switch_static_change == NULL) {
      PetscCall(MatMultTranspose(lA, pcis->vec1_D, pcis->vec3_D));
    } else {
      PetscCall(MatMult(pcbddc->switch_static_change, pcis->vec1_D, pcis->vec1_N));
      PetscCall(MatMultTranspose(lA, pcis->vec1_N, pcis->vec2_N));
      PetscCall(MatMultTranspose(pcbddc->switch_static_change, pcis->vec2_N, pcis->vec3_D));
    }
  }
  PetscCall(PetscLogEventBegin(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
  PetscCall(KSPSolveTranspose(pcbddc->ksp_D, pcis->vec3_D, pcis->vec4_D));
  PetscCall(PetscLogEventEnd(PC_BDDC_Solves[pcbddc->current_level][0], pc, 0, 0, 0));
  PetscCall(KSPCheckSolve(pcbddc->ksp_D, pc, pcis->vec4_D));
  if (pcbddc->exact_dirichlet_trick_app == PETSC_FALSE && pcbddc->benign_apply_coarse_only == PETSC_FALSE) {
    if (pcbddc->switch_static == PETSC_TRUE) PetscCall(VecAXPBYPCZ(pcis->vec2_D, m_one, one, m_one, pcis->vec4_D, pcis->vec1_D));
    else PetscCall(VecAXPBY(pcis->vec2_D, m_one, m_one, pcis->vec4_D));
    PetscCall(VecScatterBegin(pcis->global_to_D, pcis->vec2_D, z, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(pcis->global_to_D, pcis->vec2_D, z, INSERT_VALUES, SCATTER_REVERSE));
  } else {
    if (pcbddc->switch_static == PETSC_TRUE) PetscCall(VecAXPBY(pcis->vec4_D, one, m_one, pcis->vec1_D));
    else PetscCall(VecScale(pcis->vec4_D, m_one));
    PetscCall(VecScatterBegin(pcis->global_to_D, pcis->vec4_D, z, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(pcis->global_to_D, pcis->vec4_D, z, INSERT_VALUES, SCATTER_REVERSE));
  }
  if (pcbddc->benign_have_null == PETSC_TRUE) { /* set p0 (computed in PCBDDCApplyInterface) */
    PetscCall(PCBDDCBenignGetOrSetP0(pc, z, PETSC_FALSE));
  }
  if (pcbddc->ChangeOfBasisMatrix != NULL) {
    pcbddc->work_change = r;
    PetscCall(VecCopy(z, pcbddc->work_change));
    PetscCall(MatMult(pcbddc->ChangeOfBasisMatrix, pcbddc->work_change, z));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCReset_BDDC(PC pc)
{
  PC_BDDC    *pcbddc         = (PC_BDDC *)pc->data;
  PC_IS      *pcis           = (PC_IS *)pc->data;
  PetscScalar scaling_factor = pcis->scaling_factor;

  PetscFunctionBegin;
  /* free BDDC custom data  */
  PetscCall(PCBDDCResetCustomization(pc));
  /* destroy objects related to topography */
  PetscCall(PCBDDCResetTopography(pc));
  /* destroy objects for scaling operator */
  PetscCall(PCBDDCScalingDestroy(pc));
  /* free solvers stuff */
  PetscCall(PCBDDCResetSolvers(pc));
  /* free global vectors needed in presolve */
  PetscCall(VecDestroy(&pcbddc->temp_solution));
  PetscCall(VecDestroy(&pcbddc->original_rhs));
  /* free data created by PCIS */
  PetscCall(PCISReset(pc));

  // Restore the PCIS callbacks and clear derived state while preserving configured options.
  PetscCall(PCISInitialize(pc));
  pcis->scaling_factor              = scaling_factor;
  pcis->n                           = 0;
  pcis->n_B                         = 0;
  pcis->pure_neumann                = PETSC_FALSE;
  pcbddc->exact_dirichlet_trick_app = PETSC_FALSE;
  pcbddc->ksp_guess_nonzero         = PETSC_FALSE;
  pcbddc->rhs_change                = PETSC_FALSE;
  pcbddc->temp_solution_used        = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCDestroy_BDDC(PC pc)
{
  PC_BDDC *pcbddc = (PC_BDDC *)pc->data;

  PetscFunctionBegin;
  PetscCall(PCReset_BDDC(pc));
  PetscCall(PCBDDCGraphDestroy(&pcbddc->mat_graph));
  PetscCall(PCISReset(pc));
  PetscCall(KSPDestroy(&pcbddc->ksp_D));
  PetscCall(KSPDestroy(&pcbddc->ksp_R));
  PetscCall(KSPDestroy(&pcbddc->coarse_ksp));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDiscreteGradient_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDivergenceMat_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetChangeOfBasisMat_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetPrimalVerticesLocalIS_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetPrimalVerticesIS_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetPrimalVerticesLocalIS_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetPrimalVerticesIS_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetCoarseningRatio_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetLevel_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetUseExactDirichlet_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetLevels_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCLoadCustomization_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSaveCustomization_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDirichletBoundaries_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDirichletBoundariesLocal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetNeumannBoundaries_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetNeumannBoundariesLocal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetDirichletBoundaries_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetDirichletBoundariesLocal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetNeumannBoundaries_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetNeumannBoundariesLocal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDofsSplitting_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDofsSplittingLocal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetLocalAdjacencyGraph_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCCreateFETIDPOperators_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCMatFETIDPGetRHS_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCMatFETIDPGetSolution_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPreSolveChangeRHS_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCSetCoordinates_C", NULL));
  PetscCall(PetscFree(pc->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCSetCoordinates_BDDC(PC pc, PetscInt dim, PetscInt nloc, PetscReal *coords)
{
  PC_BDDC    *pcbddc    = (PC_BDDC *)pc->data;
  PCBDDCGraph mat_graph = pcbddc->mat_graph;

  PetscFunctionBegin;
  PetscCall(PetscFree(mat_graph->coords));
  PetscCall(PetscMalloc1(nloc * dim, &mat_graph->coords));
  PetscCall(PetscArraycpy(mat_graph->coords, coords, nloc * dim));
  mat_graph->cnloc = nloc;
  mat_graph->cdim  = dim;
  mat_graph->cloc  = PETSC_FALSE;
  /* flg setup */
  pcbddc->recompute_topography = PETSC_TRUE;
  pcbddc->corner_selected      = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPreSolveChangeRHS_BDDC(PC pc, PetscBool *change)
{
  PetscFunctionBegin;
  *change = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCMatFETIDPGetRHS_BDDC(Mat fetidp_mat, Vec standard_rhs, Vec fetidp_flux_rhs)
{
  FETIDPMat_ctx mat_ctx;
  Vec           work;
  PC_IS        *pcis;
  PC_BDDC      *pcbddc;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(fetidp_mat, &mat_ctx));
  pcis   = (PC_IS *)mat_ctx->pc->data;
  pcbddc = (PC_BDDC *)mat_ctx->pc->data;

  PetscCall(VecSet(fetidp_flux_rhs, 0.0));
  /* copy rhs since we may change it during PCPreSolve_BDDC */
  if (pcbddc->original_rhs == NULL) PetscCall(VecDuplicate(pcis->vec1_global, &pcbddc->original_rhs));
  if (mat_ctx->rhs_flip != NULL) {
    PetscCall(VecPointwiseMult(pcbddc->original_rhs, standard_rhs, mat_ctx->rhs_flip));
  } else {
    PetscCall(VecCopy(standard_rhs, pcbddc->original_rhs));
  }
  if (mat_ctx->g2g_p != NULL) {
    /* interface pressure rhs */
    PetscCall(VecScatterBegin(mat_ctx->g2g_p, fetidp_flux_rhs, pcbddc->original_rhs, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(mat_ctx->g2g_p, fetidp_flux_rhs, pcbddc->original_rhs, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterBegin(mat_ctx->g2g_p, standard_rhs, fetidp_flux_rhs, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(mat_ctx->g2g_p, standard_rhs, fetidp_flux_rhs, INSERT_VALUES, SCATTER_FORWARD));
    if (mat_ctx->rhs_flip == NULL) PetscCall(VecScale(fetidp_flux_rhs, -1.));
  }
  /*
     change of basis for physical rhs if needed
     It also changes the rhs in case of dirichlet boundaries
  */
  PetscCall(PCPreSolve_BDDC(mat_ctx->pc, NULL, pcbddc->original_rhs, NULL));
  if (pcbddc->ChangeOfBasisMatrix != NULL) {
    PetscCall(MatMultTranspose(pcbddc->ChangeOfBasisMatrix, pcbddc->original_rhs, pcbddc->work_change));
    work = pcbddc->work_change;
  } else {
    work = pcbddc->original_rhs;
  }
  /* store vectors for computation of fetidp final solution */
  PetscCall(VecScatterBegin(pcis->global_to_D, work, mat_ctx->temp_solution_D, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(pcis->global_to_D, work, mat_ctx->temp_solution_D, INSERT_VALUES, SCATTER_FORWARD));
  /* scale rhs since it should be unassembled */
  /* TODO use counter scaling? (also below) */
  PetscCall(VecScatterBegin(pcis->global_to_B, work, mat_ctx->temp_solution_B, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(pcis->global_to_B, work, mat_ctx->temp_solution_B, INSERT_VALUES, SCATTER_FORWARD));
  /* Apply partition of unity */
  PetscCall(VecPointwiseMult(mat_ctx->temp_solution_B, pcis->D, mat_ctx->temp_solution_B));
  /* PetscCall(PCBDDCScalingRestriction(mat_ctx->pc,work,mat_ctx->temp_solution_B)); */
  if (pcbddc->switch_static == PETSC_FALSE) {
    /* compute partially subassembled Schur complement right-hand side */
    PetscCall(PetscLogEventBegin(PC_BDDC_Solves[pcbddc->current_level][0], mat_ctx->pc, 0, 0, 0));
    PetscCall(KSPSolve(pcbddc->ksp_D, mat_ctx->temp_solution_D, pcis->vec1_D));
    PetscCall(PetscLogEventEnd(PC_BDDC_Solves[pcbddc->current_level][0], mat_ctx->pc, 0, 0, 0));
    /* Cannot propagate up error in KSPSolve() because there is no access to the PC */
    PetscCall(MatMult(pcis->A_BI, pcis->vec1_D, pcis->vec1_B));
    PetscCall(VecAXPY(mat_ctx->temp_solution_B, -1.0, pcis->vec1_B));
    PetscCall(VecSet(work, 0.0));
    PetscCall(VecScatterBegin(pcis->global_to_B, mat_ctx->temp_solution_B, work, ADD_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(pcis->global_to_B, mat_ctx->temp_solution_B, work, ADD_VALUES, SCATTER_REVERSE));
    /* PetscCall(PCBDDCScalingRestriction(mat_ctx->pc,work,mat_ctx->temp_solution_B)); */
    PetscCall(VecScatterBegin(pcis->global_to_B, work, mat_ctx->temp_solution_B, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(pcis->global_to_B, work, mat_ctx->temp_solution_B, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecPointwiseMult(mat_ctx->temp_solution_B, pcis->D, mat_ctx->temp_solution_B));
  }
  /* BDDC rhs */
  PetscCall(VecCopy(mat_ctx->temp_solution_B, pcis->vec1_B));
  if (pcbddc->switch_static == PETSC_TRUE) PetscCall(VecCopy(mat_ctx->temp_solution_D, pcis->vec1_D));
  /* apply BDDC */
  PetscCall(PetscArrayzero(pcbddc->benign_p0, pcbddc->benign_n));
  PetscCall(PCBDDCApplyInterfacePreconditioner(mat_ctx->pc, PETSC_FALSE));
  PetscCall(PetscArrayzero(pcbddc->benign_p0, pcbddc->benign_n));

  /* Application of B_delta and assembling of rhs for fetidp fluxes */
  PetscCall(MatMult(mat_ctx->B_delta, pcis->vec1_B, mat_ctx->lambda_local));
  PetscCall(VecScatterBegin(mat_ctx->l2g_lambda, mat_ctx->lambda_local, fetidp_flux_rhs, ADD_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(mat_ctx->l2g_lambda, mat_ctx->lambda_local, fetidp_flux_rhs, ADD_VALUES, SCATTER_FORWARD));
  /* Add contribution to interface pressures */
  if (mat_ctx->l2g_p != NULL) {
    PetscCall(VecISSet(pcis->vec1_B, mat_ctx->lP_B, 0));
    PetscCall(MatMult(mat_ctx->B_BB, pcis->vec1_B, mat_ctx->vP));
    if (pcbddc->switch_static == PETSC_TRUE) {
      PetscCall(VecISSet(pcis->vec1_D, mat_ctx->lP_I, 0));
      PetscCall(MatMultAdd(mat_ctx->B_BI, pcis->vec1_D, mat_ctx->vP, mat_ctx->vP));
    }
    PetscCall(VecScatterBegin(mat_ctx->l2g_p, mat_ctx->vP, fetidp_flux_rhs, ADD_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(mat_ctx->l2g_p, mat_ctx->vP, fetidp_flux_rhs, ADD_VALUES, SCATTER_FORWARD));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCMatFETIDPGetRHS - Computes the right-hand side of a FETI-DP system from the physical right-hand side

  Collective

  Input Parameters:
+ fetidp_mat   - the FETI-DP matrix obtained from `PCBDDCCreateFETIDPOperators()`
- standard_rhs - the right-hand side of the original linear system

  Output Parameter:
. fetidp_flux_rhs - vector in which to store the right-hand side of the FETI-DP system

  Level: developer

  Note:
  Most users should employ the `KSP` interface for linear solvers and create a solver of type `KSPFETIDP`.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCCreateFETIDPOperators()`, `PCBDDCMatFETIDPGetSolution()`
@*/
PetscErrorCode PCBDDCMatFETIDPGetRHS(Mat fetidp_mat, Vec standard_rhs, Vec fetidp_flux_rhs)
{
  FETIDPMat_ctx mat_ctx;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(fetidp_mat, MAT_CLASSID, 1);
  PetscValidHeaderSpecific(standard_rhs, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(fetidp_flux_rhs, VEC_CLASSID, 3);
  PetscCall(MatShellGetContext(fetidp_mat, &mat_ctx));
  PetscUseMethod(mat_ctx->pc, "PCBDDCMatFETIDPGetRHS_C", (Mat, Vec, Vec), (fetidp_mat, standard_rhs, fetidp_flux_rhs));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCMatFETIDPGetSolution_BDDC(Mat fetidp_mat, Vec fetidp_flux_sol, Vec standard_sol)
{
  FETIDPMat_ctx mat_ctx;
  PC_IS        *pcis;
  PC_BDDC      *pcbddc;
  Vec           work;

  PetscFunctionBegin;
  PetscCall(MatShellGetContext(fetidp_mat, &mat_ctx));
  pcis   = (PC_IS *)mat_ctx->pc->data;
  pcbddc = (PC_BDDC *)mat_ctx->pc->data;

  /* apply B_delta^T */
  PetscCall(VecSet(pcis->vec1_B, 0.));
  PetscCall(VecScatterBegin(mat_ctx->l2g_lambda, fetidp_flux_sol, mat_ctx->lambda_local, INSERT_VALUES, SCATTER_REVERSE));
  PetscCall(VecScatterEnd(mat_ctx->l2g_lambda, fetidp_flux_sol, mat_ctx->lambda_local, INSERT_VALUES, SCATTER_REVERSE));
  PetscCall(MatMultTranspose(mat_ctx->B_delta, mat_ctx->lambda_local, pcis->vec1_B));
  if (mat_ctx->l2g_p != NULL) {
    PetscCall(VecScatterBegin(mat_ctx->l2g_p, fetidp_flux_sol, mat_ctx->vP, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(mat_ctx->l2g_p, fetidp_flux_sol, mat_ctx->vP, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(MatMultAdd(mat_ctx->Bt_BB, mat_ctx->vP, pcis->vec1_B, pcis->vec1_B));
  }

  /* compute rhs for BDDC application */
  PetscCall(VecAYPX(pcis->vec1_B, -1.0, mat_ctx->temp_solution_B));
  if (pcbddc->switch_static == PETSC_TRUE) {
    PetscCall(VecCopy(mat_ctx->temp_solution_D, pcis->vec1_D));
    if (mat_ctx->l2g_p != NULL) {
      PetscCall(VecScale(mat_ctx->vP, -1.));
      PetscCall(MatMultAdd(mat_ctx->Bt_BI, mat_ctx->vP, pcis->vec1_D, pcis->vec1_D));
    }
  }

  /* apply BDDC */
  PetscCall(PetscArrayzero(pcbddc->benign_p0, pcbddc->benign_n));
  PetscCall(PCBDDCApplyInterfacePreconditioner(mat_ctx->pc, PETSC_FALSE));

  /* put values into global vector */
  if (pcbddc->ChangeOfBasisMatrix != NULL) work = pcbddc->work_change;
  else work = standard_sol;
  PetscCall(VecScatterBegin(pcis->global_to_B, pcis->vec1_B, work, INSERT_VALUES, SCATTER_REVERSE));
  PetscCall(VecScatterEnd(pcis->global_to_B, pcis->vec1_B, work, INSERT_VALUES, SCATTER_REVERSE));
  if (pcbddc->switch_static == PETSC_FALSE) {
    /* compute values into the interior if solved for the partially subassembled Schur complement */
    PetscCall(MatMult(pcis->A_IB, pcis->vec1_B, pcis->vec1_D));
    PetscCall(VecAYPX(pcis->vec1_D, -1.0, mat_ctx->temp_solution_D));
    PetscCall(PetscLogEventBegin(PC_BDDC_Solves[pcbddc->current_level][0], mat_ctx->pc, 0, 0, 0));
    PetscCall(KSPSolve(pcbddc->ksp_D, pcis->vec1_D, pcis->vec1_D));
    PetscCall(PetscLogEventEnd(PC_BDDC_Solves[pcbddc->current_level][0], mat_ctx->pc, 0, 0, 0));
    /* Cannot propagate up error in KSPSolve() because there is no access to the PC */
  }

  PetscCall(VecScatterBegin(pcis->global_to_D, pcis->vec1_D, work, INSERT_VALUES, SCATTER_REVERSE));
  PetscCall(VecScatterEnd(pcis->global_to_D, pcis->vec1_D, work, INSERT_VALUES, SCATTER_REVERSE));
  /* add p0 solution to final solution */
  PetscCall(PCBDDCBenignGetOrSetP0(mat_ctx->pc, work, PETSC_FALSE));
  if (pcbddc->ChangeOfBasisMatrix != NULL) PetscCall(MatMult(pcbddc->ChangeOfBasisMatrix, work, standard_sol));
  PetscCall(PCPostSolve_BDDC(mat_ctx->pc, NULL, NULL, standard_sol));
  if (mat_ctx->g2g_p != NULL) {
    PetscCall(VecScatterBegin(mat_ctx->g2g_p, fetidp_flux_sol, standard_sol, INSERT_VALUES, SCATTER_REVERSE));
    PetscCall(VecScatterEnd(mat_ctx->g2g_p, fetidp_flux_sol, standard_sol, INSERT_VALUES, SCATTER_REVERSE));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCView_BDDCIPC(PC pc, PetscViewer viewer)
{
  BDDCIPC_ctx bddcipc_ctx;
  PetscBool   isascii;

  PetscFunctionBegin;
  PetscCall(PCShellGetContext(pc, &bddcipc_ctx));
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii == PETSC_TRUE) PetscCall(PetscViewerASCIIPrintf(viewer, "BDDC interface preconditioner\n"));
  PetscCall(PetscViewerASCIIPushTab(viewer));
  PetscCall(PCView(bddcipc_ctx->bddc, viewer));
  PetscCall(PetscViewerASCIIPopTab(viewer));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCSetUp_BDDCIPC(PC pc)
{
  BDDCIPC_ctx bddcipc_ctx;
  PetscBool   isbddc;
  Vec         vv;
  IS          is;
  PC_IS      *pcis;

  PetscFunctionBegin;
  PetscCall(PCShellGetContext(pc, &bddcipc_ctx));
  PetscCall(PetscObjectTypeCompare((PetscObject)bddcipc_ctx->bddc, PCBDDC, &isbddc));
  PetscCheck(isbddc == PETSC_TRUE, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Invalid type %s. Must be of type bddc", ((PetscObject)bddcipc_ctx->bddc)->type_name);
  PetscCall(PCSetUp(bddcipc_ctx->bddc));

  /* create interface scatter */
  pcis = (PC_IS *)bddcipc_ctx->bddc->data;
  PetscCall(VecScatterDestroy(&bddcipc_ctx->g2l));
  PetscCall(MatCreateVecs(pc->pmat, &vv, NULL));
  PetscCall(ISRenumber(pcis->is_B_global, NULL, NULL, &is));
  PetscCall(VecScatterCreate(vv, is, pcis->vec1_B, NULL, &bddcipc_ctx->g2l));
  PetscCall(ISDestroy(&is));
  PetscCall(VecDestroy(&vv));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCApply_BDDCIPC(PC pc, Vec r, Vec x)
{
  BDDCIPC_ctx bddcipc_ctx;
  PC_IS      *pcis;
  VecScatter  tmps;

  PetscFunctionBegin;
  PetscCall(PCShellGetContext(pc, &bddcipc_ctx));
  pcis              = (PC_IS *)bddcipc_ctx->bddc->data;
  tmps              = pcis->global_to_B;
  pcis->global_to_B = bddcipc_ctx->g2l;
  PetscCall(PCBDDCScalingRestriction(bddcipc_ctx->bddc, r, pcis->vec1_B));
  PetscCall(PCBDDCApplyInterfacePreconditioner(bddcipc_ctx->bddc, PETSC_FALSE));
  PetscCall(PCBDDCScalingExtension(bddcipc_ctx->bddc, pcis->vec1_B, x));
  pcis->global_to_B = tmps;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCApplyTranspose_BDDCIPC(PC pc, Vec r, Vec x)
{
  BDDCIPC_ctx bddcipc_ctx;
  PC_IS      *pcis;
  VecScatter  tmps;

  PetscFunctionBegin;
  PetscCall(PCShellGetContext(pc, &bddcipc_ctx));
  pcis              = (PC_IS *)bddcipc_ctx->bddc->data;
  tmps              = pcis->global_to_B;
  pcis->global_to_B = bddcipc_ctx->g2l;
  PetscCall(PCBDDCScalingRestriction(bddcipc_ctx->bddc, r, pcis->vec1_B));
  PetscCall(PCBDDCApplyInterfacePreconditioner(bddcipc_ctx->bddc, PETSC_TRUE));
  PetscCall(PCBDDCScalingExtension(bddcipc_ctx->bddc, pcis->vec1_B, x));
  pcis->global_to_B = tmps;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCDestroy_BDDCIPC(PC pc)
{
  BDDCIPC_ctx bddcipc_ctx;

  PetscFunctionBegin;
  PetscCall(PCShellGetContext(pc, &bddcipc_ctx));
  PetscCall(PCDestroy(&bddcipc_ctx->bddc));
  PetscCall(VecScatterDestroy(&bddcipc_ctx->g2l));
  PetscCall(PetscFree(bddcipc_ctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCMatFETIDPGetSolution - Computes the physical solution from the solution of a FETI-DP system

  Collective

  Input Parameters:
+ fetidp_mat      - the FETI-DP matrix obtained from `PCBDDCCreateFETIDPOperators()`
- fetidp_flux_sol - the solution of the FETI-DP linear system

  Output Parameter:
. standard_sol - vector in which to store the solution on the physical domain

  Level: developer

  Note:
  Most users should employ the `KSP` interface for linear solvers and create a solver of type `KSPFETIDP`.

.seealso: [](ch_ksp), `PCBDDC`, `PCBDDCCreateFETIDPOperators()`, `PCBDDCMatFETIDPGetRHS()`
@*/
PetscErrorCode PCBDDCMatFETIDPGetSolution(Mat fetidp_mat, Vec fetidp_flux_sol, Vec standard_sol)
{
  FETIDPMat_ctx mat_ctx;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(fetidp_mat, MAT_CLASSID, 1);
  PetscValidHeaderSpecific(fetidp_flux_sol, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(standard_sol, VEC_CLASSID, 3);
  PetscCall(MatShellGetContext(fetidp_mat, &mat_ctx));
  PetscUseMethod(mat_ctx->pc, "PCBDDCMatFETIDPGetSolution_C", (Mat, Vec, Vec), (fetidp_mat, fetidp_flux_sol, standard_sol));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatISSubMatrixEmbedLocalIS(Mat A, IS oldis, IS *newis)
{
  Mat_IS                *matis = (Mat_IS *)A->data;
  ISLocalToGlobalMapping ltog;
  IS                     is;

  PetscFunctionBegin;
  PetscCheck(matis->getsub_ris != NULL, PetscObjectComm((PetscObject)A), PETSC_ERR_PLIB, "Missing getsub IS");
  PetscCall(ISLocalToGlobalMappingCreateIS(matis->getsub_ris, &ltog));
  PetscCall(ISGlobalToLocalMappingApplyIS(ltog, IS_GTOLM_DROP, oldis, &is));
  PetscCall(ISOnComm(is, PetscObjectComm((PetscObject)A), PETSC_COPY_VALUES, newis));
  PetscCall(ISLocalToGlobalMappingDestroy(&ltog));
  PetscCall(ISDestroy(&is));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCBDDCCreateFETIDPOperators_BDDC(PC pc, PetscBool fully_redundant, const char *prefix, Mat *fetidp_mat, PC *fetidp_pc)
{
  FETIDPMat_ctx fetidpmat_ctx;
  Mat           newmat;
  FETIDPPC_ctx  fetidppc_ctx;
  PC            newpc;
  MPI_Comm      comm;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)pc, &comm));
  /* FETI-DP matrix */
  PetscCall(PCBDDCCreateFETIDPMatContext(pc, &fetidpmat_ctx));
  fetidpmat_ctx->fully_redundant = fully_redundant;
  PetscCall(PCBDDCSetupFETIDPMatContext(fetidpmat_ctx));
  PetscCall(MatCreateShell(comm, fetidpmat_ctx->n, fetidpmat_ctx->n, fetidpmat_ctx->N, fetidpmat_ctx->N, fetidpmat_ctx, &newmat));
  PetscCall(PetscObjectSetName((PetscObject)newmat, fetidpmat_ctx->l2g_lambda_only == NULL ? "F" : "G"));
  PetscCall(MatShellSetOperation(newmat, MATOP_MULT, (PetscErrorCodeFn *)FETIDPMatMult));
  PetscCall(MatShellSetOperation(newmat, MATOP_MULT_TRANSPOSE, (PetscErrorCodeFn *)FETIDPMatMultTranspose));
  PetscCall(MatShellSetOperation(newmat, MATOP_DESTROY, (PetscErrorCodeFn *)PCBDDCDestroyFETIDPMat));
  /* propagate MatOptions */
  {
    PC_BDDC  *pcbddc = (PC_BDDC *)fetidpmat_ctx->pc->data;
    PetscBool isset, issym;

    PetscCall(MatIsSymmetricKnown(pc->mat, &isset, &issym));
    if ((isset == PETSC_TRUE && issym == PETSC_TRUE) || pcbddc->symmetric_primal == PETSC_TRUE) PetscCall(MatSetOption(newmat, MAT_SYMMETRIC, PETSC_TRUE));
  }
  PetscCall(MatSetOptionsPrefix(newmat, prefix));
  PetscCall(MatAppendOptionsPrefix(newmat, "fetidp_"));
  PetscCall(MatSetUp(newmat));
  /* FETI-DP preconditioner */
  PetscCall(PCBDDCCreateFETIDPPCContext(pc, &fetidppc_ctx));
  PetscCall(PCBDDCSetupFETIDPPCContext(newmat, fetidppc_ctx));
  PetscCall(PCCreate(comm, &newpc));
  PetscCall(PCSetOperators(newpc, newmat, newmat));
  PetscCall(PCSetOptionsPrefix(newpc, prefix));
  PetscCall(PCAppendOptionsPrefix(newpc, "fetidp_"));
  PetscCall(PCSetErrorIfFailure(newpc, pc->erroriffailure));
  if (fetidpmat_ctx->l2g_lambda_only == NULL) { /* standard FETI-DP */
    PetscCall(PCSetType(newpc, PCSHELL));
    PetscCall(PCShellSetName(newpc, "FETI-DP multipliers"));
    PetscCall(PCShellSetContext(newpc, fetidppc_ctx));
    PetscCall(PCShellSetApply(newpc, FETIDPPCApply));
    PetscCall(PCShellSetApplyTranspose(newpc, FETIDPPCApplyTranspose));
    PetscCall(PCShellSetView(newpc, FETIDPPCView));
    PetscCall(PCShellSetDestroy(newpc, PCBDDCDestroyFETIDPPC));
  } else { /* saddle-point FETI-DP */
    Mat       M;
    PetscInt  psize;
    PetscBool fake = PETSC_FALSE, isfieldsplit;

    PetscCall(ISViewFromOptions(fetidpmat_ctx->lagrange, NULL, "-lag_view"));
    PetscCall(ISViewFromOptions(fetidpmat_ctx->pressure, NULL, "-press_view"));
    PetscCall(PetscObjectQuery((PetscObject)pc, "__KSPFETIDP_PPmat", (PetscObject *)&M));
    PetscCall(PCSetType(newpc, PCFIELDSPLIT));
    PetscCall(PCFieldSplitSetIS(newpc, "lag", fetidpmat_ctx->lagrange));
    PetscCall(PCFieldSplitSetIS(newpc, "p", fetidpmat_ctx->pressure));
    PetscCall(PCFieldSplitSetType(newpc, PC_COMPOSITE_SCHUR));
    PetscCall(PCFieldSplitSetSchurFactType(newpc, PC_FIELDSPLIT_SCHUR_FACT_DIAG));
    PetscCall(ISGetSize(fetidpmat_ctx->pressure, &psize));
    if (psize != M->rmap->N) {
      Mat      M2;
      PetscInt lpsize;

      fake = PETSC_TRUE;
      PetscCall(ISGetLocalSize(fetidpmat_ctx->pressure, &lpsize));
      PetscCall(MatCreate(comm, &M2));
      PetscCall(MatSetType(M2, MATAIJ));
      PetscCall(MatSetSizes(M2, lpsize, lpsize, psize, psize));
      PetscCall(MatSetUp(M2));
      PetscCall(MatAssemblyBegin(M2, MAT_FINAL_ASSEMBLY));
      PetscCall(MatAssemblyEnd(M2, MAT_FINAL_ASSEMBLY));
      PetscCall(PCFieldSplitSetSchurPre(newpc, PC_FIELDSPLIT_SCHUR_PRE_USER, M2));
      PetscCall(MatDestroy(&M2));
    } else {
      PetscCall(PCFieldSplitSetSchurPre(newpc, PC_FIELDSPLIT_SCHUR_PRE_USER, M));
    }
    PetscCall(PCFieldSplitSetSchurScale(newpc, 1.0));

    /* we need to setfromoptions and setup here to access the blocks */
    PetscCall(PCSetFromOptions(newpc));
    PetscCall(PCSetUp(newpc));

    /* user may have changed the type (e.g. -fetidp_pc_type none) */
    PetscCall(PetscObjectTypeCompare((PetscObject)newpc, PCFIELDSPLIT, &isfieldsplit));
    if (isfieldsplit == PETSC_TRUE) {
      KSP      *ksps;
      PC        ppc, lagpc;
      PetscInt  nn;
      PetscBool ismatis, matisok = PETSC_FALSE, check = PETSC_FALSE;

      /* set the solver for the (0,0) block */
      PetscCall(PCFieldSplitSchurGetSubKSP(newpc, &nn, &ksps));
      if (!nn) { /* not of type PC_COMPOSITE_SCHUR */
        PetscCall(PCFieldSplitGetSubKSP(newpc, &nn, &ksps));
        if (fake == PETSC_FALSE) { /* pass pmat to the pressure solver */
          Mat F;

          PetscCall(KSPGetOperators(ksps[1], &F, NULL));
          PetscCall(KSPSetOperators(ksps[1], F, M));
        }
      } else {
        PetscBool issym, isset;
        Mat       S;

        PetscCall(PCFieldSplitSchurGetS(newpc, &S));
        PetscCall(MatIsSymmetricKnown(newmat, &isset, &issym));
        if (isset == PETSC_TRUE) PetscCall(MatSetOption(S, MAT_SYMMETRIC, issym));
      }
      PetscCall(KSPGetPC(ksps[0], &lagpc));
      PetscCall(PCSetType(lagpc, PCSHELL));
      PetscCall(PCShellSetName(lagpc, "FETI-DP multipliers"));
      PetscCall(PCShellSetContext(lagpc, fetidppc_ctx));
      PetscCall(PCShellSetApply(lagpc, FETIDPPCApply));
      PetscCall(PCShellSetApplyTranspose(lagpc, FETIDPPCApplyTranspose));
      PetscCall(PCShellSetView(lagpc, FETIDPPCView));
      PetscCall(PCShellSetDestroy(lagpc, PCBDDCDestroyFETIDPPC));

      /* Olof's idea: interface Schur complement preconditioner for the mass matrix */
      PetscCall(KSPGetPC(ksps[1], &ppc));
      if (fake == PETSC_TRUE) {
        PC_BDDC       *pcbddc = (PC_BDDC *)fetidpmat_ctx->pc->data;
        BDDCIPC_ctx    bddcipc_ctx;
        PetscContainer c;

        matisok = PETSC_TRUE;

        /* create inner BDDC solver */
        PetscCall(PetscNew(&bddcipc_ctx));
        PetscCall(PCCreate(comm, &bddcipc_ctx->bddc));
        PetscCall(PCSetType(bddcipc_ctx->bddc, PCBDDC));
        PetscCall(PCSetOperators(bddcipc_ctx->bddc, M, M));
        PetscCall(PetscObjectTypeCompare((PetscObject)M, MATIS, &ismatis));
        PetscCheck(ismatis == PETSC_TRUE, comm, PETSC_ERR_PLIB, "Matrix type %s not of type MATIS", ((PetscObject)M)->type_name);
        /* the inner bddc for FETI-DP is already setup, we have local info available */
        if (pcbddc->user_primal_vertices_local != NULL || pcbddc->n_ISForDofsLocal > 2) {
          if (pcbddc->user_primal_vertices_local != NULL) {
            IS primals;

            PetscCall(MatISSubMatrixEmbedLocalIS(M, pcbddc->user_primal_vertices_local, &primals));
            PetscCall(PCBDDCSetPrimalVerticesLocalIS(bddcipc_ctx->bddc, primals));
            PetscCall(ISDestroy(&primals));
          }
          if (pcbddc->n_ISForDofsLocal > 2) { /* no need to propagate info if nfields < 3 */
            IS      *split;
            PetscInt i, nf;

            PetscCall(PetscCalloc1(pcbddc->n_ISForDofsLocal, &split));
            for (i = 0, nf = 0; i < pcbddc->n_ISForDofsLocal; i++) {
              PetscInt ns;

              PetscCall(MatISSubMatrixEmbedLocalIS(M, pcbddc->ISForDofsLocal[i], &split[nf]));
              PetscCall(ISGetSize(split[nf], &ns));
              if (!ns) PetscCall(ISDestroy(&split[nf]));
              else nf++;
            }
            PetscCall(PCBDDCSetDofsSplittingLocal(bddcipc_ctx->bddc, nf, split));
            for (i = 0; i < nf; i++) PetscCall(ISDestroy(&split[i]));
            PetscCall(PetscFree(split));
          }
        }
        PetscCall(PetscObjectQuery((PetscObject)pc, "__KSPFETIDP_pCSR", (PetscObject *)&c));
        PetscCall(PetscObjectTypeCompare((PetscObject)M, MATIS, &ismatis));
        if (c != NULL && ismatis == PETSC_TRUE) {
          Mat       lM;
          PetscInt *csr, n;

          PetscCall(MatISGetLocalMat(M, &lM));
          PetscCall(MatGetSize(lM, &n, NULL));
          PetscCall(PetscContainerGetPointer(c, &csr));
          PetscCall(PCBDDCSetLocalAdjacencyGraph(bddcipc_ctx->bddc, n, csr, csr + (n + 1), PETSC_COPY_VALUES));
          PetscCall(MatISRestoreLocalMat(M, &lM));
        }
        PetscCall(PCSetOptionsPrefix(bddcipc_ctx->bddc, ((PetscObject)ksps[1])->prefix));
        PetscCall(PCSetErrorIfFailure(bddcipc_ctx->bddc, pc->erroriffailure));
        PetscCall(PCSetFromOptions(bddcipc_ctx->bddc));

        /* wrap the interface application */
        PetscCall(PCSetType(ppc, PCSHELL));
        PetscCall(PCShellSetName(ppc, "FETI-DP pressure"));
        PetscCall(PCShellSetContext(ppc, bddcipc_ctx));
        PetscCall(PCShellSetSetUp(ppc, PCSetUp_BDDCIPC));
        PetscCall(PCShellSetApply(ppc, PCApply_BDDCIPC));
        PetscCall(PCShellSetApplyTranspose(ppc, PCApplyTranspose_BDDCIPC));
        PetscCall(PCShellSetView(ppc, PCView_BDDCIPC));
        PetscCall(PCShellSetDestroy(ppc, PCDestroy_BDDCIPC));
      }

      /* determine if we need to assemble M to construct a preconditioner */
      if (matisok == PETSC_FALSE) {
        PetscCall(PetscObjectTypeCompare((PetscObject)M, MATIS, &ismatis));
        PetscCall(PetscObjectTypeCompareAny((PetscObject)ppc, &matisok, PCBDDC, PCJACOBI, PCNONE, PCMG, ""));
        if (ismatis == PETSC_TRUE && matisok == PETSC_FALSE) PetscCall(MatConvert(M, MATAIJ, MAT_INPLACE_MATRIX, &M));
      }

      /* run the subproblems to check convergence */
      PetscCall(PetscOptionsGetBool(NULL, ((PetscObject)newmat)->prefix, "-check_saddlepoint", &check, NULL));
      if (check == PETSC_TRUE) {
        for (PetscInt i = 0; i < nn; i++) {
          KSP       kspC;
          PC        npc;
          Mat       F, pF;
          Vec       x, y;
          PetscBool isschur, prec = PETSC_TRUE;

          PetscCall(KSPCreate(PetscObjectComm((PetscObject)ksps[i]), &kspC));
          PetscCall(KSPSetNestLevel(kspC, pc->kspnestlevel));
          PetscCall(KSPSetOptionsPrefix(kspC, ((PetscObject)ksps[i])->prefix));
          PetscCall(KSPAppendOptionsPrefix(kspC, "check_"));
          PetscCall(KSPGetOperators(ksps[i], &F, &pF));
          PetscCall(PetscObjectTypeCompare((PetscObject)F, MATSCHURCOMPLEMENT, &isschur));
          if (isschur == PETSC_TRUE) {
            KSP  kspS, kspS2;
            Mat  A00, pA00, A10, A01, A11;
            char prefix[256];

            PetscCall(MatSchurComplementGetKSP(F, &kspS));
            PetscCall(MatSchurComplementGetSubMatrices(F, &A00, &pA00, &A01, &A10, &A11));
            PetscCall(MatCreateSchurComplement(A00, pA00, A01, A10, A11, &F));
            PetscCall(MatSchurComplementGetKSP(F, &kspS2));
            PetscCall(PetscSNPrintf(prefix, sizeof(prefix), "%sschur_", ((PetscObject)kspC)->prefix));
            PetscCall(KSPSetOptionsPrefix(kspS2, prefix));
            PetscCall(KSPGetPC(kspS2, &npc));
            PetscCall(PCSetType(npc, PCKSP));
            PetscCall(PCKSPSetKSP(npc, kspS));
            PetscCall(KSPSetFromOptions(kspS2));
            PetscCall(KSPGetPC(kspS2, &npc));
            PetscCall(PCSetUseAmat(npc, PETSC_TRUE));
          } else {
            PetscCall(PetscObjectReference((PetscObject)F));
          }
          PetscCall(KSPSetFromOptions(kspC));
          PetscCall(PetscOptionsGetBool(NULL, ((PetscObject)kspC)->prefix, "-preconditioned", &prec, NULL));
          if (prec == PETSC_TRUE) {
            PetscCall(KSPGetPC(ksps[i], &npc));
            PetscCall(KSPSetPC(kspC, npc));
          }
          PetscCall(KSPSetOperators(kspC, F, pF));
          PetscCall(MatCreateVecs(F, &x, &y));
          PetscCall(VecSetRandom(x, NULL));
          PetscCall(MatMult(F, x, y));
          PetscCall(KSPSolve(kspC, y, x));
          PetscCall(KSPCheckSolve(kspC, npc, x));
          PetscCall(KSPDestroy(&kspC));
          PetscCall(MatDestroy(&F));
          PetscCall(VecDestroy(&x));
          PetscCall(VecDestroy(&y));
        }
      }
      PetscCall(PetscFree(ksps));
    }
  }
  /* return pointers for objects created */
  *fetidp_mat = newmat;
  *fetidp_pc  = newpc;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCCreateFETIDPOperators - Creates the FETI-DP matrix and its Dirichlet preconditioner

  Collective

  Input Parameters:
+ pc              - the `PCBDDC` preconditioning context, after `PCSetUp()` has been called
. fully_redundant - `PETSC_TRUE` for a fully redundant set of Lagrange multipliers
- prefix          - options database prefix for the objects to be created, or `NULL`

  Output Parameters:
+ fetidp_mat - the FETI-DP shell matrix
- fetidp_pc  - the shell Dirichlet preconditioner for the FETI-DP matrix

  Level: developer

  Notes:
  Most users should employ the `KSP` interface for linear solvers and create a solver of type `KSPFETIDP`.
  The FETI-DP matrix supports `MatMult()` and `MatMultTranspose()`.

  The caller must destroy the returned objects with `MatDestroy()` and `PCDestroy()`.

.seealso: [](ch_ksp), `KSPFETIDP`, `PCBDDC`, `PCBDDCMatFETIDPGetRHS()`, `PCBDDCMatFETIDPGetSolution()`
@*/
PetscErrorCode PCBDDCCreateFETIDPOperators(PC pc, PetscBool fully_redundant, const char *prefix, Mat *fetidp_mat, PC *fetidp_pc)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscCheck(pc->setupcalled == PETSC_TRUE, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "You must call PCSetup_BDDC() first");
  PetscUseMethod(pc, "PCBDDCCreateFETIDPOperators_C", (PC, PetscBool, const char *, Mat *, PC *), (pc, fully_redundant, prefix, fetidp_mat, fetidp_pc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
  PCBDDC - Balancing Domain Decomposition by Constraints preconditioner

  Options Database Keys:
+ -pc_bddc_use_vertices (true|false)                - include vertices in the primal space
. -pc_bddc_use_edges (true|false)                   - include edge constraints in the primal space
. -pc_bddc_use_faces (true|false)                   - include face constraints in the primal space
. -pc_bddc_vertex_size size                         - classify connected components of at most this size as primal vertices
. -pc_bddc_corner_selection (true|false)            - select corners using subdomain faces and coordinates
. -pc_bddc_use_local_mat_graph (true|false)         - use the local matrix adjacency graph for interface analysis
. -pc_bddc_local_mat_graph_square count             - number of times to square the local matrix graph before interface analysis
. -pc_bddc_graph_maxcount count                     - classify components shared by more than this many neighboring subdomains as primal vertices
. -pc_bddc_detect_disconnected (true|false)         - detect disconnected local subdomains
. -pc_bddc_detect_disconnected_filter (true|false)  - filter small local matrix entries when detecting disconnected subdomains
. -pc_bddc_monolithic (true|false)                  - discard information about splitting degrees of freedom into fields
. -pc_bddc_use_nnsp (true|false)                    - use the matrix near nullspace to construct constraints
. -pc_bddc_use_nnsp_true (true|false)               - use the supplied near-nullspace vectors directly, without orthonormalization
. -pc_bddc_constraint_near_null_space_tol tol       - discard near-nullspace vectors whose restriction to a connected component has norm at most tol
. -pc_bddc_constraint_singular_tol tol              - relative tolerance for retaining independent constraint modes
. -pc_bddc_symmetric (true|false)                   - compute primal basis functions assuming symmetry; use false for nonsymmetric problems
. -pc_bddc_use_change_of_basis (true|false)         - construct a change of basis on edges
. -pc_bddc_use_change_on_faces (true|false)         - construct the requested change of basis on faces
. -pc_bddc_interface_ext_type (dirichlet|lump)      - select how interface corrections are extended to subdomain interiors
. -pc_bddc_dirichlet_approximate (true|false)       - enable nullspace corrections for approximate Dirichlet solvers
. -pc_bddc_dirichlet_approximate_scale (true|false) - scale the approximate Dirichlet solver when applying nullspace corrections
. -pc_bddc_neumann_approximate (true|false)         - enable nullspace corrections for approximate Neumann solvers
. -pc_bddc_neumann_approximate_scale (true|false)   - scale the approximate Neumann solver when applying nullspace corrections
. -pc_bddc_switch_static (true|false)               - switch from the default $M_2$ operator to $M_3$ in {cite}`dohrmann2007approximate`
. -pc_bddc_levels levels                            - maximum number of additional levels (default 0)
. -pc_bddc_coarsening_ratio ratio                   - target number of process subdomains or local elements per aggregate (default 8)
. -pc_bddc_coarse_eqs_per_proc neq                  - target number of equations per process at the coarsest level; a negative value uses one process
. -pc_bddc_coarse_eqs_limit neq                     - stop adding coarse levels when the coarse problem has at most this many equations
. -pc_bddc_coarse_adj nprocs                        - number of processes used to hold the coarse adjacency graph for partitioning
. -pc_bddc_use_coarse_estimates (true|false)        - use estimated eigenvalues to configure an iterative coarse solver
. -pc_bddc_use_deluxe_scaling (true|false)          - use deluxe scaling
. -pc_bddc_deluxe_zerorows (true|false)             - zero rows and columns of deluxe operators associated with primal degrees of freedom
. -pc_bddc_deluxe_singlemat (true|false)            - combine the deluxe scaling operations into one matrix per interface component
. -pc_bddc_schur_rebuild (true|false)               - rebuild the interface graph without adjacency information for computing Schur complement principal minors
. -pc_bddc_schur_layers layers                      - number of layers used for economic deluxe scaling; -1 uses all degrees of freedom
. -pc_bddc_schur_use_useradj (true|false)           - use the graph supplied with `PCBDDCSetLocalAdjacencyGraph()` to select Schur complement layers
. -pc_bddc_schur_exact (true|false)                 - use the full Schur complement, including components of size one, for adaptive constraint selection
. -pc_bddc_adaptive_threshold thresholds            - one or two comma-separated thresholds for adaptive constraint selection; one value sets both thresholds
. -pc_bddc_adaptive_nmin count                      - minimum number of adaptive constraints per connected component
. -pc_bddc_adaptive_nmax count                      - maximum number of adaptive constraints per connected component
. -pc_bddc_adaptive_userdefined (true|false)        - retain constraints from `MatSetNearNullSpace()` in addition to adaptive constraints
. -pc_bddc_benign_trick (true|false)                - use the benign subspace approach for saddle-point problems with discontinuous spaces
. -pc_bddc_nonetflux (true|false)                   - compute quadrature weights for no-net-flux constraints automatically
. -pc_bddc_nedelec_field_primal (true|false)        - make Nedelec degrees of freedom shared by more than two subdomains primal
. -pc_bddc_nedelec_order order                      - override the Nedelec order for testing; 0 selects variable order
. -pc_bddc_nedelec_print (true|false)               - print Nedelec setup diagnostics
. -pc_bddc_load filename                            - load BDDC customization from a binary file for debugging
. -pc_bddc_load_version version                     - version of the customization file to load
. -pc_bddc_save filename                            - save BDDC customization to a binary file after setup for debugging
. -pc_bddc_save_version version                     - version of the customization file to write
. -pc_bddc_check_level level                        - verbosity level of debugging output

  Level: intermediate

  Notes:
  `PCBDDC` requires `MATIS` matrices and supports nonsymmetric and indefinite problems.
  The implementation and its customization are described in {cite}`zampini2016pcbddc`; see also [](sec_bddc).
  See {cite}`dohrmann2007approximate`, {cite}`klawonn2006dual`, and {cite}`mandel2008multispace` for the underlying methods.

  `PCBDDC` acts on all degrees of freedom, including subdomain interiors. This allows approximate subdomain solvers.
  Approximate local solvers are automatically adapted as described in {cite}`dohrmann2007approximate` when a nullspace object
  is attached to the subdomain matrices and approximate solvers are selected through the options database.

  Interface nodes are classified as vertices, edges, or faces using the local-to-global mapping of degrees of freedom
  and the local connectivity graph. The graph can be customized with `PCBDDCSetLocalAdjacencyGraph()`.
  Additional information about degrees of freedom can be supplied with `PCBDDCSetDofsSplitting()`, `PCBDDCSetDirichletBoundaries()`,
  `PCBDDCSetNeumannBoundaries()`, `PCBDDCSetPrimalVerticesIS()`, and their local counterparts.

  Support for $H(\mathrm{div})$ and $H(\mathrm{curl})$ problems is provided through `PCBDDCSetDivergenceMat()` and `PCBDDCSetDiscreteGradient()`.

  Constraints can be customized by attaching a `MatNullSpace` object to the `MATIS` matrix with `MatSetNearNullSpace()`.
  Linearly independent modes are retained using a singular value decomposition.

  When requested, a change of basis is performed as in {cite}`klawonn2006dual`. Local QR factorizations are used when more than
  one constraint is present on a connected component, such as an edge or a face. A user-defined change of basis can be supplied
  with `PCBDDCSetChangeOfBasisMat()`.

  Multilevel `PCBDDC` is supported as described in {cite}`mandel2008multispace`. Process subdomains are partitioned using a `MatPartitioning` object.
  When a local `MATIS` matrix stores multiple elements, their local coarse contributions are first aggregated using a `PetscPartitioner` object.
  In this case, the coarsening ratio is the target number of local elements per aggregate.

  Adaptive selection of primal constraints is supported for symmetric positive definite systems with high contrast in the coefficients
  when MUMPS or MKL_PARDISO is available. See {cite}`ohwidlundzampinidohrmann2017` for adaptive deluxe methods for Raviart-Thomas fields.
  The benign subspace approach for saddle-point problems with discontinuous spaces is described in {cite}`zampinitu2017`.

  Options for the Dirichlet, Neumann, coarse solver, and aggregation objects use the following prefixes, preceded by any user prefix:
.vb
    -pc_bddc_dirichlet_
    -pc_bddc_neumann_
    -pc_bddc_coarse_
    -pc_bddc_aggregator_n_
.ve
  For example, `-pc_bddc_dirichlet_ksp_type richardson -pc_bddc_dirichlet_pc_type gamg` selects an approximate Dirichlet solver.
  By default, local solvers use `KSPPREONLY` with a direct factorization.
  At level `n`, the aggregator prefix is `pc_bddc_aggregator_n_`. Numeric-prefix fallback allows
  `-pc_bddc_aggregator_mat_partitioning_type type` and `-pc_bddc_aggregator_petscpartitioner_type type` to configure all levels.

  For BDDC level `N` > 0, the solver prefixes are:
.vb
    -pc_bddc_dirichlet_lN_
    -pc_bddc_neumann_lN_
    -pc_bddc_coarse_lN_
.ve
  Level 0 is the finest level. A coarse-level `PCBDDC` inherits the corresponding coarse-solver prefix. For example,
.vb
    -pc_bddc_coarse_pc_bddc_adaptive_threshold 5
.ve
  sets the adaptive constraint threshold to 5 for the first coarse-level `PCBDDC`.

.seealso: [](ch_ksp), `PCCreate()`, `PCSetType()`, `PCType`, `PC`, `MATIS`, `KSPFETIDP`, `PCLU`, `PCGAMG`, `PCBDDCSetLocalAdjacencyGraph()`, `PCBDDCSetDofsSplitting()`,
          `PCBDDCSetDirichletBoundaries()`, `PCBDDCSetNeumannBoundaries()`, `PCBDDCSetPrimalVerticesIS()`, `MatNullSpace`, `MatSetNearNullSpace()`,
          `PCBDDCSetChangeOfBasisMat()`, `PCBDDCSetDivergenceMat()`, `PCBDDCSetDiscreteGradient()`
M*/

PETSC_EXTERN PetscErrorCode PCCreate_BDDC(PC pc)
{
  PC_BDDC *pcbddc;

  PetscFunctionBegin;
  PetscCall(PetscNew(&pcbddc));
  pc->data = pcbddc;

  PetscCall(PCISInitialize(pc));

  /* create local graph structure */
  PetscCall(PCBDDCGraphCreate(&pcbddc->mat_graph));

  /* BDDC nonzero defaults */
  pcbddc->use_nnsp                  = PETSC_TRUE;
  pcbddc->use_local_adj             = PETSC_TRUE;
  pcbddc->use_vertices              = PETSC_TRUE;
  pcbddc->use_edges                 = PETSC_TRUE;
  pcbddc->symmetric_primal          = PETSC_TRUE;
  pcbddc->vertex_size               = 1;
  pcbddc->recompute_topography      = PETSC_TRUE;
  pcbddc->coarse_size               = -1;
  pcbddc->use_exact_dirichlet_trick = PETSC_TRUE;
  pcbddc->coarsening_ratio          = 8;
  pcbddc->coarse_eqs_per_proc       = 1;
  pcbddc->benign_compute_correction = PETSC_TRUE;
  pcbddc->nedfield                  = -1;
  pcbddc->nedglobal                 = PETSC_TRUE;
  pcbddc->graphmaxcount             = PETSC_INT_MAX;
  pcbddc->sub_schurs_layers         = -1;
  pcbddc->adaptive_threshold[0]     = 0.0;
  pcbddc->adaptive_threshold[1]     = 0.0;

  /* function pointers */
  pc->ops->apply          = PCApply_BDDC;
  pc->ops->applytranspose = PCApplyTranspose_BDDC;
  pc->ops->setup          = PCSetUp_BDDC;
  pc->ops->destroy        = PCDestroy_BDDC;
  pc->ops->setfromoptions = PCSetFromOptions_BDDC;
  pc->ops->view           = PCView_BDDC;
  pc->ops->presolve       = PCPreSolve_BDDC;
  pc->ops->postsolve      = PCPostSolve_BDDC;
  pc->ops->reset          = PCReset_BDDC;

  /* composing function */
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDiscreteGradient_C", PCBDDCSetDiscreteGradient_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDivergenceMat_C", PCBDDCSetDivergenceMat_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetChangeOfBasisMat_C", PCBDDCSetChangeOfBasisMat_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetPrimalVerticesLocalIS_C", PCBDDCSetPrimalVerticesLocalIS_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetPrimalVerticesIS_C", PCBDDCSetPrimalVerticesIS_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetPrimalVerticesLocalIS_C", PCBDDCGetPrimalVerticesLocalIS_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetPrimalVerticesIS_C", PCBDDCGetPrimalVerticesIS_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetCoarseningRatio_C", PCBDDCSetCoarseningRatio_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetLevel_C", PCBDDCSetLevel_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetUseExactDirichlet_C", PCBDDCSetUseExactDirichlet_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetLevels_C", PCBDDCSetLevels_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCLoadCustomization_C", PCBDDCLoadCustomization_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSaveCustomization_C", PCBDDCSaveCustomization_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDirichletBoundaries_C", PCBDDCSetDirichletBoundaries_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDirichletBoundariesLocal_C", PCBDDCSetDirichletBoundariesLocal_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetNeumannBoundaries_C", PCBDDCSetNeumannBoundaries_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetNeumannBoundariesLocal_C", PCBDDCSetNeumannBoundariesLocal_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetDirichletBoundaries_C", PCBDDCGetDirichletBoundaries_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetDirichletBoundariesLocal_C", PCBDDCGetDirichletBoundariesLocal_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetNeumannBoundaries_C", PCBDDCGetNeumannBoundaries_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCGetNeumannBoundariesLocal_C", PCBDDCGetNeumannBoundariesLocal_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDofsSplitting_C", PCBDDCSetDofsSplitting_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetDofsSplittingLocal_C", PCBDDCSetDofsSplittingLocal_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCSetLocalAdjacencyGraph_C", PCBDDCSetLocalAdjacencyGraph_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCCreateFETIDPOperators_C", PCBDDCCreateFETIDPOperators_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCMatFETIDPGetRHS_C", PCBDDCMatFETIDPGetRHS_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCBDDCMatFETIDPGetSolution_C", PCBDDCMatFETIDPGetSolution_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPreSolveChangeRHS_C", PCPreSolveChangeRHS_BDDC));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCSetCoordinates_C", PCSetCoordinates_BDDC));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCInitializePackage - Initializes the `PCBDDC` package

  Not Collective

  Level: developer

  Note:
  This routine is called by `PCInitializePackage()`.

.seealso: [](ch_ksp), `PetscInitialize()`, `PCBDDCFinalizePackage()`
@*/
PetscErrorCode PCBDDCInitializePackage(void)
{
  int i;

  PetscFunctionBegin;
  if (PCBDDCPackageInitialized == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);
  PCBDDCPackageInitialized = PETSC_TRUE;
  PetscCall(PetscRegisterFinalize(PCBDDCFinalizePackage));

  /* general events */
  PetscCall(PetscLogEventRegister("PCBDDCTopo", PC_CLASSID, &PC_BDDC_Topology[0]));
  PetscCall(PetscLogEventRegister("PCBDDCLKSP", PC_CLASSID, &PC_BDDC_LocalSolvers[0]));
  PetscCall(PetscLogEventRegister("PCBDDCLWor", PC_CLASSID, &PC_BDDC_LocalWork[0]));
  PetscCall(PetscLogEventRegister("PCBDDCCorr", PC_CLASSID, &PC_BDDC_CorrectionSetUp[0]));
  PetscCall(PetscLogEventRegister("PCBDDCASet", PC_CLASSID, &PC_BDDC_ApproxSetUp[0]));
  PetscCall(PetscLogEventRegister("PCBDDCAApp", PC_CLASSID, &PC_BDDC_ApproxApply[0]));
  PetscCall(PetscLogEventRegister("PCBDDCCSet", PC_CLASSID, &PC_BDDC_CoarseSetUp[0]));
  PetscCall(PetscLogEventRegister("PCBDDCCKSP", PC_CLASSID, &PC_BDDC_CoarseSolver[0]));
  PetscCall(PetscLogEventRegister("PCBDDCAdap", PC_CLASSID, &PC_BDDC_AdaptiveSetUp[0]));
  PetscCall(PetscLogEventRegister("PCBDDCScal", PC_CLASSID, &PC_BDDC_Scaling[0]));
  PetscCall(PetscLogEventRegister("PCBDDCSchr", PC_CLASSID, &PC_BDDC_Schurs[0]));
  PetscCall(PetscLogEventRegister("PCBDDCDirS", PC_CLASSID, &PC_BDDC_Solves[0][0]));
  PetscCall(PetscLogEventRegister("PCBDDCNeuS", PC_CLASSID, &PC_BDDC_Solves[0][1]));
  PetscCall(PetscLogEventRegister("PCBDDCCoaS", PC_CLASSID, &PC_BDDC_Solves[0][2]));
  for (i = 1; i < PETSC_PCBDDC_MAXLEVELS; i++) {
    char ename[32];

    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCTopo l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_Topology[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCLKSP l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_LocalSolvers[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCLWor l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_LocalWork[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCCorr l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_CorrectionSetUp[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCASet l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_ApproxSetUp[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCAApp l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_ApproxApply[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCCSet l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_CoarseSetUp[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCCKSP l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_CoarseSolver[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCAdap l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_AdaptiveSetUp[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCScal l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_Scaling[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCSchr l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_Schurs[i]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCDirS l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_Solves[i][0]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCNeuS l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_Solves[i][1]));
    PetscCall(PetscSNPrintf(ename, sizeof(ename), "PCBDDCCoaS l%02d", i));
    PetscCall(PetscLogEventRegister(ename, PC_CLASSID, &PC_BDDC_Solves[i][2]));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PCBDDCFinalizePackage - Finalizes the `PCBDDC` package

  Not Collective

  Level: developer

  Note:
  This routine is called automatically by `PetscFinalize()`.

.seealso: [](ch_ksp), `PetscFinalize()`, `PCBDDCInitializePackage()`
@*/
PetscErrorCode PCBDDCFinalizePackage(void)
{
  PetscFunctionBegin;
  PCBDDCPackageInitialized = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}
