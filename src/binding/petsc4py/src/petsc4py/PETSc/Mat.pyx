# --------------------------------------------------------------------

class MatType(StrEnum):
    """Matrix type.

    See Also
    --------
    petsc.MatType

    """
    SAME            = S_(MATSAME)
    MAIJ            = S_(MATMAIJ)
    SEQMAIJ         = S_(MATSEQMAIJ)
    MPIMAIJ         = S_(MATMPIMAIJ)
    KAIJ            = S_(MATKAIJ)
    SEQKAIJ         = S_(MATSEQKAIJ)
    MPIKAIJ         = S_(MATMPIKAIJ)
    IS              = S_(MATIS)
    AIJ             = S_(MATAIJ)
    SEQAIJ          = S_(MATSEQAIJ)
    MPIAIJ          = S_(MATMPIAIJ)
    AIJCRL          = S_(MATAIJCRL)
    SEQAIJCRL       = S_(MATSEQAIJCRL)
    MPIAIJCRL       = S_(MATMPIAIJCRL)
    AIJCUSPARSE     = S_(MATAIJCUSPARSE)
    SEQAIJCUSPARSE  = S_(MATSEQAIJCUSPARSE)
    MPIAIJCUSPARSE  = S_(MATMPIAIJCUSPARSE)
    AIJVIENNACL     = S_(MATAIJVIENNACL)
    SEQAIJVIENNACL  = S_(MATSEQAIJVIENNACL)
    MPIAIJVIENNACL  = S_(MATMPIAIJVIENNACL)
    AIJPERM         = S_(MATAIJPERM)
    SEQAIJPERM      = S_(MATSEQAIJPERM)
    MPIAIJPERM      = S_(MATMPIAIJPERM)
    AIJSELL         = S_(MATAIJSELL)
    SEQAIJSELL      = S_(MATSEQAIJSELL)
    MPIAIJSELL      = S_(MATMPIAIJSELL)
    AIJMKL          = S_(MATAIJMKL)
    SEQAIJMKL       = S_(MATSEQAIJMKL)
    MPIAIJMKL       = S_(MATMPIAIJMKL)
    BAIJMKL         = S_(MATBAIJMKL)
    SEQBAIJMKL      = S_(MATSEQBAIJMKL)
    MPIBAIJMKL      = S_(MATMPIBAIJMKL)
    SHELL           = S_(MATSHELL)
    DENSE           = S_(MATDENSE)
    DENSECUDA       = S_(MATDENSECUDA)
    DENSEHIP        = S_(MATDENSEHIP)
    SEQDENSE        = S_(MATSEQDENSE)
    SEQDENSECUDA    = S_(MATSEQDENSECUDA)
    SEQDENSEHIP     = S_(MATSEQDENSEHIP)
    MPIDENSE        = S_(MATMPIDENSE)
    MPIDENSECUDA    = S_(MATMPIDENSECUDA)
    MPIDENSEHIP     = S_(MATMPIDENSEHIP)
    ELEMENTAL       = S_(MATELEMENTAL)
    BAIJ            = S_(MATBAIJ)
    SEQBAIJ         = S_(MATSEQBAIJ)
    MPIBAIJ         = S_(MATMPIBAIJ)
    MPIADJ          = S_(MATMPIADJ)
    SBAIJ           = S_(MATSBAIJ)
    SEQSBAIJ        = S_(MATSEQSBAIJ)
    MPISBAIJ        = S_(MATMPISBAIJ)
    MFFD            = S_(MATMFFD)
    NORMAL          = S_(MATNORMAL)
    NORMALHERMITIAN = S_(MATNORMALHERMITIAN)
    LRC             = S_(MATLRC)
    SCATTER         = S_(MATSCATTER)
    BLOCKMAT        = S_(MATBLOCKMAT)
    COMPOSITE       = S_(MATCOMPOSITE)
    FFT             = S_(MATFFT)
    FFTW            = S_(MATFFTW)
    SEQCUFFT        = S_(MATSEQCUFFT)
    TRANSPOSE       = S_(MATTRANSPOSEVIRTUAL)
    HERMITIANTRANSPOSE = S_(MATHERMITIANTRANSPOSEVIRTUAL)
    SCHURCOMPLEMENT = S_(MATSCHURCOMPLEMENT)
    PYTHON          = S_(MATPYTHON)
    HYPRE           = S_(MATHYPRE)
    HYPRESTRUCT     = S_(MATHYPRESTRUCT)
    HYPRESSTRUCT    = S_(MATHYPRESSTRUCT)
    SUBMATRIX       = S_(MATSUBMATRIX)
    LOCALREF        = S_(MATLOCALREF)
    NEST            = S_(MATNEST)
    PREALLOCATOR    = S_(MATPREALLOCATOR)
    SELL            = S_(MATSELL)
    SEQSELL         = S_(MATSEQSELL)
    MPISELL         = S_(MATMPISELL)
    DUMMY           = S_(MATDUMMY)
    LMVM            = S_(MATLMVM)
    LMVMDFP         = S_(MATLMVMDFP)
    LMVMDDFP        = S_(MATLMVMDDFP)
    LMVMBFGS        = S_(MATLMVMBFGS)
    LMVMDBFGS       = S_(MATLMVMDBFGS)
    LMVMDQN         = S_(MATLMVMDQN)
    LMVMSR1         = S_(MATLMVMSR1)
    LMVMBROYDEN     = S_(MATLMVMBROYDEN)
    LMVMBADBROYDEN  = S_(MATLMVMBADBROYDEN)
    LMVMSYMBROYDEN  = S_(MATLMVMSYMBROYDEN)
    LMVMSYMBADBROYDEN = S_(MATLMVMSYMBADBROYDEN)
    LMVMDIAGBROYDEN  = S_(MATLMVMDIAGBROYDEN)
    CONSTANTDIAGONAL = S_(MATCONSTANTDIAGONAL)
    DIAGONAL         = S_(MATDIAGONAL)
    H2OPUS           = S_(MATH2OPUS)
    HTOOL            = S_(MATHTOOL)


class MatOption(IntEnum):
    """Matrix option.

    See Also
    --------
    petsc.MatOption

    """
    OPTION_MIN                  = MAT_OPTION_MIN
    UNUSED_NONZERO_LOCATION_ERR = MAT_UNUSED_NONZERO_LOCATION_ERR
    ROW_ORIENTED                = MAT_ROW_ORIENTED
    SYMMETRIC                   = MAT_SYMMETRIC
    STRUCTURALLY_SYMMETRIC      = MAT_STRUCTURALLY_SYMMETRIC
    FORCE_DIAGONAL_ENTRIES      = MAT_FORCE_DIAGONAL_ENTRIES
    IGNORE_OFF_PROC_ENTRIES     = MAT_IGNORE_OFF_PROC_ENTRIES
    USE_HASH_TABLE              = MAT_USE_HASH_TABLE
    KEEP_NONZERO_PATTERN        = MAT_KEEP_NONZERO_PATTERN
    IGNORE_ZERO_ENTRIES         = MAT_IGNORE_ZERO_ENTRIES
    USE_INODES                  = MAT_USE_INODES
    HERMITIAN                   = MAT_HERMITIAN
    SYMMETRY_ETERNAL            = MAT_SYMMETRY_ETERNAL
    NEW_NONZERO_LOCATION_ERR    = MAT_NEW_NONZERO_LOCATION_ERR
    IGNORE_LOWER_TRIANGULAR     = MAT_IGNORE_LOWER_TRIANGULAR
    ERROR_LOWER_TRIANGULAR      = MAT_ERROR_LOWER_TRIANGULAR
    GETROW_UPPERTRIANGULAR      = MAT_GETROW_UPPERTRIANGULAR
    SPD                         = MAT_SPD
    NO_OFF_PROC_ZERO_ROWS       = MAT_NO_OFF_PROC_ZERO_ROWS
    NO_OFF_PROC_ENTRIES         = MAT_NO_OFF_PROC_ENTRIES
    NEW_NONZERO_LOCATIONS       = MAT_NEW_NONZERO_LOCATIONS
    NEW_NONZERO_ALLOCATION_ERR  = MAT_NEW_NONZERO_ALLOCATION_ERR
    SUBSET_OFF_PROC_ENTRIES     = MAT_SUBSET_OFF_PROC_ENTRIES
    SUBMAT_SINGLEIS             = MAT_SUBMAT_SINGLEIS
    STRUCTURE_ONLY              = MAT_STRUCTURE_ONLY
    SORTED_FULL                 = MAT_SORTED_FULL
    OPTION_MAX                  = MAT_OPTION_MAX


class MatAssemblyType(IntEnum):
    """Matrix assembly type.

    See Also
    --------
    petsc.MatAssemblyType

    """
    # native
    FINAL_ASSEMBLY = MAT_FINAL_ASSEMBLY
    FLUSH_ASSEMBLY = MAT_FLUSH_ASSEMBLY
    # aliases
    FINAL = FINAL_ASSEMBLY
    FLUSH = FLUSH_ASSEMBLY


class MatInfoType(IntEnum):
    """Matrix info type."""
    LOCAL = MAT_LOCAL
    GLOBAL_MAX = MAT_GLOBAL_MAX
    GLOBAL_SUM = MAT_GLOBAL_SUM


class MatStructure(IntEnum):
    """Matrix modification structure.

    See Also
    --------
    petsc.MatStructure

    """
    # native
    SAME_NONZERO_PATTERN      = MAT_SAME_NONZERO_PATTERN
    DIFFERENT_NONZERO_PATTERN = MAT_DIFFERENT_NONZERO_PATTERN
    SUBSET_NONZERO_PATTERN    = MAT_SUBSET_NONZERO_PATTERN
    UNKNOWN_NONZERO_PATTERN   = MAT_UNKNOWN_NONZERO_PATTERN
    # aliases
    SAME      = SAME_NZ      = SAME_NONZERO_PATTERN
    SUBSET    = SUBSET_NZ    = SUBSET_NONZERO_PATTERN
    DIFFERENT = DIFFERENT_NZ = DIFFERENT_NONZERO_PATTERN
    UNKNOWN   = UNKNOWN_NZ   = UNKNOWN_NONZERO_PATTERN


class MatDuplicateOption(IntEnum):
    """Matrix duplicate option.

    See Also
    --------
    petsc.MatDuplicateOption

    """
    DO_NOT_COPY_VALUES    = MAT_DO_NOT_COPY_VALUES
    COPY_VALUES           = MAT_COPY_VALUES
    SHARE_NONZERO_PATTERN = MAT_SHARE_NONZERO_PATTERN


class MatOrderingType(StrEnum):
    """Factored matrix ordering type.

    See Also
    --------
    petsc.MatOrderingType

    """
    NATURAL     = S_(MATORDERINGNATURAL)
    ND          = S_(MATORDERINGND)
    OWD         = S_(MATORDERING1WD)
    RCM         = S_(MATORDERINGRCM)
    QMD         = S_(MATORDERINGQMD)
    ROWLENGTH   = S_(MATORDERINGROWLENGTH)
    WBM         = S_(MATORDERINGWBM)
    SPECTRAL    = S_(MATORDERINGSPECTRAL)
    AMD         = S_(MATORDERINGAMD)
    METISND     = S_(MATORDERINGMETISND)


class MatSolverType(StrEnum):
    """Factored matrix solver type.

    See Also
    --------
    petsc.MatSolverType

    """
    SUPERLU         = S_(MATSOLVERSUPERLU)
    SUPERLU_DIST    = S_(MATSOLVERSUPERLU_DIST)
    STRUMPACK       = S_(MATSOLVERSTRUMPACK)
    UMFPACK         = S_(MATSOLVERUMFPACK)
    CHOLMOD         = S_(MATSOLVERCHOLMOD)
    KLU             = S_(MATSOLVERKLU)
    ELEMENTAL       = S_(MATSOLVERELEMENTAL)
    SCALAPACK       = S_(MATSOLVERSCALAPACK)
    ESSL            = S_(MATSOLVERESSL)
    LUSOL           = S_(MATSOLVERLUSOL)
    MUMPS           = S_(MATSOLVERMUMPS)
    MKL_PARDISO     = S_(MATSOLVERMKL_PARDISO)
    MKL_CPARDISO    = S_(MATSOLVERMKL_CPARDISO)
    PASTIX          = S_(MATSOLVERPASTIX)
    MATLAB          = S_(MATSOLVERMATLAB)
    PETSC           = S_(MATSOLVERPETSC)
    BAS             = S_(MATSOLVERBAS)
    CUSPARSE        = S_(MATSOLVERCUSPARSE)
    CUDA            = S_(MATSOLVERCUDA)
    SPQR            = S_(MATSOLVERSPQR)


class MatFactorShiftType(IntEnum):
    """Factored matrix shift type.

    See Also
    --------
    petsc.MatFactorShiftType

    """
    # native
    NONE              = MAT_SHIFT_NONE
    NONZERO           = MAT_SHIFT_NONZERO
    POSITIVE_DEFINITE = MAT_SHIFT_POSITIVE_DEFINITE
    INBLOCKS          = MAT_SHIFT_INBLOCKS
    # aliases
    NZ = MAT_SHIFT_NONZERO
    PD = MAT_SHIFT_POSITIVE_DEFINITE


class MatSORType(IntEnum):
    """Matrix SOR type.

    See Also
    --------
    petsc.MatSORType

    """
    FORWARD_SWEEP         = SOR_FORWARD_SWEEP
    BACKWARD_SWEEP        = SOR_BACKWARD_SWEEP
    SYMMETRIC_SWEEP       = SOR_SYMMETRIC_SWEEP
    LOCAL_FORWARD_SWEEP   = SOR_LOCAL_FORWARD_SWEEP
    LOCAL_BACKWARD_SWEEP  = SOR_LOCAL_BACKWARD_SWEEP
    LOCAL_SYMMETRIC_SWEEP = SOR_LOCAL_SYMMETRIC_SWEEP
    ZERO_INITIAL_GUESS    = SOR_ZERO_INITIAL_GUESS
    EISENSTAT             = SOR_EISENSTAT
    APPLY_UPPER           = SOR_APPLY_UPPER
    APPLY_LOWER           = SOR_APPLY_LOWER


class MatCompositeType(IntEnum):
    """Matrix composite type.

    See Also
    --------
    petsc.MatCompositeType

    """
    ADDITIVE       = MAT_COMPOSITE_ADDITIVE
    MULTIPLICATIVE = MAT_COMPOSITE_MULTIPLICATIVE


class MatMFFDType(StrEnum):
    """Method for choosing the matrix-free differencing step.

    See Also
    --------
    petsc.MatMFFDType

    """
    DS = S_(MATMFFD_DS)
    WP = S_(MATMFFD_WP)


class MatMFFDStencil(IntEnum):
    """Finite difference stencil for matrix-free products.

    See Also
    --------
    petsc.MatMFFDStencil

    """
    FORWARD  = MATMFFD_STENCIL_FORWARD
    CENTERED = MATMFFD_STENCIL_CENTERED


class MatHtoolCompressorType(IntEnum):
    """Htool compressor type.

    See Also
    --------
    petsc.MatHtoolCompressorType

    """
    SYMPARTIAL_ACA = MAT_HTOOL_COMPRESSOR_SYMPARTIAL_ACA
    FULL_ACA       = MAT_HTOOL_COMPRESSOR_FULL_ACA
    SVD            = MAT_HTOOL_COMPRESSOR_SVD


class MatHtoolClusteringType(IntEnum):
    """Htool clustering type.

    See Also
    --------
    petsc.MatHtoolClusteringType

    """
    PCA_REGULAR              = MAT_HTOOL_CLUSTERING_PCA_REGULAR
    PCA_GEOMETRIC            = MAT_HTOOL_CLUSTERING_PCA_GEOMETRIC
    BOUNDING_BOX_1_REGULAR   = MAT_HTOOL_CLUSTERING_BOUNDING_BOX_1_REGULAR
    BOUNDING_BOX_1_GEOMETRIC = MAT_HTOOL_CLUSTERING_BOUNDING_BOX_1_GEOMETRIC


@cython.internal
cdef class MatStencil:
    """Associate structured grid coordinates with matrix indices.

    See Also
    --------
    petsc.MatStencil

    """

    cdef PetscMatStencil stencil

    property i:
        "First logical grid coordinate."
        def __get__(self) -> int:
            return toInt(self.stencil.i)

        def __set__(self, value: int) -> None:
            self.stencil.i = asInt(value)

    property j:
        "Second logical grid coordinate."
        def __get__(self) -> int:
            return toInt(self.stencil.j)

        def __set__(self, value: int) -> None:
            self.stencil.j = asInt(value)

    property k:
        "Third logical grid coordinate."
        def __get__(self) -> int:
            return toInt(self.stencil.k)

        def __set__(self, value: int) -> None:
            self.stencil.k = asInt(value)

    property c:
        "Field component."
        def __get__(self) -> int:
            return toInt(self.stencil.c)

        def __set__(self, value: int) -> None:
            self.stencil.c = asInt(value)

    property index:
        "Logical grid coordinates ``(i, j, k)``."
        def __get__(self) -> tuple[int, int, int]:
            cdef PetscMatStencil *s = &self.stencil
            return toInt(s.i), toInt(s.j), toInt(s.k)

        def __set__(self, value: Sequence[int]) -> None:
            cdef PetscMatStencil *s = &self.stencil
            s.i = s.j = s.k = 0
            asDims(value, &s.i, &s.j, &s.k)

    property field:
        "Field component."
        def __get__(self) -> int:
            cdef PetscMatStencil *s = &self.stencil
            return toInt(s.c)

        def __set__(self, value: int) -> None:
            cdef PetscMatStencil *s = &self.stencil
            s.c = asInt(value)

# --------------------------------------------------------------------

cdef PetscErrorCode MatHtoolKernelPython(
    PetscInt sdim,
    PetscInt M,
    PetscInt N,
    const PetscInt *rows,
    const PetscInt *cols,
    PetscScalar *ptr,
    void *ctx,
) except PETSC_ERR_PYTHON with gil:
    """Wrapper that calls a Python kernel for MatHtool matrices."""
    context = <object>ctx
    kernel = context[0]
    kernelctx = context[1]
    cdef npy_intp M_sz = <npy_intp>M
    cdef npy_intp N_sz = <npy_intp>N
    cdef npy_intp sz = M_sz * N_sz
    cdef ndarray rows_arr = PyArray_SimpleNewFromData(1, &M_sz, NPY_PETSC_INT, <void*>rows)
    cdef ndarray cols_arr = PyArray_SimpleNewFromData(1, &N_sz, NPY_PETSC_INT, <void*>cols)
    cdef ndarray flat = PyArray_SimpleNewFromData(1, &sz, NPY_PETSC_SCALAR, <void*>ptr)
    kernel(sdim, M, N, rows_arr, cols_arr, flat.reshape(M, N, order='F'), kernelctx)
    return PETSC_SUCCESS

# --------------------------------------------------------------------

cdef class Mat(Object):
    """Matrix object.

    Mat is described in the `PETSc manual <petsc:manual/mat>`.

    See Also
    --------
    petsc.Mat

    """

    Type            = MatType
    Option          = MatOption
    AssemblyType    = MatAssemblyType
    InfoType        = MatInfoType
    Structure       = MatStructure
    DuplicateOption = MatDuplicateOption
    OrderingType    = MatOrderingType
    SolverType      = MatSolverType
    FactorShiftType = MatFactorShiftType
    SORType         = MatSORType
    CompositeType   = MatCompositeType
    MFFDType        = MatMFFDType
    MFFDStencil     = MatMFFDStencil
    #

    def __cinit__(self):
        self.obj = <PetscObject*> &self.mat
        self.mat = NULL

    # unary operations

    def __pos__(self):
        return mat_pos(self)

    def __neg__(self):
        return mat_neg(self)

    # inplace binary operations

    def __iadd__(self, other):
        return mat_iadd(self, other)

    def __isub__(self, other):
        return mat_isub(self, other)

    def __imul__(self, other):
        return mat_imul(self, other)

    def __idiv__(self, other):
        return mat_idiv(self, other)

    def __itruediv__(self, other):
        return mat_idiv(self, other)

    # binary operations

    def __add__(self, other):
        return mat_add(self, other)

    def __radd__(self, other):
        return mat_radd(self, other)

    def __sub__(self, other):
        return mat_sub(self, other)

    def __rsub__(self, other):
        return mat_rsub(self, other)

    def __mul__(self, other):
        return mat_mul(self, other)

    def __rmul__(self, other):
        return mat_rmul(self, other)

    def __div__(self, other):
        return mat_div(self, other)

    def __rdiv__(self, other):
        return mat_rdiv(self, other)

    def __truediv__(self, other):
        return mat_div(self, other)

    def __rtruediv__(self, other):
        return mat_rdiv(self, other)

    def __matmul__(self, other):
        return mat_matmul(self, other)

    #

    def __getitem__(self, ij):
        return mat_getitem(self, ij)

    def __setitem__(self, ij, v):
        mat_setitem(self, ij, v)

    def __call__(self, x, y=None):
        if y is None:
            y = self.createVecLeft()
        self.mult(x, y)
        return y
    #

    def view(self, Viewer viewer=None) -> None:
        """View the matrix.

        Collective.

        Parameters
        ----------
        viewer
            A `Viewer` instance or `None` for the default viewer.

        Notes
        -----
        Viewers with type `Viewer.Type.ASCII` are only recommended for small
        matrices on small numbers of processes. Larger matrices should use a
        binary format like `Viewer.Type.BINARY`.

        See Also
        --------
        load, Viewer, petsc.MatView

        """
        cdef PetscViewer vwr = NULL
        if viewer is not None: vwr = viewer.vwr
        CHKERR(MatView(self.mat, vwr))

    def destroy(self) -> Self:
        """Destroy the matrix.

        Collective.

        See Also
        --------
        create, petsc.MatDestroy

        """
        CHKERR(MatDestroy(&self.mat))
        return self

    def create(self, comm: Comm | None = None) -> Self:
        """Create the matrix.

        Collective.

        Once created, the user should call `setType` or
        `setFromOptions` before using the matrix. Alternatively, specific
        creation routines such as `createAIJ` or
        `createBAIJ` can be used.

        Parameters
        ----------
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        destroy, petsc.MatCreate

        """
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef PetscMat newmat = NULL
        CHKERR(MatCreate(ccomm, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def setType(self, mat_type: Type | str) -> None:
        """Set the matrix type.

        Collective.

        Parameters
        ----------
        mat_type
            The matrix type.

        See Also
        --------
        create, getType, petsc.MatSetType

        """
        cdef PetscMatType cval = NULL
        mat_type = str2bytes(mat_type, &cval)
        CHKERR(MatSetType(self.mat, cval))

    def setSizes(
        self,
        size: MatSizeSpec,
        bsize: MatBlockSizeSpec | None = None) -> None:
        """Set the local, global and block sizes.

        Collective.

        Parameters
        ----------
        size
            Matrix size.
        bsize
            Matrix block size. If `None`, a block size of ``1`` is set.

        Examples
        --------
        Create a `Mat` with ``n`` rows and columns and the same local and
        global sizes.

        >>> mat = PETSc.Mat().create()
        >>> mat.setFromOptions()
        >>> mat.setSizes(n)

        Create a `Mat` with ``nr`` rows, ``nc`` columns and the same local and
        global sizes.

        >>> mat = PETSc.Mat().create()
        >>> mat.setFromOptions()
        >>> mat.setSizes([nr, nc])

        Create a `Mat` with ``nrl`` local rows, ``nrg`` global rows, ``ncl``
        local columns and ``ncg`` global columns.

        >>> mat = PETSc.Mat().create()
        >>> mat.setFromOptions()
        >>> mat.setSizes([[nrl, nrg], [ncl, ncg]])

        See Also
        --------
        setBlockSize, setBlockSizes, petsc.MatSetSizes, petsc.MatSetBlockSize
        petsc.MatSetBlockSizes

        """
        cdef PetscInt rbs = 0, cbs = 0, m = 0, n = 0, M = 0, N = 0
        Mat_Sizes(size, bsize, &rbs, &cbs, &m, &n, &M, &N)
        CHKERR(MatSetSizes(self.mat, m, n, M, N))
        if rbs != PETSC_DECIDE:
            if cbs != PETSC_DECIDE:
                CHKERR(MatSetBlockSizes(self.mat, rbs, cbs))
            else:
                CHKERR(MatSetBlockSize(self.mat, rbs))

    def setBlockSize(self, bsize: int) -> None:
        """Set the matrix block size (same for rows and columns).

        Logically collective.

        Parameters
        ----------
        bsize
            Block size.

        See Also
        --------
        setBlockSizes, setSizes, petsc.MatSetBlockSize

        """
        cdef PetscInt bs = asInt(bsize)
        CHKERR(MatSetBlockSize(self.mat, bs))

    def setBlockSizes(self, row_bsize: int, col_bsize: int) -> None:
        """Set the row and column block sizes.

        Logically collective.

        Parameters
        ----------
        row_bsize
            Row block size.
        col_bsize
            Column block size.

        See Also
        --------
        setBlockSize, setSizes, petsc.MatSetBlockSizes

        """
        cdef PetscInt rbs = asInt(row_bsize)
        cdef PetscInt cbs = asInt(col_bsize)
        CHKERR(MatSetBlockSizes(self.mat, rbs, cbs))

    def setVariableBlockSizes(self, blocks: Sequence[int]) -> None:
        """Set diagonal point-blocks of the matrix.

        Not collective.

        See Also
        --------
        setBlockSize, petsc.MatSetVariableBlockSizes

        """
        cdef PetscInt nb=0, *b=NULL
        cdef object unused = iarray_i(blocks, &nb, &b)
        CHKERR(MatSetVariableBlockSizes(self.mat, nb, b))

    def setVecType(self, vec_type: Vec.Type | str) -> None:
        """Set the vector type.

        Collective.

        Parameters
        ----------
        vec_type
            Vector type used when creating vectors with `createVecs`.

        See Also
        --------
        getVecType, petsc.MatSetVecType

        """
        cdef PetscVecType cval = NULL
        vec_type = str2bytes(vec_type, &cval)
        CHKERR(MatSetVecType(self.mat, cval))

    def getVecType(self) -> str:
        """Return the vector type used by the matrix.

        Not collective.

        See Also
        --------
        setVecType, petsc.MatGetVecType

        """
        cdef PetscVecType cval = NULL
        CHKERR(MatGetVecType(self.mat, &cval))
        return bytes2str(cval)

    def setNestVecType(self, vec_type: Vec.Type | str) -> None:
        """Set the vector type for a `Type.NEST` matrix.

        Collective.

        Parameters
        ----------
        vec_type
            Vector type used when creating vectors with `createVecs`.

        See Also
        --------
        getVecType, petsc.MatNestSetVecType

        """
        cdef PetscVecType cval = NULL
        vec_type = str2bytes(vec_type, &cval)
        CHKERR(MatNestSetVecType(self.mat, cval))

    #

    def createAIJ(
        self,
        size: MatSizeSpec,
        bsize: MatBlockSizeSpec | None = None,
        nnz: NNZSpec | None = None,
        csr: CSRSpec | CSRIndicesSpec | None = None,
        comm: Comm | None = None) -> Self:
        """Create a sparse `Type.AIJ` matrix, optionally preallocating.

        Collective.

        To preallocate the matrix the user can either pass ``nnz`` or ``csr``
        describing the sparsity. If neither is set then preallocation will not
        occur. Consult the `PETSc manual <petsc:sec_matsparse>` for
        more information.

        Parameters
        ----------
        size
            Matrix size.
        bsize
            Matrix block size. If `None`, a block size of ``1`` is set.
        nnz
            Optional non-zeros preallocation pattern.
        csr
            Optional compressed sparse row layout information.
            If provided, it takes precedence on ``nnz``.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        setSizes, createBAIJ, petsc.MATAIJ, petsc.MATSEQAIJ, petsc.MATMPIAIJ
        petsc.MatCreateAIJ, petsc.MatSeqAIJSetPreallocation
        petsc.MatSeqAIJSetPreallocationCSR

        """
        # create matrix
        cdef PetscMat newmat = NULL
        Mat_Create(MATAIJ, comm, size, bsize, &newmat)
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        # preallocate matrix
        Mat_AllocAIJ(self.mat, nnz, csr)
        return self

    def createBAIJ(
        self,
        size: MatSizeSpec,
        bsize: MatBlockSizeSpec,
        nnz: NNZSpec | None = None,
        csr: CSRSpec | CSRIndicesSpec | None = None,
        comm: Comm | None = None) -> Self:
        """Create a sparse blocked `Type.BAIJ` matrix, optionally preallocating.

        Collective.

        To preallocate the matrix the user can either pass ``nnz`` or ``csr``
        describing the sparsity. If neither is set then preallocation will not
        occur. Consult the `PETSc manual <petsc:sec_matsparse>` for
        more information.

        Parameters
        ----------
        size
            Matrix size.
        bsize
            Matrix block size.
        nnz
            Optional non-zeros preallocation pattern for block rows.
        csr
            Optional block-compressed sparse row layout information.
            If provided, it takes precedence on ``nnz``.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        setSizes, createAIJ, petsc.MATBAIJ, petsc.MATSEQBAIJ
        petsc.MATMPIBAIJ, petsc.MatCreateBAIJ

        """
        # create matrix
        cdef PetscMat newmat = NULL
        Mat_Create(MATBAIJ, comm, size, bsize, &newmat)
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        # preallocate matrix
        Mat_AllocAIJ(self.mat, nnz, csr)
        return self

    def createSBAIJ(
        self,
        size: MatSizeSpec,
        bsize: MatBlockSizeSpec,
        nnz: NNZSpec | None = None,
        csr: CSRSpec | CSRIndicesSpec | None = None,
        comm: Comm | None = None) -> Self:
        """Create a sparse `Type.SBAIJ` matrix in symmetric block format.

        Collective.

        To preallocate the matrix the user can either pass ``nnz`` or ``csr``
        describing the sparsity. If neither is set then preallocation will not
        occur. Consult the `PETSc manual <petsc:sec_matsparse>` for
        more information.

        Parameters
        ----------
        size
            Matrix size.
        bsize
            Matrix block size.
        nnz
            Optional upper-triangular (including diagonal)
            non-zeros preallocation pattern for block rows.
        csr
            Optional block-compressed sparse row layout information.
            If provided, it takes precedence on ``nnz``.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        createAIJ, createBAIJ, petsc.MatCreateSBAIJ

        """
        # create matrix
        cdef PetscMat newmat = NULL
        Mat_Create(MATSBAIJ, comm, size, bsize, &newmat)
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        # preallocate matrix
        Mat_AllocAIJ(self.mat, nnz, csr)
        return self

    def createAIJCRL(
        self,
        size: MatSizeSpec,
        bsize: MatBlockSizeSpec | None = None,
        nnz: NNZSpec | None = None,
        csr: CSRSpec | CSRIndicesSpec | None = None,
        comm: Comm | None = None) -> Self:
        """Create a sparse `Type.AIJCRL` matrix.

        Collective.

        This is similar to `Type.AIJ` matrices but stores some additional
        information that improves vectorization for the matrix-vector product.

        To preallocate the matrix the user can either pass ``nnz`` or ``csr``
        describing the sparsity. If neither is set then preallocation will not
        occur. Consult the `PETSc manual <petsc:sec_matsparse>` for
        more information.

        Parameters
        ----------
        size
            Matrix size.
        bsize
            Matrix block size. If `None`, a block size of ``1`` is set.
        nnz
            Optional non-zeros preallocation pattern.
        csr
            Optional compressed sparse row layout information.
            If provided, it takes precedence on ``nnz``.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        createAIJ, createBAIJ, petsc.MatCreateSeqAIJCRL
        petsc.MatCreateMPIAIJCRL

        """
        # create matrix
        cdef PetscMat newmat = NULL
        Mat_Create(MATAIJCRL, comm, size, bsize, &newmat)
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        # preallocate matrix
        Mat_AllocAIJ(self.mat, nnz, csr)
        return self

    def setPreallocationNNZ(self, nnz: NNZSpec) -> Self:
        """Preallocate memory for the matrix with a non-zero pattern.

        Collective.

        Correct preallocation can result in a dramatic reduction in matrix
        assembly time.

        Parameters
        ----------
        nnz
            The number of non-zeros per row for the local portion of the matrix,
            or a 2-tuple for the on-process and off-process part of the matrix.

        See Also
        --------
        setPreallocationCSR, createAIJ, petsc.MatSeqAIJSetPreallocation
        petsc.MatMPIAIJSetPreallocation

        """
        cdef PetscBool done = PETSC_FALSE
        CHKERR(MatIsPreallocated(self.mat, &done))
        # if done: raise Error(PETSC_ERR_ORDER)
        Mat_AllocAIJ_NNZ(self.mat, nnz)
        return self

    def setPreallocationCOO(self, coo_i: Sequence[int], coo_j: Sequence[int]) -> Self:
        """Set preallocation using coordinate format with global indices.

        Collective.

        Parameters
        ----------
        coo_i
            Row indices in COO format.
        coo_j
            Column indices in COO format.

        See Also
        --------
        setValuesCOO, setPreallocationNNZ, setPreallocationCSR
        petsc.MatSetPreallocationCOO

        """
        cdef PetscInt ncoo_i = 0, ncoo_j = 0
        cdef PetscInt *ccoo_i = NULL, *ccoo_j = NULL
        cdef PetscCount ncoo = 0

        coo_i = iarray_i(coo_i, &ncoo_i, &ccoo_i)
        coo_j = iarray_i(coo_j, &ncoo_j, &ccoo_j)

        if ncoo_i != ncoo_j:
            raise ValueError("coo_i and coo_j must have the same length")

        ncoo = <PetscCount> ncoo_i
        CHKERR(MatSetPreallocationCOO(self.mat, ncoo, ccoo_i, ccoo_j))
        return self

    def setPreallocationCOOLocal(self, coo_i: Sequence[int], coo_j: Sequence[int]) -> Self:
        """Set preallocation using coordinate format with local indices.

        Collective.

        Parameters
        ----------
        coo_i
            Row indices in COO format.
        coo_j
            Column indices in COO format.

        See Also
        --------
        setPreallocationCOO, setValuesCOO, setLGMap
        petsc.MatSetPreallocationCOOLocal, petsc.MatSetPreallocationCOOLocal

        """
        cdef PetscInt ncoo_i = 0, ncoo_j = 0
        cdef PetscInt *ccoo_i = NULL, *ccoo_j = NULL
        cdef PetscCount ncoo = 0

        coo_i = iarray_i(coo_i, &ncoo_i, &ccoo_i)
        coo_j = iarray_i(coo_j, &ncoo_j, &ccoo_j)

        if ncoo_i != ncoo_j:
            raise ValueError("coo_i and coo_j must have the same length")

        ncoo = <PetscCount> ncoo_i
        CHKERR(MatSetPreallocationCOOLocal(self.mat, ncoo, ccoo_i, ccoo_j))
        return self

    def setPreallocationCSR(self, csr: CSRSpec | CSRIndicesSpec) -> Self:
        """Preallocate memory for the matrix with a CSR layout.

        Collective.

        Correct preallocation can result in a dramatic reduction in matrix
        assembly time.

        Parameters
        ----------
        csr
            Local matrix data in compressed sparse row layout format.

        Notes
        -----
        Must use the block-compressed form with `Type.BAIJ` and `Type.SBAIJ`.

        See Also
        --------
        setPreallocationNNZ, createAIJ, createBAIJ, createSBAIJ
        petsc.MatSeqAIJSetPreallocationCSR
        petsc.MatMPIAIJSetPreallocationCSR
        petsc.MatSeqBAIJSetPreallocationCSR
        petsc.MatMPIBAIJSetPreallocationCSR
        petsc.MatSeqSBAIJSetPreallocationCSR
        petsc.MatMPISBAIJSetPreallocationCSR

        """
        cdef PetscBool done = PETSC_FALSE
        CHKERR(MatIsPreallocated(self.mat, &done))
        # if done: raise Error(PETSC_ERR_ORDER)
        Mat_AllocAIJ_CSR(self.mat, csr)
        return self

    def preallocatorPreallocate(self, Mat A, fill: bool = True) -> None:
        """Preallocate memory for a matrix using a preallocator matrix.

        Collective.

        The current matrix (``self``) must be of type `Type.PREALLOCATOR`.

        Parameters
        ----------
        A
            The matrix to be preallocated.
        fill
            Flag indicating whether or not to insert zeros into
            the newly allocated matrix, defaults to `True`.

        See Also
        --------
        petsc.MatPreallocatorPreallocate

        """
        cdef PetscBool cfill = asBool(fill)
        CHKERR(MatPreallocatorPreallocate(self.mat, cfill, A.mat))

    def createAIJWithArrays(
        self,
        size: MatSizeSpec,
        csr: CSRSpec | tuple[CSRSpec, CSRSpec],
        bsize: MatBlockSizeSpec | None = None,
        comm: Comm | None = None) -> Self:
        """Create a sparse `Type.AIJ` matrix with data in CSR format.

        Collective.

        Parameters
        ----------
        size
            Matrix size.
        csr
            Local matrix data in compressed sparse row format.
        bsize
            Matrix block size. If `None`, a block size of ``1`` is set.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        Notes
        -----
        For `Type.SEQAIJ` matrices, the ``csr`` data is not copied.
        For `Type.MPIAIJ` matrices, the ``csr`` data is not copied only
        in the case it represents on-process and off-process information.

        See Also
        --------
        createAIJ, petsc.MatCreateSeqAIJWithArrays
        petsc.MatCreateMPIAIJWithArrays, petsc.MatCreateMPIAIJWithSplitArrays

        """
        # communicator
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        # sizes and block sizes
        cdef PetscInt rbs = 0, cbs = 0, m = 0, n = 0, M = 0, N = 0
        Mat_Sizes(size, bsize, &rbs, &cbs, &m, &n, &M, &N)
        if rbs == PETSC_DECIDE: rbs = 1
        if cbs == PETSC_DECIDE: cbs = rbs
        Sys_Layout(ccomm, rbs, &m, &M)
        Sys_Layout(ccomm, cbs, &n, &N)
        # unpack CSR argument
        cdef object pi, pj, pv, poi, poj, pov
        try:
            (pi, pj, pv), (poi, poj, pov) = csr
        except (TypeError, ValueError):
            pi, pj, pv = csr
            poi = poj = pov = None
        # rows, cols, and values
        cdef PetscInt ni=0, noi=0, *i=NULL, *oi=NULL
        cdef PetscInt nj=0, noj=0, *j=NULL, *oj=NULL
        pi = iarray_i(pi, &ni, &i) # Row pointers (diagonal)
        pj = iarray_i(pj, &nj, &j) # Column indices (diagonal)
        Mat_ValidateCSR(m, ni, i, nj)
        if poi is not None and poj is not None:
            poi = iarray_i(poi, &noi, &oi) # Row pointers (off-diagonal)
            poj = iarray_i(poj, &noj, &oj) # Column indices (off-diagonal)
        cdef PetscInt nv=0, nov=0
        cdef PetscScalar *v=NULL, *ov=NULL
        pv = iarray_s(pv, &nv, &v) # Non-zero values (diagonal)
        if nj != nv:  raise ValueError(
            "Given %d column indices but %d non-zero values" %
            (toInt(nj), toInt(nv)))
        if pov is not None:
            pov = iarray_s(pov, &nov, &ov) # Non-zero values (off-diagonal)
        # create matrix
        cdef PetscMat newmat = NULL
        if comm_size(ccomm) == 1:
            CHKERR(MatCreateSeqAIJWithArrays(
                ccomm, m, n, i, j, v, &newmat))
            csr = (pi, pj, pv)
        else:
            # if off-diagonal components are provided then SplitArrays can be
            # used (and not cause a copy).
            if oi != NULL and oj != NULL and ov != NULL:
                Mat_ValidateCSR(m, noi, oi, noj)
                if noj != nov: raise ValueError(
                    "Given %d off-diagonal column indices but %d non-zero values" %
                    (toInt(noj), toInt(nov)))
                CHKERR(MatCreateMPIAIJWithSplitArrays(
                    ccomm, m, n, M, N, i, j, v, oi, oj, ov, &newmat))
                csr = ((pi, pj, pv), (poi, poj, pov))
            else:
                CHKERR(MatCreateMPIAIJWithArrays(
                    ccomm, m, n, M, N, i, j, v, &newmat))
                csr = None
        CHKERR(MatSetBlockSizes(newmat, rbs, cbs))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        self.set_attr('__csr__', csr)
        return self

    #

    def createDense(
        self,
        size: MatSizeSpec,
        bsize: MatBlockSizeSpec | None = None,
        array: Sequence[Scalar] | None = None,
        comm: Comm | None = None) -> Self:
        """Create a `Type.DENSE` matrix.

        Collective.

        Parameters
        ----------
        size
            Matrix size.
        bsize
            Matrix block size. If `None`, a block size of ``1`` is set.
        array
            Optional matrix data. If `None`, memory is internally allocated.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        createDenseCUDA, petsc.MATDENSE, petsc.MatCreateDense

        """
        # create matrix
        cdef PetscMat newmat = NULL
        Mat_Create(MATDENSE, comm, size, bsize, &newmat)
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        # preallocate matrix
        if array is not None:
            array = Mat_AllocDense(self.mat, array)
            self.set_attr('__array__', array)
        return self

    def createDenseCUDA(
        self,
        size: MatSizeSpec,
        bsize: MatBlockSizeSpec | None = None,
        array: Sequence[Scalar] | None = None,
        cudahandle: int | None = None,
        comm: Comm | None = None) -> Self:
        """Create a `Type.DENSECUDA` matrix with optional host and device data.

        Collective.

        Parameters
        ----------
        size
            Matrix size.
        bsize
            Matrix block size. If `None`, a block size of ``1`` is set.
        array
            Host data. Will be lazily allocated if `None`.
        cudahandle
            Address of the array on the GPU. Will be lazily allocated if
            `None`. If ``cudahandle`` is provided, ``array`` will be
            ignored.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        createDense, petsc.MatCreateDenseCUDA

        """
        # create matrix
        cdef PetscMat newmat = NULL
        # communicator
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        # sizes and block sizes
        cdef PetscInt rbs = 0, cbs = 0, m = 0, n = 0, M = 0, N = 0

        # FIXME handle the case of array not None?
        if cudahandle is not None:
            Mat_Sizes(size, None, &rbs, &cbs, &m, &n, &M, &N)
            if rbs == PETSC_DECIDE: rbs = 1
            if cbs == PETSC_DECIDE: cbs = rbs
            Sys_Layout(ccomm, rbs, &m, &M)
            Sys_Layout(ccomm, cbs, &n, &N)
            # create matrix and set sizes
            CHKERR(MatCreateDenseCUDA(ccomm, m, n, M, N, <PetscScalar*>(<Py_uintptr_t>cudahandle), &newmat))
            # Does block size make sense for MATDENSE?
            CHKERR(MatSetBlockSizes(newmat, rbs, cbs))
        else:
            Mat_Create(MATDENSECUDA, comm, size, bsize, &newmat)
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        if cudahandle is None and array is not None:
            array = Mat_AllocDense(self.mat, array)
            self.set_attr('__array__', array)
        return self

    def createWithDLPack(self, object dltensor, comm: Comm | None = None) -> Self:
        """Create a dense matrix sharing the storage of a DLPack tensor.

        Collective.

        Parameters
        ----------
        dltensor
            Object implementing ``__dlpack__`` or an unconsumed DLPack capsule.
            The two-dimensional tensor stores the local rows and all global
            columns in column-major order. Padding between columns is allowed.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        Notes
        -----
        The global row count is the sum of the local row counts. The column
        count must agree across ranks. PETSc distributes the column layout
        automatically. CPU, CUDA, and HIP storage are supported.

        The matrix keeps the imported storage alive. Do not modify it through
        the original tensor while PETSc uses the matrix: such writes do not
        update PETSc's cached values or CPU/GPU memory state. To modify the
        matrix externally, acquire a new view with `toDLPack` and release all
        its aliases before resuming PETSc operations.

        Both legacy and DLPack 1.0 capsules are accepted. Versioned inputs
        must provide writable storage. For GPU inputs, the current PETSc
        device context must use the tensor's device. With a raw capsule,
        the caller must order producer work before that context; passing an
        object with ``__dlpack__`` negotiates this dependency automatically.

        See Also
        --------
        toDLPack, createDense, Vec.createWithDLPack, petsc.MatCreateDenseWithMemType

        """
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef DLTensor* tensor = NULL
        cdef PetscScalar* data = NULL
        cdef PetscInt m = 0, N = 0, lda = 0
        cdef PetscMemType mtype = PETSC_MEMTYPE_HOST
        cdef PetscMat newmat = NULL
        cdef _DLPackOwner owner = _DLPackOwner()

        dltensor = dlpack_get_capsule(dltensor)
        tensor = dlpack_capsule_tensor(dltensor)
        dlpack_validate_tensor(tensor, True, False)
        if tensor.ndim != 2:
            raise ValueError('DLPack matrix tensor must have two dimensions')
        m, N = asInt(tensor.shape[0]), asInt(tensor.shape[1])
        lda = m
        # Empty tensors have no elements, so their strides impose no constraints.
        if m and N:
            if tensor.strides == NULL:
                # NULL strides mean C order, also column-major for a single row or column.
                if m > 1 and N > 1:
                    raise ValueError('DLPack matrix tensor must use column-major storage')
            else:
                # Strides along singleton dimensions do not affect element addresses.
                if m > 1 and tensor.strides[0] != 1:
                    raise ValueError('DLPack matrix rows must have unit stride')
                if N > 1:
                    if tensor.strides[1] < m:
                        raise ValueError('DLPack matrix columns must not overlap')
                    lda = asInt(tensor.strides[1])
        mtype = dlpack_memtype(tensor.ctx)
        if tensor.data != NULL:
            data = <PetscScalar*>(<char*>tensor.data + tensor.byte_offset)
        CHKERR(MatCreateDenseWithMemType(
            ccomm, mtype, m, PETSC_DECIDE, PETSC_DECIDE, N, lda, data, &newmat))
        owner.take(dltensor)
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        self.set_attr('__dlpack_owner__', owner)
        return self

    def setPreallocationDense(self, array: Sequence[Scalar]) -> Self:
        """Set the array used for storing matrix elements for a dense matrix.

        Collective.

        Parameters
        ----------
        array
            Array that will be used to store matrix data.

        See Also
        --------
        petsc.MatSeqDenseSetPreallocation, petsc.MatMPIDenseSetPreallocation

        """
        cdef PetscBool done = PETSC_FALSE
        CHKERR(MatIsPreallocated(self.mat, &done))
        # if done: raise Error(PETSC_ERR_ORDER)
        array = Mat_AllocDense(self.mat, array)
        self.set_attr('__array__', array)
        return self

    #

    def createScatter(self, Scatter scatter, comm: Comm | None = None) -> Self:
        """Create a `Type.SCATTER` matrix from a vector scatter.

        Collective.

        Parameters
        ----------
        scatter
            Vector scatter.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        petsc.MATSCATTER, petsc.MatCreateScatter

        """
        if comm is None: comm = scatter.getComm()
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateScatter(ccomm, scatter.sct, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createNormal(self, Mat mat) -> Self:
        """Create a `Type.NORMAL` matrix representing AᵀA.

        Collective.

        Parameters
        ----------
        mat
            The (possibly rectangular) matrix A.

        Notes
        -----
        The product AᵀA is never actually formed. Instead A and Aᵀ are used
        during `mult` and various other matrix operations.

        See Also
        --------
        petsc.MATNORMAL, petsc.MatCreateNormal

        """
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateNormal(mat.mat, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createTranspose(self, Mat mat) -> Self:
        """Create a `Type.TRANSPOSE` matrix that behaves like Aᵀ.

        Collective.

        Parameters
        ----------
        mat
            Matrix A to represent the transpose of.

        Notes
        -----
        The transpose is never actually formed. Instead `multTranspose` is
        called whenever the matrix-vector product is computed.

        See Also
        --------
        createNormal, petsc.MatCreateTranspose

        """
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateTranspose(mat.mat, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def getTransposeMat(self) -> Mat:
        """Return the internal matrix of a `Type.TRANSPOSE` matrix.

        Not collective.

        Parameters
        ----------
        mat
            Matrix A of type `Type.TRANSPOSE`.

        See Also
        --------
        petsc.MatTransposeGetMat

        """
        cdef Mat mat = type(self)()
        CHKERR(MatTransposeGetMat(self.mat, &mat.mat))
        CHKERR(PetscINCREF(mat.obj))
        return mat

    def createNormalHermitian(self, Mat mat) -> Self:
        """Create a `Type.NORMALHERMITIAN` matrix representing (A*)ᵀA.

        Collective.

        Parameters
        ----------
        mat
            The (possibly rectangular) matrix A.

        Notes
        -----
        The product (A*)ᵀA is never actually formed.

        See Also
        --------
        createHermitianTranspose, petsc.MATNORMAL, petsc.MATNORMALHERMITIAN
        petsc.MatCreateNormalHermitian

        """
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateNormalHermitian(mat.mat, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createHermitianTranspose(self, Mat mat) -> Self:
        """Create a `Type.HERMITIANTRANSPOSE` matrix that behaves like (A*)ᵀ.

        Collective.

        Parameters
        ----------
        mat
            Matrix A to represent the Hermitian transpose of.

        Notes
        -----
        The Hermitian transpose is never actually formed.

        See Also
        --------
        createNormal, createNormalHermitian
        petsc.MATHERMITIANTRANSPOSEVIRTUAL, petsc.MatCreateHermitianTranspose

        """
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateHermitianTranspose(mat.mat, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createLRC(
        self,
        Mat A or None: Mat | None,
        Mat U,
        Vec c or None: Vec | None,
        Mat V or None: Mat | None) -> Self:
        """Create a low-rank correction `Type.LRC` matrix representing A + UCVᵀ.

        Collective.

        Parameters
        ----------
        A
            Sparse matrix, can be `None`.
        U
            Dense rectangular matrix.
        c
            Vector containing the diagonal of ``C``, can be `None`.
        V
            Dense rectangular matrix, can be set to ``U`` or 'None'.

        Notes
        -----
        The matrix A + UCVᵀ is never actually formed.

        C is a diagonal matrix (represented as a vector) of order k, where k
        is the number of columns of both ``U`` and ``V``.

        If A is `None` then the new object behaves like a low-rank matrix UCVᵀ.

        Use the same matrix for ``V`` and ``U`` (or ``V=None``) for a symmetric
        low-rank correction, A + UCUᵀ.

        If ``c`` is `None` then the low-rank correction is just U*Vᵀ. If a
        sequential ``c`` vector is used for a parallel matrix, PETSc assumes
        that the values of the vector are consistently set across processors.

        See Also
        --------
        petsc.MATLRC, petsc.MatCreateLRC

        """
        cdef PetscMat Amat = NULL
        cdef PetscMat Umat = U.mat
        cdef PetscVec cvec = NULL
        cdef PetscMat Vmat = NULL
        cdef PetscMat newmat = NULL
        if A is not None: Amat = A.mat
        if c is not None: cvec = c.vec
        if V is not None: Vmat = V.mat
        CHKERR(MatCreateLRC(Amat, Umat, cvec, Vmat, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createSubMatrixVirtual(self, Mat A, IS isrow, IS iscol=None) -> Self:
        """Create a `Type.SUBMATRIX` matrix that acts as a submatrix.

        Collective.

        Parameters
        ----------
        A
            Matrix to extract submatrix from.
        isrow
            Rows present in the submatrix.
        iscol
            Columns present in the submatrix, defaults to ``isrow``.

        See Also
        --------
        petsc.MatCreateSubMatrixVirtual

        """
        if iscol is None: iscol = isrow
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateSubMatrixVirtual(A.mat, isrow.iset, iscol.iset, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createNest(
        self,
        mats: Sequence[Sequence[Mat]],
        isrows: Sequence[IS] | None = None,
        iscols: Sequence[IS] | None = None,
        comm: Comm | None = None) -> Self:
        """Create a `Type.NEST` matrix containing multiple submatrices.

        Collective.

        Parameters
        ----------
        mats
            Iterable of matrix block rows with size ``len(isrows)``.
            Each matrix block row must be of size ``len(iscols)``.
            Empty submatrices can be set with `None`.
        isrows
            Index set for each nested row block, defaults to contiguous
            ordering.
        iscols
            Index set for each nested column block, defaults to contiguous
            ordering.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        petsc.MatCreateNest, petsc.MATNEST

        """
        cdef object mat, row
        mats = [list(mat) for mat in mats]
        if not mats or not mats[0]:
            raise ValueError("mats must contain at least one block")
        for row in mats:
            if len(row) != len(mats[0]):
                raise ValueError("matrix block rows must have equal length")
        if isrows is not None:
            isrows = list(isrows)
            if len(isrows) != len(mats):
                raise ValueError("number of row index sets must match matrix block rows")
        else:
            isrows = None
        if iscols is not None:
            iscols = list(iscols)
            if len(iscols) != len(mats[0]):
                raise ValueError("number of column index sets must match matrix block columns")
        else:
            iscols = None
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef Py_ssize_t i, mr = len(mats)
        cdef Py_ssize_t j, mc = len(mats[0])
        cdef PetscInt nr = <PetscInt>mr
        cdef PetscInt nc = <PetscInt>mc
        cdef PetscMat *cmats   = NULL
        cdef PetscIS  *cisrows = NULL
        cdef PetscIS  *ciscols = NULL
        cdef object unused1, unused2, unused3
        unused1 = oarray_p(empty_p(nr*nc), NULL, <void**>&cmats)
        for i from 0 <= i < mr:
            for j from 0 <= j < mc:
                mat = mats[i][j]
                cmats[i*mc+j] = (<Mat?>mat).mat if mat is not None else NULL
        if isrows is not None:
            unused2 = oarray_p(empty_p(nr), NULL, <void**>&cisrows)
            for i from 0 <= i < mr: cisrows[i] = (<IS?>isrows[i]).iset
        if iscols is not None:
            unused3 = oarray_p(empty_p(nc), NULL, <void**>&ciscols)
            for j from 0 <= j < mc: ciscols[j] = (<IS?>iscols[j]).iset
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateNest(ccomm, nr, cisrows, nc, ciscols, cmats, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createComposite(
        self,
        mats: Sequence[Mat],
        comm: Comm | None = None) -> Self:
        """Create a `Type.COMPOSITE` matrix representing a sum or product of matrices.

        Collective.

        Parameters
        ----------
        mats
            Nonempty sequence of matrices.
        comm
            MPI communicator, defaults to the communicator of ``mats[0]``.

        Notes
        -----
        The composite matrix is never actually formed. By default it
        represents the sum of ``mats``. Use `setCompositeType` with
        `CompositeType.MULTIPLICATIVE` to represent the product
        ``mats[-1]*...*mats[1]*mats[0]``, which applies ``mats[0]`` first.

        See Also
        --------
        addCompositeMat, setCompositeType, getCompositeMats
        petsc.MatCreateComposite, petsc.MATCOMPOSITE

        """
        mats = list(mats)
        if not mats:
            raise ValueError("mats must contain at least one matrix")
        if comm is None:
            comm = (<Mat?>mats[0]).getComm()
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef Py_ssize_t i, m = len(mats)
        cdef PetscInt n = <PetscInt>m
        cdef PetscMat *cmats = NULL
        cdef object unused = oarray_p(empty_p(n), NULL, <void**>&cmats)
        for i from 0 <= i < m:
            cmats[i] = (<Mat?>mats[i]).mat
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateComposite(ccomm, n, cmats, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createH2OpusFromMat(
        self,
        Mat A,
        coordinates: Sequence[Scalar] | None = None,
        dist: bool | None = None,
        eta: float | None = None,
        leafsize: int | None = None,
        maxrank: int | None = None,
        bs: int | None = None,
        rtol: float | None = None) -> Self:
        """Create a hierarchical `Type.H2OPUS` matrix sampling from a provided operator.

        Collective.

        Parameters
        ----------
        A
            Matrix to be sampled.
        coordinates
            Coordinates of the points.
        dist
            Whether or not coordinates are distributed, defaults to `False`.
        eta
            Admissibility condition tolerance, defaults to `DECIDE`.
        leafsize
            Leaf size in cluster tree, defaults to `DECIDE`.
        maxrank
            Maximum rank permitted, defaults to `DECIDE`.
        bs
            Maximum number of samples to take concurrently, defaults to
            `DECIDE`.
        rtol
            Relative tolerance for construction, defaults to `DECIDE`.

        Notes
        -----
        See `petsc.MatCreateH2OpusFromMat` for the appropriate database
        options.

        See Also
        --------
        petsc_options, petsc.MatCreateH2OpusFromMat

        """
        cdef PetscInt cdim = 1
        cdef PetscReal *coords = NULL
        cdef PetscBool cdist = PETSC_FALSE
        cdef PetscReal peta = PETSC_DECIDE
        cdef PetscInt lsize = PETSC_DECIDE
        cdef PetscInt maxr = PETSC_DECIDE
        cdef PetscInt pbs = PETSC_DECIDE
        cdef PetscReal tol = PETSC_DECIDE
        cdef ndarray xyz
        cdef PetscInt nvtx
        cdef PetscInt rl = 0, cl = 0
        if dist is not None: cdist = asBool(dist)
        if eta is not None: peta = asReal(eta)
        if leafsize is not None: lsize = asInt(leafsize)
        if maxrank is not None: maxr = asInt(maxrank)
        if bs is not None: pbs = asInt(bs)
        if rtol is not None: tol = asReal(rtol)

        if coordinates is not None:
            xyz = iarray(coordinates, NPY_PETSC_REAL)
            if PyArray_ISFORTRAN(xyz): xyz = PyArray_Copy(xyz)
            if PyArray_NDIM(xyz) != 2: raise ValueError(
                ("coordinates must have two dimensions: "
                 "coordinates.ndim=%d") % (PyArray_NDIM(xyz)))
            nvtx = <PetscInt> PyArray_DIM(xyz, 0)
            CHKERR(MatGetLocalSize(A.mat, &rl, &cl))
            if cl != rl: raise ValueError("Not for rectangular matrices")
            if nvtx < rl: raise ValueError(
                ("coordinates size must be at least %d" % rl))
            cdim = <PetscInt> PyArray_DIM(xyz, 1)
            coords = <PetscReal*> PyArray_DATA(xyz)

        cdef PetscMat newmat = NULL
        CHKERR(MatCreateH2OpusFromMat(A.mat, cdim, coords, cdist, peta, lsize, maxr, pbs, tol, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createHtoolFromKernel(
        self,
        size: MatSizeSpec,
        spacedim: int,
        coords_target: Sequence[Scalar],
        coords_source: Sequence[Scalar],
        kernel: MatHtoolKernelFunction,
        kernelctx: Any = None,
        comm: Comm | None = None) -> Self:
        """Create a `Type.HTOOL` matrix using a kernel function defined in Python.

        Collective.

        Parameters
        ----------
        size
            Matrix size.
        spacedim
            Dimension of the coordinate space.
        coords_target
            Local target (row) coordinates, shape ``(m, spacedim)``.
        coords_source
            Local source (column) coordinates, shape ``(n, spacedim)``.
        kernel
            Python callable with signature
            ``kernel(sdim, M, N, rows, cols, v, ctx)`` that fills the
            submatrix ``v[i, j]`` for target index ``rows[i]`` and source
            index ``cols[j]``. ``v`` has shape ``(M, N)`` in column-major order.
        kernelctx
            Optional context passed as the last argument to ``kernel``.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        Notes
        -----
        This function is called while the Python Global Interpreter Lock
        (GIL) is held. As a result, pure Python implementations will not
        scale with multithreading. For better performance, users should
        delegate heavy computations to compiled code that releases the
        GIL. This allows parallel execution inside threaded regions.
        For maximum performance, consider implementing the generator
        directly in C or C++ instead of using the Python interface.
        See `petsc.MatCreateHtoolFromKernel` for the appropriate
        database options.

        See Also
        --------
        petsc_options, petsc.MatCreateHtoolFromKernel, getHtoolPermutationSource,
        getHtoolPermutationTarget, useHtoolPermutation, useHtoolRecompression,
        getHtoolEpsilon, setHtoolEpsilon, getHtoolEta, setHtoolEta,
        getHtoolMaxClusterLeafSize, setHtoolMaxClusterLeafSize,
        getHtoolCompressorType, setHtoolCompressorType,
        getHtoolClusteringType, setHtoolClusteringType

        """
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef PetscInt rbs = 0, cbs = 0, m = 0, n = 0, M = 0, N = 0
        Mat_Sizes(size, None, &rbs, &cbs, &m, &n, &M, &N)
        Sys_Layout(ccomm, 1, &m, &M)
        Sys_Layout(ccomm, 1, &n, &N)
        cdef PetscInt sdim = asInt(spacedim)
        cdef ndarray xt = iarray(coords_target, NPY_PETSC_REAL)
        if PyArray_ISFORTRAN(xt): xt = PyArray_Copy(xt)
        if PyArray_NDIM(xt) != 2: raise ValueError(
            ("coords_target must have two dimensions: "
             "coords_target.ndim=%d") % (PyArray_NDIM(xt)))
        cdef PetscInt nxt = <PetscInt> PyArray_DIM(xt, 0)
        if nxt < m: raise ValueError(
            ("coords_target size must be at least %d" % m))
        if <PetscInt> PyArray_DIM(xt, 1) != sdim: raise ValueError(
            ("coords_target must have %d columns" % sdim))
        cdef ndarray xs = iarray(coords_source, NPY_PETSC_REAL)
        if PyArray_ISFORTRAN(xs): xs = PyArray_Copy(xs)
        if PyArray_NDIM(xs) != 2: raise ValueError(
            ("coords_source must have two dimensions: "
             "coords_source.ndim=%d") % (PyArray_NDIM(xs)))
        cdef PetscInt nxs = <PetscInt> PyArray_DIM(xs, 0)
        if nxs < n: raise ValueError(
            ("coords_source size must be at least %d" % n))
        if <PetscInt> PyArray_DIM(xs, 1) != sdim: raise ValueError(
            ("coords_source must have %d columns" % sdim))
        # Store the Python kernel context to prevent garbage collection
        cdef object py_ctx = [kernel, kernelctx]
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateHtoolFromKernel(
            ccomm, m, n, M, N, sdim,
            <PetscReal*>PyArray_DATA(xt),
            <PetscReal*>PyArray_DATA(xs),
            MatHtoolKernelPython, <void*>py_ctx,
            &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        self.set_attr('__htool_kernel_ctx__', py_ctx)
        return self

    def createIS(
        self,
        size: MatSizeSpec,
        bsize: MatBlockSizeSpec | None = None,
        LGMap lgmapr = None,
        LGMap lgmapc = None,
        comm: Comm | None = None) -> Self:
        """Create a `Type.IS` matrix representing globally unassembled operators.

        Collective.

        Parameters
        ----------
        size
            Matrix size.
        bsize
            Matrix block size. If `None`, a block size of ``1`` is set.
        lgmapr
            Optional local-to-global mapping for the rows.
            If `None`, the local row space matches the global row space.
        lgmapc
            Optional local-to-global mapping for the columns.
            If `None`, the local column space matches the global column space.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        petsc.MATIS

        """
        # communicator and sizes
        if comm is None and lgmapr is not None: comm = lgmapr.getComm()
        if comm is None and lgmapc is not None: comm = lgmapc.getComm()
        cdef PetscLGMap lgmr = NULL
        cdef PetscLGMap lgmc = NULL
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef PetscInt rbs = 0, cbs = 0, m = 0, n = 0, M = 0, N = 0
        Mat_Sizes(size, bsize, &rbs, &cbs, &m, &n, &M, &N)
        Sys_Layout(ccomm, rbs, &m, &M)
        Sys_Layout(ccomm, cbs, &n, &N)
        # create matrix
        cdef PetscMat newmat = NULL
        cdef PetscInt bs = 1
        if rbs == cbs: bs = rbs
        if lgmapr is not None:
            lgmr = lgmapr.lgm
        if lgmapc is not None:
            lgmc = lgmapc.lgm
        CHKERR(MatCreateIS(ccomm, bs, m, n, M, N, lgmr, lgmc, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createConstantDiagonal(
        self,
        size: MatSizeSpec,
        diag: float,
        comm: Comm | None = None) -> Self:
        """Create a diagonal matrix of type `Type.CONSTANTDIAGONAL`.

        Collective.

        Parameters
        ----------
        size
            Matrix size.
        diag
            The diagonal value.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        createDiagonal

        """
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef PetscInt rbs = 0, cbs = 0, m = 0, n = 0, M = 0, N = 0
        Mat_Sizes(size, None, &rbs, &cbs, &m, &n, &M, &N)
        Sys_Layout(ccomm, rbs, &m, &M)
        Sys_Layout(ccomm, cbs, &n, &N)
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateConstantDiagonal(ccomm, m, n, M, N, diag, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createDiagonal(
        self,
        Vec diag) -> Self:
        """Create a diagonal matrix of type `Type.DIAGONAL`.

        Collective.

        Parameters
        ----------
        diag
            The vector holding diagonal values.

        See Also
        --------
        createConstantDiagonal

        """
        cdef PetscVec dvec = diag.vec
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateDiagonal(dvec, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createMFFD(self, size: MatSizeSpec, comm: Comm | None = None) -> Self:
        """Create a matrix-free finite difference Jacobian.

        Collective.

        See Also
        --------
        setMFFDFunction, setMFFDBase, setMFFDType, petsc.MatCreateMFFD

        """
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef PetscInt rbs = 0, cbs = 0, m = 0, n = 0, M = 0, N = 0
        Mat_Sizes(size, None, &rbs, &cbs, &m, &n, &M, &N)
        Sys_Layout(ccomm, rbs, &m, &M)
        Sys_Layout(ccomm, cbs, &n, &N)
        cdef PetscMat newmat = NULL
        CHKERR(MatCreateMFFD(ccomm, m, n, M, N, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createPython(self, size: MatSizeSpec, context: Any = None, comm: Comm | None = None) -> Self:
        """Create a `Type.PYTHON` matrix.

        Collective.

        Parameters
        ----------
        size
            Matrix size.
        context
            An instance of the Python class implementing the required methods.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        petsc_python_mat, setType, setPythonContext, Type.PYTHON

        """
        # communicator and sizes
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef PetscInt rbs = 0, cbs = 0, m = 0, n = 0, M = 0, N = 0
        Mat_Sizes(size, None, &rbs, &cbs, &m, &n, &M, &N)
        Sys_Layout(ccomm, rbs, &m, &M)
        Sys_Layout(ccomm, cbs, &n, &N)
        # create matrix
        # FIXME: propagate block sizes?
        cdef PetscMat newmat = NULL
        CHKERR(MatCreate(ccomm, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        CHKERR(MatSetSizes(self.mat, m, n, M, N))
        CHKERR(MatSetType(self.mat, MATPYTHON))
        CHKERR(MatPythonSetContext(self.mat, <void*>context))
        if context:
            CHKERR(MatSetUp(self.mat))
        return self

    def setPythonContext(self, context: Any) -> None:
        """Set the instance of the class implementing the required Python methods.

        Logically collective.

        Notes
        -----
        In order to use the matrix, `Mat.setUp` must be called after having set
        the context. Pass `None` to reset the matrix to its initial state.

        See Also
        --------
        petsc_python_mat, getPythonContext, setPythonType

        """
        CHKERR(MatPythonSetContext(self.mat, <void*>context))

    def getPythonContext(self) -> Any:
        """Return the instance of the class implementing the required Python methods.

        Not collective.

        See Also
        --------
        petsc_python_mat, setPythonContext

        """
        cdef void *context = NULL
        CHKERR(MatPythonGetContext(self.mat, &context))
        if context == NULL: return None
        else: return <object> context

    def setPythonType(self, py_type: str) -> None:
        """Set the fully qualified Python name of the class to be used.

        Collective.

        Notes
        -----
        In order to use the matrix, `Mat.setUp` must be called after having set
        the type.

        See Also
        --------
        petsc_python_mat, setPythonContext, getPythonType
        petsc.MatPythonSetType

        """
        cdef const char *cval = NULL
        py_type = str2bytes(py_type, &cval)
        CHKERR(MatPythonSetType(self.mat, cval))

    def getPythonType(self) -> str:
        """Return the fully qualified Python name of the class used by the matrix.

        Not collective.

        See Also
        --------
        petsc_python_mat, setPythonContext, setPythonType
        petsc.MatPythonGetType

        """
        cdef const char *cval = NULL
        CHKERR(MatPythonGetType(self.mat, &cval))
        return bytes2str(cval)

    #

    def setOptionsPrefix(self, prefix: str | None = None) -> None:
        """Set the prefix used for searching for options in the database.

        Logically collective.

        See Also
        --------
        petsc_options, getOptionsPrefix, petsc.MatSetOptionsPrefix

        """
        cdef const char *cval = NULL
        prefix = str2bytes(prefix, &cval)
        CHKERR(MatSetOptionsPrefix(self.mat, cval))

    def getOptionsPrefix(self) -> str:
        """Return the prefix used for searching for options in the database.

        Not collective.

        See Also
        --------
        petsc_options, setOptionsPrefix, petsc.MatGetOptionsPrefix

        """
        cdef const char *cval = NULL
        CHKERR(MatGetOptionsPrefix(self.mat, &cval))
        return bytes2str(cval)

    def appendOptionsPrefix(self, prefix: str | None = None) -> None:
        """Append to the prefix used for searching for options in the database.

        Logically collective.

        See Also
        --------
        petsc_options, setOptionsPrefix, petsc.MatAppendOptionsPrefix

        """
        cdef const char *cval = NULL
        prefix = str2bytes(prefix, &cval)
        CHKERR(MatAppendOptionsPrefix(self.mat, cval))

    def setFromOptions(self) -> None:
        """Configure the matrix from the options database.

        Collective.

        See Also
        --------
        petsc_options, petsc.MatSetFromOptions

        """
        CHKERR(MatSetFromOptions(self.mat))

    def setUp(self) -> Self:
        """Set up the internal data structures for using the matrix.

        Collective.

        See Also
        --------
        petsc.MatSetUp

        """
        CHKERR(MatSetUp(self.mat))
        return self

    def setOption(self, option: Option, flag: bool) -> None:
        """Set option.

        Collective.

        See Also
        --------
        getOption, petsc.MatSetOption

        """
        CHKERR(MatSetOption(self.mat, option, flag))

    def getOption(self, option: Option) -> bool:
        """Return the option value.

        Not collective.

        See Also
        --------
        setOption, petsc.MatGetOption

        """
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatGetOption(self.mat, option, &flag))
        return toBool(flag)

    def getType(self) -> str:
        """Return the type of the matrix.

        Not collective.

        See Also
        --------
        setType, Type, petsc.MatGetType

        """
        cdef PetscMatType cval = NULL
        CHKERR(MatGetType(self.mat, &cval))
        return bytes2str(cval)

    def getSize(self) -> tuple[int, int]:
        """Return the global number of rows and columns.

        Not collective.

        See Also
        --------
        getLocalSize, getSizes, petsc.MatGetSize

        """
        cdef PetscInt M = 0, N = 0
        CHKERR(MatGetSize(self.mat, &M, &N))
        return (toInt(M), toInt(N))

    def getLocalSize(self) -> tuple[int, int]:
        """Return the local number of rows and columns.

        Not collective.

        See Also
        --------
        getSize, petsc.MatGetLocalSize

        """
        cdef PetscInt m = 0, n = 0
        CHKERR(MatGetLocalSize(self.mat, &m, &n))
        return (toInt(m), toInt(n))

    def getSizes(self) -> tuple[LayoutSizeSpec, LayoutSizeSpec]:
        """Return the tuple of matrix layouts.

        Not collective.

        See Also
        --------
        getLocalSize, getSize

        """
        cdef PetscInt m = 0, n = 0
        cdef PetscInt M = 0, N = 0
        CHKERR(MatGetLocalSize(self.mat, &m, &n))
        CHKERR(MatGetSize(self.mat, &M, &N))
        return ((toInt(m), toInt(M)), (toInt(n), toInt(N)))

    def getBlockSize(self) -> int:
        """Return the matrix block size.

        Not collective.

        See Also
        --------
        getBlockSize, petsc.MatGetBlockSize

        """
        cdef PetscInt bs = 0
        CHKERR(MatGetBlockSize(self.mat, &bs))
        return toInt(bs)

    def getBlockSizes(self) -> tuple[int, int]:
        """Return the row and column block sizes.

        Not collective.

        See Also
        --------
        getBlockSize, petsc.MatGetBlockSizes

        """
        cdef PetscInt rbs = 0, cbs = 0
        CHKERR(MatGetBlockSizes(self.mat, &rbs, &cbs))
        return (toInt(rbs), toInt(cbs))

    def getOwnershipRange(self) -> tuple[int, int]:
        """Return the locally owned range of rows.

        Not collective.

        See Also
        --------
        getOwnershipRanges, getOwnershipRangeColumn, petsc.MatGetOwnershipRange

        """
        cdef PetscInt ival1 = 0, ival2 = 0
        CHKERR(MatGetOwnershipRange(self.mat, &ival1, &ival2))
        return (toInt(ival1), toInt(ival2))

    def getOwnershipRanges(self) -> ArrayInt:
        """Return the range of rows owned by each process.

        Not collective.

        The returned array is the result of exclusive scan of the local sizes.

        See Also
        --------
        getOwnershipRange, petsc.MatGetOwnershipRanges

        """
        cdef const PetscInt *rowrng = NULL
        CHKERR(MatGetOwnershipRanges(self.mat, &rowrng))
        cdef MPI_Comm comm = MPI_COMM_NULL
        CHKERR(PetscObjectGetComm(<PetscObject>self.mat, &comm))
        cdef int size = -1
        CHKERR(<PetscErrorCode>MPI_Comm_size(comm, &size))
        return array_i(size+1, rowrng)

    def getOwnershipRangeColumn(self) -> tuple[int, int]:
        """Return the locally owned range of columns.

        Not collective.

        See Also
        --------
        getOwnershipRangesColumn, getOwnershipRange
        petsc.MatGetOwnershipRangeColumn

        """
        cdef PetscInt ival1 = 0, ival2 = 0
        CHKERR(MatGetOwnershipRangeColumn(self.mat, &ival1, &ival2))
        return (toInt(ival1), toInt(ival2))

    def getOwnershipRangesColumn(self) -> ArrayInt:
        """Return the range of columns owned by each process.

        Not collective.

        See Also
        --------
        getOwnershipRangeColumn, petsc.MatGetOwnershipRangesColumn

        """
        cdef const PetscInt *colrng = NULL
        CHKERR(MatGetOwnershipRangesColumn(self.mat, &colrng))
        cdef MPI_Comm comm = MPI_COMM_NULL
        CHKERR(PetscObjectGetComm(<PetscObject>self.mat, &comm))
        cdef int size = -1
        CHKERR(<PetscErrorCode>MPI_Comm_size(comm, &size))
        return array_i(size+1, colrng)

    def getOwnershipIS(self) -> tuple[IS, IS]:
        """Return the ranges of rows and columns owned by each process as index sets.

        Not collective.

        See Also
        --------
        getOwnershipRanges, getOwnershipRangesColumn, petsc.MatGetOwnershipIS

        """
        cdef IS rows = IS()
        cdef IS cols = IS()
        CHKERR(MatGetOwnershipIS(self.mat, &rows.iset, &cols.iset))
        return (rows, cols)

    def getInfo(self, info: InfoType | None = None) -> dict[str, float]:
        """Return summary information.

        Collective.

        Parameters
        ----------
        info
            If `None`, it uses `InfoType.GLOBAL_SUM`.

        See Also
        --------
        petsc.MatInfo, petsc.MatGetInfo

        """
        cdef PetscMatInfoType itype = infotype(info)
        cdef PetscMatInfo cinfo
        CHKERR(MatGetInfo(self.mat, itype, &cinfo))
        return cinfo

    def duplicate(self, copy: DuplicateOption | bool = False) -> Mat:
        """Return a clone of the matrix.

        Collective.

        Parameters
        ----------
        copy
            If `True`, it also copies the values.

        See Also
        --------
        petsc.MatDuplicate

        """
        cdef PetscMatDuplicateOption flag = matduplicateoption(copy)
        cdef Mat mat = type(self)()
        CHKERR(MatDuplicate(self.mat, flag, &mat.mat))
        return mat

    def copy(self, Mat result=None, structure: Structure | None = None) -> Mat:
        """Return a copy of the matrix.

        Collective.

        Parameters
        ----------
        result
            Optional return matrix. If `None`, it is internally created.
        structure
            The copy structure. Only relevant if ``result`` is not `None`.

        See Also
        --------
        petsc.MatCopy, petsc.MatDuplicate

        """
        cdef PetscMatDuplicateOption copy = MAT_COPY_VALUES
        cdef PetscMatStructure mstr = matstructure(structure)
        if result is None:
            result = type(self)()
        if result.mat == NULL:
            CHKERR(MatDuplicate(self.mat, copy, &result.mat))
        else:
            CHKERR(MatCopy(self.mat, result.mat, mstr))
        return result

    def load(self, Viewer viewer) -> Self:
        """Load a matrix.

        Collective.

        See Also
        --------
        petsc.MatLoad

        """
        cdef MPI_Comm comm = MPI_COMM_NULL
        cdef PetscObject obj = <PetscObject>(viewer.vwr)
        if self.mat == NULL:
            CHKERR(PetscObjectGetComm(obj, &comm))
            CHKERR(MatCreate(comm, &self.mat))
        CHKERR(MatLoad(self.mat, viewer.vwr))
        return self

    def convert(self, mat_type: Type | str | None = None, Mat out=None) -> Mat:
        """Convert the matrix type.

        Collective.

        Parameters
        ----------
        mat_type
            The type of the new matrix. If `None` uses `Type.SAME`.
        out
            Optional return matrix. If `None`, inplace conversion is performed.
            Otherwise, the matrix is reused.

        See Also
        --------
        petsc.MatConvert

        """
        cdef PetscMatType mtype = MATSAME
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        mat_type = str2bytes(mat_type, &mtype)
        if mtype == NULL: mtype = MATSAME
        if out is None: out = self
        if out.mat == self.mat:
            reuse = MAT_INPLACE_MATRIX
        elif out.mat == NULL:
            reuse = MAT_INITIAL_MATRIX
        else:
            reuse = MAT_REUSE_MATRIX
        CHKERR(MatConvert(self.mat, mtype, reuse, &out.mat))
        return out

    def transpose(self, Mat out=None) -> Mat:
        """Return the transposed matrix.

        Collective.

        Parameters
        ----------
        out
            Optional return matrix. If `None`, inplace transposition is performed.
            Otherwise, the matrix is reused.

        See Also
        --------
        petsc.MatTranspose

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        if out is None: out = self
        if out.mat == self.mat:
            reuse = MAT_INPLACE_MATRIX
        elif out.mat == NULL:
            reuse = MAT_INITIAL_MATRIX
        else:
            reuse = MAT_REUSE_MATRIX
        CHKERR(MatTranspose(self.mat, reuse, &out.mat))
        return out

    def setTransposePrecursor(self, Mat out) -> None:
        """Set transpose precursor.

        Logically collective.

        See Also
        --------
        petsc.MatTransposeSetPrecursor

        """
        CHKERR(MatTransposeSetPrecursor(self.mat, out.mat))

    def hermitianTranspose(self, Mat out=None) -> Mat:
        """Return the transposed Hermitian matrix.

        Collective.

        Parameters
        ----------
        out
            Optional return matrix. If `None`, inplace transposition is performed.
            Otherwise, the matrix is reused.

        See Also
        --------
        petsc.MatHermitianTranspose

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        if out is None: out = self
        if out.mat == self.mat:
            reuse = MAT_INPLACE_MATRIX
        elif out.mat == NULL:
            reuse = MAT_INITIAL_MATRIX
        else:
            reuse = MAT_REUSE_MATRIX
        CHKERR(MatHermitianTranspose(self.mat, reuse, &out.mat))
        return out

    def realPart(self, Mat out=None) -> Mat:
        """Return the real part of the matrix.

        Collective.

        Parameters
        ----------
        out
            Optional return matrix. If `None`, the operation is performed in-place.
            Otherwise, the operation is performed on ``out``.

        See Also
        --------
        imagPart, conjugate, petsc.MatRealPart

        """
        if out is None:
            out = self
        elif out.mat == NULL:
            CHKERR(MatDuplicate(self.mat, MAT_COPY_VALUES, &out.mat))
        CHKERR(MatRealPart(out.mat))
        return out

    def imagPart(self, Mat out=None) -> Mat:
        """Return the imaginary part of the matrix.

        Collective.

        Parameters
        ----------
        out
            Optional return matrix. If `None`, the operation is performed in-place.
            Otherwise, the operation is performed on ``out``.

        See Also
        --------
        realPart, conjugate, petsc.MatImaginaryPart

        """
        if out is None:
            out = self
        elif out.mat == NULL:
            CHKERR(MatDuplicate(self.mat, MAT_COPY_VALUES, &out.mat))
        CHKERR(MatImaginaryPart(out.mat))
        return out

    def conjugate(self, Mat out=None) -> Mat:
        """Return the conjugate matrix.

        Collective.

        Parameters
        ----------
        out
            Optional return matrix. If `None`, the operation is performed in-place.
            Otherwise, the operation is performed on ``out``.

        See Also
        --------
        realPart, imagPart, petsc.MatConjugate

        """
        if out is None:
            out = self
        elif out.mat == NULL:
            CHKERR(MatDuplicate(self.mat, MAT_COPY_VALUES, &out.mat))
        CHKERR(MatConjugate(out.mat))
        return out

    def permute(self, IS row, IS col) -> Mat:
        """Return the permuted matrix.

        Collective.

        Parameters
        ----------
        row
            Row permutation.
        col
            Column permutation.

        See Also
        --------
        petsc.MatPermute

        """
        cdef Mat mat = Mat()
        CHKERR(MatPermute(self.mat, row.iset, col.iset, &mat.mat))
        return mat

    def equal(self, Mat mat) -> bool:
        """Return the result of matrix comparison.

        Collective.

        See Also
        --------
        petsc.MatEqual

        """
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatEqual(self.mat, mat.mat, &flag))
        return toBool(flag)

    def isTranspose(self, Mat mat=None, tol: float = 0) -> bool:
        """Return the result of matrix comparison with transposition.

        Collective.

        Parameters
        ----------
        mat
            Matrix to compare against. Uses ``self`` if `None`.
        tol
            Tolerance for comparison.

        See Also
        --------
        petsc.MatIsTranspose

        """
        if mat is None: mat = self
        cdef PetscReal rval = asReal(tol)
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatIsTranspose(self.mat, mat.mat, rval, &flag))
        return toBool(flag)

    def isSymmetric(self, tol: float = 0) -> bool:
        """Return the boolean indicating if the matrix is symmetric.

        Collective.

        Parameters
        ----------
        tol
            Tolerance for comparison.

        See Also
        --------
        petsc.MatIsSymmetric

        """
        cdef PetscReal rval = asReal(tol)
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatIsSymmetric(self.mat, rval, &flag))
        return toBool(flag)

    def isSymmetricKnown(self) -> tuple[bool, bool]:
        """Return the 2-tuple indicating if the matrix is known to be symmetric.

        Not collective.

        See Also
        --------
        petsc.MatIsSymmetricKnown

        """
        cdef PetscBool flag1 = PETSC_FALSE
        cdef PetscBool flag2 = PETSC_FALSE
        CHKERR(MatIsSymmetricKnown(self.mat, &flag1, &flag2))
        return (toBool(flag1), toBool(flag2))

    def isHermitian(self, tol: float = 0) -> bool:
        """Return the boolean indicating if the matrix is Hermitian.

        Collective.

        Parameters
        ----------
        tol
            Tolerance for comparison.

        See Also
        --------
        petsc.MatIsHermitian

        """
        cdef PetscReal rval = asReal(tol)
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatIsHermitian(self.mat, rval, &flag))
        return toBool(flag)

    def isHermitianKnown(self) -> tuple[bool, bool]:
        """Return the 2-tuple indicating if the matrix is known to be Hermitian.

        Not collective.

        See Also
        --------
        petsc.MatIsHermitianKnown

        """
        cdef PetscBool flag1 = PETSC_FALSE
        cdef PetscBool flag2 = PETSC_FALSE
        CHKERR(MatIsHermitianKnown(self.mat, &flag1, &flag2))
        return (toBool(flag1), toBool(flag2))

    def isStructurallySymmetric(self) -> bool:
        """Return the boolean indicating if the matrix is structurally symmetric.

        Not collective.

        See Also
        --------
        petsc.MatIsStructurallySymmetric

        """
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatIsStructurallySymmetric(self.mat, &flag))
        return toBool(flag)

    def isLinear(self, n: int = 1) -> bool:
        """Return whether the Mat is a linear operator.

        Collective.

        Parameters
        ----------
        n
            Number of random vectors to be tested.

        See Also
        --------
        petsc.MatIsLinear

        """
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatIsLinear(self.mat, n, &flag))
        return toBool(flag)

    def zeroEntries(self) -> None:
        """Zero the entries of the matrix.

        Collective.

        See Also
        --------
        petsc.MatZeroEntries

        """
        CHKERR(MatZeroEntries(self.mat))

    def getValue(self, row, col) -> Scalar:
        """Return the value in the (row, col) position.

        Not collective.

        See Also
        --------
        petsc.MatGetValues

        """
        cdef PetscInt    ival1 = asInt(row)
        cdef PetscInt    ival2 = asInt(col)
        cdef PetscScalar sval  = 0
        CHKERR(MatGetValues(self.mat, 1, &ival1, 1, &ival2, &sval))
        return toScalar(sval)

    def getValues(self, rows: Sequence[int], cols: Sequence[int], values: ArrayScalar | None = None) -> ArrayScalar:
        """Return the values in the ``zip(rows, cols)`` positions.

        Not collective.

        Parameters
        ----------
        rows
            Row indices.
        cols
            Column indices.
        values
            Optional array where to store the values.

        See Also
        --------
        petsc.MatGetValues

        """
        return matgetvalues(self.mat, rows, cols, values)

    def getValuesCSR(self) -> tuple[ArrayInt, ArrayInt, ArrayScalar]:
        """Return the CSR representation of the local part of the matrix.

        Not collective.

        See Also
        --------
        petsc.MatGetRow

        """
        # row ownership
        cdef PetscInt rstart=0, rend=0, nrows=0
        CHKERR(MatGetOwnershipRange(self.mat, &rstart, &rend))
        nrows = rend - rstart
        # first pass: row pointer array
        cdef PetscInt *AI = NULL
        cdef ndarray ai = oarray_i(empty_i(nrows+1), NULL, &AI)
        cdef PetscInt irow=0, ncols=0
        AI[0] = 0
        for irow from 0 <= irow < nrows:
            CHKERR(MatGetRow(self.mat, irow+rstart, &ncols, NULL, NULL))
            AI[irow+1] = AI[irow] + ncols
            CHKERR(MatRestoreRow(self.mat, irow+rstart, &ncols, NULL, NULL))
        # second pass: column indices and values
        cdef PetscInt *AJ = NULL
        cdef ndarray aj = oarray_i(empty_i(AI[nrows]), NULL, &AJ)
        cdef PetscScalar *AV = NULL
        cdef ndarray av = oarray_s(empty_s(AI[nrows]), NULL, &AV)
        cdef const PetscInt *cols = NULL
        cdef const PetscScalar *vals = NULL
        for irow from 0 <= irow < nrows:
            CHKERR(MatGetRow(self.mat, irow+rstart, &ncols, &cols, &vals))
            CHKERR(PetscMemcpy(AJ+AI[irow], cols, <size_t>ncols*sizeof(PetscInt)))
            CHKERR(PetscMemcpy(AV+AI[irow], vals, <size_t>ncols*sizeof(PetscScalar)))
            CHKERR(MatRestoreRow(self.mat, irow+rstart, &ncols, &cols, &vals))
        #
        return (ai, aj, av)

    def getRow(self, row: int) -> tuple[ArrayInt, ArrayScalar]:
        """Return the column indices and values for the requested row.

        Not collective.

        See Also
        --------
        petsc.MatGetRow

        """
        cdef PetscInt irow = asInt(row)
        cdef PetscInt ncols = 0
        cdef const PetscInt *icols=NULL
        cdef const PetscScalar *svals=NULL
        CHKERR(MatGetRow(self.mat, irow, &ncols, &icols, &svals))
        cdef object cols = array_i(ncols, icols)
        cdef object vals = array_s(ncols, svals)
        CHKERR(MatRestoreRow(self.mat, irow, &ncols, &icols, &svals))
        return (cols, vals)

    def getRowIJ(self, symmetric: bool = False, compressed: bool = False) -> tuple[ArrayInt, ArrayInt]:
        """Return the CSR representation of the local sparsity pattern.

        Collective.

        Parameters
        ----------
        symmetric
            If `True`, return the symmetrized graph.
        compressed
            If `True`, return the compressed graph.

        See Also
        --------
        petsc.MatGetRowIJ

        """
        cdef PetscInt shift=0
        cdef PetscBool symm=symmetric
        cdef PetscBool bcmp=compressed
        cdef PetscInt n=0
        cdef const PetscInt *ia=NULL
        cdef const PetscInt *ja=NULL
        cdef PetscBool done=PETSC_FALSE
        CHKERR(MatGetRowIJ(self.mat, shift, symm, bcmp, &n, &ia, &ja, &done))
        cdef object ai=None, aj=None
        if done != PETSC_FALSE: ai = array_i(n+1, ia)
        if done != PETSC_FALSE: aj = array_i(ia[n], ja)
        CHKERR(MatRestoreRowIJ(self.mat, shift, symm, bcmp, &n, &ia, &ja, &done))
        return (ai, aj)

    def getColumnIJ(self, symmetric: bool = False, compressed: bool = False) -> tuple[ArrayInt, ArrayInt]:
        """Return the CSC representation of the local sparsity pattern.

        Collective.

        Parameters
        ----------
        symmetric
            If `True`, return the symmetrized graph.
        compressed
            If `True`, return the compressed graph.

        See Also
        --------
        petsc.MatGetColumnIJ

        """
        cdef PetscInt shift=0
        cdef PetscBool symm=symmetric, bcmp=compressed
        cdef PetscInt n=0
        cdef const PetscInt *ia=NULL
        cdef const PetscInt *ja=NULL
        cdef PetscBool done=PETSC_FALSE
        CHKERR(MatGetColumnIJ(self.mat, shift, symm, bcmp, &n, &ia, &ja, &done))
        cdef object ai=None, aj=None
        if done != PETSC_FALSE: ai = array_i(n+1, ia)
        if done != PETSC_FALSE: aj = array_i(ia[n], ja)
        CHKERR(MatRestoreColumnIJ(self.mat, shift, symm, bcmp, &n, &ia, &ja, &done))
        return (ai, aj)

    def setValue(
        self,
        row: int,
        col: int,
        value: Scalar,
        addv: InsertModeSpec = None) -> None:
        """Set a value to the ``(row, col)`` entry of the matrix.

        Not collective.

        Parameters
        ----------
        row
            Row index.
        col
            Column index.
        value
            The scalar value.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValues

        """
        cdef PetscInt    ival1 = asInt(row)
        cdef PetscInt    ival2 = asInt(col)
        cdef PetscScalar sval  = asScalar(value)
        cdef PetscInsertMode caddv = insertmode(addv)
        CHKERR(MatSetValues(self.mat, 1, &ival1, 1, &ival2, &sval, caddv))

    def setValues(
        self,
        rows: Sequence[int],
        cols: Sequence[int],
        values: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set values to the rows ⊗ cols entries of the matrix.

        Not collective.

        Parameters
        ----------
        rows
            Row indices.
        cols
            Column indices.
        values
            The scalar values. A sequence of length exactly ``len(rows) * len(cols)``.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValues

        """
        matsetvalues(self.mat, rows, cols, values, addv, 0, 0)

    def setValuesRCV(self, R, C, V, addv=None) -> None:
        """Undocumented."""
        matsetvalues_rcv(self.mat, R, C, V, addv, 0, 0)

    def setValuesIJV(
        self,
        I: Sequence[int],
        J: Sequence[int],
        V: Sequence[Scalar],
        addv: InsertModeSpec = None,
        rowmap: Sequence[int] | None = None) -> None:
        """Set a subset of values stored in CSR format.

        Not collective.

        Parameters
        ----------
        I
            Row pointers.
        J
            Column indices.
        V
            The scalar values.
        addv
            Insertion mode.
        rowmap
            Optional iterable indicating which row to insert.

        See Also
        --------
        petsc.MatSetValues

        """
        matsetvalues_ijv(self.mat, I, J, V, addv, rowmap, 0, 0)

    def setValuesCOO(
        self,
        coo_v: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set values after preallocation with coordinate format.

        Collective.

        Parameters
        ----------
        coo_v
            The matrix values.
        addv
            Insertion mode.

        See Also
        --------
        setPreallocationCOO, petsc.MatSetValuesCOO
        """
        matsetvalues_coo(self.mat, coo_v, addv)

    def setValuesCSR(
        self,
        I: Sequence[int],
        J: Sequence[int],
        V: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set values stored in CSR format.

        Not collective.

        Parameters
        ----------
        I
            Row pointers.
        J
            Column indices.
        V
            The scalar values.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValues

        """
        matsetvalues_csr(self.mat, I, J, V, addv, 0, 0)

    def setValuesBlocked(
        self,
        rows: Sequence[int],
        cols: Sequence[int],
        values: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set values to the rows ⊗ col block entries of the matrix.

        Not collective.

        Parameters
        ----------
        rows
            Block row indices.
        cols
            Block column indices.
        values
            The scalar values. A sequence of length exactly
            ``len(rows) * len(cols) * bs * bs``,
            where ``bs`` is the block size of the matrix.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValuesBlocked

        """
        matsetvalues(self.mat, rows, cols, values, addv, 1, 0)

    def setValuesBlockedRCV(self, R, C, V, addv=None) -> None:
        """Undocumented."""
        matsetvalues_rcv(self.mat, R, C, V, addv, 1, 0)

    def setValuesBlockedIJV(
        self,
        I: Sequence[int],
        J: Sequence[int],
        V: Sequence[Scalar],
        addv: InsertModeSpec = None,
        rowmap: Sequence[int] | None = None) -> None:
        """Set a subset of values stored in block CSR format.

        Not collective.

        Parameters
        ----------
        I
            Block row pointers.
        J
            Block column indices.
        V
            The scalar values.
        addv
            Insertion mode.
        rowmap
            Optional iterable indicating which block row to insert.

        See Also
        --------
        petsc.MatSetValuesBlocked

        """
        matsetvalues_ijv(self.mat, I, J, V, addv, rowmap, 1, 0)

    def setValuesBlockedCSR(
        self,
        I: Sequence[int],
        J: Sequence[int],
        V: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set values stored in block CSR format.

        Not collective.

        Parameters
        ----------
        I
            Block row pointers.
        J
            Block column indices.
        V
            The scalar values.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValuesBlocked

        """
        matsetvalues_csr(self.mat, I, J, V, addv, 1, 0)

    def setLGMap(self, LGMap rmap, LGMap cmap=None) -> None:
        """Set the local-to-global mappings.

        Collective.

        Parameters
        ----------
        rmap
            Row mapping.
        cmap
            Column mapping. If `None`, ``cmap = rmap``.

        See Also
        --------
        getLGMap, petsc.MatSetLocalToGlobalMapping

        """
        if cmap is None: cmap = rmap
        CHKERR(MatSetLocalToGlobalMapping(self.mat, rmap.lgm, cmap.lgm))

    def getLGMap(self) -> tuple[LGMap, LGMap]:
        """Return the local-to-global mappings.

        Not collective.

        See Also
        --------
        setLGMap, petsc.MatGetLocalToGlobalMapping

        """
        cdef LGMap cmap = LGMap()
        cdef LGMap rmap = LGMap()
        CHKERR(MatGetLocalToGlobalMapping(self.mat, &rmap.lgm, &cmap.lgm))
        CHKERR(PetscINCREF(cmap.obj))
        CHKERR(PetscINCREF(rmap.obj))
        return (rmap, cmap)

    def setValueLocal(
        self,
        row: int,
        col: int,
        value: Scalar,
        addv: InsertModeSpec = None) -> None:
        """Set a value to the ``(row, col)`` entry of the matrix in local ordering.

        Not collective.

        Parameters
        ----------
        row
            Local row index.
        col
            Local column index.
        value
            The scalar value.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValuesLocal

        """
        cdef PetscInt    ival1 = asInt(row)
        cdef PetscInt    ival2 = asInt(col)
        cdef PetscScalar sval  = asScalar(value)
        cdef PetscInsertMode caddv = insertmode(addv)
        CHKERR(MatSetValuesLocal(
                self.mat, 1, &ival1, 1, &ival2, &sval, caddv))

    def setValuesLocal(
        self,
        rows: Sequence[int],
        cols: Sequence[int],
        values: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set values to the rows ⊗ col entries of the matrix in local ordering.

        Not collective.

        Parameters
        ----------
        rows
            Local row indices.
        cols
            Local column indices.
        values
            The scalar values. A sequence of length exactly ``len(rows) * len(cols)``.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValuesLocal

        """
        matsetvalues(self.mat, rows, cols, values, addv, 0, 1)

    def setValuesLocalRCV(self, R, C, V, addv=None) -> None:
        """Undocumented."""
        matsetvalues_rcv(self.mat, R, C, V, addv, 0, 1)

    def setValuesLocalIJV(
        self,
        I: Sequence[int],
        J: Sequence[int],
        V: Sequence[Scalar],
        addv: InsertModeSpec = None,
        rowmap: Sequence[int] | None = None) -> None:
        """Set a subset of values stored in CSR format.

        Not collective.

        Parameters
        ----------
        I
            Row pointers.
        J
            Local column indices.
        V
            The scalar values.
        addv
            Insertion mode.
        rowmap
            Optional iterable indicating which row to insert.

        See Also
        --------
        petsc.MatSetValuesLocal

        """
        matsetvalues_ijv(self.mat, I, J, V, addv, rowmap, 0, 1)

    def setValuesLocalCSR(
        self,
        I: Sequence[int],
        J: Sequence[int],
        V: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set values stored in CSR format.

        Not collective.

        Parameters
        ----------
        I
            Row pointers.
        J
            Local column indices.
        V
            The scalar values.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValuesLocal

        """
        matsetvalues_csr(self.mat, I, J, V, addv, 0, 1)

    def setValuesBlockedLocal(
        self,
        rows: Sequence[int],
        cols: Sequence[int],
        values: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set values to the rows ⊗ col block entries of the matrix in local ordering.

        Not collective.

        Parameters
        ----------
        rows
            Local block row indices.
        cols
            Local block column indices.
        values
            The scalar values. A sequence of length exactly
            ``len(rows) * len(cols) * bs * bs``,
            where ``bs`` is the block size of the matrix.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValuesBlockedLocal

        """
        matsetvalues(self.mat, rows, cols, values, addv, 1, 1)

    def setValuesBlockedLocalRCV(self, R, C, V, addv=None) -> None:
        """Undocumented."""
        matsetvalues_rcv(self.mat, R, C, V, addv, 1, 1)

    def setValuesBlockedLocalIJV(
        self,
        I: Sequence[int],
        J: Sequence[int],
        V: Sequence[Scalar],
        addv: InsertModeSpec = None,
        rowmap: Sequence[int] | None = None) -> None:
        """Set a subset of values stored in block CSR format.

        Not collective.

        Parameters
        ----------
        I
            Block row pointers.
        J
            Local block column indices.
        V
            The scalar values.
        addv
            Insertion mode.
        rowmap
            Optional iterable indicating which block row to insert.

        See Also
        --------
        petsc.MatSetValuesBlockedLocal

        """
        matsetvalues_ijv(self.mat, I, J, V, addv, rowmap, 1, 1)

    def setValuesBlockedLocalCSR(
        self,
        I: Sequence[int],
        J: Sequence[int],
        V: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set values stored in block CSR format.

        Not collective.

        Parameters
        ----------
        I
            Block row pointers.
        J
            Local block column indices.
        V
            The scalar values.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValuesBlockedLocal

        """
        matsetvalues_csr(self.mat, I, J, V, addv, 1, 1)

    #

    Stencil = MatStencil

    def setStencil(self, dims: DimsSpec, starts: DimsSpec | None = None, dof: int = 1) -> None:
        """Set matrix stencil.

        Not collective.

        See Also
        --------
        petsc.MatSetStencil

        """
        cdef PetscInt ndim, ndof
        cdef PetscInt cdims[3], cstarts[3]
        cdims[0] = cdims[1] = cdims[2] = 1
        cstarts[0] = cstarts[1] = cstarts[2] = 0
        ndim = asDims(dims, &cdims[0], &cdims[1], &cdims[2])
        ndof = asInt(dof)
        if starts is not None:
            asDims(starts, &cstarts[0], &cstarts[1], &cstarts[2])
        CHKERR(MatSetStencil(self.mat, ndim, cdims, cstarts, ndof))

    def setValueStencil(
        self,
        MatStencil row: Stencil,
        MatStencil col: Stencil,
        value: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set a value to row and col stencil.

        Not collective.

        Parameters
        ----------
        row
            Row stencil.
        col
            Column stencil.
        value
            The scalar values.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValuesStencil

        """
        cdef MatStencil r = row, c = col
        cdef PetscInsertMode im = insertmode(addv)
        matsetvaluestencil(self.mat, r, c, value, im, 0)

    def setValueStagStencil(self, row, col, value, addv=None) -> None:
        """Not implemented."""
        raise NotImplementedError

    def setValueBlockedStencil(
        self,
        row: Stencil,
        col: Stencil,
        value: Sequence[Scalar],
        addv: InsertModeSpec = None) -> None:
        """Set a block of values to row and col stencil.

        Not collective.

        Parameters
        ----------
        row
            Row stencil.
        col
            Column stencil.
        value
            The scalar values.
        addv
            Insertion mode.

        See Also
        --------
        petsc.MatSetValuesBlockedStencil

        """
        cdef MatStencil r = row, c = col
        cdef PetscInsertMode im = insertmode(addv)
        matsetvaluestencil(self.mat, r, c, value, im, 1)

    def setValueBlockedStagStencil(self, row, col, value, addv=None) -> None:
        """Not implemented."""
        raise NotImplementedError

    def zeroRows(self, rows: IS | Sequence[int], diag: Scalar = 1.0, Vec x=None, Vec b=None) -> None:
        """Zero selected rows of the matrix.

        Collective.

        Parameters
        ----------
        rows
            Row indices to be zeroed.
        diag
            Scalar value to be inserted into the diagonal.
        x
            Optional solution vector to be modified for zeroed rows.
        b
            Optional right-hand side vector to be modified.
            It will be adjusted with provided solution entries.

        See Also
        --------
        zeroRowsLocal, petsc.MatZeroRows, petsc.MatZeroRowsIS

        """
        cdef PetscInt ni=0, *i=NULL
        cdef PetscScalar sval = asScalar(diag)
        cdef PetscVec xvec=NULL, bvec=NULL
        if x is not None: xvec = x.vec
        if b is not None: bvec = b.vec
        if isinstance(rows, IS):
            CHKERR(MatZeroRowsIS(self.mat, (<IS>rows).iset, sval, xvec, bvec))
        else:
            rows = iarray_i(rows, &ni, &i)
            CHKERR(MatZeroRows(self.mat, ni, i, sval, xvec, bvec))

    def zeroRowsLocal(self, rows: IS | Sequence[int], diag: Scalar = 1.0, Vec x=None, Vec b=None) -> None:
        """Zero selected rows of the matrix in local ordering.

        Collective.

        Parameters
        ----------
        rows
            Local row indices to be zeroed.
        diag
            Scalar value to be inserted into the diagonal.
        x
            Optional solution vector to be modified for zeroed rows.
        b
            Optional right-hand side vector to be modified.
            It will be adjusted with provided solution entries.

        See Also
        --------
        zeroRows, petsc.MatZeroRowsLocal, petsc.MatZeroRowsLocalIS

        """
        cdef PetscInt ni=0, *i=NULL
        cdef PetscScalar sval = asScalar(diag)
        cdef PetscVec xvec=NULL, bvec=NULL
        if x is not None: xvec = x.vec
        if b is not None: bvec = b.vec
        if isinstance(rows, IS):
            CHKERR(MatZeroRowsLocalIS(self.mat, (<IS>rows).iset, sval, xvec, bvec))
        else:
            rows = iarray_i(rows, &ni, &i)
            CHKERR(MatZeroRowsLocal(self.mat, ni, i, sval, xvec, bvec))

    def zeroRowsColumns(self, rows: IS | Sequence[int], diag: Scalar = 1.0, Vec x=None, Vec b=None) -> None:
        """Zero selected rows and columns of the matrix.

        Collective.

        Parameters
        ----------
        rows
            Row/column indices to be zeroed.
        diag
            Scalar value to be inserted into the diagonal.
        x
            Optional solution vector to be modified for zeroed rows.
        b
            Optional right-hand side vector to be modified.
            It will be adjusted with provided solution entries.

        See Also
        --------
        zeroRowsColumnsLocal, zeroRows, petsc.MatZeroRowsColumns
        petsc.MatZeroRowsColumnsIS

        """
        cdef PetscInt ni=0, *i=NULL
        cdef PetscScalar sval = asScalar(diag)
        cdef PetscVec xvec=NULL, bvec=NULL
        if x is not None: xvec = x.vec
        if b is not None: bvec = b.vec
        if isinstance(rows, IS):
            CHKERR(MatZeroRowsColumnsIS(self.mat, (<IS>rows).iset, sval, xvec, bvec))
        else:
            rows = iarray_i(rows, &ni, &i)
            CHKERR(MatZeroRowsColumns(self.mat, ni, i, sval, xvec, bvec))

    def zeroRowsColumnsLocal(self, rows: IS | Sequence[int], diag: Scalar = 1.0, Vec x=None, Vec b=None) -> None:
        """Zero selected rows and columns of the matrix in local ordering.

        Collective.

        Parameters
        ----------
        rows
            Local row/column indices to be zeroed.
        diag
            Scalar value to be inserted into the diagonal.
        x
            Optional solution vector to be modified for zeroed rows.
        b
            Optional right-hand side vector to be modified.
            It will be adjusted with provided solution entries.

        See Also
        --------
        zeroRowsLocal, zeroRowsColumns, petsc.MatZeroRowsColumnsLocal
        petsc.MatZeroRowsColumnsLocalIS

        """
        cdef PetscInt ni=0, *i=NULL
        cdef PetscScalar sval = asScalar(diag)
        cdef PetscVec xvec=NULL, bvec=NULL
        if x is not None: xvec = x.vec
        if b is not None: bvec = b.vec
        if isinstance(rows, IS):
            CHKERR(MatZeroRowsColumnsLocalIS(self.mat, (<IS>rows).iset, sval, xvec, bvec))
        else:
            rows = iarray_i(rows, &ni, &i)
            CHKERR(MatZeroRowsColumnsLocal(self.mat, ni, i, sval, xvec, bvec))

    def zeroRowsColumnsStencil(self, rows: Sequence[Stencil], diag: Scalar = 1.0, Vec x=None, Vec b=None) -> None:
        """Zero selected rows and columns of the matrix.

        Collective.

        Parameters
        ----------
        rows
            Iterable of stencil rows and columns.
        diag
            Scalar value to be inserted into the diagonal.
        x
            Optional solution vector to be modified for zeroed rows.
        b
            Optional right-hand side vector to be modified.
            It will be adjusted with provided solution entries.

        See Also
        --------
        zeroRowsLocal, zeroRowsColumns, petsc.MatZeroRowsColumnsStencil

        """
        cdef PetscScalar sval = asScalar(diag)
        cdef PetscInt nrows = asInt(len(rows))
        cdef PetscMatStencil *crows = NULL
        CHKERR(PetscMalloc(<size_t>(nrows+1)*sizeof(PetscMatStencil), &crows))
        for i in range(nrows):
            crows[i] = (<MatStencil?>rows[i]).stencil
        cdef PetscVec xvec = NULL, bvec = NULL
        if x is not None: xvec = x.vec
        if b is not None: bvec = b.vec
        CHKERR(MatZeroRowsColumnsStencil(self.mat, nrows, crows, sval, xvec, bvec))
        CHKERR(PetscFree(crows))

    def storeValues(self) -> None:
        """Stash a copy of the matrix values.

        Collective.

        See Also
        --------
        retrieveValues, petsc.MatStoreValues

        """
        CHKERR(MatStoreValues(self.mat))

    def retrieveValues(self) -> None:
        """Retrieve a copy of the matrix values previously stored with `storeValues`.

        Collective.

        See Also
        --------
        storeValues, petsc.MatRetrieveValues

        """
        CHKERR(MatRetrieveValues(self.mat))

    def assemblyBegin(self, assembly: MatAssemblySpec = None) -> None:
        """Begin an assembling stage of the matrix.

        Collective.

        Parameters
        ----------
        assembly
            The assembly type.

        See Also
        --------
        assemblyEnd, assemble, petsc.MatAssemblyBegin

        """
        cdef PetscMatAssemblyType flag = assemblytype(assembly)
        CHKERR(MatAssemblyBegin(self.mat, flag))

    def assemblyEnd(self, assembly: MatAssemblySpec = None) -> None:
        """Complete an assembling stage of the matrix initiated with `assemblyBegin`.

        Collective.

        Parameters
        ----------
        assembly
            The assembly type.

        See Also
        --------
        assemblyBegin, assemble, petsc.MatAssemblyEnd

        """
        cdef PetscMatAssemblyType flag = assemblytype(assembly)
        CHKERR(MatAssemblyEnd(self.mat, flag))

    def assemble(self, assembly: MatAssemblySpec = None) -> None:
        """Assemble the matrix.

        Collective.

        Parameters
        ----------
        assembly
            The assembly type.

        See Also
        --------
        assemblyBegin, assemblyEnd

        """
        cdef PetscMatAssemblyType flag = assemblytype(assembly)
        CHKERR(MatAssemblyBegin(self.mat, flag))
        CHKERR(MatAssemblyEnd(self.mat, flag))

    def isAssembled(self) -> bool:
        """The boolean flag indicating if the matrix is assembled.

        Not collective.

        See Also
        --------
        assemble, petsc.MatAssembled

        """
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatAssembled(self.mat, &flag))
        return toBool(flag)

    def findZeroRows(self) -> IS:
        """Return the index set of empty rows.

        Collective.

        See Also
        --------
        petsc.MatFindZeroRows

        """
        cdef IS zerorows = IS()
        CHKERR(MatFindZeroRows(self.mat, &zerorows.iset))
        return zerorows

    def createVecs(
        self,
        side: Literal['r', 'R', 'right', 'Right', 'RIGHT', 'l', 'L', 'left', 'Left', 'LEFT'] | None = None) -> Vec | tuple[Vec, Vec]:
        """Return vectors that can be used in matrix vector products.

        Collective.

        Parameters
        ----------
        side
            If `None` returns a 2-tuple of vectors ``(right, left)``.
            Otherwise it just returns a left or right vector.

        Notes
        -----
        ``right`` is a vector that the matrix can be multiplied against.
        ``left`` is a vector that the matrix-vector product can be stored in.

        See Also
        --------
        createVecLeft, createVecRight, petsc.MatCreateVecs

        """
        cdef Vec vecr, vecl
        if side is None:
            vecr = Vec(); vecl = Vec()
            CHKERR(MatCreateVecs(self.mat, &vecr.vec, &vecl.vec))
            return (vecr, vecl)
        elif side in ('r', 'R', 'right', 'Right', 'RIGHT'):
            vecr = Vec()
            CHKERR(MatCreateVecs(self.mat, &vecr.vec, NULL))
            return vecr
        elif side in ('l', 'L', 'left',  'Left', 'LEFT'):
            vecl = Vec()
            CHKERR(MatCreateVecs(self.mat, NULL, &vecl.vec))
            return vecl
        else:
            raise ValueError("side '%r' not understood" % side)

    def createVecRight(self) -> Vec:
        """Return a right vector, a vector that the matrix can be multiplied against.

        Collective.

        See Also
        --------
        createVecs, createVecLeft, petsc.MatCreateVecs

        """
        cdef Vec vecr = Vec()
        CHKERR(MatCreateVecs(self.mat, &vecr.vec, NULL))
        return vecr

    def createVecLeft(self) -> Vec:
        """Return a left vector, a vector that the matrix vector product can be stored in.

        Collective.

        See Also
        --------
        createVecs, createVecRight, petsc.MatCreateVecs

        """
        cdef Vec vecl = Vec()
        CHKERR(MatCreateVecs(self.mat, NULL, &vecl.vec))
        return vecl

    #

    def getColumnVector(self, column: int, Vec result=None) -> Vec:
        """Return the columnᵗʰ column vector of the matrix.

        Collective.

        Parameters
        ----------
        column
            Column index.
        result
            Optional vector to store the result.

        See Also
        --------
        petsc.MatGetColumnVector

        """
        cdef PetscInt ival = asInt(column)
        if result is None:
            result = Vec()
        if result.vec == NULL:
            CHKERR(MatCreateVecs(self.mat, NULL, &result.vec))
        CHKERR(MatGetColumnVector(self.mat, result.vec, ival))
        return result

    def getRedundantMatrix(self, nsubcomm: int, subcomm: Comm | None = None, Mat out=None) -> Mat:
        """Return redundant matrices on subcommunicators.

        Collective.

        Parameters
        ----------
        nsubcomm
            The number of subcommunicators.
        subcomm
            Communicator split or `None` for the null communicator.
        out
            Optional resultant matrix.
            When `None`, a new matrix is created, and ``MAT_INITIAL_MATRIX`` is used.
            When not `None`, the matrix is reused with ``MAT_REUSE_MATRIX``.

        See Also
        --------
        petsc.MatCreateRedundantMatrix

        """
        cdef PetscInt _nsubcomm   = asInt(nsubcomm)
        cdef MPI_Comm _subcomm    = MPI_COMM_NULL
        if subcomm:   _subcomm    = def_Comm(subcomm, PETSC_COMM_DEFAULT)
        cdef PetscMatReuse reuse  = MAT_INITIAL_MATRIX
        if out is None: out       = Mat()
        if out.mat != NULL: reuse = MAT_REUSE_MATRIX
        CHKERR(MatCreateRedundantMatrix(self.mat, _nsubcomm, _subcomm, reuse, &out.mat))
        return out

    def getDiagonal(self, Vec result=None) -> Vec:
        """Return the diagonal of the matrix.

        Collective.

        Parameters
        ----------
        result
            Optional vector to store the result.

        See Also
        --------
        setDiagonal, petsc.MatGetDiagonal

        """
        if result is None:
            result = Vec()
        if result.vec == NULL:
            CHKERR(MatCreateVecs(self.mat, NULL, &result.vec))
        CHKERR(MatGetDiagonal(self.mat, result.vec))
        return result

    def getRowSum(self, Vec result=None) -> Vec:
        """Return the row-sum vector.

        Collective.

        Parameters
        ----------
        result
            Optional vector to store the result.

        See Also
        --------
        petsc.MatGetRowSum

        """
        if result is None:
            result = Vec()
        if result.vec == NULL:
            CHKERR(MatCreateVecs(self.mat, NULL, &result.vec))
        CHKERR(MatGetRowSum(self.mat, result.vec))
        return result

    def setDiagonal(self, Vec diag, addv: InsertModeSpec = None) -> None:
        """Set the diagonal values of the matrix.

        Collective.

        Parameters
        ----------
        diag
            Vector storing diagonal values.
        addv
            Insertion mode.

        See Also
        --------
        getDiagonal, petsc.MatDiagonalSet

        """
        cdef PetscInsertMode caddv = insertmode(addv)
        CHKERR(MatDiagonalSet(self.mat, diag.vec, caddv))

    def diagonalScale(self, Vec L=None, Vec R=None) -> None:
        """Perform left and/or right diagonal scaling of the matrix.

        Collective.

        Parameters
        ----------
        L
            Optional left scaling vector.
        R
            Optional right scaling vector.

        See Also
        --------
        petsc.MatDiagonalScale

        """
        cdef PetscVec vecl=NULL, vecr=NULL
        if L is not None: vecl = L.vec
        if R is not None: vecr = R.vec
        CHKERR(MatDiagonalScale(self.mat, vecl, vecr))

    def invertBlockDiagonal(self) -> ArrayScalar:
        """Return the inverse of the block-diagonal entries.

        Collective.

        See Also
        --------
        petsc.MatInvertBlockDiagonal

        """
        cdef PetscInt bs = 0, m = 0
        cdef const PetscScalar *cibdiag = NULL
        CHKERR(MatGetBlockSize(self.mat, &bs))
        CHKERR(MatGetLocalSize(self.mat, &m, NULL))
        CHKERR(MatInvertBlockDiagonal(self.mat, &cibdiag))
        cdef ndarray ibdiag = array_s(m*bs, cibdiag)
        ibdiag.shape = (toInt(m//bs), toInt(bs), toInt(bs))
        return ibdiag.transpose(0, 2, 1)

    # null space

    def setNullSpace(self, NullSpace nsp) -> None:
        """Set the nullspace.

        Collective.

        See Also
        --------
        getNullSpace, petsc.MatSetNullSpace

        """
        CHKERR(MatSetNullSpace(self.mat, nsp.nsp))

    def getNullSpace(self) -> NullSpace:
        """Return the nullspace.

        Not collective.

        See Also
        --------
        setNullSpace, petsc.MatGetNullSpace

        """
        cdef NullSpace nsp = NullSpace()
        CHKERR(MatGetNullSpace(self.mat, &nsp.nsp))
        CHKERR(PetscINCREF(nsp.obj))
        return nsp

    def setTransposeNullSpace(self, NullSpace nsp) -> None:
        """Set the transpose nullspace.

        Collective.

        See Also
        --------
        setNullSpace, getTransposeNullSpace, petsc.MatSetTransposeNullSpace

        """
        CHKERR(MatSetTransposeNullSpace(self.mat, nsp.nsp))

    def getTransposeNullSpace(self) -> NullSpace:
        """Return the transpose nullspace.

        Not collective.

        See Also
        --------
        getNullSpace, setTransposeNullSpace, petsc.MatGetTransposeNullSpace

        """
        cdef NullSpace nsp = NullSpace()
        CHKERR(MatGetTransposeNullSpace(self.mat, &nsp.nsp))
        CHKERR(PetscINCREF(nsp.obj))
        return nsp

    def setNearNullSpace(self, NullSpace nsp) -> None:
        """Set the near-nullspace.

        Collective.

        See Also
        --------
        setNullSpace, getNearNullSpace, petsc.MatSetNearNullSpace

        """
        CHKERR(MatSetNearNullSpace(self.mat, nsp.nsp))

    def getNearNullSpace(self) -> NullSpace:
        """Return the near-nullspace.

        Not collective.

        See Also
        --------
        getNullSpace, setNearNullSpace, petsc.MatSetNearNullSpace

        """
        cdef NullSpace nsp = NullSpace()
        CHKERR(MatGetNearNullSpace(self.mat, &nsp.nsp))
        CHKERR(PetscINCREF(nsp.obj))
        return nsp

    # matrix-vector product

    def mult(self, Vec x, Vec y) -> None:
        """Perform the matrix vector product y = A @ x.

        Collective.

        Parameters
        ----------
        x
            The input vector.
        y
            The output vector.

        See Also
        --------
        petsc.MatMult

        """
        CHKERR(MatMult(self.mat, x.vec, y.vec))

    def multAdd(self, Vec x, Vec v, Vec y) -> None:
        """Perform the matrix vector product with addition y = A @ x + v.

        Collective.

        Parameters
        ----------
        x
            The input vector for the matrix-vector product.
        v
            The input vector to be added to.
        y
            The output vector.

        See Also
        --------
        petsc.MatMultAdd

        """
        CHKERR(MatMultAdd(self.mat, x.vec, v.vec, y.vec))

    def multTranspose(self, Vec x, Vec y) -> None:
        """Perform the transposed matrix vector product y = A^T @ x.

        Collective.

        Parameters
        ----------
        x
            The input vector.
        y
            The output vector.

        See Also
        --------
        petsc.MatMultTranspose

        """
        CHKERR(MatMultTranspose(self.mat, x.vec, y.vec))

    def multTransposeAdd(self, Vec x, Vec v, Vec y) -> None:
        """Perform the transposed matrix vector product with addition y = A^T @ x + v.

        Collective.

        Parameters
        ----------
        x
            The input vector for the transposed matrix-vector product.
        v
            The input vector to be added to.
        y
            The output vector.

        See Also
        --------
        petsc.MatMultTransposeAdd

        """
        CHKERR(MatMultTransposeAdd(self.mat, x.vec, v.vec, y.vec))

    def multHermitian(self, Vec x, Vec y) -> None:
        """Perform the Hermitian matrix vector product y = A^H @ x.

        Collective.

        Parameters
        ----------
        x
            The input vector for the Hermitian matrix-vector product.
        y
            The output vector.

        See Also
        --------
        petsc.MatMultHermitianTranspose

        """
        CHKERR(MatMultHermitian(self.mat, x.vec, y.vec))

    def multHermitianAdd(self, Vec x, Vec v, Vec y) -> None:
        """Perform the Hermitian matrix vector product with addition y = A^H @ x + v.

        Collective.

        Parameters
        ----------
        x
            The input vector for the Hermitian matrix-vector product.
        v
            The input vector to be added to.
        y
            The output vector.

        See Also
        --------
        petsc.MatMultHermitianTransposeAdd

        """
        CHKERR(MatMultHermitianAdd(self.mat, x.vec, v.vec, y.vec))

    # SOR

    def SOR(
        self,
        Vec b,
        Vec x,
        omega: float = 1.0,
        sortype: SORType | None = None,
        shift: float = 0.0,
        its: int = 1,
        lits: int = 1) -> None:
        """Compute relaxation (SOR, Gauss-Seidel) sweeps.

        Neighborwise collective.

        See Also
        --------
        petsc.MatSOR

        """
        cdef PetscReal comega = asReal(omega)
        cdef PetscMatSORType csortype = SOR_LOCAL_SYMMETRIC_SWEEP
        if sortype is not None:
            csortype = <PetscMatSORType> asInt(sortype)
        cdef PetscReal cshift = asReal(shift)
        cdef PetscInt cits = asInt(its)
        cdef PetscInt clits = asInt(lits)
        CHKERR(MatSOR(self.mat, b.vec, comega, csortype, cshift, cits, clits, x.vec))

    #

    def getDiagonalBlock(self) -> Mat:
        """Return the part of the matrix associated with the on-process coupling.

        Not collective.

        See Also
        --------
        petsc.MatGetDiagonalBlock

        """
        cdef Mat submat = Mat()
        CHKERR(MatGetDiagonalBlock(self.mat, &submat.mat))
        CHKERR(PetscINCREF(submat.obj))
        return submat

    def getMultPetscSF(self) -> SF:
        """Return the `SF` used to communicate off-process entries in `mult`.

        Not collective.

        Returns the `SF` that gathers the off-process vector entries coupled to the
        local rows for parallel matrix types such as `Type.MPIAIJ`, `Type.MPIBAIJ`,
        `Type.MPISBAIJ`, `Type.MPIDENSE`, and `Type.MPISELL`. For `Type.MPIAIJ`,
        `Type.MPIBAIJ`, `Type.MPIDENSE`, and `Type.MPISELL` this is the `SF` used
        during `mult`; for `Type.MPISBAIJ` it is instead the off-process column
        gather used by operations such as `Mat.diagonalScale`, since `mult` on that
        type uses a separate, augmented scatter context. The `SF` is owned by the
        matrix and is only valid while the matrix is assembled. For `Type.MPIDENSE`
        the `SF` is built lazily on the first `mult`, so it may be `None` on an
        assembled matrix that has not yet been multiplied.

        See Also
        --------
        petsc.MatGetMultPetscSF

        """
        cdef SF sf = SF()
        CHKERR(MatGetMultPetscSF(self.mat, &sf.sf))
        CHKERR(PetscINCREF(sf.obj))
        return sf

    def increaseOverlap(self, IS iset, overlap: int = 1) -> None:
        """Increase the overlap of a index set.

        Collective.

        See Also
        --------
        petsc.MatIncreaseOverlap

        """
        cdef PetscInt ival = asInt(overlap)
        CHKERR(MatIncreaseOverlap(self.mat, 1, &iset.iset, ival))

    def createSubMatrix(self, IS isrow, IS iscol=None, Mat submat=None) -> Mat:
        """Return a submatrix.

        Collective.

        Parameters
        ----------
        isrow
            Row index set.
        iscol
            Column index set. If `None`, ``iscol = isrow``.
        submat
            Optional resultant matrix.
            When `None`, a new matrix is created, and ``MAT_INITIAL_MATRIX`` is used.
            When not `None`, the matrix is reused with ``MAT_REUSE_MATRIX``.

        See Also
        --------
        petsc.MatCreateSubMatrix

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        cdef PetscIS ciscol = NULL
        if iscol is not None: ciscol = iscol.iset
        if submat is None: submat = Mat()
        if submat.mat != NULL: reuse = MAT_REUSE_MATRIX
        CHKERR(MatCreateSubMatrix(self.mat, isrow.iset, ciscol,
                                  reuse, &submat.mat))
        return submat

    def createSubMatrices(
        self,
        isrows: IS | Sequence[IS],
        iscols: IS | Sequence[IS] | None = None,
        submats: Mat | Sequence[Mat] | None = None) -> Sequence[Mat]:
        """Return several sequential submatrices.

        Collective.

        Parameters
        ----------
        isrows
            Row index sets.
        iscols
            Column index sets. If `None`, ``iscols = isrows``.
        submats
            Optional resultant matrices.
            When `None`, new matrices are created, and ``MAT_INITIAL_MATRIX`` is used.
            When not `None`, the matrices are reused with ``MAT_REUSE_MATRIX``.

        See Also
        --------
        petsc.MatCreateSubMatrices

        """
        if iscols is None: iscols = isrows
        isrows = [isrows] if isinstance(isrows, IS) else list(isrows)
        iscols = [iscols] if isinstance(iscols, IS) else list(iscols)
        if len(isrows) != len(iscols):
            raise ValueError("row and column index set arrays must have equal length")
        cdef Py_ssize_t i, n = len(isrows)
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        cdef PetscIS  *cisrows = NULL
        cdef PetscIS  *ciscols = NULL
        cdef PetscMat *cmats   = NULL
        cdef Mat mat
        cdef object unused1 = oarray_p(empty_p(<PetscInt>n), NULL, <void**>&cisrows)
        for i from 0 <= i < n: cisrows[i] = (<IS?>isrows[i]).iset
        cdef object unused2 = oarray_p(empty_p(<PetscInt>n), NULL, <void**>&ciscols)
        for i from 0 <= i < n: ciscols[i] = (<IS?>iscols[i]).iset
        if submats is not None:
            reuse = MAT_REUSE_MATRIX
            submats = [submats] if isinstance(submats, Mat) else list(submats)
            if len(submats) != len(isrows):
                raise ValueError("number of submatrices must match number of index set pairs")
            CHKERR(PetscMalloc(<size_t>(n+1)*sizeof(PetscMat), &cmats))
            for i from 0 <= i < n: cmats[i] = (<Mat?>submats[i]).mat
        CHKERR(MatCreateSubMatrices(self.mat, <PetscInt>n, cisrows, ciscols, reuse, &cmats))
        for i from 0 <= i < n: CHKERR(PetscINCREF(<PetscObject*>&cmats[i]))
        if reuse == MAT_INITIAL_MATRIX:
            submats = [None] * n
            for i from 0 <= i < n:
                submats[i] = mat = Mat()
                mat.mat = cmats[i]
        CHKERR(MatDestroyMatrices(<PetscInt>n, &cmats))
        return submats

    #

    def createSchurComplement(self, Mat A00, Mat Ap00, Mat A01, Mat A10, Mat A11=None) -> Self:
        r"""Create a `Type.SCHURCOMPLEMENT` matrix.

        Collective.

        The original matrix has the block form

        .. math::

           A = \begin{pmatrix}
               A_{00} & A_{01} \\
               A_{10} & A_{11}
               \end{pmatrix}.

        Its Schur complement with respect to :math:`A_{00}` is

        .. math::

           S = A_{11} - A_{10} A_{00}^{-1} A_{01}.

        The returned matrix applies this formula without explicitly forming
        :math:`S`. A `KSP` solve with ``A00`` and preconditioning matrix
        ``Ap00`` approximates the action of :math:`A_{00}^{-1}`.

        Parameters
        ----------
        A00
            The upper-left block of :math:`A`.
        Ap00
            Used to construct the preconditioner in ``ksp(A00, Ap00)`` to
            approximate the action of :math:`A_{00}^{-1}`.
        A01
            The upper-right block of :math:`A`.
        A10
            The lower-left block of :math:`A`.
        A11
            The optional lower-right block of :math:`A`, zero if `None`.

        See Also
        --------
        petsc.MatCreateSchurComplement

        """
        cdef PetscMat newmat = NULL, A11_mat = NULL
        if A11 is not None:
            A11_mat = A11.mat
        CHKERR(MatCreateSchurComplement(A00.mat, Ap00.mat, A01.mat, A10.mat, A11_mat, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    #

    def getSchurComplementSubMatrices(self) -> tuple[Mat, Mat, Mat, Mat, Mat]:
        """Return Schur complement sub-matrices.

        Collective.

        See Also
        --------
        petsc.MatSchurComplementGetSubMatrices

        """
        cdef Mat A00 = Mat(), Ap00 = Mat(), A01 = Mat(), A10 = Mat(), A11 = Mat()
        CHKERR(MatSchurComplementGetSubMatrices(self.mat, &A00.mat, &Ap00.mat, &A01.mat, &A10.mat, &A11.mat))
        CHKERR(PetscINCREF(A00.obj))
        CHKERR(PetscINCREF(Ap00.obj))
        CHKERR(PetscINCREF(A01.obj))
        CHKERR(PetscINCREF(A10.obj))
        CHKERR(PetscINCREF(A11.obj))
        return A00, Ap00, A01, A10, A11

    #

    def getLocalSubMatrix(self, IS isrow, IS iscol, Mat submat=None) -> Mat:
        """Return a reference to a submatrix specified in local numbering.

        Collective.

        Parameters
        ----------
        isrow
            Row index set.
        iscol
            Column index set.
        submat
            Optional resultant matrix.
            When `None`, a new matrix is created.
            When not `None`, the matrix is first destroyed and then recreated.

        See Also
        --------
        restoreLocalSubMatrix, petsc.MatGetLocalSubMatrix

        """
        if submat is None: submat = Mat()
        else: CHKERR(MatDestroy(&submat.mat))
        CHKERR(MatGetLocalSubMatrix(self.mat, isrow.iset, iscol.iset, &submat.mat))
        return submat

    def restoreLocalSubMatrix(self, IS isrow, IS iscol, Mat submat) -> None:
        """Restore a reference to a submatrix obtained with `getLocalSubMatrix`.

        Collective.

        Parameters
        ----------
        isrow
            Row index set.
        iscol
            Column index set.
        submat
            The submatrix.

        See Also
        --------
        getLocalSubMatrix, petsc.MatRestoreLocalSubMatrix

        """
        CHKERR(MatRestoreLocalSubMatrix(self.mat, isrow.iset, iscol.iset, &submat.mat))

    #

    def norm(
        self,
        norm_type: NormTypeSpec = None) -> float | tuple[float, float]:
        """Compute the requested matrix norm.

        Collective.

        A 2-tuple is returned if `NormType.NORM_1_AND_2` is specified.

        See Also
        --------
        petsc.MatNorm, petsc.NormType

        """
        cdef PetscNormType norm_1_2 = PETSC_NORM_1_AND_2
        cdef PetscNormType ntype = PETSC_NORM_FROBENIUS
        if norm_type is not None: ntype = norm_type
        cdef PetscReal rval[2]
        CHKERR(MatNorm(self.mat, ntype, rval))
        if ntype != norm_1_2: return toReal(rval[0])
        else: return (toReal(rval[0]), toReal(rval[1]))

    def normApproximate(self, norm_type: NormTypeSpec = None, max_it: int = DECIDE) -> float:
        """Approximate the matrix norm.

        Collective.

        Parameters
        ----------
        norm_type
            The type of norm, defaults to `NormType.NORM_2`
        max_it
            Maximum number of iterations used to approximate the norm.

        Returns
        -------
        float
            The estimated matrix norm.

        See Also
        --------
        Mat.norm, petsc.MatNormApproximate

        """
        cdef PetscInt _max_it = asInt(max_it)
        cdef PetscNormType ntype = PETSC_NORM_2
        if norm_type is not None: ntype = norm_type
        if ntype == PETSC_NORM_1_AND_2 or ntype == PETSC_NORM_FROBENIUS:
            raise ValueError("NORM_1_AND_2 and NORM_FROBENIUS are not supported")
        cdef PetscReal nrm = 0.0
        CHKERR(MatNormApproximate(self.mat, ntype, _max_it, &nrm))
        return toReal(nrm)

    def scale(self, alpha: Scalar) -> None:
        """Scale the matrix.

        Collective.

        See Also
        --------
        petsc.MatScale

        """
        cdef PetscScalar sval = asScalar(alpha)
        CHKERR(MatScale(self.mat, sval))

    def shift(self, alpha: Scalar) -> None:
        """Shift the matrix.

        Collective.

        See Also
        --------
        petsc.MatShift

        """
        cdef PetscScalar sval = asScalar(alpha)
        CHKERR(MatShift(self.mat, sval))

    def chop(self, tol: float) -> None:
        """Set entries smallest of tol (in absolute values) to zero.

        Collective.

        The zeroed entries are kept in the sparsity pattern. Use `filter`
        with ``compress=True`` to remove them from it.

        See Also
        --------
        filter, eliminateZeros, petsc.MatFilter

        """
        cdef PetscReal rval = asReal(tol)
        CHKERR(MatFilter(self.mat, rval, PETSC_FALSE, PETSC_FALSE))

    def filter(self, tol: float, compress: bool = False, keep_diagonal: bool = False) -> None:
        """Set entries with an absolute value of at most tol to zero.

        Collective.

        Parameters
        ----------
        tol
            The zero tolerance.
        compress
            Whether the storage should be compressed once the entries of
            at most ``tol`` are set to zero, removing them from the
            sparsity pattern rather than storing them as zeros. Ignored
            by matrix types that do not support `eliminateZeros`, such as
            dense matrices, which keep the zeroed entries.
        keep_diagonal
            If ``compress`` is `True` and the diagonal coefficient of a
            row is at most ``tol``, whether to leave it in the structure
            rather than eliminate it as well.

        See Also
        --------
        chop, eliminateZeros, petsc.MatFilter

        """
        cdef PetscReal rval = asReal(tol)
        cdef PetscBool ccompress = asBool(compress)
        cdef PetscBool ckeep = asBool(keep_diagonal)
        CHKERR(MatFilter(self.mat, rval, ccompress, ckeep))

    def eliminateZeros(self, keep_diagonal: bool = False) -> None:
        """Eliminate the zero entries from the sparsity pattern.

        Collective.

        The matrix is modified in place, reusing the same memory.

        Parameters
        ----------
        keep_diagonal
            If the diagonal coefficient of a row is zero, whether to
            leave it in the structure rather than eliminate it as well.

        See Also
        --------
        filter, petsc.MatEliminateZeros

        """
        cdef PetscBool ckeep = asBool(keep_diagonal)
        CHKERR(MatEliminateZeros(self.mat, ckeep))

    def setRandom(self, Random random=None) -> None:
        """Set random values in the matrix.

        Collective.

        Parameters
        ----------
        random
            The random number generator object or `None` for the default.

        See Also
        --------
        petsc.MatSetRandom

        """
        cdef PetscRandom rnd = NULL
        if random is not None: rnd = random.rnd
        CHKERR(MatSetRandom(self.mat, rnd))

    def axpy(self, alpha: Scalar, Mat X, structure: Structure | None = None) -> None:
        """Perform the matrix summation ``self`` + = ɑ·X.

        Collective.

        Parameters
        ----------
        alpha
            The scalar.
        X
            The matrix to be added.
        structure
            The structure of the operation.

        See Also
        --------
        petsc.MatAXPY

        """
        cdef PetscScalar sval = asScalar(alpha)
        cdef PetscMatStructure flag = matstructure(structure)
        CHKERR(MatAXPY(self.mat, sval, X.mat, flag))

    def aypx(self, alpha: Scalar, Mat X, structure: Structure | None = None) -> None:
        """Perform the matrix summation ``self`` = ɑ·``self`` + X.

        Collective.

        Parameters
        ----------
        alpha
            The scalar.
        X
            The matrix to be added.
        structure
            The structure of the operation.

        See Also
        --------
        petsc.MatAYPX

        """
        cdef PetscScalar sval = asScalar(alpha)
        cdef PetscMatStructure flag = matstructure(structure)
        CHKERR(MatAYPX(self.mat, sval, X.mat, flag))

    # matrix-matrix product

    def matMult(
        self,
        Mat mat,
        Mat result=None,
        fill: float | None = None) -> Mat:
        """Perform matrix-matrix multiplication C=AB.

        Neighborwise collective.

        Parameters
        ----------
        mat
            The right hand matrix B.
        result
            The optional resultant matrix C. When `None`, a new matrix
            is created, and ``MAT_INITIAL_MATRIX`` is used. When C is
            not `None`, the matrix is reused with ``MAT_REUSE_MATRIX``.
        fill
            Expected fill as ratio of nnz(C)/(nnz(A) + nnz(B)), use
            `None` if you do not have a good estimate. If the
            result is a dense matrix this is irrelevant.

        Returns
        -------
        result : Mat
            The resultant product matrix C.

        Notes
        -----
        To determine the correct fill value, run with -info and search
        for the string "Fill ratio" to see the value actually needed.

        See Also
        --------
        petsc.MatMatMult, petsc.MatReuse

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        cdef PetscReal rval = 2
        if result is None:
            result = Mat()
        elif result.mat != NULL:
            reuse = MAT_REUSE_MATRIX
        if fill is not None: rval = asReal(fill)
        CHKERR(MatMatMult(self.mat, mat.mat, reuse, rval, &result.mat))
        return result

    def matTransposeMult(
        self,
        Mat mat,
        Mat result=None,
        fill: float | None = None) -> Mat:
        """Perform matrix-matrix multiplication C=ABᵀ.

        Neighborwise collective.

        Parameters
        ----------
        mat
            The right hand matrix B.
        result
            The optional resultant matrix C. When `None`, a new matrix
            is created, and ``MAT_INITIAL_MATRIX`` is used. When C is
            not `None`, the matrix is reused with ``MAT_REUSE_MATRIX``.
        fill
            Expected fill as ratio of nnz(C)/(nnz(A) + nnz(B)), use
            `None` if you do not have a good estimate. If the
            result is a dense matrix this is irrelevant.

        Returns
        -------
        result : Mat
            The resultant product matrix C.

        Notes
        -----
        To determine the correct fill value, run with -info and search
        for the string "Fill ratio" to see the value actually needed.

        See Also
        --------
        petsc.MatMatTransposeMult, petsc.MatReuse

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        cdef PetscReal rval = 2
        if result is None:
            result = Mat()
        elif result.mat != NULL:
            reuse = MAT_REUSE_MATRIX
        if fill is not None: rval = asReal(fill)
        CHKERR(MatMatTransposeMult(self.mat, mat.mat, reuse, rval, &result.mat))
        return result

    def transposeMatMult(
        self,
        Mat mat,
        Mat result=None,
        fill: float | None = None) -> Mat:
        """Perform matrix-matrix multiplication C=AᵀB.

        Neighborwise collective.

        Parameters
        ----------
        mat
            The right hand matrix B.
        result
            The optional resultant matrix C. When `None`, a new matrix
            is created, and ``MAT_INITIAL_MATRIX`` is used. When C is
            not `None`, the matrix is reused with ``MAT_REUSE_MATRIX``.
        fill
            Expected fill as ratio of nnz(C)/(nnz(A) + nnz(B)), use
            `None` if you do not have a good estimate. If the
            result is a dense matrix this is irrelevant.

        Returns
        -------
        result : Mat
            The resultant product matrix C.

        Notes
        -----
        To determine the correct fill value, run with -info and search
        for the string "Fill ratio" to see the value actually needed.

        See Also
        --------
        petsc.MatTransposeMatMult, petsc.MatReuse

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        cdef PetscReal rval = 2
        if result is None:
            result = Mat()
        elif result.mat != NULL:
            reuse = MAT_REUSE_MATRIX
        if fill is not None: rval = asReal(fill)
        CHKERR(MatTransposeMatMult(self.mat, mat.mat, reuse, rval, &result.mat))
        return result

    def aDot(self, Vec x, Vec y) -> Scalar:
        """Compute the inner product with respect to a matrix y^H A x.

        Collective.

        Parameters
        ----------
        x
            First vector.
        y
            Second vector.

        Returns
        -------
        result : Scalar
            The inner product.

        See Also
        --------
        aNorm, petsc.MatADot

        """
        cdef PetscScalar result = 0
        cdef PetscVec xvec = x.vec
        cdef PetscVec yvec = y.vec
        CHKERR(MatADot(self.mat, xvec, yvec, &result))
        return toScalar(result)

    def aNorm(self, Vec x) -> float:
        r"""Compute the induced norm of a vector, :math:`\sqrt{x^H A x}`.

        Collective.

        Parameters
        ----------
        x
            The vector to compute the norm of.

        Returns
        -------
        result : float
            The norm.

        Notes
        -----
        A needs to be Hermitian positive definite.

        See Also
        --------
        aDot, petsc.MatANorm

        """
        cdef PetscReal result = 0
        cdef PetscVec xvec = x.vec
        CHKERR(MatANorm(self.mat, xvec, &result))
        return toReal(result)

    def ptap(
        self,
        Mat P,
        Mat result=None,
        fill: float | None = None) -> Mat:
        """Creates the matrix product C = PᵀAP.

        Neighborwise collective.

        Parameters
        ----------
        P
            The matrix P.
        result
            The optional resultant matrix C. When `None`, a new matrix
            is created, and ``MAT_INITIAL_MATRIX`` is used. When C is
            not `None`, the matrix is reused with ``MAT_REUSE_MATRIX``.
        fill
            Expected fill as ratio of nnz(C)/(nnz(A) + nnz(P)), use
            `None` if you do not have a good estimate. If the
            result is a dense matrix this is irrelevant.

        Returns
        -------
        result : Mat
            The resultant product matrix C.

        Notes
        -----
        To determine the correct fill value, run with -info and search
        for the string "Fill ratio" to see the value actually needed.

        An alternative approach to this function is to use
        `petsc.MatProductCreate` and set the desired options before the
        computation is done.

        See Also
        --------
        petsc.MatPtAP, petsc.MatReuse

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        cdef PetscReal cfill = PETSC_DEFAULT
        if result is None:
            result = Mat()
        elif result.mat != NULL:
            reuse = MAT_REUSE_MATRIX
        if fill is not None: cfill = asReal(fill)
        CHKERR(MatPtAP(self.mat, P.mat, reuse, cfill, &result.mat))
        return result

    def rart(
        self,
        Mat R,
        Mat result=None,
        fill: float | None = None) -> Mat:
        """Create the matrix product C = RARᵀ.

        Neighborwise collective.

        Parameters
        ----------
        R
            The projection matrix.
        result
            The optional resultant matrix C. When `None`, a new matrix
            is created, and ``MAT_INITIAL_MATRIX`` is used. When C is
            not `None`, the matrix is reused with ``MAT_REUSE_MATRIX``.
        fill
            Expected fill as ratio of nnz(C)/nnz(A), use `None` if
            you do not have a good estimate. If the result is a dense
            matrix this is irrelevant.

        Returns
        -------
        result : Mat
            The resultant product matrix C.

        Notes
        -----
        To determine the correct fill value, run with -info and search
        for the string "Fill ratio" to see the value actually needed.

        See Also
        --------
        petsc.MatRARt, petsc.MatReuse

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        cdef PetscReal cfill = PETSC_DEFAULT
        if result is None:
            result = Mat()
        elif result.mat != NULL:
            reuse = MAT_REUSE_MATRIX
        if fill is not None: cfill = asReal(fill)
        CHKERR(MatRARt(self.mat, R.mat, reuse, cfill, &result.mat))
        return result

    def matMatMult(
        self,
        Mat B,
        Mat C,
        Mat result=None,
        fill: float | None = None) -> Mat:
        """Perform matrix-matrix-matrix multiplication D=ABC.

        Neighborwise collective.

        Parameters
        ----------
        B
            The middle matrix B.
        C
            The right hand matrix C.
        result
            The optional resultant matrix D. When `None`, a new matrix
            is created, and ``MAT_INITIAL_MATRIX`` is used. When D is
            not `None`, the matrix is reused with ``MAT_REUSE_MATRIX``.
        fill
            Expected fill as ratio of nnz(C)/nnz(A), use `None` if
            you do not have a good estimate. If the result is a dense
            matrix this is irrelevant.

        Returns
        -------
        result : Mat
            The resultant product matrix D.

        See Also
        --------
        petsc.MatMatMatMult, petsc.MatReuse

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        cdef PetscReal cfill = PETSC_DEFAULT
        if result is None:
            result = Mat()
        elif result.mat != NULL:
            reuse = MAT_REUSE_MATRIX
        if fill is not None: cfill = asReal(fill)
        CHKERR(MatMatMatMult(self.mat, B.mat, C.mat, reuse, cfill, &result.mat))
        return result

    def kron(
        self,
        Mat mat,
        Mat result=None) -> Mat:
        """Compute C, the Kronecker product of A and B.

        Collective.

        Parameters
        ----------
        mat
            The right hand matrix B.
        result
            The optional resultant matrix. When `None`, a new matrix
            is created, and ``MAT_INITIAL_MATRIX`` is used. When it is
            not `None`, the matrix is reused with ``MAT_REUSE_MATRIX``.

        Returns
        -------
        result : Mat
            The resultant matrix C, the Kronecker product of A and B.

        See Also
        --------
        petsc.MatSeqAIJKron, petsc.MatReuse

        """
        cdef PetscMatReuse reuse = MAT_INITIAL_MATRIX
        if result is None:
            result = Mat()
        elif result.mat != NULL:
            reuse = MAT_REUSE_MATRIX
        CHKERR(MatSeqAIJKron(self.mat, mat.mat, reuse, &result.mat))
        return result

    def bindToCPU(self, flg: bool = True) -> None:
        """Mark a matrix to temporarily stay on the CPU.

        Collective.

        Once marked, perform computations on the CPU.

        Parameters
        ----------
        flg
            Bind to the CPU if `True`.

        See Also
        --------
        petsc.MatBindToCPU

        """
        cdef PetscBool bindFlg = asBool(flg)
        CHKERR(MatBindToCPU(self.mat, bindFlg))

    def boundToCPU(self) -> bool:
        """Query if a matrix is bound to the CPU.

        Not collective.

        See Also
        --------
        petsc.MatBoundToCPU

        """
        cdef PetscBool flg = PETSC_TRUE
        CHKERR(MatBoundToCPU(self.mat, &flg))
        return toBool(flg)

    # XXX factorization

    def getOrdering(self, ord_type: OrderingType) -> tuple[IS, IS]:
        """Return a reordering for a matrix to improve a LU factorization.

        Collective.

        Parameters
        ----------
        ord_type
            The type of reordering.

        Returns
        -------
        rp : IS
            The row permutation indices.
        cp : IS
            The column permutation indices.

        See Also
        --------
        petsc.MatGetOrdering

        """
        cdef PetscMatOrderingType cval = NULL
        ord_type = str2bytes(ord_type, &cval)
        cdef IS rp = IS(), cp = IS()
        CHKERR(MatGetOrdering(self.mat, cval, &rp.iset, &cp.iset))
        return (rp, cp)

    def reorderForNonzeroDiagonal(
        self,
        IS isrow,
        IS iscol,
        atol: float = 0) -> None:
        """Change a matrix ordering to remove zeros from the diagonal.

        Collective.

        Parameters
        ----------
        isrow
            The row reordering.
        iscol
            The column reordering.
        atol
            The absolute tolerance. Values along the diagonal whose absolute value
            are smaller than this tolerance are moved off the diagonal.

        See Also
        --------
        getOrdering, petsc.MatReorderForNonzeroDiagonal

        """
        cdef PetscReal rval = asReal(atol)
        cdef PetscIS rp = isrow.iset, cp = iscol.iset
        CHKERR(MatReorderForNonzeroDiagonal(self.mat, rval, rp, cp))

    def factorLU(
        self,
        IS isrow,
        IS iscol,
        options: dict[str, Any] | None = None) -> None:
        """Perform an in-place LU factorization.

        Collective.

        Parameters
        ----------
        isrow
            The row permutation.
        iscol
            The column permutation.
        options
            An optional dictionary of options for the factorization. These include
            ``fill``, the expected fill as a ratio of the original fill and
            ``dtcol``, the pivot tolerance where ``0`` indicates no pivot and ``1``
            indicates full column pivoting.

        See Also
        --------
        petsc.MatLUFactor

        """
        cdef PetscMatFactorInfo info
        matfactorinfo(PETSC_FALSE, PETSC_FALSE, options, &info)
        CHKERR(MatLUFactor(self.mat, isrow.iset, iscol.iset, &info))

    def factorSymbolicLU(self, Mat mat, IS isrow, IS iscol, options=None) -> None:
        """Not implemented."""
        raise NotImplementedError

    def factorNumericLU(self, Mat mat, options=None) -> None:
        """Not implemented."""
        raise NotImplementedError

    def factorILU(
        self,
        IS isrow,
        IS iscol,
        options: dict[str, Any] | None = None) -> None:
        """Perform an in-place ILU factorization.

        Collective.

        Parameters
        ----------
        isrow
            The row permutation.
        iscol
            The column permutation.
        options
            An optional dictionary of options for the factorization. These include
            ``levels``, the number of levels of fill, ``fill``, the expected fill
            as a ratio of the original fill, and ``dtcol``, the pivot tolerance
            where ``0`` indicates no pivot and ``1`` indicates full column pivoting.

        See Also
        --------
        petsc.MatILUFactor

        """
        cdef PetscMatFactorInfo info
        matfactorinfo(PETSC_TRUE, PETSC_FALSE, options, &info)
        CHKERR(MatILUFactor(self.mat, isrow.iset, iscol.iset, &info))

    def factorSymbolicILU(self, IS isrow, IS iscol, options=None) -> None:
        """Not implemented."""
        raise NotImplementedError

    def factorCholesky(
        self,
        IS isperm,
        options: dict[str, Any] | None = None) -> None:
        """Perform an in-place Cholesky factorization.

        Collective.

        Parameters
        ----------
        isperm
            The row and column permutations.
        options
            An optional dictionary of options for the factorization. These include
            ``fill``, the expected fill as a ratio of the original fill.

        See Also
        --------
        factorLU, petsc.MatCholeskyFactor

        """
        cdef PetscMatFactorInfo info
        matfactorinfo(PETSC_FALSE, PETSC_TRUE, options, &info)
        CHKERR(MatCholeskyFactor(self.mat, isperm.iset, &info))

    def factorSymbolicCholesky(self, IS isperm, options=None) -> None:
        """Not implemented."""
        raise NotImplementedError

    def factorNumericCholesky(self, Mat mat, options=None) -> None:
        """Not implemented."""
        raise NotImplementedError

    def factorICC(
        self,
        IS isperm,
        options: dict[str, Any] | None = None) -> None:
        """Perform an in-place an incomplete Cholesky factorization.

        Collective.

        Parameters
        ----------
        isperm
            The row and column permutations
        options
            An optional dictionary of options for the factorization. These include
            ``fill``, the expected fill as a ratio of the original fill.

        See Also
        --------
        factorILU, petsc.MatICCFactor

        """
        cdef PetscMatFactorInfo info
        matfactorinfo(PETSC_TRUE, PETSC_TRUE, options, &info)
        CHKERR(MatICCFactor(self.mat, isperm.iset, &info))

    def factorSymbolicICC(self, IS isperm, options=None) -> None:
        """Not implemented."""
        raise NotImplementedError

    def getInertia(self) -> tuple[int, int, int]:
        """Return the inertia from a factored matrix.

        Collective.

        The matrix must have been factored by calling `factorCholesky`.

        Returns
        -------
        n : int
            The number of negative eigenvalues.
        z : int
            The number of zero eigenvalues.
        p : int
            The number of positive eigenvalues.

        See Also
        --------
        petsc.MatGetInertia

        """
        cdef PetscInt ival1 = 0, ival2 = 0, ival3 = 0
        CHKERR(MatGetInertia(self.mat, &ival1, &ival2, &ival3))
        return (toInt(ival1), toInt(ival2), toInt(ival3))

    def setUnfactored(self) -> None:
        """Set a factored matrix to be treated as unfactored.

        Logically collective.

        See Also
        --------
        petsc.MatSetUnfactored

        """
        CHKERR(MatSetUnfactored(self.mat))

    # IS

    def setISAllowRepeated(self, allow: bool = True) -> None:
        """Allow repeated entries in the local to global map.

        Logically collective.

        Parameters
        ----------
        allow
            When `True`, local dofs are allowed to map to the same global dof.

        See Also
        --------
        getISAllowRepeated, petsc.MatISSetAllowRepeated

        """
        cdef PetscBool callow = asBool(allow)
        CHKERR(MatISSetAllowRepeated(self.mat, callow))

    def getISAllowRepeated(self) -> bool:
        """Get the flag for repeated entries in the local to global map.

        Not collective.

        See Also
        --------
        setISAllowRepeated, petsc.MatISGetAllowRepeated

        """
        cdef PetscBool callow = PETSC_FALSE
        CHKERR(MatISGetAllowRepeated(self.mat, &callow))
        return asBool(callow)

    def fixISLocalEmpty(self, fix: bool = True) -> None:
        """Compress out zero local rows from the local matrices.

        Collective.

        Parameters
        ----------
        fix
            When `True`, new local matrices and local to global maps are generated
            during the final assembly process.

        See Also
        --------
        petsc.MatISFixLocalEmpty

        """
        cdef PetscBool cfix = asBool(fix)
        CHKERR(MatISFixLocalEmpty(self.mat, cfix))

    def getISLocalMat(self) -> Mat:
        """Return the local matrix stored inside a `Type.IS` matrix.

        Not collective.

        See Also
        --------
        petsc.MatISGetLocalMat

        """
        cdef Mat local = Mat()
        CHKERR(MatISGetLocalMat(self.mat, &local.mat))
        CHKERR(PetscINCREF(local.obj))
        return local

    def restoreISLocalMat(self, Mat local not None) -> None:
        """Restore the local matrix obtained with `getISLocalMat`.

        Not collective.

        Parameters
        ----------
        local
            The local matrix.

        See Also
        --------
        petsc.MatISRestoreLocalMat

        """
        CHKERR(MatISRestoreLocalMat(self.mat, &local.mat))

    def setISLocalMat(self, Mat local not None) -> None:
        """Set the local matrix stored inside a `Type.IS`.

        Not collective.

        Parameters
        ----------
        local
            The local matrix.

        See Also
        --------
        petsc.MatISSetLocalMat

        """
        CHKERR(MatISSetLocalMat(self.mat, local.mat))

    def setISPreallocation(
        self,
        nnz: Sequence[int],
        onnz: Sequence[int]) -> Self:
        """Preallocate memory for a `Type.IS` parallel matrix.

        Collective.

        Parameters
        ----------
        nnz
            The sequence whose length corresponds to the number of local rows
            and values which represent the number of nonzeros in the various
            rows of the *diagonal* of the local submatrix.
        onnz:
            The sequence whose length corresponds to the number of local rows
            and values which represent the number of nonzeros in the various
            rows of the *off-diagonal* of the local submatrix.

        See Also
        --------
        petsc.MatISSetPreallocation

        """
        cdef PetscInt *cnnz = NULL
        cdef PetscInt *connz = NULL
        nnz = iarray_i(nnz, NULL, &cnnz)
        onnz = iarray_i(onnz, NULL, &connz)
        CHKERR(MatISSetPreallocation(self.mat, 0, cnnz, 0, connz))
        return self

    # LRC

    def getLRCMats(self) -> tuple[Mat, Mat, Vec, Mat]:
        """Return the constituents of a `Type.LRC` matrix.

        Not collective.

        Returns
        -------
        A : Mat
            The ``A`` matrix.
        U : Mat
            The first dense rectangular matrix.
        c : Vec
            The sequential vector containing the diagonal of ``C``.
        V : Mat
            The second dense rectangular matrix.

        See Also
        --------
        petsc.MatLRCGetMats

        """
        cdef Mat A = Mat()
        cdef Mat U = Mat()
        cdef Vec c = Vec()
        cdef Mat V = Mat()
        CHKERR(MatLRCGetMats(self.mat, &A.mat, &U.mat, &c.vec, &V.mat))
        CHKERR(PetscINCREF(A.obj))
        CHKERR(PetscINCREF(U.obj))
        CHKERR(PetscINCREF(c.obj))
        CHKERR(PetscINCREF(V.obj))
        return (A, U, c, V)

    def setLRCMats(self, Mat A, Mat U, Vec c=None, Mat V=None) -> None:
        """Set the constituents of a `Type.LRC` matrix.

        Logically collective.

        Parameters
        ----------
        A : Mat
            The ``A`` matrix, or `None` to omit ``A``.
        U : Mat
            The first dense rectangular matrix.
        c : Vec
            The sequential vector containing the diagonal of ``C``,
            or `None` for all ones.
        V : Mat
            The second dense rectangular matrix, or `None` for a copy of ``U``.

        See Also
        --------
        petsc.MatLRCSetMats

        """
        cdef PetscMat Amat = A.mat if A is not None else <PetscMat>NULL
        cdef PetscVec cvec = c.vec if c is not None else <PetscVec>NULL
        cdef PetscMat Vmat = V.mat if V is not None else <PetscMat>NULL
        CHKERR(MatLRCSetMats(self.mat, Amat, U.mat, cvec, Vmat))

    # H2Opus

    def H2OpusOrthogonalize(self) -> Self:
        """Orthogonalize the basis tree of a hierarchical matrix.

        Collective.

        See Also
        --------
        petsc.MatH2OpusOrthogonalize

        """
        CHKERR(MatH2OpusOrthogonalize(self.mat))
        return self

    def H2OpusCompress(self, tol: float) -> Self:
        """Compress a hierarchical matrix.

        Collective.

        Parameters
        ----------
        tol
            The absolute truncation threshold.

        See Also
        --------
        petsc.MatH2OpusCompress

        """
        cdef PetscReal _tol = asReal(tol)
        CHKERR(MatH2OpusCompress(self.mat, _tol))
        return self

    def H2OpusLowRankUpdate(self, Mat U, Mat V=None, s: float = 1.0) -> Self:
        """Perform a low-rank update of the form ``self`` += sUVᵀ.

        Collective.

        Parameters
        ----------
        U
            The dense low-rank update matrix.
        V
            The dense low-rank update matrix. If `None`, ``V = U``.
        s
            The scaling factor.

        See Also
        --------
        petsc.MatH2OpusLowRankUpdate

        """
        cdef PetscScalar _s = asScalar(s)
        cdef PetscMat vmat = NULL
        if V is not None:
            vmat = V.mat
        CHKERR(MatH2OpusLowRankUpdate(self.mat, U.mat, vmat, _s))
        return self

    # Htool

    def getHtoolPermutationSource(self) -> IS:
        """Get the permutation of source (column) indices computed by Htool.

        Not collective.

        Returns
        -------
        IS
            The permutation index set for source indices.

        See Also
        --------
        getHtoolPermutationTarget, petsc.MatHtoolGetPermutationSource

        """
        cdef IS iset = IS()
        CHKERR(MatHtoolGetPermutationSource(self.mat, &iset.iset))
        return iset

    def getHtoolPermutationTarget(self) -> IS:
        """Get the permutation of target (row) indices computed by Htool.

        Not collective.

        Returns
        -------
        IS
            The permutation index set for target indices.

        See Also
        --------
        getHtoolPermutationSource, petsc.MatHtoolGetPermutationTarget

        """
        cdef IS iset = IS()
        CHKERR(MatHtoolGetPermutationTarget(self.mat, &iset.iset))
        return iset

    def useHtoolPermutation(self, use: bool = True) -> Self:
        """Set whether to use the permutation computed by Htool.

        Logically collective.

        Parameters
        ----------
        use
            Whether to use the permutation.

        See Also
        --------
        petsc.MatHtoolUsePermutation

        """
        cdef PetscBool _use = asBool(use)
        CHKERR(MatHtoolUsePermutation(self.mat, _use))
        return self

    def useHtoolRecompression(self, use: bool = True) -> Self:
        """Set whether to recompress the matrix after assembly.

        Logically collective.

        Parameters
        ----------
        use
            Whether to use recompression.

        See Also
        --------
        petsc.MatHtoolUseRecompression

        """
        cdef PetscBool _use = asBool(use)
        CHKERR(MatHtoolUseRecompression(self.mat, _use))
        return self

    def getHtoolEpsilon(self) -> float:
        """Get the relative error tolerance in Frobenius norm.

        Not collective.

        Returns
        -------
        float
            The relative error tolerance.

        See Also
        --------
        setHtoolEpsilon, petsc.MatHtoolGetEpsilon

        """
        cdef PetscReal epsilon = 0
        CHKERR(MatHtoolGetEpsilon(self.mat, &epsilon))
        return toReal(epsilon)

    def setHtoolEpsilon(self, epsilon: float) -> Self:
        """Set the relative error tolerance in Frobenius norm.

        Logically collective.

        Parameters
        ----------
        epsilon
            The relative error tolerance.

        See Also
        --------
        getHtoolEpsilon, petsc.MatHtoolSetEpsilon

        """
        cdef PetscReal _epsilon = asReal(epsilon)
        CHKERR(MatHtoolSetEpsilon(self.mat, _epsilon))
        return self

    def getHtoolEta(self) -> float:
        """Get the admissibility condition tolerance.

        Not collective.

        Returns
        -------
        float
            The admissibility condition tolerance.

        See Also
        --------
        setHtoolEta, petsc.MatHtoolGetEta

        """
        cdef PetscReal eta = 0
        CHKERR(MatHtoolGetEta(self.mat, &eta))
        return toReal(eta)

    def setHtoolEta(self, eta: float) -> Self:
        """Set the admissibility condition tolerance.

        Logically collective.

        Parameters
        ----------
        eta
            The admissibility condition tolerance.

        See Also
        --------
        getHtoolEta, petsc.MatHtoolSetEta

        """
        cdef PetscReal _eta = asReal(eta)
        CHKERR(MatHtoolSetEta(self.mat, _eta))
        return self

    def getHtoolMaxClusterLeafSize(self) -> int:
        """Get the maximum size of a leaf in the cluster tree.

        Not collective.

        Returns
        -------
        int
            The maximum leaf size.

        See Also
        --------
        setHtoolMaxClusterLeafSize, petsc.MatHtoolGetMaxClusterLeafSize

        """
        cdef PetscInt size = 0
        CHKERR(MatHtoolGetMaxClusterLeafSize(self.mat, &size))
        return toInt(size)

    def setHtoolMaxClusterLeafSize(self, size: int) -> Self:
        """Set the maximum size of a leaf in the cluster tree.

        Logically collective.

        Parameters
        ----------
        size
            The maximum leaf size.

        See Also
        --------
        getHtoolMaxClusterLeafSize, petsc.MatHtoolSetMaxClusterLeafSize

        """
        cdef PetscInt _size = asInt(size)
        CHKERR(MatHtoolSetMaxClusterLeafSize(self.mat, _size))
        return self

    def getHtoolMinTargetDepth(self) -> int:
        """Get the minimum depth of the target cluster tree.

        Not collective.

        Returns
        -------
        int
            The minimum depth of the target cluster tree.

        See Also
        --------
        setHtoolMinTargetDepth, getHtoolMinSourceDepth, petsc.MatHtoolGetMinTargetDepth

        """
        cdef PetscInt depth = 0
        CHKERR(MatHtoolGetMinTargetDepth(self.mat, &depth))
        return toInt(depth)

    def setHtoolMinTargetDepth(self, depth: int) -> Self:
        """Set the minimum depth of the target cluster tree.

        Logically collective.

        Parameters
        ----------
        depth
            The minimum depth of the target cluster tree.

        See Also
        --------
        getHtoolMinTargetDepth, setHtoolMinSourceDepth, petsc.MatHtoolSetMinTargetDepth

        """
        cdef PetscInt _depth = asInt(depth)
        CHKERR(MatHtoolSetMinTargetDepth(self.mat, _depth))
        return self

    def getHtoolMinSourceDepth(self) -> int:
        """Get the minimum depth of the source cluster tree.

        Not collective.

        Returns
        -------
        int
            The minimum depth of the source cluster tree.

        See Also
        --------
        setHtoolMinSourceDepth, getHtoolMinTargetDepth, petsc.MatHtoolGetMinSourceDepth

        """
        cdef PetscInt min_source_depth = 0
        CHKERR(MatHtoolGetMinSourceDepth(self.mat, &min_source_depth))
        return toInt(min_source_depth)

    def setHtoolMinSourceDepth(self, min_source_depth: int) -> Self:
        """Set the minimum depth of the source cluster tree.

        Logically collective.

        Parameters
        ----------
        min_source_depth
            The minimum depth of the source cluster tree.

        See Also
        --------
        getHtoolMinSourceDepth, setHtoolMinTargetDepth, petsc.MatHtoolSetMinSourceDepth

        """
        cdef PetscInt _min_source_depth = asInt(min_source_depth)
        CHKERR(MatHtoolSetMinSourceDepth(self.mat, _min_source_depth))
        return self

    def getHtoolBlockTreeConsistency(self) -> bool:
        """Get whether the matrix enforces block tree consistency.

        Not collective.

        Returns
        -------
        bool
            Whether block tree consistency is enforced.

        See Also
        --------
        setHtoolBlockTreeConsistency, petsc.MatHtoolGetBlockTreeConsistency

        """
        cdef PetscBool block_tree_consistency = PETSC_FALSE
        CHKERR(MatHtoolGetBlockTreeConsistency(self.mat, &block_tree_consistency))
        return toBool(block_tree_consistency)

    def setHtoolBlockTreeConsistency(self, block_tree_consistency: bool = True) -> Self:
        """Set whether the matrix should enforce block tree consistency.

        Logically collective.

        Parameters
        ----------
        block_tree_consistency
            Whether to enforce block tree consistency.

        See Also
        --------
        getHtoolBlockTreeConsistency, petsc.MatHtoolSetBlockTreeConsistency

        """
        cdef PetscBool _btc = asBool(block_tree_consistency)
        CHKERR(MatHtoolSetBlockTreeConsistency(self.mat, _btc))
        return self

    def getHtoolCompressorType(self) -> MatHtoolCompressorType:
        """Get the type of compressor used by the matrix.

        Not collective.

        Returns
        -------
        MatHtoolCompressorType
            The compressor type.

        See Also
        --------
        setHtoolCompressorType, petsc.MatHtoolGetCompressorType

        """
        cdef PetscMatHtoolCompressorType compressor = MAT_HTOOL_COMPRESSOR_SYMPARTIAL_ACA
        CHKERR(MatHtoolGetCompressorType(self.mat, &compressor))
        return compressor

    def setHtoolCompressorType(self, compressor: MatHtoolCompressorType) -> Self:
        """Set the type of compressor used by the matrix.

        Logically collective.

        Parameters
        ----------
        compressor
            The compressor type.

        See Also
        --------
        getHtoolCompressorType, petsc.MatHtoolSetCompressorType

        """
        cdef PetscMatHtoolCompressorType _compressor = compressor
        CHKERR(MatHtoolSetCompressorType(self.mat, _compressor))
        return self

    def getHtoolClusteringType(self) -> MatHtoolClusteringType:
        """Get the type of clustering used by the matrix.

        Not collective.

        Returns
        -------
        MatHtoolClusteringType
            The clustering type.

        See Also
        --------
        setHtoolClusteringType, petsc.MatHtoolGetClusteringType

        """
        cdef PetscMatHtoolClusteringType clustering = MAT_HTOOL_CLUSTERING_PCA_REGULAR
        CHKERR(MatHtoolGetClusteringType(self.mat, &clustering))
        return clustering

    def setHtoolClusteringType(self, clustering: MatHtoolClusteringType) -> Self:
        """Set the type of clustering used by the matrix.

        Logically collective.

        Parameters
        ----------
        clustering
            The clustering type.

        See Also
        --------
        getHtoolClusteringType, petsc.MatHtoolSetClusteringType

        """
        cdef PetscMatHtoolClusteringType _clustering = clustering
        CHKERR(MatHtoolSetClusteringType(self.mat, _clustering))
        return self

    # MFFD

    def setMFFDType(self, mffd_type: MFFDType | str) -> None:
        """Select the method used to compute the differencing step.

        Logically collective.

        See Also
        --------
        setMFFDDSUtypical, setMFFDVariableScale, setMFFDWPComputeNormU,
        petsc.MatMFFDSetType

        """
        cdef PetscMatMFFDType cval = NULL
        mffd_type = str2bytes(mffd_type, &cval)
        CHKERR(MatMFFDSetType(self.mat, cval))

    def setMFFDFunction(
        self,
        function: MatMFFDFunction | None,
        functioni: MatMFFDFunctioni | None = None,
        functionibase: MatMFFDFunctioniBase | None = None,
        args: tuple[Any, ...] | None = None,
        kargs: dict[str, Any] | None = None) -> None:
        """Replace the function and optional callbacks for diagonal extraction.

        Collective.

        ``function(A, x, f)`` writes the function value at ``x`` into ``f``.
        For `getDiagonal`, provide ``functioni(A, i, x)`` to return component
        ``i`` (a global index) without MPI calls. Use ``functionibase(A, x)``
        for any communication needed once before the component evaluations.

        Each call replaces all three callbacks. They share ``args`` and ``kargs``.
        Pass `None` for ``function`` to clear all three.

        See Also
        --------
        setMFFDBase, getDiagonal, petsc.MatMFFDSetFunction,
        petsc.MatMFFDSetFunctioni, petsc.MatMFFDSetFunctioniBase

        """
        if function is not None:
            if args  is None: args  = ()
            if kargs is None: kargs = {}
            self.set_attr('__mffd_function__', (function, args, kargs))
            CHKERR(MatMFFDSetFunction(self.mat, MatMFFD_Function, <void*>self.mat))
        else:
            CHKERR(MatMFFDSetFunction(self.mat, NULL, NULL))
            self.set_attr('__mffd_function__', None)
            functioni = functionibase = None
        if functioni is not None:
            CHKERR(MatMFFDSetFunctioni(self.mat, MatMFFD_Functioni))
            self.set_attr('__mffd_functioni__', (functioni, args, kargs))
        else:
            CHKERR(MatMFFDSetFunctioni(self.mat, NULL))
            self.set_attr('__mffd_functioni__', None)
        if functionibase is not None:
            CHKERR(MatMFFDSetFunctioniBase(self.mat, MatMFFD_FunctioniBase))
            self.set_attr('__mffd_functionibase__', (functionibase, args, kargs))
        else:
            CHKERR(MatMFFDSetFunctioniBase(self.mat, NULL))
            self.set_attr('__mffd_functionibase__', None)

    def setMFFDBase(self, Vec u, Vec f=None) -> None:
        """Set the point ``u`` at which to approximate the Jacobian.

        Logically collective.

        Pass ``f`` to reuse an existing function value at ``u``.
        The matrix copies ``u`` and keeps a reference to ``f`` if supplied.

        See Also
        --------
        setMFFDFunction, mult, petsc.MatMFFDSetBase

        """
        cdef PetscVec fvec = NULL
        if f is not None: fvec = f.vec
        CHKERR(MatMFFDSetBase(self.mat, u.vec, fvec))

    def setMFFDFunctionError(self, error: float) -> None:
        """Set the square root of the relative error in function evaluations.

        Logically collective.

        See Also
        --------
        setMFFDType, petsc.MatMFFDSetFunctionError

        """
        CHKERR(MatMFFDSetFunctionError(self.mat, asReal(error)))

    def setMFFDPeriod(self, period: int) -> None:
        """Set the number of products between step recomputations.

        Logically collective.

        See Also
        --------
        getMFFDH, petsc.MatMFFDSetPeriod

        """
        CHKERR(MatMFFDSetPeriod(self.mat, asInt(period)))

    def setMFFDStencil(self, stencil: MFFDStencil | None) -> None:
        """Select the finite difference stencil for matrix-free products.

        Logically collective.

        `MFFDStencil.CENTERED` evaluates both endpoints for each nonzero
        direction. It requires real scalars, `MFFDType.WP`, and period one.
        Pass `None` to restore the default forward stencil.

        See Also
        --------
        setMFFDType, setMFFDPeriod, getMFFDH, petsc.MatMFFDSetStencil

        """
        cdef PetscMatMFFDStencil cval = MATMFFD_STENCIL_FORWARD
        if stencil is not None:
            cval = stencil
        CHKERR(MatMFFDSetStencil(self.mat, cval))

    def setMFFDVariableScale(self, Vec s or None: Vec | None) -> None:
        """Set typical variable magnitudes for `MFFDType.DS`.

        Collective.

        Pass a vector of finite positive real magnitudes in the original
        units, with the matrix column layout. The matrix copies their
        reciprocals. The vector takes precedence over `setMFFDDSUtypical`.
        Pass `None` to clear the scale and use the scalar magnitude again.

        Scaling affects only the choice of step. The step check and function
        use the original coordinates. Other methods ignore the scale and
        preserve it for later use.

        See Also
        --------
        setMFFDType, setMFFDDSUtypical, petsc.MatMFFDSetVariableScale

        """
        cdef PetscVec scale = NULL
        if s is not None: scale = s.vec
        CHKERR(MatMFFDSetVariableScale(self.mat, scale))

    def setMFFDCheckh(
        self,
        checkh: MatMFFDCheckhFunction | None,
        args: tuple[Any, ...] | None = None,
        kargs: dict[str, Any] | None = None) -> None:
        """Set a callback to check or adjust the differencing step.

        Logically collective.

        ``checkh(A, u, a, h)`` receives the base point, direction, and proposed
        step. Return a new step or `None` to keep ``h``. Pass `None` to remove
        the callback.

        See Also
        --------
        getMFFDH, petsc.MatMFFDSetCheckh

        """
        if checkh is not None:
            if args  is None: args  = ()
            if kargs is None: kargs = {}
            self.set_attr('__mffd_checkh__', (checkh, args, kargs))
            CHKERR(MatMFFDSetCheckh(self.mat, MatMFFD_Checkh, <void*>self.mat))
        else:
            CHKERR(MatMFFDSetCheckh(self.mat, NULL, NULL))
            self.set_attr('__mffd_checkh__', None)

    def getMFFDH(self) -> Scalar:
        """Return the last differencing step or centered half-width.

        Not collective.

        See Also
        --------
        getMFFDHHistory, petsc.MatMFFDGetH

        """
        cdef PetscScalar h = 0
        CHKERR(MatMFFDGetH(self.mat, &h))
        return toScalar(h)

    def setMFFDHHistory(self, length: int | None = None) -> None:
        """Record up to ``length`` differencing steps.

        Logically collective.

        The default is 10000 steps, selected by ``None`` or ``True``. Pass zero
        to stop recording and release the history array.

        See Also
        --------
        getMFFDHHistory, resetMFFDHHistory, petsc.MatMFFDSetHHistory

        """
        cdef PetscScalar *data = NULL
        cdef PetscInt size = 10000
        if   length is True:     pass
        elif length is not None: size = asInt(length)
        if size < 0: raise ValueError("length must be nonnegative")
        if size:
            hist = oarray_s(empty_s(size), NULL, &data)
            CHKERR(MatMFFDSetHHistory(self.mat, data, size))
            self.set_attr('__mffd_history__', hist)
        else:
            CHKERR(MatMFFDSetHHistory(self.mat, NULL, 0))
            self.set_attr('__mffd_history__', None)

    def getMFFDHHistory(self) -> ArrayScalar:
        """Return a copy of the recorded differencing steps.

        Not collective.

        See Also
        --------
        setMFFDHHistory, resetMFFDHHistory, petsc.MatMFFDGetHHistory

        """
        cdef const PetscScalar *data = NULL
        cdef PetscInt size = 0
        CHKERR(MatMFFDGetHHistory(self.mat, &data, &size))
        return array_s(size, data)

    def resetMFFDHHistory(self) -> None:
        """Clear the recorded steps without changing the history capacity.

        Logically collective.

        See Also
        --------
        setMFFDHHistory, getMFFDHHistory, petsc.MatMFFDResetHHistory

        """
        CHKERR(MatMFFDResetHHistory(self.mat))

    def setMFFDOptionsPrefix(self, prefix: str | None) -> None:
        """Set the prefix for the differencing method's options.

        Collective.

        See Also
        --------
        setFromOptions, petsc.MatMFFDSetOptionsPrefix

        """
        cdef const char *cval = NULL
        prefix = str2bytes(prefix, &cval)
        CHKERR(MatMFFDSetOptionsPrefix(self.mat, cval))

    def setMFFDDSUtypical(self, utypical: float) -> None:
        """Set the typical component magnitude for `MFFDType.DS`.

        Logically collective.

        Select `MFFDType.DS` with `setMFFDType` before calling this method.
        The method ignores this value while a scale vector supplied by
        `setMFFDVariableScale` is active.

        See Also
        --------
        setMFFDType, setMFFDVariableScale, petsc.MatMFFDDSSetUtypical

        """
        CHKERR(MatMFFDDSSetUtypical(self.mat, asReal(utypical)))

    def setMFFDWPComputeNormU(self, flag: bool) -> None:
        """Set whether `MFFDType.WP` recomputes the base norm for each new step.

        Logically collective.

        Select `MFFDType.WP` with `setMFFDType` before calling this method.

        See Also
        --------
        setMFFDType, petsc.MatMFFDWPSetComputeNormU

        """
        CHKERR(MatMFFDWPSetComputeNormU(self.mat, asBool(flag)))

    # LMVM

    def getLMVMJ0(self) -> Mat:
        """Get the initial Jacobian of the LMVM matrix.

        Not collective.

        See Also
        --------
        setLMVMJ0, petsc.MatLMVMGetJ0
        """
        cdef Mat M = Mat()
        CHKERR(MatLMVMGetJ0(self.mat, &M.mat))
        CHKERR(PetscINCREF(M.obj))
        return M

    def setLMVMJ0(self, Mat J0) -> None:
        """Set the initial Jacobian of the LMVM matrix.

        Logically collective.

        Parameters
        ----------
        J0:
            The initial Jacobian matrix.

        See Also
        --------
        getLMVMJ0, petsc.MatLMVMSetJ0
        """
        cdef PetscMat ctype = J0.mat
        CHKERR(MatLMVMSetJ0(self.mat, ctype))

    def getLMVMJ0KSP(self) -> Mat:
        """Get the KSP of the LMVM matrix.

        Not collective.

        See Also
        --------
        setLMVMJ0KSP, petsc.MatLMVMGetJ0KSP
        """
        cdef KSP ksp = KSP()
        CHKERR(MatLMVMGetJ0KSP(self.mat, &ksp.ksp))
        CHKERR(PetscINCREF(ksp.obj))
        return ksp

    def setLMVMJ0KSP(self, KSP ksp) -> None:
        """Set the KSP of the LMVM matrix.

        Logically collective.

        Parameters
        ----------
        ksp:
            The KSP.

        See Also
        --------
        getLMVMJ0KSP, petsc.MatLMVMSetJ0KSP
        """
        cdef PetscKSP ctype = ksp.ksp
        CHKERR(MatLMVMSetJ0KSP(self.mat, ctype))

    def allocateLMVM(self, Vec x, Vec f) -> None:
        """Allocate all necessary common memory LMVM matrix.

        Logically collective.

        Parameters
        ----------
        x:
            Solution vector.
        f:
            Function vector.

        See Also
        --------
        petsc.MatLMVMAllocate
        """
        cdef PetscVec xvec = x.vec
        cdef PetscVec fvec = f.vec
        CHKERR(MatLMVMAllocate(self.mat, xvec, fvec))

    def updateLMVM(self, Vec x, Vec f) -> None:
        """Adds (X-Xprev) and (F-Fprev) updates to LMVM matrix.

        Logically collective.

        Parameters
        ----------
        x:
            Solution vector.
        f:
            Function vector.

        See Also
        --------
        petsc.MatLMVMUpdate
        """
        cdef PetscVec xvec = x.vec
        cdef PetscVec fvec = f.vec
        CHKERR(MatLMVMUpdate(self.mat, xvec, fvec))

    def resetLMVM(self, destructive: bool = False) -> None:
        """Flushes all of the accumulated updates out of the LMVM matrix.

        Logically collective.

        Parameters
        ----------
        destructive:
            Flag for enabling destruction of data structures.

        See Also
        --------
        petsc.MatLMVMReset
        """
        cdef PetscBool cdestructive = asBool(destructive)
        CHKERR(MatLMVMReset(self.mat, cdestructive))

    # MUMPS

    def setMumpsIcntl(self, icntl: int, ival: int) -> None:
        """Set a MUMPS parameter, ``ICNTL[icntl] = ival``.

        Logically collective.

        Parameters
        ----------
        icntl
            The index of the MUMPS parameter array.
        ival
            The value to set.

        See Also
        --------
        petsc_options, petsc.MatMumpsSetIcntl

        """
        cdef PetscInt _icntl = asInt(icntl)
        cdef PetscInt _ival = asInt(ival)
        CHKERR(MatMumpsSetIcntl(self.mat, _icntl, _ival))

    def getMumpsIcntl(self, icntl: int) -> int:
        """Return the MUMPS parameter, ``ICNTL[icntl]``.

        Logically collective.

        See Also
        --------
        petsc_options, petsc.MatMumpsGetIcntl

        """
        cdef PetscInt _icntl = asInt(icntl)
        cdef PetscInt ival = 0
        CHKERR(MatMumpsGetIcntl(self.mat, _icntl, &ival))
        return toInt(ival)

    def setMumpsCntl(self, icntl: int, val: float) -> None:
        """Set a MUMPS parameter, ``CNTL[icntl] = val``.

        Logically collective.

        Parameters
        ----------
        icntl
            The index of the MUMPS parameter array.
        val
            The value to set.

        See Also
        --------
        petsc_options, petsc.MatMumpsSetCntl

        """
        cdef PetscInt _icntl = asInt(icntl)
        cdef PetscReal _val = asReal(val)
        CHKERR(MatMumpsSetCntl(self.mat, _icntl, _val))

    def getMumpsCntl(self, icntl: int) -> float:
        """Return the MUMPS parameter, ``CNTL[icntl]``.

        Logically collective.

        See Also
        --------
        petsc_options, petsc.MatMumpsGetCntl

        """
        cdef PetscInt _icntl = asInt(icntl)
        cdef PetscReal val = 0
        CHKERR(MatMumpsGetCntl(self.mat, _icntl, &val))
        return toReal(val)

    def getMumpsInfo(self, icntl: int) -> int:
        """Return the MUMPS parameter, ``INFO[icntl]``.

        Logically collective.

        Parameters
        ----------
        icntl
            The index of the MUMPS INFO array.

        See Also
        --------
        petsc.MatMumpsGetInfo

        """
        cdef PetscInt _icntl = asInt(icntl)
        cdef PetscInt ival = 0
        CHKERR(MatMumpsGetInfo(self.mat, _icntl, &ival))
        return toInt(ival)

    def getMumpsInfog(self, icntl: int) -> int:
        """Return the MUMPS parameter, ``INFOG[icntl]``.

        Logically collective.

        Parameters
        ----------
        icntl
            The index of the MUMPS INFOG array.

        See Also
        --------
        petsc.MatMumpsGetInfog

        """
        cdef PetscInt _icntl = asInt(icntl)
        cdef PetscInt ival = 0
        CHKERR(MatMumpsGetInfog(self.mat, _icntl, &ival))
        return toInt(ival)

    def getMumpsRinfo(self, icntl: int) -> float:
        """Return the MUMPS parameter, ``RINFO[icntl]``.

        Logically collective.

        Parameters
        ----------
        icntl
            The index of the MUMPS RINFO array.

        See Also
        --------
        petsc.MatMumpsGetRinfo

        """
        cdef PetscInt _icntl = asInt(icntl)
        cdef PetscReal val = 0
        CHKERR(MatMumpsGetRinfo(self.mat, _icntl, &val))
        return toReal(val)

    def getMumpsRinfog(self, icntl: int) -> float:
        """Return the MUMPS parameter, ``RINFOG[icntl]``.

        Logically collective.

        Parameters
        ----------
        icntl
            The index of the MUMPS RINFOG array.

        See Also
        --------
        petsc.MatMumpsGetRinfog

        """
        cdef PetscInt _icntl = asInt(icntl)
        cdef PetscReal val = 0
        CHKERR(MatMumpsGetRinfog(self.mat, _icntl, &val))
        return toReal(val)

    def getFactorOrdering(self) -> IS:
        """Return the ordering of a factored matrix.

        Not collective.

        Returns
        -------
        IS
            The ordering. For MUMPS, it is on the first process only and
            empty on the others.

        See Also
        --------
        petsc.MatFactorGetOrdering

        """
        cdef IS iset = IS()
        CHKERR(MatFactorGetOrdering(self.mat, &iset.iset))
        return iset

    # solve

    def solveForward(self, Vec b, Vec x) -> None:
        """Solve Lx = b, given a factored matrix A = LU.

        Neighborwise collective.

        Parameters
        ----------
        b
            The right-hand side vector.
        x
            The output solution vector.

        See Also
        --------
        petsc.MatForwardSolve

        """
        CHKERR(MatForwardSolve(self.mat, b.vec, x.vec))

    def solveBackward(self, Vec b, Vec x) -> None:
        """Solve Ux=b, given a factored matrix A=LU.

        Neighborwise collective.

        Parameters
        ----------
        b
            The right-hand side vector.
        x
            The output solution vector.

        See Also
        --------
        petsc.MatBackwardSolve

        """
        CHKERR(MatBackwardSolve(self.mat, b.vec, x.vec))

    def solve(self, Vec b, Vec x) -> None:
        """Solve Ax=b, given a factored matrix.

        Neighborwise collective.

        The vectors ``b`` and ``x`` cannot be the same.
        Most users should employ the `KSP` interface for linear solvers instead
        of working directly with matrix algebra routines.

        Parameters
        ----------
        b
            The right-hand side vector.
        x
            The output solution vector, must be different than ``b``.

        See Also
        --------
        KSP.create, solveTranspose, petsc.MatSolve

        """
        CHKERR(MatSolve(self.mat, b.vec, x.vec))

    def solveTranspose(self, Vec b, Vec x) -> None:
        """Solve Aᵀx=b, given a factored matrix.

        Neighborwise collective.

        The vectors ``b`` and ``x`` cannot be the same.

        Parameters
        ----------
        b
            The right-hand side vector.
        x
            The output solution vector, must be different than ``b``.

        See Also
        --------
        KSP.create, petsc.MatSolve, petsc.MatSolveTranspose

        """
        CHKERR(MatSolveTranspose(self.mat, b.vec, x.vec))

    def solveAdd(self, Vec b, Vec y, Vec x) -> None:
        """Solve x=y+A⁻¹b, given a factored matrix.

        Neighborwise collective.

        The vectors ``b`` and ``x`` cannot be the same.

        Parameters
        ----------
        b
            The right-hand side vector.
        y
            The vector to be added
        x
            The output solution vector, must be different than ``b``.

        See Also
        --------
        KSP.create, petsc.MatSolve, petsc.MatSolveAdd

        """
        CHKERR(MatSolveAdd(self.mat, b.vec, y.vec, x.vec))

    def solveTransposeAdd(self, Vec b, Vec y, Vec x) -> None:
        """Solve x=y+A⁻ᵀb, given a factored matrix.

        Neighborwise collective.

        The vectors ``b`` and ``x`` cannot be the same.

        Parameters
        ----------
        b
            The right-hand side vector.
        y
            The vector to be added
        x
            The output solution vector, must be different than ``b``.

        See Also
        --------
        KSP.create, petsc.MatSolve, petsc.MatSolveTransposeAdd

        """
        CHKERR(MatSolveTransposeAdd(self.mat, b.vec, y.vec, x.vec))

    def matSolve(self, Mat B, Mat X) -> None:
        """Solve AX=B, given a factored matrix A.

        Neighborwise collective.

        Parameters
        ----------
        B
            The right-hand side matrix of type `Type.DENSE`. Can be of type
            `Type.AIJ` if using MUMPS.
        X
            The output solution matrix.

        See Also
        --------
        KSP.create, petsc.MatMatSolve

        """
        CHKERR(MatMatSolve(self.mat, B.mat, X.mat))

    # dense matrices

    def setDenseLDA(self, lda: int) -> None:
        """Set the leading dimension of the array used by the dense matrix.

        Not collective.

        Parameters
        ----------
        lda
            The leading dimension.

        See Also
        --------
        petsc.MatDenseSetLDA

        """
        cdef PetscInt _ilda = asInt(lda)
        CHKERR(MatDenseSetLDA(self.mat, _ilda))

    def getDenseLDA(self) -> int:
        """Return the leading dimension of the array used by the dense matrix.

        Not collective.

        See Also
        --------
        petsc.MatDenseGetLDA

        """
        cdef PetscInt lda=0
        CHKERR(MatDenseGetLDA(self.mat, &lda))
        return toInt(lda)

    def getDenseArray(self, readonly: bool = False) -> ArrayScalar:
        """Return the array where the data is stored.

        Not collective.

        Parameters
        ----------
        readonly
            Enable to obtain a read only array.

        See Also
        --------
        petsc.MatDenseGetArrayRead, petsc.MatDenseGetArray

        """
        cdef PetscInt m=0, N=0, lda=0
        cdef PetscScalar *data = NULL
        CHKERR(MatGetLocalSize(self.mat, &m, NULL))
        CHKERR(MatGetSize(self.mat, NULL, &N))
        CHKERR(MatDenseGetLDA(self.mat, &lda))
        if readonly:
            CHKERR(MatDenseGetArrayRead(self.mat, <const PetscScalar**>&data))
        else:
            CHKERR(MatDenseGetArray(self.mat, &data))
        cdef int typenum = NPY_PETSC_SCALAR
        cdef int itemsize = <int>sizeof(PetscScalar)
        cdef int flags = NPY_ARRAY_FARRAY_RO if readonly else NPY_ARRAY_FARRAY
        cdef npy_intp dims[2], strides[2]
        dims[0] = <npy_intp>m; strides[0] = <npy_intp>sizeof(PetscScalar)
        dims[1] = <npy_intp>N; strides[1] = <npy_intp>(lda*sizeof(PetscScalar))
        cdef ndarray array = PyArray_New(<PyTypeObject*>ndarray, 2,
                                         dims, typenum, strides,
                                         data, itemsize, flags, NULL)
        Py_INCREF(<PyObject*>self)
        PyArray_SetBaseObject(array, self)
        if readonly:
            CHKERR(MatDenseRestoreArrayRead(self.mat, <const PetscScalar**>&data))
        else:
            CHKERR(MatDenseRestoreArray(self.mat, &data))
        return array

    def getDenseLocalMatrix(self) -> Mat:
        """Return the local part of the dense matrix.

        Not collective.

        See Also
        --------
        petsc.MatDenseGetLocalMatrix

        """
        cdef Mat mat = type(self)()
        CHKERR(MatDenseGetLocalMatrix(self.mat, &mat.mat))
        CHKERR(PetscINCREF(mat.obj))
        return mat

    def getDenseSubMatrix(self,
                          rbegin: int = DECIDE,
                          rend: int = DECIDE,
                          cbegin: int = DECIDE,
                          cend: int = DECIDE) -> Mat:
        """Get access to a submatrix of a `Type.DENSE` matrix.

        Collective.

        Parameters
        ----------
        rbegin
            the first global row index.
        rend
            the global row index past the last one.
        cbegin
            the first global column index.
        cend
            the global column index past the last one.

        See Also
        --------
        restoreDenseSubMatrix, petsc.MatDenseGetSubMatrix

        """
        cdef Mat mat = type(self)()
        cdef PetscInt crbegin = asInt(rbegin)
        cdef PetscInt crend = asInt(rend)
        cdef PetscInt ccbegin = asInt(cbegin)
        cdef PetscInt ccend = asInt(cend)
        CHKERR(MatDenseGetSubMatrix(self.mat, crbegin, crend, ccbegin, ccend, &mat.mat))
        CHKERR(PetscINCREF(mat.obj))
        return mat

    def restoreDenseSubMatrix(self, Mat mat) -> None:
        """Restore access to a submatrix of a `Type.DENSE` matrix.

        Collective.

        Parameters
        ----------
        mat
            the matrix obtained from `getDenseSubMatrix`.

        See Also
        --------
        getDenseSubMatrix, petsc.MatDenseRestoreSubMatrix

        """
        cdef PetscMat v = mat.mat
        CHKERR(MatDenseRestoreSubMatrix(self.mat, &v))
        CHKERR(PetscCLEAR(mat.obj))

    def getDenseColumnVec(self, i: int, mode: AccessModeSpec = 'rw') -> Vec:
        """Return the iᵗʰ column vector of the dense matrix.

        Collective.

        Parameters
        ----------
        i
            The column index to access.
        mode
            The access type of the vector to be returned.

        See Also
        --------
        restoreDenseColumnVec, petsc.MatDenseGetColumnVec
        petsc.MatDenseGetColumnVecRead, petsc.MatDenseGetColumnVecWrite

        """
        if mode is None: mode = 'rw'
        if mode not in ['rw', 'r', 'w']:
            raise ValueError("Invalid mode: expected 'rw', 'r', or 'w'")
        cdef Vec v = Vec()
        cdef PetscInt _i = asInt(i)
        if mode == 'rw':
            CHKERR(MatDenseGetColumnVec(self.mat, _i, &v.vec))
        elif mode == 'r':
            CHKERR(MatDenseGetColumnVecRead(self.mat, _i, &v.vec))
        else:
            CHKERR(MatDenseGetColumnVecWrite(self.mat, _i, &v.vec))
        CHKERR(PetscINCREF(v.obj))
        return v

    def restoreDenseColumnVec(self, i: int, mode: AccessModeSpec = 'rw', Vec V=None) -> None:
        """Restore the iᵗʰ column vector of the dense matrix.

        Collective.

        Parameters
        ----------
        i
            The column index to be restored.
        mode
            The access type of the vector to be restored.
        V
            The vector obtained from calling `getDenseColumnVec`.

        See Also
        --------
        getDenseColumnVec, petsc.MatDenseRestoreColumnVec
        petsc.MatDenseRestoreColumnVecRead, petsc.MatDenseRestoreColumnVecWrite

        """
        cdef PetscVec v = NULL
        if V is not None:
            v = V.vec
        cdef PetscInt _i = asInt(i)
        if mode == 'rw':
            CHKERR(MatDenseRestoreColumnVec(self.mat, _i, &v))
        elif mode == 'r':
            CHKERR(MatDenseRestoreColumnVecRead(self.mat, _i, &v))
        else:
            CHKERR(MatDenseRestoreColumnVecWrite(self.mat, _i, &v))
        if V is not None:
            CHKERR(PetscCLEAR(V.obj))

    # Composite

    def addCompositeMat(self, Mat mat) -> None:
        """Add a matrix to a `Type.COMPOSITE` matrix.

        Collective.

        Parameters
        ----------
        mat
            The matrix to add.

        See Also
        --------
        createComposite, petsc.MatCompositeAddMat

        """
        CHKERR(MatCompositeAddMat(self.mat, mat.mat))

    def setCompositeType(self, ctype: CompositeType) -> None:
        """Set whether a `Type.COMPOSITE` matrix is a sum or a product.

        Logically collective.

        Parameters
        ----------
        ctype
            The composite type.

        See Also
        --------
        getCompositeType, petsc.MatCompositeSetType

        """
        cdef PetscMatCompositeType cval = ctype
        CHKERR(MatCompositeSetType(self.mat, cval))

    def getCompositeType(self) -> CompositeType:
        """Return whether a `Type.COMPOSITE` matrix is a sum or a product.

        Not collective.

        See Also
        --------
        setCompositeType, petsc.MatCompositeGetType

        """
        cdef PetscMatCompositeType cval = MAT_COMPOSITE_ADDITIVE
        CHKERR(MatCompositeGetType(self.mat, &cval))
        return self.CompositeType(<int>cval)

    def getCompositeMats(self) -> list[Mat]:
        """Return the matrices held by a `Type.COMPOSITE` matrix.

        Not collective.

        See Also
        --------
        createComposite, petsc.MatCompositeGetNumberMat
        petsc.MatCompositeGetMat

        """
        cdef PetscInt i, n = 0
        cdef Mat mat
        CHKERR(MatCompositeGetNumberMat(self.mat, &n))
        mats = []
        for i from 0 <= i < n:
            mat = Mat()
            CHKERR(MatCompositeGetMat(self.mat, i, &mat.mat))
            CHKERR(PetscINCREF(mat.obj))
            mats.append(mat)
        return mats

    # Nest

    def getNestSize(self) -> tuple[int, int]:
        """Return the number of rows and columns of the matrix.

        Not collective.

        See Also
        --------
        petsc.MatNestGetSize

        """
        cdef PetscInt nrows = 0, ncols = 0
        CHKERR(MatNestGetSize(self.mat, &nrows, &ncols))
        return toInt(nrows), toInt(ncols)

    def getNestISs(self) -> tuple[list[IS], list[IS]]:
        """Return the index sets representing the row and column spaces.

        Not collective.

        See Also
        --------
        petsc.MatNestGetISs

        """
        cdef PetscInt nrows = 0, ncols = 0
        cdef PetscIS *cisrows = NULL
        cdef PetscIS *ciscols = NULL
        CHKERR(MatNestGetSize(self.mat, &nrows, &ncols))
        cdef object unusedr = oarray_p(empty_p(nrows), NULL, <void**>&cisrows)
        cdef object unusedc = oarray_p(empty_p(ncols), NULL, <void**>&ciscols)
        CHKERR(MatNestGetISs(self.mat, cisrows, ciscols))
        isetsrows = [ref_IS(cisrows[i]) for i from 0 <= i < nrows]
        isetscols = [ref_IS(ciscols[i]) for i from 0 <= i < ncols]
        return isetsrows, isetscols

    def getNestLocalISs(self) -> tuple[list[IS], list[IS]]:
        """Return the local index sets representing the row and column spaces.

        Not collective.

        See Also
        --------
        petsc.MatNestGetLocalISs

        """
        cdef PetscInt nrows = 0, ncols = 0
        cdef PetscIS *cisrows = NULL
        cdef PetscIS *ciscols = NULL
        CHKERR(MatNestGetSize(self.mat, &nrows, &ncols))
        cdef object unusedr = oarray_p(empty_p(nrows), NULL, <void**>&cisrows)
        cdef object unusedc = oarray_p(empty_p(ncols), NULL, <void**>&ciscols)
        CHKERR(MatNestGetLocalISs(self.mat, cisrows, ciscols))
        isetsrows = [ref_IS(cisrows[i]) for i from 0 <= i < nrows]
        isetscols = [ref_IS(ciscols[i]) for i from 0 <= i < ncols]
        return isetsrows, isetscols

    def getNestSubMatrix(self, i: int, j: int) -> Mat:
        """Return a single submatrix.

        Not collective.

        Parameters
        ----------
        i
            The first index of the matrix within the nesting.
        j
            The second index of the matrix within the nesting.

        See Also
        --------
        petsc.MatNestGetSubMat

        """
        cdef Mat submat = Mat()
        cdef PetscInt idxm = asInt(i)
        cdef PetscInt jdxm = asInt(j)
        CHKERR(MatNestGetSubMat(self.mat, idxm, jdxm, &submat.mat))
        CHKERR(PetscINCREF(submat.obj))
        return submat

    def createNestFromMultipleShifts(
        self,
        Mat K,
        sigma: Sequence[Scalar],
        sigma_imaginary: Sequence[Scalar] | None = None,
        Mat M: Mat | None = None,
        explicit: bool | None = None,
        structure: Structure | None = None) -> Self:
        """Create a `Type.NEST` matrix representing a family of shifted matrices.

        Collective.

        Parameters
        ----------
        K
            The first `Mat` (stiffness) forming the shifted matrices.
        sigma
            List of shifts.
        sigma_imaginary
            Imaginary parts of the shifts in case petsc4py works with
            real scalars and complex-conjugate pairs of shifts are wanted.
        M
            The second `Mat` (mass) forming the shifted matrices (`None`
            means identity).
        explicit
            Whether the shifted matrices should be built explicitly or not.
        structure
            `Structure` flag.

        See Also
        --------
        createVecNestFromMultipleShifts, petsc.MatCreateNestFromMultipleShifts
        petsc.MATNEST

        """
        cdef PetscMat newmat = NULL
        cdef PetscMat Kmat = K.mat
        cdef PetscInt ns = 0
        cdef PetscScalar *s = NULL
        sigma = iarray_s(sigma, &ns, &s)
        cdef PetscInt nc = 0
        cdef PetscScalar *si = NULL
        if sigma_imaginary is not None:
            sigma_imaginary = iarray_s(sigma_imaginary, &nc, &si)
            if nc != ns:
                raise ValueError("sigma and sigma_imaginary have different length")
        cdef PetscMat Mmat = M.mat if M is not None else <PetscMat>NULL
        cdef PetscBool expl = asBool(explicit)
        cdef PetscMatStructure flag = matstructure(structure)
        CHKERR(MatCreateNestFromMultipleShifts(Kmat, ns, s, si, Mmat, expl, flag, &newmat))
        CHKERR(PetscCLEAR(self.obj)); self.mat = newmat
        return self

    def createVecNestFromMultipleShifts(self, Vec v: Vec | None = None) -> Vec:
        """Create a `Vec.Type.NEST` for a `Mat` from `createNestFromMultipleShifts`.

        Collective.

        Parameters
        ----------
        v
            An optional vector that will be inserted in all subvectors of the
            result.

        See Also
        --------
        createNestFromMultipleShifts, petsc.MatCreateVecNestFromMultipleShifts

        """
        cdef Vec vout = Vec()
        cdef PetscVec vvec = v.vec if v is not None else <PetscVec>NULL
        CHKERR(MatCreateVecNestFromMultipleShifts(self.mat, vvec, &vout.vec))
        return vout

    # DM

    def getDM(self) -> DM:
        """Return the DM defining the data layout of the matrix.

        Not collective.

        See Also
        --------
        petsc.MatGetDM

        """
        cdef PetscDM newdm = NULL
        CHKERR(MatGetDM(self.mat, &newdm))
        cdef DM dm = subtype_DM(newdm)()
        dm.dm = newdm
        CHKERR(PetscINCREF(dm.obj))
        return dm

    def setDM(self, DM dm) -> None:
        """Set the DM defining the data layout of the matrix.

        Not collective.

        Parameters
        ----------
        dm
            The `DM`.

        See Also
        --------
        petsc.MatSetDM

        """
        CHKERR(MatSetDM(self.mat, dm.dm))

    #

    property sizes:
        """Matrix local and global sizes."""
        def __get__(self) -> tuple[tuple[int, int], tuple[int, int]]:
            return self.getSizes()

        def __set__(self, value):
            self.setSizes(value)

    property size:
        """Matrix global size."""
        def __get__(self) -> tuple[int, int]:
            return self.getSize()

    property local_size:
        """Matrix local size."""
        def __get__(self) -> int:
            return self.getLocalSize()

    property block_size:
        """Matrix block size."""
        def __get__(self) -> int:
            return self.getBlockSize()

    property block_sizes:
        """Matrix row and column block sizes."""
        def __get__(self) -> tuple[int, int]:
            return self.getBlockSizes()

    property owner_range:
        """Matrix local row range."""
        def __get__(self) -> tuple[int, int]:
            return self.getOwnershipRange()

    property owner_ranges:
        """Matrix row ranges."""
        def __get__(self) -> ArrayInt:
            return self.getOwnershipRanges()

    #

    property assembled:
        """The boolean flag indicating if the matrix is assembled."""
        def __get__(self) -> bool:
            return self.isAssembled()
    property symmetric:
        """The boolean flag indicating if the matrix is symmetric."""
        def __get__(self) -> bool:
            return self.isSymmetric()
    property hermitian:
        """The boolean flag indicating if the matrix is Hermitian."""
        def __get__(self) -> bool:
            return self.isHermitian()
    property structsymm:
        """The boolean flag indicating if the matrix is structurally symmetric."""
        def __get__(self) -> bool:
            return self.isStructurallySymmetric()

    def __dlpack__(
        self,
        stream: int | None = None,
        *,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        dlpack_check_export(self, dl_device, copy)
        return self.toDLPack('rw', stream, max_version=max_version)

    def __dlpack_device__(self):
        return mat_get_dlpack_device(self)

    def toDLPack(
        self,
        mode: AccessModeSpec = 'rw',
        stream: int | None = None,
        *,
        max_version: tuple[int, int] | None = None,
    ) -> Any:
        """Return a DLPack `PyCapsule` wrapping the matrix data.

        Collective.

        Parameters
        ----------
        mode
            Access mode for the matrix.
        stream
            Consumer stream, with the same values as `Vec.toDLPack`.
            `None` selects the default stream and ``-1`` disables
            synchronization.
        max_version
            Maximum DLPack version supported by the consumer, with the same
            meaning as in `Vec.toDLPack`.

        Notes
        -----
        The consumer must respect the access mode. The array remains acquired
        until the consumer and all views sharing its storage are released.
        For writable access, release all such views before reading or modifying
        the matrix through PETSc. For read-only access, do not modify the
        matrix while a consumer holds the array. Complete asynchronous consumer
        operations before releasing the last view. Deleting an unconsumed
        capsule also restores its array.

        Versioned capsules record read-only access in their flags. Legacy
        capsules cannot represent this restriction. Data is exported on its
        existing device; explicit copies and cross-device exports are not
        provided by this interface. The ``__dlpack__`` protocol accepts
        ``copy=None`` or ``copy=False`` and ``dl_device=None`` or the
        device returned by ``__dlpack_device__``.

        GPU exports wait for the current PETSc device context unless
        ``stream=-1``. In that case, any required CPU-to-GPU copy is queued on
        that context, and the caller must order consumer work after it.
        Keep the host storage unchanged until the copy completes. Host memory
        exports accept only `None`. Exports from GPU matrices bound to the
        CPU also wait for pending device-to-host copies.

        Do not transpose the matrix, change its type, leading dimension or CPU
        binding, or replace its storage while an exported array is held. The
        export keeps the underlying PETSc matrix alive even if its Python
        wrapper is destroyed.

        Keep the current PETSc context on the device owning the matrix's
        storage. When switching contexts on that device, use
        `DeviceContext.waitFor` to order previously submitted PETSc work
        before exporting it.

        See Also
        --------
        createWithDLPack, Vec.toDLPack

        """
        cdef bint versioned = dlpack_versioned(max_version)
        return _Mat_DLPackBuffer(self, mode, stream).to_capsule(versioned)

# --------------------------------------------------------------------

cdef class NullSpace(Object):
    """Nullspace object.

    See Also
    --------
    petsc.MatNullSpace

    """
    #

    def __cinit__(self):
        self.obj  = <PetscObject*> &self.nsp
        self.nsp = NULL

    def __call__(self, vec):
        self.remove(vec)

    #

    def view(self, Viewer viewer=None) -> None:
        """View the null space.

        Collective.

        Parameters
        ----------
        viewer
            A `Viewer` instance or `None` for the default viewer.

        See Also
        --------
        Viewer, petsc.MatNullSpaceView

        """
        cdef PetscViewer vwr = NULL
        if viewer is not None: vwr = viewer.vwr
        CHKERR(MatNullSpaceView(self.nsp, vwr))

    def load(self, Viewer viewer) -> Self:
        """Load a null space.

        Collective.

        Parameters
        ----------
        viewer
            A binary `Viewer`.

        See Also
        --------
        view, petsc.MatNullSpaceLoad

        """
        cdef PetscNullSpace newnsp = NULL
        CHKERR(MatNullSpaceLoad(viewer.vwr, &newnsp))
        CHKERR(PetscCLEAR(self.obj)); self.nsp = newnsp
        return self

    def destroy(self) -> Self:
        """Destroy the null space.

        Collective.

        See Also
        --------
        create, petsc.MatNullSpaceDestroy

        """
        CHKERR(MatNullSpaceDestroy(&self.nsp))
        return self

    def create(
        self,
        constant: bool = False,
        vectors: Sequence[Vec] = (),
        comm=None) -> Self:
        """Create the null space.

        Collective.

        Parameters
        ----------
        constant
            A flag to indicate the null space contains the constant vector.
        vectors
            The sequence of vectors that span the null space.
        comm
            MPI communicator, defaults to `Sys.getDefaultComm`.

        See Also
        --------
        destroy, petsc.MatNullSpaceCreate

        """
        cdef MPI_Comm ccomm = def_Comm(comm, PETSC_COMM_DEFAULT)
        cdef PetscBool has_const = PETSC_FALSE
        if constant: has_const = PETSC_TRUE
        cdef PetscInt i = 0, nv = <PetscInt>len(vectors)
        cdef PetscVec *v = NULL
        cdef object unused2 = oarray_p(empty_p(nv), NULL, <void**>&v)
        for i from 0 <= i < nv:
            v[i] = (<Vec?>(vectors[<Py_ssize_t>i])).vec
        cdef PetscNullSpace newnsp = NULL
        CHKERR(MatNullSpaceCreate(ccomm, has_const, nv, v, &newnsp))
        CHKERR(PetscCLEAR(self.obj)); self.nsp = newnsp
        return self

    def createRigidBody(self, Vec coords) -> Self:
        """Create rigid body modes from coordinates.

        Collective.

        Parameters
        ----------
        coords
            The block coordinates of each node.
            Requires the block size to have been set.

        See Also
        --------
        petsc.MatNullSpaceCreateRigidBody

        """
        cdef PetscNullSpace newnsp = NULL
        CHKERR(MatNullSpaceCreateRigidBody(coords.vec, &newnsp))
        CHKERR(PetscCLEAR(self.obj)); self.nsp = newnsp
        return self

    def setFunction(
        self,
        function: MatNullFunction,
        args: tuple[Any, ...] | None = None,
        kargs: dict[str, Any] | None = None) -> None:
        """Set the callback to remove the nullspace.

        Logically collective.

        Parameters
        ----------
        function
            The callback.
        args
            Positional arguments for the callback.
        kargs
            Keyword arguments for the callback.

        See Also
        --------
        getFunction, petsc.MatNullSpaceSetFunction

        """
        if function is not None:
            CHKERR(MatNullSpaceSetFunction(
                    self.nsp, NullSpace_Function, NULL))
            if args is None: args = ()
            if kargs is None: kargs = {}
            self.set_attr('__function__', (function, args, kargs))
        else:
            CHKERR(MatNullSpaceSetFunction(self.nsp, NULL, NULL))
            self.set_attr('__function__', None)
    #

    def hasConstant(self) -> bool:
        """Return whether the null space contains the constant.

        Not collective.

        See Also
        --------
        petsc.MatNullSpaceGetVecs

        """
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatNullSpaceGetVecs(self.nsp, &flag, NULL, NULL))
        return toBool(flag)

    def getVecs(self) -> list[Vec]:
        """Return the vectors defining the null space.

        Not collective.

        See Also
        --------
        petsc.MatNullSpaceGetVecs

        """
        cdef PetscInt i = 0, nv = 0
        cdef const PetscVec *v = NULL
        CHKERR(MatNullSpaceGetVecs(self.nsp, NULL, &nv, &v))
        cdef Vec vec = None
        cdef list vectors = []
        for i from 0 <= i < nv:
            vec = Vec()
            vec.vec = v[i]
            CHKERR(PetscINCREF(vec.obj))
            vectors.append(vec)
        return vectors

    def getFunction(self) -> MatNullFunction:
        """Return the callback to remove the nullspace.

        Not collective.

        See Also
        --------
        setFunction

        """
        return self.get_attr('__function__')

    #

    def remove(self, Vec vec) -> None:
        """Remove all components of a null space from a vector.

        Collective.

        Parameters
        ----------
        vec
            The vector from which the null space is removed.

        See Also
        --------
        petsc.MatNullSpaceRemove

        """
        CHKERR(MatNullSpaceRemove(self.nsp, vec.vec))

    def test(self, Mat mat) -> bool:
        """Return if the claimed null space is valid for a matrix.

        Collective.

        Parameters
        ----------
        mat
            The matrix to check.

        See Also
        --------
        petsc.MatNullSpaceTest

        """
        cdef PetscBool flag = PETSC_FALSE
        CHKERR(MatNullSpaceTest(self.nsp, mat.mat, &flag))
        return toBool(flag)

# --------------------------------------------------------------------

del MatType
del MatOption
del MatAssemblyType
del MatInfoType
del MatStructure
del MatDuplicateOption
del MatOrderingType
del MatSolverType
del MatFactorShiftType
del MatSORType
del MatCompositeType
del MatMFFDType
del MatMFFDStencil

# --------------------------------------------------------------------
