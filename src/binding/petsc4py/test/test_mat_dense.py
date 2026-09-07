from petsc4py import PETSc
import unittest
import importlib
import weakref

import numpy as np
from dlpack_utils import (
    DLPackProducer,
    export_dlpack,
    get_managed_tensor,
    get_tensor,
    release_capsule,
)


def mkdata(comm, m, N, bs):
    start = m * comm.rank
    end = start + m
    idt = PETSc.IntType
    sdt = PETSc.ScalarType
    rows = np.array(range(start, end), dtype=idt)
    cols = np.array(range(N), dtype=idt)
    vals = np.array(range(m * N * bs * bs), dtype=sdt)
    vals.shape = (-1, bs, bs)
    return rows, cols, vals


class BaseTestMatAnyDense:
    COMM = PETSc.COMM_NULL
    GRID = 0, 0
    BSIZE = None
    TYPE = PETSc.Mat.Type.DENSE

    def setUp(self):
        COMM = self.COMM
        GM, GN = self.GRID
        BS = self.BSIZE  # or 1

        self.A = PETSc.Mat().create(comm=COMM)
        bs = BS or 1
        m, N = GM, GN
        rowsz = (m * bs, None)
        colsz = (None, N * bs)
        self.A.setSizes([rowsz, colsz], BS)
        self.A.setType(self.TYPE)

    def tearDown(self):
        self.A.destroy()
        self.A = None
        PETSc.garbage_cleanup()

    def testSetValues(self):
        self._preallocate()
        r, c, v = self._set_values()
        self.A.assemble()
        self._chk_array(self.A, r, c, v)
        r, c, v = self._set_values()
        self.A.assemble()
        self._chk_array(self.A, r, c, v)

    def testGetDiagonalBlock(self):
        self._preallocate()
        self._set_values()
        self.A.assemble()
        M, N = self.A.getSize()
        # only for square matrices
        if M != N:
            return
        B = self.A.getDiagonalBlock()
        self.assertEqual(self.A.getLocalSize(), B.getSize())
        B.destroy()

    def testNorm(self):
        self._preallocate()
        self._set_values()
        self.A.assemble()
        a1 = self.A.norm(PETSc.NormType.NORM_1)
        ai = self.A.norm(PETSc.NormType.NORM_INFINITY)
        aa1 = self.A.normApproximate(PETSc.NormType.NORM_1)
        aai = self.A.normApproximate(PETSc.NormType.NORM_INFINITY)
        if self.A.comm.size == 1:
            a2 = self.A.norm(PETSc.NormType.NORM_2)
            aa2 = self.A.normApproximate(PETSc.NormType.NORM_2)
        self.assertAlmostEqual(a1, aa1, places=2)
        self.assertAlmostEqual(ai, aai, places=2)
        if self.A.comm.size == 1:
            self.assertAlmostEqual(a2, aa2, places=2)

    def testSubMatrix(self):
        self._preallocate()
        self._set_values()
        self.A.assemble()
        B = self.A.getDenseSubMatrix()
        X = B.copy()
        self.A.restoreDenseSubMatrix(B)
        self.assertTrue(self.A.equal(X))
        X.destroy()
        M, N = self.A.getSize()
        rst = min(1, M)
        cst = min(2, N)
        ren = min(3, M)
        cen = min(5, N)
        B = self.A.getDenseSubMatrix(rst, ren, cst, cen)
        self.assertTrue(B.getSize(), (ren - rst, cen - cst))
        self.A.restoreDenseSubMatrix(B)
        self.assertFalse(B)
        B = self.A.getDenseSubMatrix(cbegin=cst, rbegin=rst, cend=cen, rend=ren)
        self.assertTrue(B.getSize(), (ren - rst, cen - cst))
        self.A.restoreDenseSubMatrix(B)
        self.assertFalse(B)

    def testColumnVec(self):
        self._preallocate()
        self._set_values()
        self.A.assemble()
        x = self.A.createVecLeft()
        x.setRandom()
        for i in range(self.A.getSize()[1]):
            c = self.A.getDenseColumnVec(i)
            x.copy(c)
            self.A.restoreDenseColumnVec(i, V=c)
            self.assertFalse(c)
            c = self.A.getDenseColumnVec(i, 'r')
            self.assertTrue(x.equal(c))
            self.A.restoreDenseColumnVec(i, 'r', c)
            self.assertFalse(c)
            c = self.A.getDenseColumnVec(i, 'w')
            c.set(0)
            self.A.restoreDenseColumnVec(i, 'w', c)
            self.assertFalse(c)
            if i > 0:
                c = self.A.getDenseColumnVec(i - 1, mode='r')
                self.assertEqual(c.norm(), 0)
                self.A.restoreDenseColumnVec(i - 1, V=c, mode='r')
                self.assertFalse(c)
        x.destroy()

    def testCreateTranspose(self):
        self._preallocate()
        self._set_values()
        self.A.assemble()
        A = self.A
        AT = PETSc.Mat().createTranspose(A)
        x, y = A.createVecs()
        xt, yt = AT.createVecs()

        y.setRandom()
        A.multTranspose(y, x)
        y.copy(xt)
        AT.mult(xt, yt)
        self.assertTrue(yt.equal(x))

        x.setRandom()
        A.mult(x, y)
        x.copy(yt)
        AT.multTranspose(yt, xt)
        self.assertTrue(xt.equal(y))

        underlyingA = AT.getTransposeMat()
        self.assertTrue(underlyingA.equal(A))

    def testADot(self):
        self._preallocate()
        self._set_values()
        self.A.assemble()
        x, y = self.A.createVecs()
        x.setRandom()
        y.setRandom()
        adot = self.A.aDot(x, y)
        expected = (self.A @ x).dot(y)
        self.assertAlmostEqual(adot, expected)
        x.destroy()
        y.destroy()

    def testANorm(self):
        self._preallocate()
        self._set_values()
        self.A.assemble()
        M, N = self.A.getSize()
        # only for square matrices
        if M != N:
            return
        # A = A^H A + I (ensures hermitian positive definite)
        self.A = self.A.hermitianTranspose(PETSc.Mat()) @ self.A
        self.A.shift(1.0)
        self.A.setOption(PETSc.Mat.Option.HERMITIAN, True)
        x, _ = self.A.createVecs()
        x.setRandom()
        norm = self.A.aNorm(x)
        expected = np.sqrt((self.A @ x).dot(x))
        self.assertAlmostEqual(norm, expected, places=2)
        x.destroy()

    def _preallocate(self):
        self.A.setPreallocationDense(None)

    def _set_values(self):
        COMM = self.COMM
        GM, GN = self.GRID
        BS = self.BSIZE or 1
        rows, cols, vals = mkdata(COMM, GM, GN, BS)
        setvalues = self.A.setValues if not self.BSIZE else self.A.setValuesBlocked
        setvalues(rows, cols, vals)
        return rows, cols, vals

    def _chk_bs(self, A, bs):
        self.assertEqual(A.getBlockSize(), bs or 1)

    def _chk_array(self, A, r, c, v):
        return  # XXX
        vals = self.A.getValues(r, c)
        vals.shape = v.shape
        self.assertTrue(np.allclose(vals, v))


# -- Dense ---------------------


class BaseTestMatDense(BaseTestMatAnyDense, unittest.TestCase):
    COMM = PETSc.COMM_WORLD
    GRID = 0, 0
    BSIZE = None


class TestMatDLPack(unittest.TestCase):
    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testImportLayouts(self):
        for comm in (PETSc.COMM_SELF, PETSc.COMM_WORLD):
            for rows, columns, padding in (
                (2, 3, 0),
                (2, 3, 2),
                (1, 3, 0),
                (3, 1, 0),
                (0, 3, 0),
                (2, 0, 0),
                (0, 0, 0),
            ):
                for version in (None, (1, 0)):
                    with self.subTest(
                        size=comm.size,
                        shape=(rows, columns),
                        padding=padding,
                        version=version,
                    ):
                        storage = np.arange(
                            (rows + padding) * columns, dtype=PETSc.ScalarType
                        ).reshape((rows + padding, columns), order='F')
                        values = storage[:rows]
                        capsule = export_dlpack(values, max_version=version)
                        A = PETSc.Mat().createWithDLPack(capsule, comm=comm)
                        self.assertEqual(A.getSize(), (rows * comm.size, columns))
                        array = np.from_dlpack(A)
                        np.testing.assert_array_equal(array, values)
                        if rows and columns:
                            self.assertEqual(array.ctypes.data, values.ctypes.data)
                            self.assertEqual(A.getDenseLDA(), rows + padding)
                        del array
                        A.scale(2)
                        np.testing.assert_array_equal(A.getDenseArray(), values)
                        np.testing.assert_array_equal(
                            values,
                            2
                            * np.arange(storage.size, dtype=PETSc.ScalarType).reshape(
                                storage.shape, order='F'
                            )[:rows],
                        )
                        A.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testImportObject(self):
        comm = PETSc.COMM_WORLD
        rows = comm.rank + 1
        values = np.ones((rows, 3), dtype=PETSc.ScalarType, order='F')
        producer = DLPackProducer(values)
        A = PETSc.Mat().createWithDLPack(producer, comm=comm)
        self.assertIsNone(producer.stream)
        self.assertEqual(producer.max_version, (1, 0))
        x, y = A.createVecs()
        x.set(2)
        A.mult(x, y)
        np.testing.assert_array_equal(y.getArray(readonly=True), 6)
        for value in (2, 3):
            state = A.stateGet()
            consumer = PETSc.Mat().createWithDLPack(A, comm=comm)
            consumer.scale(value)
            consumer.destroy()
            self.assertGreater(A.stateGet(), state)
        np.testing.assert_array_equal(values, 6)
        x.destroy()
        y.destroy()
        A.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testImportEmptyRank(self):
        comm = PETSc.COMM_WORLD
        rows = 0 if comm.rank == 0 else 2
        values = np.ones((rows, 3), dtype=PETSc.ScalarType, order='F')
        A = PETSc.Mat().createWithDLPack(values, comm=comm)
        x, y = A.createVecs()
        x.set(2)
        A.mult(x, y)
        np.testing.assert_array_equal(y.getArray(readonly=True), np.full(rows, 6))
        x.destroy()
        y.destroy()
        A.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testImportByteOffset(self):
        for version in (None, (1, 0)):
            with self.subTest(version=version):
                storage = np.arange(12, dtype=PETSc.ScalarType).reshape(
                    (4, 3), order='F'
                )
                values = storage[1:3]
                expected = values.copy()
                capsule = export_dlpack(values, max_version=version)
                tensor = get_tensor(capsule)
                tensor.data = storage.ctypes.data
                tensor.byte_offset = storage.itemsize
                A = PETSc.Mat().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
                np.testing.assert_array_equal(A.getDenseArray(), expected)
                A.scale(2)
                np.testing.assert_array_equal(values, 2 * expected)
                np.testing.assert_array_equal(storage[0], [0, 4, 8])
                np.testing.assert_array_equal(storage[3], [3, 7, 11])
                A.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testImportLifetime(self):
        for version in (None, (1, 0)):
            with self.subTest(version=version):
                values = np.ones((2, 3), dtype=PETSc.ScalarType, order='F')
                reference = weakref.ref(values)
                capsule = export_dlpack(values, max_version=version)
                A = PETSc.Mat().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
                array = np.from_dlpack(A)
                alias = array[:, 1:]
                del values, array
                A.destroy()
                self.assertIsNotNone(reference())
                np.testing.assert_array_equal(alias, 1)
                del alias
                self.assertIsNone(reference())
                del capsule

    def testVersioned(self):
        for rows in (0, 2):
            values = np.ones((rows, 3), dtype=PETSc.ScalarType, order='F')
            A = PETSc.Mat().createDense((rows, 3), array=values, comm=PETSc.COMM_SELF)
            for mode in ('r', 'w', 'rw'):
                with self.subTest(rows=rows, mode=mode):
                    capsule = (
                        A.__dlpack__(
                            max_version=(1, 0),
                            copy=False,
                            dl_device=A.__dlpack_device__(),
                        )
                        if mode == 'rw'
                        else A.toDLPack(mode, max_version=(1, 0))
                    )
                    managed = get_managed_tensor(capsule)
                    self.assertEqual(
                        (managed.version.major, managed.version.minor), (1, 0)
                    )
                    self.assertEqual(managed.flags, int(mode == 'r'))
                    tensor = managed.dl_tensor
                    self.assertEqual(tuple(tensor.shape[:2]), (rows, 3))
                    self.assertEqual(tuple(tensor.strides[:2]), (1, A.getDenseLDA()))
                    if not rows:
                        self.assertIsNone(tensor.data)
                    del capsule
            A.destroy()

    def testNativeRelease(self):
        values = np.ones((2, 3), dtype=PETSc.ScalarType, order='F')
        A = PETSc.Mat().createDense((2, 3), array=values, comm=PETSc.COMM_SELF)
        for version in (None, (1, 0)):
            for mode in ('r', 'rw'):
                with self.subTest(version=version, mode=mode):
                    capsule = A.toDLPack(mode, max_version=version)
                    state = A.stateGet()
                    self.assertEqual(A.getRefCount(), 2)
                    release_capsule(capsule)
                    self.assertEqual(A.getRefCount(), 1)
                    if mode == 'r':
                        self.assertEqual(A.stateGet(), state)
                    else:
                        self.assertGreater(A.stateGet(), state)
                    np.testing.assert_array_equal(A.getDenseArray(readonly=True), 1)
                    del capsule
        A.destroy()

    def testWrites(self):
        for mode in ('r', 'w', 'rw'):
            with self.subTest(mode=mode):
                values = np.ones((2, 3), dtype=PETSc.ScalarType, order='F')
                A = PETSc.Mat().createDense((2, 3), array=values, comm=PETSc.COMM_SELF)
                for value in (2, 3):
                    consumer = PETSc.Mat().createWithDLPack(
                        A.toDLPack(mode), comm=PETSc.COMM_SELF
                    )
                    tensor = consumer.getDenseArray(readonly=mode == 'r')
                    del consumer
                    alias = tensor.T
                    state = A.stateGet()
                    del tensor
                    self.assertEqual(A.stateGet(), state)
                    if mode != 'r':
                        alias.fill(value)
                    del alias
                    if mode == 'r':
                        self.assertEqual(A.stateGet(), state)
                    else:
                        self.assertGreater(A.stateGet(), state)
                    expected = 1 if mode == 'r' else value
                    np.testing.assert_array_equal(
                        A.getDenseArray(), np.full((2, 3), expected)
                    )
                A.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testLifetime(self):
        values = np.arange(6, dtype=PETSc.ScalarType)
        reference = weakref.ref(values)
        A = PETSc.Mat().createDense((2, 3), array=values, comm=PETSc.COMM_SELF)
        array = np.from_dlpack(A)
        alias = array[:, 1:]
        del values, array
        A.destroy()
        self.assertIsNotNone(reference())
        np.testing.assert_array_equal(alias, [[2, 4], [3, 5]])
        del alias
        self.assertIsNone(reference())

    def testUnconsumedCapsule(self):
        A = PETSc.Mat().createDense((2, 3), comm=PETSc.COMM_SELF)
        A.setUp()
        for mode in ('r', 'rw'):
            with self.subTest(mode=mode):
                capsule = A.toDLPack(mode)
                state = A.stateGet()
                del capsule
                if mode == 'r':
                    self.assertEqual(A.stateGet(), state)
                else:
                    self.assertGreater(A.stateGet(), state)
        A.destroy()

    @unittest.skipUnless(
        PETSc.Sys.hasExternalPackage('cuda'), 'PETSc was built without CUDA'
    )
    def testCUDAWrites(self):
        try:
            cp = importlib.import_module('cupy')
        except ImportError:
            self.skipTest('CuPy is not available')
        for comm in (PETSc.COMM_SELF, PETSc.COMM_WORLD):
            for mode in ('r', 'w', 'rw'):
                with self.subTest(size=comm.size, mode=mode):
                    values = np.ones(6, dtype=PETSc.ScalarType)
                    A = PETSc.Mat().createDenseCUDA(
                        [(2, None), 3], array=values, comm=comm
                    )
                    for value in (2, 3):
                        A.getDenseArray().copy()
                        with cp.cuda.Stream(non_blocking=True) as stream:
                            tensor = cp.from_dlpack(A.toDLPack(mode, stream.ptr))
                            alias = tensor.T
                            state = A.stateGet()
                            del tensor
                            self.assertEqual(A.stateGet(), state)
                            if mode != 'r':
                                alias.fill(value)
                            stream.synchronize()
                        del alias
                        expected = 1 if mode == 'r' else value
                        np.testing.assert_array_equal(
                            A.getDenseArray(), np.full((2, 3), expected)
                        )
                        np.testing.assert_allclose(
                            A.norm(PETSc.NormType.FROBENIUS),
                            expected * (6 * comm.size) ** 0.5,
                            rtol=10 * np.finfo(PETSc.RealType).eps,
                        )
                    A.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDistributedEmpty(self):
        comm = PETSc.COMM_WORLD
        rows = 0 if comm.rank == 0 else 2
        source = np.arange(rows * 3, dtype=PETSc.ScalarType).reshape(
            (rows, 3), order='F'
        )
        A = PETSc.Mat().createDense(((rows, None), (None, 3)), array=source, comm=comm)
        array = np.from_dlpack(A)
        np.testing.assert_array_equal(array, source)
        self.assertEqual(array.shape, (rows, 3))
        del array
        A.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testTranspose(self):
        values = np.arange(6, dtype=PETSc.ScalarType).reshape((2, 3), order='F')
        A = PETSc.Mat().createDense((2, 3), array=values, comm=PETSc.COMM_SELF)
        array = np.from_dlpack(A)
        np.testing.assert_array_equal(array, values)
        del array
        expected = values.T.copy()
        A.transpose()
        array = np.from_dlpack(A)
        np.testing.assert_array_equal(array, expected)
        del array
        A.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testLDA(self):
        storage = np.arange(12, dtype=PETSc.ScalarType)
        A = PETSc.Mat().createDense((2, 3), array=storage[:6], comm=PETSc.COMM_SELF)
        array = np.from_dlpack(A)
        self.assertEqual(array.strides, (storage.itemsize, 2 * storage.itemsize))
        del array
        A.setDenseLDA(4)
        array = np.from_dlpack(A)
        np.testing.assert_array_equal(array, storage.reshape((4, 3), order='F')[:2])
        self.assertEqual(array.strides, (storage.itemsize, 4 * storage.itemsize))
        del array
        A.destroy()

    @unittest.skipUnless(
        PETSc.Sys.hasExternalPackage('cuda'), 'PETSc was built without CUDA'
    )
    def testCUDA(self):
        try:
            cp = importlib.import_module('cupy')
        except ImportError:
            self.skipTest('CuPy is not available')
        for comm in (PETSc.COMM_SELF, PETSc.COMM_WORLD):
            with self.subTest(size=comm.size):
                values = np.arange(6, dtype=PETSc.ScalarType)
                A = PETSc.Mat().createDenseCUDA([(2, None), 3], array=values, comm=comm)
                self.assertEqual(A.__dlpack_device__(), (2, cp.cuda.Device().id))
                with cp.cuda.Stream(non_blocking=True) as stream:
                    array = cp.from_dlpack(A)
                    actual = array.copy()
                    stream.synchronize()
                np.testing.assert_array_equal(
                    cp.asnumpy(actual), values.reshape((2, 3), order='F')
                )
                del array
                A.bindToCPU(True)
                self.assertEqual(A.__dlpack_device__(), (1, 0))
                array = np.from_dlpack(A)
                np.testing.assert_array_equal(array, values.reshape((2, 3), order='F'))
                del array
                A.bindToCPU(False)
                self.assertEqual(A.__dlpack_device__(), (2, cp.cuda.Device().id))
                A.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDtype(self):
        A = PETSc.Mat().createDense((2, 3), comm=PETSc.COMM_SELF)
        A.setUp()
        array = np.from_dlpack(A)
        self.assertEqual(array.dtype, np.dtype(PETSc.ScalarType))
        del array
        A.destroy()

    def testHostStream(self):
        A = PETSc.Mat().createDense((2, 3), comm=PETSc.COMM_SELF)
        A.setUp()
        A.getDenseArray()[:] = 3
        capsule = A.__dlpack__(stream=None)
        consumer = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
        np.testing.assert_array_equal(consumer.getArray(readonly=True), 3)
        consumer.destroy()
        del capsule
        A.destroy()


# -- Seq Dense --


class TestMatSeqDense(BaseTestMatDense):
    COMM = PETSc.COMM_SELF
    TYPE = PETSc.Mat.Type.SEQDENSE


class TestMatSeqDense_G23(TestMatSeqDense):
    GRID = 2, 3


class TestMatSeqDense_G45(TestMatSeqDense):
    GRID = 4, 5


class TestMatSeqDense_G77(TestMatSeqDense):
    GRID = 7, 7


class TestMatSeqDense_G89(TestMatSeqDense):
    GRID = 8, 9


# -- MPI Dense --


class TestMatMPIDense(BaseTestMatDense):
    COMM = PETSc.COMM_WORLD
    TYPE = PETSc.Mat.Type.MPIDENSE


class TestMatMPIDense_G23(TestMatMPIDense):
    GRID = 2, 3


class TestMatMPIDense_G45(TestMatMPIDense):
    GRID = 4, 5


class TestMatMPIDense_G77(TestMatMPIDense):
    GRID = 7, 7


class TestMatMPIDense_G89(TestMatMPIDense):
    GRID = 8, 9


# -- Dense + Block ---------------


class BaseTestMatDense_B(BaseTestMatAnyDense, unittest.TestCase):
    COMM = PETSc.COMM_WORLD
    GRID = 0, 0
    BSIZE = 1

    def _preallocate(self):
        # self.A.setBlockSize(self.BSIZE)
        self.A.setPreallocationDense(None)
        # self.A.setBlockSize(self.BSIZE)
        self._chk_bs(self.A, self.BSIZE)


# -- Seq Dense + Block --


class TestMatSeqDense_B(BaseTestMatDense_B):
    COMM = PETSc.COMM_SELF
    TYPE = PETSc.Mat.Type.SEQDENSE


# bs = 1
class TestMatSeqDense_B_G23(TestMatSeqDense_B):
    GRID = 2, 3


class TestMatSeqDense_B_G45(TestMatSeqDense_B):
    GRID = 4, 5


class TestMatSeqDense_B_G89(TestMatSeqDense_B):
    GRID = 8, 9


# bs = 2
class TestMatSeqDense_B_G23_B2(TestMatSeqDense_B_G23):
    BSIZE = 2


class TestMatSeqDense_B_G45_B2(TestMatSeqDense_B_G45):
    BSIZE = 2


class TestMatSeqDense_B_G89_B2(TestMatSeqDense_B_G89):
    BSIZE = 2


# bs = 3
class TestMatSeqDense_B_G23_B3(TestMatSeqDense_B_G23):
    BSIZE = 3


class TestMatSeqDense_B_G45_B3(TestMatSeqDense_B_G45):
    BSIZE = 3


class TestMatSeqDense_B_G89_B3(TestMatSeqDense_B_G89):
    BSIZE = 3


# bs = 4
class TestMatSeqDense_B_G23_B4(TestMatSeqDense_B_G23):
    BSIZE = 4


class TestMatSeqDense_B_G45_B4(TestMatSeqDense_B_G45):
    BSIZE = 4


class TestMatSeqDense_B_G89_B4(TestMatSeqDense_B_G89):
    BSIZE = 4


# bs = 5
class TestMatSeqDense_B_G23_B5(TestMatSeqDense_B_G23):
    BSIZE = 5


class TestMatSeqDense_B_G45_B5(TestMatSeqDense_B_G45):
    BSIZE = 5


class TestMatSeqDense_B_G89_B5(TestMatSeqDense_B_G89):
    BSIZE = 5


# -- MPI Dense + Block --


class TestMatMPIDense_B(BaseTestMatDense_B):
    COMM = PETSc.COMM_WORLD
    TYPE = PETSc.Mat.Type.MPIDENSE


# bs = 1
class TestMatMPIDense_B_G23(TestMatMPIDense_B):
    GRID = 2, 3


class TestMatMPIDense_B_G45(TestMatMPIDense_B):
    GRID = 4, 5


class TestMatMPIDense_B_G77(TestMatMPIDense_B):
    GRID = 7, 7


class TestMatMPIDense_B_G89(TestMatMPIDense_B):
    GRID = 8, 9


# bs = 2
class TestMatMPIDense_B_G23_B2(TestMatMPIDense_B_G23):
    BSIZE = 2


class TestMatMPIDense_B_G45_B2(TestMatMPIDense_B_G45):
    BSIZE = 2


class TestMatMPIDense_B_G77_B2(TestMatMPIDense_B_G77):
    BSIZE = 2


class TestMatMPIDense_B_G89_B2(TestMatMPIDense_B_G89):
    BSIZE = 2


# bs = 3
class TestMatMPIDense_B_G23_B3(TestMatMPIDense_B_G23):
    BSIZE = 3


class TestMatMPIDense_B_G45_B3(TestMatMPIDense_B_G45):
    BSIZE = 3


class TestMatMPIDense_B_G77_B3(TestMatMPIDense_B_G77):
    BSIZE = 3


class TestMatMPIDense_B_G89_B3(TestMatMPIDense_B_G89):
    BSIZE = 3


# bs = 4
class TestMatMPIDense_B_G23_B4(TestMatMPIDense_B_G23):
    BSIZE = 4


class TestMatMPIDense_B_G45_B4(TestMatMPIDense_B_G45):
    BSIZE = 4


class TestMatMPIDense_B_G77_B4(TestMatMPIDense_B_G77):
    BSIZE = 4


class TestMatMPIDense_B_G89_B4(TestMatMPIDense_B_G89):
    BSIZE = 4


# bs = 5
class TestMatMPIDense_B_G23_B5(TestMatMPIDense_B_G23):
    BSIZE = 5


class TestMatMPIDense_B_G45_B5(TestMatMPIDense_B_G45):
    BSIZE = 5


class TestMatMPIDense_B_G77_B5(TestMatMPIDense_B_G77):
    BSIZE = 5


class TestMatMPIDense_B_G89_B5(TestMatMPIDense_B_G89):
    BSIZE = 5


class TestMatDenseCUDAConstructor(unittest.TestCase):
    @unittest.skipUnless(
        PETSc.Sys.hasExternalPackage('cuda'), 'PETSc was built without CUDA'
    )
    def testCreateWithHostArray(self):
        for comm in (PETSc.COMM_SELF, PETSc.COMM_WORLD):
            for recreate in (False, True):
                with self.subTest(size=comm.size, recreate=recreate):
                    A = PETSc.Mat()
                    try:
                        if recreate:
                            A.createDense([1, 1], comm=PETSc.COMM_SELF)
                        array = np.arange(6, dtype=PETSc.ScalarType)
                        array_ref = weakref.ref(array)
                        A.createDenseCUDA([(2, None), 3], array=array, comm=comm)
                        self.assertEqual(A.getSize(), (2 * comm.size, 3))
                        self.assertIs(A.getDict()['__array__'], array)
                        del array
                        self.assertIsNotNone(array_ref())
                        np.testing.assert_array_equal(
                            A.getDenseArray(), np.arange(6).reshape((2, 3), order='F')
                        )
                    finally:
                        A.destroy()
                    self.assertIsNone(array_ref())


# -----

if __name__ == '__main__':
    unittest.main()
