from petsc4py import PETSc
import ctypes
import unittest
import importlib
import weakref
import numpy as np
from math import sqrt
from dlpack_utils import (
    DLPackProducer,
    export_dlpack,
    get_managed_tensor,
    release_capsule,
)
from dlpack_utils import get_tensor as _get_dlpack_tensor

# --------------------------------------------------------------------


class DLPackArray:
    missing = object()

    def __init__(self, array):
        self.array = array
        self.stream = self.missing

    def __dlpack_device__(self):
        return self.array.__dlpack_device__()

    def __dlpack__(self, *, stream=missing):
        self.stream = stream
        return self.array.__dlpack__()


class BaseTestVec:
    COMM = None
    TYPE = None

    def setUp(self):
        v = PETSc.Vec()
        v.create(self.COMM)
        v.setSizes(100)
        v.setType(self.TYPE)
        self.vec = v

    def tearDown(self):
        self.vec.destroy()
        self.vec = None
        PETSc.garbage_cleanup()

    def testDuplicate(self):
        self.vec.set(1)
        vec = self.vec.duplicate()
        self.assertFalse(self.vec.equal(vec))
        self.assertEqual(self.vec.sizes, vec.sizes)
        del vec

    def testCopy(self):
        self.vec.set(1)
        vec = self.vec.duplicate()
        self.vec.copy(vec)
        self.assertTrue(self.vec.equal(vec))
        del vec

    def testDot(self):
        self.vec.set(1)
        d = self.vec.dot(self.vec)
        self.assertAlmostEqual(abs(d), self.vec.getSize())
        self.vec.dotBegin(self.vec)
        d = self.vec.dotEnd(self.vec)
        self.assertAlmostEqual(abs(d), self.vec.getSize())
        self.vec.tDotBegin(self.vec)
        d = self.vec.tDotEnd(self.vec)
        self.assertAlmostEqual(abs(d), self.vec.getSize())
        d, n2 = self.vec.dotNorm2(self.vec)
        self.assertAlmostEqual(abs(d), self.vec.getSize())
        self.assertAlmostEqual(n2, self.vec.getSize())

    def testStrideNorm(self):
        self.vec.setBlockSize(1)
        self.vec.set(3)
        size = self.vec.getSize()
        for norm_type, expected in (
            (PETSc.NormType.NORM_1, 3 * size),
            (PETSc.NormType.NORM_2, 3 * sqrt(size)),
            (PETSc.NormType.NORM_INFINITY, 3),
        ):
            with self.subTest(norm_type=norm_type):
                result = self.vec.strideNorm(0, norm_type)
                self.assertIsInstance(result, float)
                self.assertAlmostEqual(result, expected)
        with self.assertRaises(PETSc.Error):
            self.vec.strideNorm(0, PETSc.NormType.NORM_1_AND_2)

    def testNorm(self):
        self.vec.set(1)
        n1 = self.vec.norm(PETSc.NormType.NORM_1)
        n2 = self.vec.norm(PETSc.NormType.NORM_2)
        ni = self.vec.norm(PETSc.NormType.NORM_INFINITY)
        self.assertAlmostEqual(n1, self.vec.getSize())
        self.assertAlmostEqual(n2, sqrt(self.vec.getSize()))
        self.assertAlmostEqual(n2, self.vec.norm())
        self.assertAlmostEqual(ni, 1.0)
        self.vec.normBegin(PETSc.NormType.NORM_1)
        nn1 = self.vec.normEnd(PETSc.NormType.NORM_1)
        self.assertAlmostEqual(nn1, n1)
        self.vec.normBegin()
        nn2 = self.vec.normEnd()
        self.assertAlmostEqual(nn2, n2)
        self.vec.normBegin(PETSc.NormType.NORM_INFINITY)
        nni = self.vec.normEnd(PETSc.NormType.NORM_INFINITY)
        self.assertAlmostEqual(nni, ni)

    def testNormalize(self):
        self.vec.set(1)
        n2 = self.vec.normalize()
        self.assertAlmostEqual(n2, sqrt(self.vec.getSize()))
        self.assertAlmostEqual(1, self.vec.norm())

    def testSumMinMax(self):
        self.vec.set(1)
        self.assertEqual(self.vec.sum(), self.vec.getSize())
        self.vec.set(-7)
        self.assertEqual(self.vec.min()[1], -7)
        self.vec.set(10)
        self.assertEqual(self.vec.max()[1], 10)

    def testSwap(self):
        v1 = self.vec
        v2 = v1.duplicate()
        v1.set(1)
        v2.set(2)
        v1.swap(v2)
        idx, _ = self.vec.getOwnershipRange()
        self.assertEqual(v1[idx], 2)
        self.assertEqual(v2[idx], 1)

    def testBsize(self):
        self.vec.setBlockSize(1)
        self.assertEqual(self.vec.getBlockSize(), 1)
        self.vec.setBlockSize(1)

    def testGetSetVals(self):
        start, end = self.vec.getOwnershipRange()
        self.vec[start] = -7
        self.vec[end - 1] = -7
        self.vec.assemble()
        self.assertEqual(self.vec[start], -7)
        self.assertEqual(self.vec[end - 1], -7)
        for i in range(start, end):
            self.vec[i] = i
        self.vec.assemble()
        values = [self.vec[i] for i in range(start, end)]
        self.assertEqual(values, list(range(start, end)))
        sz = self.vec.getSize()
        self.assertEqual(self.vec.sum(), (sz - 1) / 2.0 * sz)

    def testGetSetValsBlocked(self):
        return
        lsize, gsize = self.vec.getSizes()
        start, _end = self.vec.getOwnershipRange()
        bsizes = list(range(1, lsize + 1))
        nblocks = list(range(1, lsize + 1))
        compat = [
            (bs, nb)
            for bs in bsizes
            if not (gsize % bs or lsize % bs)
            for nb in nblocks
            if bs * nb <= lsize
        ]
        for bsize, nblock in compat:
            self.vec.setBlockSize(bsize)
            bindex = [start // bsize + i for i in range(nblock)]
            bvalue = [float(i) for i in range(nblock * bsize)]
            self.vec.setValuesBlocked(bindex, bvalue)
            self.vec.assemble()
            index = [start + i for i in range(nblock * bsize)]
            value = self.vec.getValues(index)
            self.assertEqual(bvalue, list(value))

    def testGetSetArray(self):
        self.vec.set(1)
        arr0 = self.vec.getArray().copy()
        self.assertEqual(arr0.sum(), self.vec.getLocalSize())
        arr0 = self.vec.getArray().copy()
        self.vec.setRandom()
        arr1 = self.vec.getArray().copy()
        self.vec.setArray(arr1)
        arr1 = self.vec.getArray().copy()
        arr2 = self.vec.getArray().copy()
        self.assertTrue((arr1 == arr2).all())

        refs = self.vec.getRefCount()
        arr3 = np.asarray(self.vec)
        self.assertEqual(self.vec.getRefCount(), refs + 1)
        self.assertTrue((arr1 == arr3).all())
        arr3[:] = 0
        self.assertAlmostEqual(abs(self.vec.sum()), 0)
        self.assertEqual(self.vec.max()[1], 0)
        self.assertEqual(self.vec.min()[1], 0)
        self.vec.set(1)
        self.assertAlmostEqual(abs(arr3.sum()), self.vec.getLocalSize())
        self.assertEqual(arr3.min(), 1)
        self.assertEqual(arr3.max(), 1)
        del arr3
        self.assertEqual(self.vec.getRefCount(), refs)

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackDtype(self):
        self.vec.set(1)
        array = np.from_dlpack(self.vec)
        self.assertEqual(array.dtype, np.dtype(PETSc.ScalarType))

    def testDLPackHostStream(self):
        self.vec.set(3)
        capsule = self.vec.__dlpack__(stream=None)
        consumer = PETSc.Vec().createWithDLPack(capsule, comm=self.COMM)
        np.testing.assert_array_equal(consumer.getArray(readonly=True), 3)
        consumer.destroy()
        del capsule

    def testPlaceArray(self):
        self.vec.set(1)
        array = self.vec.getArray().copy()
        self.vec.placeArray(array)
        array[:] = 2
        self.assertAlmostEqual(abs(self.vec.sum()), 2 * self.vec.getSize())
        self.vec.resetArray()
        self.assertAlmostEqual(abs(self.vec.sum()), self.vec.getSize())

    def testLocalVector(self):
        rank = self.vec.getComm().Get_rank()
        self.vec.getArray()[:] = rank + 1
        ln = self.vec.getLocalSize()
        lvec = self.vec.createLocalVector()
        self.vec.getLocalVector(lvec)
        self.assertEqual(abs(lvec.sum()), (rank + 1) * ln)
        self.vec.restoreLocalVector(lvec)
        self.vec.getLocalVector(lvec, readonly=True)
        self.assertEqual(abs(lvec.sum()), (rank + 1) * ln)
        self.vec.restoreLocalVector(lvec, readonly=True)
        lvec.destroy()

    def testSetOption(self):
        opt1 = PETSc.Vec.Option.IGNORE_OFF_PROC_ENTRIES
        opt2 = PETSc.Vec.Option.IGNORE_NEGATIVE_INDICES
        for opt in [opt1, opt2] * 2:
            for flag in [True, False] * 2:
                self.vec.setOption(opt, flag)

    def testGetSetItem(self):
        v = self.vec
        w = v.duplicate()
        v[...] = 7
        self.assertEqual(v.max()[1], 7)
        self.assertEqual(v.min()[1], 7)
        v.setRandom()
        w[...] = v
        self.assertTrue(w.equal(v))
        v.setRandom()
        w[...] = v.getArray()
        self.assertTrue(w.equal(v))
        s, e = v.getOwnershipRange()
        v.setRandom()
        w[s:e] = v.getArray().copy()
        w.assemble()
        self.assertTrue(w.equal(v))
        w1, v1 = w[s], v[s]
        w2, v2 = w[e - 1], v[e - 1]
        self.assertEqual(w1, v1)
        self.assertEqual(w2, v2)

    def testMAXPY(self):
        y = self.vec
        y.set(1)
        x = [y.copy() for _ in range(3)]
        a = [1] * len(x)
        y.maxpy(a, x)
        z = y.duplicate()
        z.set(len(x) + 1)
        self.assertTrue(y.equal(z))

    def testBinOp(self):
        x = self.vec
        x.set(1)
        n = x.getSize()
        y = 2 + 2 * x + 1 - x * 3 - 1
        self.assertEqual(y.min()[1], 1)
        self.assertEqual(y.max()[1], 1)
        z = (4 * x) / (2 * y)
        self.assertEqual(z.min()[1], 2)
        self.assertEqual(z.max()[1], 2)
        z = z / 2
        self.assertEqual(z.min()[1], 1)
        self.assertEqual(z.max()[1], 1)
        s = (+x) @ (-y)
        self.assertEqual(s, -n)
        M, N = n, 2 * n
        A = PETSc.Mat().createDense((M, N), comm=self.COMM)
        A.setUp()
        rs, re = A.getOwnershipRange()
        cs, ce = A.getOwnershipRangeColumn()
        a, b = 3, 5
        for i in range(rs, re):
            for j in range(N):
                A[i, j] = a * i + b * j
        A.assemble()
        y = x @ A
        self.assertEqual(y.getSize(), N)
        for i in range(cs, ce):
            self.assertEqual(y[i], a * M * (M - 1) / 2 + b * i * M)
        y.set(1)
        z = A @ y
        self.assertEqual(z.getSize(), M)
        for i in range(rs, re):
            self.assertEqual(z[i], b * N * (N - 1) / 2 + a * i * N)

    def testConcatenate(self):
        x = self.vec
        y = x.duplicate()
        x.set(1)
        y.set(2)
        z, _index_ises = PETSc.Vec.concatenate([x, y])
        self.assertEqual(z.getSize(), x.getSize() + y.getSize())
        self.assertEqual(z.min()[1], x.min()[1])
        self.assertEqual(z.max()[1], y.max()[1])
        start, end = z.getOwnershipRange()
        expected = np.where(np.arange(start, end) < x.getSize(), 1, 2)
        np.testing.assert_allclose(z.getArray(), expected)

    def testMean(self):
        x = self.vec
        start, end = x.getOwnershipRange()
        x.getArray()[:] = np.arange(start, end)
        self.assertAlmostEqual(x.mean(), (x.getSize() - 1) / 2)


# --------------------------------------------------------------------


class TestVecSeq(BaseTestVec, unittest.TestCase):
    COMM = PETSc.COMM_SELF
    TYPE = PETSc.Vec.Type.SEQ


class TestVecMPI(BaseTestVec, unittest.TestCase):
    COMM = PETSc.COMM_WORLD
    TYPE = PETSc.Vec.Type.MPI


class TestVecShared(BaseTestVec, unittest.TestCase):
    if PETSc.COMM_WORLD.getSize() == 1:
        TYPE = PETSc.Vec.Type.SHARED
    else:
        TYPE = PETSc.Vec.Type.MPI
    COMM = PETSc.COMM_WORLD


# --------------------------------------------------------------------


class TestVecWithArray(unittest.TestCase):
    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackVersioned(self):
        for shape in ((), (0,), (2, 3)):
            with self.subTest(shape=shape):
                source = np.ones(shape, dtype=PETSc.ScalarType)
                producer = DLPackProducer(source)
                vec = PETSc.Vec().createWithDLPack(producer, comm=PETSc.COMM_SELF)
                self.assertEqual(producer.max_version, (1, 0))
                self.assertIsNone(producer.stream)
                for mode in ('r', 'w', 'rw'):
                    for version in ((0, 8), (1, 0), (1, 3), (2, 0)):
                        capsule = (
                            vec.__dlpack__(
                                max_version=version,
                                copy=False,
                                dl_device=vec.__dlpack_device__(),
                            )
                            if mode == 'rw'
                            else vec.toDLPack(mode, max_version=version)
                        )
                        managed = get_managed_tensor(capsule)
                        if version >= (1, 0):
                            self.assertEqual(managed.version.major, 1)
                            self.assertEqual(managed.version.minor, 0)
                            self.assertEqual(managed.flags, int(mode == 'r'))
                        tensor = managed.dl_tensor
                        self.assertEqual(tensor.ndim, len(shape))
                        self.assertEqual(tuple(tensor.shape[: len(shape)]), shape)
                        if not source.size:
                            self.assertIsNone(tensor.data)
                        del capsule
                vec.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackVersionedLifetime(self):
        source = np.ones(4, dtype=PETSc.ScalarType)
        reference = weakref.ref(source)
        capsule = export_dlpack(source, max_version=(1, 0))
        vec = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
        del source
        tensor = np.from_dlpack(vec)
        alias = tensor[1:]
        vec.destroy()
        del tensor
        self.assertIsNotNone(reference())
        np.testing.assert_array_equal(alias, 1)
        del alias
        self.assertIsNone(reference())
        del capsule

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackByteOffset(self):
        for version in (None, (1, 0)):
            with self.subTest(version=version):
                source = np.arange(8, dtype=PETSc.ScalarType)
                capsule = export_dlpack(source[2:], max_version=version)
                tensor = _get_dlpack_tensor(capsule)
                tensor.data -= 2 * source.itemsize
                tensor.byte_offset = 2 * source.itemsize
                vec = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
                np.testing.assert_array_equal(vec.getArray(readonly=True), source[2:])
                vec.scale(2)
                np.testing.assert_array_equal(source[:2], [0, 1])
                np.testing.assert_array_equal(source[2:], 2 * np.arange(2, 8))
                vec.destroy()

    def testDLPackNativeRelease(self):
        vec = PETSc.Vec().createSeq(4, comm=PETSc.COMM_SELF)
        vec.set(3)
        for version in (None, (1, 0)):
            for mode in ('r', 'rw'):
                with self.subTest(version=version, mode=mode):
                    capsule = vec.toDLPack(mode, max_version=version)
                    state = vec.stateGet()
                    self.assertEqual(vec.getRefCount(), 2)
                    release_capsule(capsule)
                    self.assertEqual(vec.getRefCount(), 1)
                    if mode == 'r':
                        self.assertEqual(vec.stateGet(), state)
                    else:
                        self.assertGreater(vec.stateGet(), state)
                    self.assertEqual(vec.norm(), 6)
                    del capsule
        vec.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackAttachFromVec(self):
        values = np.arange(6, dtype=PETSc.ScalarType).reshape(2, 3)
        source = PETSc.Vec().createWithDLPack(values, comm=PETSc.COMM_SELF)
        vec = PETSc.Vec().createSeq(6, comm=PETSc.COMM_SELF)
        vec.attachDLPackInfo(vec=source)
        source.destroy()
        vec.set(5)
        tensor = np.from_dlpack(vec)
        np.testing.assert_array_equal(tensor, np.full((2, 3), 5))
        del tensor
        vec.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackDistributedEmpty(self):
        comm = PETSc.COMM_WORLD
        size = 0 if comm.rank == 0 else 3
        source = np.arange(size, dtype=PETSc.ScalarType)
        vec = PETSc.Vec().createWithDLPack(source, comm=comm)
        array = np.from_dlpack(vec)
        np.testing.assert_array_equal(array, source)
        self.assertEqual(array.size, vec.getLocalSize())
        del array
        consumer = PETSc.Vec().createWithDLPack(vec, comm=PETSc.COMM_SELF)
        consumer.set(2)
        consumer.destroy()
        np.testing.assert_allclose(
            vec.norm(),
            sqrt(12 * (comm.size - 1)),
            rtol=10 * np.finfo(PETSc.RealType).eps,
        )
        vec.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackImportedWrites(self):
        source = np.ones(4, dtype=PETSc.ScalarType)
        vec = PETSc.Vec().createWithDLPack(source, comm=PETSc.COMM_SELF)
        self.assertEqual(vec.norm(), 2)
        for value in (2, 3):
            consumer = PETSc.Vec().createWithDLPack(vec, comm=PETSc.COMM_SELF)
            consumer.set(value)
            consumer.destroy()
            self.assertEqual(vec.norm(), 2 * value)
            np.testing.assert_array_equal(source, [value] * 4)
        vec.destroy()

    def testDLPackExportedWrites(self):
        for mode in ('r', 'w', 'rw'):
            with self.subTest(mode=mode):
                vec = PETSc.Vec().createSeq(4, comm=PETSc.COMM_SELF)
                vec.set(1)
                self.assertEqual(vec.norm(), 2)
                for value in (2, 3):
                    consumer = PETSc.Vec().createWithDLPack(
                        vec.toDLPack(mode), comm=PETSc.COMM_SELF
                    )
                    tensor = consumer.getArray(readonly=mode == 'r')
                    del consumer
                    state = vec.stateGet()
                    alias = tensor[:]
                    del tensor
                    self.assertEqual(vec.stateGet(), state)
                    if mode != 'r':
                        alias.fill(value)
                    del alias
                    if mode == 'r':
                        self.assertEqual(vec.stateGet(), state)
                    else:
                        self.assertGreater(vec.stateGet(), state)
                    expected = 1 if mode == 'r' else value
                    self.assertEqual(vec.norm(), 2 * expected)
                vec.destroy()

    def testDLPackUnconsumedCapsule(self):
        child = PETSc.Vec().createSeq(4, comm=PETSc.COMM_SELF)
        child.set(3)
        vec = PETSc.Vec().createNest([child], comm=PETSc.COMM_SELF)
        for mode in ('r', 'rw'):
            with self.subTest(mode=mode):
                capsule = vec.toDLPack(mode)
                state = vec.stateGet()
                del capsule
                if mode == 'r':
                    self.assertEqual(vec.stateGet(), state)
                else:
                    self.assertGreater(vec.stateGet(), state)
                self.assertEqual(vec.norm(), 6)
        vec.destroy()
        child.destroy()

    @unittest.skipUnless(
        PETSc.Sys.hasExternalPackage('cuda'), 'PETSc was built without CUDA'
    )
    def testDLPackCUDAWrites(self):
        try:
            cp = importlib.import_module('cupy')
        except ImportError:
            self.skipTest('CuPy is not available')
        for comm in (PETSc.COMM_SELF, PETSc.COMM_WORLD):
            for imported in (False, True):
                for mode in ('r', 'w', 'rw'):
                    with self.subTest(size=comm.size, imported=imported, mode=mode):
                        if imported:
                            source = cp.ones(4, dtype=PETSc.ScalarType)
                            vec = PETSc.Vec().createWithDLPack(source, comm=comm)
                        else:
                            vec = PETSc.Vec().create(comm=comm)
                            vec.setSizes((4, None))
                            vec.setType(PETSc.Vec.Type.CUDA)
                            vec.set(1)
                        np.testing.assert_allclose(
                            vec.norm(),
                            sqrt(4 * comm.size),
                            rtol=10 * np.finfo(PETSc.RealType).eps,
                        )
                        for value in (2, 3):
                            vec.getArray(readonly=True).copy()
                            with cp.cuda.Stream(non_blocking=True) as stream:
                                tensor = cp.from_dlpack(vec.toDLPack(mode, stream.ptr))
                                alias = tensor.view()
                                state = vec.stateGet()
                                del tensor
                                self.assertEqual(vec.stateGet(), state)
                                if mode != 'r':
                                    alias.fill(value)
                                stream.synchronize()
                            del alias
                            expected = 1 if mode == 'r' else value
                            np.testing.assert_allclose(
                                vec.norm(),
                                expected * sqrt(4 * comm.size),
                                rtol=10 * np.finfo(PETSc.RealType).eps,
                            )
                            np.testing.assert_array_equal(
                                vec.getArray(readonly=True), [expected] * 4
                            )
                        vec.destroy()

    def testDLPackNestWrites(self):
        comm = PETSc.COMM_WORLD
        child = PETSc.Vec().createMPI((4, None), comm=comm)
        child.set(1)
        vec = PETSc.Vec().createNest([child], comm=comm)
        np.testing.assert_allclose(
            vec.norm(),
            sqrt(4 * comm.size),
            rtol=10 * np.finfo(PETSc.RealType).eps,
        )
        for value in (2, 3):
            capsule = vec.toDLPack()
            tensor = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
            tensor.set(value)
            state = vec.stateGet()
            tensor.destroy()
            self.assertGreater(vec.stateGet(), state)
            np.testing.assert_allclose(
                vec.norm(),
                value * sqrt(4 * comm.size),
                rtol=10 * np.finfo(PETSc.RealType).eps,
            )
            np.testing.assert_array_equal(child.getArray(readonly=True), [value] * 4)
            del capsule
        vec.destroy()
        child.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackPrefix(self):
        source = np.arange(6, dtype=PETSc.ScalarType).reshape(2, 3)
        for size in (0, 3, 6):
            with self.subTest(size=size):
                vec = PETSc.Vec().createWithDLPack(
                    source, size=size, comm=PETSc.COMM_SELF
                )
                consumer = np.from_dlpack(vec)
                expected = source if size == source.size else source.ravel()[:size]
                np.testing.assert_array_equal(consumer, expected)
                del consumer
                vec.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackConsumedCapsuleLifetime(self):
        source = np.arange(6, dtype=PETSc.ScalarType)
        reference = weakref.ref(source)
        capsule = source.__dlpack__()
        vec = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
        del source
        self.assertIsNotNone(reference())
        consumer = np.from_dlpack(vec)
        vec.destroy()
        np.testing.assert_array_equal(consumer, np.arange(6))
        del consumer
        self.assertIsNone(reference())
        del capsule

    def testDLPackNest(self):
        for mode in ('r', 'w', 'rw'):
            with self.subTest(mode=mode):
                left = PETSc.Vec().createSeq(2, comm=PETSc.COMM_SELF)
                right = PETSc.Vec().createSeq(2, comm=PETSc.COMM_SELF)
                left.set(1)
                right.set(2)
                vec = PETSc.Vec().createNest([left, right], comm=PETSc.COMM_SELF)
                capsule = vec.toDLPack(mode)
                consumer = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
                del capsule
                if mode == 'w':
                    consumer.set(3)
                else:
                    np.testing.assert_array_equal(
                        consumer.getArray(readonly=True), [1, 1, 2, 2]
                    )
                    if mode == 'rw':
                        consumer.scale(3)
                consumer.destroy()
                np.testing.assert_array_equal(
                    left.getArray(readonly=True), [1, 1] if mode == 'r' else [3, 3]
                )
                np.testing.assert_array_equal(
                    right.getArray(readonly=True),
                    [2, 2] if mode == 'r' else [3, 3] if mode == 'w' else [6, 6],
                )
                vec.destroy()
                left.destroy()
                right.destroy()

    @unittest.skipUnless(hasattr(np, 'from_dlpack'), 'NumPy has no DLPack support')
    def testDLPackNestLifetime(self):
        left = PETSc.Vec().createSeq(2, comm=PETSc.COMM_SELF)
        right = PETSc.Vec().createSeq(2, comm=PETSc.COMM_SELF)
        left.set(1)
        right.set(2)
        vec = PETSc.Vec().createNest([left, right], comm=PETSc.COMM_SELF)
        consumer = np.from_dlpack(vec)
        vec.destroy()
        left.destroy()
        right.destroy()
        np.testing.assert_array_equal(consumer, [1, 1, 2, 2])
        del consumer
        PETSc.garbage_cleanup()

    def testDLPackNestResize(self):
        large = PETSc.Vec().createSeq(4, comm=PETSc.COMM_SELF)
        small = PETSc.Vec().createSeq(2, comm=PETSc.COMM_SELF)
        small.set(3)
        vec = PETSc.Vec().createNest([large], comm=PETSc.COMM_SELF)
        capsule = vec.toDLPack('r')
        del capsule
        vec.setNestSubVecs([small])
        capsule = vec.toDLPack('rw')
        tensor = _get_dlpack_tensor(capsule)
        self.assertEqual(tensor.ndim, 1)
        self.assertEqual(tensor.shape[0], 2)
        consumer = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
        np.testing.assert_array_equal(consumer.getArray(readonly=True), [3, 3])
        consumer.scale(2)
        consumer.destroy()
        del capsule
        np.testing.assert_array_equal(small.getArray(readonly=True), [6, 6])
        vec.destroy()
        small.destroy()
        large.destroy()

    @unittest.skipUnless(
        hasattr(np.ndarray, '__dlpack__'), 'NumPy has no DLPack support'
    )
    def testCreateWithDLPackLayouts(self):
        for shape in ((), (0,), (2, 0, 3), (2, 3), (1, 2, 1, 3)):
            for order in ('C', 'F'):
                with self.subTest(shape=shape, order=order):
                    source = np.arange(
                        np.prod(shape, dtype=int), dtype=PETSc.ScalarType
                    )
                    source = source.reshape(shape, order=order)
                    vec = PETSc.Vec().createWithDLPack(source, comm=PETSc.COMM_SELF)
                    np.testing.assert_array_equal(
                        vec.getArray(readonly=True), source.ravel(order='K')
                    )
                    exported = np.from_dlpack(vec)
                    self.assertEqual(exported.shape, shape)
                    self.assertEqual(exported.dtype, np.dtype(PETSc.ScalarType))
                    np.testing.assert_array_equal(exported, source)
                    del exported
                    vec.destroy()

    @unittest.skipUnless(
        hasattr(np.ndarray, '__dlpack__'), 'NumPy has no DLPack support'
    )
    def testCreateWithDLPackEmptyNullData(self):
        source = np.empty(0, dtype=PETSc.ScalarType)
        capsule = source.__dlpack__()
        tensor = _get_dlpack_tensor(capsule)
        data = tensor.data
        tensor.data = None
        vec = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
        tensor.data = data
        self.assertEqual(vec.getLocalSize(), 0)
        exported = np.from_dlpack(vec)
        self.assertEqual(exported.shape, (0,))
        del exported
        vec.destroy()

    @unittest.skipUnless(
        hasattr(np.ndarray, '__dlpack__'), 'NumPy has no DLPack support'
    )
    def testDLPackNullStrides(self):
        source = np.arange(6, dtype=PETSc.ScalarType).reshape(2, 3)

        capsule = source.__dlpack__()
        tensor = _get_dlpack_tensor(capsule)
        strides = tensor.strides
        tensor.strides = None
        vec = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
        tensor.strides = strides
        np.testing.assert_array_equal(vec.getArray(), source.ravel())
        vec.destroy()

        capsule = source.__dlpack__()
        tensor = _get_dlpack_tensor(capsule)
        strides = tensor.strides
        tensor.strides = None
        vec = PETSc.Vec().createSeq(6, comm=PETSc.COMM_SELF)
        vec.attachDLPackInfo(dltensor=capsule)
        tensor.strides = strides
        exported = vec.__dlpack__()
        tensor = _get_dlpack_tensor(exported)
        self.assertEqual(tuple(tensor.shape[i] for i in range(2)), (2, 3))
        self.assertEqual(tuple(tensor.strides[i] for i in range(2)), (3, 1))
        del exported
        vec.destroy()

    @unittest.skipUnless(
        hasattr(np.ndarray, '__dlpack__'), 'NumPy has no DLPack support'
    )
    def testAttachDLPackInfoLayouts(self):
        for shape in ((), (0,), (2, 0, 3), (2, 3)):
            for order in ('C', 'F'):
                with self.subTest(shape=shape, order=order):
                    source = np.ones(shape, dtype=PETSc.ScalarType, order=order)
                    vec = PETSc.Vec().createSeq(source.size, comm=PETSc.COMM_SELF)
                    vec.set(3)
                    vec.attachDLPackInfo(dltensor=source.__dlpack__())
                    exported = np.from_dlpack(vec)
                    self.assertEqual(exported.shape, shape)
                    np.testing.assert_array_equal(exported, 3 * source)
                    del exported
                    target = vec.duplicate()
                    target.set(4)
                    target.attachDLPackInfo(vec=vec)
                    exported = np.from_dlpack(target)
                    self.assertEqual(exported.shape, shape)
                    np.testing.assert_array_equal(exported, 4 * source)
                    del exported
                    target.destroy()
                    vec.destroy()

    @unittest.skipUnless(
        hasattr(np.ndarray, '__dlpack__'), 'NumPy has no DLPack support'
    )
    def testDLPackInt64Metadata(self):
        source = np.ones((1, 1), dtype=PETSc.ScalarType)
        for attach in (False, True):
            with self.subTest(attach=attach):
                capsule = source.__dlpack__()
                tensor = _get_dlpack_tensor(capsule)
                strides = tensor.strides
                wide_strides = (ctypes.c_int64 * 2)(1 << 33, 1)
                tensor.strides = wide_strides
                if attach:
                    vec = PETSc.Vec().createSeq(1, comm=PETSc.COMM_SELF)
                    vec.set(1)
                    vec.attachDLPackInfo(dltensor=capsule)
                else:
                    vec = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
                tensor.strides = strides
                exported = vec.toDLPack('r')
                metadata = _get_dlpack_tensor(exported)
                self.assertEqual(tuple(metadata.shape[i] for i in range(2)), (1, 1))
                self.assertEqual(
                    tuple(metadata.strides[i] for i in range(2)), (1 << 33, 1)
                )
                del exported
                np.testing.assert_array_equal(vec.getArray(readonly=True), [1])
                vec.destroy()

    @unittest.skipUnless(
        hasattr(np.ndarray, '__dlpack__'), 'NumPy has no DLPack support'
    )
    def testCreateWithDLPackStream(self):
        source = np.arange(5, dtype=PETSc.ScalarType)
        source_ref = weakref.ref(source)
        array = DLPackArray(source)
        vec = PETSc.Vec().createWithDLPack(array, comm=PETSc.COMM_SELF)
        self.assertIsNone(array.stream)
        del source, array
        self.assertIsNotNone(source_ref())
        np.testing.assert_array_equal(vec.getArray(), np.arange(5))
        vec.destroy()
        self.assertIsNone(source_ref())

    def testCreateSeq(self):
        a = np.zeros(5, dtype=PETSc.ScalarType)

        v1 = PETSc.Vec().createWithArray(a, comm=PETSc.COMM_SELF)
        v2 = PETSc.Vec().createWithArray(a, size=5, comm=PETSc.COMM_SELF)
        v3 = PETSc.Vec().createWithArray(a, size=3, comm=PETSc.COMM_SELF)

        self.assertTrue(v1.size == 5)
        self.assertTrue(v2.size == 5)
        self.assertTrue(v3.size == 3)

        a1 = v1.getDict()['__array__']
        self.assertTrue(a is a1)
        a2 = v2.getDict()['__array__']
        self.assertTrue(a is a2)
        a3 = v3.getDict()['__array__']
        self.assertTrue(a is a3)

    def testCreateMPI(self):
        a = np.zeros(5, dtype=PETSc.ScalarType)

        v1 = PETSc.Vec().createWithArray(a, comm=PETSc.COMM_WORLD)
        v2 = PETSc.Vec().createWithArray(a, size=(5, None), comm=PETSc.COMM_WORLD)
        v3 = PETSc.Vec().createWithArray(a, size=(3, None), comm=PETSc.COMM_WORLD)

        self.assertTrue(v1.local_size == 5)
        self.assertTrue(v2.local_size == 5)
        self.assertTrue(v3.local_size == 3)

        a1 = v1.getDict()['__array__']
        self.assertTrue(a is a1)
        a2 = v2.getDict()['__array__']
        self.assertTrue(a is a2)
        a3 = v3.getDict()['__array__']
        self.assertTrue(a is a3)

    def testSetMPIGhost(self):
        v = PETSc.Vec().create()
        v.setType(PETSc.Vec.Type.MPI)
        v.setSizes((5, None))
        ghosts = [i % v.size for i in range(v.owner_range[1], v.owner_range[1] + 3)]
        v.setMPIGhost(ghosts)
        v.setArray(np.array(range(*v.owner_range), dtype=PETSc.ScalarType))
        v.ghostUpdate()
        with v.localForm() as loc:
            self.assertTrue((loc[0 : v.local_size] == range(*v.owner_range)).all())
            self.assertTrue((loc[v.local_size :] == ghosts).all())

    def testGetGhostIS(self):
        v = PETSc.Vec().create()
        v.setType(PETSc.Vec.Type.MPI)
        v.setSizes((5, None))
        ghosts = [i % v.size for i in range(v.owner_range[1], v.owner_range[1] + 3)]
        v.setMPIGhost(ghosts)
        v.setArray(np.array(range(*v.owner_range), dtype=PETSc.ScalarType))
        v.ghostUpdate()
        self.assertTrue((v.getGhostIS().getIndices() == ghosts).all())


# --------------------------------------------------------------------

if __name__ == '__main__':
    unittest.main()

# --------------------------------------------------------------------
