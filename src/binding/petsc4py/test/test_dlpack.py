from petsc4py import PETSc
import importlib
import weakref
import unittest
from itertools import product
from dlpack_utils import DLPackProducer, export_dlpack, get_tensor

import numpy as np


@unittest.skipUnless(
    PETSc.Sys.hasExternalPackage('cuda') or PETSc.Sys.hasExternalPackage('hip'),
    'PETSc was built without CUDA or HIP',
)
class TestDLPackStreams(unittest.TestCase):
    def setUp(self):
        try:
            self.cp = importlib.import_module('cupy')
        except ImportError:
            self.skipTest('CuPy is not available')
        self.backend = 'hip' if self.cp.cuda.runtime.is_hip else 'cuda'
        if not PETSc.Sys.hasExternalPackage(self.backend):
            self.skipTest('CuPy and PETSc device backends do not match')
        self.saved = PETSc.DeviceContext.getCurrent()
        self.ctx = self.saved.duplicate()
        self.ctx.setStreamType(PETSc.DeviceContext.StreamType.NONBLOCKING)
        self.ctx.setUp()
        PETSc.DeviceContext.setCurrent(self.ctx)
        self.stream = self.currentStream()
        self.delay_ctx = self.ctx.duplicate()
        self.delay_ctx.setUp()
        PETSc.DeviceContext.setCurrent(self.delay_ctx)
        self.delay_stream = self.currentStream()
        PETSc.DeviceContext.setCurrent(self.ctx)

    def tearDown(self):
        self.delay_ctx.synchronize()
        self.ctx.synchronize()
        PETSc.DeviceContext.setCurrent(self.saved)
        self.delay_ctx.destroy()
        self.ctx.destroy()
        self.saved.destroy()

    def currentStream(self):
        producer = DLPackProducer(self.cp.zeros(1, dtype=PETSc.ScalarType))
        vec = PETSc.Vec().createWithDLPack(producer, comm=PETSc.COMM_SELF)
        PETSc.DeviceContext.getCurrent().synchronize()
        vec.destroy()
        return self.cp.cuda.ExternalStream(producer.stream)

    def queueWork(self, stream):
        if stream.ptr == self.stream.ptr:
            self.ctx.delay(0.2)
        else:
            # Delay an external producer without delaying PETSc's consumer stream.
            self.delay_ctx.delay(0.2)
            ready = self.cp.cuda.Event()
            ready.record(self.delay_stream)
            stream.wait_event(ready)

    def createObject(self, kind):
        shape = (32,) if kind == 'vec' else (8, 4)
        # Pinned storage avoids implicit driver staging of pageable host memory.
        memory = self.cp.cuda.alloc_pinned_memory(
            32 * np.dtype(PETSc.ScalarType).itemsize
        )
        host = np.ndarray(shape, dtype=PETSc.ScalarType, buffer=memory, order='F')
        host.fill(1)
        comm = PETSc.COMM_WORLD
        if kind == 'vec':
            obj = PETSc.Vec().createWithArray(host, comm=comm)
            obj.setType(self.backend)
        else:
            obj = PETSc.Mat().createDense(((8, None), (None, 4)), array=host, comm=comm)
            obj.setType('dense' + self.backend)
        obj.scale(2)
        obj.scale(0.5)
        # Allocate device storage before testing whether the handoff waits.
        capsule = obj.toDLPack('r')
        del capsule
        return obj

    def prepareExport(self, obj, host_current):
        if host_current:
            host = obj.getArray() if isinstance(obj, PETSc.Vec) else obj.getDenseArray()
            # A pinned dense host array may still have a device-to-host copy pending.
            self.ctx.synchronize()
            host.fill(3)
            del host
        self.ctx.synchronize()
        self.queueWork(self.stream)
        if not host_current:
            obj.scale(3)
        return not self.ctx.idle()

    def checkExport(self, kind, synchronize, host_states=(False, True)):
        cp = self.cp
        other = cp.cuda.Stream(non_blocking=True)
        if not synchronize:
            consumers = [(-1, other)]
        elif self.backend == 'cuda':
            consumers = [
                (None, cp.cuda.Stream.null),
                (1, cp.cuda.Stream.null),
                (2, cp.cuda.Stream.ptds),
                (other.ptr, other),
            ]
        else:
            consumers = [
                (None, cp.cuda.Stream.null),
                (0, cp.cuda.Stream.null),
                (other.ptr, other),
            ]
        for host_current, mode, (requested, consumer), version in product(
            host_states, ('r', 'w', 'rw'), consumers, (None, (1, 0))
        ):
            with self.subTest(
                host_current=host_current, mode=mode, stream=requested, version=version
            ):
                obj = self.createObject(kind)
                ready = cp.cuda.Event()
                ready.record(self.stream)
                ready.synchronize()
                pending_before = self.prepareExport(obj, host_current)
                capsule = (
                    obj.__dlpack__(
                        stream=requested,
                        max_version=version,
                        copy=False,
                        dl_device=obj.__dlpack_device__(),
                    )
                    if mode == 'rw'
                    else obj.toDLPack(mode, stream=requested, max_version=version)
                )
                pending_after = not self.ctx.idle()
                if not synchronize:
                    # The caller orders even a newly queued CPU-to-GPU copy.
                    ready.record(self.stream)
                    consumer.wait_event(ready)
                with consumer:
                    array = cp.from_dlpack(capsule)
                    if mode == 'w':
                        array.fill(5)
                    elif mode == 'rw':
                        array += 2
                    result = array.copy()
                consumer.synchronize()
                self.stream.synchronize()
                del array, capsule
                self.assertTrue(pending_before)
                if not synchronize:
                    self.assertTrue(pending_after)
                expected = 3 if mode == 'r' else 5
                np.testing.assert_array_equal(result.get(), expected)
                host = (
                    obj.getArray(readonly=True)
                    if kind == 'vec'
                    else obj.getDenseArray(readonly=True)
                )
                self.ctx.synchronize()
                np.testing.assert_array_equal(host, expected)
                del host
                obj.destroy()

    def testVecExport(self):
        self.checkExport('vec', True)

    def testMatExport(self):
        self.checkExport('mat', True)

    def testVecExportNoSync(self):
        self.checkExport('vec', False)

    def testMatExportNoSync(self):
        self.checkExport('mat', False)

    def testCPUExport(self):
        for kind in ('vec', 'mat'):
            with self.subTest(kind=kind):
                obj = self.createObject(kind)
                self.queueWork(self.stream)
                obj.scale(3)
                pending = not self.ctx.idle()
                obj.bindToCPU(True)
                self.assertEqual(obj.__dlpack_device__(), (1, 0))
                array = np.from_dlpack(obj)
                actual = array.copy()
                del array
                self.ctx.synchronize()
                self.assertTrue(pending)
                np.testing.assert_array_equal(actual, 3)
                obj.destroy()

    def testExportNoSyncBarrierContext(self):
        self.ctx.synchronize()
        self.ctx.setStreamType(PETSc.DeviceContext.StreamType.NONBLOCKING_WITH_BARRIER)
        self.stream = self.currentStream()
        for kind in ('vec', 'mat'):
            with self.subTest(kind=kind):
                self.checkExport(kind, False, host_states=(True,))

    def testExportDefaultContext(self):
        previous, previous_stream = self.ctx, self.stream
        default = PETSc.DeviceContext.getDefault()
        default.waitFor(previous)
        PETSc.DeviceContext.setCurrent(default)
        self.ctx, self.stream = default, self.currentStream()
        for kind in ('vec', 'mat'):
            with self.subTest(kind=kind):
                self.checkExport(kind, False, host_states=(True,))
        default.synchronize()
        self.ctx, self.stream = previous, previous_stream
        PETSc.DeviceContext.setCurrent(previous)
        default.destroy()

    def testLifetime(self):
        cp = self.cp
        consumer = cp.cuda.Stream(non_blocking=True)
        for kind, version in product(('vec', 'mat'), (None, (1, 0))):
            with self.subTest(kind=kind, version=version):
                shape = (8,) if kind == 'vec' else (2, 4)
                source = cp.ones(shape, dtype=PETSc.ScalarType, order='F')
                reference = weakref.ref(source)
                capsule = export_dlpack(
                    source, stream=self.stream.ptr, max_version=version
                )
                cls = PETSc.Vec if kind == 'vec' else PETSc.Mat
                obj = cls().createWithDLPack(capsule, comm=PETSc.COMM_SELF)
                obj.scale(3)
                with consumer:
                    tensor = cp.from_dlpack(obj)
                    alias = tensor[1:]
                    del source, tensor
                    obj.destroy()
                    self.assertIsNotNone(reference())
                    alias += 2
                    actual = alias.copy()
                consumer.synchronize()
                np.testing.assert_array_equal(actual.get(), 5)
                del alias
                self.assertIsNone(reference())
                del capsule

    def testRoundTripStreams(self):
        cp = self.cp
        producer_stream = cp.cuda.Stream(non_blocking=True)
        consumer_stream = cp.cuda.Stream(non_blocking=True)
        for kind, export in product(('vec', 'mat'), ('object', None, (1, 0))):
            with self.subTest(kind=kind, export=export):
                shape = (32,) if kind == 'vec' else (4, 8)
                source = cp.zeros(shape, dtype=PETSc.ScalarType)
                if kind == 'mat':
                    source = source.T
                source.fill(7)
                source.fill(0)
                cp.cuda.get_current_stream().synchronize()
                producer = DLPackProducer(source)
                with producer_stream:
                    self.queueWork(producer_stream)
                    source.fill(7)
                    pending = not producer_stream.done
                    cls = PETSc.Vec if kind == 'vec' else PETSc.Mat
                    obj = cls().createWithDLPack(producer, comm=PETSc.COMM_WORLD)
                norm = (
                    obj.norm() if kind == 'vec' else obj.norm(PETSc.NormType.FROBENIUS)
                )
                self.assertTrue(pending)
                self.assertEqual(producer.stream, self.stream.ptr)
                np.testing.assert_allclose(
                    norm,
                    7 * (32 * PETSc.COMM_WORLD.size) ** 0.5,
                    rtol=10 * np.finfo(PETSc.RealType).eps,
                )
                self.queueWork(self.stream)
                obj.scale(3)
                pending = not self.ctx.idle()
                with consumer_stream:
                    capsule = (
                        obj
                        if export == 'object'
                        else obj.toDLPack('rw', consumer_stream.ptr, max_version=export)
                    )
                    tensor = cp.from_dlpack(capsule)
                    alias = tensor[...]
                    del tensor
                    alias += 2
                    actual = alias.copy()
                consumer_stream.synchronize()
                del alias, capsule
                self.assertTrue(pending)
                np.testing.assert_array_equal(actual.get(), 23)
                host = (
                    obj.getArray(readonly=True)
                    if kind == 'vec'
                    else obj.getDenseArray(readonly=True)
                )
                np.testing.assert_array_equal(host, 23)
                del host
                obj.destroy()

    def checkImport(self, kind, stream, raw=False, version=None):
        cp = self.cp
        source = (
            cp.zeros(32, dtype=PETSc.ScalarType)
            if kind == 'vec'
            else cp.zeros((10, 4), dtype=PETSc.ScalarType, order='F')[1:9]
        )
        source_stream = cp.cuda.Stream(non_blocking=True)
        source.fill(7)
        source.fill(0)
        cp.cuda.get_current_stream().synchronize()
        producer = DLPackProducer(source)
        with source_stream:
            self.queueWork(source_stream)
            source.fill(7)
            pending = not source_stream.done
            tensor = (
                export_dlpack(source, stream=stream.ptr, max_version=version)
                if raw
                else producer
            )
            cls = PETSc.Vec if kind == 'vec' else PETSc.Mat
            obj = cls().createWithDLPack(tensor, comm=PETSc.COMM_WORLD)
        norm = obj.norm() if kind == 'vec' else obj.norm(PETSc.NormType.FROBENIUS)
        host = (
            obj.getArray(readonly=True)
            if kind == 'vec'
            else obj.getDenseArray(readonly=True)
        ).copy()
        source_stream.synchronize()
        self.assertTrue(pending)
        if not raw:
            self.assertEqual(producer.stream, stream.ptr)
            self.assertNotEqual(producer.stream, source_stream.ptr)
        np.testing.assert_allclose(
            norm,
            7 * (32 * PETSc.COMM_WORLD.size) ** 0.5,
            rtol=10 * np.finfo(PETSc.RealType).eps,
        )
        np.testing.assert_array_equal(host, 7)
        obj.destroy()

    def testImport(self):
        for kind in ('vec', 'mat'):
            with self.subTest(kind=kind):
                self.checkImport(kind, self.stream)

    def testImportRawCapsule(self):
        for kind, version in product(('vec', 'mat'), (None, (1, 0))):
            with self.subTest(kind=kind, version=version):
                self.checkImport(kind, self.stream, raw=True, version=version)

    def testImportByteOffset(self):
        cp = self.cp
        source_stream = cp.cuda.Stream(non_blocking=True)
        for version in (None, (1, 0)):
            with self.subTest(version=version):
                source = cp.zeros(10, dtype=PETSc.ScalarType)
                cp.cuda.get_current_stream().synchronize()
                with source_stream:
                    self.queueWork(source_stream)
                    source.fill(4)
                    capsule = export_dlpack(
                        source[2:], stream=self.stream.ptr, max_version=version
                    )
                tensor = get_tensor(capsule)
                tensor.data -= 2 * source.itemsize
                tensor.byte_offset = 2 * source.itemsize
                vec = PETSc.Vec().createWithDLPack(capsule, comm=PETSc.COMM_WORLD)
                vec.scale(2)
                np.testing.assert_array_equal(vec.getArray(readonly=True), 8)
                self.ctx.synchronize()
                source_stream.synchronize()
                vec.destroy()
                np.testing.assert_array_equal(source.get(), [4] * 2 + [8] * 8)

    def testMatImportByteOffset(self):
        cp = self.cp
        source_stream = cp.cuda.Stream(non_blocking=True)
        for version in (None, (1, 0)):
            with self.subTest(version=version):
                source = cp.zeros((4, 3), dtype=PETSc.ScalarType, order='F')
                cp.cuda.get_current_stream().synchronize()
                with source_stream:
                    self.queueWork(source_stream)
                    source.fill(4)
                    capsule = export_dlpack(
                        source[1:3], stream=self.stream.ptr, max_version=version
                    )
                tensor = get_tensor(capsule)
                tensor.data -= source.itemsize
                tensor.byte_offset = source.itemsize
                mat = PETSc.Mat().createWithDLPack(capsule, comm=PETSc.COMM_WORLD)
                mat.scale(2)
                np.testing.assert_array_equal(mat.getDenseArray(readonly=True), 8)
                self.ctx.synchronize()
                source_stream.synchronize()
                mat.destroy()
                expected = np.full((4, 3), 4)
                expected[1:3] = 8
                np.testing.assert_array_equal(source.get(), expected)

    def testImportDefaultContext(self):
        default = PETSc.DeviceContext.getDefault()
        default.waitFor(self.ctx)
        PETSc.DeviceContext.setCurrent(default)
        for kind in ('vec', 'mat'):
            with self.subTest(kind=kind):
                self.checkImport(kind, self.currentStream())
        default.synchronize()
        PETSc.DeviceContext.setCurrent(self.ctx)
        default.destroy()

    def testImportChangedContext(self):
        other = self.ctx.duplicate()
        other.setUp()
        PETSc.DeviceContext.setCurrent(other)
        stream = self.currentStream()
        self.assertNotEqual(stream.ptr, self.stream.ptr)
        for kind in ('vec', 'mat'):
            with self.subTest(kind=kind):
                self.checkImport(kind, stream)
        other.synchronize()
        PETSc.DeviceContext.setCurrent(self.ctx)
        other.destroy()

    def checkExportChangedContext(self, kind):
        cp = self.cp
        other = self.ctx.duplicate()
        other.setUp()
        consumer = cp.cuda.Stream(non_blocking=True)
        PETSc.DeviceContext.setCurrent(other)
        stream = self.currentStream()
        PETSc.DeviceContext.setCurrent(self.ctx)
        for synchronize, host_current, version in product(
            (False, True), (False, True), (None, (1, 0))
        ):
            with self.subTest(
                synchronize=synchronize, host_current=host_current, version=version
            ):
                obj = self.createObject(kind)
                pending = self.prepareExport(obj, host_current)
                other.waitFor(self.ctx)
                PETSc.DeviceContext.setCurrent(other)
                requested = consumer.ptr if synchronize else -1
                capsule = obj.toDLPack('rw', requested, max_version=version)
                if not synchronize:
                    self.assertFalse(other.idle())
                    ready = cp.cuda.Event()
                    ready.record(stream)
                    consumer.wait_event(ready)
                with consumer:
                    array = cp.from_dlpack(capsule)
                    array += 2
                    result = array.copy()
                consumer.synchronize()
                del array, capsule
                self.ctx.waitFor(other)
                PETSc.DeviceContext.setCurrent(self.ctx)
                self.assertTrue(pending)
                np.testing.assert_array_equal(result.get(), 5)
                host = (
                    obj.getArray(readonly=True)
                    if kind == 'vec'
                    else obj.getDenseArray(readonly=True)
                )
                self.ctx.synchronize()
                np.testing.assert_array_equal(host, 5)
                del host
                obj.destroy()
        other.synchronize()
        consumer.synchronize()
        PETSc.DeviceContext.setCurrent(self.ctx)
        other.destroy()

    def testVecExportChangedContext(self):
        self.checkExportChangedContext('vec')

    def testMatExportChangedContext(self):
        self.checkExportChangedContext('mat')


if __name__ == '__main__':
    unittest.main()
