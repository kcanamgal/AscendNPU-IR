// RUN: split-file %s %t
// RUN: cat %t/scale.mlir %t/caller.mlir > %t/positive.mlir
// RUN: bishengir-opt %t/positive.mlir --one-shot-bufferize | FileCheck %s --check-prefix=OWN --implicit-check-not=memref.copy
// RUN: sed 's/%i, %j, %k, 0/%i, %j, %j, 0/g' %t/positive.mlir > %t/wrong-index.mlir
// RUN: not bishengir-opt %t/wrong-index.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=CALL
// RUN: sed 's/arith.mulf %x, %a/arith.addf %x, %a/' %t/positive.mlir > %t/wrong-body.mlir
// RUN: not bishengir-opt %t/wrong-body.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=CALL
// RUN: sed 's/arith.mulf %x, %a :/arith.mulf %x, %a fastmath<fast> :/' %t/positive.mlir > %t/fastmath.mlir
// RUN: not bishengir-opt %t/fastmath.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=CALL
// RUN: cat %t/external.mlir %t/caller.mlir > %t/external-call.mlir
// RUN: not bishengir-opt %t/external-call.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=CALL
// RUN: sed 's@// LATER@%old = memref.load %buf[%zero, %zero, %zero, %zero] : memref<32x4x16x16xf32>@' %t/positive.mlir > %t/later.mlir
// RUN: not bishengir-opt %t/later.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: sed 's|// ESCAPE|func.call @capture(%buf) : (memref<32x4x16x16xf32>) -> ()|' %t/positive.mlir > %t/escape-body.mlir
// RUN: cat %t/capture.mlir %t/escape-body.mlir > %t/escape.mlir
// RUN: not bishengir-opt %t/escape.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: sed 's|// ESCAPE|%old = memref.load %buf[%zero, %zero, %zero, %zero] : memref<32x4x16x16xf32>\n    memref.store %old, %observer[%zero, %zero, %zero, %zero] : memref<32x4x16x16xf32>|' %t/positive.mlir > %t/before-scale-load.mlir
// RUN: bishengir-opt %t/before-scale-load.mlir --one-shot-bufferize | FileCheck %s --check-prefix=OWN --implicit-check-not=memref.copy
// The first destructive write is scale, not custom. These old-root accesses
// between scale and custom must reject reuse (the load has a visible observer).
// RUN: sed 's|// AFTER_SCALE|%old = memref.load %buf[%zero, %zero, %zero, %zero] : memref<32x4x16x16xf32>\n    memref.store %old, %observer[%zero, %zero, %zero, %zero] : memref<32x4x16x16xf32>|' %t/positive.mlir > %t/between-load.mlir
// RUN: not bishengir-opt %t/between-load.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: sed 's|// AFTER_SCALE|memref.store %factor, %buf[%zero, %zero, %zero, %zero] : memref<32x4x16x16xf32>|' %t/positive.mlir > %t/between-store.mlir
// RUN: not bishengir-opt %t/between-store.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: sed 's|// AFTER_SCALE|memref.copy %buf, %observer : memref<32x4x16x16xf32> to memref<32x4x16x16xf32>|' %t/positive.mlir > %t/between-copy-read.mlir
// RUN: not bishengir-opt %t/between-copy-read.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: sed 's|// AFTER_SCALE|memref.copy %observer, %buf : memref<32x4x16x16xf32> to memref<32x4x16x16xf32>|' %t/positive.mlir > %t/between-copy-write.mlir
// RUN: not bishengir-opt %t/between-copy-write.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=ALIAS
// CALL: N512 in-place cannot prove the outlined scale call
// ALIAS: N512 in-place cannot prove an exclusive local score allocation with no later old-score/alias uses
// OWN-LABEL: func.func @caller
// OWN: %[[RAW:.*]] = memref.alloc() {{.*}} : memref<131072xi8, #hivm.address_space<ub>>
// OWN-NOT: memref.alloc
// OWN: %[[S:.*]] = memref.memory_space_cast {{.*}} to memref<32x4x16x16xf32>
// OWN-NOT: memref.alloc
// OWN: call @scale(%[[S]], {{.*}}, %[[S]])
// OWN-NOT: memref.alloc
// OWN: memref.view {{.*}} to memref<131072xf8E4M3FN>
// OWN: strides: [8192, 1024, 64, 1]
// OWN-NOT: memref.alloc
// OWN: hivm.hir.custom
// OWN-SAME: ins(%[[S]],
// OWN-NOT: memref.alloc
// OWN: return

//--- scale.mlir
func.func @scale(%src: memref<32x4x16x16xf32>, %qa: f32, %kb: f32, %dst: memref<32x4x16x16xf32>) -> memref<32x4x16x16xf32> attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %zero = arith.constant 0.0 : f32
  %factor = arith.constant dense<0.0883883461> : vector<1x1x1x64xf32>
  %mask = vector.constant_mask [1, 1, 1, 16] : vector<1x1x1x64xi1>
  %a = vector.broadcast %qa : f32 to vector<1x1x1x64xf32>
  %b = vector.broadcast %kb : f32 to vector<1x1x1x64xf32>
  %r = scf.for %i = %c0 to %c32 step %c1 iter_args(%d0 = %dst) -> memref<32x4x16x16xf32> {
    %r1 = scf.for %j = %c0 to %c4 step %c1 iter_args(%d1 = %d0) -> memref<32x4x16x16xf32> {
      %r2 = scf.for %k = %c0 to %c16 step %c1 iter_args(%d2 = %d1) -> memref<32x4x16x16xf32> {
        %s = memref.subview %src[%i, %j, %k, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<32x4x16x16xf32> to memref<1x1x1x16xf32, strided<[1024, 256, 16, 1], offset: ?>>
        %d = memref.subview %d2[%i, %j, %k, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<32x4x16x16xf32> to memref<1x1x1x16xf32, strided<[1024, 256, 16, 1], offset: ?>>
        %x = vector.transfer_read %s[%c0, %c0, %c0, %c0], %zero, %mask {in_bounds = [true, true, true, true]} : memref<1x1x1x16xf32, strided<[1024, 256, 16, 1], offset: ?>>, vector<1x1x1x64xf32>
        %x1 = arith.mulf %x, %a : vector<1x1x1x64xf32>
        %x2 = arith.mulf %x1, %b : vector<1x1x1x64xf32>
        %x3 = arith.mulf %x2, %factor : vector<1x1x1x64xf32>
        vector.transfer_write %x3, %d[%c0, %c0, %c0, %c0], %mask {in_bounds = [true, true, true, true]} : vector<1x1x1x64xf32>, memref<1x1x1x16xf32, strided<[1024, 256, 16, 1], offset: ?>>
        scf.yield %d2 : memref<32x4x16x16xf32>
      }
      scf.yield %r2 : memref<32x4x16x16xf32>
    }
    scf.yield %r1 : memref<32x4x16x16xf32>
  }
  return %r : memref<32x4x16x16xf32>
}

//--- external.mlir
func.func private @scale(memref<32x4x16x16xf32>, f32, f32, memref<32x4x16x16xf32>) -> memref<32x4x16x16xf32> attributes {hivm.vector_function}

//--- capture.mlir
func.func private @capture(memref<32x4x16x16xf32>)

//--- caller.mlir
func.func @caller(%m: memref<64xf32>, %lut: memref<256xi8>, %mn: memref<64xf32>, %sum: memref<64xf32>, %factor: f32, %condition: i1, %observer: memref<32x4x16x16xf32>) {
  %zero = arith.constant 0 : index
  %root = memref.alloc() : memref<32x4x16x16xf32, #hivm.address_space<ub>>
  annotation.mark %root {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<32x4x16x16xf32, #hivm.address_space<ub>>
  scf.if %condition {
    %buf = memref.memory_space_cast %root : memref<32x4x16x16xf32, #hivm.address_space<ub>> to memref<32x4x16x16xf32>
    // ESCAPE
    %tmp = bufferization.alloc_tensor() : tensor<32x4x16x16xf32>
    %dst = bufferization.to_memref %tmp : memref<32x4x16x16xf32>
    %scaled = func.call @scale(%buf, %factor, %factor, %dst) {hivm.vector_function} : (memref<32x4x16x16xf32>, f32, f32, memref<32x4x16x16xf32>) -> memref<32x4x16x16xf32>
    // AFTER_SCALE
    %s = bufferization.to_tensor %scaled restrict writable : memref<32x4x16x16xf32>
    %mt = bufferization.to_tensor %m restrict : memref<64xf32>
    %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
    %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf32>
    %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
    %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
    %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
    // LATER
  }
  return
}
