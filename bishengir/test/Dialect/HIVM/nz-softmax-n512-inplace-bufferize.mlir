// RUN: split-file %s %t
// RUN: bishengir-opt %t/local.mlir --one-shot-bufferize | FileCheck %s --check-prefix=LOCAL --implicit-check-not=memref.copy
// RUN: not bishengir-opt %t/argument.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/later-alias.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: not bishengir-opt %t/later-tensor.mlir --one-shot-bufferize 2>&1 | FileCheck %s --check-prefix=SSA
// RUN: not bishengir-opt %t/local.mlir --one-shot-bufferize="copy-before-write" 2>&1 | FileCheck %s --check-prefix=COPY
// Restricted support: a materialized, same-block, non-escaping allocation.
// Tensor-only/deferred producers and arbitrary external memrefs are NOT copied
// into a new score slot to make this operation succeed.
// REJECT: N512 in-place cannot prove an exclusive local score allocation with no later old-score/alias uses
// SSA: {{cannot avoid RaW conflict|N512 in-place requires an exclusive score}}
// COPY: N512 in-place requires an exclusive score

//--- local.mlir
// LOCAL-LABEL: func.func @local
// LOCAL-NOT: memref.alloc
// LOCAL: %[[ROOT:.*]] = memref.alloc() {{.*}} : memref<131072xi8>
// LOCAL-NOT: memref.alloc
// LOCAL: %[[S:.*]] = memref.view %[[ROOT]]{{.*}} to memref<32x4x16x16xf32>
// LOCAL-NOT: memref.alloc
// LOCAL: %[[FLAT:.*]] = memref.view %[[ROOT]]{{.*}} to memref<131072xf8E4M3FN>
// LOCAL-NOT: memref.alloc
// LOCAL: %[[P:.*]] = memref.reinterpret_cast %[[FLAT]] to offset: [0], sizes: [16, 4, 16, 32], strides: [8192, 1024, 64, 1]
// LOCAL-NOT: memref.alloc
// LOCAL: hivm.hir.custom
// LOCAL-SAME: ins(%[[S]],
// LOCAL-SAME: outs(%[[P]],
// LOCAL-NOT: memref.alloc
// LOCAL: memref.load
// LOCAL-NOT: memref.alloc
// LOCAL: return
func.func @local(%m: memref<64xf32>, %lut: memref<256xi8>, %mn: memref<64xf32>, %sum: memref<64xf32>) -> f8E4M3FN {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %buf = memref.alloc() : memref<32x4x16x16xf32>
  memref.store %zero, %buf[%c0, %c0, %c0, %c0] : memref<32x4x16x16xf32>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf32>
  %mt = bufferization.to_tensor %m restrict : memref<64xf32>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf32>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %v = tensor.extract %r#0[%c0, %c0, %c0, %c0] : tensor<16x4x16x32xf8E4M3FN>
  return %v : f8E4M3FN
}

// LOCAL-LABEL: func.func @byte_root
// LOCAL: %[[BYTE_ROOT:.*]] = memref.alloc() {{.*}} : memref<65536xi8>
// LOCAL-NOT: memref.alloc
// LOCAL: memref.view %[[BYTE_ROOT]]{{.*}} to memref<32x2x16x16xf32>
// LOCAL-NOT: memref.alloc
// LOCAL: memref.view %[[BYTE_ROOT]]{{.*}} to memref<65536xf8E4M3FN>
// LOCAL-NOT: memref.alloc
// LOCAL: strides: [4096, 1024, 64, 1]
// LOCAL-NOT: memref.alloc
// LOCAL: hivm.hir.custom
// LOCAL-NOT: memref.alloc
// LOCAL: return
func.func @byte_root(%m: memref<32xf32>, %lut: memref<256xi8>, %mn: memref<32xf32>, %sum: memref<32xf32>) {
  %c0 = arith.constant 0 : index
  %root = memref.alloc() {alignment = 32 : i64} : memref<65536xi8>
  %buf = memref.view %root[%c0][] : memref<65536xi8> to memref<32x2x16x16xf32>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x2x16x16xf32>
  %mt = bufferization.to_tensor %m restrict : memref<32xf32>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<32xf32>
  %st = bufferization.to_tensor %sum restrict writable : memref<32xf32>
  %p = tensor.empty() : tensor<16x2x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x2x16x16xf32>, tensor<32xf32>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>) -> (tensor<16x2x16x32xf8E4M3FN>, tensor<32xf32>, tensor<32xf32>)
  return
}

//--- argument.mlir
func.func @argument(%buf: memref<32x4x16x16xf32>, %m: memref<64xf32>, %lut: memref<256xi8>, %mn: memref<64xf32>, %sum: memref<64xf32>) {
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf32>
  %mt = bufferization.to_tensor %m restrict : memref<64xf32>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf32>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  return
}

//--- later-alias.mlir
// Reading a memref alias is invisible to the tensor-only RaW analysis. The
// explicit root-use proof must catch it even though %s has exactly one use.
func.func @later_alias(%m: memref<64xf32>, %lut: memref<256xi8>, %mn: memref<64xf32>, %sum: memref<64xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %buf = memref.alloc() : memref<32x4x16x16xf32>
  %alias = memref.cast %buf : memref<32x4x16x16xf32> to memref<?x4x16x16xf32>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf32>
  %mt = bufferization.to_tensor %m restrict : memref<64xf32>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf32>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %old = memref.load %alias[%c0, %c0, %c0, %c0] : memref<?x4x16x16xf32>
  return %old : f32
}

//--- later-tensor.mlir
// A later use must be rejected during analysis, not repaired with a score copy.
func.func @later_tensor(%m: memref<64xf32>, %lut: memref<256xi8>, %mn: memref<64xf32>, %sum: memref<64xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %buf = memref.alloc() : memref<32x4x16x16xf32>
  %s = bufferization.to_tensor %buf restrict writable : memref<32x4x16x16xf32>
  %mt = bufferization.to_tensor %m restrict : memref<64xf32>
  %lt = bufferization.to_tensor %lut restrict : memref<256xi8>
  %mnt = bufferization.to_tensor %mn restrict writable : memref<64xf32>
  %st = bufferization.to_tensor %sum restrict writable : memref<64xf32>
  %p = tensor.empty() : tensor<16x4x16x32xf8E4M3FN>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %mt, %lt : tensor<32x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mnt, %st : tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<16x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %old = tensor.extract %s[%c0, %c0, %c0, %c0] : tensor<32x4x16x16xf32>
  return %old : f32
}
