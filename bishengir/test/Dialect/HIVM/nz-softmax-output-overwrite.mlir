// RUN: bishengir-opt %s --canonicalize --one-shot-bufferize="bufferize-function-boundaries" --canonicalize | FileCheck %s
// Output initializers are not read by this ABI. Bufferization must allocate
// destinations without copying/filling their old contents.
// CHECK-LABEL: func.func @overwrite_outputs
// CHECK-NOT: linalg.fill
// CHECK-NOT: memref.copy
// CHECK: hivm.hir.custom
// CHECK-SAME: outs(
// CHECK-NOT: linalg.fill
// CHECK-NOT: memref.copy
// CHECK: return
func.func @overwrite_outputs(%s: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<256xi8>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %z = arith.constant 0.0 : f32
  %zp = arith.constant 0.0 : f8E4M3FN
  %pe = tensor.empty() : tensor<8x4x16x32xf8E4M3FN>
  %se = tensor.empty() : tensor<64xf32>
  %p = linalg.fill ins(%zp : f8E4M3FN) outs(%pe : tensor<8x4x16x32xf8E4M3FN>) -> tensor<8x4x16x32xf8E4M3FN>
  %v = linalg.fill ins(%z : f32) outs(%se : tensor<64xf32>) -> tensor<64xf32>
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%s, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %v, %v : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  return %r#0, %r#1, %r#2 : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}
