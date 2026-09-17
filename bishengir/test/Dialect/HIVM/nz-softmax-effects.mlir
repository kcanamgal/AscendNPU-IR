// RUN: bishengir-opt %s --cse --canonicalize | FileCheck %s

// CHECK-LABEL: func.func @tensor_cse(
// CHECK-COUNT-1: hivm.hir.custom
// CHECK-NOT: hivm.hir.custom
// CHECK: return
func.func @tensor_cse(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<256xi8>, %p: tensor<8x4x16x32xf8E4M3FN>, %mn: tensor<64xf32>, %sum: tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %r0:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mn, %sum : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %r1:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mn, %sum : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  return %r1#0, %r1#1, %r1#2 : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}

// CHECK-LABEL: func.func @memref_writes(
// CHECK-COUNT-2: hivm.hir.custom
// CHECK-NOT: hivm.hir.custom
// CHECK: return
func.func @memref_writes(%score: memref<16x4x16x16xf32>, %m: memref<64xf32>, %lut: memref<256xi8>, %p: memref<8x4x16x32xf8E4M3FN>, %mn: memref<64xf32>, %sum: memref<64xf32>) {
  hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : memref<16x4x16x16xf32>, memref<64xf32>, memref<256xi8>) outs(%p, %mn, %sum : memref<8x4x16x32xf8E4M3FN>, memref<64xf32>, memref<64xf32>)
  hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : memref<16x4x16x16xf32>, memref<64xf32>, memref<256xi8>) outs(%p, %mn, %sum : memref<8x4x16x32xf8E4M3FN>, memref<64xf32>, memref<64xf32>)
  return
}

// CHECK-LABEL: func.func @memref_legacy_purity(
// CHECK-COUNT-2: hivm.hir.custom
// CHECK-NOT: hivm.hir.custom
// CHECK: return
func.func @memref_legacy_purity(%score: memref<16x4x16x16xf32>, %m: memref<64xf32>, %lut: memref<256xi8>, %p: memref<8x4x16x32xf8E4M3FN>, %mn: memref<64xf32>, %sum: memref<64xf32>) {
  hivm.hir.custom {no_side_effect, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : memref<16x4x16x16xf32>, memref<64xf32>, memref<256xi8>) outs(%p, %mn, %sum : memref<8x4x16x32xf8E4M3FN>, memref<64xf32>, memref<64xf32>)
  hivm.hir.custom {no_side_effect, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : memref<16x4x16x16xf32>, memref<64xf32>, memref<256xi8>) outs(%p, %mn, %sum : memref<8x4x16x32xf8E4M3FN>, memref<64xf32>, memref<64xf32>)
  return
}

// CHECK-LABEL: func.func @unmarked_tensor(
// CHECK-COUNT-2: hivm.hir.custom
// CHECK-NOT: hivm.hir.custom
// CHECK: return
func.func @unmarked_tensor(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<256xi8>, %p: tensor<8x4x16x32xf8E4M3FN>, %mn: tensor<64xf32>, %sum: tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %r0:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "softmax"} "softmax" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mn, %sum : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %r1:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "softmax"} "softmax" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<256xi8>) outs(%p, %mn, %sum : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  return %r1#0, %r1#1, %r1#2 : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}

// CHECK-LABEL: func.func @invalid_lut_contract(
// CHECK-COUNT-2: hivm.hir.custom
// CHECK-NOT: hivm.hir.custom
// CHECK: return
func.func @invalid_lut_contract(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<128xi8>, %p: tensor<8x4x16x32xf8E4M3FN>, %mn: tensor<64xf32>, %sum: tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  %r0:3 = hivm.hir.custom {hivm.nz_softmax_row_contract, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "softmax"} "softmax" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<128xi8>) outs(%p, %mn, %sum : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  %r1:3 = hivm.hir.custom {hivm.nz_softmax_row_contract, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "softmax"} "softmax" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<128xi8>) outs(%p, %mn, %sum : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  return %r1#0, %r1#1, %r1#2 : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}
