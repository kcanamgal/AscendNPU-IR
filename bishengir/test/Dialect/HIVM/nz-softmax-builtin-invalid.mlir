// RUN: bishengir-opt %s --verify-diagnostics --split-input-file

func.func @invalid_lut_contract(%score: tensor<16x4x16x16xf32>, %m: tensor<64xf32>, %lut: tensor<128xi8>, %p: tensor<8x4x16x32xf8E4M3FN>, %mn: tensor<64xf32>, %sum: tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) {
  // expected-error@+1 {{online_softmax_nz requires FP32 NZ16}}
  %r:3 = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : tensor<16x4x16x16xf32>, tensor<64xf32>, tensor<128xi8>) outs(%p, %mn, %sum : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>) -> (tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>)
  return %r#0, %r#1, %r#2 : tensor<8x4x16x32xf8E4M3FN>, tensor<64xf32>, tensor<64xf32>
}

// -----
func.func @invalid_stride(%score: memref<16x4x16x16xf32>, %m: memref<64xf32, strided<[2]>>, %lut: memref<256xi8>, %p: memref<8x4x16x32xf8E4M3FN>, %mn: memref<64xf32>, %sum: memref<64xf32>) {
  // expected-error@+1 {{online_softmax_nz requires FP32 NZ16}}
  hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : memref<16x4x16x16xf32>, memref<64xf32, strided<[2]>>, memref<256xi8>) outs(%p, %mn, %sum : memref<8x4x16x32xf8E4M3FN>, memref<64xf32>, memref<64xf32>)
  return
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend910B">} {
func.func @invalid_target(%score: memref<16x4x16x16xf32>, %m: memref<64xf32>, %lut: memref<256xi8>, %p: memref<8x4x16x32xf8E4M3FN>, %mn: memref<64xf32>, %sum: memref<64xf32>) {
  // expected-error@+1 {{online_softmax_nz requires Ascend950}}
  hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>} "__builtin_online_softmax_nz" ins(%score, %m, %lut : memref<16x4x16x16xf32>, memref<64xf32>, memref<256xi8>) outs(%p, %mn, %sum : memref<8x4x16x32xf8E4M3FN>, memref<64xf32>, memref<64xf32>)
  return
}
}
