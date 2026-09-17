// RUN: bishengir-opt %s --hfusion-auto-vectorize-v2 --outline-vector-function --hfusion-auto-vectorize-verifier="verify-free-vector-func=true" | FileCheck %s
// Layout conversion is an opaque boundary. Its producer must be outlined,
// rather than leaving vector.transfer_read in the scalar entry function.
// CHECK-LABEL: func.func @layout_boundary
// CHECK: call
// CHECK: hivm.hir.convert_layout
// CHECK: return
func.func @layout_boundary(%a: tensor<64x256xf32>, %b: tensor<64x256xf32>) -> tensor<16x4x16x16xf32> attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %e = tensor.empty() : tensor<64x256xf32>
  %v = linalg.add ins(%a, %b : tensor<64x256xf32>, tensor<64x256xf32>) outs(%e : tensor<64x256xf32>) -> tensor<64x256xf32>
  %nz = hivm.hir.convert_layout %v output_shape [16, 4, 16, 16] {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>, srcLayout = #hivm.data_layout<ND>} : (tensor<64x256xf32>) -> tensor<16x4x16x16xf32>
  return %nz : tensor<16x4x16x16xf32>
}
