// RUN: bishengir-opt %s -split-input-file -verify-diagnostics
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @missing_scale(%s: tensor<16x8x16x16xf32>, %d: tensor<16x8x16x16xf16>) {
    // expected-error @+1 {{QF322F16_PRE requires an explicit f32 quant_scale}}
    %r = hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>} ins(%s : tensor<16x8x16x16xf32>) outs(%d : tensor<16x8x16x16xf16>) -> tensor<16x8x16x16xf16>
    return
  }
}
// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @wrong_destination(%s: tensor<16x8x16x16xf32>, %d: tensor<16x8x16x16xf32>, %q: f32) {
    // expected-error @+1 {{pre_quant mode 'QF322F16_PRE' requires src/dst element type signature 32-bit float -> 16-bit float, but got 'f32' -> 'f32'}}
    %r = hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>} ins(%s : tensor<16x8x16x16xf32>) outs(%d : tensor<16x8x16x16xf32>) quant_scale = %q : f32 -> tensor<16x8x16x16xf32>
    return
  }
}
// -----
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @wrong_chip(%s: tensor<16x8x16x16xf32>, %d: tensor<16x8x16x16xf16>, %q: f32) {
    // expected-error @+1 {{QF322F16_PRE is only supported on Ascend950!}}
    %r = hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>} ins(%s : tensor<16x8x16x16xf32>) outs(%d : tensor<16x8x16x16xf16>) quant_scale = %q : f32 -> tensor<16x8x16x16xf16>
    return
  }
}
// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @wrong_scale_type(%s: tensor<16x8x16x16xf32>, %d: tensor<16x8x16x16xf16>, %q: f16) {
    // expected-error @+1 {{QF322F16_PRE requires an explicit f32 quant_scale}}
    %r = hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>} ins(%s : tensor<16x8x16x16xf32>) outs(%d : tensor<16x8x16x16xf16>) quant_scale = %q : f16 -> tensor<16x8x16x16xf16>
    return
  }
}
