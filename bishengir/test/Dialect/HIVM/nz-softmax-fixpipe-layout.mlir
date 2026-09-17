// RUN: bishengir-opt %s --hivm-combine-optimized-convert-layout | FileCheck %s
// Row splitting halves M; it must not re-tile FP32 NZ16 channels into NZ8.
// CHECK-LABEL: func.func @nz16_row_split
// CHECK-NOT: hivm.hir.convert_layout
// CHECK-NOT: channel_split = true
// CHECK: hivm.hir.fixpipe ins(%{{.*}} : tensor<16x8x16x16xf32>) outs(%{{.*}} : memref<16x4x16x16xf32, #hivm.address_space<ub>>) dual_dst_mode = <ROW_SPLIT>
// CHECK-NOT: channel_split = true
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @nz16_row_split(%src: tensor<16x8x16x16xf32>,
      %dst: memref<16x4x16x16xf32, #hivm.address_space<ub>>) {
    %nd = hivm.hir.convert_layout %src output_shape [128, 256]
        {dstLayout = #hivm.data_layout<ND>,
         srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
        : (tensor<16x8x16x16xf32>) -> tensor<128x256xf32>
    hivm.hir.fixpipe ins(%nd : tensor<128x256xf32>)
        outs(%dst : memref<16x4x16x16xf32, #hivm.address_space<ub>>)
        dual_dst_mode = <ROW_SPLIT>
    return
  }
}
