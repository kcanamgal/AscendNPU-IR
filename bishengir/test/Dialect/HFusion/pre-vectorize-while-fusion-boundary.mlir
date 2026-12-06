// RUN: bishengir-opt %s --hfusion-pre-vectorization-fusion | FileCheck %s

// A loop-invariant producer outside an scf.while must not be fused into a
// consumer inside the while body.  Fusing it would recompute the producer on
// every while iteration, which is what the scf.for guard already prevents.
// CHECK-LABEL: func.func @while_producer_boundary(
// CHECK: %[[PROD:.*]] = linalg.generic
// CHECK: arith.muli
// CHECK: scf.while
// CHECK-NOT: arith.muli
// CHECK: return
func.func @while_producer_boundary(%arg0: tensor<256xi32>, %arg1: tensor<256xi32>) -> tensor<256xi32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %empty = tensor.empty() : tensor<256xi32>
  %prod = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%arg0 : tensor<256xi32>) outs(%empty : tensor<256xi32>) {
  ^bb0(%in: i32, %out: i32):
    %mul = arith.muli %in, %in : i32
    linalg.yield %mul : i32
  } -> tensor<256xi32>
  %res:2 = scf.while (%i = %c0, %v = %arg1) : (i32, tensor<256xi32>) -> (i32, tensor<256xi32>) {
    %cond = arith.cmpi slt, %i, %c1 : i32
    scf.condition(%cond) %i, %v : i32, tensor<256xi32>
  } do {
  ^bb0(%i: i32, %v: tensor<256xi32>):
    %empty2 = tensor.empty() : tensor<256xi32>
    %sum = linalg.generic {
      indexing_maps = [
        affine_map<(d0) -> (d0)>,
        affine_map<(d0) -> (d0)>,
        affine_map<(d0) -> (d0)>
      ],
      iterator_types = ["parallel"]
    } ins(%v, %prod : tensor<256xi32>, tensor<256xi32>) outs(%empty2 : tensor<256xi32>) {
    ^bb0(%a: i32, %b: i32, %out: i32):
      %s = arith.addi %a, %b : i32
      linalg.yield %s : i32
    } -> tensor<256xi32>
    %next = arith.addi %i, %c1 : i32
    scf.yield %next, %sum : i32, tensor<256xi32>
  }
  return %res#1 : tensor<256xi32>
}
