// RUN: bishengir-opt %s -hivm-sink-op-to-consumer-in-loop -split-input-file | FileCheck %s

// The vbrc is defined outside the while and used in the after region.  It must
// be cloned into the while body instead of being rejected because the user is
// not inside an scf.for.
// CHECK-LABEL: func.func @test_sink_op_to_consumer_in_while(
// CHECK: scf.while
// CHECK: hivm.hir.vbrc
// CHECK: hivm.hir.vadd
// CHECK: scf.yield
func.func @test_sink_op_to_consumer_in_while(%arg0: tensor<256xf16>) -> tensor<256xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2:2 = scf.while (%i = %c0_i32, %v = %arg0) : (i32, tensor<256xf16>) -> (i32, tensor<256xf16>) {
    %cond = arith.cmpi slt, %i, %c1_i32 : i32
    scf.condition(%cond) %i, %v : i32, tensor<256xf16>
  } do {
  ^bb0(%i: i32, %v: tensor<256xf16>):
    %3 = tensor.empty() : tensor<256xf16>
    %4 = hivm.hir.vadd ins(%v, %1 : tensor<256xf16>, tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
    %next = arith.addi %i, %c1_i32 : i32
    scf.yield %next, %4 : i32, tensor<256xf16>
  }
  return %2#1 : tensor<256xf16>
}

// -----

// A use in the while condition (before region) is not a consumer in the loop
// body and must not be sinked.
// CHECK-LABEL: func.func @test_no_sink_into_while_condition(
// CHECK: hivm.hir.vbrc
// CHECK: scf.while
func.func @test_no_sink_into_while_condition() -> i1 {
  %cst = arith.constant 0.000000e+00 : f16
  %c0_i32 = arith.constant 0 : i32
  %c0 = arith.constant 0 : index
  %true = arith.constant true
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = scf.while (%i = %c0_i32) : (i32) -> i32 {
    %3 = tensor.extract %1[%c0] : tensor<256xf16>
    %4 = arith.constant 0.000000e+00 : f16
    %5 = arith.cmpf oeq, %3, %4 : f16
    %cond = arith.cmpi slt, %i, %c0_i32 : i32
    %and = arith.andi %cond, %5 : i1
    scf.condition(%and) %i : i32
  } do {
  ^bb0(%i: i32):
    %next = arith.addi %i, %c0_i32 : i32
    scf.yield %next : i32
  }
  return %true : i1
}
