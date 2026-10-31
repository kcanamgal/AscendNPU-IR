// a --copy--> select(x, %b, %other)   ... writes %b
// scf.if x { yield %b } else { yield select(...) } --copy--> c   ... reads %b
module attributes {
  hacc.target = #hacc.target<"Ascend950PR_9579">,
  hivm.module_core_type = #hivm.module_core_type<AIV>
} {
  func.func @sel_if_shared_buffer(%x: i1,
      %a: memref<16x128xi1, #hivm.address_space<ub>>,
      %c: memref<16x128xi1, #hivm.address_space<ub>>)
      attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %b = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
    annotation.mark %b {
      hivm.stride_align_dims = array<i32: 1>,
      hivm.stride_align_value_in_byte = array<i32: 32>
    } : memref<16x128xi1, #hivm.address_space<ub>>
    %other = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>

    // write side: destination is chosen between %b and %other
    %sel = arith.select %x, %b, %other : memref<16x128xi1, #hivm.address_space<ub>>
    hivm.hir.copy ins(%a : memref<16x128xi1, #hivm.address_space<ub>>)
                  outs(%sel : memref<16x128xi1, #hivm.address_space<ub>>)

    // read side: %b flows out of the if, then into %c
    %r = scf.if %x -> (memref<16x128xi1, #hivm.address_space<ub>>) {
      scf.yield %b : memref<16x128xi1, #hivm.address_space<ub>>
    } else {
      scf.yield %sel : memref<16x128xi1, #hivm.address_space<ub>>
    }
    hivm.hir.copy ins(%r : memref<16x128xi1, #hivm.address_space<ub>>)
                  outs(%c : memref<16x128xi1, #hivm.address_space<ub>>)
    return
  }
}
