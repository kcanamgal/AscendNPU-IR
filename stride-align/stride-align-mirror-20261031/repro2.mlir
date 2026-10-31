// Single propagate-failure use: write reaches %b only through arith.select,
// the read of %b propagates successfully onto the aligned subview.
module attributes {
  hacc.target = #hacc.target<"Ascend950PR_9579">,
  hivm.module_core_type = #hivm.module_core_type<AIV>
} {
  func.func @sel_write_only(%x: i1,
      %a: memref<16x128xi1, #hivm.address_space<ub>>,
      %c: memref<16x128xi1, #hivm.address_space<ub>>)
      attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %b = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
    annotation.mark %b {
      hivm.stride_align_dims = array<i32: 1>,
      hivm.stride_align_value_in_byte = array<i32: 32>
    } : memref<16x128xi1, #hivm.address_space<ub>>
    %other = memref.alloc() : memref<16x128xi1, #hivm.address_space<ub>>
    %sel = arith.select %x, %b, %other : memref<16x128xi1, #hivm.address_space<ub>>
    hivm.hir.copy ins(%a : memref<16x128xi1, #hivm.address_space<ub>>)
                  outs(%sel : memref<16x128xi1, #hivm.address_space<ub>>)
    hivm.hir.copy ins(%b : memref<16x128xi1, #hivm.address_space<ub>>)
                  outs(%c : memref<16x128xi1, #hivm.address_space<ub>>)
    return
  }
}
