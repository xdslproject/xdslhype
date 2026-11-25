from xdsl.passes import ModulePass
from xdsl.context import Context
from xdsl.dialects import builtin, func, memref, affine
from xdsl.ir import Operation, SSAValue, BlockArgument
from xdsl.rewriter import InsertPoint
from xdsl.builder import Builder

def contains_memref_alloc(op: Operation) -> bool:
    """Returns True if `op` is a memref allocation or contains one in its nested regions."""
    if isinstance(op, memref.AllocOp):
        return True
    for region in op.regions:
        for block in region.blocks:
            for inner_op in block.ops:
                if contains_memref_alloc(inner_op):
                    return True
    return False

def collect_dependencies(val: SSAValue, op_dependencies: list[Operation], visited_ops: set[Operation]):
    if isinstance(val, BlockArgument):
        return

    op = val.owner
    if isinstance(op, Operation) and op not in visited_ops:
        visited_ops.add(op)
        for operand in op.operands:
            collect_dependencies(operand, op_dependencies, visited_ops)
        op_dependencies.append(op)

def get_op_dependencies(op: Operation) -> list[Operation]:
    dependencies: list[Operation] = []
    visited_ops: set[Operation] = set()

    for operand in op.operands:
        collect_dependencies(operand, dependencies, visited_ops)
    return dependencies
    #value_mapper: dict[SSAValue, SSAValue] = {}
    #return [dependency.clone(value_mapper=value_mapper) for dependency in dependencies]

class MoveMemrefAllocationsToStart(ModulePass):
    name = "move-memref-allocations-to-start"
    max_allocation_size: int

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        for func_op in op.walk():
            if not isinstance(func_op, func.FuncOp):
                continue
            if not func_op.body.blocks:
                continue
            entry_block = func_op.body.first_block
            assert (entry_block is not None)

            # An allocation may be within a ForOp, which would also have to be moved
            allocation_ops: list[Operation] = []
            for top_op in list(entry_block.ops):
                if isinstance(top_op, memref.AllocOp):
                    allocation_ops.extend(get_op_dependencies(top_op))
                    allocation_ops.append(top_op)
                elif isinstance(top_op, affine.ForOp) and contains_memref_alloc(top_op):
                    allocation_ops.extend(get_op_dependencies(top_op))
                    allocation_ops.append(top_op)

            builder = Builder(insertion_point=InsertPoint.at_start(entry_block))
            inserted_ops: set[Operation] = set()
            for allocation_op in allocation_ops:
                if allocation_op not in inserted_ops:
                    allocation_op.detach()
                    builder.insert(allocation_op)
                    inserted_ops.add(allocation_op)
            