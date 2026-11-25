from xdsl.passes import ModulePass
from xdsl.context import Context
from xdsl.ir import Operation
from xdsl.dialects import builtin, func, arith
from xdsl.pattern_rewriter import PatternRewriter, PatternRewriteWalker, RewritePattern, op_type_rewrite_pattern

class FMaxCallRewritePattern(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: Operation, rewriter: PatternRewriter):
        if isinstance(op, func.CallOp):
            if op.callee == builtin.SymbolRefAttr("fmax"):
                rewriter.replace(op, arith.MaximumfOp(op.arguments[0], op.arguments[1]))
        if isinstance(op, func.FuncOp):
            if op.sym_name.data == "fmax":
                rewriter.erase(op)


class MemRefArgumentTypeRewritePattern(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: Operation, rewriter: PatternRewriter):
        if not isinstance(op, func.FuncOp):
            return

        memref_type = builtin.MemRefType(
            builtin.Float64Type(), [builtin.DYNAMIC_INDEX]
        )
        strided_memref_type = builtin.MemRefType(
            builtin.Float64Type(),
            [builtin.DYNAMIC_INDEX],
            builtin.StridedLayoutAttr([1], offset=None),
        )
        if op.is_declaration:
            input_types = list(op.function_type.inputs.data)
            for index, input_type in enumerate(input_types):
                if input_type == memref_type:
                    input_types[index] = strided_memref_type
            if input_types != list(op.function_type.inputs.data):
                op.properties["function_type"] = builtin.FunctionType.from_lists(
                    input_types, op.function_type.outputs.data
                )
        else:
            for argument in op.args:
                if argument.type == memref_type:
                    op.replace_argument_type(argument, strided_memref_type, rewriter)


class I32ArgumentTypeRewritePattern(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: Operation, rewriter: PatternRewriter):
        if not isinstance(op, func.FuncOp):
            return

        if op.is_declaration:
            input_types = list(op.function_type.inputs.data)
            for index, input_type in enumerate(input_types):
                if input_type == builtin.i32:
                    input_types[index] = builtin.i64
            if input_types != list(op.function_type.inputs.data):
                op.properties["function_type"] = builtin.FunctionType.from_lists(
                    input_types, op.function_type.outputs.data
                )
        else:
            for argument in op.args:
                if argument.type == builtin.i32:
                    argument_index = argument.index
                    argument_name = argument.name_hint
                    op.replace_argument_type(argument, builtin.i64, rewriter)
                    widened_argument = op.args[argument_index]
                    truncation = arith.TruncIOp(widened_argument, builtin.i32)
                    if argument_name is not None:
                        truncation.result.name_hint = f"{argument_name}_i32"

                    block = op.body.block
                    first_op = block.first_op
                    if first_op is None:
                        block.add_op(truncation)
                    else:
                        block.insert_op_before(truncation, first_op)
                    widened_argument.replace_uses_with_if(
                        truncation.result,
                        lambda use: use.operation is not truncation,
                    )


class CleanPolygeistFunctions(ModulePass):
    name = "clean-polygeist-functions"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(FMaxCallRewritePattern()).rewrite_module(op)
        PatternRewriteWalker(MemRefArgumentTypeRewritePattern()).rewrite_module(op)
        PatternRewriteWalker(I32ArgumentTypeRewritePattern()).rewrite_module(op)