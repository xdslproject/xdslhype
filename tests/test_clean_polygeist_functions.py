from xdsl.context import Context
from xdsl.dialects import arith, builtin, func
from xdsl.parser import Parser

from xdslhype.transforms.clean_polygeist_functions import CleanPolygeistFunctions


def test_clean_polygeist_functions_retypes_i32_arguments() -> None:
    ctx = Context()
    ctx.load_dialect(builtin.Builtin)
    ctx.load_dialect(func.Func)
    ctx.load_dialect(arith.Arith)
    module = Parser(
        ctx,
        """builtin.module {
          func.func private @consume(i32) -> ()
          func.func @caller(%left: i32, %right: i32) -> i1 {
            %comparison = arith.cmpi eq, %left, %right : i32
            func.return %comparison : i1
          }
        }""",
    ).parse_module()
    module.verify()

    CleanPolygeistFunctions().apply(ctx, module)

    module.verify()
    consume, caller = (op for op in module.body.block.ops if isinstance(op, func.FuncOp))
    assert consume.function_type.inputs.data == (builtin.i64,)
    assert tuple(argument.type for argument in caller.args) == (
        builtin.i64,
        builtin.i64,
    )
    truncations = [
        op for op in caller.body.block.ops if isinstance(op, arith.TruncIOp)
    ]
    assert len(truncations) == 2
    assert all(
        isinstance(op, arith.TruncIOp)
        for op in list(caller.body.block.ops)[:2]
    )
    assert all(
        op.input.type == builtin.i64 and op.result.type == builtin.i32
        for op in truncations
    )
    comparison = next(op for op in caller.walk() if op.name == "arith.cmpi")
    assert tuple(operand.type for operand in comparison.operands) == (
        builtin.i32,
        builtin.i32,
    )
