from pathlib import Path

from xdsl.context import Context
from xdsl.dialects import builtin, func
from xdsl.parser import Parser
from xdsl.passes import PassPipeline
from xdslhype.transforms import get_all_passes


def test_include_mlir_functions_replaces_matching_declaration(tmp_path: Path) -> None:
    ctx = Context()
    ctx.load_dialect(builtin.Builtin)
    ctx.load_dialect(func.Func)

    module = Parser(
        ctx,
        """builtin.module {
          func.func private @helper(i32) -> i32
          func.func private @increment(i32) -> i32
          func.func @caller(%arg: i32) -> i32 {
            %result = func.call @helper(%arg) : (i32) -> i32
            func.return %result : i32
          }
        }""",
    ).parse_module()
    implementation_file = tmp_path / "helpers.mlir"
    implementation_file.write_text(
        """builtin.module {
          func.func @helper(%arg: i32) -> i32 {
            %result = func.call @increment(%arg) : (i32) -> i32
            func.return %result : i32
          }
          func.func @increment(%arg: i32) -> i32 {
            func.return %arg : i32
          }
        }"""
    )

    pipeline = PassPipeline.parse_spec(
        get_all_passes(),
        f'include-mlir-functions{{mlir-file="{implementation_file}"}}',
    )
    pipeline.apply(ctx, module)

    module.verify()
    helper, increment, caller = (
        op for op in module.body.block.ops if isinstance(op, func.FuncOp)
    )
    assert not helper.is_declaration
    assert helper.sym_name.data == "helperMLIR"
    assert increment.sym_name.data == "incrementMLIR"
    calls = [
        op
        for function in (helper, caller)
        for op in function.walk()
        if isinstance(op, func.CallOp)
    ]
    assert {call.callee.string_value() for call in calls} == {
        "helperMLIR",
        "incrementMLIR",
    }


def test_include_mlir_functions_rejects_name_collision(tmp_path: Path) -> None:
    ctx = Context()
    ctx.load_dialect(builtin.Builtin)
    ctx.load_dialect(func.Func)

    module = Parser(
        ctx,
        """builtin.module {
          func.func private @helper(i32) -> i32
          func.func @helperMLIR(%arg: i32) -> i32 {
            func.return %arg : i32
          }
        }""",
    ).parse_module()
    implementation_file = tmp_path / "helpers.mlir"
    implementation_file.write_text(
        """builtin.module {
          func.func @helper(%arg: i32) -> i32 {
            func.return %arg : i32
          }
        }"""
    )

    pipeline = PassPipeline.parse_spec(
        get_all_passes(),
        f'include-mlir-functions{{mlir-file="{implementation_file}"}}',
    )
    try:
        pipeline.apply(ctx, module)
    except ValueError as error:
        assert "helperMLIR" in str(error)
    else:
        raise AssertionError("Expected the existing function name to be rejected")
