"""
The lot-7 command-line contract for what :mod:`._envelope` does not cover.

:class:`._envelope.Group` keeps the contract for a click group. Two cases
remain, and this module holds both:

* a command that is not a group. Most ``sprezzature-*-<tool>`` console
  scripts are one click command run through ``_click.run_command``;
  :func:`run` gives them the same rules as the group: the result alone on
  stdout, a failed envelope when JSON was asked for, one ``Error:`` line on
  stderr for an anticipated failure, exit 130 on Ctrl-C, the traceback kept
  for a bug. A click command that is itself the console script takes
  ``cls=Command`` for the same rules.
* the retired ``--format json``: JSON is asked for with ``--json`` alone.
  :class:`FormatChoice` keeps ``--format`` for the formats that are not JSON
  and refuses ``json`` with a message that names ``--json``.

This file names no brick, so the same text serves every sprezzature package
that adopted the contract.

Author
------
Warith HARCHAOUI — https://linkedin.com/in/warith-harchaoui
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

import click

from ._envelope import ANTICIPATED, INTERRUPTED, _write

#: Exit code of a usage error, click's and argparse's convention.
USAGE_ERROR = 2

_JSON_MODE = "contract.json"


class FormatChoice(click.Choice):
    """``--format`` for the formats that are not JSON; ``json`` names ``--json``."""

    def convert(self, value: Any, param: click.Parameter | None, ctx: click.Context | None) -> Any:
        """Refuse ``json`` with the flag that replaced it, then convert as a Choice."""
        if isinstance(value, str) and value.lower() == "json":
            self.fail("JSON is asked for with --json, not --format json.", param, ctx)
        return super().convert(value, param, ctx)


class Command(click.Command):
    """A single click command that keeps the contract of :mod:`._envelope`.

    ``json_by_default`` says that the command prints JSON with no option
    asked; otherwise ``--json`` switches it on. ``exit_code_on_failure`` is
    the code of an anticipated failure: 2 for a yes/no check, as grep's.
    """

    json_by_default: bool = False
    exit_code_on_failure: int = 1

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        # Read from the raw arguments, as the group does: the flag's own name
        # differs from one command to the next.
        ctx.meta[_JSON_MODE] = self.json_by_default or "--json" in args
        return super().parse_args(ctx, args)

    def invoke(self, ctx: click.Context) -> Any:
        as_json = bool(ctx.meta.get(_JSON_MODE))
        try:
            return super().invoke(ctx)
        # click's own Exit and Abort are RuntimeErrors: they pass untouched.
        except (click.exceptions.Exit, click.Abort):
            raise
        except click.ClickException as exc:
            _fail(as_json, type(exc).__name__, exc.format_message())
            raise
        except KeyboardInterrupt:
            _fail(as_json, "KeyboardInterrupt", "interrupted")
            click.echo("interrupted", err=True)
            raise click.exceptions.Exit(INTERRUPTED) from None
        except ANTICIPATED as exc:
            _fail(as_json, type(exc).__name__, str(exc))
            raise _Failure(f"{type(exc).__name__}: {exc}", self.exit_code_on_failure) from exc


class _Failure(click.ClickException):
    """An anticipated failure, printed as one ``Error:`` line with its own code."""

    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        # click types exit_code as a class variable; click's main() reads it
        # from the instance, so the instance carries its own.
        self.exit_code = code  # type: ignore[misc]


def _fail(as_json: bool, kind: str, message: str) -> None:
    """Write the failed envelope, when JSON was asked for."""
    if as_json:
        _write({"ok": False, "data": None, "error": {"type": kind, "message": message}})


def run(
    cmd: click.Command,
    argv: Sequence[str] | None = None,
    *,
    json_by_default: bool = False,
    exit_code_on_failure: int = 1,
) -> int:
    """Run one click command under the contract and return its exit code.

    Parameters
    ----------
    cmd : click.Command
        A command built with ``_click.sprezzature_command`` (its program name
        is read from there) or any click command.
    argv : sequence of str or None, optional
        Arguments without ``argv[0]``; ``None`` reads ``sys.argv[1:]``.
    json_by_default : bool, optional
        The command prints JSON with no option asked.
    exit_code_on_failure : int, optional
        Exit code of an anticipated failure. A yes/no check that gates CI
        answers 0 for yes and 1 for no, so its failure is 2, as grep's is.

    Returns
    -------
    int
        What the command body returned (``0`` for ``None``), the code of a
        click error, :data:`._envelope.INTERRUPTED` on Ctrl-C, or
        ``exit_code_on_failure``.

    Raises
    ------
    SystemExit
        With code 2 on a usage error, as ``_click.run_command`` does.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = json_by_default or "--json" in args
    prog_name: str | None = getattr(cmd, "_sprezzature_prog_name", None)
    try:
        result = cmd.main(args=args, prog_name=prog_name, standalone_mode=False)
    # click turns Ctrl-C into Abort before it reaches here.
    except (click.exceptions.Abort, KeyboardInterrupt):
        _fail(as_json, "KeyboardInterrupt", "interrupted")
        click.echo("interrupted", err=True)
        return INTERRUPTED
    except click.exceptions.Exit as exc:
        return exc.exit_code
    except click.UsageError as exc:
        _fail(as_json, type(exc).__name__, exc.format_message())
        exc.show()
        raise SystemExit(USAGE_ERROR) from exc
    except click.ClickException as exc:
        _fail(as_json, type(exc).__name__, exc.format_message())
        exc.show()
        return exc.exit_code
    except ANTICIPATED as exc:
        _fail(as_json, type(exc).__name__, str(exc))
        click.echo(f"Error: {type(exc).__name__}: {exc}", err=True)
        return exit_code_on_failure
    if isinstance(result, int) and not isinstance(result, bool):
        return result
    return 0
