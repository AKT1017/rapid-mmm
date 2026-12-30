"""The currency a fit's amounts are in: the one its config names, or
``--currency`` when the config names none.

The data check asks for the currency in the config, and until 0.12.4 only
``--currency`` reached the export. So a business in euros that did as the
check said got a report in dollars (issue 144). Every command that writes an
export asks ``for_command``, which stops when the two differ.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from . import i18n
from .errors import UserValueError

HELP = "the currency of the amounts, such as EUR (default: the one the fit config names)"


def is_code(text: str) -> bool:
    return len(text) == 3 and text.isascii() and text.isalpha()


def code(name: object) -> str:
    """A currency as an export holds it: a three-letter code in capitals, and
    anything else as it was given. "" for none."""
    text = str(name or "").strip()
    return text.upper() if is_code(text) else text


def to_write(name: str) -> str:
    """The code ``rapid-mmm init`` writes in the configs, or a refusal."""
    found = code(name)
    if not is_code(found):
        raise UserValueError(
            what=f"{name!r} isn't a currency code.",
            why="the configs and the reports name a currency by its three-letter code.",
            next_step="give the code, for example --currency EUR.")
    return found


def of_config(config: Mapping) -> str:
    """The currency a fit config names, by itself or in its diagnosis block; "" for none."""
    return code(config.get("currency") or (config.get("diagnosis") or {}).get("currency"))


def for_command(args, config: Mapping, *, undone: str = "Nothing was fitted.") -> str:
    """The currency a command writes into its export. ``config``: the one
    ``--config`` names, or the one saved with the model (hb) without it."""
    given, named = code(args.currency), of_config(config)
    if given and named and given.upper() != named.upper():
        file = Path(args.config).name if args.config else "the config saved with the model"
        fix = f'correct "currency" in {file}' if args.config else 'name a corrected config with --config'
        raise UserValueError(
            what=f"--currency says {given}, but {file} says {named}.",
            why="an export holds one currency, and a report shows every amount in it.",
            next_step=f"leave out --currency to use {named}, or {fix}. {undone}")
    return named or given


def of_run(named: object, models: Mapping[str, str], page: str = "report") -> str:
    """The currency of a run's amounts: the one its run file names, else the
    one any of its models names, since an export from before 0.12.4 can name
    none beside a newer one that does. "" when none does: its amounts then
    have no symbol, because a guess would call a business's euros dollars.

    ``models``: each model's own currency. Two that differ stop the run, since
    the ``page`` ("report" or "dashboard") sets their amounts side by side and
    nothing converts them."""
    by: dict[str, list[str]] = {}
    for name, currency in models.items():
        if code(currency):
            by.setdefault(code(currency), []).append(name)
    if len(by) > 1:
        _stop_on_two(by, page)
    return code(named) or next(iter(by), "")


def _stop_on_two(by: Mapping[str, list[str]], page: str) -> None:
    """The stop for a run whose models recorded more than one currency (``by``:
    the currency, then its models). "$" beside CAD can be one currency or two,
    so it says that rather than call them different."""
    codes, unclear = [c for c in by if is_code(c)], [c for c in by if not is_code(c)]
    two, may_be_one = len(by) == 2, bool(unclear) and len(codes) < 2
    said = {c: c if is_code(c) else f'"{c}"' for c in by}
    with i18n.use(i18n.DEFAULT):                       # a stop is in English, whatever the page's language
        style = "and" if two and all(len(names) == 1 for names in by.values()) else "clauses"
        listed = i18n.join([f"{i18n.join(names)} recorded {said[c]}" for c, names in by.items()], style)
        vague, old = i18n.join([said[c] for c in unclear]), [name for c in unclear for name in by[c]]
        renamed = i18n.join(old)
    where = "in this run" if page == "report" else "on this page"
    if may_be_one:
        one = len(old) == 1
        no_code = "isn't a currency code" if len(unclear) == 1 else "aren't currency codes"
        raise UserValueError(
            what=f"the models {where} may be in different currencies: {listed}.",
            why=(f"{vague} {no_code}, so the {page} can't tell whether they are the same, "
                 "and it doesn't convert currencies."),
            next_step=(f'set "currency" to the three-letter code, such as USD, in the fit config{"" if one else "s"} of '
                       f"{renamed}, and export {'that model' if one else 'those models'} again with --config. "
                       f"{'It needs' if one else 'They need'} no new fit. If the currencies do differ, put the models "
                       f"in separate {page}s."))
    raise UserValueError(
        what=f"the models {where} are in different currencies: {listed}.",
        why=(f"the {page} {'adds up and compares' if page == 'report' else 'compares'} their amounts, "
             "and it doesn't convert currencies."),
        next_step=('check which currency your data is in. If a model recorded the wrong one, correct "currency" in its '
                   "fit config and export that model again with --config. It needs no new fit. "
                   f"If {'both are' if two else 'they are all'} right, put the models in separate {page}s."))
